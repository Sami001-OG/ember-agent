"""Failure-recovery tests: retries, bad arguments, crashes and repairs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.llm import LLM, ProviderError, StreamInterrupted, ToolCall
from my_agent.tools.builtin import write_file
from my_agent.tools.registry import ToolContext

from tests.test_deterministic import ScriptedLLM, call, response


def fake_response(status: int, payload: dict | None = None,
                  headers: dict | None = None) -> httpx.Response:
    return httpx.Response(status, json=payload or {}, headers=headers)


OK_PAYLOAD = {
    "choices": [{"message": {"content": "ok", "tool_calls": []},
                 "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1},
}


class FakeClient(httpx.Client):
    def __init__(self, outcomes) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0
        super().__init__(transport=httpx.MockTransport(self._reply))

    def _reply(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

class RetryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = Config(
            model="tokenrouter/fake-model", base_url="https://fake.test/v1",
            workdir=self.root, session_dir=self.root / ".sessions",
            context_dump_dir=self.root / ".dumps",
            llm_max_retries=3, llm_retry_base=0.01)
        self.llm = LLM(self.config)
        self.llm.client.close()
        self.addCleanup(self.llm.close)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_retries_server_error_then_succeeds(self) -> None:
        self.llm.client = FakeClient([fake_response(500), fake_response(200, OK_PAYLOAD)])
        with mock.patch("my_agent.llm.time.sleep"):
            result = self.llm.ask([{"role": "user", "content": "hi"}], [], None)
        self.assertEqual(result.content, "ok")
        self.assertEqual(self.llm.retries, 1)
        self.assertEqual(self.llm.client.calls, 2)

    def test_does_not_retry_client_errors(self) -> None:
        self.llm.client = FakeClient([fake_response(400, {"error": "bad"})])
        with mock.patch("my_agent.llm.time.sleep") as sleep:
            with self.assertRaises(ProviderError):
                self.llm.ask([{"role": "user", "content": "hi"}], [], None)
        self.assertEqual(self.llm.client.calls, 1)
        sleep.assert_not_called()

    def test_honours_retry_after(self) -> None:
        self.llm.client = FakeClient([
            fake_response(429, {"error": "slow"}, headers={"retry-after": "2.5"}),
            fake_response(200, OK_PAYLOAD),
        ])
        with mock.patch("my_agent.llm.time.sleep") as sleep:
            self.llm.ask([{"role": "user", "content": "hi"}], [], None)
        self.assertGreaterEqual(sleep.call_args[0][0], 2.5)

    def test_transport_error_then_succeeds(self) -> None:
        self.llm.client = FakeClient([
            httpx.ConnectError("down"), fake_response(200, OK_PAYLOAD)])
        with mock.patch("my_agent.llm.time.sleep"):
            result = self.llm.ask([{"role": "user", "content": "hi"}], [], None)
        self.assertEqual(result.content, "ok")
        self.assertEqual(self.llm.retries, 1)

    def test_malformed_json_response_is_retried(self) -> None:
        self.llm.client = FakeClient([
            fake_response(200, {"choices": []}),
            fake_response(200, OK_PAYLOAD),
        ])
        with mock.patch("my_agent.llm.time.sleep"):
            result = self.llm.ask([{"role": "user", "content": "hi"}], [], None)
        self.assertEqual(result.content, "ok")
        self.assertEqual(self.llm.retries, 1)
        self.assertEqual(self.llm.client.calls, 2)

    def test_malformed_sse_chunks_invalidate_attempt(self) -> None:
        lines = [
            "data: [1, 2]",
            'data: {"choices": []}',
            'data: {"choices": [{"delta": {"content": "ok"}}]}',
            "data: [DONE]",
        ]
        with self.assertRaises(StreamInterrupted):
            self.llm._parse_sse(iter(lines), None)

    def test_exhausted_retries_raise(self) -> None:
        self.llm.client = FakeClient([fake_response(503), fake_response(503),
                                      fake_response(503)])
        with mock.patch("my_agent.llm.time.sleep"):
            with self.assertRaises(ProviderError):
                self.llm.ask([{"role": "user", "content": "hi"}], [], None)
        self.assertEqual(self.llm.client.calls, 3)


class AgentRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self, **overrides) -> Config:
        values = dict(
            workdir=self.root, session_dir=self.root / ".sessions",
            context_dump_dir=self.root / ".dumps",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            autonomy_mode="auto", max_steps=6, auto_verify=False,
            checkpoints=False, tracing=False, calibrate_effort=False,
            adaptive_planning=False, behaviour_probes=False,
        )
        values.update(overrides)
        return Config(**values)

    def agent_with(self, responses, **overrides):
        agent = Agent(self.config(**overrides))
        scripted = ScriptedLLM(responses)
        agent.llm = scripted
        agent.context.llm = scripted
        return agent, scripted

    def test_malformed_tool_arguments_are_reported_not_fatal(self) -> None:
        agent, scripted = self.agent_with([
            response(calls=[ToolCall(id="c1", name="write_file",
                                     arguments="{not json")]),
            response("recovered"),
        ])
        final = agent.run("write something")
        self.assertEqual(final, "recovered")
        self.assertGreaterEqual(len(scripted.calls), 2)

    def test_tool_exception_is_returned_as_error(self) -> None:
        agent, scripted = self.agent_with([
            response(calls=[call("terminal", command="echo hi", cwd="../../etc")]),
            response("handled"),
        ])
        final = agent.run("run it")
        self.assertEqual(final, "handled")

    def test_verification_failure_triggers_repair(self) -> None:
        (self.root / "tests").mkdir()
        (self.root / "tests" / "test_example_math.py").write_text(
            "import unittest, example_math\n"
            "class T(unittest.TestCase):\n"
            "    def test_add(self): self.assertEqual(example_math.add(2, 3), 5)\n",
            encoding="utf-8")
        agent, scripted = self.agent_with([
            response(calls=[call("write_file", path="example_math.py",
                                 content="def add(a, b):\n    return a - b\n")]),
            response("first attempt"),
            response(calls=[call("write_file", path="example_math.py",
                                 content="def add(a, b):\n    return a + b\n")]),
            response("fixed"),
        ], auto_verify=True)
        final = agent.run("write example_math.py")
        self.assertEqual(final, "fixed")
        self.assertEqual(agent.task_state.get("verification"), "passed")
        self.assertEqual(len(scripted.calls), 4)

    def test_unwritable_path_returns_error(self) -> None:
        blocker = self.root / "blocked"
        blocker.write_text("not a directory", encoding="utf-8")
        ctx = ToolContext(config=self.config())
        result = json.loads(write_file(ctx, "blocked/child.txt", "x"))
        self.assertIn("error", result)

    def test_identical_write_reports_no_change(self) -> None:
        ctx = ToolContext(config=self.config())
        first = json.loads(write_file(ctx, "a.txt", "same"))
        second = json.loads(write_file(ctx, "a.txt", "same"))
        self.assertTrue(first.get("changed"))
        self.assertFalse(second.get("changed"))


if __name__ == "__main__":
    unittest.main()
