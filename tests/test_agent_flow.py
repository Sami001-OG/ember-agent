"""Deterministic agent-loop tests — no provider, no network, no timing races.

These cover the same lifecycle as tests/e2e_nim.py but with scripted LLM
responses, so a model's tool-choice variance cannot make CI flaky.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.llm import ChatResponse, ToolCall
from my_agent.session import Session
from my_agent.tools.intelligence import register_all


class FakeLLM:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def ask(self, messages, tools=None, on_delta=None) -> ChatResponse:
        self.calls.append(messages or [])
        if not self.responses:
            return ChatResponse("exhausted", [], {})
        return self.responses.pop(0)


class DeterministicFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        register_all()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self, **overrides: object) -> Config:
        values: dict[str, object] = {
            "workdir": self.root,
            "session_dir": self.root / ".sessions",
            "memory_file": self.root / "memory.json",
            "autonomy_mode": "auto",
            "auto_verify": False,
            "verify_command": "",
            "toolsets": {"core"},
        }
        values.update(overrides)
        return Config(**values)  # type: ignore[arg-type]

    def agent(self, responses: list[ChatResponse], **overrides: object) -> tuple[Agent, FakeLLM]:
        cfg = self.config(**overrides)
        agent = Agent(cfg, session=Session.new(cfg.session_dir, "flow"))
        llm = FakeLLM(responses)
        agent.llm = llm
        return agent, llm

    def test_tool_then_final_answer(self) -> None:
        agent, llm = self.agent([
            ChatResponse("checking", [ToolCall(
                "1", "calculator", json.dumps({"expression": "6*7"}))], {}),
            ChatResponse("The answer is 42.", [], {}),
        ])
        result = agent.run("compute 6*7")
        self.assertEqual(result, "The answer is 42.")
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(agent.session.messages[-1]["content"], result)

    def test_reasoning_is_persisted_for_session_readers(self) -> None:
        agent, _ = self.agent([
            ChatResponse("", [ToolCall("1", "calculator",
                                       json.dumps({"expression": "6*7"}))], {},
                         reasoning="I should calculate this first."),
            ChatResponse("The answer is 42.", [], {},
                         reasoning="The calculator confirmed it."),
        ])
        agent.run("compute 6*7")
        assistants = [message for message in agent.session.messages
                      if message.get("role") == "assistant"]
        self.assertEqual(assistants[0]["reasoning"], "I should calculate this first.")
        self.assertEqual(assistants[-1]["reasoning"], "The calculator confirmed it.")

        loaded = Session.load(agent.config.session_dir, agent.session.id)
        reloaded = [message for message in loaded.messages
                    if message.get("role") == "assistant"]
        self.assertEqual(reloaded[0]["reasoning"], "I should calculate this first.")
        self.assertEqual(reloaded[-1]["reasoning"], "The calculator confirmed it.")

    def test_verification_failure_feeds_back_and_repairs(self) -> None:
        (self.root / "tests").mkdir()
        (self.root / "tests" / "test_x.py").write_text(
            "import unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test_fail(self): self.assertEqual(1, 2)\n")
        cfg = self.config(verify_command="python3 -m unittest discover -s tests -q",
                          auto_verify=True, max_steps=5)
        agent = Agent(cfg, session=Session.new(cfg.session_dir, "verify flow"))
        agent.llm = FakeLLM([
            ChatResponse("writing", [ToolCall("1", "write_file", json.dumps({
                "path": "app.py", "content": "x = 1\n"}))], {}),
            ChatResponse("done", [], {}),
        ])
        result = agent.run("fix it", ask_user=lambda q, o: "a")
        self.assertIn("VERIFICATION FAILED", result)
        self.assertEqual(agent.task_state.get("verification"), "failed")

    def test_manual_verify_success_sets_green(self) -> None:
        (self.root / "tests").mkdir()
        (self.root / "tests" / "test_x.py").write_text(
            "import unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test_ok(self): self.assertEqual(1, 1)\n")
        events: list[tuple[str, dict]] = []
        agent, _ = self.agent([
            ChatResponse("checking", [ToolCall("1", "verify", "{}")], {}),
            ChatResponse("green", [], {}),
        ], verify_command="python3 -m unittest discover -s tests -q",
           auto_verify=True)
        result = agent.run("verify", emit=lambda kind, data: events.append((kind, data)))
        self.assertEqual(result, "green")
        self.assertTrue(any(kind == "status" and data.get("text") == "Verification passed"
                            for kind, data in events))

    def test_fallback_model_is_used_and_recorded(self) -> None:
        cfg = self.config(model="bad/model", fallback_models=["good/model"])
        agent = Agent(cfg, session=Session.new(cfg.session_dir, "fallback flow"))

        class Flaky:
            def __init__(self, config):
                self.config = config

            def ask(self, *args, **kwargs):
                if self.config.model == "bad/model":
                    raise RuntimeError("down")
                return ChatResponse("fallback answer", [], {"prompt_tokens": 10})

        from unittest.mock import patch
        with patch("my_agent.graph.LLM", Flaky):
            result = agent.run("go")
        self.assertEqual(result, "fallback answer")
        self.assertEqual(agent._active_model, "good/model")

    def test_cancellation_stops_before_next_inference(self) -> None:
        agent, llm = self.agent([
            ChatResponse("a", [ToolCall("1", "calculator",
                                        json.dumps({"expression": "1+1"}))], {}),
            ChatResponse("b", [], {}),
        ])
        result = agent.run("go", cancelled=lambda: True)
        self.assertEqual(result, "Interrupted by user.")
        self.assertEqual(len(llm.calls), 0)

    def test_max_steps_returns_a_summary(self) -> None:
        responses = [ChatResponse(
            "step", [ToolCall(str(i), "calculator",
                              json.dumps({"expression": "1+1"}))], {})
            for i in range(4)]
        agent, llm = self.agent(responses, max_steps=2)
        result = agent.run("go")
        self.assertTrue(result)
        self.assertLessEqual(len(llm.calls), 3)


if __name__ == "__main__":
    unittest.main()
