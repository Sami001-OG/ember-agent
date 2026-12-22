"""Trace stop reasons for terminal provider/model failures (offline)."""

from __future__ import annotations

import json
import os
import re
import socket
import ssl
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from unittest import mock

import httpx

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.llm import (
    ProviderError, StreamCancelled, StreamDeadlineExceeded,
    StreamInterrupted,
)
from my_agent.request_deadline import RequestDeadlineExceeded

from tests.test_deterministic import response

SECRET = "sk-abcdefghijklmnopqrstuvwx123456"
SENTINEL = "exception-text-must-not-stick"


class OutcomeLLM:
    """Scripted provider that returns responses or raises exact exceptions."""

    def __init__(self, outcomes) -> None:
        self.outcomes = deque(outcomes)
        self.calls: list[list] = []
        self.last_retries = 0
        self.retries = 0
        self.last_interrupted_usage: list[dict] = []
        self.last_attempt_diagnostics: list[dict] = []

    def ask(self, messages, tools=None, on_delta=None):
        self.calls.append(list(messages))
        item = self.outcomes.popleft()
        attrs: dict = {}
        if isinstance(item, tuple):
            item, attrs = item
        self.last_retries = 0
        self.last_interrupted_usage = []
        self.last_attempt_diagnostics = []
        for key, value in attrs.items():
            setattr(self, key, value)
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        pass


class ByteStream(httpx.SyncByteStream):
    def __init__(self, *chunks: bytes | Exception) -> None:
        self.chunks = chunks

    def __iter__(self):
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def close(self) -> None:
        pass


OPENAI_OK = (
    b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
    b"data: [DONE]\n\n"
)


class ModelFailureReasonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def make_config(self, **overrides) -> Config:
        values = dict(
            model="tokenrouter/fake-model",
            base_url="https://provider.invalid/v1",
            workdir=self.root,
            session_dir=self.root / ".sessions",
            context_dump_dir=self.root / ".dumps",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            autonomy_mode="auto",
            max_steps=4,
            auto_verify=False,
            auto_compact=False,
            checkpoints=False,
            tracing=True,
            calibrate_effort=False,
            reasoning_effort_auto=False,
            adaptive_planning=False,
            behaviour_probes=False,
            fallback_models=[],
            ai_session_names=False,
        )
        values.update(overrides)
        return Config(**values)

    def scripted_agent(self, outcomes, **overrides):
        agent = Agent(self.make_config(**overrides))
        self.addCleanup(agent.close)
        model = OutcomeLLM(outcomes)
        agent.llm.close()
        agent.llm = agent.context.llm = model
        return agent, model

    def real_agent(self, responses, *, model="tokenrouter/offline", **overrides):
        agent = Agent(self.make_config(
            model=model, api_key="placeholder-credential",
            stream=True, trace_request_cache=True, **overrides))
        self.addCleanup(agent.close)
        queued = iter(responses)
        requests = []

        def send(request):
            requests.append(request)
            item = next(queued)
            if isinstance(item, BaseException):
                raise item
            return item

        agent.llm.client.close()
        agent.llm.client = httpx.Client(transport=httpx.MockTransport(send))
        self.addCleanup(agent.llm.client.close)
        return agent, requests

    def test_only_auth_status_can_trigger_configured_refresh(self):
        for exc, sandbox, expected in (
            (ProviderError(503, "Unauthorized 401 403"), "auto", 0),
            (RuntimeError("401 Unauthorized"), "auto", 0),
            (ProviderError(401, "denied"), "required", 0),
            (ProviderError(401, "denied"), "auto", 1),
            (StreamInterrupted("provider sent an error event", {}, 403), "auto", 1),
        ):
            with self.subTest(exc=exc, sandbox=sandbox):
                agent, _ = self.scripted_agent(
                    [exc], credential_refresh_command="refresh", sandbox=sandbox)
                with mock.patch("my_agent.graph.subprocess.run") as run:
                    with self.assertRaises(type(exc)):
                        agent._ask([], [], None, None)
                    self.assertEqual(run.call_count, expected)

    def trace_rows(self, agent) -> list[dict]:
        path = agent.config.session_dir / f"{agent.session.id}.trace.jsonl"
        return [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines()]

    def finish_row(self, agent) -> dict:
        return next(row for row in reversed(self.trace_rows(agent))
                    if row.get("type") == "finish")

    def assert_failure_row(self, row: dict, expected: str) -> None:
        self.assertEqual(row["outcome"], "error")
        self.assertEqual(row["stop_reason"], expected)
        self.assertRegex(row["stop_reason"], r"^[a-z][a-z0-9_]*$")
        self.assertLessEqual(len(row["stop_reason"]), 80)
        self.assertNotIn(SENTINEL, row["stop_reason"])
        self.assertNotIn(SECRET, row["stop_reason"])
        self.assertNotIn(SECRET, json.dumps(row))

    def run_failure(self, outcome, **overrides) -> tuple[Agent, dict]:
        agent, _ = self.scripted_agent([outcome], **overrides)
        agent.run("Do the task", emit=lambda *_: None)
        return agent, self.finish_row(agent)

    def test_interrupted_stream_uses_bounded_known_reason_codes(self) -> None:
        cases = (
            ("ReadError", "llm_stream_interrupted_read_error"),
            ("missing completion marker",
             "llm_stream_interrupted_missing_completion_marker"),
            ("provider sent an error event",
             "llm_stream_interrupted_provider_error_event"),
            ("only reasoning, no answer or tool calls",
             "llm_stream_interrupted_reasoning_only"),
        )
        for detail, expected in cases:
            with self.subTest(detail=detail):
                error = StreamInterrupted(detail, {"prompt_tokens": 4})
                error.args = (f"LLM stream interrupted: {SENTINEL} {SECRET}",)
                _, row = self.run_failure(error)
                self.assert_failure_row(row, expected)
                self.assertIn("REDACTED", row["detail"])

        unknown = StreamInterrupted(f"{SENTINEL} {SECRET}", {})
        _, row = self.run_failure(unknown)
        self.assert_failure_row(row, "llm_stream_interrupted_other")

        tampered = StreamInterrupted("ReadError", {})
        tampered.reason_code = f"{SECRET} / unexpected value"
        _, row = self.run_failure(tampered)
        self.assert_failure_row(row, "llm_stream_interrupted_other")

    def test_provider_http_status_is_bounded_and_never_uses_exception_text(self) -> None:
        for status in (401, 429, 503):
            with self.subTest(status=status):
                error = ProviderError(status, f"{SENTINEL} {SECRET}")
                _, row = self.run_failure(error)
                self.assert_failure_row(row, f"llm_http_status_{status}")
                self.assertIn("REDACTED", row["detail"])

        for status in ("429 sk-secret", None, True):
            with self.subTest(status=status):
                error = ProviderError(status, f"{SENTINEL} {SECRET}")
                _, row = self.run_failure(error)
                self.assert_failure_row(row, "llm_http_status_unknown")

    def test_transport_and_connection_types_are_classified_safely(self) -> None:
        dns = httpx.ConnectError(f"{SENTINEL} {SECRET}")
        dns.__cause__ = socket.gaierror(socket.EAI_AGAIN,
                                        f"{SENTINEL} {SECRET}")
        tls = httpx.ConnectError(f"{SENTINEL} {SECRET}")
        tls.__cause__ = ssl.SSLError(f"{SENTINEL} {SECRET}")
        cases = (
            (dns, "llm_transport_dns"),
            (tls, "llm_transport_tls"),
            (httpx.ConnectTimeout(f"{SENTINEL} {SECRET}"),
             "llm_transport_connect_timeout"),
            (httpx.PoolTimeout(f"{SENTINEL} {SECRET}"),
             "llm_transport_pool_timeout"),
            (httpx.ConnectError(f"{SENTINEL} {SECRET}"),
             "llm_transport_connect"),
            (httpx.ReadTimeout(f"{SENTINEL} {SECRET}"),
             "llm_transport_read_timeout"),
            (httpx.WriteTimeout(f"{SENTINEL} {SECRET}"),
             "llm_transport_write_timeout"),
            (httpx.RemoteProtocolError(f"{SENTINEL} {SECRET}"),
             "llm_transport_remote_protocol_error"),
            (httpx.TransportError(f"{SENTINEL} {SECRET}"),
             "llm_transport_unknown_transport"),
            (httpx.DecodingError(f"{SENTINEL} {SECRET}"),
             "llm_transport_decoding_error"),
            (httpx.StreamError(f"{SENTINEL} {SECRET}"),
             "llm_transport_stream_error"),
            (socket.gaierror(socket.EAI_AGAIN, f"{SENTINEL} {SECRET}"),
             "llm_transport_dns"),
            (ssl.SSLError(f"{SENTINEL} {SECRET}"), "llm_transport_tls"),
            (TimeoutError(f"{SENTINEL} {SECRET}"), "llm_transport_timeout"),
            (ConnectionError(f"{SENTINEL} {SECRET}"), "llm_transport_connect"),
        )
        for error, expected in cases:
            with self.subTest(error=type(error).__name__, expected=expected):
                _, row = self.run_failure(error)
                self.assert_failure_row(row, expected)

    def test_unexpected_failure_uses_generic_code_and_scrubs_detail(self) -> None:
        class NamedFailure(RuntimeError):
            pass

        error = NamedFailure(f"{SENTINEL} authorization: Bearer {SECRET}")
        _, row = self.run_failure(error)
        self.assert_failure_row(row, "llm_unexpected_error")
        self.assertNotIn("NamedFailure", row["stop_reason"])
        self.assertNotIn(SENTINEL, row["stop_reason"])

    def test_failed_then_recovered_real_stream_retry_clears_failure_reason(self) -> None:
        partial = ByteStream(
            b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
            httpx.ReadError(f"{SENTINEL} {SECRET}"),
        )
        agent, requests = self.real_agent([
            httpx.Response(200, stream=partial),
            httpx.Response(200, stream=ByteStream(OPENAI_OK)),
        ], llm_max_retries=2)
        with mock.patch("my_agent.llm.time.sleep"):
            final = agent.run("Say ok", emit=lambda *_: None)
        self.assertEqual(final, "ok")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(len(requests), 2)
        row = self.finish_row(agent)
        self.assertEqual(row["outcome"], "complete")
        self.assertEqual(row["stop_reason"], "")
        self.assertFalse(row["stop_reason"].startswith("llm_"))
        attempts = [item for item in self.trace_rows(agent)
                    if item.get("type") == "provider_attempt"]
        self.assertEqual([item["stream_reason"] for item in attempts],
                         ["read_error", None])

    def test_error_after_tool_finish_cannot_commit_a_write(self):
        def batch(path, failed):
            call = {"index": 0, "id": "same-id", "type": "function",
                    "function": {"name": "write_file", "arguments": json.dumps(
                        {"path": path, "content": "saved\n"})}}
            event = {"choices": [{"delta": {"tool_calls": [call]},
                                  "finish_reason": "tool_calls"}]}
            body = f"data: {json.dumps(event)}\n\n"
            if failed:
                body += 'data: {"error":{"type":"overloaded_error"}}\n\n'
            return httpx.Response(200, text=body + "data: [DONE]\n\n")

        agent, requests = self.real_agent([
            batch("discarded.txt", True), batch("note.txt", False),
            httpx.Response(200, content=OPENAI_OK),
        ], llm_max_retries=2)
        events = []
        with mock.patch("my_agent.llm.time.sleep"):
            agent.run("Create note.txt with one line.",
                      emit=lambda kind, data: events.append(kind))
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(len(requests), 3)
        self.assertEqual(events.count("tool_start"), 1)
        self.assertFalse((self.root / "discarded.txt").exists())
        self.assertEqual((self.root / "note.txt").read_text(), "saved\n")
        self.assertNotIn(b"discarded.txt", requests[-1].content)

    @mock.patch.dict(os.environ, {"LLM_MAX_RETRIES": ""})
    def test_outage_after_write_retries_only_followup_request(self):
        call = {"index": 0, "id": "write-once", "type": "function",
                "function": {"name": "write_file", "arguments": json.dumps(
                    {"path": "note.txt", "content": "saved\n"})}}
        chunk = {"choices": [{"delta": {"tool_calls": [call]},
                              "finish_reason": "tool_calls"}]}
        agent, requests = self.real_agent([
            httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"),
            *(httpx.Response(status, json={"error": {"message": "busy"}})
              for status in (429, 502, 429, 503)),
            httpx.Response(200, content=OPENAI_OK),
        ], model="tokenrouter/deepseek/deepseek-v4.1-flash-1214-free",
            base_url="https://api.tokenrouter.com/v1")
        events = []
        now = time.monotonic()

        def advance(seconds):
            nonlocal now
            now += seconds

        with mock.patch("my_agent.llm.time", wraps=time) as clock:
            clock.monotonic.side_effect = lambda: now
            clock.sleep.side_effect = advance
            agent.run("Create note.txt with one line.",
                      emit=lambda kind, data: events.append(kind))
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(len(requests), 6)
        self.assertEqual(events.count("tool_start"), 1)
        self.assertEqual((self.root / "note.txt").read_text(), "saved\n")
        self.assertEqual(len({req.content for req in requests[1:]}), 1)
        history = json.loads(requests[-1].content)["messages"]
        self.assertEqual([m["tool_call_id"] for m in history if m["role"] == "tool"],
                         ["write-once"])

    def test_failed_then_recovered_overflow_retry_clears_failure_reason(self) -> None:
        error = RuntimeError(f"maximum context length exceeded {SENTINEL} {SECRET}")
        agent, model = self.scripted_agent([error, response("recovered")])
        with mock.patch("my_agent.graph.LLM", return_value=model):
            final = agent.run("Do the task", emit=lambda *_: None)
        self.assertEqual(final, "recovered")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(len(model.calls), 2)
        row = self.finish_row(agent)
        self.assertEqual(row["outcome"], "complete")
        self.assertEqual(row["stop_reason"], "")

    def test_real_http_failure_records_status_and_scrubs_detail(self) -> None:
        failure = ByteStream(
            b'{"error":{"message":"' + SENTINEL.encode() + b" " +
            SECRET.encode() + b'"}}')
        agent, requests = self.real_agent(
            [httpx.Response(429, stream=failure, headers={"Retry-After": "60"})],
            llm_max_retries=2)
        agent.run("Say ok", emit=lambda *_: None)
        self.assertEqual(len(requests), 1)
        row = self.finish_row(agent)
        self.assert_failure_row(row, "llm_http_status_429")
        self.assertIn("REDACTED", row["detail"])

    def test_timeout_and_cancel_precedence_is_preserved(self) -> None:
        cases = (
            (RequestDeadlineExceeded(1.5), "timeout", "provider request time"),
            (StreamDeadlineExceeded("turn time reached"), "timeout", "turn time"),
            (StreamCancelled("cancelled"), "cancelled", ""),
        )
        for error, outcome, stop_reason in cases:
            with self.subTest(error=type(error).__name__):
                agent, _ = self.scripted_agent([error])
                agent.run("Do the task", emit=lambda *_: None)
                self.assertEqual(agent.outcome, outcome)
                row = self.finish_row(agent)
                self.assertEqual(row["outcome"], outcome)
                self.assertEqual(row["stop_reason"], stop_reason)
                self.assertFalse(row["stop_reason"].startswith("llm_"))

    def test_partial_usage_and_retries_survive_final_failure(self) -> None:
        error = ProviderError(502, f"{SENTINEL} {SECRET}")
        attrs = {
            "last_retries": 2,
            "last_interrupted_usage": [{"prompt_tokens": 7,
                                        "completion_tokens": 3}],
            "last_attempt_diagnostics": [{
                "attempt": 1, "kind": "provider_error", "status": 502,
                "seconds": 0.1, "stream_reason": None,
            }],
        }
        agent, _ = self.scripted_agent([(error, attrs)])
        agent.run("Do the task", emit=lambda *_: None)
        row = self.finish_row(agent)
        self.assert_failure_row(row, "llm_http_status_502")
        receipt = agent.session.ui_turns()[-1]
        self.assertEqual(receipt["outcome"], "error")
        self.assertEqual(receipt["tokens"], 10)
        self.assertIsNone(receipt["output_tokens_per_second"])
        interrupted = [item for item in self.trace_rows(agent)
                       if item.get("type") == "model_interrupted"]
        self.assertEqual(len(interrupted), 1)
        self.assertEqual(interrupted[0]["attempts"], 1)
        self.assertEqual(interrupted[0]["failed_retries"], 2)

    def test_stop_reason_codes_are_stable_ascii_tokens(self) -> None:
        samples = (
            ProviderError(500, SENTINEL),
            StreamInterrupted("ReadError", {}),
            httpx.ConnectError(SENTINEL),
            RuntimeError(SENTINEL),
        )
        for error in samples:
            with self.subTest(error=type(error).__name__):
                _, row = self.run_failure(error)
                self.assertEqual(row["outcome"], "error")
                self.assertRegex(row["stop_reason"], r"^[a-z][a-z0-9_]*$")
                self.assertTrue(re.fullmatch(r"llm_[a-z0-9_]+",
                                            row["stop_reason"]))


if __name__ == "__main__":
    unittest.main()
