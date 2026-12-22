"""Reliability-first outage recovery for the exact TokenRouter 1214-free route."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import httpx

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.llm import (
    LLM, ProviderError, StreamCancelled, StreamDeadlineExceeded,
    StreamInterrupted, StreamOutput, retry_attempt_ceiling,
)
from my_agent.request_deadline import RequestDeadlineExceeded

ROUTE = "tokenrouter/deepseek/deepseek-v4.1-flash-1214-free"
OTHER_ROUTE = "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free"
BASE_URL = "https://api.tokenrouter.com/v1"
OK_PAYLOAD = {
    "choices": [{"message": {"content": "ok", "tool_calls": []},
                 "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1},
}
SSE_OK = (
    b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
    b"data: [DONE]\n\n"
)


@contextmanager
def clean_retry_env():
    with mock.patch.dict(os.environ):
        os.environ.pop("LLM_MAX_RETRIES", None)
        yield


class OutageRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def make_config(self, *, model: str = ROUTE, **overrides) -> Config:
        values = dict(
            model=model,
            base_url=BASE_URL,
            api_key="placeholder-credential",
            workdir=self.root,
            session_dir=self.root / ".sessions",
            context_dump_dir=self.root / ".dumps",
            memory_file=self.root / "memory.json",
            permissions_file=self.root / "permissions.json",
            goals_file=self.root / "goals.json",
            stream=False,
        )
        values.update(overrides)
        return Config(**values)

    def make_llm(self, handler, *, config: Config | None = None,
                 on_delta=None) -> LLM:
        llm = LLM(config or self.make_config())
        llm.client.close()
        llm.client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(llm.close)
        return llm

    def test_ceiling_is_six_only_for_exact_unconfigured_route(self) -> None:
        with clean_retry_env():
            config = self.make_config()
            self.assertEqual(config.llm_max_retries, 3)
            self.assertEqual(retry_attempt_ceiling(config), 6)
            self.assertEqual(retry_attempt_ceiling(self.make_config(
                base_url="https://provider.invalid/v1")), 3)
            self.assertEqual(
                retry_attempt_ceiling(self.make_config(model=OTHER_ROUTE)), 3)
            self.assertEqual(retry_attempt_ceiling(self.make_config(
                model="opencode-zen/deepseek-v4.1-flash-free")), 3)
            self.assertEqual(retry_attempt_ceiling(self.make_config(
                model="tokenrouter/deepseek/deepseek-v4.1-flash-1214")), 3)

    def test_explicit_limits_cap_including_explicit_three_via_env(self) -> None:
        for value in (1, 2, 3):
            with self.subTest(direct=value), clean_retry_env():
                config = self.make_config(llm_max_retries=value)
                self.assertEqual(config.llm_max_retries, value)
                self.assertEqual(retry_attempt_ceiling(config), value)
        for raw, expected in (("1", 1), ("2", 2), ("3", 3), ("8", 8)):
            with self.subTest(env=raw), clean_retry_env():
                with mock.patch.dict(os.environ, {"LLM_MAX_RETRIES": raw}):
                    config = self.make_config()
                self.assertEqual(config.llm_max_retries, expected)
                self.assertEqual(retry_attempt_ceiling(config), expected)
        with clean_retry_env():
            config = self.make_config()
            from dataclasses import replace
            self.assertEqual(
                retry_attempt_ceiling(replace(config, model=ROUTE)), 6)
            self.assertEqual(
                retry_attempt_ceiling(replace(
                    self.make_config(llm_max_retries=2), model=ROUTE)), 2)

    def test_recovers_from_429_502_503_504_and_presend_connection_fault(self) -> None:
        outcomes = [
            httpx.Response(429, json={"error": {"message": "busy"}}),
            httpx.Response(502, json={"error": {"message": "proxy"}}),
            httpx.Response(503, json={"error": {"message": "overloaded"}}),
            httpx.Response(504, json={"error": {"message": "timeout"}}),
            httpx.ConnectTimeout("connect timed out before send"),
            httpx.Response(200, json=OK_PAYLOAD),
        ]
        calls = []

        def handler(request):
            calls.append(request)
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with clean_retry_env():
            llm = self.make_llm(handler, config=self.make_config())
        with mock.patch("my_agent.llm.time.sleep") as sleep:
            result = llm.ask([{"role": "user", "content": "hi"}], [], None)
        self.assertEqual(result.content, "ok")
        self.assertEqual(len(calls), 6)
        self.assertEqual(llm.retries, 5)
        self.assertEqual(sleep.call_count, 5)
        delays = [call.args[0] for call in sleep.call_args_list]
        for delay, minimum in zip(delays, (3.0, 6.0, 12.0, 24.0, 30.0)):
            self.assertGreaterEqual(delay, minimum)
            self.assertLessEqual(delay, 30.0)
        self.assertLessEqual(sum(delays), 90.0)
        self.assertEqual(len({request.content for request in calls}), 1)

    def test_presend_connection_faults_exhaust_at_six(self) -> None:
        for fault in (httpx.ConnectError("dns"),
                      httpx.ConnectTimeout("connect"),
                      httpx.PoolTimeout("pool")):
            with self.subTest(fault=type(fault).__name__), clean_retry_env():
                calls = []

                def handler(request, fault=fault):
                    calls.append(request)
                    raise fault

                llm = self.make_llm(handler, config=self.make_config())
                with mock.patch("my_agent.llm.time.sleep"):
                    with self.assertRaises(type(fault)):
                        llm.ask([{"role": "user", "content": "hi"}], [], None)
                self.assertEqual(len(calls), 6)

    def test_server_hints_are_respected_and_over_30_is_not_resent(self) -> None:
        calls = []

        def hinted(request):
            calls.append(request)
            if len(calls) == 1:
                return httpx.Response(
                    429, json={"error": {"message": "busy"}},
                    headers={"retry-after": "10"})
            return httpx.Response(200, json=OK_PAYLOAD)

        with clean_retry_env():
            llm = self.make_llm(hinted, config=self.make_config())
        with mock.patch("my_agent.llm.time.sleep") as sleep:
            llm.ask([{"role": "user", "content": "hi"}], [], None)
        self.assertGreaterEqual(sleep.call_args.args[0], 10.0)
        self.assertLessEqual(sleep.call_args.args[0], 30.0)

        calls.clear()

        def too_long(request):
            calls.append(request)
            return httpx.Response(
                429, json={"error": {"message": "busy"}},
                headers={"retry-after": "31"})

        with clean_retry_env():
            llm = self.make_llm(too_long, config=self.make_config())
        with mock.patch("my_agent.llm.time.sleep") as sleep:
            with self.assertRaises(ProviderError):
                llm.ask([{"role": "user", "content": "hi"}], [], None)
        self.assertEqual(len(calls), 1)
        sleep.assert_not_called()

    def test_cumulative_sleep_budget_is_bounded(self) -> None:
        calls = []

        def slow(request):
            calls.append(request)
            return httpx.Response(
                429, json={"error": {"message": "busy"}},
                headers={"retry-after": "30"})

        with clean_retry_env():
            llm = self.make_llm(slow, config=self.make_config())
        with mock.patch("my_agent.llm.time.sleep") as sleep:
            with self.assertRaises(ProviderError):
                llm.ask([{"role": "user", "content": "hi"}], [], None)
        delays = [call.args[0] for call in sleep.call_args_list]
        self.assertLessEqual(sum(delays), 90.0)
        self.assertGreaterEqual(len(calls), 3)
        self.assertLessEqual(len(calls), 6)

    def test_short_remaining_budget_does_not_shorten_retry_after(self):
        hints = iter([30, 30, 25, 20])

        def handler(request):
            return httpx.Response(429, headers={"Retry-After": str(next(hints))})

        with clean_retry_env(), mock.patch("my_agent.llm.random.uniform", return_value=0), \
                mock.patch("my_agent.llm.time.sleep") as sleep:
            with self.assertRaises(ProviderError):
                self.make_llm(handler).ask([{"role": "user", "content": "hi"}])
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [30, 30, 25])

    def test_billing_rejection_and_unknown_envelope_are_not_outages(self):
        for status, code, attempts in ((429, "insufficient_quota", 1),
                                       (200, "unrecognized_problem", 3)):
            with self.subTest(code=code), clean_retry_env():
                calls = []

                def handler(request):
                    calls.append(request)
                    return httpx.Response(status, json={"error": {"code": code}})

                with mock.patch("my_agent.llm.time.sleep"):
                    with self.assertRaises(ProviderError):
                        self.make_llm(handler).ask([{"role": "user", "content": "hi"}])
                self.assertEqual(len(calls), attempts)

    def test_non_outage_errors_keep_base_three_attempts(self) -> None:
        cases = (
            (500, 3, True),
            (400, 1, False),
            (401, 1, False),
            (402, 1, False),
        )
        for status, expected_calls, retried in cases:
            with self.subTest(status=status), clean_retry_env():
                calls = []

                def handler(request, status=status):
                    calls.append(request)
                    return httpx.Response(status, json={
                        "error": {"message": "provider error"}})

                llm = self.make_llm(handler, config=self.make_config())
                with mock.patch("my_agent.llm.time.sleep") as sleep:
                    with self.assertRaises(ProviderError):
                        llm.ask([{"role": "user", "content": "hi"}], [], None)
                self.assertEqual(len(calls), expected_calls)
                if retried:
                    self.assertEqual(sleep.call_count, expected_calls - 1)
                else:
                    sleep.assert_not_called()

    def test_malformed_body_is_not_extended_past_base_three(self) -> None:
        calls = []

        def handler(request):
            calls.append(request)
            return httpx.Response(200, json={"choices": []})

        with clean_retry_env():
            llm = self.make_llm(handler, config=self.make_config())
        with mock.patch("my_agent.llm.time.sleep"):
            with self.assertRaises(ProviderError):
                llm.ask([{"role": "user", "content": "hi"}], [], None)
        self.assertEqual(len(calls), 3)

    def test_ambiguous_stream_keeps_base_three_but_rate_limit_envelope_extends(self) -> None:
        ambiguous = b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
        calls = []

        def incomplete(request):
            calls.append(request)
            return httpx.Response(200, content=ambiguous)

        with clean_retry_env():
            llm = self.make_llm(incomplete, config=self.make_config(
                stream=True))
        with mock.patch("my_agent.llm.time.sleep"):
            with self.assertRaises(StreamInterrupted):
                llm.ask([{"role": "user", "content": "hi"}], [],
                        lambda piece: None)
        self.assertEqual(len(calls), 3)

        calls.clear()
        envelope = b'data: {"error":{"type":"rate_limit_error","message":"busy"}}\n\n'

        def limited(request):
            calls.append(request)
            return httpx.Response(200, content=envelope)

        with clean_retry_env():
            llm = self.make_llm(limited, config=self.make_config(stream=True))
        with mock.patch("my_agent.llm.time.sleep"):
            with self.assertRaises(StreamInterrupted):
                llm.ask([{"role": "user", "content": "hi"}], [],
                        lambda piece: None)
        self.assertEqual(len(calls), 6)

    def test_explicit_limits_control_actual_retries(self) -> None:
        for raw, expected in (("1", 1), ("2", 2), ("3", 3)):
            with self.subTest(env=raw), clean_retry_env():
                calls = []

                def handler(request, calls=calls):
                    calls.append(request)
                    return httpx.Response(429, json={"error": {"message": "busy"}})

                with mock.patch.dict(os.environ, {"LLM_MAX_RETRIES": raw}):
                    config = self.make_config()
                llm = self.make_llm(handler, config=config)
                with mock.patch("my_agent.llm.time.sleep"):
                    with self.assertRaises(ProviderError):
                        llm.ask([{"role": "user", "content": "hi"}], [], None)
                self.assertEqual(len(calls), expected)

    def test_request_deadline_and_cancellation_are_not_retried(self) -> None:
        calls = []

        def deadline_handler(request):
            calls.append(request)
            raise RequestDeadlineExceeded(1.5)

        with clean_retry_env():
            llm = self.make_llm(deadline_handler, config=self.make_config())
        with mock.patch("my_agent.llm.time.sleep") as sleep:
            with self.assertRaises(RequestDeadlineExceeded):
                llm.ask([{"role": "user", "content": "hi"}], [], None)
        self.assertEqual(len(calls), 1)
        sleep.assert_not_called()

        for flag, error_type in (("cancelled", StreamCancelled),
                                 ("expired", StreamDeadlineExceeded)):
            with self.subTest(flag=flag), clean_retry_env():
                calls.clear()
                state = {"cancelled": False, "expired": False}

                def handler(request, flag=flag, state=state):
                    calls.append(request)
                    state[flag] = True
                    return httpx.Response(503, json={"error": {"message": "busy"}})

                llm = self.make_llm(handler, config=self.make_config(stream=True))
                control = StreamOutput(
                    publish=lambda piece: None,
                    reset=lambda: None,
                    cancelled=lambda: state["cancelled"],
                    expired=lambda: state["expired"],
                )
                with mock.patch("my_agent.llm.time.sleep") as sleep:
                    with self.assertRaises(error_type):
                        llm.ask([{"role": "user", "content": "hi"}], [],
                                control)
                self.assertEqual(len(calls), 1)
                sleep.assert_not_called()

    def test_committed_tool_write_is_not_rerun_during_followup_outage(self) -> None:
        tool_call = {
            "index": 0, "id": "write-once", "type": "function",
            "function": {"name": "write_file",
                         "arguments": json.dumps(
                             {"path": "note.txt", "content": "saved\n"})},
        }
        chunk = {"choices": [{"delta": {"tool_calls": [tool_call]},
                              "finish_reason": "tool_calls"}]}
        outcomes = [
            httpx.Response(
                200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"),
            httpx.Response(502, json={"error": {"message": "proxy"}}),
            httpx.Response(429, json={"error": {"message": "busy"}}),
            httpx.Response(200, content=SSE_OK),
        ]
        requests = []

        def handler(request):
            requests.append(request)
            return outcomes.pop(0)

        with clean_retry_env():
            config = self.make_config(
                stream=True, autonomy_mode="auto", max_steps=4,
                auto_verify=False, auto_compact=False, checkpoints=False,
                tracing=True, calibrate_effort=False,
                reasoning_effort_auto=False, adaptive_planning=False,
                behaviour_probes=False, fallback_models=[],
                ai_session_names=False,
            )
            agent = Agent(config)
        self.addCleanup(agent.close)
        agent.llm.client.close()
        agent.llm.client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(agent.llm.client.close)
        events = []
        with mock.patch("my_agent.llm.time.sleep"):
            agent.run("Create note.txt with one line.",
                      emit=lambda kind, data: events.append(kind))
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(len(requests), 4)
        self.assertEqual(events.count("tool_start"), 1)
        self.assertEqual((self.root / "note.txt").read_text(), "saved\n")
        self.assertEqual(
            len({request.content for request in requests[1:]}), 1)
        history = json.loads(requests[-1].content)["messages"]
        self.assertEqual(
            [m["tool_call_id"] for m in history if m["role"] == "tool"],
            ["write-once"])


if __name__ == "__main__":
    unittest.main()
