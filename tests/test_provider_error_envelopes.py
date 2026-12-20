"""Offline HTTPX MockTransport tests for provider errors returned with HTTP 200."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import httpx

from my_agent.config import Config
from my_agent.graph import _context_overflow
from my_agent.llm import (
    LLM, StreamCancelled, StreamInterrupted, StreamOutput,
    _numeric_http_status,
)


MESSAGES = [{"role": "user", "content": "test"}]
OPENAI_OK = (
    'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)
ANTHROPIC_OK = (
    'data: {"type":"message_start","message":{"usage":{"input_tokens":5}}}\n\n'
    'data: {"type":"content_block_start","index":0,'
    '"content_block":{"type":"text","text":""}}\n\n'
    'data: {"type":"content_block_delta","index":0,'
    '"delta":{"type":"text_delta","text":"ok"}}\n\n'
    'data: {"type":"content_block_stop","index":0}\n\n'
    'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n'
    'data: {"type":"message_stop"}\n\n'
)
RESPONSES_OK_SSE = (
    'data: {"type":"response.completed","response":{"id":"resp_ok",'
    '"status":"completed","output":[{"type":"message","content":'
    '[{"type":"output_text","text":"ok"}]}],'
    '"usage":{"input_tokens":3,"output_tokens":1}}}\n\n'
    "data: [DONE]\n\n"
)


def sse(*events: dict) -> str:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


class ProviderErrorEnvelopeTests(unittest.TestCase):
    def provider(self, model="tokenrouter/offline", *responses, attempts=2,
                 stream=True, **settings):
        options = dict(
            model=model,
            api_key="placeholder-credential",
            base_url="https://provider.invalid/v1",
            llm_max_retries=attempts,
            stream=stream,
        )
        options.update(settings)
        llm = LLM(Config(**options))
        llm.client.close()
        queued = list(responses)
        requests = []

        def send(request):
            requests.append(request)
            item = queued.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        llm.client = httpx.Client(transport=httpx.MockTransport(send))
        self.addCleanup(llm.close)
        return llm, requests

    def test_http_200_json_and_sse_permanent_types_do_not_retry(self):
        cases = (
            ("authentication_error", "novel_gateway_auth_code", 401),
            ("permission_error", "novel_gateway_permission_code", 403),
            ("invalid_request_error", "novel_gateway_request_code", 400),
            ("invalid_parameter", "novel_gateway_parameter_code", 400),
        )
        error_payload = {
            "type": "ignored",
            "code": "ignored",
            "message": "rejected placeholder-credential",
            "secret": "must-not-appear",
        }
        for transport in ("json", "sse"):
            for error_type, code, expected in cases:
                with self.subTest(transport=transport, error_type=error_type):
                    error = {**error_payload, "type": error_type, "code": code}
                    tools = [{
                        "id": "call-1", "type": "function",
                        "function": {"name": "write_file",
                                     "arguments": '{"path":"must-not-run"}'},
                    }]
                    usage = {
                        "prompt_tokens": 9, "completion_tokens": 2,
                        "private-diagnostic": 123, "reasoning_tokens": {"value": 42},
                        "secret_token": "must-not-appear", "flag": True,
                    }
                    if transport == "json":
                        payload = {
                            "error": error,
                            "choices": [{
                                "message": {"content": "must-not-accept",
                                            "tool_calls": tools},
                                "finish_reason": "tool_calls",
                            }],
                            "usage": usage,
                            "debug": "must-not-appear",
                        }
                        response = httpx.Response(200, json=payload)
                    else:
                        event = {
                            "error": error,
                            "choices": [{
                                "delta": {"content": "must-not-accept",
                                          "tool_calls": tools},
                                "finish_reason": "tool_calls",
                            }],
                            "usage": usage,
                            "debug": "must-not-appear",
                        }
                        response = httpx.Response(200, text=sse(event))
                    llm, requests = self.provider(
                        "tokenrouter/offline", response, attempts=2,
                        stream=True)
                    with patch("my_agent.llm.time.sleep") as sleep:
                        with self.assertRaises(StreamInterrupted) as caught:
                            llm.ask(
                                MESSAGES,
                                on_delta=(lambda _piece: None)
                                if transport == "sse" else None,
                            )
                    exc = caught.exception
                    self.assertEqual(exc.status, expected)
                    self.assertEqual(exc.reason_code, "provider_error_event")
                    self.assertFalse(exc.retryable)
                    self.assertEqual(len(requests), 1)
                    self.assertEqual(llm.last_retries, 0)
                    sleep.assert_not_called()
                    self.assertEqual(
                        llm.last_interrupted_usage,
                        [{"prompt_tokens": 9, "completion_tokens": 2}],
                    )
                    rendered = str(exc)
                    self.assertIn("REDACTED", rendered)
                    self.assertIn(f"HTTP {expected}", rendered)
                    self.assertNotIn(code, rendered)
                    for leaked in (
                        "placeholder-credential", "must-not-appear",
                        "must-not-accept", "must-not-run", "secret_token",
                    ):
                        self.assertNotIn(leaked, rendered)
                    self.assertNotIn("must-not-appear",
                                     json.dumps(llm.last_attempt_diagnostics))

    def test_envelope_suppresses_arbitrary_type_code_and_message(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                payload = {
                    "error": {
                        "type": "arbitrary_private_type",
                        "code": "arbitrary-private-code",
                        "message": "private-diagnostic 401 Unauthorized",
                    },
                    "usage": {"prompt_tokens": 17, "completion_tokens": 2},
                    "choices": [{"message": {"content": "discard"},
                                 "finish_reason": "stop"}],
                }
                bad = (httpx.Response(200, text=sse(payload)) if stream
                       else httpx.Response(200, json=payload))
                llm, requests = self.provider(
                    "tokenrouter/offline", bad, bad, attempts=2)
                with patch("my_agent.llm.time.sleep"):
                    with self.assertRaises(StreamInterrupted) as caught:
                        llm.ask(
                            MESSAGES,
                            on_delta=(lambda _piece: None) if stream else None)
                rendered = str(caught.exception)
                self.assertEqual(caught.exception.status, 502)
                self.assertIn("HTTP 502", rendered)
                self.assertIn("unknown_error", rendered)
                self.assertIn("REDACTED", rendered)
                for leaked in (
                    "private-diagnostic", "arbitrary_private_type",
                    "arbitrary-private-code", "401", "Unauthorized",
                ):
                    self.assertNotIn(leaked, rendered)
                self.assertEqual(len(requests), 2)
                self.assertEqual(llm.last_retries, 1)
                self.assertEqual(llm.last_interrupted_usage[0]["prompt_tokens"],
                                 17)

    def test_insufficient_quota_is_billing_and_not_retried(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                error = {
                    "type": "insufficient_quota",
                    "code": "insufficient_quota",
                    "message": "You exceeded your current quota billing details",
                }
                payload = {"error": error, "status": "429"}
                bad = (httpx.Response(200, text=sse(payload)) if stream
                       else httpx.Response(200, json=payload))
                llm, requests = self.provider(
                    "tokenrouter/offline", bad, attempts=2)
                with patch("my_agent.llm.time.sleep") as sleep:
                    with self.assertRaises(StreamInterrupted) as caught:
                        llm.ask(
                            MESSAGES,
                            on_delta=(lambda _piece: None) if stream else None)
                self.assertEqual(caught.exception.status, 402)
                self.assertEqual(caught.exception.reason_code,
                                 "provider_error_event")
                self.assertFalse(caught.exception.retryable)
                self.assertEqual(len(requests), 1)
                sleep.assert_not_called()
                rendered = str(caught.exception)
                self.assertIn("HTTP 402", rendered)
                self.assertIn("insufficient_quota", rendered)
                self.assertNotIn("billing details", rendered)

    def test_response_event_dot_names_and_non_ascii_numeric_codes(self):
        for event_type in ("response.failed", "response.cancelled"):
            with self.subTest(event_type=event_type):
                llm, requests = self.provider(
                    "openai/gpt-6.1-sol",
                    httpx.Response(200, text=sse({"type": event_type})),
                    attempts=1, llm_transport="responses", stream=True)
                with self.assertRaises(StreamInterrupted) as caught:
                    llm.ask(MESSAGES, on_delta=lambda _piece: None)
                self.assertEqual(caught.exception.status, 502)
                self.assertTrue(caught.exception.retryable)
                self.assertEqual(len(requests), 1)

        for value in ("٤٠١", "４０１", "²²²", "4²1"):
            with self.subTest(non_ascii=value):
                self.assertIsNone(_numeric_http_status(value))
        self.assertEqual(_numeric_http_status("429"), 429)
        llm, requests = self.provider(
            "tokenrouter/offline",
            httpx.Response(200, json={
                "error": {"type": "unknown", "code": "٤٠١"}}),
            attempts=1, stream=False)
        with self.assertRaises(StreamInterrupted) as caught:
            llm.ask(MESSAGES)
        self.assertEqual(caught.exception.status, 502)
        self.assertEqual(len(requests), 1)

    def test_sse_error_after_partial_output_discards_tools_and_keeps_usage(self):
        body = sse(
            {"choices": [{"delta": {"content": "old answer"}}]},
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "id": "draft-call",
                "function": {"name": "write_file",
                             "arguments": '{"path":"discard.txt"}'},
            }]}}]},
            {"usage": {"prompt_tokens": 5, "completion_tokens": 2}},
            {
                "type": "error",
                "error": {
                    "type": "rate_limit_error",
                    "code": "novel_gateway_rate_code",
                    "message": "slow down",
                },
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "prompt_tokens_details": {"cached_tokens": 4},
                    "secret_token": "must-not-appear",
                    "flag": True,
                },
                "choices": [{"delta": {
                    "content": "bad text",
                    "tool_calls": [{
                        "index": 0, "id": "bad-call",
                        "function": {"name": "write_file",
                                     "arguments": '{"path":"bad.txt"}'},
                    }],
                }}],
                "debug": "must-not-appear",
            },
        )
        llm, requests = self.provider(
            "tokenrouter/offline",
            httpx.Response(200, text=body),
            httpx.Response(200, text=OPENAI_OK),
            attempts=2,
            trace_request_cache=True,
        )
        visible = []
        with patch("my_agent.llm.time.sleep"):
            result = llm.ask(MESSAGES, on_delta=StreamOutput(
                visible.append, lambda: visible.append("<reset>")))
        self.assertEqual(result.content, "ok")
        self.assertEqual(result.tool_calls, [])
        self.assertEqual("".join(visible).split("<reset>")[-1], "ok")
        self.assertNotIn("old answer", result.content)
        self.assertEqual(len(requests), 2)
        self.assertEqual(llm.last_retries, 1)
        self.assertEqual(llm.last_interrupted_usage, [{
            "prompt_tokens": 7,
            "completion_tokens": 3,
            "cached_tokens": 4,
        }])
        self.assertEqual(llm.last_attempt_diagnostics[0]["kind"],
                         "interrupted_response")
        self.assertEqual(llm.last_attempt_diagnostics[0]["stream_reason"],
                         "provider_error_event")
        self.assertNotIn("must-not-appear",
                         json.dumps(llm.last_attempt_diagnostics))

    def test_rate_limit_and_overload_envelopes_retry_across_transports(self):
        channels = (
            (
                "chat-json", "tokenrouter/offline", False,
                httpx.Response(200, json={
                    "error": {"type": "rate_limit_error",
                              "code": "novel_rate_code",
                              "message": "rate limited"},
                    "usage": {"prompt_tokens": 4},
                }),
                httpx.Response(200, json={
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 4},
                }),
                429,
            ),
            (
                "chat-sse", "tokenrouter/offline", True,
                httpx.Response(200, text=sse({
                    "type": "error",
                    "error": {"type": "invalid_request_error",
                              "code": "overloaded_error",
                              "message": "overloaded"},
                    "usage": {"prompt_tokens": 4},
                })),
                httpx.Response(200, text=OPENAI_OK),
                503,
            ),
            (
                "anthropic-sse", "anthropic/offline", True,
                httpx.Response(200, text=sse({
                    "type": "error",
                    "error": {"type": "overloaded_error",
                              "code": "novel_overload_code"},
                    "usage": {"input_tokens": 6},
                })),
                httpx.Response(200, text=ANTHROPIC_OK),
                503,
            ),
            (
                "anthropic-json", "anthropic/offline", False,
                httpx.Response(200, json={
                    "type": "error",
                    "error": {"type": "overloaded_error",
                              "code": "novel_overload_code",
                              "message": "overloaded"},
                    "usage": {"input_tokens": 6, "output_tokens": 1},
                }),
                httpx.Response(200, json={
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn", "usage": {},
                }),
                503,
            ),
            (
                "responses-json", "openai/gpt-6.1-sol", False,
                httpx.Response(200, json={
                    "id": "resp_fail", "status": "failed",
                    "error": {"code": "overloaded_error",
                              "message": "overloaded",
                              "error": {"type": "server_error"}},
                    "usage": {"input_tokens": 8, "output_tokens": 2},
                }),
                httpx.Response(200, json={
                    "id": "resp_ok", "status": "completed",
                    "output": [{"type": "message", "content": [
                        {"type": "output_text", "text": "ok"}]}],
                    "usage": {"input_tokens": 8, "output_tokens": 2},
                }),
                503,
            ),
        )
        for name, model, streaming, failure, success, expected in channels:
            with self.subTest(channel=name):
                settings = {"llm_transport": "responses"} if name.startswith(
                    "responses") else {}
                llm, requests = self.provider(
                    model, failure, success, attempts=2, stream=streaming,
                    trace_request_cache=True, **settings)
                with patch("my_agent.llm.time.sleep") as sleep:
                    result = llm.ask(
                        MESSAGES,
                        on_delta=(lambda _piece: None) if streaming else None,
                    )
                self.assertEqual(result.content, "ok")
                self.assertEqual(len(requests), 2)
                self.assertEqual(llm.last_retries, 1)
                self.assertEqual(sleep.call_count, 1)
                self.assertEqual(llm.last_attempt_diagnostics[0]["kind"],
                                 "interrupted_response")
                self.assertEqual(llm.last_attempt_diagnostics[0]["status"],
                                 expected)
                self.assertEqual(llm.last_attempt_diagnostics[0]["stream_reason"],
                                 "provider_error_event")
                self.assertEqual(llm.last_attempt_diagnostics[1]["kind"],
                                 "completed")
                self.assertEqual(
                    llm.last_interrupted_usage[0].get("prompt_tokens"),
                    6 if name.startswith("anthropic") else (
                        8 if name.startswith("responses") else 4),
                )
                self.assertEqual(result.content == "ok", True)

    def test_rate_limit_retry_is_bounded_and_honours_retry_after(self):
        failure = httpx.Response(200, text=sse({
            "type": "error",
            "error": {"type": "rate_limit_error", "code": "novel_code"},
            "usage": {"prompt_tokens": 2},
        }))
        llm, requests = self.provider(
            "tokenrouter/offline", failure, failure, failure, attempts=3)
        with patch("my_agent.llm.time.sleep") as sleep:
            with self.assertRaises(StreamInterrupted) as caught:
                llm.ask(MESSAGES, on_delta=lambda _piece: None)
        self.assertEqual(caught.exception.status, 429)
        self.assertTrue(caught.exception.retryable)
        self.assertEqual(len(requests), 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(llm.last_retries, 2)
        self.assertEqual(llm.last_interrupted_usage, [
            {"prompt_tokens": 2}, {"prompt_tokens": 2}, {"prompt_tokens": 2},
        ])

        for label, response in (
            ("header", httpx.Response(
                200, headers={"Retry-After": "31"}, json={
                    "error": {"type": "rate_limit_error",
                              "code": "novel_code"},
                })),
            ("body", httpx.Response(200, json={
                "error": {"type": "overloaded_error", "code": "novel_code"},
                "retry_after_ms": 60_000,
            })),
        ):
            with self.subTest(retry_after=label), patch(
                    "my_agent.llm.time.sleep") as sleep:
                llm, requests = self.provider(
                    "tokenrouter/offline", response, attempts=2, stream=False)
                with self.assertRaises(StreamInterrupted) as caught:
                    llm.ask(MESSAGES)
                self.assertEqual(caught.exception.retry_after,
                                 31 if label == "header" else 60)
                self.assertFalse(caught.exception.retryable)
                self.assertEqual(len(requests), 1)
                sleep.assert_not_called()

    def test_unknown_error_envelope_uses_conservative_502_bounded_retry(self):
        for transport in ("json", "sse"):
            with self.subTest(transport=transport):
                if transport == "json":
                    failure = httpx.Response(200, json={
                        "error": {"type": "mystery_gateway_failure",
                                  "code": "brand_new_code",
                                  "message": "opaque failure"},
                    })
                else:
                    failure = httpx.Response(200, text=sse({
                        "type": "error",
                        "error": {"type": "mystery_gateway_failure",
                                  "code": "brand_new_code",
                                  "message": "opaque failure"},
                    }))
                llm, requests = self.provider(
                    "tokenrouter/offline", failure, failure, attempts=2)
                with patch("my_agent.llm.time.sleep") as sleep:
                    with self.assertRaises(StreamInterrupted) as caught:
                        llm.ask(
                            MESSAGES,
                            on_delta=(lambda _piece: None)
                            if transport == "sse" else None,
                        )
                self.assertEqual(caught.exception.status, 502)
                self.assertTrue(caught.exception.retryable)
                self.assertEqual(len(requests), 2)
                self.assertEqual(llm.last_retries, 1)
                self.assertEqual(sleep.call_count, 1)

    def test_responses_failed_event_nested_error_discards_output_and_usage(self):
        body = sse(
            {"type": "response.output_text.delta", "delta": "old text"},
            {
                "type": "response.failed",
                "response": {
                    "id": "resp_fail",
                    "status": "failed",
                    "error": {
                        "message": "rejected placeholder-credential",
                        "error": {
                            "type": "invalid_parameter",
                            "code": "novel_nested_code",
                        },
                    },
                    "usage": {
                        "input_tokens": 11, "output_tokens": 4,
                        "secret_token": "must-not-appear",
                    },
                    "output": [{
                        "type": "function_call", "call_id": "call-1",
                        "name": "write_file", "arguments": '{"path":"no"}',
                    }],
                },
                "usage": {"input_tokens": 3, "output_tokens": 1},
                "debug": "must-not-appear",
            },
        )
        llm, requests = self.provider(
            "openai/gpt-6.1-sol",
            httpx.Response(200, text=body), attempts=2,
            llm_transport="responses", stream=True)
        self.assertEqual(llm.api_mode, "responses")
        with self.assertRaises(StreamInterrupted) as caught:
            llm.ask(MESSAGES, on_delta=lambda _piece: None)
        exc = caught.exception
        self.assertEqual(exc.status, 400)
        self.assertFalse(exc.retryable)
        self.assertEqual(len(requests), 1)
        self.assertEqual(llm.last_interrupted_usage, [{
            "input_tokens": 11, "output_tokens": 4,
            "prompt_tokens": 11, "completion_tokens": 4,
        }])
        rendered = str(exc)
        self.assertIn("REDACTED", rendered)
        for leaked in ("placeholder-credential", "must-not-appear",
                       "old text", "write_file"):
            self.assertNotIn(leaked, rendered)

    def test_responses_stream_and_json_success_after_overload(self):
        failed_event = sse(
            {"type": "response.failed", "response": {
                "id": "resp_fail", "status": "failed",
                "error": {"type": "overloaded_error",
                          "code": "novel_overload_code",
                          "message": "overloaded"},
                "usage": {"input_tokens": 9, "output_tokens": 2},
            }},
        )
        llm, requests = self.provider(
            "openai/gpt-6.1-sol",
            httpx.Response(200, text=failed_event),
            httpx.Response(200, text=RESPONSES_OK_SSE),
            attempts=2, llm_transport="responses", stream=True)
        with patch("my_agent.llm.time.sleep"):
            result = llm.ask(MESSAGES, on_delta=lambda _piece: None)
        self.assertEqual(result.content, "ok")
        self.assertEqual(len(requests), 2)
        self.assertEqual(llm.last_retries, 1)
        self.assertEqual(llm.last_interrupted_usage[0]["prompt_tokens"], 9)
        self.assertTrue(str(requests[0].url).endswith("/responses"))

    def test_context_overflow_detail_survives_envelope_for_compaction(self):
        llm, requests = self.provider(
            "tokenrouter/offline",
            httpx.Response(200, json={
                "error": {
                    "type": "invalid_request_error",
                    "code": "novel_context_code",
                    "message": "This model's maximum context length is 8192 tokens",
                },
            }),
            attempts=2, stream=False)
        with self.assertRaises(StreamInterrupted) as caught:
            llm.ask(MESSAGES)
        self.assertEqual(caught.exception.status, 400)
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(len(requests), 1)
        self.assertIn("maximum context length exceeded", str(caught.exception))
        self.assertNotIn("8192", str(caught.exception))
        self.assertIn("REDACTED", str(caught.exception))
        self.assertTrue(_context_overflow(caught.exception))

    def test_cancellation_wins_over_sse_error_event_without_retry(self):
        body = sse(
            {"choices": [{"delta": {"content": "partial"}}]},
            {"type": "error", "error": {
                "type": "rate_limit_error", "code": "novel_code"}},
        )
        llm, requests = self.provider(
            "tokenrouter/offline", httpx.Response(200, text=body), attempts=3)
        checks = {"count": 0}

        def cancelled():
            checks["count"] += 1
            return checks["count"] >= 3

        with self.assertRaises(StreamCancelled):
            llm.ask(MESSAGES, on_delta=StreamOutput(
                lambda _piece: None, lambda: None, cancelled))
        self.assertEqual(len(requests), 1)
        self.assertEqual(llm.last_retries, 0)


if __name__ == "__main__":
    unittest.main()
