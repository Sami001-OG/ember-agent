"""Offline transport regressions using genuinely unread HTTPX responses."""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import httpx

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.llm import (
    LLM, ProviderError, StreamCancelled, StreamInterrupted, StreamOutput,
    _ERROR_BODY_LIMIT,
)
from my_agent.trajectory import analyze


class ByteStream(httpx.SyncByteStream):
    def __init__(self, *chunks: bytes | Exception) -> None:
        self.chunks = chunks
        self.reads = 0
        self.closed = False

    def __iter__(self):
        for chunk in self.chunks:
            self.reads += 1
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def close(self) -> None:
        self.closed = True


OPENAI_OK = (
    b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
    b"data: [DONE]\n\n"
)
ANTHROPIC_OK = (
    b'data: {"type":"message_start","message":{"usage":{"input_tokens":5}}}\n\n'
    b'data: {"type":"content_block_start","index":0,'
    b'"content_block":{"type":"text","text":""}}\n\n'
    b'data: {"type":"content_block_delta","index":0,'
    b'"delta":{"type":"text_delta","text":"ok"}}\n\n'
    b'data: {"type":"content_block_stop","index":0}\n\n'
    b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n'
    b'data: {"type":"message_stop"}\n\n'
)
MODELS = (("tokenrouter/offline", OPENAI_OK), ("anthropic/offline", ANTHROPIC_OK))
MESSAGES = [{"role": "user", "content": "test"}]


def sse(*events):
    return b"".join(b"data: " + json.dumps(event).encode() + b"\n\n"
                    for event in events)


def openai_tool(args):
    return {"choices": [{"delta": {"tool_calls": [{
        "index": 0, "id": "tool-1",
        "function": {"name": "write_file", "arguments": args},
    }]}}]}


class StreamingHTTPTests(unittest.TestCase):
    def test_responses_eof_and_cutoff_tool_are_not_text_segments(self):
        llm, _ = self.provider("tokenrouter/offline")
        delta = {"type": "response.output_text.delta", "delta": "partial"}
        with self.assertRaises(StreamInterrupted):
            llm._parse_responses_sse(iter(sse(delta).decode().splitlines()), None)
        end = {"type": "response.incomplete", "response": {
            "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{"type": "message", "content": [
                {"type": "output_text", "text": "partial"}]}]}}
        result = llm._parse_responses_sse(iter(sse(delta, end).decode().splitlines()), None)
        self.assertEqual((result.content, result.finish_reason), ("partial", "length"))
        tool = {"type": "response.function_call_arguments.delta", "delta": '{"path":'}
        result = llm._parse_responses_sse(iter(sse(delta, tool, end).decode().splitlines()), None)
        self.assertTrue(result.tool_output_truncated)
        self.assertFalse(result.tool_calls)
        self.assertFalse(result.content)

    def test_second_segment_transport_retry_preserves_only_accepted_text(self):
        for model, success in MODELS:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                first = success.replace(b'"ok"', b'"part "').replace(
                    b'"stop"', b'"max_tokens"').replace(b'"end_turn"', b'"max_tokens"')
                partial = (sse(*[{"choices": [{"delta": {"content": "old"}}]}] * 24)
                           if model.startswith("tokenrouter") else
                           ANTHROPIC_OK.split(b'data: {"type":"content_block_stop"')[0]
                           .replace(b'"ok"', b'"old"'))
                llm, requests = self.provider(
                    model, httpx.Response(200, stream=ByteStream(first)),
                    httpx.Response(200, stream=ByteStream(partial, httpx.ReadTimeout("lost"))),
                    httpx.Response(200, stream=ByteStream(success)))
                root = Path(tmp)
                agent = Agent(Config(model=model, workdir=root, session_dir=root / "sessions",
                                     memory_file=root / "memory.json", goals_file=root / "goals.json",
                                     permissions_file=root / "permissions.json", checkpoints=False,
                                     calibrate_effort=False, adaptive_planning=False))
                self.addCleanup(agent.close)
                agent.llm.close()
                agent.llm = agent.context.llm = llm
                events = []
                with patch("my_agent.llm.time.sleep"):
                    answer = agent.run("Tell me a story", emit=lambda k, d: events.append((k, d)))
                self.assertEqual(answer, "part ok")
                self.assertEqual(len(requests), 3)
                self.assertEqual(requests[1].content, requests[2].content)
                self.assertEqual([k for k, d in events if k in {
                    "answer_segment", "stream_reset", "final"}],
                    ["answer_segment", "stream_reset", "final"])
                self.assertTrue(any(k == "delta" and d.get("answer_preview")
                                    and "old" in d["text"] for k, d in events))
                self.assertEqual(agent.session.messages[-1]["content"], answer)

    def test_retry_after_ms_uses_the_more_conservative_server_hint(self):
        for headers, expected in (
            ({"Retry-After-Ms": "1250"}, 1.25),
            ({"Retry-After": "2", "Retry-After-Ms": "3500"}, 3.5),
            ({"Retry-After": "2", "Retry-After-Ms": "inf"}, 2),
        ):
            with self.subTest(headers=headers), self.assertRaises(ProviderError) as error:
                LLM._raise_for_status(httpx.Response(429, headers=headers, text="retry later"))
            self.assertEqual(error.exception.retry_after, expected)

    def test_retry_after_ms_beyond_local_wait_budget_does_not_resend(self):
        llm, requests = self.provider("tokenrouter/offline", httpx.Response(
            429, headers={"Retry-After-Ms": "60000"}, text="retry later"))
        with self.assertRaises(ProviderError) as error:
            llm.ask(MESSAGES, on_delta=lambda _: None)
        self.assertFalse(error.exception.retryable)
        self.assertEqual(len(requests), 1)

    def test_stream_header_timeout_is_not_used_for_the_body(self):
        headers_sent = threading.Event()
        release_body = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Length", str(len(OPENAI_OK)))
                self.end_headers()
                self.wfile.flush()
                headers_sent.set()
                if release_body.wait(5):
                    self.wfile.write(OPENAI_OK)

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            llm = LLM(Config(model="offline/test", api_key="test",
                             base_url=f"http://127.0.0.1:{server.server_port}/v1",
                             llm_header_timeout=0.5, llm_read_timeout=4,
                             llm_max_retries=1, stream=True))

            def send_late_body():
                if headers_sent.wait(5):
                    # Longer than the header timeout; below the body timeout.
                    threading.Event().wait(0.65)
                release_body.set()

            sender = threading.Thread(target=send_late_body, daemon=True)
            sender.start()
            try:
                response = llm.ask(MESSAGES, on_delta=lambda _: None)
                self.assertEqual(response.content, "ok")
            finally:
                release_body.set()
                llm.close()
                server.shutdown()
                sender.join(5)
                worker.join(5)

    def test_model_timeouts_are_exact_route_overrides_and_apply_to_json_requests(self):
        config = Config(model="openai/slow", api_key="test",
                        llm_timeout_overrides='{"openai/slow":{"connect":2,"header":7,"read":11}}')
        llm = LLM(config)
        self.addCleanup(llm.close)
        observed = {}

        class JSONBody(httpx.SyncByteStream):
            def __iter__(self):
                observed["body"] = request_ref[0].extensions["timeout"]["read"]
                yield b'{"choices":[{"message":{"content":"done"}}]}'

        request_ref = []

        def reply(request):
            request_ref.append(request)
            observed["headers"] = request.extensions["timeout"].copy()
            return httpx.Response(200, stream=JSONBody())

        llm.client.close()
        llm.client = httpx.Client(transport=httpx.MockTransport(reply))
        self.assertEqual(llm.ask(MESSAGES).content, "done")
        self.assertEqual(observed["headers"]["connect"], 2)
        self.assertEqual(observed["headers"]["read"], 7)
        self.assertEqual(observed["body"], 11)
        self.assertEqual(config.for_model("openai/other").model_timeouts()["header"],
                         config.llm_header_timeout)
        for invalid in ('{"openai/slow":{"read":true}}', '{"openai/slow":{"read":-1}}',
                        '{"openai/slow":{"other":12}}', '[]'):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "LLM_TIMEOUT"):
                Config(llm_timeout_overrides=invalid)

    def test_unlimited_steps_and_finite_step_checkpoint(self):
        for limit in (0, 4):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as directory:
                responses = [httpx.Response(200, stream=ByteStream(
                    sse(openai_tool(json.dumps({"path": f"{i}.txt", "content": "data"})),
                        {"choices": [{"finish_reason": "tool_calls"}]})))
                    for i in range(3)]
                llm, requests = self.provider(
                    "tokenrouter/offline", *responses,
                    httpx.Response(200, stream=ByteStream(OPENAI_OK)), attempts=1)
                root = Path(directory)
                cfg = Config(workdir=root, session_dir=root / "sessions",
                             memory_file=root / "memory.json",
                             permissions_file=root / "permissions.json",
                             goals_file=root / "goals.json", max_steps=9,
                             step_checkpoint_fraction=0.5, autonomy_mode="auto",
                             task_timeout=0, checkpoints=False, auto_compact=False,
                             auto_verify=False, calibrate_effort=False,
                             adaptive_planning=False).overridden(max_steps=limit)
                agent = Agent(cfg)
                agent.llm.close()
                agent.llm = llm
                agent.context.llm = llm
                self.addCleanup(agent.close)
                events = []
                self.assertEqual(agent.run("Write three files",
                                           emit=lambda k, d: events.append((k, d))), "ok")
                self.assertEqual(agent.outcome, "complete")
                self.assertEqual(len(requests), 4)
                self.assertEqual([p["max"] for k, p in events if k == "step"],
                                 [limit or None] * 4)
                self.assertEqual([p["text"] for k, p in events if k == "status"
                                  and p["text"].startswith("Step budget:")],
                                 ["Step budget: 2 remaining"] if limit else [])
                for index, request in enumerate(requests):
                    messages = json.loads(request.content)["messages"]
                    count = sum("STEP BUDGET CHECKPOINT" in str(m.get("content"))
                                for m in messages)
                    self.assertEqual(count, int(bool(limit) and index >= 2))

    def test_zenmux_glm_54_uses_catalog_output_budget_only_on_exact_route(self):
        zenmux = "https://zenmux.ai/api/v1"
        for endpoint, model, override, expected in (
            (zenmux, "z-ai/glm-5.4", None, 128_000),
            (zenmux + "/", "z-ai/glm-5.4", 8192, 8192),
            (zenmux, "z-ai/glm-5.4", 4096, 4096),
            (zenmux, "z-ai/glm-5.3", None, 4096),
            ("https://provider.invalid/v1", "z-ai/glm-5.4", None, 4096),
        ):
            with self.subTest(endpoint=endpoint, model=model, override=override):
                llm = LLM(Config(model=f"offline/{model}", base_url=endpoint,
                                 max_tokens=override, stream=True))
                self.addCleanup(llm.close)
                llm.client.close()
                requests = []

                def send(request):
                    requests.append(json.loads(request.content))
                    if requests[-1].get("stream"):
                        return httpx.Response(200, stream=ByteStream(OPENAI_OK))
                    return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

                llm.client = httpx.Client(transport=httpx.MockTransport(send))
                self.assertEqual(llm.ask(MESSAGES, on_delta=lambda _: None).content, "ok")
                self.assertEqual(llm.ask(MESSAGES).content, "ok")
                self.assertEqual([r["max_tokens"] for r in requests], [expected, expected])

    def provider(self, model, *responses, attempts=2, tracing=False):
        llm = LLM(Config(model=model, api_key="placeholder-credential",
                         base_url="https://provider.invalid/v1",
                         llm_max_retries=attempts, stream=True, trace_request_cache=tracing))
        llm.client.close()
        queued = iter(responses)
        requests = []

        def send(request):
            requests.append(request)
            item = next(queued)
            if isinstance(item, Exception):
                raise item
            return item

        llm.client = httpx.Client(transport=httpx.MockTransport(send))
        self.addCleanup(llm.close)
        return llm, requests

    def test_dns_and_ambiguous_timeouts_have_distinct_accounting(self):
        failure = httpx.ConnectError("diagnostic-must-not-store-request")
        failure.__cause__ = socket.gaierror(socket.EAI_AGAIN, "diagnostic-must-not-store-host")
        success = httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 5},
        })
        llm, requests = self.provider("tokenrouter/offline", failure, success, tracing=True)
        with patch("my_agent.llm.time.sleep"):
            result = llm.ask(MESSAGES)
        self.assertEqual(result.interrupted_usage, [])
        self.assertEqual([e["kind"] for e in llm.last_attempt_diagnostics], ["dns", "completed"])
        self.assertEqual([e["attempt"] for e in llm.last_attempt_diagnostics], [1, 2])
        self.assertEqual(requests[0].content, requests[1].content)
        self.assertNotIn("must-not-store", str(llm.last_attempt_diagnostics))

        # A timeout waiting for response headers can follow a sent request.
        # A later successful retry does not turn unobserved usage into zero.
        for tracing in (False, True):
            with self.subTest(tracing=tracing):
                timed, requests = self.provider("tokenrouter/offline", httpx.ReadTimeout("timeout"),
                                                success, tracing=tracing)
                with patch("my_agent.llm.time.sleep"):
                    result = timed.ask(MESSAGES)
                self.assertEqual(result.interrupted_usage, [{}])
                self.assertEqual(result.usage["prompt_tokens"], 5)
                self.assertEqual(len(requests), 2)
                self.assertEqual([e["kind"] for e in timed.last_attempt_diagnostics],
                                 ["unknown_transport", "completed"] if tracing else [])

    def test_dns_exhaustion_preserves_every_attempt_and_does_not_retry_more(self):
        for tracing in (False, True):
            with self.subTest(tracing=tracing):
                errors = [httpx.ConnectError("dns") for _ in range(3)]
                for error in errors:
                    error.__cause__ = socket.gaierror(socket.EAI_AGAIN, "host")
                llm, requests = self.provider("tokenrouter/offline", *errors, attempts=3,
                                              tracing=tracing)
                with patch("my_agent.llm.time.sleep") as wait, self.assertRaises(httpx.ConnectError):
                    llm.ask(MESSAGES)
                self.assertEqual(len(requests), 3)
                self.assertEqual(wait.call_count, 2)
                self.assertEqual(llm.last_interrupted_usage, [])
                self.assertEqual([e["kind"] for e in llm.last_attempt_diagnostics],
                                 ["dns"] * 3 if tracing else [])

    def test_unread_retryable_status_reaches_retry_loop(self):
        for model, success in MODELS:
            for status in (429, 500, 502, 503, 504):
                with self.subTest(model=model, status=status):
                    failure = ByteStream(b'{"error":', b'{"message":"retry"}}')
                    llm, requests = self.provider(
                        model, httpx.Response(status, stream=failure,
                                              headers={"Retry-After": "2.5"}),
                        httpx.Response(200, stream=ByteStream(success)))
                    output = []
                    with patch("my_agent.llm.time.sleep") as sleep:
                        result = llm.ask(MESSAGES, on_delta=output.append)
                    self.assertEqual(result.content, "ok")
                    self.assertEqual("".join(output), "ok")
                    self.assertEqual(len(requests), 2)
                    self.assertEqual(llm.last_retries, 1)
                    self.assertGreaterEqual(sleep.call_args.args[0], 2.5)
                    self.assertTrue(failure.closed)

    def test_permanent_status_is_not_retried(self):
        for model, _ in MODELS:
            for status in (400, 401, 403):
                with self.subTest(model=model, status=status):
                    failure = ByteStream(
                        b'{"error":{"type":"invalid_request",'
                        b'"message":"rejected placeholder-credential",'
                        b'"secret":"must-not-appear"}}')
                    llm, requests = self.provider(
                        model, httpx.Response(status, stream=failure))
                    with self.assertRaises(ProviderError) as caught:
                        llm.ask(MESSAGES, on_delta=lambda _: None)
                    self.assertEqual(caught.exception.status, status)
                    self.assertIn("invalid_request", str(caught.exception))
                    self.assertIn("REDACTED", str(caught.exception))
                    self.assertNotIn("placeholder-credential", str(caught.exception))
                    self.assertNotIn("must-not-appear", str(caught.exception))
                    self.assertEqual(len(requests), 1)
                    self.assertEqual(llm.last_retries, 0)

    def test_error_body_variants_preserve_status_and_header(self):
        variants = (
            ("plain text", ByteStream(b"plain text"), {}, 1),
            ("invalid", ByteStream(b'{"invalid"\xff'), {}, 1),
            ("empty error body", ByteStream(), {}, 0),
            ("exceeded", ByteStream(b"x" * _ERROR_BODY_LIMIT, b"x", b"unread"), {}, 2),
            ("unavailable", ByteStream(b"incomplete", httpx.ReadTimeout("interrupted")),
             {}, 2),
            ("encoded", ByteStream(b"unread"), {"Content-Encoding": "gzip"}, 0),
        )
        for expected, stream, headers, reads in variants:
            with self.subTest(expected=expected):
                llm, _ = self.provider(
                    "tokenrouter/offline", httpx.Response(
                        503, stream=stream, headers={**headers, "Retry-After": "5"}),
                    attempts=1)
                with self.assertRaises(ProviderError) as caught:
                    llm.ask(MESSAGES, on_delta=lambda _: None)
                self.assertEqual(caught.exception.status, 503)
                self.assertEqual(caught.exception.retry_after, 5)
                self.assertIn(expected, str(caught.exception))
                self.assertEqual(stream.reads, reads)
                self.assertTrue(stream.closed)

    def test_http_date_and_invalid_retry_guidance(self):
        for value, expected in (("Thu, 01 Jan 1970 00:00:12 GMT", 2),
                                ("nan", 0), ("-1", 0), ("invalid", 0)):
            with self.subTest(value=value):
                response = httpx.Response(429, content=b"rate limit",
                                          headers={"Retry-After": value})
                with patch("my_agent.llm.time.time", return_value=10):
                    with self.assertRaises(ProviderError) as caught:
                        LLM._raise_for_status(response)
                self.assertEqual(caught.exception.retry_after, expected)

    def test_retry_after_outside_budget_does_not_retry_early(self):
        for model, _ in MODELS:
            with self.subTest(model=model):
                llm, requests = self.provider(
                    model, httpx.Response(429, stream=ByteStream(b"rate limit"),
                                          headers={"Retry-After": "31"}))
                with patch("my_agent.llm.time.sleep") as sleep:
                    with self.assertRaises(ProviderError) as caught:
                        llm.ask(MESSAGES, on_delta=lambda _: None)
                self.assertEqual(caught.exception.retry_after, 31)
                self.assertEqual(len(requests), 1)
                sleep.assert_not_called()

    def test_interrupted_transport_keeps_usage_and_resets_provisional_output(self):
        partials = (
            sse(*[{"choices": [{"delta": {"content": "old"}}]}] * 24,
                {"usage": {"prompt_tokens": 13}}),
            sse({"type": "message_start", "message": {"usage": {"input_tokens": 13}}},
                {"type": "content_block_start", "index": 0,
                 "content_block": {"type": "text", "text": "old"}}),
        )
        for (model, success), partial in zip(MODELS, partials):
            with self.subTest(model=model):
                failure = ByteStream(partial, httpx.ReadTimeout("connection stopped"))
                llm, requests = self.provider(
                    model, httpx.Response(200, stream=failure),
                    httpx.Response(200, stream=ByteStream(success, b"must stay unread")))
                visible = []
                with patch("my_agent.llm.time.sleep"):
                    result = llm.ask(MESSAGES, on_delta=StreamOutput(
                        visible.append, lambda: visible.append("<reset>")))
                self.assertEqual(result.content, "ok")
                self.assertEqual("".join(visible).split("<reset>")[-1], "ok")
                self.assertTrue(visible[0].startswith("old"))
                self.assertEqual(result.interrupted_usage[0]["prompt_tokens"], 13)
                self.assertEqual(len(requests), 2)
                self.assertEqual(requests[0].content, requests[1].content)
                self.assertTrue(failure.closed)

    def test_plain_callback_does_not_show_unrelated_retry_text(self):
        partial = ANTHROPIC_OK.split(b'data: {"type":"content_block_stop"')[0]
        llm, _ = self.provider(
            "anthropic/offline", httpx.Response(200, stream=ByteStream(partial)),
            httpx.Response(200, stream=ByteStream(ANTHROPIC_OK.replace(b'"ok"', b'"new"'))))
        visible = []
        with patch("my_agent.llm.time.sleep"):
            result = llm.ask(MESSAGES, on_delta=visible.append)
        self.assertEqual(result.content, "new")
        self.assertEqual(visible, ["ok"])

    def test_no_completion_marker_or_bad_tool_arguments_never_return_calls(self):
        tool_start = {"type": "content_block_start", "index": 0, "content_block": {
            "type": "tool_use", "id": "tool-1", "name": "write_file", "input": {},
        }}
        tool_stop = {"type": "content_block_stop", "index": 0}
        anth_start = {"type": "message_start", "message": {}}
        anth_end = {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}
        invalid = (
            ("tokenrouter/offline", sse(openai_tool("{}"))),
            ("tokenrouter/offline", sse(openai_tool('{"path":')) + b"data: [DONE]\n\n"),
            ("tokenrouter/offline", sse(openai_tool("[]")) + b"data: [DONE]\n\n"),
            ("tokenrouter/offline", sse(openai_tool("")) + b"data: [DONE]\n\n"),
            ("anthropic/offline", sse(anth_start, tool_start, tool_stop, anth_end)),
            ("anthropic/offline", sse(anth_start, tool_start,
                 {"type": "content_block_delta", "index": 0, "delta": {
                     "type": "input_json_delta", "partial_json": '{"path":',
                 }}, tool_stop, anth_end, {"type": "message_stop"})),
        )
        for model, data in invalid:
            with self.subTest(model=model, data=data):
                llm, requests = self.provider(model, httpx.Response(200, stream=ByteStream(data)),
                                              attempts=1)
                with self.assertRaises(StreamInterrupted):
                    llm.ask(MESSAGES, on_delta=lambda _: None)
                self.assertEqual(len(requests), 1)

    def test_gateway_conventions_and_truncation_signal(self):
        for data, truncated in (
            (b'data: {"choices": [\ndata: {"delta":{"content":"ok"}, '
             b'"finish_reason":"stop"}]}\n\n', False),
            (sse(openai_tool('{"path":'), {"choices": [{"finish_reason": "length"}]}),
             True),
        ):
            with self.subTest(truncated=truncated):
                llm, _ = self.provider("tokenrouter/offline",
                                       httpx.Response(200, stream=ByteStream(data)))
                result = llm.ask(MESSAGES, on_delta=lambda _: None)
                self.assertEqual(result.tool_output_truncated, truncated)
                self.assertEqual(result.tool_calls, [])
                self.assertEqual(result.usage, {})

    def test_nim_ultra_uses_its_documented_output_default(self):
        llm = LLM(Config(model="nim/nvidia/nemotron-3-ultra-550b-a55b",
                         api_key="placeholder-credential"))
        self.addCleanup(llm.close)
        self.assertEqual(llm.output_budget(), 32_768)
        llm.config.max_tokens = 4096
        self.assertEqual(llm.output_budget(), 4096)

    def test_reasoning_stream_reaches_the_thought_callback(self):
        body = sse(
            {"choices": [{"delta": {"reasoning_content": "Inspect "}}]},
            {"choices": [{"delta": {"reasoning_details": [
                {"type": "reasoning.text", "text": "the SVG."}]}}]},
            {"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]},
        )
        llm, _ = self.provider("tokenrouter/offline",
                               httpx.Response(200, stream=ByteStream(body)))
        thoughts = []
        result = llm.ask(MESSAGES, on_delta=StreamOutput(
            lambda _piece: None, lambda: None, reasoning=thoughts.append))
        self.assertEqual(result.reasoning, "Inspect the SVG.")
        self.assertEqual("".join(thoughts), "Inspect the SVG.")

    def test_empty_output_limit_reports_budget_without_resending(self):
        for delta in ({}, {"reasoning_content": "private reasoning"}):
            with self.subTest(delta=delta):
                body = ByteStream(sse(
                    {"choices": [{"delta": delta}]},
                    {"choices": [{"finish_reason": "length"}]},
                    {"choices": [], "usage": {"completion_tokens": 4096}},
                ) + b"data: [DONE]\n\n")
                llm, requests = self.provider("tokenrouter/offline",
                                              httpx.Response(200, stream=body))
                visible, activity = [], []
                with self.assertRaises(StreamInterrupted) as caught:
                    llm.ask(MESSAGES, on_delta=StreamOutput(
                        visible.append, visible.clear, activity=activity.append))
                self.assertEqual(caught.exception.reason_code, "output_limit")
                self.assertIn("MAX_TOKENS", str(caught.exception))
                self.assertEqual(len(requests), 1)
                self.assertTrue(body.closed)
                self.assertEqual(visible, [])
                self.assertNotIn("private reasoning", str(activity))
                self.assertEqual(llm.last_interrupted_usage, [{"completion_tokens": 4096}])

    def test_reasoning_only_is_not_an_answer_and_retry_is_visible(self):
        body = sse({"choices": [{"delta": {"reasoning_content": "private reasoning"}}]},
                   {"choices": [{"delta": {"reasoning_content": "more"}}]},
                   {"choices": [{"finish_reason": "stop"}]})
        llm, requests = self.provider(
            "tokenrouter/offline", httpx.Response(200, stream=ByteStream(body)),
            httpx.Response(200, stream=ByteStream(OPENAI_OK)), tracing=True)
        visible, activity = [], []
        with patch("my_agent.llm.time.sleep"):
            result = llm.ask(MESSAGES, on_delta=StreamOutput(
                visible.append, visible.clear, activity=activity.append))
        self.assertEqual(result.content, "ok")
        self.assertEqual(visible, ["ok"])
        self.assertEqual(activity, ["Receiving reasoning", "Retrying model request (2/2)",
                                    "Receiving answer"])
        self.assertEqual(len(requests), 2)
        self.assertEqual(llm.last_attempt_diagnostics[0]["stream_reason"], "reasoning_only")

    def test_tool_arguments_replace_reasoning_status_while_still_streaming(self):
        args = json.dumps({"path": "game.html", "content": "x" * 36_000})
        cut = 10_000
        clock = [0.0]
        activity = []

        def lines():
            yield 'data: {"choices":[{"delta":{"reasoning_content":"private reasoning"}}]}'
            clock[0] = 10.0
            yield "data: " + json.dumps(openai_tool(args[:cut]))
            self.assertEqual(activity[-1], "Receiving tool call · 10,000 chars")
            clock[0] = 71.0
            yield "data: " + json.dumps({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": args[cut:]}},
            ]}}]})
            self.assertEqual(activity[-1], f"Receiving tool call · {len(args):,} chars")
            yield 'data: {"choices":[{"finish_reason":"tool_calls"}]}'

        with patch("my_agent.llm.time.monotonic", side_effect=lambda: clock[0]):
            result = LLM._parse_sse(lines(), None, activity=activity.append)
        self.assertEqual(activity[0], "Receiving reasoning")
        self.assertNotIn("private reasoning", str(activity))
        self.assertNotIn("game.html", str(activity))
        self.assertEqual(result.tool_calls[0].arguments, args)

    def test_anthropic_stream_reports_phases_without_tool_payloads(self):
        body = sse(
            {"type": "message_start", "message": {}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}},
            {"type": "content_block_delta", "index": 0,
             "delta": {"type": "thinking_delta", "thinking": "private reasoning"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1,
             "content_block": {"type": "text", "text": "I'll create the file."}},
            {"type": "content_block_stop", "index": 1},
            {"type": "content_block_start", "index": 2,
             "content_block": {"type": "tool_use", "id": "tool-1", "name": "write_file"}},
            {"type": "content_block_delta", "index": 2,
             "delta": {"type": "input_json_delta", "partial_json": '{"path":"game.html","content":"x"}'}},
            {"type": "content_block_stop", "index": 2},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            {"type": "message_stop"},
        )
        llm, _requests = self.provider("anthropic/offline",
                                        httpx.Response(200, stream=ByteStream(body)))
        activity = []
        with patch("my_agent.llm.time.monotonic", return_value=1.0):
            result = llm.ask(MESSAGES, on_delta=StreamOutput(
                lambda _piece: None, lambda: None, activity=activity.append))
        self.assertEqual(activity, ["Receiving reasoning", "Receiving answer", "Receiving tool call"])
        self.assertEqual(result.tool_calls[0].name, "write_file")
        self.assertEqual(json.loads(result.tool_calls[0].arguments)["path"], "game.html")

    def test_three_empty_responses_surface_retries_and_do_not_complete(self):
        empty = sse({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        bodies = [ByteStream(empty) for _ in range(3)]
        llm, requests = self.provider(
            "tokenrouter/offline", *(httpx.Response(200, stream=body) for body in bodies),
            attempts=3)
        visible, activity = [], []
        with patch("my_agent.llm.time.sleep"), self.assertRaises(StreamInterrupted) as caught:
            llm.ask(MESSAGES, on_delta=StreamOutput(
                visible.append, visible.clear, activity=activity.append))
        self.assertEqual(caught.exception.reason_code, "no_assistant_output")
        self.assertEqual(activity, ["Retrying model request (2/3)",
                                    "Retrying model request (3/3)"])
        self.assertEqual(len(requests), 3)
        self.assertEqual(visible, [])
        self.assertTrue(all(body.closed for body in bodies))

    def test_stop_wins_over_final_transport_error_and_keeps_usage(self):
        stopped = False

        class FailingStream(ByteStream):
            def __iter__(self):
                nonlocal stopped
                yield sse({"choices": [], "usage": {"prompt_tokens": 5}})
                stopped = True
                raise httpx.ReadTimeout("no more bytes")

        body = FailingStream()
        llm, requests = self.provider(
            "tokenrouter/offline", httpx.Response(200, stream=body), attempts=1)
        with self.assertRaises(StreamCancelled):
            llm.ask(MESSAGES, on_delta=StreamOutput(
                lambda _: None, lambda: None, lambda: stopped))
        self.assertEqual(len(requests), 1)
        self.assertTrue(body.closed)
        self.assertEqual(llm.last_interrupted_usage, [{"prompt_tokens": 5}])

    def test_turn_deadline_interrupts_stream_before_late_tool_executes(self):
        now = 0.0

        class LateToolStream(ByteStream):
            def __iter__(self):
                nonlocal now
                yield sse({"choices": [], "usage": {"prompt_tokens": 5}})
                now = 2.0
                yield sse(openai_tool('{"path":"late.txt","content":"late"}'),
                          {"choices": [{"finish_reason": "tool_calls"}]})

        body = LateToolStream()
        llm, requests = self.provider("tokenrouter/offline", httpx.Response(200, stream=body),
                                      tracing=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            agent = Agent(Config(workdir=root, session_dir=root / "sessions",
                                 memory_file=root / "memory.json",
                                 permissions_file=root / "permissions.json",
                                 goals_file=root / "goals.json", task_timeout=1,
                                 checkpoints=False, auto_compact=False,
                                 calibrate_effort=False, adaptive_planning=False))
            agent.llm.close()
            agent.llm = llm
            agent.context.llm = llm
            events = []
            with patch("my_agent.graph.time") as clock:
                clock.monotonic.side_effect = lambda: now
                result = agent.run("Write a file", emit=lambda kind, data: events.append(kind))
            self.assertIn("task time budget", result)
            self.assertEqual(agent.outcome, "timeout")
            self.assertNotIn("tool_start", events)
            self.assertFalse((root / "late.txt").exists())
            self.assertEqual(len(requests), 1)
            self.assertTrue(body.closed)
            self.assertEqual(llm.last_interrupted_usage, [{"prompt_tokens": 5}])
            self.assertEqual(llm.last_attempt_diagnostics[0]["kind"], "deadline")

    def test_unlimited_turn_can_receive_a_response_after_thirty_minutes(self):
        now = 0.0

        class SlowStream(ByteStream):
            def __iter__(self):
                nonlocal now
                for _ in range(31):
                    now += 60
                    yield b": keepalive\n\n"
                yield OPENAI_OK

        body = SlowStream()
        llm, requests = self.provider("tokenrouter/offline", httpx.Response(200, stream=body))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            agent = Agent(Config(workdir=root, session_dir=root / "sessions",
                                 memory_file=root / "memory.json",
                                 permissions_file=root / "permissions.json",
                                 goals_file=root / "goals.json", task_timeout=0,
                                 checkpoints=False, auto_compact=False,
                                 calibrate_effort=False, adaptive_planning=False))
            agent.llm.close()
            agent.llm = llm
            agent.context.llm = llm
            with patch("my_agent.graph.time") as clock:
                clock.monotonic.side_effect = lambda: now
                result = agent.run("Say ok", emit=lambda *_: None)
            self.assertEqual(result, "ok")
            self.assertEqual(agent.outcome, "complete")
            self.assertEqual(len(requests), 1)
            self.assertTrue(body.closed)

    def test_rate_limit_event_retries_and_auth_event_does_not(self):
        for model, success in MODELS:
            for code, status in (("rate_limit_error", 429), ("authentication_error", 401)):
                with self.subTest(model=model, code=code):
                    error = ByteStream(sse({"type": "error", "error": {"type": code}}))
                    llm, requests = self.provider(
                        model, httpx.Response(200, stream=error),
                        httpx.Response(200, stream=ByteStream(success)))
                    with patch("my_agent.llm.time.sleep"):
                        if status == 401:
                            with self.assertRaises(StreamInterrupted) as caught:
                                llm.ask(MESSAGES, on_delta=lambda _: None)
                            self.assertEqual(caught.exception.status, 401)
                            self.assertEqual(len(requests), 1)
                        else:
                            result = llm.ask(MESSAGES, on_delta=lambda _: None)
                            self.assertEqual(result.content, "ok")
                            self.assertEqual(len(requests), 2)

    def test_cancellation_closes_stream_without_retry(self):
        prefix = ANTHROPIC_OK.split(b'data: {"type":"content_block_stop"')[0]
        body = ByteStream(prefix, b"data: [DONE]\n\n")
        llm, requests = self.provider("anthropic/offline", httpx.Response(200, stream=body))
        visible = []
        with patch("my_agent.llm.time.sleep") as sleep:
            with self.assertRaises(StreamCancelled):
                llm.ask(MESSAGES, on_delta=StreamOutput(
                    visible.append, visible.clear, lambda: bool(visible)))
        self.assertEqual(len(requests), 1)
        self.assertEqual(llm.last_interrupted_usage[0]["prompt_tokens"], 5)
        self.assertTrue(body.closed)
        sleep.assert_not_called()

    def test_retry_never_commits_or_executes_discarded_tool_call(self):
        discarded = json.dumps({"path": "discard.txt", "content": "discard"})
        partial = ByteStream(sse(openai_tool(discarded)), httpx.ReadError("disconnected"))
        llm, requests = self.provider("tokenrouter/offline",
                                      httpx.Response(200, stream=partial),
                                      httpx.Response(200, stream=ByteStream(OPENAI_OK)),
                                      tracing=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            agent = Agent(Config(workdir=root, session_dir=root / "sessions",
                                 memory_file=root / "memory.json",
                                 permissions_file=root / "permissions.json",
                                 goals_file=root / "goals.json", tracing=True,
                                 checkpoints=False, auto_compact=False,
                                 calibrate_effort=False, adaptive_planning=False))
            agent.llm.close()
            agent.llm = llm
            agent.context.llm = llm
            with patch("my_agent.llm.time.sleep"):
                result = agent.run("Say ok", emit=lambda *_: None)
            self.assertEqual(result, "ok")
            self.assertEqual(len(requests), 2)
            self.assertFalse((root / "discard.txt").exists())
            self.assertNotIn("discard.txt", json.dumps(agent.session.messages))
            trace = root / "sessions" / f"{agent.session.id}.trace.jsonl"
            stats = analyze(trace)
            self.assertEqual(stats["interrupted_attempts"], 1)
            self.assertEqual(stats["retries"], 1)
            self.assertIsNone(stats["usage"]["prompt_tokens"])
            attempts = [r for line in trace.read_text(encoding="utf-8").splitlines()
                        if (r := json.loads(line))["type"] == "provider_attempt"]
            self.assertEqual([r["kind"] for r in attempts], ["interrupted_response", "completed"])
            self.assertEqual([r["stream_reason"] for r in attempts], ["read_error", None])
            self.assertEqual([r["attempt"] for r in attempts], [1, 2])
            self.assertNotIn("discard.txt", str(attempts))


if __name__ == "__main__":
    unittest.main()
