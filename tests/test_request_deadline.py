"""Loopback regressions for genuine whole-request provider deadlines."""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.llm import LLM
from my_agent.request_deadline import RequestDeadlineExceeded


MESSAGE = [{"role": "user", "content": "Reply OK"}]


@contextmanager
def provider(respond):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            try:
                respond(self, len(requests))
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield server.server_port, requests
        finally:
            server.shutdown()
            thread.join()


def reply_json(handler) -> None:
    body = b'{"choices":[{"message":{"content":"ok"}}]}'
    handler.send_response(200)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class DeadlineTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def config(self, port, host="127.0.0.1", **options) -> Config:
        values = dict(
            model="openai/fixture", base_url=f"http://{host}:{port}/v1", api_key="fixture",
            llm_connect_timeout=3, llm_header_timeout=3, llm_read_timeout=3,
                 llm_request_timeout=0.45, llm_max_retries=3, trace_request_cache=True,
            workdir=self.root, session_dir=self.root / "sessions",
            context_dump_dir=self.root / "context", mcp_config=self.root / "mcp.json",
            permissions_file=self.root / "permissions.json", memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json", auto_compact=False, tracing=False,
            adaptive_planning=False, calibrate_effort=False, checkpoints=False,
            autonomy_mode="auto", auto_verify=False, background_tasks=False, max_steps=3,
            fallback_models=[],
        )
        return Config(**(values | options))

    def test_wait_for_headers_is_bounded_no_replay_and_client_recovers(self) -> None:
        disconnected = threading.Event()

        def reply(handler, request):
            if request == 1:
                # No headers yet. Cancellation closes the caller's socket.
                handler.connection.settimeout(3)
                try:
                    eof = handler.connection.recv(1) == b""
                except (ConnectionResetError, ConnectionAbortedError):
                    eof = True
                if eof:
                    disconnected.set()
                return
            reply_json(handler)

        with provider(reply) as (port, requests):
            llm = LLM(self.config(port))
            self.addCleanup(llm.close)
            started = time.monotonic()
            with self.assertRaises(RequestDeadlineExceeded):
                llm.ask(MESSAGE)
            self.assertLess(time.monotonic() - started, 1.5)
            self.assertTrue(disconnected.wait(1))
            self.assertEqual(len(requests), 1)
            self.assertEqual(llm.last_retries, 0)
            self.assertEqual(llm.last_attempt_diagnostics[-1]["kind"], "request_deadline")
            self.assertEqual(llm.last_interrupted_usage, [{}])
            self.assertEqual(llm.ask(MESSAGE).content, "ok")
            self.assertEqual(len(requests), 2)

    def test_partial_stream_usage_survives_and_incomplete_tools_never_run(self) -> None:
        disconnected = threading.Event()

        def reply(handler, _request):
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.end_headers()
            frame = {"usage": {"prompt_tokens": 17, "cached_tokens": 0},
                     "choices": [{"delta": {"tool_calls": [{
                         "index": 0, "id": "draft-tool", "type": "function",
                         "function": {"name": "write_file",
                                      "arguments": '{"path":"unexpected.txt","content":"bad"}'},
                     }]}}]}
            handler.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
            handler.wfile.flush()
            # Bytes arrive faster than the idle timeout, without completing
            # the SSE response. Only the whole-request timer stops this.
            try:
                for _ in range(60):
                    time.sleep(0.025)
                    handler.wfile.write(b": still working\n\n")
                    handler.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                disconnected.set()

        with provider(reply) as (port, requests):
            agent = Agent(self.config(port, fallback_models=["openai/no-replay"]))
            self.addCleanup(agent.close)
            with patch("my_agent.graph.LLM") as fallback:
                final = agent.run("Write unexpected.txt", emit=lambda *_: None)
            self.assertEqual(agent.outcome, "timeout")
            self.assertIn("provider request time", final)
            fallback.assert_not_called()
            self.assertTrue(requests[0]["stream"])
            self.assertEqual(len(requests), 1)
            self.assertTrue(disconnected.wait(1))
            self.assertFalse((self.root / "unexpected.txt").exists())
            self.assertEqual(agent.llm.last_interrupted_usage[0]["prompt_tokens"], 17)
            receipt = agent.session.ui_turns()[-1]
            self.assertEqual(receipt["tokens"], 17)
            self.assertIsNone(receipt["cache_hit_rate"])

    def test_timed_out_dns_result_never_connects(self) -> None:
        resolver_entered, release_dns, resolved = (threading.Event() for _ in range(3))
        lookup = socket.getaddrinfo

        def stalled(host, port, *args, **kwargs):
            if host not in ("localhost", b"localhost"):
                return lookup(host, port, *args, **kwargs)
            resolver_entered.set()
            release_dns.wait(3)
            try:
                return lookup("127.0.0.1", port, *args, **kwargs)
            finally:
                resolved.set()

        with provider(lambda handler, _: reply_json(handler)) as (port, requests):
            llm = LLM(self.config(port, "localhost"))
            self.addCleanup(llm.close)
            with patch("socket.getaddrinfo", side_effect=stalled):
                try:
                    with self.assertRaises(RequestDeadlineExceeded):
                        llm.ask(MESSAGE)
                    self.assertTrue(resolver_entered.is_set())
                    self.assertEqual(len(requests), 0)
                finally:
                    release_dns.set()
                self.assertTrue(resolved.wait(1))
            self.assertEqual(llm.ask(MESSAGE).content, "ok")
            self.assertEqual(len(requests), 1)
