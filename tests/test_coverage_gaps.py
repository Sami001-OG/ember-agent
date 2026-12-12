"""Focused tests for provider transport, worktrees, processes and web parsing."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path
from types import SimpleNamespace

import httpx

from my_agent.config import Config


def fake_response(data=None, status: int = 200, headers=None) -> httpx.Response:
    return httpx.Response(status, json=data or {}, headers=headers)


class FakeClient(httpx.Client):
    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.calls: list[tuple] = []
        super().__init__(transport=httpx.MockTransport(self._reply))

    def _reply(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content) if request.content else None
        self.calls.append((request.method.lower(), str(request.url), request.headers, payload))
        return self.responses.pop(0)


class LLMTransportTests(unittest.TestCase):
    def config(self, **overrides) -> Config:
        root = Path(tempfile.mkdtemp())
        config = Config(
            workdir=root, session_dir=root / ".sessions",
            memory_file=root / "memory.json",
            goals_file=root / "goals.json",
            permissions_file=root / "permissions.json",
            custom_models_file=root / "custom_models.json",
            autonomy_mode="auto", auto_compact=False, toolsets={"core"},
            tracing=False, calibrate_effort=False, stream=False,
            model="tokenrouter/deepseek-v4.1-flash", api_key="test-key",
        )
        for key, value in overrides.items():
            setattr(config, key, value)
        return config

    def test_sse_parser_handles_text_reasoning_tools_and_usage(self) -> None:
        from my_agent.llm import LLM

        chunks = [
            {"model": "m", "choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo",
                                    "reasoning_content": "why"}}]},
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "id": "c1",
                "function": {"name": "read_file",
                             "arguments": '{"pa'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0,
                "function": {"arguments": 'th":"a"}'}}]}}],
             "usage": {"prompt_tokens": 10,
                       "prompt_tokens_details": {"cached_tokens": 4}}},
        ]
        lines = [f"data: {json.dumps(chunk)}" for chunk in chunks]
        lines.append("data: [DONE]")
        deltas: list[str] = []
        response = LLM._parse_sse(iter(lines), deltas.append)
        self.assertEqual(response.content, "Hello")
        self.assertEqual(response.reasoning, "why")
        self.assertEqual(response.tool_calls[0].name, "read_file")
        self.assertIn('"path"', response.tool_calls[0].arguments)
        self.assertEqual(response.usage["cached_tokens"], 4)
        self.assertEqual("".join(deltas), "Hello")

    def test_openai_response_and_tool_calls(self) -> None:
        from my_agent.llm import LLM

        llm = LLM(self.config())
        llm.client.close()
        llm.client = FakeClient([fake_response({
            "model": "m",
            "choices": [{"message": {
                "content": "done",
                "reasoning_content": "because",
                "tool_calls": [{"id": "c", "function": {
                    "name": "read_file", "arguments": '{"path":"a.py"}'}}],
            }, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        })])
        result = llm.ask([{"role": "user", "content": "hi"}])
        self.assertEqual(result.content, "done")
        self.assertEqual(result.reasoning, "because")
        self.assertEqual(result.tool_calls[0].name, "read_file")
        self.assertEqual(result.finish_reason, "tool_calls")
        self.assertEqual(llm.client.calls[0][0], "post")

    def test_retry_after_rate_limit_then_success(self) -> None:
        from my_agent.llm import LLM

        llm = LLM(self.config(llm_max_retries=2))
        llm.client.close()
        llm.client = FakeClient([
            fake_response({"error": "slow down"}, status=429,
                         headers={"retry-after": "0"}),
            fake_response({"choices": [{"message": {"content": "ok"}}]}),
        ])
        with mock.patch("my_agent.llm.time.sleep") as sleep:
            result = llm.ask([{"role": "user", "content": "hi"}])
        self.assertEqual(result.content, "ok")
        self.assertEqual(llm.last_retries, 1)
        self.assertTrue(sleep.called)

    def test_anthropic_payload_converts_tools_and_cache_boundary(self) -> None:
        from my_agent.llm import LLM

        config = self.config(model="anthropic/claude-sonnet", api_key="k",
                             base_url="https://api.anthropic.com/v1")
        llm = LLM(config)
        llm.client.close()
        llm.client = FakeClient([fake_response({
            "content": [{"type": "text", "text": "answer"},
                        {"type": "tool_use", "id": "t", "name": "read_file",
                         "input": {"path": "a.py"}}],
            "usage": {"input_tokens": 10, "output_tokens": 2},
            "stop_reason": "tool_use",
        })])
        messages = [
            {"role": "system", "content": "stable<!-- cache-boundary -->volatile"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "t", "function": {"name": "read_file",
                                        "arguments": '{"path":"a.py"}'}}]},
            {"role": "tool", "tool_call_id": "t", "content": "file"},
            {"role": "user", "content": "go"},
        ]
        tools = [{"type": "function", "function": {
            "name": "read_file", "description": "read",
            "parameters": {"type": "object"}}}]
        result = llm.ask(messages, tools)
        _, _, headers, payload = llm.client.calls[0]
        self.assertEqual(headers["x-api-key"], "k")
        self.assertIsInstance(payload["system"], list)
        self.assertEqual(payload["system"][0]["cache_control"],
                         {"type": "ephemeral"})
        self.assertEqual(payload["tools"][-1]["cache_control"],
                         {"type": "ephemeral"})
        self.assertEqual(result.content, "answer")
        self.assertEqual(result.tool_calls[0].name, "read_file")

    def test_anthropic_stream_parses_tool_deltas(self) -> None:
        from my_agent.llm import LLM

        class Stream:
            is_success = True
            status_code = 200
            headers: dict[str, str] = {}

            def __init__(self, lines):
                self.lines = lines

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_lines(self):
                return iter(self.lines)

        class Client:
            def stream(self, *args, **kwargs):
                return Stream([
                    'data: {"type":"message_start","message":{"usage":'
                    '{"input_tokens":10,"cache_read_input_tokens":3}}}',
                    'data: {"type":"content_block_start","index":0,'
                    '"content_block":{"type":"tool_use","id":"t",'
                    '"name":"read_file"}}',
                    'data: {"type":"content_block_delta","index":0,'
                    '"delta":{"type":"input_json_delta",'
                    '"partial_json":"{\\"path\\":\\"a\\"}"}}',
                    'data: {"type":"content_block_stop","index":0}',
                    'data: {"type":"content_block_start","index":1,'
                    '"content_block":{"type":"text","text":""}}',
                    'data: {"type":"content_block_delta","index":1,'
                    '"delta":{"type":"text_delta","text":"hi"}}',
                    'data: {"type":"content_block_stop","index":1}',
                    'data: {"type":"message_delta","delta":'
                    '{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}',
                    'data: {"type":"message_stop"}',
                ])

        llm = LLM(self.config(model="anthropic/claude-sonnet", api_key="k"))
        llm.client = Client()
        pieces: list[str] = []
        result = llm._anthropic_stream("https://x", {}, {}, pieces.append)
        self.assertEqual(result.content, "hi")
        self.assertEqual(result.tool_calls[0].name, "read_file")
        self.assertEqual(result.usage["cached_tokens"], 3)
        self.assertEqual(pieces, ["hi"])

    def test_list_models_uses_provider_endpoint(self) -> None:
        from my_agent.llm import LLM

        llm = LLM(self.config())
        llm.client.close()
        llm.client = FakeClient([fake_response({"data": [{"id": "a"},
                                                        {"id": "b"}]})])
        self.assertEqual(llm.list_models(), ["a", "b"])
        self.assertIn("/models", llm.client.calls[0][1])

    def test_missing_api_key_fails_safely(self) -> None:
        from my_agent.llm import LLM

        config = self.config(model="anthropic/claude-sonnet", api_key="")
        llm = LLM(config)
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ValueError):
                llm.ask([{"role": "user", "content": "hi"}])


@unittest.skipUnless(shutil.which("git"), "git is required")
class WorktreeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.email=t@example.com",
                        "-c", "user.name=T", "commit", "--allow-empty",
                        "-q", "-m", "init"], cwd=self.root, check=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_create_list_and_remove(self) -> None:
        from my_agent.worktrees import WorktreeError, WorktreeManager

        manager = WorktreeManager(self.root)
        self.assertTrue(manager.is_repo())
        target = manager.create("lane one")
        self.assertTrue(target.exists())
        rows = manager.list()
        self.assertTrue(any("lane-one" in row["path"] for row in rows))
        with self.assertRaises(WorktreeError):
            manager.create("lane one")
        manager.remove("lane-one")
        self.assertFalse(target.exists())

    def test_non_repo_and_unknown_name_raise(self) -> None:
        from my_agent.worktrees import WorktreeError, WorktreeManager

        outside = Path(tempfile.mkdtemp())
        manager = WorktreeManager(outside)
        self.assertFalse(manager.is_repo())
        self.assertEqual(manager.list(), [])
        with self.assertRaises(WorktreeError):
            manager.create("x")
        with self.assertRaises(WorktreeError):
            WorktreeManager(self.root).remove("missing")


class ProcessManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_start_poll_wait_log_and_close(self) -> None:
        from my_agent.tools.processes import ProcessManager

        manager = ProcessManager(self.root)
        entry = manager.start("printf hello")
        self.assertTrue(manager.list())
        result = manager.wait(entry.id, timeout=5)
        self.assertIn("hello", manager.log(entry.id, 1000))
        self.assertFalse(result["running"])
        manager.close()
        self.assertEqual(manager.list(), [])

    def test_write_kill_and_missing_ids(self) -> None:
        from my_agent.tools.processes import ProcessManager

        manager = ProcessManager(self.root)
        entry = manager.start("cat")
        try:
            self.assertEqual(manager.write(entry.id, "ping\n"), "written")
            self.assertEqual(manager.poll(entry.id)["id"], entry.id)
            self.assertEqual(manager.kill(entry.id), f"terminated {entry.id}")
        finally:
            manager.close()
        with self.assertRaises(ValueError):
            manager.log("missing")
        with self.assertRaises(ValueError):
            manager.write("missing", "x")


class OrchestrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_goal_background_and_trajectory_handlers(self) -> None:
        from my_agent.goals import GoalStore
        from my_agent.session import Session
        from my_agent.tasks import TaskManager
        from my_agent.tools.orchestration import (
            background, goal, trajectory,
        )

        config = Config(workdir=self.root, session_dir=self.root / ".sessions")
        session = Session.new(config.session_dir, "t")
        session.append({"role": "user", "content": "hello"})
        ctx = SimpleNamespace(goals=GoalStore(self.root / "goals.json"),
                              tasks=TaskManager(lambda prompt: "ok"),
                              session=session, config=config,
                              task_state=SimpleNamespace(
                                  update=lambda *args, **kwargs: None))
        self.assertIn("goal", json.loads(goal(ctx, "set", "ship it")))
        self.assertIn("goal", json.loads(goal(ctx, "status")))
        self.assertTrue(json.loads(goal(ctx, "clear"))["cleared"])
        self.assertIn("error", json.loads(goal(ctx, "bogus")))
        submitted = json.loads(background(ctx, "submit", "work"))
        self.assertTrue(submitted["id"])
        self.assertIn("tasks", json.loads(background(ctx, "list")))
        exported = json.loads(trajectory(ctx, "out.json"))
        self.assertEqual(exported["messages"], 1)
        self.assertTrue((self.root / "out.json").exists())


class WebParsingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_search_parser_and_text_extractor(self) -> None:
        from my_agent.tools.web import (
            _SearchParser, _TextExtractor, _clean_url,
        )

        parser = _SearchParser()
        parser.feed('<a class="result__a" href="https://x">Title'
                    '<span class="result__snippet">Snippet</span></a>')
        self.assertEqual(parser.results[0]["title"], "Title")
        extractor = _TextExtractor()
        extractor.feed("<p>Hello</p><script>ignore</script><div>World</div>")
        text = extractor.text()
        self.assertIn("Hello", text)
        self.assertNotIn("ignore", text)
        self.assertEqual(
            _clean_url("https://duckduckgo.com/l/?uddg=https%3A%2F%2Fx"),
            "https://x")

    def test_web_fetch_and_http_request_with_fake_client(self) -> None:
        from my_agent.tools.registry import ToolContext
        from my_agent.tools.web import http_request, web_fetch

        config = Config(workdir=self.root, session_dir=self.root / ".sessions")
        ctx = ToolContext(config=config)

        import httpx

        captured: dict[str, object] = {}
        client_type = httpx.Client

        def client(*args, **kwargs):
            captured.update(kwargs)
            transport = httpx.MockTransport(lambda request: httpx.Response(
                200, headers={"content-type": "text/html"}, text="<p>Body text</p>"))
            return client_type(*args, transport=transport, **kwargs)

        with mock.patch("my_agent.tools.web.httpx.Client", client), \
                mock.patch("my_agent.tools.web.socket.getaddrinfo",
                           return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
            fetched = json.loads(web_fetch(ctx, "https://example.com/"))
            requested = json.loads(http_request(ctx, "GET", "https://example.com/"))
        self.assertIn("Body text", fetched["content"])
        self.assertEqual(requested["status"], 200)
        self.assertFalse(captured["trust_env"])


if __name__ == "__main__":
    unittest.main()
