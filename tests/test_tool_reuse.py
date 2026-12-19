"""Regression tests for stale tool/read cache reuse."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import deque
from pathlib import Path

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.llm import ChatResponse, ToolCall
from my_agent.tools.builtin import read_file


class ScriptedLLM:
    def __init__(self, responses, on_ask=None) -> None:
        self.responses = deque(responses)
        self.calls: list[list] = []
        self.on_ask = on_ask
        self.last_retries = 0

    def ask(self, messages, tools=None, on_delta=None):
        self.calls.append(list(messages))
        if self.on_ask is not None:
            self.on_ask(len(self.calls))
        return self.responses.popleft()

    def close(self) -> None:
        pass


def response(content: str = "", calls: list[ToolCall] | None = None) -> ChatResponse:
    return ChatResponse(content=content, tool_calls=calls or [],
                        usage={"prompt_tokens": 10, "completion_tokens": 5},
                        finish_reason="tool_calls" if calls else "stop")


def call(name: str, **args) -> ToolCall:
    return ToolCall(id=f"c-{name}", name=name,
                    arguments=json.dumps(args))


class ToolReuseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self, **overrides) -> Config:
        values: dict[str, object] = {
            "workdir": self.root,
            "session_dir": self.root / ".sessions",
            "context_dump_dir": self.root / ".dumps",
            "memory_file": self.root / "memory.json",
            "goals_file": self.root / "goals.json",
            "permissions_file": self.root / "permissions.json",
            "mcp_config": self.root / "mcp.json",
            "custom_models_file": self.root / "custom_models.json",
            "keymap_file": self.root / "keymap.json",
            "autonomy_mode": "auto",
            "max_steps": 8,
            "auto_verify": False,
            "checkpoints": False,
            "tracing": False,
            "calibrate_effort": False,
            "adaptive_planning": False,
            "behaviour_probes": False,
            "eager_compact": False,
            "background_tasks": False,
            "toolsets": {"core"},
        }
        values.update(overrides)
        return Config(**values)  # type: ignore[arg-type]

    def ctx(self, **overrides):
        config = self.config(**overrides)
        cache: dict = {}
        ctx = type("Ctx", (), {"config": config, "read_cache": cache})()
        return ctx, cache

    @staticmethod
    def tool_payloads(agent: Agent) -> list[dict]:
        rows = []
        for message in agent.session.messages:
            if message.get("role") != "tool":
                continue
            try:
                rows.append(json.loads(str(message.get("content") or "{}")))
            except json.JSONDecodeError:
                pass
        return rows

    def run_agent(self, responses, **overrides):
        config = self.config(**overrides)
        agent = Agent(config)
        self.addCleanup(agent.close)
        scripted = ScriptedLLM(responses)
        agent.llm = scripted
        agent.context.llm = scripted
        return agent, scripted

    def test_read_file_duplicate_cache_uses_stamp_and_range(self) -> None:
        (self.root / "sample.py").write_text("alpha = 1\nbeta = 2\n",
                                             encoding="utf-8")
        ctx, cache = self.ctx()
        first = json.loads(read_file(ctx, path="sample.py"))
        self.assertFalse(first["truncated"])
        self.assertEqual(first["total_lines"], 2)
        self.assertEqual(first["offset"], 0)
        self.assertEqual(first["limit"], 0)
        self.assertEqual(first["returned_lines"], 2)
        self.assertEqual(len(cache), 1)
        cache_key = next(iter(cache))
        self.assertIsInstance(cache_key, tuple)
        self.assertEqual(cache_key[-2:], (0, 0))
        self.assertEqual(len(cache_key), 8)
        second = json.loads(read_file(ctx, path="sample.py"))
        self.assertTrue(second["cached"])
        self.assertNotIn("content", second)
        self.assertEqual(second["excerpt"], first["content"])
        # Same size and range, but a new file stamp must not reuse old text.
        (self.root / "sample.py").write_text("gamma = 3\nbeta = 2\n",
                                             encoding="utf-8")
        third = json.loads(read_file(ctx, path="sample.py"))
        self.assertNotIn("cached", third)
        self.assertIn("gamma = 3", third["content"])
        self.assertEqual(len(cache), 2)

    def test_read_file_rejects_negative_ranges_and_protected_paths(self) -> None:
        (self.root / "sample.py").write_text("alpha = 1\n", encoding="utf-8")
        (self.root / ".env").write_text("SECRET=value\n", encoding="utf-8")
        ctx, cache = self.ctx()
        for offset, limit in ((-1, 0), (0, -1), (-2, -3)):
            result = json.loads(read_file(ctx, path="sample.py", offset=offset,
                                          limit=limit))
            self.assertIn("error", result)
        denied = json.loads(read_file(ctx, path=".env", offset=-1))
        self.assertIn("protected", denied["error"])
        self.assertEqual(cache, {})

    def test_read_file_truncation_has_metadata_hint_and_is_not_cached(self) -> None:
        (self.root / "long.txt").write_text(
            "\n".join(f"line {index}" for index in range(40)), encoding="utf-8")
        ctx, cache = self.ctx(max_output=60)
        first = json.loads(read_file(ctx, path="long.txt"))
        self.assertTrue(first["truncated"])
        self.assertGreater(first["returned_lines"], 0)
        self.assertIn("next_offset", first)
        self.assertIn("offset=", first["hint"])
        self.assertIn("truncated", first["content"])
        self.assertEqual(cache, {})
        second = json.loads(read_file(ctx, path="long.txt"))
        self.assertNotIn("cached", second)
        self.assertTrue(second["truncated"])

    def test_read_file_cache_is_bounded_and_marker_only_when_compact(self) -> None:
        ctx, cache = self.ctx(compact_report_metadata=True)
        for index in range(70):
            name = f"f{index}.txt"
            (self.root / name).write_text(f"content {index}\n", encoding="utf-8")
            json.loads(read_file(ctx, path=name))
        self.assertLessEqual(len(cache), 64)
        self.assertTrue(cache)
        self.assertTrue(all(value == "" for value in cache.values()))

        ctx2, cache2 = self.ctx()
        (self.root / "big.txt").write_text("x" * 5000 + "\n", encoding="utf-8")
        json.loads(read_file(ctx2, path="big.txt"))
        self.assertTrue(cache2)
        self.assertTrue(all(len(value) <= 800 for value in cache2.values()))

    def test_agent_reuses_unchanged_query_and_sees_external_edit(self) -> None:
        (self.root / "app.py").write_text("x = 1\n", encoding="utf-8")
        responses = [
            response(calls=[call("glob", pattern="*.py")]),
            response(calls=[call("glob", pattern="*.py")]),
            response("done"),
        ]

        def on_ask(number: int) -> None:
            if number == 2:
                (self.root / "external.py").write_text("y = 2\n",
                                                       encoding="utf-8")

        config = self.config()
        agent = Agent(config)
        self.addCleanup(agent.close)
        scripted = ScriptedLLM(responses, on_ask=on_ask)
        agent.llm = scripted
        agent.context.llm = scripted
        agent.run("list python files")
        rows = self.tool_payloads(agent)
        globs = [row for row in rows if "matches" in row]
        self.assertEqual(len(globs), 2)
        self.assertIn("external.py", globs[1]["matches"])

        # Without an external edit the same query is suppressed.
        agent2, _ = self.run_agent([
            response(calls=[call("glob", pattern="*.py")]),
            response(calls=[call("glob", pattern="*.py")]),
            response("done"),
        ])
        agent2.run("list python files")
        self.assertTrue(any(row.get("cached") for row in self.tool_payloads(agent2)))

    def test_failed_shell_and_unknown_process_invalidate_query_cache(self) -> None:
        (self.root / "app.py").write_text("x = 1\n", encoding="utf-8")
        agent, _ = self.run_agent([
            response(calls=[call("glob", pattern="*.py")]),
            response(calls=[call("terminal", command="ember_missing_command_xyz")]),
            response(calls=[call("glob", pattern="*.py")]),
            response(calls=[call("process", action="bogus")]),
            response(calls=[call("glob", pattern="*.py")]),
            response("done"),
        ])
        agent.run("list python files")
        globs = [row for row in self.tool_payloads(agent) if "matches" in row]
        self.assertEqual(len(globs), 3)
        self.assertFalse(any(row.get("cached") for row in globs))

    def test_failed_mutating_shell_invalidates_read_cache(self) -> None:
        target = self.root / "note.txt"
        target.write_text("old\n", encoding="utf-8")
        agent, _ = self.run_agent([
            response(calls=[call("read_file", path="note.txt")]),
            response(calls=[call(
                "terminal",
                command="printf 'new\\n' > note.txt; false")]),
            response(calls=[call("read_file", path="note.txt")]),
            response("done"),
        ])
        agent.run("read note.txt")
        reads = [row for row in self.tool_payloads(agent)
                 if "total_lines" in row]
        self.assertEqual(len(reads), 2)
        self.assertNotIn("cached", reads[1])
        self.assertIn("new", reads[1]["content"])

    def test_model_led_duplicate_read_still_uses_cache(self) -> None:
        (self.root / "note.txt").write_text("hello\n", encoding="utf-8")
        agent, _ = self.run_agent([
            response(calls=[call("read_file", path="note.txt")]),
            response(calls=[call("read_file", path="note.txt")]),
            response("done"),
        ], model_led=True)
        self.assertEqual(agent.run("read note.txt"), "done")
        rows = [row for row in self.tool_payloads(agent)
                if "total_lines" in row or row.get("cached")]
        self.assertTrue(any(row.get("cached") for row in rows))


if __name__ == "__main__":
    unittest.main()
