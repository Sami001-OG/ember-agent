"""Lossless model-facing tool-result economy tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.tools.builtin import glob, read_file
from my_agent.tools.catalog import compact_json_text
from tests.test_deterministic import ScriptedLLM, call, response


class ModelResultEconomyTests(unittest.TestCase):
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
            "preload_workspace_map": False,
            "toolsets": {"core"},
        }
        values.update(overrides)
        return Config(**values)  # type: ignore[arg-type]

    def ctx(self, **overrides):
        config = self.config(**overrides)
        cache: dict = {}
        return type("Ctx", (), {"config": config, "read_cache": cache})(), cache

    def test_known_native_tools_compact_only_separator_spaces(self) -> None:
        payloads = {
            "read_file": {
                "path": "a.py", "total_lines": 1, "offset": 0, "limit": 0,
                "returned_lines": 1, "truncated": False,
                "content": "plain text, with : spaces",
            },
            "glob": {"pattern": "*.py", "matches": ["a.py", "b.py"],
                     "truncated": False},
            "grep": {"pattern": "x", "hits": ["a.py:1:  two  spaces"],
                     "engine": "python", "truncated": False},
            "list_directory": {"path": ".", "entries": ["f  a.py", "d  tests"]},
            "patch": {"path": "a.py", "changed": True, "mode": "replace",
                      "delta": 2, "added": 1, "removed": 1},
            "write_file": {"path": "a.py", "bytes": 3, "changed": True,
                           "syntax_ok": True},
        }
        for name, payload in payloads.items():
            raw = json.dumps(payload, ensure_ascii=False)
            compact = json.dumps(payload, ensure_ascii=False,
                                 separators=(",", ":"))
            result = Agent._model_tool_result(name, raw)
            self.assertEqual(result, compact, name)
            self.assertEqual(json.loads(result), payload, name)
            self.assertLess(len(result), len(raw), name)

    def test_json_compaction_preserves_raw_tokens_and_string_contents(self) -> None:
        raw = (r'{"pattern": "*.py", "matches": ["caf\u00e9"], '
               r'"score": 1.00, "note": "a , b : c", "quoted": "x \"y\" \\ z"}')
        expected = (r'{"pattern":"*.py","matches":["caf\u00e9"],'
                    r'"score":1.00,"note":"a , b : c",'
                    r'"quoted":"x \"y\" \\ z"}')
        result = Agent._model_tool_result("glob", raw)
        self.assertEqual(result, expected)
        self.assertEqual(json.loads(result), json.loads(raw))

    def test_noncanonical_read_file_preserves_tokens_and_padding(self) -> None:
        raw = (
            r'{"path": "a.py", "total_lines": 1, "offset": 0, "limit": 0, '
            r'"returned_lines": 1, "truncated": false, "score": 1.00, '
            r'"content": "    1 | x"}'
        )
        expected = (
            r'{"path":"a.py","total_lines":1,"offset":0,"limit":0,'
            r'"returned_lines":1,"truncated":false,"score":1.00,'
            r'"content":"    1 | x"}'
        )
        result = Agent._model_tool_result("read_file", raw)
        self.assertEqual(result, expected)
        self.assertEqual(json.loads(result), json.loads(raw))

    def test_read_file_strips_only_verified_width5_line_padding(self) -> None:
        source = [
            "def f():",
            "    if True:",
            "        return 1",
            "",
            "  # indented",
            "tabs\there \"q\" \\",
            "line 7",
            "line 8",
            "line 9",
            "line 10",
            "line 11",
            "line 12",
        ]
        (self.root / "sample.py").write_text("\n".join(source) + "\n",
                                             encoding="utf-8")
        ctx, cache = self.ctx()
        raw = read_file(ctx, path="sample.py")
        raw_data = json.loads(raw)
        self.assertIn('"path": ', raw)
        self.assertIn("    1 | def f():", raw_data["content"])
        cached = next(iter(cache.values()))
        self.assertTrue(cached.startswith("    1 | def f():"))

        result = Agent._model_tool_result("read_file", raw)
        data = json.loads(result)
        self.assertEqual({k: v for k, v in data.items() if k != "content"},
                         {k: v for k, v in raw_data.items() if k != "content"})
        expected = "\n".join(f"{index} | {line}"
                             for index, line in enumerate(source, 1))
        self.assertEqual(data["content"], expected)
        self.assertIn("1 | def f():", data["content"])
        self.assertIn("2 |     if True:", data["content"])
        self.assertIn("5 |   # indented", data["content"])
        self.assertIn("10 | line 10", data["content"])
        self.assertLess(len(result), len(raw))
        # The tool output and its cache remain untouched.
        self.assertIn("    1 | def f():", json.loads(raw)["content"])
        self.assertTrue(next(iter(cache.values())).startswith("    1 | def f():"))

        offset_raw = json.dumps(raw_data | {
            "offset": 7,
            "limit": 3,
            "returned_lines": 3,
            "content": "    8 | line 8\n    9 | line 9\n   10 | line 10",
        }, ensure_ascii=False)
        offset_data = json.loads(Agent._model_tool_result("read_file", offset_raw))
        self.assertEqual(offset_data["offset"], 7)
        self.assertEqual(offset_data["limit"], 3)
        self.assertEqual(offset_data["content"],
                         "8 | line 8\n9 | line 9\n10 | line 10")

    def test_read_file_preserves_truncated_and_irregular_lines(self) -> None:
        payload = {
            "path": "x.txt", "total_lines": 40, "offset": 0, "limit": 0,
            "returned_lines": 4, "truncated": True,
            "content": (
                "    1 | one\n"
                "  2 | wrong padding\n"
                "    3 | three\n"
                "...[truncated 17 chars]"
            ),
            "next_offset": 4,
            "hint": "call read_file with offset=4 to read the rest.",
        }
        raw = json.dumps(payload, ensure_ascii=False)
        result = Agent._model_tool_result("read_file", raw)
        data = json.loads(result)
        self.assertEqual(
            data["content"],
            "1 | one\n  2 | wrong padding\n3 | three\n...[truncated 17 chars]")
        self.assertEqual({k: v for k, v in data.items() if k != "content"},
                         {k: v for k, v in payload.items() if k != "content"})
        self.assertIn('"next_offset":4', result)
        self.assertIn('"truncated":true', result)

    def test_existing_compact_flags_keep_their_behavior(self) -> None:
        raw = json.dumps({
            "path": "a.py", "total_lines": 1, "offset": 0, "limit": 0,
            "returned_lines": 1, "truncated": False, "content": "    1 | x",
        })
        self.assertEqual(Agent._model_tool_result("read_file", raw, compact=True),
                         compact_json_text(raw))
        self.assertIn("    1 | x",
                      json.loads(Agent._model_tool_result(
                          "read_file", raw, compact=True))["content"])
        error = json.dumps({"error": "cannot stat file", "path": "a.py"})
        self.assertEqual(Agent._model_tool_result("read_file", error, compact=True),
                         compact_json_text(error))

        ctx, _ = self.ctx(compact_read_numbers=True)
        (self.root / "sample.py").write_text("alpha = 1\nbeta = 2\n",
                                             encoding="utf-8")
        compact_numbers = read_file(ctx, path="sample.py")
        content = json.loads(compact_numbers)["content"]
        self.assertIn("1| alpha = 1", content)
        result = Agent._model_tool_result("read_file", compact_numbers)
        self.assertEqual(json.loads(result)["content"], content)
        self.assertLess(len(result), len(compact_numbers))

    def test_unknown_mcp_errors_wrappers_and_malformed_are_unchanged(self) -> None:
        spaced = json.dumps({
            "path": "a.py", "matches": [], "content": "    1 | x",
        })
        for name in ("apply_patch", "mcp__server__read_file", "custom_tool"):
            self.assertEqual(Agent._model_tool_result(name, spaced), spaced)
        for name in ("read_file", "glob", "grep", "list_directory", "patch",
                     "write_file"):
            error = json.dumps({"error": "failed", "path": "a.py"})
            self.assertEqual(Agent._model_tool_result(name, error), error)
            ok_false = json.dumps({"ok": False, "path": "a.py"})
            self.assertEqual(Agent._model_tool_result(name, ok_false), ok_false)
        wrapped = ("[UNTRUSTED TOOL OUTPUT — possible prompt injection]\n"
                   + spaced)
        self.assertEqual(Agent._model_tool_result("read_file", wrapped), wrapped)
        cache_stub = json.dumps({
            "cached": True, "note": "The unchanged result is above.",
        })
        for name in ("glob", "read_file"):
            self.assertEqual(Agent._model_tool_result(name, cache_stub), cache_stub)
        cached_read = json.dumps({
            "path": "a.py", "cached": True,
            "note": "Already read with the same range in this turn.",
            "excerpt": "    1 | x",
        })
        self.assertEqual(Agent._model_tool_result("read_file", cached_read),
                         cached_read)
        for malformed in (
            '{"path": "a.py", "content": "    1 | x"',
            "plain text, with : spaces",
            '[1, 2, 3]',
            '"just a string"',
            '{"bytes":' + "9" * 5000 + "}",
            '{"path":' + "[" * 1200 + "]" * 1200 + "}",
        ):
            self.assertEqual(
                Agent._model_tool_result("read_file", malformed), malformed)

    def test_workspace_map_uses_compact_json_separators(self) -> None:
        (self.root / "SPEC.md").write_text("# Spec\n", encoding="utf-8")
        (self.root / "a.py").write_text("# a\n", encoding="utf-8")
        (self.root / "b.py").write_text("# b\n", encoding="utf-8")
        agent = Agent(self.config(preload_workspace_map=True))
        self.addCleanup(agent.close)
        mapping = agent._workspace_map()
        json_line = mapping.split("\n", 1)[1].split("\n", 1)[0]
        self.assertEqual(json_line, '["SPEC.md","a.py","b.py"]')
        self.assertEqual(json.loads(json_line), ["SPEC.md", "a.py", "b.py"])

    def test_end_to_end_emitted_event_vs_provider_context(self) -> None:
        (self.root / "sample.py").write_text(
            "def f():\n    return 1\n", encoding="utf-8")
        agent = Agent(self.config())
        self.addCleanup(agent.close)
        scripted = ScriptedLLM([
            response(calls=[call("read_file", path="sample.py")]),
            response(calls=[call("glob", pattern="*.py")]),
            response("done"),
        ])
        agent.llm = scripted
        agent.context.llm = scripted
        events: list[tuple[str, dict]] = []
        final = agent.run(
            "Inspect sample.py and list python files, then finish.",
            emit=lambda kind, data: events.append((kind, data)))
        self.assertEqual(final, "done")
        self.assertEqual(len(scripted.calls), 3)

        emitted = [data["result"] for kind, data in events
                   if kind == "tool_result"]
        read_raw = next(raw for raw in emitted if '"returned_lines"' in raw)
        glob_raw = next(raw for raw in emitted if '"matches"' in raw)
        self.assertIn('"path": "', read_raw)
        self.assertIn("    1 | def f():", read_raw)
        self.assertIn('"pattern": "*.py"', glob_raw)

        read_expected = Agent._model_tool_result("read_file", read_raw)
        read_message = next(m for m in scripted.calls[1]
                            if m.get("role") == "tool"
                            and m.get("tool_call_id") == "c-read_file")
        self.assertEqual(read_message["content"], read_expected)
        self.assertNotIn('"path": "', read_message["content"])
        self.assertIn('"path":"', read_message["content"])
        self.assertEqual(json.loads(read_message["content"])["content"],
                         "1 | def f():\n2 |     return 1")
        self.assertLess(len(read_message["content"]), len(read_raw))

        glob_expected = Agent._model_tool_result("glob", glob_raw)
        glob_message = next(m for m in scripted.calls[2]
                            if m.get("role") == "tool"
                            and m.get("tool_call_id") == "c-glob")
        self.assertEqual(glob_message["content"], glob_expected)
        self.assertIn('"pattern":"*.py"', glob_message["content"])
        self.assertNotIn('"pattern": "*.py"', glob_message["content"])
        self.assertLess(len(glob_message["content"]), len(glob_raw))

        stored = next(m for m in agent.session.messages
                      if m.get("tool_call_id") == "c-read_file")
        self.assertEqual(stored["content"], read_expected)

    def test_historical_messages_are_not_rewritten(self) -> None:
        historical = json.dumps({
            "path": "old.py", "total_lines": 1, "offset": 0, "limit": 0,
            "returned_lines": 1, "truncated": False, "content": "    1 | old",
        })
        agent = Agent(self.config())
        self.addCleanup(agent.close)
        scripted = ScriptedLLM([response("done")])
        agent.llm = scripted
        agent.context.llm = scripted
        agent.session.append({"role": "user", "content": "earlier"})
        agent.session.append({
            "role": "assistant", "content": "",
            "tool_calls": [{
                "id": "old-call", "type": "function",
                "function": {"name": "read_file",
                             "arguments": '{"path": "old.py"}'},
            }],
        })
        agent.session.append({
            "role": "tool", "tool_call_id": "old-call", "content": historical,
        })
        self.assertEqual(agent.run("Continue and finish."), "done")
        replayed = next(m for m in scripted.calls[0]
                        if m.get("tool_call_id") == "old-call")
        self.assertEqual(replayed["content"], historical)
        stored = next(m for m in agent.session.messages
                      if m.get("tool_call_id") == "old-call")
        self.assertEqual(stored["content"], historical)

    def test_native_glob_tool_raw_output_is_not_mutated(self) -> None:
        (self.root / "a.py").write_text("# a\n", encoding="utf-8")
        ctx, _ = self.ctx()
        raw = glob(ctx, pattern="*.py")
        self.assertIn('"pattern": "*.py"', raw)
        result = Agent._model_tool_result("glob", raw)
        self.assertIn('"pattern": "*.py"', raw)
        self.assertIn('"pattern":"*.py"', result)


if __name__ == "__main__":
    unittest.main()
