"""Coverage for CLI, diff viewer, exporters, git diff and web tools."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from my_agent.cli import app
from my_agent.config import Config
from my_agent.gitdiff import run as git_diff
from my_agent.session import Session
from my_agent.tools.registry import ToolContext


class SurfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self) -> Config:
        return Config(workdir=self.root, session_dir=self.root / ".sessions",
                      memory_file=self.root / "memory.json",
                      autonomy_mode="auto", verify_command="",
                      toolsets={"core"})

    def test_cli_help_and_local_commands(self) -> None:
        runner = CliRunner()
        result = runner.invoke(app, ["--help"])
        self.assertEqual(result.exit_code, 0)
        for args in (["tools"], ["stats"], ["sessions"], ["context"]):
            result = runner.invoke(app, args)
            self.assertEqual(result.exit_code, 0, f"{args}: {result.output}")

    def test_diff_screen_buttons(self) -> None:
        from textual.app import App
        from my_agent.ui.diff_view import DiffScreen

        async def scenario() -> None:
            screen = DiffScreen({"a.py": "-old\n+new", "b.py": "+added"})

            class Host(App):
                def compose(self):
                    yield from ()

            host = Host()
            async with host.run_test() as pilot:
                host.push_screen(screen)
                await pilot.pause()
                await pilot.click("#file-1")
                self.assertEqual(screen.current, "b.py")
                await pilot.click("#close-diff")
                await pilot.pause()
                self.assertNotIsInstance(host.screen, DiffScreen)

        asyncio.run(scenario())

    def test_exporters_round_trip(self) -> None:
        from my_agent.exporters import (export_html, export_json, export_jsonl,
                                        export_markdown)

        session = Session.new(self.root / ".sessions", "export")
        session.append({"role": "user", "content": "LLM_API_KEY=supersecretvalue123"})
        session.append({"role": "assistant", "content": "done",
                        "reasoning": "the key is LLM_API_KEY=supersecretvalue123"})
        session.record_ui_turn({"id": "turn-1",
                                "answer": "LLM_API_KEY=supersecretvalue123"})
        for exporter, suffix in ((export_json, "json"), (export_jsonl, "jsonl"),
                                 (export_markdown, "md"), (export_html, "html")):
            target = self.root / f"out.{suffix}"
            count = exporter(session, target, True)
            self.assertGreater(count, 0)
            self.assertNotIn("supersecretvalue123", target.read_text())

    def test_agent_exports_include_reasoning_actions_and_results(self) -> None:
        from my_agent.exporters import (export_html, export_json, export_jsonl,
                                        export_markdown)

        session = Session.new(self.root / ".sessions", "agent export")
        session.append({"role": "user", "content": "inspect x.py"})
        session.append({
            "role": "assistant", "content": "Reading now.", "ui_turn": "turn-1",
            "reasoning": "I need to inspect the file first.",
            "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "read_file",
                             "arguments": json.dumps({"path": "x.py"})},
            }],
        })
        session.append({"role": "tool", "tool_call_id": "c1",
                        "content": "print('hi')"})
        session.append({"role": "assistant", "content": "Done.",
                        "reasoning": "The file is fine.", "ui_turn": "turn-1"})
        session.record_ui_turn({"id": "turn-1", "outcome": "complete",
                                "verification": "passed", "steps": 2})

        json_target = self.root / "agent.json"
        export_json(session, json_target)
        payload = json.loads(json_target.read_text())
        self.assertEqual(payload["messages"][1]["reasoning"],
                         "I need to inspect the file first.")
        self.assertEqual(payload["turns"][0]["outcome"], "complete")

        jsonl_target = self.root / "agent.jsonl"
        export_jsonl(session, jsonl_target)
        rows = [json.loads(line) for line in
                jsonl_target.read_text().splitlines() if line.strip()]
        self.assertEqual(rows[0]["type"], "session")
        self.assertTrue(any(row["type"] == "message"
                            and row.get("reasoning") == "The file is fine."
                            for row in rows))
        tool_row = next(row for row in rows if row["type"] == "message"
                        and row.get("role") == "tool")
        self.assertEqual(tool_row["content"], "print('hi')")
        self.assertEqual(tool_row["name"], "read_file")
        self.assertEqual(rows[-1]["type"], "turn")

        markdown_target = self.root / "agent.md"
        export_markdown(session, markdown_target)
        text = markdown_target.read_text()
        for needle in ("Reasoning", "tool: read_file", "x.py", "print('hi')", "Done."):
            self.assertIn(needle, text)

        html_target = self.root / "agent.html"
        export_html(session, html_target)
        text = html_target.read_text()
        for needle in ("Reasoning", "read_file", "print(&#x27;hi&#x27;)"):
            self.assertIn(needle, text)

    def test_gitdiff_staged_changes_in_real_repo(self) -> None:
        import subprocess

        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        (self.root / "a.txt").write_text("one\n", encoding="utf-8")
        subprocess.run(["git", "add", "a.txt"], cwd=self.root, check=True)
        output, ok = git_diff(self.root, "staged")
        self.assertTrue(ok, output)
        self.assertIn("a.txt", output)

    def test_gitdiff_collects_changes(self) -> None:
        import subprocess

        subprocess.run(["git", "init", "-q"], cwd=self.root, check=False)
        (self.root / "a.txt").write_text("hello\n")
        output, ok = git_diff(self.root, "diff")
        self.assertIsInstance(output, str)
        self.assertIsInstance(ok, bool)

    def test_web_tools_are_testable_without_network(self) -> None:
        from my_agent.tools.web import web_fetch, web_search

        ctx = ToolContext(config=self.config())
        report = json.loads(web_fetch(ctx, "file:///etc/passwd"))
        self.assertIn("error", report)
        import httpx

        client_type = httpx.Client
        transport = httpx.MockTransport(lambda request: httpx.Response(
            200, headers={"content-type": "text/plain"}, text="hello world"))
        with patch("my_agent.tools.web.pin_url", side_effect=lambda u: (u, "example.com")), \
                patch("my_agent.tools.web.httpx.Client", side_effect=lambda **kw: client_type(
                    transport=transport, **kw)):
            report = json.loads(web_fetch(ctx, "https://example.com/"))
            self.assertEqual(report["status"], 200)
            report = json.loads(web_search(ctx, "nothing"))
            self.assertIn("results", report)

    def test_worktree_manager_outside_repo(self) -> None:
        from my_agent.worktrees import WorktreeManager

        manager = WorktreeManager(self.root)
        self.assertFalse(manager.is_repo())
        self.assertEqual(manager.list(), [])
        from my_agent.worktrees import WorktreeError
        with self.assertRaises(WorktreeError):
            manager.create("lane")


if __name__ == "__main__":
    unittest.main()
