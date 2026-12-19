"""Regression tests for @mention completion and workspace file cache reuse."""

from __future__ import annotations

import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from my_agent.config import Config
from my_agent.gitignore import iter_files
from my_agent.tui import AgentApp
from my_agent.ui.widgets import Composer


class MentionUXTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self, workdir: Path | None = None) -> Config:
        root = workdir or self.root
        return Config(
            workdir=root,
            session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            mcp_config=self.root / "mcp.json",
            custom_models_file=self.root / "custom_models.json",
            keymap_file=self.root / "keymap.json",
            log_file=str(self.root / "logs" / "ember.log"),
            autonomy_mode="auto",
            auto_compact=False,
            toolsets={"core"},
            tracing=False,
            calibrate_effort=False,
            background_tasks=False,
            subagent_timeout=10,
        )

    def run_app(self, scenario, workdir: Path | None = None,
                size: tuple[int, int] = (48, 24)) -> None:
        async def wrapper() -> None:
            app = AgentApp(self.config(workdir))
            async with app.run_test(size=size) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    def test_click_file_suggestion_preserves_draft_and_next_enter_sends(self) -> None:
        (self.root / "parser.py").write_text("print(1)\n", encoding="utf-8")

        async def scenario(app, pilot):
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "Please inspect @pars"
            prompt.cursor_location = (0, len(prompt.value))
            await pilot.pause()
            self.assertIn("@parser.py", app._suggestions)
            self.assertTrue(app.query_one("#suggestions").has_class("visible"))

            with mock.patch.object(app, "_execute_slash") as slash, \
                    mock.patch.object(app, "_submit") as submit:
                await pilot.click(".suggestion-row")
                await pilot.pause()
                slash.assert_not_called()
                submit.assert_not_called()
                self.assertEqual(prompt.value, "Please inspect @parser.py")
                self.assertEqual(prompt.cursor_location,
                                 (0, len("Please inspect @parser.py")))
                self.assertEqual(app._suggestions, [])
                self.assertEqual(app._suggestion_rows, [])
                self.assertFalse(app.query_one("#suggestions").has_class("visible"))
                self.assertFalse(app.has_class("suggesting"))
                self.assertEqual(len(app.query(".suggestion-row.selected")), 0)
                self.assertTrue(prompt.has_focus)

                # The completion must not reopen the menu and trap Enter.
                await pilot.press("enter")
                await pilot.pause()
                submit.assert_called_once_with("Please inspect @parser.py")

        self.run_app(scenario)

    def test_enter_completion_preserves_multiline_draft_and_second_enter_sends(self) -> None:
        (self.root / "parser.py").write_text("print(1)\n", encoding="utf-8")

        async def scenario(app, pilot):
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "first line\nPlease inspect @pars"
            await pilot.pause()
            self.assertIn("@parser.py", app._suggestions)

            with mock.patch.object(app, "_submit") as submit:
                await pilot.press("enter")
                await pilot.pause()
                expected = "first line\nPlease inspect @parser.py"
                self.assertEqual(prompt.value, expected)
                self.assertEqual(prompt.cursor_location,
                                 (1, len("Please inspect @parser.py")))
                self.assertEqual(app._suggestions, [])
                self.assertFalse(app.query_one("#suggestions").has_class("visible"))
                submit.assert_not_called()

                await pilot.press("enter")
                await pilot.pause()
                submit.assert_called_once_with(expected)

        self.run_app(scenario)

    def test_click_completion_preserves_cursor_before_mention(self) -> None:
        (self.root / "parser.py").write_text("print(1)\n", encoding="utf-8")

        async def scenario(app, pilot):
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "Please inspect @pars"
            prompt.cursor_location = (0, len("Please "))
            await pilot.pause()
            self.assertIn("@parser.py", app._suggestions)
            await pilot.click(".suggestion-row")
            await pilot.pause()
            self.assertEqual(prompt.value, "Please inspect @parser.py")
            self.assertEqual(prompt.cursor_location, (0, len("Please ")))
            self.assertEqual(app._suggestions, [])

        self.run_app(scenario)

    def test_click_agent_mention_preserves_draft(self) -> None:
        async def scenario(app, pilot):
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "ask @exp"
            await pilot.pause()
            self.assertIn("@explore", app._suggestions)
            await pilot.click(".suggestion-row")
            await pilot.pause()
            self.assertEqual(prompt.value, "ask @explore")
            self.assertEqual(prompt.cursor_location, (0, len("ask @explore")))
            self.assertEqual(app._suggestions, [])
            self.assertFalse(app.query_one("#suggestions").has_class("visible"))

        self.run_app(scenario)

    def test_slash_click_still_executes_command_immediately(self) -> None:
        async def scenario(app, pilot):
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "/eff"
            await pilot.pause()
            self.assertTrue(app._suggestions)
            await pilot.click(".suggestion-row")
            await pilot.pause()
            self.assertEqual(prompt.value, "")
            self.assertTrue(app.query_one("#effort").has_class("visible"))

        self.run_app(scenario, size=(90, 26))

    def test_workspace_file_cache_caches_empty_results(self) -> None:
        empty = self.root / "empty"
        empty.mkdir()

        async def scenario(app, pilot):
            with mock.patch("my_agent.gitignore.iter_files",
                            wraps=iter_files) as scan:
                self.assertEqual(app._workspace_files(), [])
                self.assertEqual(app._workspace_files(), [])
                self.assertEqual(scan.call_count, 1)

        self.run_app(scenario, workdir=empty)

    def test_workspace_file_cache_keys_resolved_workdir(self) -> None:
        first = self.root / "first"
        second = self.root / "second"
        first.mkdir()
        second.mkdir()
        (first / "one.py").write_text("1\n", encoding="utf-8")
        (second / "two.py").write_text("2\n", encoding="utf-8")

        async def scenario(app, pilot):
            self.assertEqual(app._workspace_files(), ["one.py"])
            app.config.workdir = second
            self.assertEqual(app._workspace_files(), ["two.py"])

        self.run_app(scenario, workdir=first)

    def test_workspace_file_cache_skips_failed_scans(self) -> None:
        workspace = self.root / "workspace"
        workspace.mkdir()
        (workspace / "one.py").write_text("1\n", encoding="utf-8")

        async def scenario(app, pilot):
            with mock.patch("my_agent.gitignore.iter_files",
                            side_effect=OSError("boom")) as scan:
                self.assertEqual(app._workspace_files(), [])
                self.assertEqual(app._workspace_files(), [])
                self.assertEqual(scan.call_count, 2)
            self.assertEqual(app._workspace_files(), ["one.py"])

        self.run_app(scenario, workdir=workspace)

    def test_file_cache_expiry_lets_tui_suggest_new_files(self) -> None:
        (self.root / "alpha.py").write_text("1\n", encoding="utf-8")

        async def scenario(app, pilot):
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "Please inspect @"
            await pilot.pause()
            self.assertIn("@alpha.py", app._suggestions)

            (self.root / "beta.py").write_text("2\n", encoding="utf-8")
            app._on_value_changed("Please inspect @")
            await pilot.pause()
            self.assertNotIn("@beta.py", app._suggestions)

            future = time.monotonic() + 10.0
            with mock.patch("my_agent.tui.time.monotonic", return_value=future):
                app._on_value_changed("Please inspect @be")
            await pilot.pause()
            self.assertIn("@beta.py", app._suggestions)

        self.run_app(scenario)


if __name__ == "__main__":
    unittest.main()
