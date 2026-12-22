"""Focused TUI modal key ownership, scroll, jump and preference tests."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from my_agent.config import Config
from my_agent.tui import AgentApp
from my_agent.ui.approval import ApprovalReviewScreen, PermissionBar
from my_agent.ui.diff_view import DiffScreen
from my_agent.ui.palette import CommandPaletteScreen
from my_agent.ui.widgets import Composer


class ModalControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self) -> Config:
        return Config(
            workdir=self.root,
            session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            mcp_config=self.root / "mcp.json",
            custom_models_file=self.root / "custom_models.json",
            keymap_file=self.root / "keymap.json",
            log_file=str(self.root / "logs" / "ember.log"),
            autonomy_mode="auto", auto_compact=False, toolsets={"core"},
            tracing=False, calibrate_effort=False, background_tasks=False,
            subagent_timeout=10)

    def run_app(self, scenario, size=(90, 26)) -> None:
        async def wrapper() -> None:
            app = AgentApp(self.config())
            async with app.run_test(size=size) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        env = {"EMBER_AUTH_FILE": str(self.root / "auth.json"),
               "EMBER_REDUCED_MOTION": "", "EMBER_ANIMATIONS": "",
               "EMBER_SCREEN_READER": ""}
        with mock.patch.dict(os.environ, env):
            asyncio.run(wrapper())

    async def wait_visible(self, pilot, bar) -> None:
        for _ in range(100):
            await pilot.pause(0.02)
            if bar.has_class("visible"):
                return
        self.fail("permission bar did not appear")

    def start_ask(self, app, question, options=None):
        result: dict[str, str] = {}
        thread = threading.Thread(
            target=lambda: result.update(
                value=app._thread_ask(question, options)), daemon=True)
        thread.start()
        return result, thread

    def test_palette_blocks_permission_keys_for_pending_question(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            result, thread = self.start_ask(
                app, "Which name should I use?", ["Alice", "Bob"])
            bar = app.query_one("#permission", PermissionBar)
            await self.wait_visible(pilot, bar)
            self.assertTrue(bar.has_class("question"))

            await pilot.press("ctrl+p")
            await pilot.pause()
            self.assertIsInstance(app.screen, CommandPaletteScreen)
            await pilot.press("escape")
            await pilot.pause()

            self.assertNotIsInstance(app.screen, CommandPaletteScreen)
            self.assertTrue(bar.has_class("visible"))
            self.assertIn("question", bar.classes)
            self.assertEqual(result, {})
            self.assertTrue(thread.is_alive())

            await pilot.press("down")
            await pilot.pause()
            self.assertEqual(bar.selected_option, 0)
            await pilot.press("escape")
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self.assertIn(result.get("value"), {"", "d"})
            self.assertFalse(bar.has_class("visible"))

        self.run_app(scenario)

    def test_approval_review_owns_keys_and_restores_shortcuts(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            payload = "x\n" * ApprovalReviewScreen.PAGE_SIZE + "TAIL"
            question = (
                "Permission: Write files\nTool: write_file\n"
                "Target: big.txt\n\n" + payload)
            result, thread = self.start_ask(app, question)
            bar = app.query_one("#permission", PermissionBar)
            await self.wait_visible(pilot, bar)

            await pilot.press("a")
            await pilot.pause()
            self.assertIsInstance(app.screen, ApprovalReviewScreen)
            review = app.screen
            await pilot.press("ctrl+right")
            await pilot.pause()
            self.assertEqual(review.page, 1)

            # Permission shortcuts must not leak through the review modal.
            for key in ("d", "a", "v", "e", "escape"):
                await pilot.press(key)
                await pilot.pause()
                if key == "escape":
                    break
            # Esc on the modal only closes review; it never denies/double-fires.
            self.assertNotIsInstance(app.screen, ApprovalReviewScreen)
            self.assertTrue(bar.has_class("visible"))
            self.assertEqual(result, {})
            self.assertTrue(thread.is_alive())

            await pilot.press("escape")
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result.get("value"), "d")
            self.assertFalse(bar.has_class("visible"))

        self.run_app(scenario, size=(80, 24))

    def test_approval_shortcuts_still_work_after_review(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            payload = "x\n" * ApprovalReviewScreen.PAGE_SIZE + "TAIL"
            question = (
                "Permission: Write files\nTool: write_file\n"
                "Target: big.txt\n\n" + payload)
            result, thread = self.start_ask(app, question)
            bar = app.query_one("#permission", PermissionBar)
            await self.wait_visible(pilot, bar)

            await pilot.press("v")
            await pilot.pause()
            self.assertIsInstance(app.screen, ApprovalReviewScreen)
            await pilot.press("escape")
            await pilot.pause()
            self.assertTrue(bar.has_class("visible"))
            self.assertEqual(result, {})

            # Once review was opened from the bar, allow no longer re-opens it.
            await pilot.press("a")
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result.get("value"), "a")
            self.assertFalse(bar.has_class("visible"))

        self.run_app(scenario, size=(80, 24))

    def test_escape_on_bare_approval_explicitly_denies(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            result, thread = self.start_ask(
                app, "Permission: Run a shell command\nTool: terminal\n"
                     "Target: echo hi\n\n{}")
            bar = app.query_one("#permission", PermissionBar)
            await self.wait_visible(pilot, bar)
            self.assertFalse(bar.has_class("question"))
            app._busy = True
            app.cancelled.clear()
            await pilot.press("escape")
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result.get("value"), "d")
            self.assertFalse(bar.has_class("visible"))
            self.assertFalse(app.cancelled.is_set())
            app._busy = False

        self.run_app(scenario)

    def test_page_keys_scroll_modal_not_transcript(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            for index in range(app.size.height * 2):
                app._notice(f"line {index}")
            await pilot.pause()
            view = app._view()
            view.scroll_end(animate=False)
            await pilot.pause()
            before = view.scroll_offset.y
            self.assertGreater(before, 0)

            diff = DiffScreen({
                "a.py": "\n".join(f"+line {i}" for i in range(200)),
            })
            app.push_screen(diff)
            await pilot.pause()
            pane = diff.query_one("#diff-pane")
            self.assertEqual(pane.scroll_offset.y, 0)
            await pilot.press("pagedown")
            await pilot.pause()
            self.assertGreater(pane.scroll_offset.y, 0)
            self.assertEqual(view.scroll_offset.y, before)

            await pilot.press("pageup")
            await pilot.pause()
            self.assertEqual(pane.scroll_offset.y, 0)
            self.assertEqual(view.scroll_offset.y, before)
            await pilot.press("escape")
            await pilot.pause()

        self.run_app(scenario, size=(80, 20))

    def test_ctrl_end_jumps_latest_and_preserves_composer_editing(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            for index in range(app.size.height * 2):
                app._notice(f"line {index}")
            await pilot.pause()
            view = app._view()
            for _ in range(100):
                if view.max_scroll_y > 0:
                    break
                await pilot.pause(0.03)
            self.assertGreater(view.max_scroll_y, 0)
            view.scroll_home(animate=False)
            for _ in range(100):
                if view.scroll_y == 0 and not view.following:
                    break
                await pilot.pause(0.03)
            self.assertFalse(view.following)
            for _ in range(50):
                if app.query_one("#jump").display:
                    break
                await pilot.pause(0.03)
            else:
                self.fail("jump control did not appear after scrolling away")
            self.assertIn("Ctrl+End", app.query_one("#jump").render().plain)
            self.assertTrue(any(key.title() == "Ctrl+End"
                                for key, _ in app.shortcut_rows()))

            prompt = app.query_one("#prompt", Composer)
            prompt.value = "alpha\nbeta"
            prompt.cursor_location = (0, 0)
            prompt.focus()
            await pilot.press("end")
            await pilot.pause()
            self.assertEqual(prompt.cursor_location, (0, 5))
            await pilot.press("home")
            await pilot.pause()
            self.assertEqual(prompt.cursor_location, (0, 0))

            await pilot.press("ctrl+end")
            for _ in range(50):
                if view.scroll_y == view.max_scroll_y:
                    break
                await pilot.pause(0.03)
            self.assertTrue(view.following)
            self.assertEqual(view.scroll_y, view.max_scroll_y)
            for _ in range(50):
                if not app.query_one("#jump").display:
                    break
                await pilot.pause(0.03)
            else:
                self.fail("jump control stayed visible after Ctrl+End")
            self.assertEqual(prompt.value, "alpha\nbeta")
            self.assertEqual(prompt.cursor_location, (0, 0))

        self.run_app(scenario, size=(80, 20))

    def test_a11y_and_reduced_motion_preferences_persist(self) -> None:
        async def first(app, pilot):
            app._command("/animations off")
            self.assertTrue(app.config.reduced_motion)
            app._command("/a11y on")
            self.assertTrue(app.config.screen_reader)

        self.run_app(first, size=(80, 24))
        data = json.loads((self.root / ".sessions" / "tabs.json").read_text())
        self.assertTrue(data.get("reduced_motion"))
        self.assertTrue(data.get("screen_reader"))

        async def second(app, pilot):
            self.assertTrue(app.config.reduced_motion)
            self.assertTrue(app.config.screen_reader)
            self.assertEqual(app.animation_level, "none")
            self.assertEqual(app.theme, "ember-contrast")
            self.assertTrue(app.has_class("screen-reader"))
            app._command("/a11y off")
            self.assertFalse(app.config.reduced_motion)
            self.assertFalse(app.config.screen_reader)

        self.run_app(second, size=(80, 24))
        data = json.loads((self.root / ".sessions" / "tabs.json").read_text())
        self.assertFalse(data.get("reduced_motion"))
        self.assertFalse(data.get("screen_reader"))

        async def third(app, pilot):
            self.assertFalse(app.config.reduced_motion)
            self.assertFalse(app.config.screen_reader)
            self.assertNotEqual(app.theme, "ember-contrast")
            self.assertFalse(app.has_class("screen-reader"))

        self.run_app(third, size=(80, 24))


if __name__ == "__main__":
    unittest.main()
