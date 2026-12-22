"""Focused TUI phone-flow and focus tests."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from my_agent.config import Config
from my_agent.tui import AgentApp
from my_agent.ui.overlays import ShortcutsScreen
from my_agent.ui.palette import CommandPaletteScreen, PickerScreen


class PhoneFlowTests(unittest.TestCase):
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
            autonomy_mode="auto",
            auto_compact=False,
            toolsets={"core"},
            tracing=False,
            calibrate_effort=False,
            background_tasks=False,
            model_auto_fetch=False,
        )

    def run_app(self, scenario, size=(32, 18)) -> None:
        async def wrapper() -> None:
            app = AgentApp(self.config())
            async with app.run_test(size=size) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        with mock.patch.dict(os.environ, {
                "EMBER_AUTH_FILE": str(self.root / "auth.json")}):
            asyncio.run(wrapper())

    def test_shortcut_does_not_leak_and_restores_prompt_focus(self) -> None:
        async def scenario(app, pilot):
            prompt = app.query_one("#prompt")
            self.assertTrue(prompt.has_focus)

            await pilot.press("?")
            await pilot.pause()
            self.assertIsInstance(app.screen, ShortcutsScreen)
            self.assertEqual(prompt.value, "")

            await pilot.press("escape")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, ShortcutsScreen)
            self.assertTrue(prompt.has_focus)

            await pilot.press("h", "i")
            await pilot.pause()
            self.assertEqual(prompt.value, "hi")

        self.run_app(scenario)

    def test_shortcuts_modal_fits_narrow_phone_screens(self) -> None:
        for size in ((32, 18), (40, 22)):
            async def scenario(app, pilot):
                await pilot.press("?")
                await pilot.pause()
                screen = app.screen
                self.assertIsInstance(screen, ShortcutsScreen)
                body = screen.query_one("#shortcuts-body")
                hint = screen.query_one("#shortcuts-hint")
                rows = list(body.children)
                self.assertEqual(len(rows), len(app.shortcut_rows()))
                self.assertLessEqual(body.virtual_size.width, body.size.width)
                self.assertIn("Esc close", hint.render().plain)
                self.assertLessEqual(len(hint.render().plain), hint.size.width)
                self.assertTrue(all(r.region.right <= body.region.right
                                    for r in rows))
                self.assertGreater(body.max_scroll_y, 0)
                await pilot.press("pagedown")
                await pilot.pause()
                self.assertGreater(body.scroll_y, 0)
                await pilot.press("escape")
                await pilot.pause()
                self.assertNotIsInstance(app.screen, ShortcutsScreen)

            self.run_app(scenario, size=size)

    def test_question_mark_still_types_into_nonempty_draft(self) -> None:
        async def scenario(app, pilot):
            prompt = app.query_one("#prompt")
            await pilot.press("w", "h", "y", "?")
            await pilot.pause()
            self.assertEqual(prompt.value, "why?")
            self.assertNotIsInstance(app.screen, ShortcutsScreen)

        self.run_app(scenario)

    def test_landing_picker_dismissal_restores_prompt_focus(self) -> None:
        async def scenario(app, pilot):
            prompt = app.query_one("#prompt")
            for selector, screen_type in (
                ("#landing-commands", CommandPaletteScreen),
                ("#landing-models", PickerScreen),
                ("#landing-sessions", PickerScreen),
            ):
                # Click the center after the narrow layout has settled. The
                # button action is dispatched asynchronously after the click.
                button = app.query_one(selector)
                await pilot.pause()
                self.assertGreater(button.region.width, 0)
                self.assertGreater(button.region.height, 0)
                await pilot.click(selector, offset=(button.region.width // 2,
                                                    button.region.height // 2))
                for _ in range(30):
                    if isinstance(app.screen, screen_type):
                        break
                    await pilot.pause(0.05)
                self.assertIsInstance(app.screen, screen_type)
                await pilot.press("escape")
                await pilot.pause()
                self.assertNotIsInstance(app.screen, screen_type)
                self.assertTrue(prompt.has_focus)
                self.assertEqual(getattr(app.focused, "id", None), "prompt")
                await pilot.press("x")
                await pilot.pause()
                self.assertEqual(prompt.value, "x")
                prompt.value = ""
                await pilot.pause()

        self.run_app(scenario)

    def test_landing_restores_prompt_focus(self) -> None:
        async def scenario(app, pilot):
            prompt = app.query_one("#prompt")
            prompt.value = "draft"
            await pilot.pause()
            app._set_landing(False)
            await pilot.pause()
            app._command("/clear")
            await pilot.pause()
            self.assertTrue(app._landing)
            self.assertTrue(prompt.has_focus)

        self.run_app(scenario)


if __name__ == "__main__":
    unittest.main()
