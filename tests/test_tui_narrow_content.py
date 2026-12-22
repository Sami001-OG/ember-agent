"""Narrow terminal coverage for activity controls and fenced code."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rich.cells import cell_len

from my_agent.config import Config
from my_agent.tui import AgentApp
from my_agent.ui.widgets import ActivityBar, ActivityTab, ACTIVITY_TABS


class NarrowContentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self) -> Config:
        return Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            custom_models_file=self.root / "custom_models.json",
            autonomy_mode="auto", auto_compact=False,
            toolsets={"core"}, tracing=False, calibrate_effort=False,
        )

    def run_app(self, scenario, size=(32, 24)) -> None:
        async def wrapper() -> None:
            app = AgentApp(self.config())
            async with app.run_test(size=size) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        with mock.patch.dict(os.environ, {
                "EMBER_AUTH_FILE": str(self.root / "auth.json")}):
            asyncio.run(wrapper())

    def test_activity_tabs_keep_counts_and_fit_narrow_bar(self) -> None:
        for width in (32, 40):
            async def scenario(app, pilot, width=width):
                app._set_landing(False)
                app.action_activity_tab("agents")
                await pilot.pause()
                # Hold injected counters against the periodic activity refresh.
                app._update_activity_bar = lambda: None
                bar = app.query_one("#activity-bar", ActivityBar)
                self.assertEqual(list(bar.tabs), list(ACTIVITY_TABS))
                self.assertEqual(len(app.query(ActivityTab)), 5)
                for counts in (
                    {tab: 0 for tab in ACTIVITY_TABS},
                    {tab: index + 1 for index, tab in enumerate(ACTIVITY_TABS)},
                ):
                    bar.set_counts(counts, "agents", True)
                    await pilot.pause()
                    for tab, widget in bar.tabs.items():
                        text = widget.render().plain
                        self.assertTrue(widget.display)
                        self.assertIn(str(counts[tab]), text)
                        self.assertTrue(text.strip())
                        self.assertGreater(widget.region.width, 0)
                        self.assertGreaterEqual(widget.region.x, bar.content_region.x)
                        self.assertLessEqual(widget.region.right, bar.content_region.right)
                        self.assertLessEqual(widget.region.right, width)
                        self.assertLessEqual(
                            cell_len(text), widget.region.width + 1)
                    self.assertLessEqual(bar.region.right, width)

            self.run_app(scenario, size=(width, 24))

    def test_activity_hint_preserves_controls_on_narrow_panel(self) -> None:
        for width in (32, 40):
            async def scenario(app, pilot, width=width):
                app._set_landing(False)
                app.action_activity_tab("agents")
                await pilot.pause()
                panel = app.query_one("#activity-panel")
                hint = app.query_one("#activity-hint")
                text = hint.render().plain
                for control in ("↑↓", "Enter", "Del", "Esc"):
                    self.assertIn(control, text)
                self.assertGreater(hint.region.height, 0)
                self.assertGreaterEqual(hint.region.x, panel.content_region.x)
                self.assertLessEqual(hint.region.right, panel.content_region.right)
                self.assertLessEqual(hint.region.bottom, panel.content_region.bottom)
                self.assertLessEqual(panel.region.right, width)
                from textual.geometry import Region
                lines = [
                    strip.text for strip in hint.render_lines(
                        Region(0, 0, hint.region.width, hint.region.height))
                ]
                visible = " ".join(lines)
                for control in ("↑↓", "Enter", "Del", "Esc"):
                    self.assertIn(control, visible)
                for line in lines:
                    self.assertLessEqual(cell_len(line.rstrip()), hint.region.width)

            self.run_app(scenario, size=(width, 24))

    def test_long_fenced_code_is_complete_and_scrolls_with_keyboard(self) -> None:
        line = "    result = " + ", ".join(f"value_{index}" for index in range(16))
        source = f"```python\ndef compute():\n{line}\n    return result\n```"
        for width in (32, 40):
            async def scenario(app, pilot, width=width):
                app._set_landing(False)
                app._add_answer(source)
                for _ in range(50):
                    if app.query("MarkdownFence"):
                        break
                    await pilot.pause()
                fence = app.query_one(".answer MarkdownFence")
                await pilot.pause()
                self.assertEqual(fence.code, "def compute():\n" + line
                                 + "\n    return result")
                label = fence.query_one("Label")
                rendered = label.render().plain
                self.assertIn("value_0", rendered)
                self.assertIn("value_15", rendered)
                self.assertIn(line, rendered)
                self.assertNotIn("…", rendered)
                self.assertGreater(fence.max_scroll_x, 0)
                self.assertTrue(fence.show_horizontal_scrollbar)
                self.assertGreaterEqual(fence.scrollbar_size_horizontal, 1)
                self.assertGreaterEqual(fence.region.height, 4)
                self.assertLessEqual(fence.region.right, width)
                fence.focus()
                await pilot.pause()
                self.assertTrue(fence.has_focus)
                await pilot.press("end")
                await pilot.pause()
                self.assertEqual(fence.scroll_x, fence.max_scroll_x)
                await pilot.press("home")
                await pilot.pause()
                self.assertEqual(fence.scroll_x, 0)
                await pilot.press("right")
                await pilot.pause()
                self.assertGreater(fence.scroll_x, 0)

            self.run_app(scenario, size=(width, 24))

    def test_desktop_bar_and_short_fence_keep_existing_aesthetic(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app.action_activity_tab("agents")
            await pilot.pause()
            bar = app.query_one("#activity-bar", ActivityBar)
            # Feed the same sample to the initial render and periodic refresh.
            counts = {"agents": 1, "shell": 1, "tasks": 0, "changes": 0, "logs": 0}
            with mock.patch.object(app, "_activity_counts", return_value=counts):
                app._update_activity_bar()
                await pilot.pause()
            self.assertEqual(
                bar.query_one("#activity-tab-agents").render().plain, "Agents 1")
            self.assertEqual(
                bar.query_one("#activity-tab-shell").render().plain, "Shell 1")
            app._add_answer("```python\nprint('hello')\n```")
            for _ in range(50):
                if app.query("MarkdownFence"):
                    break
                await pilot.pause()
            fence = app.query_one(".answer MarkdownFence")
            await pilot.pause()
            self.assertEqual(fence.code, "print('hello')")
            self.assertFalse(fence.show_horizontal_scrollbar)
            self.assertEqual(fence.scrollbar_size_horizontal, 0)
            self.assertFalse(app.query(".answer MarkdownFence > Label:focus"))

        self.run_app(scenario, size=(120, 32))


if __name__ == "__main__":
    unittest.main()
