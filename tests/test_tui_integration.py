"""TUI integration tests for slash commands and the hybrid shell."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
import unittest.mock as mock
import threading
import unittest
from pathlib import Path

from my_agent.config import Config
from my_agent.tui import AgentApp
from my_agent.ui.approval import ApprovalReviewScreen, PermissionBar
from my_agent.ui.branding import FIRE_FRAMES, run_flame
from my_agent.ui.palette import InputScreen, PickerScreen, SessionDialogScreen
from my_agent.ui.widgets import (ActivityGroup, Composer, ProgressRow, ToolCard,
                                 WaitRow)


def widget_text(widget) -> str:
    parts: list[str] = []
    markdown = getattr(widget, "_markdown", None)
    if isinstance(markdown, str) and markdown:
        return markdown
    content = getattr(widget, "content", None)
    if content is not None:
        if isinstance(content, str):
            parts.append(content)
        else:
            from rich.console import Console
            console = Console(record=True, width=200, no_color=True)
            console.print(content, end="")
            parts.append(console.export_text())
    for child in getattr(widget, "children", []):
        text = widget_text(child)
        if text:
            parts.append(text)
    return "\n".join(part for part in parts if part)


class TUIIntegrationTests(unittest.TestCase):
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

    def run_app(self, scenario, size: tuple[int, int] = (100, 30)) -> None:
        async def wrapper() -> None:
            app = AgentApp(self.config())
            async with app.run_test(size=size) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        with mock.patch.dict(os.environ, {
                "EMBER_AUTH_FILE": str(self.root / "auth.json")}):
            asyncio.run(wrapper())

    def transcript(self, app: AgentApp) -> str:
        return widget_text(app.query_one("#messages"))

    def history(self, app: AgentApp) -> str:
        return "\n".join(app._history)

    def test_compact_landing_keeps_slash_suggestions_visible(self) -> None:
        async def scenario(app, pilot):
            hero = app.query_one("#landing-hero")
            prompt = app.query_one("#prompt", Composer)
            self.assertEqual(len(hero.render().plain.splitlines()), 3)
            self.assertTrue(prompt.has_focus)
            await pilot.press("/")
            view = app.query_one("#suggestions")
            self.assertTrue(app._landing)
            self.assertTrue(view.display)
            self.assertGreater(view.region.height, 0)
            self.assertLessEqual(view.region.height, 3)
            self.assertLessEqual(view.region.bottom, prompt.region.y)
            self.assertLessEqual(prompt.region.bottom, app.size.height)
            await pilot.press("escape")
            self.assertFalse(view.display)

            await pilot.resize_terminal(80, 26)
            await pilot.pause()
            self.assertEqual(len(hero.render().plain.splitlines()), 6)
            self.assertTrue(prompt.has_focus)

        self.run_app(scenario, size=(34, 16))

    def test_ordinary_reply_has_no_persistent_status_chrome(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._begin_work("Thinking")
            app._on_event("step", {"step": 1})
            await pilot.pause()
            self.assertFalse(app.query("#topbar"))
            self.assertFalse(app.query("#state"))
            self.assertTrue(app.query_one("#footer").display)
            self.assertFalse(app.query_one("#messages").children)

            app._on_event("delta", {"text": "A draft"})
            app._on_event("final", {"text": "**Finished.**"})
            app._done()
            await pilot.pause()
            self.assertFalse(app.query("#state"))
            self.assertIn("Finished.", self.transcript(app))
            self.assertFalse(app.query(".stream"))
            self.assertTrue(app.query_one("#prompt", Composer).has_focus)

            await pilot.resize_terminal(96, 24)
            await pilot.pause()
            self.assertFalse(app.query("#topbar"))
            self.assertTrue(app.query_one("#footer").display)

        self.run_app(scenario, size=(34, 16))

    def test_activity_is_collapsed_with_summary_and_expands(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("check the file")
            app._on_event("thought", {"text": "I should read it."})
            app._on_event("tool_start", {
                "id": "read", "name": "read_file", "args": {"path": "a.py"}})
            app._on_event("tool_result", {
                "id": "read", "name": "read_file", "result": '{"total_lines": 4}'})
            app._on_event("final", {"text": "**Done.**"})
            await pilot.pause()
            group = app.query_one(ActivityGroup)
            self.assertFalse(group.expanded)
            self.assertFalse(group.body.display)
            self.assertEqual(group.summary.render().plain,
                             "1 thought · 1 read")
            await pilot.click(".activity-summary")
            await pilot.pause()
            self.assertTrue(group.expanded)
            self.assertTrue(group.body.display)
            self.assertEqual(group.toggle.render().plain, "▾")
            self.assertEqual(len(group.body.children), 2)

        self.run_app(scenario, size=(80, 26))

    def test_model_progress_note_is_visible_outside_collapsed_activity(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("check the environment")
            app._on_event("progress", {
                "text": "The tests use the project venv; I'll check it before changing anything."
            })
            app._on_event("thought", {"text": "Y"})
            app._on_event("tool_start", {
                "id": "read", "name": "read_file", "args": {"path": "a.py"}})
            app._on_event("tool_result", {
                "id": "read", "name": "read_file", "result": '{"total_lines": 4}'})
            await pilot.pause()

            rows = list(app.query(ProgressRow))
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0].display)
            self.assertIn("project venv",
                          rows[0].query_one(".progress-text").render().plain)

            group = app.query_one(ActivityGroup)
            self.assertFalse(group.expanded)
            self.assertFalse(group.body.display)
            self.assertEqual(group.summary.render().plain,
                             "1 thought · 1 read")
            self.assertNotIn(rows[0], group.body.children)
            self.assertIn("project venv", self.transcript(app))

        self.run_app(scenario, size=(80, 26))

    def test_replay_shows_milestones_and_verdict_but_not_unverified_draft(self) -> None:
        from my_agent.session import Session

        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("delta", {"text": "The task is complete.", "provisional": True})
            await pilot.pause()
            self.assertIsNone(app._live)

            session = Session.new(app.config.session_dir)
            session.append({"role": "user", "content": "Build the wallpaper",
                            "ui_turn": "wallpaper-turn"})
            session.append({"role": "assistant", "content": "The task is complete.",
                            "ui_turn": "wallpaper-turn", "tool_calls": [{
                                "id": "write", "type": "function",
                                "function": {"name": "write_file", "arguments": "{}"},
                            }]})
            session.append({"role": "tool", "tool_call_id": "write",
                            "content": '{"changed":true,"path":"wallpaper.svg"}'})
            session.append({"role": "assistant", "content": "All tests passed.",
                            "ui_turn": "wallpaper-turn"})
            session.record_ui_turn({
                "id": "wallpaper-turn", "answer": "Checks could not run.",
                "outcome": "blocked", "verification": "blocked", "show_verdict": True,
                "milestones": [
                    {"text": "Next: Write wallpaper.svg", "before": "write"},
                    {"text": "Updated wallpaper.svg.", "after": "write"},
                    {"text": "Next: A trimmed action", "before": "missing"},
                ],
            })
            session.append({"role": "user", "content": "Next question",
                            "ui_turn": "next-turn"})
            app._resume_session(session.id)
            await pilot.pause()
            history = self.history(app)
            self.assertNotIn("The task is complete.", history)
            self.assertNotIn("All tests passed.", history)
            self.assertNotIn("A trimmed action", history)
            self.assertIn("Updated wallpaper.svg.", history)
            self.assertIn("Verification blocked", history)
            self.assertLess(history.index("Verification blocked"), history.index("Next question"))
            children = list(app._view().children)
            preview = next(row for row in children if isinstance(row, ProgressRow))
            group = next(row for row in children if isinstance(row, ActivityGroup))
            self.assertIn("Next: Write wallpaper.svg",
                          preview.query_one(".progress-text").render().plain)
            self.assertLess(children.index(preview), children.index(group))
            self.assertFalse(group.expanded)

        self.run_app(scenario, size=(85, 26))

    def test_streaming_follows_bottom_and_jump_appears_only_after_scrolling_up(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("\n".join(f"line {index}" for index in range(40)))
            await pilot.pause()
            view = app._view()
            view.follow_end()
            await pilot.pause()
            self.assertTrue(view.following)
            self.assertFalse(app.query_one("#jump").display)

            for index in range(20):
                app._on_event("delta", {"text": f"streamed line {index}\n"})
                await pilot.pause(0.03)
                self.assertTrue(view.following)
            await pilot.pause(0.4)
            self.assertTrue(view.following)
            self.assertEqual(view.scroll_offset.y, view.max_scroll_y)
            self.assertFalse(app.query_one("#jump").display)

            view.scroll_to(y=view.max_scroll_y - 1, animate=False, immediate=True)
            await pilot.pause(0.2)
            self.assertFalse(view.following)
            self.assertTrue(app.query_one("#jump").display)

            before = view.scroll_offset.y
            for index in range(5):
                app._on_event("delta", {"text": f"more line {index}\n"})
                await pilot.pause(0.05)
            await pilot.pause(0.2)
            self.assertFalse(view.following)
            self.assertEqual(view.scroll_offset.y, before)
            self.assertLess(view.scroll_offset.y, view.max_scroll_y)
            self.assertTrue(app.query_one("#jump").display)

            app._on_event("status", {"text": "The next change is ready to apply."})
            await pilot.pause(0.2)
            self.assertFalse(view.following)
            self.assertEqual(view.scroll_offset.y, before)
            self.assertIn("1 new", app.query_one("#jump").render().plain)
            await pilot.click("#jump")
            await pilot.pause(0.2)
            self.assertTrue(view.following)
            self.assertFalse(app.query_one("#jump").display)
            self.assertEqual(view.new_entries, 0)
            app._on_event("delta", {"text": "final streamed line\n"})
            await pilot.pause(0.4)
            self.assertTrue(view.following)
            self.assertEqual(view.scroll_offset.y, view.max_scroll_y)
            self.assertTrue(app.query_one("#prompt").has_focus)

        self.run_app(scenario, size=(80, 24))

    def test_run_flame_flickers_without_moving_the_status_label(self) -> None:
        from rich.cells import cell_len

        for dark in (True, False):
            for compact in (True, False):
                with self.subTest(dark=dark, compact=compact):
                    shapes, cores = set(), set()
                    for frame in range(len(FIRE_FRAMES)):
                        flame = run_flame(frame, dark=dark, compact=compact, label="Agent running")
                        rows = flame.plain.splitlines()
                        self.assertEqual(len(rows), 1 if compact else 2)
                        if not compact:
                            self.assertEqual(cell_len(rows[0]), 3)
                        self.assertEqual(cell_len(rows[-1].removesuffix("  Agent running")), 3)
                        shapes.add(flame.plain)
                        core = flame.spans[-2].style
                        self.assertIsNotNone(core.bgcolor)
                        self.assertNotEqual(core.color, core.bgcolor)
                        cores.add(core.color)
                    self.assertGreater(len(shapes), 2)
                    self.assertGreater(len(cores), 2)

    def test_run_flame_tracks_the_turn_on_compact_terminals(self) -> None:
        async def scenario(app, pilot):
            indicator = app.query_one("#run-indicator")
            self.assertFalse(indicator.display)
            app._set_landing(False)
            app._begin_work("Thinking")
            await pilot.pause()
            self.assertTrue(indicator.display)
            self.assertIn("Agent running", indicator.render().plain)
            self.assertEqual(indicator.region.height, 1)
            await pilot.resize_terminal(80, 24)
            await pilot.pause()
            self.assertEqual(indicator.region.height, 2)
            await pilot.resize_terminal(34, 14)
            await pilot.pause()
            self.assertEqual(indicator.region.height, 1)
            prompt = app.query_one("#prompt", Composer)
            self.assertTrue(prompt.has_focus)
            self.assertLessEqual(indicator.region.bottom, prompt.region.y)
            self.assertLessEqual(prompt.region.bottom, app.size.height)

            app._on_event("delta", {"text": "Here is the answer."})
            self.assertTrue(indicator.display)
            app._command("/footer off")
            self.assertTrue(indicator.display)
            app._command("/statusbar off")
            self.assertFalse(indicator.display)
            app._command("/statusbar on")
            self.assertTrue(indicator.display)

            app._approval_event = threading.Event()
            app._present_permission("What should I do?", ["Continue"])
            self.assertIn("Awaiting input", indicator.render().plain)
            self.assertEqual(app._run_indicator_frame[:2], ("Awaiting input", 0))
            app._resolve_permission("Continue")
            self.assertIn("Agent running", indicator.render().plain)
            app.action_interrupt()
            self.assertIn("Stopping…", indicator.render().plain)
            self.assertEqual(app._run_indicator_frame[:2], ("Stopping…", 0))

            app._done()
            self.assertFalse(indicator.display)

        self.run_app(scenario, size=(34, 14))

    def test_long_silence_shows_heartbeat_and_next_event_clears_it(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._begin_work("Thinking")
            app._add_user("inspect the project")
            app._last_update_text = "checking the project check"
            app._last_visible = time.monotonic() - 16
            app._update_wait()
            await pilot.pause()

            wait = app.query_one(WaitRow)
            self.assertTrue(wait.display)
            self.assertIn("still working", wait.text.render().plain)
            self.assertIn("checking the project check",
                          wait.text.render().plain)

            app._on_event("progress", {"text": "I found the check command."})
            await pilot.pause()
            self.assertEqual(len(app.query(WaitRow)), 0)

            app._last_visible = time.monotonic() - 5
            app._update_wait()
            await pilot.pause()
            self.assertEqual(len(app.query(WaitRow)), 0)

            message = "Retrying model request (2/3)"
            app._on_event("model_activity", {"text": message})
            await pilot.pause()
            self.assertIn(message, app.query_one(WaitRow).text.render().plain)
            app._last_visible = time.monotonic() - 16
            app._update_wait()
            await pilot.pause()
            self.assertIn(message, app.query_one(WaitRow).text.render().plain)
            self.assertNotIn(message, app._history)

        self.run_app(scenario, size=(80, 26))

    def test_model_stream_indicator_distinguishes_receiving_and_silence(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._begin_work("Thinking")
            app._on_event("step", {"step": 1})
            indicator = app.query_one("#run-indicator")
            self.assertIn("Waiting for model output", indicator.render().plain)
            app._on_event("model_activity", {"text": "Receiving reasoning"})
            self.assertIn("Receiving reasoning", indicator.render().plain)
            status = "Receiving tool call · 10,000 chars"
            app._on_event("model_activity", {"text": status})
            self.assertIn(status, indicator.render().plain)
            self.assertEqual(len(app.query(ToolCard)), 0)

            app._last_visible = time.monotonic() - 71
            app._tick()
            await pilot.pause()
            self.assertIn("Waiting on model stream", indicator.render().plain)
            wait = app.query_one(WaitRow).text.render().plain
            self.assertIn("No new model output", wait)
            self.assertIn("last: Receiving tool call", wait)

            app._on_event("model_activity", {"text": "Receiving tool call · 20,000 chars"})
            await pilot.pause()
            self.assertIn("20,000 chars", indicator.render().plain)
            self.assertFalse(app.query(WaitRow))
            app._on_event("tool_start", {"id": "write", "name": "write_file", "args": {}})
            self.assertIn("Agent running", indicator.render().plain)
            self.assertNotIn("Receiving tool call", indicator.render().plain)
            app._done()

        self.run_app(scenario, size=(80, 26))

    def test_activity_and_tool_rows_have_keyboard_toggles(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("thought", {"text": "reasoning"})
            app._on_event("tool_start", {
                "id": "read", "name": "read_file", "args": {"path": "a.py"}})
            app._on_event("tool_result", {
                "id": "read", "name": "read_file", "result": '{"total_lines": 2}'})
            await pilot.pause()
            group = app.query_one(ActivityGroup)
            group.focus()
            await pilot.press("enter")
            await pilot.pause()
            self.assertTrue(group.expanded)
            card = app.query_one(ToolCard)
            self.assertTrue(card.tool_row.display)
            card.focus()
            await pilot.press("space")
            await pilot.pause()
            self.assertFalse(card.tool_row.display)
            await pilot.press("enter")
            await pilot.pause()
            self.assertTrue(card.tool_row.display)

        self.run_app(scenario, size=(80, 26))

    def test_question_options_support_arrow_keys(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            result: dict[str, str] = {}
            thread = threading.Thread(
                target=lambda: result.update(v=app._thread_ask(
                    "Pick one", ["alpha", "beta"])), daemon=True)
            thread.start()
            bar = app.query_one("#permission", PermissionBar)
            for _ in range(80):
                await pilot.pause(0.02)
                if bar.has_class("visible"):
                    break
            await pilot.press("down")
            await pilot.pause()
            self.assertEqual(bar.selected_option, 0)
            self.assertTrue(bar.query_one("#permission-option-0").has_class("selected"))
            await pilot.press("enter")
            thread.join(timeout=2)
            self.assertEqual(result.get("v"), "alpha")

        self.run_app(scenario, size=(80, 26))

    def test_command_palette_supports_arrow_and_enter(self) -> None:
        from my_agent.ui.palette import CommandPaletteScreen

        async def scenario(app, pilot):
            await pilot.press("ctrl+p")
            await pilot.pause()
            self.assertIsInstance(app.screen, CommandPaletteScreen)
            await pilot.press("down")
            await pilot.press("enter")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, CommandPaletteScreen)
            self.assertIn("model", self.transcript(app).lower())

        self.run_app(scenario, size=(90, 26))

    def test_picker_supports_arrow_and_enter(self) -> None:
        async def scenario(app, pilot):
            choices: list[str] = []
            app.push_screen(PickerScreen("test", [("a", "one"), ("b", "two")]),
                            choices.append)
            await pilot.pause()
            await pilot.press("down")
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(choices, ["b"])

        self.run_app(scenario, size=(80, 24))

    def test_readable_model_label_is_searchable_and_selects_exact_route(self) -> None:
        from my_agent.models import ModelChoice, ModelCatalog

        route = "zenmux-ai/z-ai/glm-5.4"

        async def scenario(app, pilot):
            app.config.model_auto_fetch = False
            with mock.patch.object(ModelCatalog, "choices", return_value=[
                ModelChoice(route, "zenmux-ai", "z-ai/glm-5.4", True),
            ]), mock.patch.object(ModelCatalog, "require", return_value=route):
                app.action_model_picker("GLM 5.4 ZenMux")
                await pilot.pause()
                row = app.screen.query_one(".picker-row")
                self.assertIn("GLM 5.4", row.render().plain)
                self.assertIn("ZenMux", row.render().plain)
                self.assertNotIn(route, row.render().plain)
                await pilot.press("enter")
                await pilot.pause()
            self.assertEqual(app.config.model, route)
            self.assertEqual(app._short_model(), "GLM 5.4")

        self.run_app(scenario, size=(90, 26))

    def test_palette_prompts_for_argument_without_overwriting_draft(self) -> None:
        async def scenario(app, pilot):
            prompt = app.query_one("#prompt")
            prompt.value = "unfinished draft"
            await pilot.press("ctrl+p", "n", "a", "m", "e", "enter")
            await pilot.pause()
            self.assertIsInstance(app.screen, InputScreen)
            self.assertEqual(prompt.value, "unfinished draft")
            app.screen.dismiss("Review changes")
            await pilot.pause()
            self.assertEqual(app.session.title, "Review changes")

        self.run_app(scenario)

    def test_search_help_shortcuts_and_command_typo(self) -> None:
        async def scenario(app, pilot):
            app._command("/help memory")
            await pilot.pause()
            self.assertIn("/memory", self.transcript(app))
            self.assertNotIn("/undo", self.transcript(app))
            app._command("/help keys")
            await pilot.pause()
            self.assertIn("Ctrl+J", self.transcript(app))
            self.assertIn("F8", self.transcript(app))
            app._command("/sesions")
            await pilot.pause()
            self.assertIn("did you mean /sessions?", self.history(app))

        self.run_app(scenario)

    def test_session_picker_shows_prompt_title_and_resumes_by_id(self) -> None:
        from textual.widgets import Input

        from my_agent.session import Session

        async def scenario(app, pilot):
            session = Session.new(app.config.session_dir)
            session.append({"role": "user", "content": "build a lofi island"})
            app.action_session_picker()
            await pilot.pause()
            app.screen.query_one("#picker-filter", Input).value = "lofi island"
            await pilot.pause()
            row = app.screen.query_one(".picker-row")
            self.assertIn(session.display_title, row.render().plain)
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(app.session.id, session.id)
            self.assertIn("Build a lofi island", app.session.display_title)
            self.assertFalse(app.query("#tabs"))

        self.run_app(scenario, size=(90, 26))

    def test_old_session_is_searchable_and_can_be_opened_by_click(self) -> None:
        from textual.widgets import Input

        from my_agent.session import Session

        async def scenario(app, pilot):
            for i in range(52):
                old = i == 0
                session = Session.new(app.config.session_dir,
                                      title="Archived topic" if old else f"Recent {i}")
                session.append({"role": "user", "content": f"message {i}"})
                os.utime(session.path, (1_000_000 + i, 1_000_000 + i))
                if old:
                    archived = session.id
            await pilot.press("ctrl+r")
            await pilot.pause()
            picker = app.screen
            self.assertIsInstance(picker, PickerScreen)
            picker.query_one("#picker-filter", Input).value = "Archived topic"
            await pilot.pause()
            await pilot.click(".picker-row")
            await pilot.pause()
            self.assertEqual(app.session.id, archived)
            self.assertIn("message 0", self.transcript(app))
            self.assertTrue(app.query_one("#prompt", Composer).has_focus)

        self.run_app(scenario, size=(34, 14))

    def test_unfinished_session_replay_does_not_show_tools_as_running(self) -> None:
        from my_agent.session import Session

        async def scenario(app, pilot):
            session = Session.new(app.config.session_dir, title="Interrupted check")
            session.append({"role": "user", "content": "Check the file",
                            "ui_turn": "interrupted"})
            session.append({"role": "assistant", "content": "", "ui_turn": "interrupted",
                            "tool_calls": [{"id": "verify", "type": "function",
                                            "function": {"name": "verify", "arguments": "{}"}}]})
            app._resume_session(session.id)
            await pilot.pause()
            self.assertEqual(app.session.id, session.id)
            self.assertIn("No result recorded", self.transcript(app))
            self.assertFalse(app._busy)

        self.run_app(scenario, size=(80, 24))

    def test_activity_stays_collapsed_on_error_and_resets_per_turn(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("first")
            app._on_event("tool_start", {
                "id": "cmd", "name": "terminal", "args": {"command": "false"}})
            app._on_event("tool_result", {
                "id": "cmd", "name": "terminal",
                "result": '{"error": "command failed"}'})
            await pilot.pause()
            first = app.query(ActivityGroup).last()
            # Failures auto-expand their group so the error evidence is
            # visible without hunting for the toggle.
            self.assertTrue(first.expanded)
            self.assertIn("1 command", first.summary.render().plain)
            self.assertIn("1 failed", first.summary.render().plain)

            app._add_user("second")
            app._on_event("thought", {"text": "new turn"})
            await pilot.pause()
            groups = list(app.query(ActivityGroup))
            self.assertEqual(len(groups), 2)
            self.assertFalse(groups[-1].expanded)

            await pilot.press("ctrl+o")
            await pilot.pause()
            self.assertTrue(all(group.expanded for group in groups))

        self.run_app(scenario, size=(80, 26))

    def test_tool_rows_stay_compact_until_expanded(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("tool_start", {
                "id": "read", "name": "read_file", "args": {"path": "sample.py"},
            })
            app._on_event("tool_result", {
                "id": "read", "name": "read_file", "result": '{"total_lines": 12}',
            })
            await pilot.pause()
            app.query_one(ActivityGroup).set_expanded(True)
            await pilot.pause()
            card = app.query_one(ToolCard)
            self.assertTrue(card.tool_row.display)
            self.assertIn("12 lines", card.tool_output.render().plain)
            await pilot.click(".activity-toggle")
            await pilot.pause()
            self.assertFalse(card.tool_row.display)

        self.run_app(scenario, size=(34, 16))

    def test_inline_permission_shows_type_and_denies(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            question = (
                "Permission: Run a shell command\n"
                "Tool: terminal · risk high\n"
                "Target: rm -rf build\n\n"
                '{"command": "rm -rf build"}'
            )
            result: dict[str, str] = {}
            thread = threading.Thread(
                target=lambda: result.update(v=app._thread_ask(question, None)),
                daemon=True)
            thread.start()
            bar = app.query_one("#permission", PermissionBar)
            for _ in range(80):
                await pilot.pause(0.02)
                if bar.has_class("visible"):
                    break
            self.assertTrue(bar.has_class("visible"))
            self.assertIn("Run a shell command",
                          bar.query_one("#permission-title").render().plain)
            self.assertIn("terminal", bar.query_one("#permission-meta").render().plain)
            self.assertIn("rm -rf build",
                          bar.query_one("#permission-target").render().plain)
            self.assertTrue(app.query_one("#prompt", Composer).disabled)
            await pilot.press("d")
            thread.join(timeout=2)
            self.assertEqual(result.get("v"), "d")
            self.assertFalse(bar.has_class("visible"))
            self.assertFalse(app.query_one("#prompt", Composer).disabled)

        self.run_app(scenario, size=(34, 16))

    def test_large_permission_opens_review_and_waits_for_explicit_approval(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            payload = "x\n" * ApprovalReviewScreen.PAGE_SIZE + "LAST ARGUMENT LINE"
            args = json.dumps({"path": "large.txt", "content": payload}, indent=2)
            question = "Permission: Write files\nTool: write_file\nTarget: large.txt\n\n" + args
            result: dict[str, str] = {}
            thread = threading.Thread(
                target=lambda: result.update(v=app._thread_ask(question, None)), daemon=True)
            thread.start()
            bar = app.query_one("#permission", PermissionBar)
            for _ in range(80):
                await pilot.pause(0.02)
                if bar.has_class("visible"):
                    break
            self.assertTrue(bar.has_class("visible"))
            await pilot.press("a")
            self.assertIsInstance(app.screen, ApprovalReviewScreen)
            review = app.screen
            body = review.query_one("#approval-review-body")
            self.assertTrue(body.read_only)
            pages = [body.text]
            for _ in range(review.page_count - 1):
                await pilot.press("ctrl+right")
                pages.append(body.text)
            self.assertEqual("".join(pages), question)
            self.assertIn("LAST ARGUMENT LINE", pages[-1])
            self.assertEqual(result, {})
            await pilot.press("escape")
            self.assertTrue(bar.has_class("visible"))
            self.assertEqual(result, {})
            await pilot.press("a")
            thread.join(timeout=2)
            self.assertEqual(result.get("v"), "a")
            self.assertFalse(bar.has_class("visible"))

        self.run_app(scenario, size=(34, 16))

    def test_clarify_question_is_not_labelled_permission(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            result: dict[str, str] = {}
            thread = threading.Thread(
                target=lambda: result.update(v=app._thread_ask(
                    "Which name should I use?", ["Alice", "Bob"])),
                daemon=True)
            thread.start()
            bar = app.query_one("#permission", PermissionBar)
            for _ in range(80):
                await pilot.pause(0.02)
                if bar.has_class("visible"):
                    break
            self.assertTrue(bar.has_class("question"))
            self.assertIn("Ember asks",
                          bar.query_one("#permission-title").render().plain)
            detail = bar.query_one("#permission-detail").render().plain
            self.assertIn("Which name", detail)
            self.assertIn("Alice",
                          bar.query_one("#permission-option-0").render().plain)
            self.assertIn("Bob",
                          bar.query_one("#permission-option-1").render().plain)
            field = bar.query_one("#permission-json")
            self.assertTrue(field.has_focus)
            field.value = "Carol"
            await pilot.press("enter")
            thread.join(timeout=2)
            self.assertEqual(result.get("v"), "Carol")
            self.assertFalse(bar.has_class("visible"))

        self.run_app(scenario, size=(80, 26))

    def test_clarify_option_number_selects_answer(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            result: dict[str, str] = {}
            thread = threading.Thread(
                target=lambda: result.update(v=app._thread_ask(
                    "Pick one", ["alpha", "beta", "gamma"])),
                daemon=True)
            thread.start()
            bar = app.query_one("#permission", PermissionBar)
            for _ in range(80):
                await pilot.pause(0.02)
                if bar.has_class("visible"):
                    break
            self.assertIn("beta",
                          bar.query_one("#permission-option-1").render().plain)
            await pilot.click("#permission-option-1")
            thread.join(timeout=2)
            self.assertEqual(result.get("v"), "beta")

        self.run_app(scenario, size=(80, 26))

    def test_inline_permission_edit_returns_json(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            result: dict[str, str] = {}
            thread = threading.Thread(
                target=lambda: result.update(v=app._thread_ask(
                    "Permission: Write files\nTool: write_file · risk medium\n"
                    "Target: a.py\n\n{}", None)),
                daemon=True)
            thread.start()
            bar = app.query_one("#permission", PermissionBar)
            for _ in range(80):
                await pilot.pause(0.02)
                if bar.has_class("visible"):
                    break
            await pilot.press("e")
            await pilot.pause()
            field = bar.query_one("#permission-json")
            field.value = '{"path": "a.py", "content": "x"}'
            await pilot.press("enter")
            thread.join(timeout=2)
            self.assertIn('"path": "a.py"', result.get("v", ""))

        self.run_app(scenario, size=(80, 24))

    def test_session_dialog_keyboard_selection(self) -> None:
        from my_agent.session import Session

        async def scenario(app, pilot):
            for title in ("older", "newer"):
                session = Session.new(app.config.session_dir, title)
                session.append({"role": "user", "content": title})
                session.save()
                os.utime(session.path, None)
                await pilot.pause(0.02)
            rows = Session.list(app.config.session_dir)
            self.assertGreaterEqual(len(rows), 2)
            target = rows[1]["id"]
            app._command("/sessions")
            await pilot.pause()
            self.assertIsInstance(app.screen, SessionDialogScreen)
            await pilot.press("down")
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(app.session.id, target)

        self.run_app(scenario, size=(90, 26))

    def test_slash_command_smoke_catalog(self) -> None:
        commands = [
            "/status", "/help", "/tools", "/context", "/usage",
            "/theme dark", "/theme light", "/mini", "/mini",
            "/focus on", "/focus off", "/verbose on", "/timestamps on",
            "/timestamps off", "/statusbar off", "/statusbar on",
            "/footer off", "/footer on", "/whoami", "/version",
            "/harness", "/commands", "/insights", "/jobs", "/queue",
            "/images", "/history", "/config", "/debug", "/plugins",
            "/toolsets", "/timeout", "/approvals list", "/busy queue",
            "/think show", "/trace off", "/effort stats",
        ]

        async def scenario(app, pilot):
            for command in commands:
                with self.subTest(command=command):
                    app._command(command)
                    await pilot.pause()
                    self.assertNotIn(f"{command} failed", self.history(app))

        self.run_app(scenario, size=(90, 26))

    def test_help_lists_commands(self) -> None:
        async def scenario(app, pilot):
            app._command("/help")
            await pilot.pause()
            text = self.transcript(app)
            for command in ("/status", "/model", "/context", "/mcp"):
                self.assertIn(command, text)

        self.run_app(scenario)

    def test_status_and_tools(self) -> None:
        async def scenario(app, pilot):
            app._command("/status")
            app._command("/tools")
            await pilot.pause()
            text = self.transcript(app)
            self.assertIn(app.session.id, text)
            self.assertIn("read_file", text)

        self.run_app(scenario)

    def test_clear_resets_session_and_todos(self) -> None:
        async def scenario(app, pilot):
            app.session.append({"role": "user", "content": "hello"})
            app.agent.todos.set(["one", "two"])
            app._command("/clear")
            await pilot.pause()
            self.assertEqual(app.session.messages, [])
            self.assertEqual(app.agent.todos.tasks, [])
            self.assertTrue(app._landing)

        self.run_app(scenario)

    def test_slash_enter_executes_without_second_enter(self) -> None:
        async def scenario(app, pilot):
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "/"
            await pilot.pause()
            self.assertEqual(app._suggestions[0], "/help")
            self.assertEqual(app._suggestion_index, 0)
            prompt.value = "/mod"
            await pilot.pause()
            self.assertTrue(app._suggestions)
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(prompt.value, "")
            self.assertIsInstance(app.screen, PickerScreen)

        self.run_app(scenario, size=(90, 26))

    def test_slash_lists_every_command_and_scrolls_without_remounting(self) -> None:
        commands = self.root / ".agent" / "commands" / "team"
        commands.mkdir(parents=True)
        (commands / "z-review.md").write_text("Review $ARGUMENTS", encoding="utf-8")

        async def scenario(app, pilot):
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "/"
            await pilot.pause()
            view = app.query_one("#suggestions")
            rows = tuple(view.query(".suggestion-row"))
            self.assertGreater(len(rows), 12)
            self.assertEqual([row.render().plain for row in rows], app.commands.names())
            self.assertEqual(rows[-1].render().plain, "/team/z-review")
            await pilot.press("up")
            await pilot.pause()
            self.assertTrue(prompt.has_focus)
            self.assertEqual(tuple(view.query(".suggestion-row")), rows)
            self.assertTrue(rows[-1].has_class("selected"))
            self.assertGreater(view.scroll_y, 0)
            self.assertLessEqual(rows[-1].region.bottom, view.region.bottom)
            prompt.value = "/TEAM/Z"
            await pilot.pause()
            self.assertEqual(app._suggestions, ["/team/z-review"])
            self.assertTrue(prompt.has_focus)

        self.run_app(scenario, size=(34, 14))

    def test_slash_mouse_click_executes_immediately(self) -> None:
        async def scenario(app, pilot):
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "/eff"
            await pilot.pause()
            await pilot.click(".suggestion-row")
            await pilot.pause()
            self.assertEqual(prompt.value, "")
            self.assertTrue(app.query_one("#effort").has_class("visible"))

        self.run_app(scenario, size=(90, 26))

    def test_slash_argument_command_opens_input(self) -> None:
        async def scenario(app, pilot):
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "/disc"
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            self.assertIsInstance(app.screen, InputScreen)
            self.assertEqual(prompt.value, "")

        self.run_app(scenario, size=(90, 26))

    def test_effort_opens_inline_selector_and_applies(self) -> None:
        from my_agent.ui.effort import EffortBar

        async def scenario(app, pilot):
            self.assertEqual(app._effort_label(), "auto")
            app._command("/effort")
            await pilot.pause()
            bar = app.query_one("#effort", EffortBar)
            self.assertTrue(bar.has_class("visible"))
            # Bundled NIM Lightning advertises none/low/medium/high;
            # adaptive sits between provider auto and the manual levels.
            self.assertEqual(bar.levels,
                             ["auto", "adaptive", "none", "low", "medium",
                              "high"])
            self.assertEqual(bar.selected_value, "auto")
            self.assertIn("current: auto",
                          bar.query_one("#effort-title").render().plain)
            await pilot.press("right")
            self.assertEqual(bar.selected_value, "adaptive")
            await pilot.press("enter")
            await pilot.pause()
            self.assertFalse(bar.has_class("visible"))
            self.assertTrue(app.config.reasoning_effort_auto)
            self.assertTrue(app.config.reasoning_effort_adaptive)
            self.assertEqual(app.config.reasoning_effort, "")
            self.assertEqual(app._effort_label(), "adaptive")

            app._command("/effort")
            await pilot.pause()
            self.assertEqual(bar.selected_value, "adaptive")
            await pilot.press("right")
            await pilot.press("right")
            self.assertEqual(bar.selected_value, "low")
            await pilot.press("enter")
            await pilot.pause()
            self.assertFalse(bar.has_class("visible"))
            self.assertEqual(app.config.reasoning_effort, "low")
            self.assertFalse(app.config.reasoning_effort_auto)
            self.assertFalse(app.config.reasoning_effort_adaptive)
            self.assertEqual(app._effort_label(), "low")

            app._command("/effort")
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            self.assertFalse(bar.has_class("visible"))
            self.assertEqual(app.config.reasoning_effort, "low")

            # Escape closes the effort tab without cancelling a running turn.
            app._busy = True
            app.cancelled.clear()
            app._command("/effort")
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            self.assertFalse(bar.has_class("visible"))
            self.assertFalse(app.cancelled.is_set())
            app._busy = False

        self.run_app(scenario, size=(90, 26))

    def test_streaming_is_visible_but_dropped_before_tool_cards(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("delta", {"text": "Hello "})
            app._on_event("delta", {"text": "world"})
            await pilot.pause()
            self.assertIn("Hello world", self.transcript(app))
            app._on_event("tool_start", {
                "id": "cmd", "name": "terminal", "args": {"command": "echo hi"}})
            await pilot.pause()
            self.assertNotIn("Hello world", self.transcript(app))
            self.assertFalse(app.query(".stream"))
            group = app.query_one(ActivityGroup)
            self.assertFalse(group.expanded)
            head = group.query_one(ToolCard).tool_head.render().plain
            self.assertIn("Bash", head)
            self.assertIn("echo hi", head)

        self.run_app(scenario, size=(80, 24))

    def test_settled_markdown_keeps_preview_position_and_full_answer(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("Explain the snippet.")
            answer = ("A closure keeps its enclosing scope.\n\n"
                      "```python\nprint('hello')\n```\n\n"
                      "That is why the inner function still sees `value`.")
            app._on_event("delta", {"text": "A closure keeps its enclosing scope."})
            await pilot.pause()
            row = app.query_one(".answer-row")
            app._on_event("final", {"text": answer})
            for _ in range(4):
                await pilot.pause()
            markdown = app.query_one("Markdown")
            self.assertIs(markdown.parent, row)
            self.assertEqual(markdown.source, answer)
            self.assertEqual(len(app.query(".answer-row")), 1)
            self.assertFalse(app.query(".stream"))
            self.assertEqual(app._view().scroll_y, app._view().max_scroll_y)
            self.assertTrue(app.query_one("#prompt").has_focus)

        self.run_app(scenario, size=(34, 14))

    def test_fenced_code_is_not_streamed_before_completion(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("delta", {"text": "```bash\necho 'hello'\n```"})
            await pilot.pause()
            self.assertIsNone(app._live)
            self.assertFalse(app.query(".answer-row"))
            app._on_event("final", {"text": "```bash\necho 'hello'\n```"})
            await pilot.pause()
            self.assertIn("echo 'hello'", self.transcript(app))

        self.run_app(scenario, size=(80, 24))

    def test_reasoning_alias_is_gone(self) -> None:
        async def scenario(app, pilot):
            app._command("/reasoning show")
            await pilot.pause()
            self.assertIn("unknown command", self.history(app).lower())

        self.run_app(scenario, size=(80, 24))

    def test_model_query_is_fuzzy_only_for_connected_providers(self) -> None:
        from my_agent.auth import AuthStore
        from my_agent.models import ModelCatalog

        async def scenario(app, pilot):
            original = app.config.model
            app._command("/model gpt-4o")
            await pilot.pause()
            self.assertEqual(app.config.model, original)
            self.assertIn("not available", self.history(app))

            AuthStore().set("openai", "key")
            ModelCatalog(app.config).set_models("openai", ["gpt-4o", "gpt-4.1"])
            app._launch_route = ("nim", "launch-only", "https://integrate.api.nvidia.com/v1")
            app.config.api_key = "launch-only"
            app.config.base_url = app._launch_route[2]
            app._command("/model gpt-4o")
            await pilot.pause()
            self.assertEqual(app.config.model, "openai/gpt-4o")
            self.assertEqual(app.agent.llm.api_key, "key")
            self.assertEqual(app.agent.llm.base_url, "https://api.openai.com/v1")
            app._command("/model gpt")
            await pilot.pause()
            self.assertIsInstance(app.screen, PickerScreen)
            self.assertGreater(len(app.screen.rows), 1)
            await pilot.press("escape")
            await pilot.pause()
            app._command("/disconnect openai")
            await pilot.pause()
            self.assertFalse(AuthStore().enrolled("openai"))
            self.assertNotEqual(app.agent.llm.provider, "openai")
            app._command("/model gpt-4o")
            self.assertNotEqual(app.agent.llm.provider, "openai")
            app._command("/model nim/nvidia/nemotron-3.5-lightning-30b-a3b")
            await pilot.pause()
            self.assertEqual(app.config.model,
                             "nim/nvidia/nemotron-3.5-lightning-30b-a3b")
            self.assertEqual(app.agent.llm.api_key, "launch-only")

        self.run_app(scenario, size=(90, 26))

    def test_custom_provider_flow_adds_endpoint_and_key(self) -> None:
        async def wait_for(predicate, pilot, timeout=5):
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if predicate():
                    return
                await pilot.pause(0.05)
            self.fail("timed out waiting for the picker")

        async def scenario(app, pilot):
            with mock.patch("my_agent.models.probe_models",
                            return_value=["custom-model"]), \
                    mock.patch("my_agent.efforts.refresh", return_value={}):
                app._connect_custom()
                await pilot.pause()
                self.assertEqual(type(app.screen).__name__, "CustomModelWizard")
                field = app.screen.query_one("#wizard-input")
                field.value = "https://llm.acme.test/v1"
                await pilot.press("enter")
                await pilot.pause()
                field = app.screen.query_one("#wizard-input")
                field.value = "acme-key"
                await pilot.press("enter")
                await wait_for(lambda: isinstance(app.screen, PickerScreen), pilot)
            self.assertIsInstance(app.screen, PickerScreen)
            config = json.loads((app.config.workdir / "custom_models.json").read_text())
            self.assertIn("llm-acme-test",
                          {item["name"] for item in config["endpoints"]})
            auth = json.loads(Path(os.environ["EMBER_AUTH_FILE"]).read_text())
            self.assertEqual(auth["llm-acme-test"]["key"], "acme-key")

        self.run_app(scenario, size=(90, 26))

    def test_connect_lists_custom_provider_option(self) -> None:
        async def scenario(app, pilot):
            app._command("/connect")
            await pilot.pause()
            self.assertIsInstance(app.screen, PickerScreen)
            ids = [item[0] for item in app.screen.items]
            self.assertIn("__custom__", ids)
            self.assertIn("anthropic", ids)
            self.assertIn("openrouter", ids)

        self.run_app(scenario, size=(90, 26))

    def test_turn_metrics_always_show_model_time_and_rate(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("turn_result", {
                "outcome": "complete", "verification": "passed",
                "model": "openai/gpt-4.1", "duration": 2.5,
                "tokens_per_second": 120.0, "tokens": 300,
            })
            await pilot.pause()
            text = self.transcript(app)
            self.assertIn("Checks passed", text)
            self.assertIn("openai/gpt-4.1", text)
            self.assertIn("2.5s", text)
            self.assertIn("120.0 tok/s", text)

        self.run_app(scenario)

    def test_narrow_turn_verdict_and_multiline_history_cursor(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._begin_work("Thinking")
            app._show_turn_metrics = True
            app._on_event("tool_result", {
                "name": "verify", "id": "check",
                "result": '{"passed":true,"command":"unit tests","output":"3 passed"}',
            })
            app._on_event("turn_result", {
                "outcome": "complete", "verification": "passed", "duration": 0.5,
                "tokens": 25, "cost": 0.0, "cost_source": "estimated",
                "requirements": [{"name": "normalize", "evidence": "probe passed"}],
            })
            app._done()
            await pilot.pause()
            self.assertFalse(app.query("#state"))
            self.assertEqual(app._turn_results[app.session.id]["verification"], "passed")
            app.action_turn_checks()
            self.assertIn("probe passed", self.transcript(app))
            self.assertIn("3 passed", self.transcript(app))
            prompt = app.query_one("#prompt", Composer)
            prompt.focus()
            prompt.value = "draft"
            prompt.cursor_location = (0, 2)
            app._prompt_history.append("older\nsecond\n")
            app._prompt_index = len(app._prompt_history)
            app.action_prompt_history(-1)
            self.assertEqual(prompt.cursor_location, (2, 0))
            app.action_prompt_history(1)
            self.assertEqual(prompt.value, "draft")
            self.assertEqual(prompt.cursor_location, (0, 2))

        self.run_app(scenario, size=(34, 14))

    def test_model_favorite_is_persisted(self) -> None:
        async def scenario(app, pilot):
            model = "nim/nvidia/nemotron-3-ultra-550b-a55b"
            app._command(f"/model favorite {model}")
            await pilot.pause()
            state = app.config.session_dir.parent / "model_choice_state.json"
            self.assertIn(model, state.read_text())
            app._command("/model")
            await pilot.pause()
            self.assertIsInstance(app.screen, PickerScreen)
            details = " ".join(detail for _, detail in app.screen.items)
            self.assertIn("favorite", details)

        self.run_app(scenario, size=(90, 26))

    def test_connect_validates_and_stores_key(self) -> None:
        import os

        async def scenario(app, pilot):
            auth_file = Path(os.environ["EMBER_AUTH_FILE"])
            with mock.patch("my_agent.tui.probe_models",
                            return_value=["gpt-4.1"]):
                app._command("/connect openai")
                await pilot.pause()
                self.assertIsInstance(app.screen, InputScreen)
                field = app.screen.query_one("#modal-input")
                field.value = "sk-test-key"
                await pilot.press("enter")
                await pilot.pause()
            self.assertEqual(json.loads(auth_file.read_text())["openai"]["key"],
                             "sk-test-key")
            self.assertIsInstance(app.screen, PickerScreen)
            self.assertNotIn("sk-test-key", self.transcript(app))

        self.run_app(scenario, size=(90, 26))

    def test_effort_command_sets_and_validates(self) -> None:
        async def scenario(app, pilot):
            app._command("/effort high")
            await pilot.pause()
            self.assertEqual(app.config.reasoning_effort, "high")
            self.assertFalse(app.config.reasoning_effort_auto)
            self.assertFalse(app.config.reasoning_effort_adaptive)
            app._command("/effort nonsense")
            await pilot.pause()
            self.assertIn("unsupported", self.history(app))
            self.assertEqual(app.config.reasoning_effort, "high")

            app._command("/effort adaptive")
            await pilot.pause()
            self.assertEqual(app.config.reasoning_effort, "")
            self.assertTrue(app.config.reasoning_effort_auto)
            self.assertTrue(app.config.reasoning_effort_adaptive)
            self.assertEqual(app._effort_label(), "adaptive")

            app._command("/effort auto")
            await pilot.pause()
            self.assertEqual(app.config.reasoning_effort, "")
            self.assertTrue(app.config.reasoning_effort_auto)
            self.assertFalse(app.config.reasoning_effort_adaptive)
            self.assertEqual(app._effort_label(), "auto")

        self.run_app(scenario)

    def test_think_only_controls_visibility_not_effort(self) -> None:
        async def scenario(app, pilot):
            app._command("/effort high")
            await pilot.pause()
            self.assertTrue(app._show_thinking)
            app._command("/think hide")
            await pilot.pause()
            self.assertFalse(app._show_thinking)
            self.assertEqual(app.config.reasoning_effort, "high")
            self.assertFalse(app.config.reasoning_effort_auto)
            # A level after /think is a usage error, never an effort change.
            app._command("/think low")
            await pilot.pause()
            self.assertFalse(app._show_thinking)
            self.assertEqual(app.config.reasoning_effort, "high")
            self.assertIn("/effort", self.history(app))
            app._command("/think on")
            await pilot.pause()
            self.assertTrue(app._show_thinking)
            self.assertEqual(app.config.reasoning_effort, "high")

        self.run_app(scenario)

    def test_effort_selector_reflows_on_narrow_screen(self) -> None:
        from my_agent.ui.effort import EffortBar

        async def scenario(app, pilot):
            app._command("/effort")
            await pilot.pause()
            bar = app.query_one("#effort", EffortBar)
            self.assertTrue(bar.has_class("visible"))
            self.assertTrue(bar.has_class("narrow"))
            self.assertIn("adaptive", bar.levels)
            # Every offered tab stays inside the bar (and the screen)
            # instead of clipping past the right edge.
            for level in bar.levels:
                tab = bar.query_one(f"#effort-tab-{level}")
                self.assertLessEqual(tab.region.right, bar.region.right)
                self.assertLessEqual(tab.region.bottom, bar.region.bottom)
            await pilot.click("#effort-tab-high")
            await pilot.pause()
            self.assertEqual(app.config.reasoning_effort, "high")
            self.assertFalse(app.config.reasoning_effort_auto)
            self.assertFalse(app.config.reasoning_effort_adaptive)

        self.run_app(scenario, size=(34, 24))

    def test_effort_adaptive_hidden_without_supported_levels(self) -> None:
        from my_agent.ui.effort import EffortBar

        async def scenario(app, pilot):
            # An unlisted model on an unrecognized provider advertises no
            # levels, so neither adaptive nor manual levels are offered.
            app.config.model = "zenmux-ai/z-ai/other"
            app._command("/effort adaptive")
            await pilot.pause()
            self.assertFalse(app.config.reasoning_effort_adaptive)
            self.assertIn("unsupported", self.history(app))
            app._command("/effort")
            await pilot.pause()
            bar = app.query_one("#effort", EffortBar)
            self.assertEqual(bar.levels, ["auto"])

        self.run_app(scenario, size=(90, 26))

    def test_model_switch_sanitizes_manual_and_keeps_adaptive(self) -> None:
        async def scenario(app, pilot):
            # Ultra advertises none/medium/high: a manual low is clamped
            # to the nearest supported level (medium) on switch.
            app._command("/effort low")
            await pilot.pause()
            app._apply_model("nim/nvidia/nemotron-3-ultra-550b-a55b")
            await pilot.pause()
            self.assertEqual(app.config.model,
                             "nim/nvidia/nemotron-3-ultra-550b-a55b")
            self.assertEqual(app.config.reasoning_effort, "medium")
            self.assertFalse(app.config.reasoning_effort_auto)
            self.assertIn("effort → medium", self.history(app))

            # Provider auto carries no level across a switch either.
            app._command("/effort auto")
            await pilot.pause()
            app._apply_model("nim/nvidia/nemotron-3.5-lightning-30b-a3b")
            await pilot.pause()
            self.assertEqual(app.config.reasoning_effort, "")
            self.assertTrue(app.config.reasoning_effort_auto)
            self.assertFalse(app.config.reasoning_effort_adaptive)

            # Adaptive survives a switch to a model with levels.
            app._command("/effort adaptive")
            await pilot.pause()
            app._apply_model("nim/nvidia/nemotron-3-ultra-550b-a55b")
            await pilot.pause()
            self.assertTrue(app.config.reasoning_effort_auto)
            self.assertTrue(app.config.reasoning_effort_adaptive)
            self.assertEqual(app._effort_label(), "adaptive")

        self.run_app(scenario, size=(90, 26))

    def test_model_change_is_refused_while_busy(self) -> None:
        async def scenario(app, pilot):
            original = app.config.model
            app._busy = True
            app._command("/model other/model")
            await pilot.pause()
            assert app.config.model == original
            self.assertIn("wait for the current turn", self.history(app))
            app._busy = False

        self.run_app(scenario)

    def test_context_reports_window(self) -> None:
        async def scenario(app, pilot):
            app._command("/context")
            await pilot.pause()
            text = self.transcript(app)
            self.assertIn("window", text.lower())

        self.run_app(scenario)

    def test_trajectory_stats_reads_trace(self) -> None:
        import json

        async def scenario(app, pilot):
            path = app.config.session_dir / f"{app.session.id}.trace.jsonl"
            path.write_text(json.dumps({"type": "model", "step": 1,
                                        "duration": 0.1, "retries": 1}) + "\n",
                            encoding="utf-8")
            app._command("/trajectory stats")
            await pilot.pause()
            text = self.transcript(app)
            self.assertIn("model_calls", text)

        self.run_app(scenario)

    def test_local_shell_runs_and_reports(self) -> None:
        async def scenario(app, pilot):
            app._handle_text("!echo tui-integration-ok")
            for _ in range(100):
                await pilot.pause(0.05)
                if "tui-integration-ok" in self.history(app):
                    break
            self.assertIn("tui-integration-ok", self.history(app))
            self.assertIn("exit 0", self.history(app))

        self.run_app(scenario)

    def test_local_shell_denies_escape(self) -> None:
        async def scenario(app, pilot):
            app._handle_text("!cat /etc/passwd")
            await pilot.pause()
            combined = self.history(app)
            self.assertTrue("denied" in combined.lower()
                            or "outside" in combined.lower(), combined)

        self.run_app(scenario)


if __name__ == "__main__":
    unittest.main()
