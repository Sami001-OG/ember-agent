"""Regression tests for the P0/P1/P2 stabilization and UX parity pass."""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from my_agent.config import Config
from my_agent.tui import AgentApp
from my_agent.ui.overlays import (QueueScreen, ShortcutsScreen,
                                  TimelineScreen)
from my_agent.ui.palette import PickerScreen


class Round2Tests(unittest.TestCase):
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
            mcp_config=self.root / "mcp.json",
            custom_models_file=self.root / "custom_models.json",
            keymap_file=self.root / "keymap.json",
            log_file=str(self.root / "logs" / "ember.log"),
            autonomy_mode="auto", auto_compact=False, toolsets={"core"},
            tracing=False, calibrate_effort=False, background_tasks=False,
            subagent_timeout=10)

    def run_app(self, scenario, size=(110, 32)) -> None:
        async def wrapper() -> None:
            app = AgentApp(self.config())
            async with app.run_test(size=size) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    # -- P0 fixes ------------------------------------------------------- #
    def test_plan_mode_blocks_bang_shell(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._command("/plan")
            with mock.patch.object(app, "run_worker") as worker:
                app._local_shell("echo should-not-run")
            worker.assert_not_called()
            self.assertIn("read-only plan mode", "\n".join(app._history))
            app._command("/build")

        self.run_app(scenario)

    def test_ctrl_c_double_press_guard(self) -> None:
        async def scenario(app, pilot):
            with mock.patch.object(app, "exit") as exit_app:
                app._busy = True
                app.action_quit()
                self.assertTrue(app.cancelled.is_set())
                exit_app.assert_not_called()
                app.action_quit()
                exit_app.assert_called_once()
            # Idle: first press only arms, second exits.
            app._busy = False
            app.cancelled.clear()
            app._quit_armed_at = None
            with mock.patch.object(app, "exit") as exit_app:
                app.action_quit()
                exit_app.assert_not_called()
                self.assertIn("press Ctrl+C again", "\n".join(app._history))
                app.action_quit()
                exit_app.assert_called_once()

        self.run_app(scenario)

    def test_btw_uses_isolated_client_and_repairs_tool_pairs(self) -> None:
        from my_agent.ui import commands_extra

        async def scenario(app, pilot):
            app.session.append({"role": "user", "content": "hi"})
            app.session.append({"role": "assistant", "content": "",
                                "tool_calls": [{
                                    "id": "call-x", "type": "function",
                                    "function": {"name": "read_file",
                                                 "arguments": "{}"}}]})
            captured = {}
            done = threading.Event()

            class FakeLLM:
                def __init__(self, config):
                    captured["config"] = config

                def ask(self, messages, tools, on_delta):
                    captured["messages"] = messages
                    done.set()
                    raise RuntimeError("stop after capture")

                def close(self):
                    captured["closed"] = True

            with mock.patch("my_agent.llm.LLM", FakeLLM):
                commands_extra.cmd_btw(app, "side question")
                for _ in range(100):
                    if done.is_set():
                        break
                    await asyncio.sleep(0.01)
                await pilot.pause()
                self.assertTrue(done.is_set())
                self.assertTrue(captured.get("closed"))
                history = captured["messages"]
                # Dropped assistant tool call must get a repaired tool result.
                self.assertTrue(any(m.get("role") == "tool" for m in history))

        self.run_app(scenario)

    def test_approval_notifies_and_warns_before_timeout(self) -> None:
        async def scenario(app, pilot):
            with mock.patch.object(app, "_notify_event") as notify, \
                    mock.patch.object(app, "_schedule_approval_warning"):
                app._approval_event = threading.Event()
                app._present_permission("Permission: Run a shell command\n"
                                        "command: ls")
            notify.assert_called_with("approval")
            app._approval_event = threading.Event()
            app._warn_approval_expiring()
            app._approval_event = None
            self.assertTrue(any("expires in 30s" in line
                                for line in app._history))
            app.query_one("#permission").hide_bar()

        self.run_app(scenario)

    # -- shortcuts & help ---------------------------------------------- #
    def test_question_mark_shortcuts_and_help_keys_complete(self) -> None:
        async def scenario(app, pilot):
            rows = app.shortcut_rows()
            keys = " ".join(f"{key} {action}" for key, action in rows)
            self.assertIn("Agents view", keys)
            self.assertIn("Activity panel", keys)
            self.assertIn("E steer", keys)
            app._command("/help keys")
            await pilot.pause()
            self.assertIn("Activity panel", "\n".join(app._history))
            await pilot.press("?")
            await pilot.pause()
            self.assertIsInstance(app.screen, ShortcutsScreen)
            await pilot.press("escape")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, ShortcutsScreen)

        self.run_app(scenario)

    # -- timeline / Esc Esc / fork ------------------------------------- #
    def test_timeline_edit_and_fork(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app.session.append({"role": "user", "content": "first prompt",
                                "ui_turn": "t1"})
            app.session.append({"role": "assistant", "content": "a1",
                                "ui_turn": "t1"})
            app.session.append({"role": "user", "content": "second prompt",
                                "ui_turn": "t2"})
            app.session.save()
            # Double Escape on empty idle composer opens the timeline.
            await pilot.press("escape", "escape")
            await pilot.pause()
            self.assertIsInstance(app.screen, TimelineScreen)
            await pilot.press("up")
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(app.query_one("#prompt").value, "first prompt")
            # Fork from the second turn creates a truncated session.
            app.action_timeline()
            await pilot.pause()
            await pilot.press("f")
            await pilot.pause()
            self.assertEqual(len(app.sessions), 2)
            self.assertEqual([m.get("role") for m in app.session.messages],
                             ["user", "assistant"])
            self.assertEqual(app.session.messages[0]["content"], "first prompt")

        self.run_app(scenario)

    # -- queue panel ---------------------------------------------------- #
    def test_queue_panel_edit_and_delete_and_commands(self) -> None:
        async def scenario(app, pilot):
            app._queue.append("one")
            app._queue.append("two")
            app._queue.append("three")
            app.show_queue_screen()
            await pilot.pause()
            self.assertIsInstance(app.screen, QueueScreen)
            await pilot.press("down")
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(app.query_one("#prompt").value, "two")
            self.assertEqual(list(app._queue), ["one", "three"])
            app._command("/queue delete 1")
            self.assertEqual(list(app._queue), ["three"])
            app._command("/queue clear")
            self.assertEqual(list(app._queue), [])
            app._notice_count = 0
            app._command("/queue")
            await pilot.pause()
            self.assertIn("queue is empty", "\n".join(app._history))

        self.run_app(scenario)

    # -- subagent steering / pause / subtree --------------------------- #
    def test_subagent_steer_pause_and_subtree_stop(self) -> None:
        from my_agent.activity import ActivityHub, AgentLineage
        from my_agent.subagents import SubagentManager

        class Fake:
            def __init__(self, config, session=None, lineage=None, hub=None,
                         manager=None):
                self.outcome, self.last_verification = "complete", "passed"
                self.total_usage = {}
                self.steered = []

            def run(self, goal, ask_user=None, emit=None, cancelled=None,
                    steer=None):
                while cancelled and not cancelled():
                    if steer:
                        self.steered.extend(steer())
                    time.sleep(0.01)
                return "stopped"

            def close(self):
                pass

        cfg = self.config()
        manager = SubagentManager(cfg, hub=ActivityHub(), agent_factory=Fake,
                                  max_concurrency=2, max_depth=3)
        root = AgentLineage.root("root")
        result = {}

        def run_parent():
            result["p"] = manager.run_one(root, "parent")

        parent_thread = threading.Thread(target=run_parent)
        parent_thread.start()
        deadline = time.monotonic() + 5
        parent_id = None
        while time.monotonic() < deadline:
            rows = [r for r in manager.list() if r["goal"] == "parent"]
            if rows:
                parent_id = rows[0]["id"]
                break
            time.sleep(0.01)
        self.assertIsNotNone(parent_id)
        with mock.patch.object(manager, "_factory", wraps=manager._factory):
            nested = {}
            child_thread = threading.Thread(
                target=lambda: nested.update(manager.run_one(
                    manager.get(parent_id) and AgentLineage(
                        parent_id, "root", "root", 1), "child")))
            child_thread.start()
            deadline = time.monotonic() + 5
            child_id = None
            while time.monotonic() < deadline:
                rows = [r for r in manager.list() if r["goal"] == "child"]
                if rows:
                    child_id = rows[0]["id"]
                    break
                time.sleep(0.01)
            self.assertIsNotNone(child_id)
            self.assertTrue(manager.steer(child_id, "focus on tests"))
            self.assertTrue(manager.pause(child_id, True))
            self.assertTrue(manager.get(child_id).paused)
            self.assertIn("focus on tests",
                          manager.get(child_id).steer_queue)
            self.assertTrue(manager.pause(child_id, False))
            self.assertEqual(manager.stop_subtree(child_id), 1)
            child_thread.join(timeout=5)
            manager.cancel(parent_id)
            parent_thread.join(timeout=5)
        self.assertFalse(child_thread.is_alive())
        self.assertFalse(parent_thread.is_alive())

    # -- review / diff -------------------------------------------------- #
    def test_review_includes_current_diff_and_queues_when_busy(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            submitted = []
            with mock.patch.object(app, "_git_diff_sections",
                                   return_value={"a.py": "+new line"}):
                app._busy = True
                app._command("/review check edge cases")
                self.assertEqual(len(app._queue), 1)
                prompt = app._queue.pop(0)
                self.assertIn("+new line", prompt)
                self.assertIn("check edge cases", prompt)
                app._busy = False
                with mock.patch.object(app, "_submit",
                                       side_effect=submitted.append):
                    app._command("/review")
                self.assertEqual(len(submitted), 1)
                self.assertIn("review", submitted[0].lower())

        self.run_app(scenario)

    def test_diff_viewer_sources_and_noise_filter(self) -> None:
        from my_agent.ui.diff_view import DiffScreen

        async def scenario(app, pilot):
            screen = DiffScreen({}, "diff", sources={
                "step": {"a.py": "-old\n+new", "package-lock.json": "+lock"},
                "git": {"b.py": "+git"},
            })
            app.push_screen(screen)
            await pilot.pause()
            self.assertIn("step", screen._title())
            screen.action_toggle_noise()
            self.assertNotIn("package-lock.json", screen.paths.values())
            screen.action_cycle_source()
            self.assertEqual(screen.current, "b.py")
            await pilot.press("escape")
            await pilot.pause()

        self.run_app(scenario)

    # -- composer / editor / @ / vim / keymap -------------------------- #
    def test_at_autocomplete_replaces_token(self) -> None:
        async def scenario(app, pilot):
            (self.root / "sample.py").write_text("print(1)\n")
            app._file_cache = (0.0, [])
            prompt = app.query_one("#prompt")
            prompt.value = "check @sam"
            app._on_value_changed(prompt.value)
            await pilot.pause()
            self.assertEqual(app._suggestion_kind, "file")
            self.assertTrue(app._suggestions)
            self.assertIn("sample.py", app._suggestions[0])
            app._handle_text("check @sam")
            self.assertEqual(prompt.value, "check @sample.py")
            self.assertFalse(app._suggestions)

        self.run_app(scenario)

    def test_external_editor_updates_draft(self) -> None:
        from contextlib import contextmanager

        async def scenario(app, pilot):
            prompt = app.query_one("#prompt")
            prompt.value = "old draft"

            @contextmanager
            def fake_suspend():
                yield

            def fake_run(argv, check=False):
                Path(argv[-1]).write_text("edited draft\nsecond line")

            with mock.patch.object(app, "suspend", return_value=fake_suspend()), \
                    mock.patch("subprocess.run", side_effect=fake_run):
                app.action_open_editor()
            self.assertEqual(prompt.value, "edited draft\nsecond line")
            self.assertIn("editor", "\n".join(app._history).lower())

        self.run_app(scenario)

    def test_keymap_set_and_reset_changes_binding(self) -> None:
        async def scenario(app, pilot):
            self.assertTrue(app.set_keymap("toggle_sidebar", "f10"))
            keys = [key for key, binding in app._bindings
                    if binding.action == "toggle_sidebar"]
            self.assertIn("f10", keys)
            self.assertTrue((self.root / "keymap.json").exists())
            app.reset_keymap()
            keys = [key for key, binding in app._bindings
                    if binding.action == "toggle_sidebar"]
            self.assertIn("ctrl+b", keys)
            self.assertFalse((self.root / "keymap.json").exists())
            app._command("/keymap list")
            await pilot.pause()
            app._command("/keymap set nope f1")
            self.assertIn("unknown action", "\n".join(app._history))

        self.run_app(scenario)

    def test_vim_normal_mode_edits(self) -> None:
        async def scenario(app, pilot):
            app._command("/vim on")
            prompt = app.query_one("#prompt")
            prompt.value = "abc"
            prompt.cursor_location = (0, 2)
            await pilot.pause()
            self.assertTrue(app._vim_normal)
            await pilot.press("x")
            await pilot.pause()
            self.assertEqual(prompt.value, "ab")
            await pilot.press("i")
            await pilot.pause()
            self.assertFalse(app._vim_normal)
            await pilot.press("c")
            await pilot.pause()
            self.assertEqual(prompt.value, "abc")
            await pilot.press("escape")
            await pilot.pause()
            self.assertTrue(app._vim_normal)
            self.assertNotIn("Stopping", "\n".join(app._history))
            app._command("/vim off")

        self.run_app(scenario)

    # -- theme / statusline / copy / a11y / feedback -------------------- #
    def test_theme_gallery_preview_apply_cancel(self) -> None:
        async def scenario(app, pilot):
            app._command("/theme")
            await pilot.pause()
            self.assertIsInstance(app.screen, PickerScreen)
            await pilot.press("down")
            await pilot.pause()
            self.assertEqual(app.theme, "ember-light")
            await pilot.press("escape")
            await pilot.pause()
            self.assertEqual(app.theme, "ember")
            app._command("/theme")
            await pilot.pause()
            await pilot.press("down", "enter")
            await pilot.pause()
            self.assertEqual(app.theme, "ember-light")
            app._command("/theme dark")
            self.assertEqual(app.theme, "ember")

        self.run_app(scenario)

    def test_statusline_items_and_copy(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("context", {"used": 1, "budget": 100000,
                                      "percent": 0.001})
            app.config.autonomy_mode = "approval"
            app._command("/statusline tokens,cost")
            await pilot.pause()
            text = app.query_one("#footer").render().plain
            self.assertIn("1 token", text)
            self.assertIn("$", text)
            self.assertNotIn("approval", text)
            app.config.autonomy_mode = "auto"
            app._command("/statusline reset")
            self.assertIn("tokens", app._statusline_items)
            app.session.append({"role": "assistant",
                                "content": "Result:\n```py\nprint(1)\n```"})
            with mock.patch("my_agent.clipboard.copy_text",
                            return_value="termux-clipboard-set") as copier:
                app._command("/copy code")
            copier.assert_called_once_with("print(1)")
            with mock.patch("my_agent.clipboard.copy_text", return_value=""):
                app._command("/copy")
            self.assertIn("could not copy", "\n".join(app._history))

        self.run_app(scenario)

    def test_streaming_tick_refreshes_visible_footer_elapsed_only(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._command("/statusline tokens,elapsed")
            await pilot.pause()
            footer = app.query_one("#footer")
            app._busy = True
            app._turn_started = time.monotonic() - 2.1
            app._last_visible = time.monotonic()
            with mock.patch.object(app, "_refresh",
                                   side_effect=AssertionError("full refresh")), \
                    mock.patch.object(app, "_provider_connected",
                                      side_effect=AssertionError("auth check")), \
                    mock.patch.object(app, "_branch_label",
                                      side_effect=AssertionError("git branch")):
                app._tick()
                self.assertIn("2s", footer.render().plain)
                with mock.patch.object(footer, "update",
                                       wraps=footer.update) as update:
                    app._tick()
                    update.assert_not_called()
                app._turn_started -= 1.0
                app._tick()
                self.assertIn("3s", footer.render().plain)

        self.run_app(scenario)

    def test_animations_a11y_and_feedback_bundle(self) -> None:
        async def scenario(app, pilot):
            app._command("/animations off")
            self.assertTrue(app.config.reduced_motion)
            self.assertEqual(app.animation_level, "none")
            app._command("/animations on")
            self.assertFalse(app.config.reduced_motion)
            app._command("/a11y on")
            self.assertTrue(app.config.screen_reader)
            self.assertEqual(app.theme, "ember-contrast")
            app._command("/a11y off")
            self.assertNotEqual(app.theme, "ember-contrast")
            target = self.root / "diag.zip"
            app._command(f"/feedback {target}")
            self.assertTrue(target.exists())
            with zipfile.ZipFile(target) as archive:
                names = archive.namelist()
                self.assertIn("summary.json", names)
                self.assertIn("logs/ember.log", names)
                summary = json.loads(archive.read("summary.json"))
                self.assertIn("config", summary)
                self.assertNotIn("api_key", json.dumps(summary))

        self.run_app(scenario)

    # -- tabs / session meta ------------------------------------------- #
    def test_tab_close_reopen_pin_archive(self) -> None:
        async def scenario(app, pilot):
            first = app.session.id
            app._command("/tab new")
            second = app.session.id
            self.assertEqual(len(app.sessions), 2)
            app._command("/tab close")
            self.assertEqual(len(app.sessions), 1)
            app._command("/tab reopen")
            self.assertEqual(len(app.sessions), 2)
            self.assertEqual(app.session.id, second)
            app._command("/tab pin")
            self.assertIn(second, app._pinned_sessions)
            self.assertTrue((self.root / ".sessions" / "tabs.json").exists())
            app._command("/tab close")
            app._command("/tab archive")
            self.assertIn(first, app._archived_sessions)
            self.assertNotIn(first, [row["id"] for row in
                                     app._visible_session_rows()])
            app._command("/tab unarchive " + first)
            self.assertNotIn(first, app._archived_sessions)

        self.run_app(scenario)

    # -- agents command / palette actions ------------------------------- #
    def test_agents_command_opens_activity_panel(self) -> None:
        async def scenario(app, pilot):
            app._command("/agents")
            await pilot.pause()
            self.assertTrue(app._activity_open)
            self.assertEqual(app._activity_tab, "agents")
            app.action_activity_close()
            app.action_palette()
            await pilot.pause()
            app.screen.dismiss("action:action_theme_picker")
            await pilot.pause()
            self.assertIsInstance(app.screen, PickerScreen)
            await pilot.press("escape")
            await pilot.pause()

        self.run_app(scenario)

    # -- turn rate display --------------------------------------------- #
    def test_live_rate_uses_agent_rate_not_wall_time_total_usage(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._show_turn_metrics = True
            app._busy = True
            app._turn_started = time.monotonic() - 5.0
            # A huge prompt must not inflate the live rate.
            app.agent.total_usage = {
                "prompt_tokens": 500_000, "completion_tokens": 10_000,
            }
            app.agent.output_tokens_per_second = 42.37
            self.assertIn("42.4 tok/s", app._live_elapsed_label())
            self.assertNotIn("102000", app._live_elapsed_label())
            app.agent.output_tokens_per_second = 0.0
            self.assertIn("0.0 tok/s", app._live_elapsed_label())
            for bad in (float("nan"), float("inf"), -1.0, True, "10", None):
                app.agent.output_tokens_per_second = bad
                self.assertNotIn("tok/s", app._live_elapsed_label())
            # The previous turn's rate is hidden before Agent.run starts.
            app.agent.output_tokens_per_second = 77.7
            with mock.patch.object(app, "_refresh"):
                app._begin_work("Thinking")
            self.assertIn("0s", app._live_elapsed_label())
            self.assertNotIn("77.7 tok/s", app._live_elapsed_label())
            app._done()

        self.run_app(scenario)

    def test_turn_receipt_rate_prefers_output_field_and_legacy_fallback(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            base = {"outcome": "complete", "verification": "passed",
                    "model": "openai/gpt-4.1", "duration": 2.5}
            app._on_event("turn_result", {
                **base, "tokens_per_second": 999.0,
                "output_tokens_per_second": 12.34,
            })
            text = "\n".join(app._history)
            self.assertIn("12.3 tok/s", text)
            self.assertNotIn("999.0 tok/s", text)
            app._history.clear()
            # Explicit None means unknown even when the legacy key is set.
            app._on_event("turn_result", {
                **base, "tokens_per_second": 999.0,
                "output_tokens_per_second": None,
            })
            text = "\n".join(app._history)
            self.assertIn("tok/s unknown", text)
            self.assertNotIn("999.0 tok/s", text)
            app._history.clear()
            # Legacy receipts without the new key keep the old fallback.
            app._on_event("turn_result", {**base, "tokens_per_second": 88.8})
            self.assertIn("88.8 tok/s", "\n".join(app._history))
            app._history.clear()
            for bad in (float("nan"), float("inf"), -3.0, True):
                app._on_event("turn_result", {
                    **base, "output_tokens_per_second": bad,
                })
                self.assertIn("tok/s unknown", "\n".join(app._history))
                app._history.clear()

        self.run_app(scenario)

    def test_cli_turn_result_rate_prefers_output_field_and_legacy_fallback(self) -> None:
        import io
        from rich.console import Console
        import my_agent.cli as cli

        def render(payload):
            buffer = io.StringIO()
            original = cli.console
            cli.console = Console(file=buffer, force_terminal=False, width=200)
            try:
                cli._emitter({"yes": False})("turn_result", payload)
            finally:
                cli.console = original
            return buffer.getvalue()

        base = {"outcome": "complete", "verification": "passed",
                "model": "openai/gpt-4.1", "duration": 2.5}
        text = render({**base, "tokens_per_second": 999.0,
                       "output_tokens_per_second": 12.34})
        self.assertIn("12.3 tok/s", text)
        self.assertNotIn("999.0 tok/s", text)
        text = render({**base, "tokens_per_second": 999.0,
                       "output_tokens_per_second": None})
        self.assertIn("tok/s unknown", text)
        self.assertNotIn("999.0 tok/s", text)
        self.assertIn("88.8 tok/s", render({**base, "tokens_per_second": 88.8}))
        self.assertIn("tok/s unknown", render({
            **base, "output_tokens_per_second": float("nan")}))


if __name__ == "__main__":
    unittest.main()
