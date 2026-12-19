"""Activity bar/panel: counters, keyboard+mouse, cancel, busy, resize."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from my_agent import diagnostics
from my_agent.activity import AgentLineage
from my_agent.config import Config
from my_agent.session import Session
from my_agent.subagents import SubagentRecord
from my_agent.tasks import BackgroundTask
from my_agent.tui import AgentApp
from my_agent.tools.builtin import apply_patch, patch, write_file
from my_agent.tools.registry import ToolContext
from my_agent.ui.subagent_view import SubagentScreen
from my_agent.ui.widgets import ActivityGroup, AnswerBlock, ProgressRow


class ActivityTuiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._handlers = list(logging.getLogger().handlers)
        self._excepthook = sys.excepthook
        self._thread_hook = threading.excepthook

    def tearDown(self) -> None:
        root = logging.getLogger()
        for handler in list(root.handlers):
            if handler not in self._handlers:
                root.removeHandler(handler)
                try:
                    handler.close()
                except Exception:  # noqa: BLE001
                    pass
        sys.excepthook = self._excepthook
        threading.excepthook = self._thread_hook
        diagnostics._LOG_PATH = None
        diagnostics._HANDLER = None
        self.tmp.cleanup()

    def config(self) -> Config:
        return Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            mcp_config=self.root / "mcp.json",
            custom_models_file=self.root / "custom_models.json",
            log_file=str(self.root / "logs" / "ember.log"),
            autonomy_mode="auto", auto_compact=False, toolsets={"core"},
            tracing=False, calibrate_effort=False, background_tasks=True)

    def run_app(self, scenario, size=(120, 40)) -> None:
        async def wrapper() -> None:
            app = AgentApp(self.config())
            async with app.run_test(size=size) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    @staticmethod
    def _seed_agent(app, agent_id="agent-seed", goal="seeded delegation"):
        lineage = getattr(app.agent, "lineage", None)
        parent_id = str(getattr(lineage, "agent_id", "") or "root")
        root_id = str(getattr(lineage, "root_id", "") or parent_id)
        record = SubagentRecord(
            id=agent_id, parent_id=parent_id, root_id=root_id, depth=1,
            goal=goal, model=app.config.model, toolsets=["core"],
            status="running")
        app.agent.subagent_manager._records[agent_id] = record
        return record

    @staticmethod
    def _screen_text(app) -> str:
        parts = []
        for widget in app.screen.query("*"):
            try:
                parts.append(widget.render().plain)
            except Exception:  # noqa: BLE001
                continue
        return "\n".join(parts)

    @staticmethod
    def _seed_shell(app, shell_id="fg-seed"):
        hub = app.agent.activity_hub
        event = hub.new_shell_cancel(shell_id)
        hub.publish("shell.started", app.agent.lineage, label="sleep 30",
                    shell_id=shell_id, command="sleep 30")
        return event

    def test_bar_hidden_until_activity_then_visible_with_counters(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._update_activity_bar()
            await pilot.pause()
            # Nothing active: the bar takes no screen space at all.
            self.assertFalse(app.query_one("#activity-bar").display)
            self._seed_agent(app)
            self._seed_shell(app)
            app._update_activity_bar()
            await pilot.pause()
            bar = app.query_one("#activity-bar")
            self.assertIn("Agents 1",
                          app.query_one("#activity-tab-agents").render().plain)
            self.assertIn("Shell 1", app.query_one("#activity-tab-shell").render().plain)
            # Absolute bottom: the bar ends at the screen's last row.
            region = bar.region
            self.assertGreaterEqual(region.y + region.height, app.size.height - 1)
            self.assertTrue(app.query_one("#prompt"))
            self.assertTrue(app.query_one("#activity-bar").display)
            self.assertFalse(app.query_one("#activity-panel").display)

        self.run_app(scenario)

    def test_bar_hides_again_when_nothing_is_active(self) -> None:
        async def scenario(app, pilot):
            record = self._seed_agent(app)
            record.status = "done"  # completed alone is not "active"
            app._activity_log_at = 0.0
            app._update_activity_bar()
            await pilot.pause()
            self.assertFalse(app.query_one("#activity-bar").display)
            # Opening the panel (e.g. /activity agents to inspect the
            # completed agent) reveals the bar while it is open.
            app.action_activity_tab("agents")
            await pilot.pause()
            self.assertTrue(app.query_one("#activity-bar").display)
            app.action_activity_close()
            app._update_activity_bar()
            await pilot.pause()
            self.assertFalse(app.query_one("#activity-bar").display)

        self.run_app(scenario)

    def test_new_log_lines_activate_the_bar_until_viewed(self) -> None:
        async def scenario(app, pilot):
            diagnostics.configure_diagnostics(app.config, interactive=True)
            app._activity_log_baseline = None
            app._activity_log_at = 0.0
            app._update_activity_bar()
            await pilot.pause()
            self.assertFalse(app.query_one("#activity-bar").display)
            logging.getLogger("my_agent.test").info("fresh activity line")
            for handler in logging.getLogger().handlers:
                handler.flush()
            app._activity_log_at = 0.0
            app._update_activity_bar()
            await pilot.pause()
            self.assertTrue(app.query_one("#activity-bar").display)
            self.assertGreaterEqual(app._activity_counts()["logs"], 1)
            # Viewing the logs marks them seen; with nothing else active
            # the bar hides again.
            app.action_activity_tab("logs")
            await pilot.pause()
            app.action_activity_close()
            app._activity_log_at = 0.0
            app._update_activity_bar()
            await pilot.pause()
            self.assertFalse(app.query_one("#activity-bar").display)

        self.run_app(scenario)

    def test_activity_bar_config_switch_hides_bar(self) -> None:
        async def scenario(app, pilot):
            app.config.activity_bar = False
            self._seed_agent(app)
            app._update_activity_bar()
            await pilot.pause()
            self.assertFalse(app.query_one("#activity-bar").display)

        self.run_app(scenario)

    def test_alt_keys_open_tabs_while_busy_and_escape_closes(self) -> None:
        async def scenario(app, pilot):
            app._busy = True  # panel must stay reachable during generation
            await pilot.press("alt+2")
            await pilot.pause()
            self.assertTrue(app._activity_open)
            self.assertEqual(app._activity_tab, "shell")
            self.assertTrue(app.has_class("activity-open"))
            panel = app.query_one("#activity-panel")
            self.assertTrue(panel.display)
            panel.focus()
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            self.assertFalse(app._activity_open)
            app._busy = False

        self.run_app(scenario)

    def test_mouse_clicks_open_tabs_and_select_rows(self) -> None:
        async def scenario(app, pilot):
            self._seed_shell(app)
            await pilot.click("#activity-tab-shell")
            await pilot.pause()
            self.assertTrue(app._activity_open)
            self.assertEqual(app._activity_tab, "shell")
            await pilot.click("#activity-row-0")
            await pilot.pause()
            selected = app._selected_activity_item()
            self.assertEqual(selected["id"], "fg-seed")

        self.run_app(scenario)

    def test_bar_keyboard_left_right_cycles_and_toggles(self) -> None:
        async def scenario(app, pilot):
            bar = app.query_one("#activity-bar")
            bar.focus()
            await pilot.pause()
            await pilot.press("right")
            await pilot.pause()
            self.assertEqual(app._activity_tab, "shell")
            self.assertTrue(app._activity_open)
            await pilot.press("right", "right")
            await pilot.pause()
            self.assertEqual(app._activity_tab, "changes")
            await pilot.press("right")
            await pilot.pause()
            self.assertEqual(app._activity_tab, "logs")
            await pilot.press("enter")
            await pilot.pause()
            self.assertFalse(app._activity_open)

        self.run_app(scenario)

    def test_delete_cancels_only_the_selected_worker(self) -> None:
        async def scenario(app, pilot):
            record = self._seed_agent(app)
            other = self._seed_agent(app, "agent-other", "keep running")
            outcome: dict = {}

            async def cancel_selected():
                app.action_activity_tab("agents")
                await pilot.pause()
                app._activity_selected = record.id
                app.action_cancel_activity()
                outcome["record_cancelled"] = record.cancel_event.is_set()
                outcome["other_untouched"] = not other.cancel_event.is_set()

            await cancel_selected()
            self.assertTrue(outcome["record_cancelled"])
            self.assertTrue(outcome["other_untouched"])
            # Shell cancellation is per-process, not via the turn cancel.
            event = self._seed_shell(app)
            app.action_activity_tab("shell")
            await pilot.pause()
            app._activity_selected = "fg-seed"
            app.action_cancel_activity()
            self.assertTrue(event.is_set())
            self.assertFalse(app.cancelled.is_set())

        self.run_app(scenario)

    def test_tasks_tab_lists_and_cancels_background_tasks(self) -> None:
        async def scenario(app, pilot):
            task = BackgroundTask(id="task-seed", prompt="seeded background job",
                                  status="running")
            app.agent.tasks.tasks["task-seed"] = task
            app.action_activity_tab("tasks")
            await pilot.pause()
            selected = app._selected_activity_item()
            self.assertEqual(selected["id"], "task-seed")
            self.assertIn("seeded background job", selected["detail"])
            app.action_cancel_activity()
            self.assertTrue(task.stop.is_set())

        self.run_app(scenario)

    def test_logs_tab_reads_the_diagnostics_file(self) -> None:
        path = diagnostics.configure_diagnostics(self.config(), interactive=True)
        logging.getLogger("my_agent.test").info("visible-in-panel-marker")
        for handler in logging.getLogger().handlers:
            handler.flush()

        async def scenario(app, pilot):
            app.action_activity_tab("logs")
            await pilot.pause()
            rows = app._activity_items_for("logs")
            self.assertTrue(any("visible-in-panel-marker" in row["label"]
                                or "visible-in-panel-marker" in row["detail"]
                                for row in rows))
            self.assertTrue(path.is_file())

        self.run_app(scenario)

    def test_subagent_event_updates_panel_without_transcript_pollution(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            before = len(app._history)
            app._on_event("subagent_event", {
                "kind": "tool_start", "agent_id": "a1",
                "parent_id": app.agent.lineage.agent_id,
                "root_id": app.agent.lineage.root_id,
                "depth": 1, "goal": "child goal",
                "summary": "tool: terminal",
                "data": {"name": "terminal"},
            })
            await pilot.pause()
            self.assertEqual(app._last_update_text, "tool: terminal")
            self.assertLessEqual(len(app._history), before + 1)

        self.run_app(scenario)

    def test_resize_keeps_bar_and_composer_usable(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            self._seed_agent(app)
            for width, height in ((34, 14), (80, 24), (160, 50)):
                await pilot.resize_terminal(width, height)
                await pilot.pause()
                self.assertTrue(app.query_one("#activity-bar"))
                self.assertTrue(app.query_one("#prompt"))
                self.assertIn("Agents", app.query_one(
                    "#activity-tab-agents").render().plain)

        self.run_app(scenario)

    def test_escape_closes_panel_from_composer_focus(self) -> None:
        # Regression: Escape used to fall through to the turn-interrupt
        # path whenever the composer (not the panel) had focus.
        async def scenario(app, pilot):
            await pilot.press("alt+2")
            await pilot.pause()
            self.assertTrue(app._activity_open)
            self.assertEqual(getattr(app.focused, "id", None), "prompt")
            await pilot.press("escape")
            await pilot.pause()
            self.assertFalse(app._activity_open)
            self.assertFalse(app.cancelled.is_set())

        self.run_app(scenario)

    def test_escape_closes_panel_before_interrupting_turn(self) -> None:
        async def scenario(app, pilot):
            app._busy = True
            await pilot.press("alt+1")
            await pilot.pause()
            self.assertTrue(app._activity_open)
            await pilot.press("escape")
            await pilot.pause()
            self.assertFalse(app._activity_open)
            self.assertFalse(app.cancelled.is_set())
            await pilot.press("escape")
            await pilot.pause()
            self.assertTrue(app.cancelled.is_set())
            app.cancelled.clear()
            app._busy = False

        self.run_app(scenario)

    def test_enter_opens_subagent_session_view(self) -> None:
        async def scenario(app, pilot):
            import time as _time

            record = self._seed_agent(app, goal="inspect the widget")
            now = _time.monotonic()
            record.note_event({"kind": "tool_start", "at": now, "id": "c1",
                               "name": "terminal",
                               "args": {"command": "echo hi"}})
            record.note_event({"kind": "tool_result", "at": now + 0.1,
                               "id": "c1", "name": "terminal",
                               "result": '{"stdout":"hi\\n","stderr":"","exit_code":0}'})
            record.note_event({"kind": "final", "at": now + 0.2,
                               "text": "done answer"})
            app.action_activity_tab("agents")
            await pilot.pause()
            app.query_one("#activity-panel").focus()
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            self.assertIsInstance(app.screen, SubagentScreen)
            head = app.screen.query_one("#subagent-head").render().plain
            self.assertIn("inspect the widget", head)
            text = self._screen_text(app)
            self.assertIn("Bash", text)
            self.assertIn("echo hi", text)
            self.assertIn("done answer", text)
            await pilot.press("escape")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, SubagentScreen)

        self.run_app(scenario)

    def test_second_click_opens_subagent_session_view(self) -> None:
        async def scenario(app, pilot):
            self._seed_agent(app, goal="clickable child")
            await pilot.click("#activity-tab-agents")
            await pilot.pause()
            await pilot.click("#activity-row-0")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, SubagentScreen)
            await pilot.click("#activity-row-0")
            await pilot.pause()
            self.assertIsInstance(app.screen, SubagentScreen)
            await pilot.press("escape")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, SubagentScreen)

        self.run_app(scenario)

    def test_subagent_view_live_updates_siblings_and_cancel(self) -> None:
        async def scenario(app, pilot):
            import time as _time

            first = self._seed_agent(app, "agent-first", "first child")
            self._seed_agent(app, "agent-second", "second child")
            app.action_open_subagent(first.id)
            await pilot.pause()
            first.note_event({"kind": "tool_start", "at": _time.monotonic(),
                              "id": "live-1", "name": "terminal",
                              "args": {"command": "sleep 1"}})
            await asyncio.sleep(0.5)
            await pilot.pause()
            self.assertIn("sleep 1", self._screen_text(app))
            await pilot.press("right")
            await pilot.pause()
            head = app.screen.query_one("#subagent-head").render().plain
            self.assertIn("second child", head)
            await pilot.press("ctrl+d")
            await pilot.pause()
            second = app.agent.subagent_manager.get("agent-second")
            self.assertTrue(second.cancel_event.is_set())
            self.assertFalse(first.cancel_event.is_set())
            self.assertIsInstance(app.screen, SubagentScreen)
            await pilot.press("up")  # parent is the main agent: back out
            await pilot.pause()
            self.assertNotIsInstance(app.screen, SubagentScreen)

        self.run_app(scenario)

    def test_execution_stays_one_unified_group_across_progress_and_waits(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._busy = True
            app._add_user("build the chess engine")
            app._on_event("tool_start", {
                "id": "r1", "name": "read_file", "args": {"path": "a.py"}})
            app._on_event("tool_result", {
                "id": "r1", "name": "read_file", "result": '{"total_lines": 3}'})
            # A long model wait (heartbeat row) must not fragment the group.
            app._last_visible = time.monotonic() - 30
            app._update_wait()
            await pilot.pause()
            self.assertIsNotNone(app._activity)
            app._on_event("progress", {"text": "halfway through the engine"})
            app._on_event("status", {"text": "Working on move generation"})
            app._on_event("tool_start", {
                "id": "r2", "name": "read_file", "args": {"path": "b.py"}})
            app._on_event("tool_result", {
                "id": "r2", "name": "read_file", "result": '{"total_lines": 5}'})
            await pilot.pause()
            groups = list(app.query(ActivityGroup))
            self.assertEqual(len(groups), 1)
            self.assertIn("2 reads", groups[0].summary.render().plain)
            rows = list(app.query(ProgressRow))
            self.assertEqual(len(rows), 1)
            children = list(app._view().children)
            self.assertLess(children.index(groups[0]), children.index(rows[0]))
            app._busy = False

        self.run_app(scenario)

    def test_diffstat_and_card_summaries(self) -> None:
        ctx = ToolContext(config=self.config())
        created = json.loads(write_file(ctx, "mod.py", "one\ntwo\n"))
        self.assertEqual((created["added"], created["removed"]), (2, 0))
        updated = json.loads(write_file(ctx, "mod.py", "one\nthree\nfour\n"))
        self.assertEqual((updated["added"], updated["removed"]), (2, 1))
        patched = json.loads(patch(ctx, "mod.py", old="three", new="3"))
        self.assertEqual((patched["added"], patched["removed"]), (1, 1))
        applied = json.loads(apply_patch(
            ctx, "*** Begin Patch\n*** Add File: extra.txt\n+alpha\n+beta\n"
                 "*** End Patch"))
        self.assertEqual(applied["applied"][0]["added"], 2)
        self.assertEqual(applied["applied"][0]["removed"], 0)

        async def scenario(app, pilot):
            lines, _ = app._result_lines(
                "patch", '{"added": 128, "removed": 24}')
            self.assertEqual(lines, ["+128 −24"])
            lines, _ = app._result_lines(
                "terminal", '{"stdout": "ok\\n", "stderr": "", "exit_code": 0}')
            self.assertEqual(lines[-1], "exit 0")
            lines, failed = app._result_lines("delegate_tasks", json.dumps({
                "summary": {"total": 3, "done": 2, "failed": 1},
                "results": [{"answer": "a"}, {"answer": "b"},
                            {"error": "boom"}]}))
            self.assertIn("Delegated 3 tasks · 2 done", lines[0])
            self.assertTrue(failed)
            lines, _ = app._result_lines("apply_patch", json.dumps({
                "applied": [{"path": "/x/orchestration.py", "action": "update",
                             "added": 128, "removed": 24}]}))
            self.assertEqual(lines, ["orchestration.py +128 −24"])

        self.run_app(scenario)

    def test_replay_grouping_matches_live_grouping(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._in_replay = True  # what _replay_session sets
            app._add_user("build")
            app._on_event("tool_start", {
                "id": "r1", "name": "read_file", "args": {"path": "a.py"}})
            app._on_event("tool_result", {
                "id": "r1", "name": "read_file", "result": '{"total_lines": 1}'})
            app._add_progress("replayed milestone")
            app._on_event("tool_start", {
                "id": "r2", "name": "read_file", "args": {"path": "b.py"}})
            app._on_event("tool_result", {
                "id": "r2", "name": "read_file", "result": '{"total_lines": 2}'})
            await pilot.pause()
            self.assertEqual(len(list(app.query(ActivityGroup))), 1)
            app._in_replay = False

        self.run_app(scenario)

    def test_panel_window_follows_selection_beyond_eight_rows(self) -> None:
        async def scenario(app, pilot):
            for index in range(12):
                self._seed_agent(app, f"agent-{index:02d}", f"goal {index}")
            app.action_activity_tab("agents")
            await pilot.pause()
            items = app._activity_items_for("agents")
            target = items[10]
            app._activity_selected = target["id"]
            app._activity_signature = None
            app._refresh_activity_panel()
            await pilot.pause()
            panel = app.query_one("#activity-panel")
            visible = [row.render().plain for row in panel.row_widgets if row.display]
            self.assertTrue(any("goal 1" in label or target["label"].split("·")[0].strip() in label
                                for label in visible))
            self.assertIn(target["label"][:20], "\n".join(visible))
            self.assertIn("goal", app._selected_activity_item()["detail"])

        self.run_app(scenario)

    def test_changes_tab_activates_bar_until_viewed(self) -> None:
        async def scenario(app, pilot):
            hub = app.agent.activity_hub
            hub.publish("change.recorded", app.agent.lineage,
                        path="/x/mod.py", action="write", added=3, removed=1)
            app._activity_log_at = 0.0
            app._update_activity_bar()
            await pilot.pause()
            self.assertTrue(app.query_one("#activity-bar").display)
            self.assertGreaterEqual(app._activity_counts()["changes"], 1)
            app.action_activity_tab("changes")
            await pilot.pause()
            selected = app._selected_activity_item()
            self.assertIn("mod.py", selected["detail"])
            app.action_activity_close()
            app._activity_log_at = 0.0
            app._update_activity_bar()
            await pilot.pause()
            self.assertFalse(app.query_one("#activity-bar").display)

        self.run_app(scenario)

    def test_subagent_view_survives_event_buffer_trim(self) -> None:
        async def scenario(app, pilot):
            import time as _time

            record = self._seed_agent(app, goal="long running child")
            for index in range(1004):
                record.note_event({"kind": "model_activity", "text": str(index)})
            record.note_event({"kind": "final", "at": _time.monotonic(),
                               "text": "tail answer"})
            app.action_open_subagent(record.id)
            await pilot.pause()
            self.assertIn("tail answer", self._screen_text(app))
            record.note_event({"kind": "final", "at": _time.monotonic(),
                               "text": "later answer"})
            await asyncio.sleep(0.5)
            await pilot.pause()
            self.assertIn("later answer", self._screen_text(app))
            await pilot.press("escape")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, SubagentScreen)

        self.run_app(scenario)

    def test_finished_child_continuation_uses_real_callbacks_and_lineage(self) -> None:
        async def scenario(app, pilot):
            record = self._seed_agent(app, "finished-child", "initial task")
            record.status = "done"
            original_session = app.session
            app.action_open_subagent(record.id)
            await pilot.pause()
            self.assertIsInstance(app.screen, SubagentScreen)
            calls: list[tuple[tuple, dict]] = []

            def fake_run_one(*args, **kwargs):
                calls.append((args, kwargs))
                return {"ok": True, "status": "running", "session_id": record.id,
                        "background": True}

            with mock.patch.object(app.agent, "inject_note",
                                   wraps=app.agent.inject_note) as inject, \
                    mock.patch.object(app.agent.subagent_manager, "run_one",
                                      side_effect=fake_run_one):
                await pilot.press("e")
                await pilot.pause()
                field = app.screen.query_one("#modal-input")
                field.value = "continue this work"
                await pilot.press("enter")
                await pilot.pause()
                self.assertEqual(len(calls), 1)
                args, kwargs = calls[0]
                # A top-level child belongs to the live main-agent lineage, not
                # a fabricated root/parent tuple.
                self.assertEqual(args[0], app.agent.lineage)
                self.assertEqual(kwargs["session_id"], record.id)
                self.assertEqual(kwargs["agent_name"], record.agent_name)
                self.assertTrue(kwargs["background"])
                self.assertEqual(kwargs["parent_ask"], app._thread_ask)
                self.assertEqual(kwargs["parent_session"], original_session)
                self.assertTrue(callable(kwargs["parent_emit"]))
                # The injection callback stays bound to the launching session
                # even after the agent switches to another session tab.
                app.agent.session = Session.new(
                    app.config.session_dir, title="other tab")
                kwargs["parent_inject"]("child finished")
                inject.assert_called_once()
                self.assertEqual(
                    inject.call_args.kwargs.get("session_id"),
                    original_session.id)
            self.assertIn("continuing in background", "\n".join(app._history))
            # The modal closes so a later routed permission bar is reachable.
            self.assertNotIsInstance(app.screen, SubagentScreen)
            answers: list[str] = []
            worker = threading.Thread(target=lambda: answers.append(
                app._thread_ask("Permission: Write files\nTool: write_file\n\n{}",
                                ["a", "d"])))
            worker.start()
            for _ in range(100):
                await asyncio.sleep(0.01)
                if app._approval_event is not None:
                    break
            await pilot.pause()
            self.assertIsNotNone(app._approval_event)
            await pilot.press("a")
            await pilot.pause()
            worker.join(timeout=3)
            self.assertFalse(worker.is_alive())
            self.assertEqual(answers, ["a"])

        self.run_app(scenario)

    def test_nested_continuation_uses_actual_parent_record_lineage(self) -> None:
        async def scenario(app, pilot):
            parent = self._seed_agent(app, "agent-parent", "parent task")
            child = SubagentRecord(
                id="agent-child", parent_id=parent.id, root_id=parent.root_id,
                depth=2, goal="nested task", model=app.config.model,
                toolsets=["core"], status="done")
            app.agent.subagent_manager._records[child.id] = child
            app.action_open_subagent(child.id)
            await pilot.pause()
            captured: dict = {}

            def fake_run_one(lineage, *args, **kwargs):
                captured["lineage"] = lineage
                return {"ok": True, "status": "running", "session_id": child.id,
                        "background": True}

            with mock.patch.object(app.agent.subagent_manager, "run_one",
                                   side_effect=fake_run_one):
                await pilot.press("e")
                await pilot.pause()
                app.screen.query_one("#modal-input").value = "go deeper"
                await pilot.press("enter")
                await pilot.pause()
            lineage = captured["lineage"]
            self.assertEqual((lineage.agent_id, lineage.parent_id,
                              lineage.root_id, lineage.depth),
                             (parent.id, parent.parent_id, parent.root_id,
                              parent.depth))

        self.run_app(scenario)

    def test_foreign_child_cannot_steer_or_continue_from_viewer(self) -> None:
        async def scenario(app, pilot):
            foreign_root = "foreign-session"
            parent = SubagentRecord(
                id="foreign-parent", parent_id=foreign_root,
                root_id=foreign_root, depth=1, goal="other tab parent",
                model=app.config.model, toolsets=["core"], status="running")
            child = SubagentRecord(
                id="foreign-child", parent_id=parent.id,
                root_id=foreign_root, depth=2, goal="other tab child",
                model=app.config.model, toolsets=["core"], status="running")
            manager = app.agent.subagent_manager
            manager._records[parent.id] = parent
            manager._records[child.id] = child
            app.action_open_subagent(child.id)
            await pilot.pause()
            self.assertIsInstance(app.screen, SubagentScreen)
            # A foreign nested record must not inherit the manager parent as
            # its continuation lineage.
            self.assertIsNone(app.screen._parent_lineage(child))
            with mock.patch.object(manager, "steer", return_value=True) as steer, \
                    mock.patch.object(manager, "run_one") as run_one, \
                    mock.patch.object(app.agent, "inject_note") as inject:
                await pilot.press("e")
                await pilot.pause()
                self.assertIsInstance(app.screen, SubagentScreen)
                steer.assert_not_called()
                self.assertIn("another session", "\n".join(app._history))
                child.status = "done"
                await pilot.press("e")
                await pilot.pause()
                self.assertIsInstance(app.screen, SubagentScreen)
                run_one.assert_not_called()
                inject.assert_not_called()
                self.assertIsNone(app.screen._parent_lineage(child))

        self.run_app(scenario)

    def test_continuation_failure_reports_error_notice(self) -> None:
        async def scenario(app, pilot):
            record = self._seed_agent(app, "refused-child", "finished task")
            record.status = "done"
            app.action_open_subagent(record.id)
            await pilot.pause()
            with mock.patch.object(app.agent.subagent_manager, "run_one",
                                   return_value={"ok": False, "status": "failed",
                                                 "error": "continuation refused"}):
                await pilot.press("e")
                await pilot.pause()
                app.screen.query_one("#modal-input").value = "try again"
                await pilot.press("enter")
                await pilot.pause()
            self.assertIn("continuation refused", "\n".join(app._history))
            self.assertIn("continuation refused", self._screen_text(app))
            self.assertIsInstance(app.screen, SubagentScreen)

        self.run_app(scenario)

    def test_completed_child_replays_persisted_session_and_error(self) -> None:
        async def scenario(app, pilot):
            record = self._seed_agent(app, "persisted-child", "replayed goal")
            record.status = "done"
            session = Session.new(
                app.config.session_dir / "subagents", session_id=record.id,
                parent_id="root", root_id="root", agent="general", depth=1,
                kind="subagent", status="done")
            session.messages.append({"role": "user", "content": "replayed goal"})
            session.messages.append({"role": "assistant",
                                     "content": "replayed final answer"})
            session.save()
            app.action_open_subagent(record.id)
            await pilot.pause()
            screen_text = self._screen_text(app)
            self.assertIn("replayed final answer", screen_text)
            self.assertNotIn("main › root › root", screen_text)
            await pilot.press("escape")
            await pilot.pause()
            failed = self._seed_agent(app, "failed-child", "failing goal")
            failed.status = "failed"
            failed.error = "child exploded"
            app.action_open_subagent(failed.id)
            await pilot.pause()
            self.assertIn("child exploded", self._screen_text(app))

        self.run_app(scenario)

    def test_final_settles_without_leaving_duplicate_live_answer(self) -> None:
        async def scenario(app, pilot):
            record = self._seed_agent(app, "stream-child", "stream goal")
            record.note_event({"kind": "delta", "text": "partial draft"})
            record.note_event({"kind": "final", "text": "settled answer"})
            app.action_open_subagent(record.id)
            await pilot.pause()
            self.assertEqual(len(list(app.screen.query(AnswerBlock))), 1)
            self.assertIn("settled answer", self._screen_text(app))
            self.assertNotIn("partial draft", self._screen_text(app))

        self.run_app(scenario)

    def test_live_subagent_dock_click_opens_agents_panel(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            self._seed_agent(app, "dock-child", "live dock child")
            app._update_activity_bar()
            await pilot.pause()
            dock = app.query_one("#subagent-dock")
            self.assertTrue(dock.display)
            await pilot.click("#subagent-dock")
            await pilot.pause()
            self.assertTrue(app._activity_open)
            self.assertEqual(app._activity_tab, "agents")
            panel = app.query_one("#activity-panel")
            self.assertTrue(panel.display)
            self.assertIn("dock-child", str(app._activity_items))
            await pilot.press("escape")
            await pilot.pause()

        self.run_app(scenario)

    def test_agent_lineage_is_recorded_on_the_app_agent(self) -> None:
        async def scenario(app, pilot):
            lineage = app.agent.lineage
            self.assertEqual(lineage.depth, 0)
            child = lineage.child("child-1")
            self.assertEqual((child.parent_id, child.depth), (lineage.agent_id, 1))
            self.assertIsInstance(child, AgentLineage)

        self.run_app(scenario)


if __name__ == "__main__":
    unittest.main()
