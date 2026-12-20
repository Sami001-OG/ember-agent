"""Effort evidence rendered by the picker note and /effort stats table."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from my_agent.config import Config
from my_agent.tui import AgentApp
from my_agent.ui.commands_extra import cmd_effort


class _EffortBar:
    def __init__(self) -> None:
        self.levels: list[str] = []
        self.current = ""
        self.note = ""
        self.shown = False
        self.focused = False

    def set_levels(self, levels, current, note=""):
        self.levels = list(levels)
        self.current = current
        self.note = note

    def show_bar(self) -> None:
        self.shown = True

    def focus(self) -> None:
        self.focused = True


class EffortEvidenceUITests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            permissions_file=self.root / "permissions.json",
            goals_file=self.root / "goals.json")
        self.config.model = "acme/widget"
        self.config.reasoning_effort = ""
        self.config.reasoning_effort_auto = True
        self.config.reasoning_effort_adaptive = True

    def _show_effort(self, rows, objective="implement a parser"):
        bar = _EffortBar()
        app = SimpleNamespace(
            config=self.config,
            agent=SimpleNamespace(task_state={"objective": objective}),
            query_one=lambda selector, widget=None: bar,
            _refresh=lambda: None,
        )
        with mock.patch("my_agent.tui.levels_for",
                        return_value={"low", "high"}), \
                mock.patch("my_agent.calibration.report",
                           return_value={"rows": rows}):
            AgentApp._show_effort(app)
        return bar

    def _stats(self, rows):
        app = mock.Mock()
        app.config = self.config
        with mock.patch("my_agent.calibration.report",
                        return_value={"rows": rows}):
            cmd_effort(app, "stats")
        return app

    def test_picker_note_counts_only_verified_runs_in_scope(self) -> None:
        bar = self._show_effort([
            {"class": "code:small", "effort": "low", "runs": 9,
             "verified_runs": 2},
            {"class": "code:small", "effort": "medium", "runs": 4,
             "verified_runs": 1},
            {"class": "code:large", "effort": "low", "runs": 8,
             "verified_runs": 7},
        ])
        self.assertEqual(bar.note, "3 verified runs")
        self.assertTrue(bar.shown)
        self.assertTrue(bar.focused)

    def test_picker_singular_and_legacy_unverified_rows(self) -> None:
        bar = self._show_effort([
            {"class": "code:small", "effort": "low", "runs": 5,
             "verified_runs": 1},
        ])
        self.assertEqual(bar.note, "1 verified run")
        # Old rows predate verified_runs: do not present all runs as verified.
        bar = self._show_effort([
            {"class": "code:small", "effort": "low", "runs": 11},
        ])
        self.assertEqual(bar.note, "0 verified runs")
        self.assertNotIn("11", bar.note)

    def test_stats_show_verified_vs_all_and_unknown_cost(self) -> None:
        app = self._stats([
            {"class": "code:small", "effort": "low", "runs": 5,
             "verified_runs": 3, "success_rate": 0.6,
             "mean_tokens": 120, "mean_cost": 0.0},
            {"class": "code:small", "effort": "high", "runs": 4,
             "verified_runs": 2, "success_rate": 0.5,
             "mean_tokens": 80, "mean_cost": None},
            {"class": "code:large", "effort": "medium", "runs": 2,
             "success_rate": 1.0, "mean_tokens": 40,
             "mean_cost": 0.002},
        ])
        headers = app._add_table.call_args.args[0]
        rows = app._add_table.call_args.args[1]
        self.assertEqual(
            headers,
            ["class", "effort", "verified/all", "success", "tokens", "cost"])
        self.assertEqual(rows, [
            ("code:small", "low", "3/5", "60%", 120, "$0.000000"),
            ("code:small", "high", "2/4", "50%", 80, "—"),
            ("code:large", "medium", "0/2", "100%", 40, "$0.002000"),
        ])
        self.assertNotEqual(rows[0][-1], rows[1][-1])
        self.assertNotIn("$", rows[1][-1])


if __name__ == "__main__":
    unittest.main()
