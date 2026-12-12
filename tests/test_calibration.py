"""Calibration and variance logic tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from my_agent import calibration, variance
from my_agent.config import Config


class CalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = Config(workdir=self.root,
                             session_dir=self.root / ".sessions")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_task_classes(self) -> None:
        self.assertEqual(calibration.classify("implement a parser"), "code")
        self.assertEqual(calibration.classify("compare these two designs"), "analysis")
        self.assertEqual(calibration.classify("deploy the service"), "ops")
        self.assertEqual(calibration.classify("what is 2+2?"), "qa")
        self.assertEqual(calibration.scope("implement x"), "code:small")
        self.assertEqual(calibration.scope("implement " + "x" * 500),
                         "code:large")

    def test_suggest_requires_evidence(self) -> None:
        path = calibration.store_path(self.config)
        self.assertEqual(calibration.suggest(path, "code", "high"), "high")
        calibration.record(path, "code", "low", True, 100, 0.001)
        self.assertEqual(calibration.suggest(path, "code", "high"), "high")
        calibration.record(path, "code", "low", True, 100, 0.001)
        self.assertEqual(calibration.suggest(path, "code", "high"), "low")

    def test_failures_disqualify_a_cheap_level(self) -> None:
        path = calibration.store_path(self.config)
        for _ in range(2):
            calibration.record(path, "code", "low", False)
        for _ in range(2):
            calibration.record(path, "code", "medium", True)
        self.assertEqual(calibration.suggest(path, "code", "low"), "medium")

    def test_suggest_does_not_skip_more_than_one_rung_up(self) -> None:
        path = calibration.store_path(self.config)
        for _ in range(2):
            calibration.record(path, "code", "max", True)
        # The heuristic said low; do not jump straight to max without evidence
        # at adjacent levels.
        self.assertEqual(calibration.suggest(path, "code", "low"), "low")

    def test_report_lists_observed_rows(self) -> None:
        path = calibration.store_path(self.config)
        calibration.record(path, "code", "medium", True, 120, 0.002)
        rows = calibration.report(self.config)["rows"]
        self.assertEqual(rows[0]["class"], "code")
        self.assertEqual(rows[0]["success_rate"], 1.0)
        self.assertEqual(rows[0]["mean_tokens"], 120)


class VarianceTests(unittest.TestCase):
    def test_stdev_and_alerts(self) -> None:
        rows = [{"model": "m", "prompt_tokens": 100, "cost": 0.001},
                {"model": "m", "prompt_tokens": 105, "cost": 0.001},
                {"model": "m", "prompt_tokens": 98, "cost": 0.001},
                {"model": "m", "prompt_tokens": 900, "cost": 0.09,
                 "session": "outlier"}]
        report = variance.report(rows, sigma=1.0)
        stats = report["models"]["m"]["prompt_tokens"]
        self.assertEqual(stats["n"], 4)
        self.assertGreater(stats["stdev"], 0)
        self.assertTrue(any(alert["session"] == "outlier"
                            for alert in report["alerts"]))

    def test_empty_rows(self) -> None:
        self.assertEqual(variance.summarize([], "cost")["n"], 0)
        self.assertEqual(variance.report([])["alerts"], [])


if __name__ == "__main__":
    unittest.main()
