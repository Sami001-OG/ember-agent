"""Synthetic offline tests for route-scoped, cost-aware effort evidence."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from my_agent import calibration
from my_agent.config import Config


class VerifiedEffortTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = Config(workdir=self.root,
                             session_dir=self.root / ".sessions")
        self.path = self.root / "effort_calibration.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def add(self, effort: str, runs: int, successes: int, cost: float | None,
            *, task_class: str = "code:small", route: str = "route-a",
            verified: bool = True, cost_source: str = "reported",
            failure_cost: float | None = None) -> None:
        for index in range(runs):
            ok = index < successes
            run_cost = cost if ok else (
                cost if failure_cost is None else failure_cost)
            calibration.record(
                self.path, task_class, effort, ok, 100, run_cost,
                route=route, verified=verified, cost_source=cost_source)

    def test_legacy_api_and_scoped_route_storage(self) -> None:
        calibration.record(self.path, "code", "low", True, 100, 0.001)
        calibration.record(self.path, "code", "low", True, 100, 0.001)
        self.assertEqual(calibration.suggest(self.path, "code", "high"), "low")
        data = calibration.load(self.path)
        self.assertEqual(data["code"]["low"]["runs"], 2)
        self.assertNotIn("routes", data["code"]["low"])

        self.add("low", 5, 5, 0.008, task_class="code:small",
                 route="provider/model-a")
        stored = calibration.load(self.path)
        routes = stored["code:small"]["low"]["routes"]
        expected_hash = hashlib.sha256(b"provider/model-a").hexdigest()
        self.assertIn(expected_hash, routes)
        self.assertNotIn("provider/model-a", routes)
        entry = routes[expected_hash]
        self.assertEqual(entry["verified_runs"], 5)
        self.assertEqual(entry["verified_successes"], 5)
        self.assertEqual(entry["cost_total"], 0.04)
        self.assertEqual(stored["code:small"]["low"]["runs"], 5)

    def test_downgrade_requires_evidence_and_ten_percent_saving(self) -> None:
        args = dict(route="route-a", supported={"low", "medium"})
        self.add("medium", 5, 5, 0.010)
        self.add("low", 4, 4, 0.001)
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:small", "medium", **args), "medium")
        self.add("low", 1, 1, 0.001)
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:small", "medium", **args), "low")

        # 10% less exactly: 0.009 vs 0.010 per success qualifies.
        self.add("medium", 5, 5, 0.010, task_class="code:exact")
        self.add("low", 5, 5, 0.009, task_class="code:exact")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:exact", "medium", **args), "low")

        # A 5% saving is not meaningful enough.
        self.add("medium", 5, 5, 0.010, task_class="code:other")
        self.add("low", 5, 5, 0.0095, task_class="code:other")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:other", "medium", **args), "medium")

    def test_requires_five_verified_and_separates_unverified(self) -> None:
        self.add("medium", 5, 5, 0.010)
        self.add("low", 5, 5, 0.001, verified=False)
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:small", "medium", route="route-a",
            supported={"low", "medium"}), "medium")
        data = calibration.load(self.path)
        entry = data["code:small"]["low"]["routes"][
            hashlib.sha256(b"route-a").hexdigest()]
        self.assertEqual(entry["verified_runs"], 0)
        self.assertEqual(entry["unverified_runs"], 5)
        self.assertEqual(entry["unverified_successes"], 5)

    def test_unknown_and_free_costs_never_count_as_free_evidence(self) -> None:
        self.add("medium", 5, 5, 0.010)
        self.add("low", 4, 4, 0.001)
        calibration.record(self.path, "code:small", "low", True, 100, None,
                           route="route-a", cost_source="reported")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:small", "medium", route="route-a",
            supported={"low", "medium"}), "medium")
        entry = calibration.load(self.path)["code:small"]["low"]["routes"][
            hashlib.sha256(b"route-a").hexdigest()]
        self.assertEqual(entry["cost_unknown_runs"], 1)
        self.assertEqual(entry["cost_total"], 0.004)
        rows = calibration.report(self.config)["rows"]
        low_row = next(row for row in rows if row["effort"] == "low")
        self.assertIsNone(low_row["mean_cost"])
        self.assertEqual(low_row["verified_runs"], 5)

        # All-zero/free evidence is not positive cost evidence.
        self.add("medium", 5, 5, 0.010, task_class="code:free")
        self.add("low", 5, 5, 0.0, task_class="code:free")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:free", "medium", route="route-a",
            supported={"low", "medium"}), "medium")

    def test_incomplete_and_mixed_sources_keep_fallback(self) -> None:
        self.add("medium", 5, 5, 0.010)
        for index in range(5):
            source = "reported" if index < 2 else "estimated"
            calibration.record(self.path, "code:small", "low", True, 100,
                               0.001, route="route-a", cost_source=source)
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:small", "medium", route="route-a",
            supported={"low", "medium"}), "medium")

        self.add("low", 5, 5, 0.001, task_class="code:diff")
        self.add("medium", 5, 5, 0.010, task_class="code:diff",
                 cost_source="estimated")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:diff", "medium", route="route-a",
            supported={"low", "medium"}), "medium")

        # Mixed-source sentinel is never comparable price evidence.
        self.add("low", 5, 5, 0.001, task_class="code:mixed")
        self.add("medium", 5, 5, 0.010, task_class="code:mixed",
                 cost_source="mixed")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:mixed", "medium", route="route-a",
            supported={"low", "medium"}), "medium")

        self.add("low", 4, 4, 0.001, task_class="code:short")
        self.add("medium", 4, 4, 0.010, task_class="code:short")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:short", "medium", route="route-a",
            supported={"low", "medium"}), "medium")

    def test_quality_floor_and_perfect_downgrade(self) -> None:
        self.add("medium", 5, 5, 0.010)
        self.add("low", 5, 3, 0.001)
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:small", "medium", route="route-a",
            supported={"low", "medium"}), "medium")

        # 90% quality is acceptable in general, but a downgrade requires perfect.
        self.add("medium", 10, 10, 0.010, task_class="code:perfect")
        self.add("low", 10, 9, 0.001, task_class="code:perfect")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:perfect", "medium", route="route-a",
            supported={"low", "medium"}), "medium")

        # Candidate must not reduce quality below the fallback.
        self.add("medium", 5, 4, 0.010, task_class="code:worse")
        self.add("low", 5, 5, 0.001, task_class="code:worse")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:worse", "medium", route="route-a",
            supported={"low", "medium"}), "low")

    def test_cost_per_success_includes_failed_run_cost(self) -> None:
        # Each successful medium run cost .10 and the failed run cost .10:
        # .50 / 4 successes = .125 per success. Low .10 per success is 20%
        # cheaper only when failure cost is included.
        self.add("medium", 5, 4, 0.10, task_class="code:failcost")
        self.add("low", 5, 5, 0.10, task_class="code:failcost")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:failcost", "medium", route="route-a",
            supported={"low", "medium"}), "low")

    def test_high_none_supported_and_unscoped_are_never_rewritten(self) -> None:
        self.add("high", 5, 5, 0.010, task_class="code:high")
        self.add("medium", 5, 5, 0.010, task_class="code:high")
        self.add("low", 5, 5, 0.001, task_class="code:high")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:high", "high", route="route-a",
            supported={"low", "medium", "high"}), "high")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:high", "none", route="route-a",
            supported={"none", "low", "medium"}), "none")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:high", "medium", route="route-a",
            supported={"medium"}), "medium")

        # Old/unscoped records are never extrapolated to a route.
        calibration.record(self.path, "code:old", "medium", True, 100, 0.01)
        calibration.record(self.path, "code:old", "low", True, 100, 0.001)
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:old", "medium", route="route-a",
            supported={"low", "medium"}), "medium")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:old", "medium", route="",
            supported={"low", "medium"}), "medium")

    def test_malformed_entries_are_tolerated(self) -> None:
        route_hash = hashlib.sha256(b"route-a").hexdigest()
        self.path.write_text(json.dumps({
            "code:small": {
                "low": {
                    "runs": "bad", "successes": None, "tokens": -5,
                    "cost": "NaN", "routes": {route_hash: {
                        "verified_runs": "many", "verified_successes": 3,
                        "cost_total": float("inf"), "cost_source": 7,
                    }},
                },
                "medium": "not-a-dict",
            },
            "broken": 12,
        }), encoding="utf-8")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:small", "medium", route="route-a",
            supported={"low", "medium"}), "medium")
        self.assertEqual(calibration.suggest_verified(
            self.path, "broken", "low", route="route-a",
            supported={"low", "medium"}), "low")
        rows = calibration.report(self.config)["rows"]
        self.assertEqual(rows[0]["effort"], "low")
        calibration.record(self.path, "code:small", "low", True, 10, 0.01,
                           route="route-a", cost_source="reported")
        self.assertIsInstance(calibration.load(self.path), dict)

        # Legacy slots that predate verified_runs do not claim verified runs.
        from types import SimpleNamespace
        legacy_root = self.root / "legacy"
        legacy_root.mkdir()
        (legacy_root / "effort_calibration.json").write_text(json.dumps({
            "code:old": {"low": {"runs": 3, "successes": 3, "tokens": 30,
                                 "cost": 0.03}},
        }), encoding="utf-8")
        old_config = SimpleNamespace(state_dir=str(legacy_root))
        row = next(item for item in calibration.report(old_config)["rows"]
                   if item["class"] == "code:old")
        self.assertEqual(row["verified_runs"], 0)
        self.assertEqual(row["mean_cost"], 0.01)

    def test_route_storage_is_bounded(self) -> None:
        for index in range(calibration.MAX_ROUTES_PER_SLOT + 12):
            calibration.record(
                self.path, "code:bounded", "low", True, 10, 0.01,
                route=f"route-{index}", cost_source="reported")
        stored = calibration.load(self.path)
        routes = stored["code:bounded"]["low"]["routes"]
        self.assertEqual(len(routes), calibration.MAX_ROUTES_PER_SLOT)
        self.assertEqual(stored["code:bounded"]["low"]["runs"],
                         calibration.MAX_ROUTES_PER_SLOT + 12)

    def test_concurrent_records_do_not_lose_updates(self) -> None:
        def worker(index: int) -> None:
            calibration.record(
                self.path, "code:parallel", "low", True, 10, 0.01,
                route="route-a", cost_source="reported")

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(32)))
        stored = calibration.load(self.path)
        slot = stored["code:parallel"]["low"]
        self.assertEqual(slot["runs"], 32)
        self.assertEqual(slot["verified_runs"], 32)
        route = slot["routes"][hashlib.sha256(b"route-a").hexdigest()]
        self.assertEqual(route["verified_runs"], 32)
        self.assertAlmostEqual(route["cost_total"], 0.32, places=6)

    def test_overflow_huge_values_and_malformed_route_counters(self) -> None:
        huge = 10 ** 400
        self.path.write_text(json.dumps({
            "code:overflow": {
                "low": {"runs": float("inf"), "successes": huge,
                        "tokens": huge, "cost": float("inf")},
                "medium": {"runs": huge, "successes": huge, "tokens": 1,
                           "cost": huge},
            },
        }), encoding="utf-8")
        self.assertEqual(calibration.suggest(
            self.path, "code:overflow", "high"), "high")
        rows = calibration.report(self.config)["rows"]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["mean_cost"] is None for row in rows))
        calibration.record(self.path, "code:overflow", "low", True,
                           huge, huge, route="route-a",
                           cost_source="reported")
        calibration.record(self.path, "code:overflow", "low", True,
                           1, float("nan"), route="route-a",
                           cost_source="reported")
        entry = calibration.load(self.path)["code:overflow"]["low"]["routes"][
            hashlib.sha256(b"route-a").hexdigest()]
        self.assertEqual(entry["verified_runs"], 2)
        self.assertEqual(entry["cost_known_runs"], 0)
        self.assertEqual(entry["cost_unknown_runs"], 2)

        # Malformed stored routing counters are rejected, not coerced/truncated.
        for bad in (True, 5.0, "5"):
            task_class = f"code:bad-{type(bad).__name__}-{bad!r}"
            self.add("medium", 5, 5, 0.010, task_class=task_class)
            self.add("low", 4, 4, 0.001, task_class=task_class)
            stored = calibration.load(self.path)
            key = hashlib.sha256(b"route-a").hexdigest()
            stored[task_class]["low"]["routes"][key]["verified_runs"] = bad
            self.path.write_text(json.dumps(stored), encoding="utf-8")
            self.assertEqual(calibration.suggest_verified(
                self.path, task_class, "medium", route="route-a",
                supported={"low", "medium"}), "medium")
            calibration.record(self.path, task_class, "low", True, 100,
                               0.001, route="route-a",
                               cost_source="reported")
            self.assertEqual(calibration.suggest_verified(
                self.path, task_class, "medium", route="route-a",
                supported={"low", "medium"}), "medium")

    def test_reported_and_estimated_source_whitelist(self) -> None:
        self.add("medium", 5, 5, 0.010, task_class="code:source",
                 cost_source="reported")
        self.add("low", 5, 5, 0.001, task_class="code:source",
                 cost_source="api")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:source", "medium", route="route-a",
            supported={"low", "medium"}), "medium")
        self.add("medium", 5, 5, 0.010, task_class="code:estimated",
                 cost_source="estimated")
        self.add("low", 5, 5, 0.001, task_class="code:estimated",
                 cost_source="estimated")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:estimated", "medium", route="route-a",
            supported={"low", "medium"}), "low")

    def test_mean_cost_missing_invalid_zero_and_after_next_record(self) -> None:
        self.path.write_text(json.dumps({
            "code:missing": {"low": {"runs": 2, "successes": 2,
                                     "tokens": 20, "verified_runs": 2}},
            "code:invalid": {"low": {"runs": 2, "successes": 2,
                                     "tokens": 20, "cost": "oops",
                                     "verified_runs": 2}},
            "code:boolcost": {"low": {"runs": 2, "successes": 2,
                                      "tokens": 20, "cost": True,
                                      "verified_runs": 2}},
            "code:zero": {"low": {"runs": 2, "successes": 2,
                                  "tokens": 20, "cost": 0.0,
                                  "verified_runs": 2}},
        }), encoding="utf-8")
        rows = {(row["class"], row["effort"]): row
                for row in calibration.report(self.config)["rows"]}
        self.assertIsNone(rows[("code:missing", "low")]["mean_cost"])
        self.assertIsNone(rows[("code:invalid", "low")]["mean_cost"])
        self.assertIsNone(rows[("code:boolcost", "low")]["mean_cost"])
        self.assertEqual(rows[("code:zero", "low")]["mean_cost"], 0.0)

        calibration.record(self.path, "code:missing", "low", True, 10, 0.01)
        stored = calibration.load(self.path)
        self.assertEqual(
            stored["code:missing"]["low"]["cost_unknown_runs"], 2)
        rows = {(row["class"], row["effort"]): row
                for row in calibration.report(self.config)["rows"]}
        self.assertIsNone(rows[("code:missing", "low")]["mean_cost"])

        # Repeated unknown-cost records count each missing run once.
        calibration.record(self.path, "code:missing", "low", True, 10, None)
        calibration.record(self.path, "code:missing", "low", True, 10, None)
        stored = calibration.load(self.path)
        self.assertEqual(
            stored["code:missing"]["low"]["cost_unknown_runs"], 4)

        calibration.record(self.path, "code:truezero", "low", True, 10, 0.0)
        rows = {(row["class"], row["effort"]): row
                for row in calibration.report(self.config)["rows"]}
        self.assertEqual(rows[("code:truezero", "low")]["mean_cost"], 0.0)

    def test_missing_route_metadata_is_rejected(self) -> None:
        self.add("medium", 5, 5, 0.010, task_class="code:meta")
        self.add("low", 5, 5, 0.001, task_class="code:meta")
        key = hashlib.sha256(b"route-a").hexdigest()
        for field in ("cost_source_mixed", "cost_unknown_runs", "cost_source"):
            stored = calibration.load(self.path)
            stored["code:meta"]["low"]["routes"][key].pop(field)
            self.path.write_text(json.dumps(stored), encoding="utf-8")
            self.assertEqual(calibration.suggest_verified(
                self.path, "code:meta", "medium", route="route-a",
                supported={"low", "medium"}), "medium")
            # Restore the valid entry for the next field check.
            stored["code:meta"]["low"]["routes"][key] = {
                **dict.fromkeys(calibration._ROUTE_COUNTERS, 0),
                "verified_runs": 5, "verified_successes": 5,
                "cost_known_runs": 5, "cost_positive_runs": 5,
                "cost_total": 0.005, "cost_source": "reported",
                "cost_source_mixed": False, "last_seen": 0.0,
            }
            self.path.write_text(json.dumps(stored), encoding="utf-8")

    def test_tiny_rate_precision_at_ten_percent_threshold(self) -> None:
        # Actual saving is 9.375% (<10%); rounding each update to 8 decimals
        # would have made it look like exactly 10%.
        self.add("medium", 5, 5, 9.6e-9, task_class="code:tiny")
        self.add("low", 5, 5, 8.7e-9, task_class="code:tiny")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:tiny", "medium", route="route-a",
            supported={"low", "medium"}), "medium")
        entry = calibration.load(self.path)["code:tiny"]["low"]["routes"][
            hashlib.sha256(b"route-a").hexdigest()]
        self.assertAlmostEqual(entry["cost_total"], 5 * 8.7e-9, places=16)
        slot = calibration.load(self.path)["code:tiny"]["low"]
        self.assertAlmostEqual(slot["cost"], 5 * 8.7e-9, places=16)

        self.add("medium", 5, 5, 1e-8, task_class="code:tinyexact")
        self.add("low", 5, 5, 9e-9, task_class="code:tinyexact")
        self.assertEqual(calibration.suggest_verified(
            self.path, "code:tinyexact", "medium", route="route-a",
            supported={"low", "medium"}), "low")

    def test_record_oserror_is_best_effort(self) -> None:
        blocked = self.root / "blocked"
        blocked.write_text("not a directory", encoding="utf-8")
        calibration.record(blocked / "effort_calibration.json",
                           "code", "low", True, 10, 0.01)
        locked_root = self.root / "locked"
        locked_root.mkdir()
        path = locked_root / "effort_calibration.json"
        path.with_suffix(".lock").mkdir()
        calibration.record(path, "code", "low", True, 10, 0.01)


if __name__ == "__main__":
    unittest.main()
