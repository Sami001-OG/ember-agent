"""Aggregate-only trace economics tests using synthetic local traces."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from my_agent.trajectory import TraceRecorder, analyze


class TrajectoryEconomicsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_rows(self, name: str, rows: list[dict]) -> Path:
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows),
                        encoding="utf-8")
        return path

    def test_tool_result_characters_by_tool_and_total(self) -> None:
        recorder = TraceRecorder(self.root, "tool-chars")
        recorder.tool(1, "read_file", {"path": "a.py"}, "1234567890", 0.1, True)
        recorder.tool(1, "write_file", {"path": "a.py", "content": "x"}, "y" * 20,
                      0.1, True)
        recorder.tool(2, "read_file", {"path": "a.py"}, "12345", 0.1, True)
        report = analyze(recorder.path)
        self.assertEqual(report["tool_result_chars"], 35)
        self.assertEqual(report["tool_result_chars_by_tool"],
                         {"write_file": 20, "read_file": 15})

    def test_tool_result_characters_are_bounded(self) -> None:
        recorder = TraceRecorder(self.root, "bounded-tools")
        for index in range(15):
            recorder.tool(1, f"tool_{index:02d}", {"i": index},
                          "x" * (index + 1), 0.1, True)
        report = analyze(recorder.path)
        by_tool = report["tool_result_chars_by_tool"]
        self.assertEqual(len(by_tool), 12)
        self.assertNotIn("tool_00", by_tool)
        self.assertNotIn("tool_01", by_tool)
        self.assertNotIn("tool_02", by_tool)
        self.assertIn("tool_14", by_tool)
        self.assertEqual(by_tool["tool_14"], 15)
        self.assertEqual(report["tool_result_chars"], sum(range(1, 16)))

    def test_incomplete_tool_measurements_are_not_reported_as_zero(self) -> None:
        path = self._write_rows("incomplete-tools.jsonl", [
            {"type": "tool", "step": 1, "name": "read_file",
             "args": {"path": "a.py"}, "args_digest": "d1", "ok": True,
             "result_chars": 12},
            {"type": "tool", "step": 2, "name": "read_file",
             "args": {"path": "b.py"}, "args_digest": "d2", "ok": True},
            {"type": "tool", "step": 3, "name": "verify",
             "args": {}, "args_digest": "d3", "ok": True, "result_chars": 0},
        ])
        report = analyze(path)
        self.assertIsNone(report["tool_result_chars"])
        self.assertEqual(report["tool_result_chars_by_tool"],
                         {"verify": 0, "read_file": None})
        self.assertEqual(report["repeated_call_candidates"], 0)

    def test_same_and_different_long_arguments_use_keyed_full_digest(self) -> None:
        shared = "x" * 250
        recorder = TraceRecorder(self.root, "long-args")
        recorder.tool(1, "write_file",
                      {"path": "a.txt", "content": shared + "VARIANT_ONE"},
                      "ok", 0.1, True)
        recorder.tool(2, "write_file",
                      {"path": "a.txt", "content": shared + "VARIANT_TWO"},
                      "ok", 0.1, True)
        recorder.tool(3, "write_file",
                      {"path": "a.txt", "content": shared + "VARIANT_ONE"},
                      "ok", 0.1, True)
        text = recorder.path.read_text(encoding="utf-8")
        self.assertNotIn("VARIANT_ONE", text)
        self.assertNotIn("VARIANT_TWO", text)
        rows = [json.loads(line) for line in text.splitlines()]
        digests = [row["args_digest"] for row in rows]
        self.assertEqual(digests[0], digests[2])
        self.assertNotEqual(digests[0], digests[1])
        report = analyze(recorder.path)
        # The first and third calls are equivalent; the second is different
        # even though _brief truncates all three to the same first 200 chars.
        # Legacy repeated_calls keeps its brief-based cross-turn behavior.
        self.assertEqual(report["repeated_calls"], 2)
        self.assertEqual(report["repeated_call_candidates"], 1)

        other = TraceRecorder(self.root, "other-trace")
        other.tool(1, "write_file",
                   {"path": "a.txt", "content": shared + "VARIANT_ONE"},
                   "ok", 0.1, True)
        other_row = json.loads(
            other.path.read_text(encoding="utf-8").splitlines()[0])
        self.assertNotEqual(digests[0], other_row["args_digest"])
        self.assertNotEqual(rows[0]["digest_scope"], other_row["digest_scope"])

    def test_disabled_recorder_preserves_counters_without_digest_work(self) -> None:
        with mock.patch("my_agent.trajectory.secrets.token_bytes",
                        side_effect=AssertionError("generated key")), \
                mock.patch("my_agent.trajectory.secrets.token_hex",
                           side_effect=AssertionError("generated scope")), \
                mock.patch("my_agent.trajectory._canonical_args",
                           side_effect=AssertionError("serialized args")), \
                mock.patch("my_agent.trajectory._brief",
                           side_effect=AssertionError("serialized args")):
            recorder = TraceRecorder(self.root, "quiet", enabled=False)
            recorder.model(1, 10, {"prompt_tokens": 10}, 0.1)
            recorder.tool(1, "read_file", {"path": "a.py"}, "ok", 0.1, True)
            recorder.tool(2, "read_file", {"path": "a.py"}, "fail", 0.1, False)
        self.assertEqual(recorder.model_calls, 1)
        self.assertEqual(recorder.tool_calls, 2)
        self.assertEqual(recorder.errors, 1)
        self.assertIsNone(recorder._args_key)
        self.assertEqual(recorder._digest_scope, "")
        self.assertFalse(recorder.path.exists())

    def test_cross_turn_recorders_scope_candidates_but_keep_legacy_repeats(self) -> None:
        first = TraceRecorder(self.root, "cross-turn")
        first.tool(1, "read_file", {"path": "a.py"}, "ok", 0.1, True)
        first.tool(2, "read_file", {"path": "a.py"}, "ok", 0.1, True)
        second = TraceRecorder(self.root, "cross-turn")
        second.tool(1, "read_file", {"path": "a.py"}, "ok", 0.1, True)
        rows = [json.loads(line) for line in
                first.path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["digest_scope"], rows[1]["digest_scope"])
        self.assertNotEqual(rows[0]["digest_scope"], rows[2]["digest_scope"])
        self.assertEqual(rows[0]["args_digest"], rows[1]["args_digest"])
        self.assertNotEqual(rows[0]["args_digest"], rows[2]["args_digest"])
        report = analyze(first.path)
        # Two equivalent calls in the first turn, one in the next turn.
        self.assertEqual(report["repeated_call_candidates"], 1)
        # Legacy brief-based repeated_calls still counts across turns.
        self.assertEqual(report["repeated_calls"], 2)

        scoped = self._write_rows("same-digest-scopes.jsonl", [
            {"type": "tool", "step": 1, "name": "read_file",
             "args": {"path": "a.py"}, "args_digest": "same",
             "digest_scope": "turn-a", "ok": True, "result_chars": 2},
            {"type": "tool", "step": 1, "name": "read_file",
             "args": {"path": "a.py"}, "args_digest": "same",
             "digest_scope": "turn-b", "ok": True, "result_chars": 2},
        ])
        scoped_report = analyze(scoped)
        self.assertEqual(scoped_report["repeated_call_candidates"], 0)
        self.assertEqual(scoped_report["repeated_calls"], 1)

    def test_repeated_arguments_are_candidates_not_assumed_avoidable(self) -> None:
        recorder = TraceRecorder(self.root, "repeats")
        for step in (1, 2, 3):
            recorder.tool(step, "read_file", {"path": "a.py"}, "ok", 0.1, True)
        report = analyze(recorder.path)
        self.assertEqual(report["repeated_calls"], 2)
        self.assertEqual(report["repeated_call_candidates"], 2)
        # No avoidance or savings estimate is exposed.
        self.assertNotIn("avoidable", json.dumps(report))
        self.assertNotIn("savings", json.dumps(report))

    def test_legacy_or_partial_tool_equivalence_is_unknown(self) -> None:
        legacy = self._write_rows("legacy.jsonl", [
            {"type": "tool", "step": 1, "name": "read_file",
             "args": {"path": "a.py"}, "ok": True, "result_chars": 2},
            {"type": "tool", "step": 2, "name": "read_file",
             "args": {"path": "a.py"}, "ok": True, "result_chars": 2},
        ])
        legacy_report = analyze(legacy)
        self.assertIsNone(legacy_report["repeated_call_candidates"])
        self.assertEqual(legacy_report["repeated_calls"], 1)

        mixed = self._write_rows("mixed.jsonl", [
            {"type": "tool", "step": 1, "name": "read_file",
             "args": {"path": "a.py"}, "args_digest": "abc", "ok": True,
             "result_chars": 2},
            {"type": "tool", "step": 2, "name": "read_file",
             "args": {"path": "a.py"}, "ok": True, "result_chars": 2},
        ])
        self.assertIsNone(analyze(mixed)["repeated_call_candidates"])

    def test_uncached_input_by_phase_without_reasoning_double_count(self) -> None:
        recorder = TraceRecorder(self.root, "tokens")
        recorder.model(1, 100, {"prompt_tokens": 100, "cached_tokens": 40,
                                "completion_tokens": 30, "reasoning_tokens": 20},
                       0.1)
        recorder.model(2, 200, {"prompt_tokens": 200, "cached_tokens": 150,
                                "completion_tokens": 10, "reasoning_tokens": 4},
                       0.1, retries=2)
        recorder.model(0, 20, {"prompt_tokens": 20, "cached_tokens": 0,
                               "completion_tokens": 5, "reasoning_tokens": 1},
                       0.1, phase="session_title")
        recorder.tool(1, "verify", {}, "ok", 0.1, True)
        report = analyze(recorder.path)
        usage = report["usage"]
        self.assertEqual(usage["prompt_tokens"], 320)
        self.assertEqual(usage["cached_tokens"], 190)
        self.assertEqual(usage["uncached_input_tokens"], 130)
        self.assertEqual(usage["completion_tokens"], 45)
        self.assertEqual(usage["reasoning_tokens"], 25)
        # Reasoning is within completion, not another output total.
        self.assertEqual(usage["total_tokens"], 365)
        self.assertEqual(report["phases"]["work"]["usage"]["uncached_input_tokens"],
                         110)
        self.assertEqual(
            report["phases"]["session_title"]["usage"]["uncached_input_tokens"],
            20)
        self.assertNotIn("economics", report)
        self.assertEqual(report["cache_groups"]["first_work"]["uncached_input_tokens"],
                         60)
        self.assertEqual(report["cache_groups"]["later_work"]["uncached_input_tokens"],
                         50)
        self.assertEqual(
            report["cache_groups"]["maintenance"]["uncached_input_tokens"], 20)
        # A normal retry count does not multiply the recorded call usage.
        self.assertEqual(report["retries"], 2)

    def test_unknown_and_partial_usage_do_not_claim_zero(self) -> None:
        missing_cache = _write_rows_path(self.root, "missing-cache.jsonl", [
            {"type": "model", "step": 1, "duration": 0.1,
             "usage": {"prompt_tokens": 100, "completion_tokens": 10}},
        ])
        report = analyze(missing_cache)
        self.assertIsNone(report["usage"]["cached_tokens"])
        self.assertIsNone(report["usage"]["uncached_input_tokens"])
        self.assertIsNone(report["phases"]["work"]["usage"]["uncached_input_tokens"])
        self.assertEqual(report["usage"]["total_tokens"], 110)

        partial = _write_rows_path(self.root, "partial.jsonl", [
            {"type": "model", "step": 1, "duration": 0.1,
             "usage": {"prompt_tokens": 100}},
        ])
        partial_report = analyze(partial)
        self.assertIsNone(partial_report["usage"]["uncached_input_tokens"])
        self.assertIsNone(partial_report["usage"]["total_tokens"])

        invalid_cache = _write_rows_path(self.root, "invalid-cache.jsonl", [
            {"type": "model", "step": 1, "duration": 0.1,
             "usage": {"prompt_tokens": 10, "cached_tokens": 20,
                       "completion_tokens": 1}},
        ])
        self.assertIsNone(analyze(invalid_cache)["usage"]["uncached_input_tokens"])

        no_usage = _write_rows_path(self.root, "no-usage.jsonl", [
            {"type": "model", "step": 1, "duration": 0.1, "prompt_tokens": 999},
        ])
        no_usage_report = analyze(no_usage)
        self.assertIsNone(no_usage_report["usage"]["uncached_input_tokens"])
        self.assertIsNone(no_usage_report["usage"]["total_tokens"])
        self.assertEqual(
            no_usage_report["phases"]["work"]["usage"]["uncached_input_tokens"],
            None)

    def test_interrupted_attempt_makes_usage_economics_unknown(self) -> None:
        path = self._write_rows("interrupted.jsonl", [
            {"type": "model", "step": 1, "duration": 0.1,
             "usage": {"prompt_tokens": 80, "cached_tokens": 30,
                       "completion_tokens": 5}},
            {"type": "model_interrupted", "step": 1, "attempts": 1,
             "failed_retries": 1, "known_usage": []},
        ])
        report = analyze(path)
        self.assertEqual(report["interrupted_attempts"], 1)
        self.assertIsNone(report["usage"]["uncached_input_tokens"])
        self.assertIsNone(report["usage"]["total_tokens"])
        self.assertIsNone(report["phases"]["work"]["usage"]["uncached_input_tokens"])

    def test_failed_auxiliary_title_is_excluded_not_counted_as_zero(self) -> None:
        recorder = TraceRecorder(self.root, "aux")
        recorder.model(1, 50, {"prompt_tokens": 50, "cached_tokens": 10,
                               "completion_tokens": 5}, 0.1)
        recorder.model(0, 0, {}, 0.1, phase="session_title",
                       finish_reason="error")
        report = analyze(recorder.path)
        self.assertEqual(report["auxiliary_failures"], 1)
        self.assertEqual(report["usage"]["uncached_input_tokens"], 40)
        self.assertEqual(
            report["phases"]["work"]["usage"]["uncached_input_tokens"], 40)

    def test_empty_tools_are_zero_candidates_with_no_volume(self) -> None:
        recorder = TraceRecorder(self.root, "no-tools")
        recorder.model(1, 10, {"prompt_tokens": 10, "cached_tokens": 0,
                               "completion_tokens": 1}, 0.1)
        report = analyze(recorder.path)
        self.assertEqual(report["tool_result_chars_by_tool"], {})
        self.assertEqual(report["repeated_call_candidates"], 0)
        self.assertEqual(report["tool_result_chars"], 0)

    def test_missing_trace_and_compatibility_of_old_summary_keys(self) -> None:
        self.assertIn("error", analyze(self.root / "absent.jsonl"))
        recorder = TraceRecorder(self.root, "compat")
        recorder.tool(1, "read_file", {"path": "a.py"}, "ok", 0.1, True)
        recorder.finish("complete", "done")
        report = analyze(recorder.path)
        for key in ("usage", "phases", "cache_groups", "tools", "files",
                    "tool_calls", "tool_result_chars", "repeated_calls",
                    "model_calls", "outcome"):
            self.assertIn(key, report)


def _write_rows_path(root: Path, name: str, rows: list[dict]) -> Path:
    path = root / name
    path.write_text("".join(json.dumps(row) + "\n" for row in rows),
                    encoding="utf-8")
    return path


if __name__ == "__main__":
    unittest.main()
