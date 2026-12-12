"""Trace analysis tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from my_agent.trajectory import TraceRecorder, analyze


class TraceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.recorder = TraceRecorder(self.root, "session-1", enabled=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_counts_calls_repeats_and_files(self) -> None:
        self.recorder.model(1, 100, {"prompt_tokens": 100}, 0.2, retries=1,
                            tool_calls=2, content_chars=10)
        self.recorder.tool(1, "write_file", {"path": "a.py"}, "ok", 0.1, True)
        self.recorder.tool(1, "read_file", {"path": "a.py"}, "ok", 0.1, True)
        self.recorder.tool(2, "read_file", {"path": "a.py"}, "ok", 0.1, True)
        self.recorder.tool(2, "verify", {}, "fail", 0.1, False)
        self.recorder.finish("complete", "done", verification="passed")
        report = analyze(self.recorder.path)
        self.assertEqual(report["model_calls"], 1)
        self.assertEqual(report["tool_calls"], 4)
        self.assertEqual(report["tool_result_chars"], 10)
        self.assertEqual(report["retries"], 1)
        self.assertEqual(report["repeated_calls"], 1)
        self.assertEqual(report["verify_runs"], 1)
        self.assertEqual(report["verify_failures"], 1)
        self.assertEqual(report["outcome"], "complete")
        self.assertEqual(report["verification"], "passed")
        self.assertEqual(report["usage"]["prompt_tokens"], 100)
        self.assertIsNone(report["usage"]["cached_tokens"])
        self.assertIn("write_file", report["tools"])
        self.assertIn("a.py", report["files"])

    def test_finish_records_a_bounded_diagnostic_detail(self) -> None:
        self.recorder.finish("error", "LLM error: temporary provider failure")
        rows = [json.loads(line) for line in
                self.recorder.path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[-1]["outcome"], "error")
        self.assertIn("temporary provider failure", rows[-1]["detail"])

    def test_trace_arguments_are_scrubbed(self) -> None:
        self.recorder.tool(1, "write_file",
                           {"path": "a.txt", "content": "key sk-abcdefghijklmnop"},
                           "ok", 0.1, True)
        text = self.recorder.path.read_text(encoding="utf-8")
        self.assertNotIn("sk-abcdefghijklmnop", text)

    def test_disabled_recorder_writes_nothing(self) -> None:
        recorder = TraceRecorder(self.root, "quiet", enabled=False)
        recorder.model(1, 1, {}, 0.1, 0, 0, 0)
        self.assertFalse(recorder.path.exists())

    def test_missing_trace_reports_an_error(self) -> None:
        self.assertIn("error", analyze(self.root / "nope.jsonl"))

    def test_malformed_lines_are_skipped(self) -> None:
        path = self.root / "bad.jsonl"
        path.write_text('{"type": "model"}\nnot json\n', encoding="utf-8")
        report = analyze(path)
        self.assertEqual(report["events"], 1)


if __name__ == "__main__":
    unittest.main()
