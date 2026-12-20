"""Reference expansion economy: suppress duplicate attachments per call."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from my_agent import references
from my_agent.references import expand_references

MARKER = "\n\n--- Attached Context ---\n"


class ReferenceEconomyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def attachment(self, expanded: str) -> str:
        self.assertIn(MARKER, expanded)
        return expanded.split(MARKER, 1)[1]

    def test_repeated_file_and_normalized_range_read_once_in_order(self) -> None:
        (self.root / "notes.txt").write_text(
            "one\ntwo\nthree\n", encoding="utf-8")
        prompt = (
            "@notes.txt keep "
            "@notes.txt:2 @notes.txt:2-2 @notes.txt @notes.txt:2"
        )
        with mock.patch(
            "my_agent.references._read_range",
            wraps=references._read_range,
        ) as read_range:
            expanded = expand_references(prompt, self.root)

        self.assertEqual(read_range.call_count, 2)
        self.assertTrue(expanded.startswith(prompt + MARKER))
        self.assertEqual(expanded.count("--- @notes.txt ---"), 1)
        self.assertEqual(expanded.count("--- @notes.txt:2-2 ---"), 1)
        self.assertLess(
            expanded.index("--- @notes.txt ---"),
            expanded.index("--- @notes.txt:2-2 ---"),
        )
        self.assertEqual(expanded.count("    2 | two"), 2)

    def test_distinct_and_overlapping_ranges_are_not_merged(self) -> None:
        (self.root / "lines.txt").write_text(
            "one\ntwo\nthree\nfour\n", encoding="utf-8")
        prompt = (
            "@lines.txt:1-2 @lines.txt:2-3 @lines.txt:4-4 @lines.txt:2-3"
        )
        with mock.patch(
            "my_agent.references._read_range",
            wraps=references._read_range,
        ) as read_range:
            expanded = expand_references(prompt, self.root)

        self.assertEqual(read_range.call_count, 3)
        labels = [
            "--- @lines.txt:1-2 ---",
            "--- @lines.txt:2-3 ---",
            "--- @lines.txt:4-4 ---",
        ]
        positions = [expanded.index(label) for label in labels]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(len({*positions}), 3)
        self.assertEqual(expanded.count(labels[1]), 1)
        self.assertEqual(expanded.count("one"), 1)
        self.assertEqual(expanded.count("four"), 1)

    def test_repeated_folder_and_diff_skip_duplicate_io(self) -> None:
        (self.root / "src").mkdir()
        (self.root / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
        original_rglob = Path.rglob
        rglob_calls = 0

        def counting_rglob(path, pattern, *args, **kwargs):
            nonlocal rglob_calls
            rglob_calls += 1
            return original_rglob(path, pattern, *args, **kwargs)

        with mock.patch.object(Path, "rglob", counting_rglob):
            folder_expanded = expand_references(
                "@folder:src list @folder:src again", self.root)
        self.assertEqual(rglob_calls, 1)
        self.assertTrue(folder_expanded.startswith(
            "@folder:src list @folder:src again" + MARKER))
        self.assertEqual(
            folder_expanded.count("--- @folder:src ---"), 1)

        with mock.patch(
            "my_agent.references.git_diff",
            return_value=("diff --git a/x b/x", True),
        ) as git_diff:
            diff_expanded = expand_references(
                "first @diff second @diff", self.root)
        self.assertEqual(git_diff.call_count, 1)
        self.assertTrue(diff_expanded.startswith(
            "first @diff second @diff" + MARKER))
        self.assertEqual(diff_expanded.count("--- @diff ---"), 1)

    def test_duplicate_at_exhausted_budget_does_not_false_truncate(self) -> None:
        (self.root / "a.txt").write_text("aaa\n", encoding="utf-8")
        chunk_a = self.attachment(
            expand_references("@a.txt", self.root))
        prompt = "@a.txt @a.txt"
        with mock.patch(
            "my_agent.references._read_range",
            wraps=references._read_range,
        ) as read_range:
            expanded = expand_references(
                prompt, self.root, max_chars=len(chunk_a))

        self.assertEqual(read_range.call_count, 1)
        self.assertTrue(expanded.startswith(prompt + MARKER))
        self.assertEqual(self.attachment(expanded), chunk_a)
        self.assertNotIn("[...attached context truncated]", expanded)

    def test_duplicate_spares_budget_for_later_distinct_reference(self) -> None:
        (self.root / "a.txt").write_text("aaa\n", encoding="utf-8")
        (self.root / "b.txt").write_text(
            "beta\nsecond\n", encoding="utf-8")
        chunk_a = self.attachment(
            expand_references("@a.txt", self.root))
        chunk_b = self.attachment(
            expand_references("@b.txt", self.root))
        prompt = "@a.txt @a.txt @b.txt @b.txt"
        max_chars = len(chunk_a) + len(chunk_b)
        with mock.patch(
            "my_agent.references._read_range",
            wraps=references._read_range,
        ) as read_range:
            expanded = expand_references(
                prompt, self.root, max_chars=max_chars)

        self.assertEqual(read_range.call_count, 2)
        self.assertTrue(expanded.startswith(prompt + MARKER))
        self.assertEqual(
            self.attachment(expanded), chunk_a + "\n\n" + chunk_b)
        self.assertNotIn("truncated", expanded.lower())

    def test_oversized_range_is_ignored_without_read_or_raise(self) -> None:
        (self.root / "lines.txt").write_text("one\ntwo\n", encoding="utf-8")
        (self.root / "ok.txt").write_text("visible\n", encoding="utf-8")
        (self.root / "a.txt").write_text("aaa\n", encoding="utf-8")
        huge = "9" * 5000
        prompt = f"@lines.txt:{huge} keep @lines.txt:2 @ok.txt"
        with mock.patch(
            "my_agent.references._read_range",
            wraps=references._read_range,
        ) as read_range:
            expanded = expand_references(prompt, self.root)

        self.assertTrue(expanded.startswith(prompt + MARKER))
        self.assertEqual(read_range.call_count, 2)
        attachment = self.attachment(expanded)
        self.assertNotIn(huge, attachment)
        self.assertEqual(attachment.count("--- @lines.txt:2-2 ---"), 1)
        self.assertEqual(attachment.count("--- @ok.txt ---"), 1)

        chunk_a = self.attachment(expand_references("@a.txt", self.root))
        prompt = f"@a.txt @a.txt:{huge}"
        with mock.patch(
            "my_agent.references._read_range",
            wraps=references._read_range,
        ) as read_range:
            expanded = expand_references(
                prompt, self.root, max_chars=len(chunk_a))
        self.assertTrue(expanded.startswith(prompt + MARKER))
        self.assertEqual(read_range.call_count, 1)
        self.assertEqual(self.attachment(expanded), chunk_a)
        self.assertNotIn("[...attached context truncated]", expanded)

    def test_dedup_does_not_persist_across_calls(self) -> None:
        (self.root / "lines.txt").write_text("one\ntwo\n", encoding="utf-8")
        with mock.patch(
            "my_agent.references._read_range",
            wraps=references._read_range,
        ) as read_range:
            first = expand_references("@lines.txt", self.root)
            second = expand_references("@lines.txt", self.root)

        self.assertEqual(read_range.call_count, 2)
        self.assertEqual(first, second)
        self.assertEqual(first.count("--- @lines.txt ---"), 1)
        self.assertEqual(second.count("--- @lines.txt ---"), 1)

    def test_unresolved_tokens_path_controls_and_order_preserved(self) -> None:
        (self.root / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (self.root / "ok.txt").write_text("visible\n", encoding="utf-8")
        prompt = (
            "@missing.txt @missing.txt @.env @folder:missing "
            "@../outside @ok.txt @ok.txt"
        )
        expanded = expand_references(prompt, self.root)

        self.assertTrue(expanded.startswith(prompt + MARKER))
        self.assertEqual(expanded.count("--- @ok.txt ---"), 1)
        self.assertNotIn("SECRET=1", expanded)
        self.assertNotIn("--- @.env ---", expanded)
        self.assertNotIn("--- @missing.txt ---", expanded)
        self.assertNotIn("--- @folder:missing ---", expanded)

    def test_scrub_and_truncation_still_apply(self) -> None:
        (self.root / "secrets.txt").write_text(
            "API_KEY=supersecret123456\n", encoding="utf-8")
        expanded = expand_references(
            "@secrets.txt @secrets.txt", self.root)
        self.assertNotIn("supersecret123456", expanded)
        self.assertIn("***REDACTED***", expanded)
        self.assertEqual(expanded.count("--- @secrets.txt ---"), 1)

        (self.root / "big.txt").write_text("x" * 500 + "\n", encoding="utf-8")
        truncated = expand_references(
            "@big.txt @big.txt @big.txt", self.root, max_chars=20)
        self.assertIn("truncated", truncated.lower())
        self.assertEqual(truncated.count("--- @big.txt ---"), 1)

    def test_synthetic_byte_savings(self) -> None:
        (self.root / "large.txt").write_text(
            "\n".join(f"line {i}" for i in range(1, 101)) + "\n",
            encoding="utf-8")
        repeats = 8
        prompt = " ".join(["@large.txt:1-100"] * repeats) + " summarize"
        single_chunk = self.attachment(
            expand_references("@large.txt:1-100", self.root))
        with mock.patch(
            "my_agent.references._read_range",
            wraps=references._read_range,
        ) as read_range:
            expanded = expand_references(prompt, self.root)

        self.assertEqual(read_range.call_count, 1)
        self.assertTrue(expanded.startswith(prompt + MARKER))
        actual_attachment = self.attachment(expanded)
        self.assertEqual(actual_attachment, single_chunk)
        naive_attachment = "\n\n".join([single_chunk] * repeats)
        naive_total = len(prompt) + len(MARKER) + len(naive_attachment)
        saved_bytes = naive_total - len(expanded)
        self.assertEqual(
            saved_bytes,
            (repeats - 1) * len(single_chunk)
            + (repeats - 1) * len("\n\n"),
        )
        self.assertGreater(saved_bytes, 1000)


if __name__ == "__main__":
    unittest.main()
