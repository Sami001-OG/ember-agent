"""Reference expansion paths: folder, diff, binary, range and truncation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from my_agent.references import expand_references


class ReferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_folder_listing_skips_control_and_sensitive_paths(self) -> None:
        (self.root / "src" / "pkg").mkdir(parents=True)
        (self.root / "src" / "main.py").write_text("print(1)\n")
        (self.root / "src" / ".env").write_text("SECRET=1\n")
        (self.root / "src" / "data.bin").write_bytes(b"\x00\x01")
        expanded = expand_references("@folder:src", self.root)
        self.assertIn("main.py", expanded)
        self.assertNotIn(".env", expanded)
        self.assertIn("Attached Context", expanded)

    def test_diff_reference_uses_gitdiff(self) -> None:
        with mock.patch("my_agent.references.git_diff",
                        return_value=("diff --git a/x b/x", True)):
            expanded = expand_references("review @diff", self.root)
        self.assertIn("diff --git", expanded)
        self.assertIn("@diff", expanded)

    def test_binary_and_missing_references_are_skipped(self) -> None:
        (self.root / "blob.bin").write_bytes(b"\x00" * 32)
        self.assertIn("binary file omitted",
                      expand_references("@blob.bin", self.root))
        self.assertEqual(expand_references("@missing.txt", self.root),
                         "@missing.txt")
        self.assertEqual(expand_references("@../outside", self.root),
                         "@../outside")

    def test_range_and_truncation(self) -> None:
        (self.root / "lines.txt").write_text("one\ntwo\nthree\nfour\n")
        expanded = expand_references("@lines.txt:2-3", self.root)
        self.assertIn("two", expanded)
        self.assertIn("three", expanded)
        self.assertNotIn("one", expanded)
        small = expand_references("@lines.txt:1-4", self.root, max_chars=10)
        self.assertIn("truncated", small.lower())


if __name__ == "__main__":
    unittest.main()
