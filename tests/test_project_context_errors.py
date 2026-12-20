"""Robustness tests for the project_context tool."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from my_agent.config import Config
from my_agent.tools.builtin import project_context
from my_agent.tools.registry import ToolContext


class ProjectContextErrorTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "workspace"
        self.root.mkdir()
        self.session_dir = self.root / ".sessions"
        self.db = self.session_dir / "project_index.sqlite"
        self.config = Config(workdir=self.root, session_dir=self.session_dir)
        self.ctx = ToolContext(config=self.config)

    def call(self, **kwargs: object) -> dict[str, object]:
        return json.loads(project_context(self.ctx, **kwargs))

    def assert_compact_error(self, result: dict[str, object]) -> None:
        self.assertEqual(set(result), {"error"})
        self.assertIsInstance(result["error"], str)
        self.assertTrue(result["error"])
        text = str(result["error"])
        self.assertNotIn(str(self.root), text)
        self.assertNotIn("project_index.sqlite", text)

    def make_many_files(self, count: int = 25) -> None:
        for number in range(count):
            (self.root / f"item_{number:02d}.py").write_text(
                f"def item_{number:02d}(): pass\n", encoding="utf-8")

    def test_valid_limits_keep_prior_int_string_and_clamping_behavior(self) -> None:
        self.make_many_files()
        cases: list[tuple[object, int]] = [
            (None, 8),
            ("", 8),
            (0, 8),
            (3, 3),
            ("3", 3),
            (-5, 1),
            ("-5", 1),
            (99, 20),
            ("99", 20),
        ]
        for raw_limit, expected in cases:
            with self.subTest(limit=raw_limit):
                result = self.call(query="item", limit=raw_limit)
                self.assertEqual(set(result), {"indexed", "overview", "relevant"})
                self.assertEqual(result["indexed"]["files"], 25)
                self.assertEqual(len(result["relevant"]), expected)

        # A zero integer falls back to the default, while "0" is parsed as 0
        # and clamped to one by the index, matching the prior behavior.
        self.assertEqual(len(self.call(query="item")["relevant"]), 8)
        self.assertEqual(len(self.call(query="item", limit=0)["relevant"]), 8)
        self.assertEqual(len(self.call(query="item", limit="0")["relevant"]), 1)

    def test_invalid_limits_return_compact_error_without_touching_index(self) -> None:
        for raw_limit in ("abc", " ", "1.5", 2.5, True, False, [], {}, "9" * 5000):
            with self.subTest(limit=raw_limit):
                result = self.call(limit=raw_limit)
                self.assert_compact_error(result)
                self.assertEqual(result["error"], "limit must be an integer")
        self.assertFalse(self.db.exists())

    def test_corrupt_sqlite_returns_compact_error_without_leaking_paths(self) -> None:
        self.db.write_bytes(b"not a sqlite database")
        result = self.call(query="auth")
        self.assert_compact_error(result)
        self.assertEqual(result["error"], "project index unavailable")

    def test_sqlite_locked_or_unreadable_errors_are_redacted(self) -> None:
        secret_path = str(self.db)
        messages = (
            f"database is locked: {secret_path}",
            f"unable to open database file: {secret_path}",
            f"file is not a database: {secret_path}",
        )
        for message in messages:
            with self.subTest(message=message):
                with patch("my_agent.project_index.sqlite3.connect",
                           side_effect=sqlite3.OperationalError(message)):
                    result = self.call(query="auth")
                self.assert_compact_error(result)
                self.assertEqual(result["error"], "project index unavailable")
                self.assertNotIn("locked", str(result["error"]))
                self.assertNotIn("unable", str(result["error"]))

    def test_filesystem_failures_return_compact_redacted_error(self) -> None:
        # A file where the session directory should be makes mkdir fail.
        if self.session_dir.exists():
            shutil.rmtree(self.session_dir)
        self.root.joinpath(".sessions").write_text("blocked", encoding="utf-8")
        result = self.call(query="auth")
        self.assert_compact_error(result)
        self.assertEqual(result["error"], "project index unavailable")

        # Direct OSError from the index layer is also contained and redacted.
        self.root.joinpath(".sessions").unlink()
        secret = str(self.root / "private" / "index.sqlite")
        with patch("my_agent.project_index.ProjectIndex.build",
                   side_effect=PermissionError(f"denied: {secret}")):
            result = self.call(query="auth")
        self.assert_compact_error(result)
        self.assertEqual(result["error"], "project index unavailable")
        self.assertNotIn("denied", str(result["error"]))


if __name__ == "__main__":
    unittest.main()
