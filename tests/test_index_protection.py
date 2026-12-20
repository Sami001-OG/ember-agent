"""Project index excludes protected paths, symlinks and non-regular files."""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from my_agent.project_index import ProjectIndex
from my_agent.safety import register_control_path, register_control_root


class ProjectIndexProtectionTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.db = self.root / ".sessions" / "project_index.sqlite"

    @staticmethod
    def _write(path: Path, symbol: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"def {symbol}(): pass\n", encoding="utf-8")

    def test_build_skips_protected_symlink_and_nonregular_entries(self) -> None:
        good = self.root / "app.py"
        self._write(good, "public_symbol")
        sensitive = self.root / ".ssh" / "leak.py"
        self._write(sensitive, "ssh_secret")
        custom_state = self.base / "custom_state"
        self._write(custom_state / "state.py", "state_secret")
        register_control_root(custom_state)
        registered = self.root / "registered.py"
        self._write(registered, "registered_secret")
        register_control_path(registered)

        outside = self.base / "outside.py"
        self._write(outside, "outside_secret")
        link = self.root / "link.py"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            link = None
        folder = self.root / "folder.py"
        folder.mkdir()
        fifo = self.root / "pipe.py"
        if hasattr(os, "mkfifo"):
            os.mkfifo(fifo)
        else:
            fifo = None

        candidates = [good, sensitive, custom_state / "state.py", registered]
        candidates.extend(path for path in (link, folder, fifo) if path)
        index = ProjectIndex(self.db, self.root)
        with patch("my_agent.project_index.iter_files",
                   return_value=iter(candidates)):
            stats = index.build()
        self.assertEqual(stats, {"files": 1, "updated": 1})
        overview = index.overview()
        self.assertEqual(overview["symbols"], ["public_symbol"])
        self.assertEqual(index.relevant("ssh_secret state_secret outside_secret"), [])
        with sqlite3.connect(self.db) as conn:
            paths = [row[0] for row in conn.execute(
                "SELECT path FROM files WHERE root=?", (str(self.root),))]
        self.assertEqual(paths, ["app.py"])

    def test_scope_change_hides_rows_before_read_and_build_purges_them(self) -> None:
        self._write(self.root / "app.py", "public_symbol")
        private = self.root / "private"
        self._write(private / "secret.py", "private_secret")
        index = ProjectIndex(self.db, self.root)
        self.assertEqual(index.build(), {"files": 2, "updated": 2})
        self.assertEqual(index.overview()["files"], 2)

        # The state directory becomes protected after the index was built.
        register_control_root(private)
        overview = index.overview()
        self.assertEqual(overview["files"], 1)
        self.assertEqual(overview["symbols"], ["public_symbol"])
        self.assertEqual(index.relevant("private_secret secret"), [])

        stats = index.build()
        self.assertEqual(stats, {"files": 1, "updated": 0})
        with sqlite3.connect(self.db) as conn:
            paths = [row[0] for row in conn.execute(
                "SELECT path FROM files WHERE root=?", (str(self.root),))]
        self.assertEqual(paths, ["app.py"])


if __name__ == "__main__":
    unittest.main()
