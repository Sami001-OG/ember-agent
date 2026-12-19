"""Project index persistence, concurrency and formatter cache bounds."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

from my_agent import formatter
from my_agent.project_index import ProjectIndex


class ProjectIndexCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "workspace"
        self.root.mkdir()
        self.db = self.root / ".sessions" / "project_index.sqlite"

    def test_mtime_ns_detects_same_size_edit_with_same_float_mtime(self) -> None:
        source = self.root / "demo.py"
        source.write_text("def first(): pass\n", encoding="utf-8")
        index = ProjectIndex(self.db, self.root)
        self.assertEqual(index.build(), {"files": 1, "updated": 1})
        old = source.stat()
        old_float = old.st_mtime
        source.write_text("def other(): pass\n", encoding="utf-8")
        # A one-nanosecond delta is invisible to a float mtime at current epoch.
        os.utime(source, ns=(old.st_atime_ns, old.st_mtime_ns + 1))
        stamp = source.stat()
        if stamp.st_mtime_ns == old.st_mtime_ns:
            self.skipTest("filesystem does not preserve nanosecond mtimes")
        self.assertEqual(stamp.st_mtime, old_float)
        self.assertEqual(index.build(), {"files": 1, "updated": 1})
        self.assertIn("other", index.overview()["symbols"])
        self.assertNotIn("first", index.overview()["symbols"])
        with sqlite3.connect(self.db) as conn:
            stored_ns = conn.execute(
                "SELECT mtime_ns FROM files WHERE path='demo.py'").fetchone()[0]
        self.assertEqual(stored_ns, stamp.st_mtime_ns)

    def test_migrates_old_schema_and_reindexes_rows(self) -> None:
        (self.root / "legacy.py").write_text(
            "def migrated(): pass\n", encoding="utf-8")
        self.db.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db) as conn:
            conn.execute(
                "CREATE TABLE files ("
                "root TEXT NOT NULL, path TEXT NOT NULL, mtime REAL NOT NULL, "
                "size INTEGER NOT NULL, symbols TEXT NOT NULL, "
                "imports TEXT NOT NULL, "
                "entrypoint INTEGER NOT NULL DEFAULT 0, "
                "PRIMARY KEY (root, path))")
            conn.execute(
                "INSERT INTO files VALUES (?,?,?,?,?,?,?)",
                (str(self.root.resolve()), "legacy.py", 1.0, 1, "[]", "[]", 0))
        index = ProjectIndex(self.db, self.root)
        with sqlite3.connect(self.db) as conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(files)")}
        self.assertIn("mtime_ns", columns)
        self.assertEqual(index.build(), {"files": 1, "updated": 1})
        self.assertIn("migrated", index.overview()["symbols"])

    def test_parse_happens_before_write_transaction(self) -> None:
        (self.root / "slow.py").write_text(
            "def slow(): pass\n", encoding="utf-8")
        index = ProjectIndex(self.db, self.root)
        entered = threading.Event()
        release = threading.Event()
        real_parse = __import__("ast").parse

        def blocking_parse(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test timed out waiting for parse release")
            return real_parse(*args, **kwargs)

        with patch("my_agent.project_index.ast.parse",
                   side_effect=blocking_parse):
            worker = threading.Thread(target=index.build)
            worker.start()
            self.assertTrue(entered.wait(5))
            try:
                with sqlite3.connect(self.db, timeout=0.1) as other:
                    other.execute("PRAGMA busy_timeout=100")
                    other.execute(
                        "INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?,?,?)",
                        ("/other/root", "other.py", 0.0, 0, 1, "[]", "[]", 0))
            finally:
                release.set()
                worker.join(5)
            self.assertFalse(worker.is_alive())
        self.assertEqual(index.overview()["files"], 1)

    def test_concurrent_builds_do_not_fail_with_locked_database(self) -> None:
        for number in range(4):
            (self.root / f"mod_{number}.py").write_text(
                f"def func_{number}(): pass\n", encoding="utf-8")
        barrier = threading.Barrier(6)

        def worker(_: int) -> dict[str, int]:
            index = ProjectIndex(self.db, self.root)
            barrier.wait(5)
            return index.build()

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(worker, range(6)))
        self.assertTrue(all(item["files"] == 4 for item in results))
        self.assertEqual(ProjectIndex(self.db, self.root).overview()["files"], 4)

    def test_wal_mode_and_graceful_fallback(self) -> None:
        ProjectIndex(self.db, self.root)
        with sqlite3.connect(self.db) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(str(mode).lower(), "wal")

        fallback_db = self.root / "fallback.sqlite"
        real_connect = sqlite3.connect

        class NoWalConnection:
            def __init__(self, inner):
                self._inner = inner

            def execute(self, sql, *args):
                if "journal_mode" in str(sql).lower():
                    raise sqlite3.OperationalError("WAL unavailable")
                return self._inner.execute(sql, *args)

            def executemany(self, sql, args):
                return self._inner.executemany(sql, args)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return self._inner.__exit__(*exc)

            def close(self):
                self._inner.close()

        (self.root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        with patch("my_agent.project_index.sqlite3.connect",
                   side_effect=lambda *a, **k: NoWalConnection(
                       real_connect(*a, **k))):
            fallback = ProjectIndex(fallback_db, self.root)
            self.assertEqual(fallback.build()["files"], 1)
        self.assertEqual(fallback.overview()["files"], 1)

    def test_formatter_project_cache_is_bounded(self) -> None:
        formatter._project_cache.clear()
        first_root = self.root / "case_000"
        total = formatter.MAX_PROJECT_CACHE + 5
        for number in range(total):
            case = self.root / f"case_{number:03d}"
            case.mkdir()
            (case / "pyproject.toml").write_text(
                "[tool.ruff]\n", encoding="utf-8")
            self.assertIn("ruff", formatter.project_preference(case / "app.py"))
        self.assertEqual(len(formatter._project_cache),
                         formatter.MAX_PROJECT_CACHE)
        roots = {key[0] for key in formatter._project_cache}
        self.assertNotIn(first_root, roots)
        self.assertIn(self.root / f"case_{total - 1:03d}", roots)
        self.assertEqual(formatter.project_preference(first_root / "app.py"),
                         ("ruff",))


if __name__ == "__main__":
    unittest.main()
