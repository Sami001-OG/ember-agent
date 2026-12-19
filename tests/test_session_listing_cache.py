"""Offline tests for bounded in-memory Session.list metadata reuse."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import my_agent.session as session_module
from my_agent.session import Session


class SessionListingCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "sessions"
        self.root.mkdir()
        with session_module._SESSION_LIST_CACHE_LOCK:
            session_module._SESSION_LIST_CACHE.clear()
        self.addCleanup(self._clear_cache)

    @staticmethod
    def _clear_cache() -> None:
        with session_module._SESSION_LIST_CACHE_LOCK:
            session_module._SESSION_LIST_CACHE.clear()

    def _session(self, title: str = "", messages: list[dict] | None = None) -> Session:
        session = Session.new(self.root, title)
        session.messages = list(messages or [])
        session.save()
        return session

    def test_cache_reuses_metadata_without_rereading_and_returns_copies(self) -> None:
        session = self._session("Cached title", [
            {"role": "user", "content": "SECRET_MESSAGE_BODY_12345"},
        ])
        first = Session.list(self.root)
        self.assertEqual(first, [{
            "id": session.id,
            "title": "Cached title",
            "updated": first[0]["updated"],
            "messages": "1",
        }])
        with patch.object(session_module.json, "loads",
                          side_effect=AssertionError("cache miss reread snapshot")), \
                patch.object(session_module, "_log_records",
                             side_effect=AssertionError("cache miss reread log")):
            second = Session.list(self.root)
        self.assertEqual(second, first)
        self.assertIsNot(second[0], first[0])

        first[0]["title"] = "MUTATED"
        first[0]["messages"] = "999"
        first.append({"id": "injected", "title": "x", "updated": "", "messages": "0"})
        third = Session.list(self.root)
        self.assertEqual(third, [{
            "id": session.id,
            "title": "Cached title",
            "updated": second[0]["updated"],
            "messages": "1",
        }])
        self.assertIsNot(third[0], first[0])

        with session_module._SESSION_LIST_CACHE_LOCK:
            cached = list(session_module._SESSION_LIST_CACHE.values())
        self.assertTrue(cached)
        for entry in cached:
            self.assertNotIn("SECRET_MESSAGE_BODY_12345", repr(entry))
            self.assertTrue(all(isinstance(value, str)
                                for value in (entry.id, entry.title,
                                              entry.updated, entry.messages)))
            self.assertIsInstance(entry.hidden, bool)

    def test_external_log_append_invalidates_cached_row(self) -> None:
        session = self._session("External", [{"role": "user", "content": "one"}])
        self.assertEqual(Session.list(self.root)[0]["messages"], "1")
        with session.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "seq": 2,
                "message": {"role": "assistant", "content": "two"},
            }) + "\n")
        self.assertEqual(Session.list(self.root)[0]["messages"], "2")

    def test_replacement_with_same_size_and_mtime_invalidates_cache(self) -> None:
        session = self._session("AAAA", [{"role": "user", "content": "one"}])
        self.assertEqual(Session.list(self.root)[0]["title"], "AAAA")
        old = session.path.stat()
        old_bytes = session.path.read_bytes()
        data = json.loads(old_bytes.decode("utf-8"))
        data["title"] = "BBBB"
        replacement = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self.assertEqual(len(replacement), len(old_bytes))
        temp = session.path.with_name(session.path.name + ".replacement")
        temp.write_bytes(replacement)
        os.replace(temp, session.path)
        os.utime(session.path, ns=(old.st_atime_ns, old.st_mtime_ns))
        new = session.path.stat()
        self.assertEqual(new.st_size, old.st_size)
        self.assertEqual(new.st_mtime_ns, old.st_mtime_ns)
        self.assertTrue(new.st_ino != old.st_ino or new.st_ctime_ns != old.st_ctime_ns)
        self.assertEqual(Session.list(self.root)[0]["title"], "BBBB")

    def test_direct_same_size_overwrite_invalidates_cache(self) -> None:
        session = self._session("CCCC", [{"role": "user", "content": "one"}])
        self.assertEqual(Session.list(self.root)[0]["title"], "CCCC")
        old = session.path.stat()
        old_bytes = session.path.read_bytes()
        data = json.loads(old_bytes.decode("utf-8"))
        data["title"] = "DDDD"
        replacement = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self.assertEqual(len(replacement), len(old_bytes))
        session.path.write_bytes(replacement)
        os.utime(session.path, ns=(old.st_atime_ns, old.st_mtime_ns))
        self.assertEqual(Session.list(self.root)[0]["title"], "DDDD")

    def test_cache_is_isolated_by_absolute_directory(self) -> None:
        first_root = Path(self.tmp.name) / "first"
        second_root = Path(self.tmp.name) / "second"
        first_root.mkdir()
        second_root.mkdir()
        first = Session.new(first_root, "First", session_id="same-id")
        first.save()
        second = Session.new(second_root, "Second", session_id="same-id")
        second.save()
        # Force equal versions so only the absolute path can separate them.
        constant = ((1, 1, 1, 1), (1, 1, 1, 1))
        with patch.object(session_module, "_activity_version", return_value=constant):
            self.assertEqual(Session.list(first_root)[0]["title"], "First")
            self.assertEqual(Session.list(second_root)[0]["title"], "Second")
            self.assertEqual(Session.list(first_root)[0]["title"], "First")

    def test_metadata_is_not_cached_if_file_changes_during_read(self) -> None:
        session = self._session("Race", [{"role": "user", "content": "one"}])
        with session.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "seq": 2,
                "message": {"role": "assistant", "content": "two"},
            }) + "\n")
        original = session_module._log_records

        def racing_log(path: Path):
            records = original(path)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({
                    "seq": 3,
                    "message": {"role": "assistant", "content": "three"},
                }) + "\n")
            return records

        with patch.object(session_module, "_log_records", side_effect=racing_log):
            first = Session.list(self.root)
        self.assertEqual(first[0]["messages"], "2")
        with session_module._SESSION_LIST_CACHE_LOCK:
            self.assertEqual(len(session_module._SESSION_LIST_CACHE), 0)
        self.assertEqual(Session.list(self.root)[0]["messages"], "3")

    def test_log_read_failure_is_not_cached(self) -> None:
        session = self._session("Failure", [{"role": "user", "content": "one"}])
        with session.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "seq": 2,
                "message": {"role": "assistant", "content": "two"},
            }) + "\n")
        with patch.object(session_module, "_log_records", side_effect=OSError("busy")):
            degraded = Session.list(self.root)
        self.assertEqual(degraded[0]["messages"], "1")
        with session_module._SESSION_LIST_CACHE_LOCK:
            self.assertEqual(len(session_module._SESSION_LIST_CACHE), 0)
        self.assertEqual(Session.list(self.root)[0]["messages"], "2")

    def test_invalid_snapshot_is_not_cached(self) -> None:
        (self.root / "broken.json").write_text("{not json", encoding="utf-8")
        self.assertEqual(Session.list(self.root), [])
        with session_module._SESSION_LIST_CACHE_LOCK:
            self.assertEqual(len(session_module._SESSION_LIST_CACHE), 0)
        (self.root / "broken.json").write_text(json.dumps({
            "id": "broken", "title": "Fixed", "messages": [],
        }), encoding="utf-8")
        self.assertEqual([row["title"] for row in Session.list(self.root)], ["Fixed"])

    def test_control_hidden_and_ui_files_and_prune_still_work(self) -> None:
        def write(name: str, payload: dict) -> Path:
            path = self.root / name
            path.write_text(json.dumps(payload), encoding="utf-8")
            return path

        write("approvals.json", {"id": "approvals", "title": "Control", "messages": []})
        write("real.ui.json", {"id": "real.ui", "title": "UI", "messages": []})
        write("sub.json", {"id": "sub", "title": "Subagent", "messages": [],
                           "kind": "subagent"})
        write("legacy.json", {"id": "legacy", "title": "sub: Legacy",
                              "messages": []})
        visible = write("visible.json", {"id": "visible", "title": "Visible",
                                         "messages": []})
        self.assertEqual([row["id"] for row in Session.list(self.root)],
                         ["visible"])
        rows = Session.list(self.root, include_subagents=True)
        self.assertEqual({row["id"] for row in rows},
                         {"visible", "sub", "legacy"})
        self.assertNotIn("approvals", {row["id"] for row in rows})
        self.assertNotIn("real.ui", {row["id"] for row in rows})

        # Cache a real session, then retention must still delete it from disk.
        session = Session.new(self.root, "Old", session_id="old")
        session.messages = [{"role": "user", "content": "old"}]
        session.save()
        old_time = time.time() - 100
        os.utime(session.path, (old_time, old_time))
        self.assertIn(session.id, [row["id"] for row in Session.list(self.root)])
        report = Session.prune(self.root, max_count=1)
        self.assertEqual(report["removed"], 1)
        self.assertFalse(session.path.exists())
        self.assertNotIn(session.id,
                         [row["id"] for row in Session.list(self.root)])
        del visible

    def test_cache_size_and_field_length_are_bounded(self) -> None:
        with patch.object(session_module, "_SESSION_LIST_CACHE_MAX", 2):
            for index in range(3):
                self._session(f"Bounded {index}", [])
            rows = Session.list(self.root)
            self.assertEqual(len(rows), 3)
            with session_module._SESSION_LIST_CACHE_LOCK:
                self.assertLessEqual(len(session_module._SESSION_LIST_CACHE), 2)

        self._clear_cache()
        long_root = Path(self.tmp.name) / "long-sessions"
        long_root.mkdir()
        long_title = "x" * (session_module._SESSION_LIST_FIELD_MAX + 100)
        (long_root / "long.json").write_text(json.dumps({
            "id": "long", "title": long_title, "messages": [],
        }), encoding="utf-8")
        rows = Session.list(long_root)
        self.assertEqual(rows[0]["title"], long_title)
        with session_module._SESSION_LIST_CACHE_LOCK:
            self.assertEqual(len(session_module._SESSION_LIST_CACHE), 0)

    def test_concurrent_list_calls_are_safe(self) -> None:
        expected = None
        for index in range(4):
            self._session(f"Concurrent {index}", [
                {"role": "user", "content": f"message {index}"},
            ])
        results: list[list[dict[str, str]]] = []
        errors: list[BaseException] = []
        lock = threading.Lock()

        def worker() -> None:
            try:
                for _ in range(5):
                    rows = Session.list(self.root)
                    with lock:
                        results.append(rows)
            except BaseException as exc:  # noqa: BLE001
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        expected = Session.list(self.root)
        self.assertEqual(len(expected), 4)
        for rows in results:
            self.assertEqual(rows, expected)
            self.assertIsNot(rows[0], expected[0])


if __name__ == "__main__":
    unittest.main()
