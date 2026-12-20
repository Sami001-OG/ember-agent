"""Generated session IDs must not reuse existing session files or sidecars."""

from __future__ import annotations

import re
import tempfile
import unittest
from contextlib import contextmanager
from datetime import datetime as real_datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from my_agent import session as session_module
from my_agent.session import Session, SessionConflictError


STAMP = "20261220-123456"
FIXED_TIME = real_datetime(2026, 12, 20, 12, 34, 56)


def _uuid(suffix: str) -> SimpleNamespace:
    return SimpleNamespace(hex=suffix.ljust(32, "0"))


class SessionIdCollisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    @contextmanager
    def generate(self, suffixes: list[str]):
        """Patch the clock and UUID source while creating generated IDs."""
        with mock.patch("my_agent.session.datetime") as fake_datetime, \
                mock.patch("my_agent.session.uuid.uuid4",
                           side_effect=[_uuid(item) for item in suffixes]) as gen:
            fake_datetime.now.return_value = FIXED_TIME
            yield gen

    def test_generated_id_format_is_preserved(self) -> None:
        session = Session.new(self.root, "Format")
        self.assertRegex(session.id, re.compile(r"\A\d{8}-\d{6}-[0-9a-f]{6}\Z"))

    def test_retries_generated_id_when_snapshot_exists(self) -> None:
        collided = f"{STAMP}-aaaaaa"
        existing = Session.new(self.root, "Existing", session_id=collided)
        existing.append({"role": "user", "content": "keep this history"})
        before = existing.path.read_bytes()

        with self.generate(["aaaaaa", "bbbbbb"]) as gen:
            fresh = Session.new(self.root, "Fresh")
            calls = gen.call_count

        self.assertEqual(calls, 2)
        self.assertEqual(fresh.id, f"{STAMP}-bbbbbb")
        self.assertFalse(fresh.path.exists())
        fresh.append({"role": "user", "content": "new history"})
        self.assertEqual(Session.load(self.root, fresh.id).messages[0]["content"],
                         "new history")
        self.assertEqual(existing.path.read_bytes(), before)

    def test_retries_generated_id_when_log_exists(self) -> None:
        collided = f"{STAMP}-aaaaaa"
        log = self.root / f"{collided}.jsonl"
        log.write_text('{"seq": 1, "message": {"role": "user", "content": "old"}}\n',
                       encoding="utf-8")
        before = log.read_bytes()

        with self.generate(["aaaaaa", "bbbbbb"]) as gen:
            fresh = Session.new(self.root, "Fresh")
            calls = gen.call_count

        self.assertEqual(calls, 2)
        self.assertEqual(fresh.id, f"{STAMP}-bbbbbb")
        fresh.append({"role": "user", "content": "new history"})
        self.assertEqual(Session.load(self.root, fresh.id).messages[0]["content"],
                         "new history")
        self.assertEqual(log.read_bytes(), before)

    def test_retries_generated_id_when_sidecar_is_occupied(self) -> None:
        sidecars = (
            ".lock", ".turn.lock", ".ui.json", ".continuations",
            ".trace.jsonl", ".trace.jsonl.1", ".meta.json", ".events.jsonl",
        )
        for index, suffix in enumerate(sidecars):
            with self.subTest(suffix=suffix):
                directory = self.root / f"case-{index}"
                directory.mkdir()
                collided = f"{STAMP}-aaaaaa"
                occupied = directory / f"{collided}{suffix}"
                if suffix == ".lock":
                    occupied.mkdir()
                else:
                    occupied.write_text("keep", encoding="utf-8")
                with self.generate(["aaaaaa", "bbbbbb"]) as gen:
                    fresh = Session.new(directory, "Fresh")
                    calls = gen.call_count

                self.assertEqual(calls, 2)
                self.assertEqual(fresh.id, f"{STAMP}-bbbbbb")
                self.assertTrue(occupied.exists())
                if occupied.is_dir():
                    self.assertTrue(occupied.is_dir())
                else:
                    self.assertEqual(occupied.read_text(encoding="utf-8"), "keep")

    def test_explicit_id_is_not_retried_and_conflict_check_still_applies(self) -> None:
        existing = Session.new(self.root, "Existing", session_id="named")
        existing.append({"role": "user", "content": "original"})
        before = existing.path.read_bytes()

        with mock.patch("my_agent.session.uuid.uuid4") as gen:
            fresh = Session.new(self.root, "Fresh", session_id="named")
        gen.assert_not_called()
        self.assertEqual(fresh.id, "named")
        with self.assertRaises(SessionConflictError):
            fresh.append({"role": "user", "content": "must not replace"})
        self.assertEqual(existing.path.read_bytes(), before)
        self.assertEqual(Session.load(self.root, "named").messages[0]["content"],
                         "original")

    def test_attempts_are_bounded_when_all_generated_ids_collide(self) -> None:
        collided = f"{STAMP}-aaaaaa"
        existing = Session.new(self.root, "Existing", session_id=collided)
        existing.append({"role": "user", "content": "original"})

        with mock.patch("my_agent.session.datetime") as fake_datetime, \
                mock.patch("my_agent.session.uuid.uuid4",
                           return_value=_uuid("aaaaaa")) as gen:
            fake_datetime.now.return_value = FIXED_TIME
            with self.assertRaises(SessionConflictError):
                Session.new(self.root, "Fresh")

        self.assertEqual(gen.call_count, session_module._SESSION_ID_ATTEMPTS)
        self.assertEqual(Session.load(self.root, collided).messages[0]["content"],
                         "original")


if __name__ == "__main__":
    unittest.main()
