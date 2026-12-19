"""Offline retention for hidden child sessions, metadata and event logs."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from my_agent.activity import ActivityHub
from my_agent.config import Config
from my_agent.session import LOCK_EX, LOCK_NB, Session, _file_lock
from my_agent.subagents import SubagentManager, SubagentRecord


class ChildRetentionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / ".sessions"
        self.children = self.root / "subagents"
        self.children.mkdir(parents=True)

    def _child(self, agent_id: str, *, status: str = "done",
               meta_status: str | None = None, kind: str = "subagent",
               session: bool = True, meta: bool = True,
               events: bool = True, session_status: str = "running",
               age: float = 0.0) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        if session:
            path = self.children / f"{agent_id}.json"
            path.write_text(json.dumps({
                "id": agent_id, "title": f"subagent: {agent_id}",
                "kind": kind, "status": session_status,
                "messages": [{"role": "user", "content": "task"}],
            }), encoding="utf-8")
            paths["session"] = path
            for suffix in (".jsonl", ".ui.json", ".continuations",
                           ".trace.jsonl"):
                sidecar = self.children / f"{agent_id}{suffix}"
                sidecar.write_text("{}\n", encoding="utf-8")
                paths[suffix] = sidecar
        if meta:
            path = self.children / f"{agent_id}.meta.json"
            path.write_text(json.dumps({
                "id": agent_id, "session_id": agent_id,
                "status": status if meta_status is None else meta_status,
                "parent_id": "root", "root_id": "root", "depth": 1,
                "goal": "g", "model": "m", "toolsets": ["core"],
            }), encoding="utf-8")
            paths["meta"] = path
        if events:
            path = self.children / f"{agent_id}.events.jsonl"
            path.write_text(json.dumps({"seq": 1, "kind": "final"}) + "\n",
                            encoding="utf-8")
            paths["events"] = path
        stamp = time.time() - age
        for path in paths.values():
            os.utime(path, (stamp, stamp))
        return paths

    def _main(self, name: str = "main", age: float = 0.0) -> Path:
        session = Session.new(self.root, "User main", session_id=name)
        session.messages = [{"role": "user", "content": "keep me"}]
        session.save()
        stamp = time.time() - age
        for path in (session.path, self.root / f"{name}.jsonl"):
            if path.exists():
                os.utime(path, (stamp, stamp))
        return session.path

    def test_multiple_completed_children_pruned_with_sidecars(self) -> None:
        main = self._main()
        old_a = self._child("child-a", age=3 * 86400)
        old_b = self._child("child-b", age=2 * 86400)
        newest = self._child("child-c", age=86400)
        report = Session.prune(self.root, max_count=1)
        self.assertEqual(report["removed"], 2)
        self.assertTrue(main.exists())
        for path in old_a.values():
            self.assertFalse(path.exists(), path.name)
        for path in old_b.values():
            self.assertFalse(path.exists(), path.name)
        for path in newest.values():
            self.assertTrue(path.exists(), path.name)

    def test_equal_mtimes_order_deterministically_by_id(self) -> None:
        self._main()
        first = self._child("tie-a", age=86400)
        second = self._child("tie-b", age=86400)
        for path in list(first.values()) + list(second.values()):
            stamp = 1_700_000_000
            os.utime(path, (stamp, stamp))
        report = Session.prune(self.root, max_count=1)
        self.assertEqual(report["removed"], 1)
        for path in first.values():
            self.assertFalse(path.exists(), path.name)
        for path in second.values():
            self.assertTrue(path.exists(), path.name)

    def test_active_queued_and_running_records_survive(self) -> None:
        self._main()
        running = self._child("running-old", meta_status="running", age=2 * 86400)
        queued = self._child("queued-old", meta_status="queued", age=2 * 86400)
        cancelling = self._child("cancel-old", meta_status="cancelling",
                                 age=2 * 86400)
        # A completed meta record wins over a stale snapshot "running" status.
        stale = self._child("done-stale", meta_status="done", age=2 * 86400,
                            session_status="running")
        report = Session.prune(self.root, days=1)
        self.assertEqual(report["removed"], 1)
        for path in running.values():
            self.assertTrue(path.exists(), path.name)
        for path in queued.values():
            self.assertTrue(path.exists(), path.name)
        for path in cancelling.values():
            self.assertTrue(path.exists(), path.name)
        for path in stale.values():
            self.assertFalse(path.exists(), path.name)

    def test_active_children_are_not_deleted_for_max_count(self) -> None:
        self._main()
        active = self._child("active", meta_status="running", age=2 * 86400)
        self._child("old-1", age=3 * 86400)
        self._child("old-2", age=2 * 86400)
        report = Session.prune(self.root, max_count=1)
        self.assertEqual(report["removed"], 2)
        for path in active.values():
            self.assertTrue(path.exists(), path.name)

    def test_days_prunes_only_old_completed_children(self) -> None:
        self._main()
        old = self._child("old", age=3 * 86400)
        recent = self._child("recent", age=10)
        report = Session.prune(self.root, days=1)
        self.assertEqual(report["removed"], 1)
        for path in old.values():
            self.assertFalse(path.exists(), path.name)
        for path in recent.values():
            self.assertTrue(path.exists(), path.name)

    def test_traversal_mismatched_meta_and_symlinks_are_ignored(self) -> None:
        outside = Path(self.tmp.name) / "outside"
        outside.mkdir()
        secret = outside / "secret.json"
        secret.write_text(json.dumps({
            "id": "secret", "title": "secret", "messages": [],
            "kind": "subagent",
        }), encoding="utf-8")
        outside_meta = outside / "secret.meta.json"
        outside_meta.write_text('{"id":"secret","status":"done"}',
                                encoding="utf-8")

        # Metadata claiming a traversal id must not drive path construction.
        mismatch = self._child("mismatch", age=2 * 86400)
        mismatch["meta"].write_text(json.dumps({
            "id": "../outside/secret", "status": "done",
        }), encoding="utf-8")
        # Symlinked candidate files are never followed or removed.
        link_session = self.children / "linked.json"
        link_session.symlink_to(secret)
        link_meta = self.children / "linked.meta.json"
        link_meta.symlink_to(outside_meta)
        # Nested traversal-shaped names are not candidates.
        weird = self.children / "..json"
        weird.write_text("{}", encoding="utf-8")

        report = Session.prune(self.root, days=1)
        self.assertEqual(report["removed"], 0)
        self.assertTrue(secret.exists())
        self.assertTrue(outside_meta.exists())
        self.assertTrue(link_session.is_symlink())
        self.assertTrue(link_meta.is_symlink())
        self.assertTrue(weird.exists())
        for path in mismatch.values():
            self.assertTrue(path.exists(), path.name)

    def test_symlinked_subagents_directory_is_not_walked(self) -> None:
        root = Path(self.tmp.name) / "other-sessions"
        root.mkdir()
        target = Path(self.tmp.name) / "outside-subagents"
        target.mkdir()
        secret = target / "old.json"
        secret.write_text(json.dumps({
            "id": "old", "title": "subagent: old", "kind": "subagent",
            "messages": [],
        }), encoding="utf-8")
        old = time.time() - 5 * 86400
        os.utime(secret, (old, old))
        (root / "subagents").symlink_to(target)
        report = Session.prune(root, days=1)
        self.assertEqual(report["removed"], 0)
        self.assertTrue(secret.exists())

    def test_stale_metadata_is_pruned_but_running_or_malformed_is_kept(self) -> None:
        self._main()
        done = self._child("orphan-done", session=False, age=2 * 86400)
        running = self._child("orphan-running", session=False,
                              meta_status="running", age=2 * 86400)
        malformed = self.children / "broken.meta.json"
        malformed.write_text("{not json", encoding="utf-8")
        old = time.time() - 2 * 86400
        os.utime(malformed, (old, old))

        report = Session.prune(self.root, days=1)
        self.assertEqual(report["removed"], 1)
        for path in done.values():
            self.assertFalse(path.exists(), path.name)
        for path in running.values():
            self.assertTrue(path.exists(), path.name)
        self.assertTrue(malformed.exists())

    def test_busy_child_lock_preserves_session_and_metadata(self) -> None:
        main = self._main()
        busy = self._child("busy", age=2 * 86400)
        lock = self.children / "busy.turn.lock"
        with _file_lock(lock, LOCK_EX | LOCK_NB):
            report = Session.prune(self.root, days=1)
        self.assertEqual(report["removed"], 0)
        self.assertTrue(main.exists())
        for path in busy.values():
            self.assertTrue(path.exists(), path.name)
        self.assertTrue(lock.exists())

    def test_manager_retention_cleans_evicted_child_storage(self) -> None:
        config = Config(
            workdir=Path(self.tmp.name), session_dir=self.root,
            memory_file=Path(self.tmp.name) / "memory.json",
            goals_file=Path(self.tmp.name) / "goals.json",
            permissions_file=Path(self.tmp.name) / "permissions.json",
            mcp_config=Path(self.tmp.name) / "mcp.json",
            custom_models_file=Path(self.tmp.name) / "custom_models.json")
        manager = SubagentManager(config, hub=ActivityHub(),
                                  retention=10)
        files = {}
        with manager._lock:
            for index in range(11):
                agent_id = f"child-{index:02d}"
                files[agent_id] = self._child(agent_id, age=2 * 86400 - index)
                manager._records[agent_id] = SubagentRecord(
                    id=agent_id, parent_id="root", root_id="root", depth=1,
                    goal="g", model="m", toolsets=[], status="done",
                    started=float(index))
        manager._prune_records()
        self.assertIsNone(manager.get("child-00"))
        for path in files["child-00"].values():
            self.assertFalse(path.exists(), path.name)
        self.assertIsNotNone(manager.get("child-10"))
        for path in files["child-10"].values():
            self.assertTrue(path.exists(), path.name)


if __name__ == "__main__":
    unittest.main()
