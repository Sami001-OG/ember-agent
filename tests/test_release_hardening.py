"""Production regressions for runtime and session ownership."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from my_agent.cron import CronBusy, CronStore
from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.session import (Session, SessionConflictError, WorkspaceConflictError,
                              workspace_turn)
from my_agent.usage_ledger import (archive_segments, record_turn, session_spend,
                                   summarize)
from my_agent.tasks import BackgroundLane, TaskCapacityError, TaskManager
from my_agent.workers import Task, WorkerPool


class RetentionTests(unittest.TestCase):
    def test_retention_skips_active_turn_then_removes_traces_but_not_locks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            older = Session.new(root, "old")
            older.append({"role": "user", "content": "keep while active"})
            trace = older.path.with_suffix(".trace.jsonl.1")
            trace.write_text("record", encoding="utf-8")
            old_time = time.time() - 100
            os.utime(older.path, (old_time, old_time))
            new = Session.new(root, "new")
            new.append({"role": "user", "content": "most recent"})
            with older.turn():
                self.assertEqual(Session.prune(root, max_count=1), {"removed": 0, "kept": 2})
                self.assertTrue(older.path.exists())
                with self.assertRaises(SessionConflictError):
                    older.delete()
            self.assertEqual(Session.prune(root, max_count=1), {"removed": 1, "kept": 1})
            self.assertFalse(trace.exists())
            self.assertTrue(older.path.with_suffix(".lock").exists())
            self.assertTrue(older.path.with_suffix(".turn.lock").exists())

    def test_retention_does_not_delete_a_session_updated_during_the_scan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = Session.new(root, "old")
            session.append({"role": "user", "content": "original"})
            old_time = time.time() - 2 * 86400
            os.utime(session.path, (old_time, old_time))
            scan = Session.list

            def concurrently_update(directory):
                rows = scan(directory)
                session.append({"role": "assistant", "content": "new message"})
                return rows

            with patch.object(Session, "list", side_effect=concurrently_update):
                self.assertEqual(Session.prune(root, days=1), {"removed": 0, "kept": 1})
            self.assertEqual(len(Session.load(root, session.id).messages), 2)


class BackgroundTests(unittest.TestCase):
    def test_shared_capacity_queue_and_running_cancellation(self) -> None:
        lane = BackgroundLane(workers=1, pending=1)
        started, observed_cancel, release, finished = (threading.Event() for _ in range(4))

        def runner(prompt, cancelled):
            started.set()
            # Wait for the test's cancel call, then deliberately keep the
            # slot occupied while cleanup runs.
            if release.wait(5) and cancelled():
                observed_cancel.set()
            return "INCOMPLETE: cancelled"

        active = TaskManager(runner, lane=lane, cancellable=True)
        executed = []
        other = TaskManager(lambda prompt: executed.append(prompt) or "done", lane=lane)
        self.addCleanup(active.close)
        self.addCleanup(other.close)
        self.addCleanup(release.set)
        task = active.submit("long task", on_done=lambda *_: finished.set())
        self.assertTrue(started.wait(5))
        dropped = other.submit("do not execute")
        with self.assertRaises(TaskCapacityError):
            other.submit("queue is full")
        self.assertTrue(other.cancel(dropped))
        queued_done = threading.Event()
        other.submit("run after cleanup", on_done=lambda *_: queued_done.set())
        self.assertTrue(active.cancel(task))
        self.assertEqual(active.list()[0]["status"], "cancelling")
        self.assertEqual(executed, [])
        release.set()
        self.assertTrue(finished.wait(5))
        self.assertTrue(observed_cancel.is_set())
        self.assertTrue(queued_done.wait(5))
        self.assertEqual(executed, ["run after cleanup"])
        self.assertEqual(active.list()[0]["status"], "cancelled")

    def test_due_job_is_deferred_when_capacity_is_full(self) -> None:
        manager = TaskManager(lambda prompt: "done")
        self.addCleanup(manager.close)
        scheduled = manager.schedule_in("scheduled", 60)
        manager.schedule[0]["due"] = 0
        with patch.object(manager, "submit", side_effect=TaskCapacityError("busy")):
            manager._run_due()
        self.assertEqual(manager.scheduled()[0]["id"], scheduled)
        self.assertGreater(manager.scheduled()[0]["due"], time.monotonic())

    def test_late_worker_exception_cannot_replace_returned_timeout(self) -> None:
        release = threading.Event()
        worker = []

        def work():
            worker.append(threading.current_thread())
            release.wait(5)
            raise RuntimeError("late failure")

        pool = WorkerPool(max_workers=1)
        try:
            result = pool.run([Task(name="late", fn=work, timeout=0.25)])
            self.assertIn("timed out", result[0])
        finally:
            release.set()
        self.assertTrue(worker)
        worker[0].join(5)
        self.assertNotIn("late failure", result[0])
        self.assertEqual(pool.stats.late, 1)


class WorkspaceLeaseTests(unittest.TestCase):
    def test_workspace_is_single_writer_across_instances(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with workspace_turn(root / "project", root / "state"):
                with self.assertRaises(WorkspaceConflictError):
                    with workspace_turn(root / "project", root / "state"):
                        pass

    def test_stale_owner_sidecar_does_not_block_forever(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "state" / ".workspace"
            state.mkdir(parents=True)
            import hashlib
            identity = hashlib.sha256(str((root / "project").resolve()).encode()).hexdigest()[:24]
            (state / f"{identity}.owner").write_text("pid=999999 since=old", encoding="utf-8")
            with workspace_turn(root / "project", root / "state"):
                self.assertTrue((state / f"{identity}.owner").exists())
            self.assertFalse((state / f"{identity}.owner").exists())

    def test_undo_and_rewind_are_guarded_by_the_workspace_lease(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = Config(workdir=root / "project", session_dir=root / "state")
            fake = SimpleNamespace(config=config)
            with workspace_turn(config.workdir, config.session_dir):
                self.assertIn("Another Ember",
                              Agent._guard_workspace(fake, lambda: "changed"))
                self.assertIn("Another Ember",
                              Agent._guard_workspace(fake, lambda: "rewound"))

    def test_wait_allows_background_work_to_queue_behind_a_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holding, release = threading.Event(), threading.Event()
            errors: list[Exception] = []

            def hold() -> None:
                try:
                    with workspace_turn(root / "project", root / "state"):
                        holding.set()
                        release.wait(0.3)
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            thread = threading.Thread(target=hold, daemon=True)
            thread.start()
            self.assertTrue(holding.wait(5))
            started = time.monotonic()
            with workspace_turn(root / "project", root / "state", wait=3):
                self.assertGreaterEqual(time.monotonic() - started, 0.08)
            release.set()
            thread.join(5)
            self.assertFalse(errors)


class ScheduledOwnershipTests(unittest.TestCase):
    def test_claim_is_exclusive_and_expiry_recovers_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cron.json"
            first, second = CronStore(path), CronStore(path)
            job = first.add("run once", 300)
            claimed = first.claim(job["id"])
            self.assertEqual(claimed[1], 300)
            with self.assertRaises(CronBusy):
                second.claim(job["id"])
            # The original claimant keeps its ownership; a different process
            # cannot settle it or silently replace it with a regular claim.
            self.assertTrue(first.finish(job["id"], "done"))
            self.assertEqual(second.get(job["id"])["run_count"], 1)

    @unittest.skipIf(os.name == "nt", "PID liveness uses lease expiry on Windows")
    def test_dead_client_lease_is_recovered_as_interrupted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cron.json"
            first = CronStore(path)
            job = first.add("recover", 300)
            first.claim(job["id"])
            data = __import__("json").loads(path.read_text(encoding="utf-8"))
            data[0]["lease_until"] = "2000-01-01T00:00:00+00:00"
            path.write_text(__import__("json").dumps(data), encoding="utf-8")
            restarted = CronStore(path)
            recovered = restarted.get(job["id"])
            self.assertEqual(recovered["last_status"], "interrupted")
            self.assertEqual(recovered["lease_owner"], "")
            self.assertGreater(restarted.next_delay(recovered), 0)

    def test_disabled_and_missing_jobs_never_stage_unrelated_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cron.json"
            first, second = CronStore(path), CronStore(path)
            job = first.add("disabled", 300)
            first.set_enabled(job["id"], False)
            self.assertIsNone(second.claim(job["id"]))
            self.assertFalse(second.remove("missing"))
            added = second.add("second", 600)
            self.assertTrue(first.get(added["id"]) is not None)
            self.assertEqual(len(first.list()), 2)

    @unittest.skipIf(os.name == "nt", "PID liveness uses lease expiry on Windows")
    def test_dead_local_pid_with_future_lease_is_recovered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cron.json"
            store = CronStore(path)
            job = store.add("dead", 300)
            import json
            import socket
            data = json.loads(path.read_text(encoding="utf-8"))
            data[0]["lease_owner"] = "dead"
            data[0]["claimed_by"] = f"{socket.gethostname()}:999999:dead"
            data[0]["lease_until"] = "2999-01-01T00:00:00+00:00"
            path.write_text(json.dumps(data), encoding="utf-8")
            restarted = CronStore(path)
            self.assertEqual(restarted.get(job["id"])["last_status"], "interrupted")
            self.assertEqual(restarted.get(job["id"])["lease_owner"], "")

    def test_interval_job_is_not_run_again_before_its_next_slot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CronStore(Path(tmp) / "cron.json")
            job = store.add("short", 1)
            self.assertTrue(store.claim(job["id"]))
            store.finish(job["id"], "done")
            self.assertGreater(store.next_delay(store.get(job["id"])), 0)
            self.assertIsNone(store.claim(job["id"]))
            time.sleep(1.1)
            self.assertTrue(store.claim(job["id"]))

    def test_release_drops_a_claim_without_counting_a_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CronStore(Path(tmp) / "cron.json")
            job = store.add("capacity", 300)
            self.assertTrue(store.claim(job["id"]))
            self.assertTrue(store.release(job["id"]))
            current = store.get(job["id"])
            self.assertEqual(current["run_count"], 0)
            self.assertEqual(current["lease_owner"], "")
            self.assertTrue(store.claim(job["id"]))

    def test_cron_schedule_has_a_finite_next_delay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CronStore(Path(tmp) / "cron.json")
            job = store.add("daily", cron="0 9 * * *", tz="Asia/Dhaka")
            delay = store.next_delay(job)
            self.assertIsNotNone(delay)
            self.assertGreater(delay, 0)
            self.assertLessEqual(delay, 86400)

    def test_manual_run_is_the_only_live_claim_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cron.json"
            owner, operator = CronStore(path), CronStore(path)
            job = owner.add("override", 300)
            self.assertTrue(owner.claim(job["id"]))
            with self.assertRaises(CronBusy):
                operator.claim(job["id"])
            self.assertTrue(operator.claim_manual(job["id"]))
            self.assertFalse(owner.finish(job["id"], "stale"))
            self.assertTrue(operator.finish(job["id"], "done"))
            self.assertEqual(owner.get(job["id"])["run_count"], 1)

    def test_one_shot_is_disabled_at_claim_and_settled_by_its_owner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cron.json"
            store = CronStore(path)
            job = store.add("once", once=True)
            claimed = store.claim(job["id"])
            self.assertTrue(claimed)
            self.assertFalse(store.get(job["id"])["enabled"])
            self.assertTrue(store.finish(job["id"], "done"))
            self.assertEqual(store.get(job["id"])["run_count"], 1)
            self.assertIsNone(store.claim(job["id"]))


class LedgerArchiveTests(unittest.TestCase):
    def test_archiving_preserves_totals_and_session_spend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "state"
            archive = root / "archive"
            with patch.dict(os.environ, {"AGENT_STATE_DIR": str(state),
                                         "EMBER_USAGE_ARCHIVE_DIR": str(archive)}):
                config = Config(workdir=root / "workspace",
                                session_dir=root / "sessions")
                record_turn(config, "old", "openai/gpt-4.1",
                            {"provider_cost_usd": 0.5}, 1)
                active = state / "usage.jsonl"
                closed = state / "usage-2026-01.jsonl"
                active.rename(closed)
                os.utime(closed, (0, 0))
                record_turn(config, "new", "openai/gpt-4.1",
                            {"provider_cost_usd": 0.7}, 1)
                self.assertEqual(archive_segments(config, archive, 0), 1)
                self.assertTrue((archive / "usage-2026-01.jsonl").exists())
                self.assertTrue(active.exists())
                self.assertAlmostEqual(summarize(config)["totals"]["cost"], 1.2)
                spend, complete = session_spend(config, "old", [])
                self.assertAlmostEqual(spend, 0.5)
                self.assertTrue(complete)


class SchedulerOwnershipTests(unittest.TestCase):
    def test_due_scheduler_defers_a_claim_owned_by_another_client(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cron.json"
            owner, other = CronStore(path), CronStore(path)
            job = owner.add("owned", 300)
            self.assertTrue(owner.claim(job["id"]))
            executed: list[str] = []
            manager = TaskManager(lambda prompt: executed.append(prompt) or "ok")
            self.addCleanup(manager.close)
            manager.cron = other
            manager.schedule_job(job["id"], job["prompt"], 0)
            manager.schedule[0]["due"] = 0
            manager._run_due()
            self.assertEqual(executed, [])
            self.assertTrue(manager.scheduled())

    def test_due_scheduler_does_not_rerun_an_advanced_job(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CronStore(Path(tmp) / "cron.json")
            job = store.add("advanced", 300)
            self.assertTrue(store.claim(job["id"]))
            store.finish(job["id"], "done")
            executed: list[str] = []
            manager = TaskManager(lambda prompt: executed.append(prompt) or "ok")
            self.addCleanup(manager.close)
            manager.cron = store
            manager.schedule_job(job["id"], job["prompt"], 0)
            manager.schedule[0]["due"] = 0
            manager._run_due()
            self.assertEqual(executed, [])
            self.assertTrue(manager.scheduled())
