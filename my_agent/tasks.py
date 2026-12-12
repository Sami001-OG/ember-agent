"""Background agent tasks and lightweight scheduled prompts."""


from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable


TaskRunner = Callable[..., str]


class TaskCapacityError(RuntimeError):
    """Background work was not accepted; callers may retry later."""


class BackgroundLane:
    """Bounded FIFO shared by agents in one process, not by foreground turns."""

    def __init__(self, workers: int = 4, pending: int = 64) -> None:
        self.workers = max(1, workers)
        self.pending = max(1, pending)
        self._lock = threading.Lock()
        self._running = 0
        self._queue: deque[tuple[str, Callable[[], None]]] = deque()

    def submit(self, task_id: str, run: Callable[[], None]) -> None:
        with self._lock:
            if len(self._queue) >= self.pending:
                raise TaskCapacityError("Background queue is full. Try again when a task finishes.")
            self._queue.append((task_id, run))
            if self._running < self.workers:
                self._running += 1
                try:
                    threading.Thread(target=self._drain, daemon=True).start()
                except RuntimeError:
                    self._running -= 1
                    self._queue.pop()
                    raise TaskCapacityError("Could not start a background worker.") from None

    def discard(self, task_id: str) -> bool:
        with self._lock:
            for entry in self._queue:
                if entry[0] == task_id:
                    self._queue.remove(entry)
                    return True
            return False

    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._running -= 1
                    return
                _, run = self._queue.popleft()
            try:
                run()
            except Exception:  # noqa: BLE001
                logger.exception("background worker failed")


_BACKGROUND_LANE = BackgroundLane()


@dataclass
class BackgroundTask:
    id: str
    prompt: str
    status: str = "queued"
    result: str = ""
    started: float = field(default_factory=time.monotonic)
    finished: float = 0.0
    error: str = ""
    stop: threading.Event = field(default_factory=threading.Event, repr=False)
    on_done: Callable[[str, str], None] | None = field(default=None, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "prompt": self.prompt, "status": self.status,
            "result": self.result[:200], "error": self.error,
            "elapsed": round((self.finished or time.monotonic()) - self.started, 1),
        }


class TaskManager:
    def __init__(self, runner: TaskRunner, max_tasks: int = 200, *,
                 cancellable: bool = False, lane: BackgroundLane | None = None) -> None:
        self.runner = runner
        self.cancellable = cancellable
        self.lane = lane if lane is not None else _BACKGROUND_LANE
        self.max_tasks = max(1, int(max_tasks))
        self.tasks: dict[str, BackgroundTask] = {}
        self.schedule: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.cron = None
        self._thread = threading.Thread(target=self._ticker, daemon=True)
        self._thread.start()

    def submit(self, prompt: str, on_done=None) -> str:
        task_id = uuid.uuid4().hex[:8]
        task = BackgroundTask(id=task_id, prompt=prompt, on_done=on_done)
        with self._lock:
            if self._stop.is_set():
                raise TaskCapacityError("Background tasks are closed.")
            if len(self.tasks) >= self.max_tasks:
                # Reclaim finished entries first; never silently exceed the cap
                # when every slot is still running.
                for old_id, old in list(self.tasks.items()):
                    if old.status in {"done", "failed", "cancelled"}:
                        self.tasks.pop(old_id, None)
                    if len(self.tasks) < self.max_tasks:
                        break
                if len(self.tasks) >= self.max_tasks:
                    raise TaskCapacityError(
                        f"background task limit reached ({self.max_tasks}); "
                        "wait for or cancel a running task")
            self.tasks[task_id] = task
            try:
                self.lane.submit(task_id, lambda: self._run(task))
            except TaskCapacityError:
                self.tasks.pop(task_id, None)
                raise
        return task_id

    def _run(self, task: BackgroundTask) -> None:
        with self._lock:
            start = not task.stop.is_set()
            if start:
                task.status = "running"
        result = error = ""
        if start:
            try:
                result = (self.runner(task.prompt, task.stop.is_set) if self.cancellable
                          else self.runner(task.prompt)) or ""
                if isinstance(result, str) and result.startswith("INCOMPLETE"):
                    error = result[:1000]
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
        with self._lock:
            task.finished = time.monotonic()
            if task.stop.is_set():
                task.status = "cancelled"
            else:
                task.status = "failed" if error else "done"
                task.result, task.error = str(result), error
        self._notify_done(task)

    @staticmethod
    def _notify_done(task: BackgroundTask) -> None:
        if task.on_done:
            try:
                task.on_done(task.status, task.error)
            except Exception as exc:  # noqa: BLE001
                logger.debug("swallowed exception", exc_info=exc)
                pass

    def schedule_job(self, job_id: str, prompt: str, delta: float) -> str:
        entry = {"id": f"job:{job_id}", "prompt": prompt,
                 "due": time.monotonic() + max(1.0, delta), "job_id": job_id}
        with self._lock:
            self.schedule.append(entry)
        return entry["id"]

    def schedule_in(self, prompt: str, seconds: int, every: int = 0) -> str:
        entry = {"id": uuid.uuid4().hex[:8], "prompt": prompt,
                 "due": time.monotonic() + max(1, seconds),
                 "every": max(0, every)}
        with self._lock:
            self.schedule.append(entry)
        return entry["id"]

    def cancel_schedule(self, entry_id: str) -> bool:
        with self._lock:
            before = len(self.schedule)
            self.schedule = [item for item in self.schedule
                             if item["id"] != entry_id]
            return len(self.schedule) != before

    def scheduled(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self.schedule]

    def _ticker(self) -> None:
        while not self._stop.wait(1.0):
            try:
                self._run_due()
            except Exception:  # noqa: BLE001
                logger.exception("background scheduler tick failed")

    def _run_due(self) -> None:
        now = time.monotonic()
        with self._lock:
            due = [item for item in self.schedule if item["due"] <= now]
            self.schedule = [item for item in self.schedule if item["due"] > now]
        for item in due:
            job_id = item.get("job_id")
            store = self.cron
            callback = None
            if job_id and store:
                from .cron import CronBusy
                try:
                    claimed = store.claim(job_id)
                except CronBusy:
                    # A live client owns this run. Retry later: if that client
                    # dies, its claim is recovered and this scheduler can run
                    # the job instead of dropping it until restart.
                    self._requeue(item, 30)
                    continue
                if claimed is None:
                    # Another client advanced the job (or it is disabled).
                    # Recompute the next slot instead of dropping it locally.
                    current = store.get(job_id)
                    if current and current.get("enabled"):
                        self._requeue(item, store.next_delay(current))
                    continue
                item["prompt"] = claimed[0].get("prompt") or item["prompt"]
                owners = (store.owner, f"{store.owner}:manual")
                callback = (lambda status, error, _id=job_id, _s=store,
                            _owners=owners: _s.finish(_id, status, error, owners=_owners))
                delta = claimed[1] or item.get("every")
            else:
                delta = item.get("every")
            try:
                self.submit(item["prompt"], on_done=callback)
            except TaskCapacityError:
                if job_id and store:
                    store.release(job_id,
                                  owners=(store.owner, f"{store.owner}:manual"))
                with self._lock:
                    if not self._stop.is_set():
                        item["due"] = time.monotonic() + 1
                        self.schedule.append(item)
                continue
            if not job_id:
                if delta is not None:
                    self._requeue(item, delta)
                continue
            # Recurring jobs are re-read after submission. A one-shot was
            # disabled atomically with its claim and is settled by its callback.
            job = store.get(job_id)
            if not job or not job.get("enabled"):
                continue
            next_delta = store.next_delay(job)
            if next_delta is not None:
                self._requeue(item, next_delta)

    def _requeue(self, item: dict[str, Any], delta: float | None) -> None:
        if delta is None:
            # An invalid cron expression has no next slot. Do not call max()
            # on None and take down the scheduler tick.
            return
        with self._lock:
            if not self._stop.is_set():
                item["due"] = time.monotonic() + max(1, delta)
                self.schedule.append(item)

    def clear(self) -> int:
        """Discard queued tasks and ask executing tasks to stop."""
        with self._lock:
            count = len(self.tasks) + len(self.schedule)
            tasks = [task for task in self.tasks.values() if isinstance(task, BackgroundTask)
                     and task.status in {"queued", "running", "cancelling"}]
            self.tasks.clear()
            self.schedule.clear()
            for task in tasks:
                task.stop.set()
        for task in tasks:
            if self.lane.discard(task.id):
                self._run(task)
        return count

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [task.as_dict() for task in
                    sorted(self.tasks.values(), key=lambda t: t.started, reverse=True)]

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            task = self.tasks.get(task_id)
            if not task or task.status not in {"queued", "running"}:
                return False
            task.stop.set()
            task.status = "cancelling"
        if self.lane.discard(task_id):
            self._run(task)
        return True

    def close(self) -> None:
        self._stop.set()
        self.clear()
        if getattr(self, "_thread", None) is not None:
            self._thread.join(timeout=2)

    def snapshot(self) -> dict[str, Any]:
        rows = self.list()
        return {
            "total": len(rows),
            "running": sum(1 for row in rows if row["status"] == "running"),
            "done": sum(1 for row in rows if row["status"] == "done"),
            "scheduled": len(self.schedule),
        }
