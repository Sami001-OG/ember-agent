"""Worker pool with non-blocking deadlines and explicit accounting.

Tasks run in daemon threads so a hung tool can never keep the TUI alive. The
pool waits only until the batch deadline, then reports per-task timeouts.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable


@dataclass
class Task:
    name: str
    fn: Callable[[], str]
    args_bytes: int = 0
    timeout: int = 120


@dataclass
class WorkerStats:
    admitted: int = 0
    settled: int = 0
    failed: int = 0
    cancelled: int = 0
    retained_bytes: int = 0
    wait_seconds: float = 0.0
    late: int = 0


class WorkerPool:
    """Small, bounded pool for read-only tool execution."""

    def __init__(self, max_workers: int = 4, pending_limit: int = 128,
                 retained_limit: int = 256 * 1024 * 1024,
                 cancelled: Callable[[], bool] | None = None) -> None:
        self.max_workers = max(1, max_workers)
        self.pending_limit = pending_limit
        self.retained_limit = retained_limit
        self.cancelled = cancelled
        self.stats = WorkerStats()
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []

    def run(self, tasks: Iterable[Task]) -> dict[int, str]:
        tasks = list(tasks)
        if not tasks:
            return {}
        if len(tasks) > self.pending_limit:
            raise RuntimeError("worker pool overloaded: too many pending tasks")
        retained = sum(task.args_bytes for task in tasks)
        if retained > self.retained_limit:
            raise RuntimeError("worker pool overloaded: retained input too large")
        with self._lock:
            self.stats.admitted += len(tasks)
            self.stats.retained_bytes += retained
        started = time.monotonic()
        deadlines = [started + task.timeout for task in tasks]
        deadline = max(deadlines)
        results: dict[int, str] = {}
        result_lock = threading.Lock()
        done = threading.Event()
        slots = threading.BoundedSemaphore(min(self.max_workers, len(tasks)))

        def timeout_value(task: Task) -> str:
            return json.dumps({
                "error": f"Worker timed out after {task.timeout}s",
                "timeout": task.timeout,
            })

        def settle(index: int, value: str, counter: str) -> None:
            with result_lock, self._lock:
                if index in results:
                    self.stats.late += 1
                    return
                results[index] = value
                setattr(self.stats, counter, getattr(self.stats, counter) + 1)

        def worker(index: int, task: Task) -> None:
            try:
                acquired = slots.acquire(
                    timeout=max(0.0, deadlines[index] - time.monotonic()))
                if not acquired:
                    settle(index, timeout_value(task), "failed")
                    return
                try:
                    with result_lock:
                        if index in results:
                            return
                    if time.monotonic() >= deadlines[index]:
                        settle(index, timeout_value(task), "failed")
                        return
                    if self.cancelled and self.cancelled():
                        settle(index, json.dumps({"error": "cancelled", "cancelled": True}),
                               "cancelled")
                        return
                    try:
                        value = task.fn()
                        counter = "settled"
                    except Exception as exc:  # noqa: BLE001
                        value = json.dumps({"error": f"Tool failed: {type(exc).__name__}: {exc}"})
                        counter = "failed"
                    if time.monotonic() >= deadlines[index]:
                        value, counter = timeout_value(task), "failed"
                    settle(index, value, counter)
                finally:
                    slots.release()
            finally:
                done.set()

        for index, task in enumerate(tasks):
            threading.Thread(target=worker, args=(index, task), daemon=True,
                             name=f"worker-{task.name}").start()

        while len(results) < len(tasks) and time.monotonic() < deadline:
            if self.cancelled and self.cancelled():
                for index, task in enumerate(tasks):
                    if index not in results:
                        settle(index, json.dumps({
                            "error": "cancelled", "cancelled": True,
                        }), "cancelled")
                break
            now = time.monotonic()
            for index, task in enumerate(tasks):
                if index not in results and deadlines[index] <= now:
                    settle(index, timeout_value(task), "failed")
            done.wait(0.01)
            done.clear()
        with result_lock, self._lock:
            for index, task in enumerate(tasks):
                if index not in results:
                    results[index] = timeout_value(task)
                    self.stats.failed += 1
            self.stats.retained_bytes -= retained
            self.stats.wait_seconds += time.monotonic() - started
            self._events.append({
                "at": round(time.monotonic(), 3), "tasks": len(tasks),
                "workers": min(self.max_workers, len(tasks)),
                "retained_bytes": retained,
            })
        return results

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self.stats.__dict__,
                "pending": max(0, self.stats.admitted - self.stats.settled
                               - self.stats.failed - self.stats.cancelled),
                "recent": self._events[-5:],
            }
