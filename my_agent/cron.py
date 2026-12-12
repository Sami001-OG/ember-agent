"""Durable recurring prompts, persisted per session (OpenClaw / Hermes cron)."""

from __future__ import annotations

import json
import os
import socket
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .cron_expr import next_run
from .session import LOCK_EX, _file_lock, _fsync_directory
from .tools.common import preserve_corrupt

LEASE_SECONDS = 6 * 3600
MIN_LEASE_SECONDS = 3600


class CronBusy(RuntimeError):
    """A live client owns this scheduled run."""


class _NoChange(Exception):
    """The callback declined to write; its payload is the return value."""


class CronStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.owner = uuid.uuid4().hex[:8]
        self.identity = f"{socket.gethostname()}:{os.getpid()}:{self.owner}"
        self.jobs: list[dict[str, Any]] = []
        self._load()
        # A live claim blocks duplicates. A dead local process is detected by
        # PID immediately; a remote/hung one is released when its lease ends.
        self.recover_expired()

    def _load(self) -> None:
        self.jobs = []
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeError):
                preserve_corrupt(self.path)
                return
            except OSError:
                return
            if not isinstance(data, list):
                preserve_corrupt(self.path)
                return
            self.jobs = [job for job in data if self._valid_job(job)]

    @staticmethod
    def _valid_job(job: Any) -> bool:
        return (isinstance(job, dict) and isinstance(job.get("id"), str)
                and bool(job["id"]) and isinstance(job.get("prompt"), str)
                and isinstance(job.get("schedule", {}), dict))

    def refresh(self) -> None:
        with _file_lock(self.path.with_suffix(".lock"), LOCK_EX):
            self._load()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(
            f"{self.path.name}.{uuid.uuid4().hex[:8]}.tmp")
        fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(self.jobs, ensure_ascii=False, indent=2))
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(self.path)
        _fsync_directory(self.path.parent)

    def _mutate(self, operation: Callable[[], Any]) -> Any:
        """Reload under a cross-process lock so one store can't erase another.

        Callbacks stage changes in memory. The mutation is saved if they
        return normally; read-only callbacks raise ``_NoChange``.
        """
        with _file_lock(self.path.with_suffix(".lock"), LOCK_EX):
            self._load()
            try:
                result = operation()
            except _NoChange as stop:
                return stop.args[0] if stop.args else None
            self._save()
            return result

    @staticmethod
    def _seconds_until(value: str) -> float | None:
        if not value:
            return None
        try:
            return (datetime.fromisoformat(value) - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            return None

    def _claimed_by_alive(self, job: dict[str, Any]) -> bool:
        claimed = str(job.get("claimed_by") or "")
        host, _, rest = claimed.partition(":")
        pid_text = rest.partition(":")[0]
        if host != socket.gethostname() or not pid_text.isdigit():
            # Remote claim: only the wall-clock lease can decide liveness.
            return True
        if os.name == "nt":
            # Portable on Windows only through the lease expiry fallback.
            return True
        try:
            os.kill(int(pid_text), 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True
        return True

    @staticmethod
    def _lease_seconds(job: dict[str, Any], delta: float | None) -> float:
        if (job.get("schedule") or {}).get("type") == "once":
            return LEASE_SECONDS
        # Long enough for a slow turn, with an upper bound so a hung client
        # cannot block the job forever.
        return min(LEASE_SECONDS,
                   max(MIN_LEASE_SECONDS, float(delta or 0) * 1.5))

    def _live_owner(self, job: dict[str, Any]) -> str:
        owner = str(job.get("lease_owner") or "")
        if not owner or not self._claimed_by_alive(job):
            return ""
        remaining = self._seconds_until(str(job.get("lease_until") or ""))
        return owner if remaining is None or remaining > 0 else ""

    @staticmethod
    def _last_run(job: dict[str, Any]) -> datetime | None:
        value = job.get("last_run")
        if not isinstance(value, str) or not value:
            return None
        try:
            last = datetime.fromisoformat(value)
        except ValueError:
            return None
        return last if last.tzinfo is not None else last.replace(tzinfo=timezone.utc)

    def _due_state(self, job: dict[str, Any]) -> tuple[bool, float]:
        """Return (is_due, seconds until the next intended run).

        The local scheduler clocks are independent. Without this check, a
        second client's timer could run a job twice in a row even though the
        durable claim prevents them from overlapping.
        """
        schedule = job.get("schedule") or {}
        kind = schedule.get("type") or ("interval" if job.get("seconds") else "once")
        last = self._last_run(job)
        if last is None or kind == "once":
            return True, 0.0
        if kind == "interval":
            target = last + timedelta(
                seconds=max(1, int(schedule.get("seconds") or job.get("seconds") or 60)))
            remaining = (target - datetime.now(timezone.utc)).total_seconds()
            return remaining <= 0, remaining
        if kind == "cron":
            expression = str(schedule.get("expression") or "")
            zone_name = str(schedule.get("timezone") or "")
            try:
                zone = ZoneInfo(zone_name) if zone_name else None
            except ZoneInfoNotFoundError:
                zone = None
            # Match due_delta's local-time semantics when no zone is set.
            after = last.astimezone(zone) if zone else last.astimezone()
            now = datetime.now(zone) if zone else datetime.now().astimezone()
            try:
                target = next_run(expression, after=after, tz=zone_name)
            except ValueError:
                target = None
            if target is None:
                return True, 0.0
            remaining = (target - now).total_seconds()
            return remaining <= 0, remaining
        return True, 0.0

    def next_delay(self, job: dict[str, Any]) -> float | None:
        due, remaining = self._due_state(job)
        if due:
            return due_delta(job)
        return max(1.0, remaining)

    def _claim(self, job_id: str, owners: tuple[str, ...], *, force: bool = False
               ) -> tuple[dict[str, Any], float] | None:
        def operation() -> tuple[dict[str, Any], float] | None:
            job = next((item for item in self.jobs if item.get("id") == job_id), None)
            if not job or not job.get("enabled"):
                raise _NoChange(None)
            if not force and not self._due_state(job)[0]:
                raise _NoChange(None)
            live = self._live_owner(job)
            if live and not force:
                # A live claim is busy even for the same store: otherwise a
                # second timer tick could start a duplicate run and overwrite
                # the first run's lease.
                raise CronBusy(
                    "Scheduled job is already claimed by another Ember client "
                    f"until {job.get('lease_until') or 'its run ends'}")
            delta = due_delta(job)
            if not force and delta is None:
                raise _NoChange(None)
            if not live and job.get("lease_owner"):
                # Clear a stale claim in the same atomic write.
                job["lease_owner"] = ""
                job["lease_until"] = ""
            if (job.get("schedule") or {}).get("type") == "once":
                # Disable a one-shot atomically with its claim. A crash before
                # the turn begins then cannot replay it on the next startup.
                job["enabled"] = False
            job["lease_owner"] = owners[0]
            job["lease_until"] = datetime.fromtimestamp(
                datetime.now(timezone.utc).timestamp()
                + self._lease_seconds(job, delta), timezone.utc).isoformat()
            job["claimed_by"] = self.identity
            return dict(job), float(delta or 0)
        try:
            return self._mutate(operation)
        except _NoChange as stop:
            return stop.args[0] if stop.args else None

    def claim(self, job_id: str) -> tuple[dict[str, Any], float] | None:
        return self._claim(job_id, (self.owner,))

    def claim_manual(self, job_id: str) -> tuple[dict[str, Any], float] | None:
        owner = f"{self.owner}:manual"
        # An explicit `/cron run` is the sole override for a live lease.
        return self._claim(job_id, (self.owner, owner), force=True)

    def finish(self, job_id: str, status: str, error: str = "", *,
               owners: tuple[str, ...] | None = None) -> bool:
        allowed = set(owners or (self.owner, f"{self.owner}:manual"))

        def operation() -> bool:
            job = next((item for item in self.jobs if item.get("id") == job_id), None)
            if not job or str(job.get("lease_owner") or "") not in allowed:
                raise _NoChange(False)
            job["run_count"] = int(job.get("run_count") or 0) + 1
            job["last_status"] = status
            job["last_error"] = error[:300]
            job["last_run"] = datetime.now(timezone.utc).isoformat()
            job["lease_owner"] = ""
            job["lease_until"] = ""
            job["claimed_by"] = self.identity
            return True
        try:
            return self._mutate(operation)
        except _NoChange as stop:
            return bool(stop.args[0])

    def release(self, job_id: str, *,
                owners: tuple[str, ...] | None = None) -> bool:
        """Drop a claim without recording a run (used when capacity is full)."""
        allowed = set(owners or (self.owner, f"{self.owner}:manual"))

        def operation() -> bool:
            job = next((item for item in self.jobs if item.get("id") == job_id), None)
            if not job or str(job.get("lease_owner") or "") not in allowed:
                raise _NoChange(False)
            # Capacity/lease deferral is not a run. A one-shot disabled at
            # claim must be runnable again; only a claimed crash is consumed.
            if (job.get("schedule") or {}).get("type") == "once":
                job["enabled"] = True
            job["lease_owner"] = ""
            job["lease_until"] = ""
            job["claimed_by"] = self.identity
            return True
        try:
            return self._mutate(operation)
        except _NoChange as stop:
            return bool(stop.args[0])

    def record(self, job_id: str, status: str, error: str = "") -> None:
        """Legacy outcome for a run that did not take a claim."""
        def operation() -> bool:
            job = next((item for item in self.jobs if item.get("id") == job_id), None)
            if not job:
                raise _NoChange(False)
            job["run_count"] = int(job.get("run_count") or 0) + 1
            job["last_status"] = status
            job["last_error"] = error[:300]
            job["last_run"] = datetime.now(timezone.utc).isoformat()
            return True
        try:
            self._mutate(operation)
        except _NoChange:
            pass

    def recover_expired(self) -> int:
        def operation() -> int:
            recovered = 0
            for job in self.jobs:
                if not job.get("lease_owner"):
                    continue
                remaining = self._seconds_until(str(job.get("lease_until") or ""))
                dead = not self._claimed_by_alive(job)
                if remaining is not None and remaining > 0 and not dead:
                    continue
                job["lease_owner"] = ""
                job["lease_until"] = ""
                job["claimed_by"] = self.identity
                job["last_status"] = "interrupted"
                job["last_error"] = (
                    "Previous client stopped before it recorded a result; "
                    "the claim was recovered once.")
                job["last_run"] = datetime.now(timezone.utc).isoformat()
                recovered += 1
            if not recovered:
                raise _NoChange(0)
            return recovered
        try:
            return self._mutate(operation)
        except _NoChange as stop:
            return int(stop.args[0] if stop.args else 0)

    def add(self, prompt: str, seconds: int = 0, cron: str = "",
            tz: str = "", once: bool = False) -> dict[str, Any]:
        schedule: dict[str, Any] = {"type": "interval" if not (cron or once)
                                    else "cron" if cron else "once"}
        if seconds:
            schedule["seconds"] = max(1, int(seconds))
        if cron:
            schedule["expression"] = cron
        if tz:
            schedule["timezone"] = tz
        job = {
            "id": uuid.uuid4().hex[:8], "prompt": prompt,
            "schedule": schedule, "seconds": max(0, int(seconds)),
            "enabled": True, "created": datetime.now(timezone.utc).isoformat(),
            "run_count": 0, "last_status": "", "last_error": "", "last_run": "",
            "lease_owner": "", "lease_until": "", "claimed_by": "",
        }
        with _file_lock(self.path.with_suffix(".lock"), LOCK_EX):
            self._load()
            self.jobs.append(job)
            self._save()
        return dict(job)

    def list(self) -> list[dict[str, Any]]:
        return list(self.jobs)

    def get(self, job_id: str) -> dict[str, Any] | None:
        self.refresh()
        return next((job for job in self.jobs if job["id"] == job_id), None)

    def set_enabled(self, job_id: str, enabled: bool) -> bool:
        def operation() -> bool:
            job = next((item for item in self.jobs if item.get("id") == job_id), None)
            if not job:
                raise _NoChange(False)
            job["enabled"] = enabled
            return True
        try:
            return self._mutate(operation)
        except _NoChange as stop:
            return bool(stop.args[0])

    def set_timezone(self, job_id: str, zone: str) -> bool:
        def operation() -> bool:
            job = next((item for item in self.jobs if item.get("id") == job_id), None)
            if not job:
                raise _NoChange(False)
            job.setdefault("schedule", {})["timezone"] = zone
            return True
        try:
            return self._mutate(operation)
        except _NoChange as stop:
            return bool(stop.args[0])

    def remove(self, job_id: str) -> bool:
        def operation() -> bool:
            before = len(self.jobs)
            self.jobs = [job for job in self.jobs if job["id"] != job_id]
            if len(self.jobs) == before:
                raise _NoChange(False)
            return True
        try:
            return self._mutate(operation)
        except _NoChange as stop:
            return bool(stop.args[0])

    def clear(self) -> None:
        def operation() -> None:
            self.jobs = []
        self._mutate(operation)


def due_delta(job: dict[str, Any]) -> float | None:
    """Seconds until the next run, or None if the job cannot be scheduled."""
    schedule = job.get("schedule") or {}
    kind = schedule.get("type") or ("interval" if job.get("seconds") else "once")
    if kind == "once":
        return float(schedule.get("seconds") or job.get("seconds") or 60)
    if kind == "interval":
        return float(schedule.get("seconds") or job.get("seconds") or 60)
    if kind == "cron":
        expression = str(schedule.get("expression") or "")
        zone_name = str(schedule.get("timezone") or "")
        try:
            now = datetime.now(ZoneInfo(zone_name)) if zone_name else datetime.now()
        except ZoneInfoNotFoundError:
            now = datetime.now()
        try:
            target = next_run(expression, after=now, tz=zone_name)
        except ValueError:
            return None
        if target is None:
            return None
        if target.tzinfo is not None and now.tzinfo is None:
            now = now.replace(tzinfo=target.tzinfo)
        elif target.tzinfo is None and now.tzinfo is not None:
            now = now.replace(tzinfo=None)
        return max(1.0, (target - now).total_seconds())
    return None
