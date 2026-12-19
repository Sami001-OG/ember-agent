"""Thread-safe hierarchical activity events and per-agent lineage.

Replaces process-wide delegation counters with explicit lineage: every
agent carries an immutable :class:`AgentLineage` (own id, parent id, root
id, depth). *Siblings* share a depth and never block each other; only a
child whose depth would exceed the configured maximum is refused. Events
published here feed the TUI activity bar/panel and any other subscriber
without ever writing to the terminal directly.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable

from .safety import scrub

logger = logging.getLogger(__name__)

_SENSITIVE_KEY_PARTS = ("api_key", "apikey", "token", "secret", "password",
                        "authorization", "credential", "cookie")
_MAX_TEXT = 4000


def _clean(value: Any, depth: int = 0) -> Any:
    if isinstance(value, str):
        return scrub(value)[:_MAX_TEXT]
    if isinstance(value, dict):
        if depth > 3:
            return {}
        out: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key).lower()
            if any(part in name for part in _SENSITIVE_KEY_PARTS):
                out[key] = "***REDACTED***"
            else:
                out[key] = _clean(item, depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [_clean(item, depth + 1) for item in list(value)[:20]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return scrub(str(value))[:_MAX_TEXT]


@dataclass(frozen=True)
class AgentLineage:
    agent_id: str
    parent_id: str | None
    root_id: str
    depth: int

    @classmethod
    def root(cls, agent_id: str | None = None) -> "AgentLineage":
        own = agent_id or uuid.uuid4().hex[:12]
        return cls(agent_id=own, parent_id=None, root_id=own, depth=0)

    def child(self, agent_id: str | None = None) -> "AgentLineage":
        return AgentLineage(agent_id=agent_id or uuid.uuid4().hex[:12],
                            parent_id=self.agent_id, root_id=self.root_id,
                            depth=self.depth + 1)

    def as_dict(self) -> dict[str, Any]:
        return {"agent_id": self.agent_id, "parent_id": self.parent_id,
                "root_id": self.root_id, "depth": self.depth}


_CURRENT: ContextVar[AgentLineage | None] = ContextVar(
    "ember_current_lineage", default=None)


def current_lineage() -> AgentLineage | None:
    return _CURRENT.get()


def set_lineage(lineage: AgentLineage | None) -> Any:
    return _CURRENT.set(lineage)


def reset_lineage(token: Any) -> None:
    _CURRENT.reset(token)


@dataclass
class ActivityEvent:
    seq: int
    kind: str
    agent_id: str
    parent_id: str | None
    root_id: str
    depth: int
    label: str
    data: dict[str, Any]
    at: float = field(default_factory=time.time)
    monotonic: float = field(default_factory=time.monotonic)

    def as_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "kind": self.kind, "agent_id": self.agent_id,
                "parent_id": self.parent_id, "root_id": self.root_id,
                "depth": self.depth, "label": self.label, "data": self.data,
                "at": self.at}


class ActivityHub:
    """Bounded, lock-guarded event bus plus derived shell state."""

    def __init__(self, max_events: int = 4000, retention: int = 200) -> None:
        self._lock = threading.Lock()
        self._events: deque[ActivityEvent] = deque(maxlen=max(100, int(max_events)))
        self._seq = 0
        self._subscribers: dict[int, Callable[[ActivityEvent], None]] = {}
        self._shells: dict[str, dict[str, Any]] = {}
        self._shell_cancels: dict[str, threading.Event] = {}
        self._shell_seq: dict[tuple[str, str], int] = {}
        self._changes: list[dict[str, Any]] = []
        self.retention = max(10, int(retention))

    # -- events -------------------------------------------------------- #
    def publish(self, kind: str, lineage: AgentLineage | None = None,
                label: str = "", **data: Any) -> ActivityEvent:
        where = lineage or current_lineage() or AgentLineage.root("hub")
        cleaned: dict[str, Any] = {key: _clean(value) for key, value in data.items()}
        with self._lock:
            self._seq += 1
            event = ActivityEvent(
                seq=self._seq, kind=str(kind), agent_id=where.agent_id,
                parent_id=where.parent_id, root_id=where.root_id,
                depth=where.depth, label=scrub(str(label))[:500], data=cleaned)
            self._events.append(event)
            self._track_shell(event)
            subscribers = list(self._subscribers.values())
        for callback in subscribers:
            try:
                callback(event)
            except Exception as exc:  # noqa: BLE001
                logger.debug("activity subscriber failed", exc_info=exc)
        return event

    def subscribe(self, callback: Callable[[ActivityEvent], None]) -> Callable[[], None]:
        token = uuid.uuid4().hex
        with self._lock:
            self._subscribers[token] = callback

        def unsubscribe() -> None:
            with self._lock:
                self._subscribers.pop(token, None)

        return unsubscribe

    def recent(self, limit: int = 100) -> list[ActivityEvent]:
        with self._lock:
            return list(self._events)[-max(1, int(limit)):]

    # -- shell state --------------------------------------------------- #
    def new_shell_cancel(self, shell_id: str) -> threading.Event:
        event = threading.Event()
        with self._lock:
            self._shell_cancels[shell_id] = event
        return event

    def cancel_shell(self, shell_id: str) -> bool:
        with self._lock:
            event = self._shell_cancels.get(shell_id)
            record = self._shells.get(shell_id)
        if event is not None:
            event.set()
        if record is not None:
            return True
        return event is not None

    def release_shell_cancel(self, shell_id: str) -> None:
        """Drop a finished shell's cancellation handle (retention hygiene)."""
        with self._lock:
            self._shell_cancels.pop(shell_id, None)
            self._shell_seq = {key: value for key, value in self._shell_seq.items()
                               if key[0] != shell_id}

    def bar_summary(self) -> tuple[set[str], int]:
        """Only the IDs needed for deduplication and the retained change count."""
        with self._lock:
            running = {s["id"] for s in self._shells.values() if s["status"] == "running"}
            return running, len(self._changes)

    def list_changes(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._changes]

    def _track_shell(self, event: ActivityEvent) -> None:
        if event.kind == "change.recorded":
            self._changes.append({
                "path": str(event.data.get("path") or ""),
                "action": str(event.data.get("action") or "changed"),
                "added": event.data.get("added") or 0,
                "removed": event.data.get("removed") or 0,
                "agent_id": event.agent_id, "at": event.monotonic,
            })
            del self._changes[:-self.retention]
            return
        if not event.kind.startswith("shell"):
            return
        shell_id = str(event.data.get("shell_id") or "")
        if not shell_id:
            return
        record = self._shells.setdefault(shell_id, {
            "id": shell_id, "command": "", "status": "running",
            "exit_code": None, "elapsed": 0.0, "stdout": "", "stderr": "",
            "agent_id": event.agent_id, "started": event.monotonic,
        })
        data = event.data
        if data.get("command"):
            record["command"] = str(data["command"])[:500]
        if event.kind == "shell.output":
            for stream in ("stdout", "stderr"):
                chunk = str(data.get(stream) or "")
                if not chunk:
                    continue
                seq = data.get("seq")
                if isinstance(seq, int):
                    key = (shell_id, stream)
                    if seq <= self._shell_seq.get(key, 0):
                        continue  # duplicate/redelivered chunk
                    self._shell_seq[key] = seq
                record[stream] = (record[stream] + chunk)[-60_000:] \
                    if record[stream] else chunk[-60_000:]
        if event.kind == "shell.finished":
            record["status"] = str(data.get("status") or "done")
            record["exit_code"] = data.get("exit_code")
            record["elapsed"] = float(data.get("elapsed") or 0.0)
            for stream in ("stdout", "stderr"):
                # Output events already accumulated the stream; the final
                # tail is only a fallback for records that saw no output
                # events (appending it again would duplicate text).
                tail = str(data.get(stream) or "")
                if tail and not record[stream]:
                    record[stream] = tail[-60_000:]
            self._shell_cancels.pop(shell_id, None)
            self._prune_shells()
        elif event.kind == "shell.started":
            record["status"] = "running"

    def _prune_shells(self) -> None:
        finished = [r for r in self._shells.values() if r["status"] != "running"]
        finished.sort(key=lambda r: float(r["started"]))
        for record in finished[:max(0, len(finished) - self.retention)]:
            self._shells.pop(record["id"], None)
            self._shell_cancels.pop(record["id"], None)

    def list_shells(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = []
            now = time.monotonic()
            for record in self._shells.values():
                row = dict(record)
                if row["status"] == "running":
                    row["elapsed"] = round(now - float(row["started"]), 3)
                rows.append(row)
            return sorted(rows, key=lambda r: float(r["started"]), reverse=True)

    def get_shell(self, shell_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._shells.get(shell_id)
            return dict(record) if record else None

    # -- summary ------------------------------------------------------- #
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            shells = list(self._shells.values())
            return {
                "events": len(self._events), "seq": self._seq,
                "shells_running": sum(1 for s in shells if s["status"] == "running"),
                "shells_total": len(shells),
                "recent": [event.as_dict() for event in list(self._events)[-10:]],
            }
