"""Persistent conversation sessions (JSON files, resumable)."""


from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import errno
import hashlib
from itertools import chain
import json
import os
import re
import sqlite3
import stat
import threading
from collections import OrderedDict
from contextlib import ExitStack, closing, contextmanager
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from .safety import scrub


_LEGACY_TIMING = re.compile(
    r"\n\nEmber turn timing: user prompt given at (?P<start>[\dT:.+-]+); task delivery pending\.\n"
    r"Previous session turn(?:: none recorded\.| \(\w+, verification \w+, model [\w.:/@+-]+\): "
    r"user prompt given at (?:[\dT:.+-]+|unknown); task delivered at (?:[\dT:.+-]+|unknown); "
    r"elapsed (?:[\d.]+ s|unknown); prompt \+ completion rate (?:[\d.]+ tokens/s|unknown)\.)"
    r"(?=\Z|\n\nCurrent workspace: [^\n]*\Z)"
)


def _prompt_title(session_id: str, messages: Iterable[dict[str, Any]]) -> str:
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if message.get("role") != "user" or not isinstance(content, str):
            continue
        first_line = next((line.strip() for line in scrub(content).splitlines()
                           if line.strip()), "")
        label = " ".join("".join(c for c in first_line if c.isprintable()
                                 or c.isspace()).split())
        if label:
            label = label[0].upper() + label[1:]
            if len(label) > 54:
                label = label[:53].rstrip() + "…"
            return f"{label} · {session_id.rsplit('-', 1)[-1]}"
    return ""


def _has_title(title: str) -> bool:
    return bool(title and title.strip()) and title != "Ember session"


def _display_title(session_id: str, title: str, messages: Iterable[dict[str, Any]]) -> str:
    if _has_title(title):
        return title
    return _prompt_title(session_id, messages) or f"New session · {session_id.rsplit('-', 1)[-1]}"

# Keep the same lock modes on both platforms; Windows uses an exclusive
# one-byte range even for readers, sacrificing read concurrency, not safety.
if os.name == "nt":
    import msvcrt
    LOCK_SH, LOCK_EX, LOCK_NB = 1, 2, 4
else:
    import fcntl
    LOCK_SH, LOCK_EX, LOCK_NB = fcntl.LOCK_SH, fcntl.LOCK_EX, fcntl.LOCK_NB


CONTROL_FILES = {
    "approvals", "model_cache", "shell_timeouts", "cron", "goals",
    "image_costs", "config",
}

_CHILD_ID = re.compile(r"\A[A-Za-z0-9_-]{1,128}\Z")
_CHILD_ACTIVE = {"queued", "running", "cancelling"}
_CHILD_DONE = {"done", "failed", "cancelled", "timeout"}
_CHILD_HIDDEN_KINDS = {"subagent", "background"}
_CHILD_SUFFIXES = (
    ("session", ".json"),
    ("log", ".jsonl"),
    ("ui", ".ui.json"),
    ("continuations", ".continuations"),
    ("trace", ".trace.jsonl"),
    ("trace1", ".trace.jsonl.1"),
    ("meta", ".meta.json"),
    ("events", ".events.jsonl"),
)

_SESSION_ID_SIDECARS = tuple(suffix for _, suffix in _CHILD_SUFFIXES) + (
    ".lock", ".turn.lock",
)
_SESSION_ID_ATTEMPTS = 32


def _session_id_occupied(storage_dir: Path, session_id: str) -> bool:
    """True if any snapshot, log, or sidecar already owns this generated id."""
    return any(os.path.lexists(storage_dir / f"{session_id}{suffix}")
               for suffix in _SESSION_ID_SIDECARS)


def _valid_child_id(agent_id: Any) -> bool:
    return isinstance(agent_id, str) and bool(_CHILD_ID.match(agent_id))


def _path_stamp(path: Path) -> tuple[int, ...]:
    """Regular-file lstat stamp; () missing, None unsafe/unreadable."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return ()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return (info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_ctime_ns, info.st_mode)


def _read_child_json(path: Path) -> tuple[str, Any]:
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "unsafe", None
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as stream:
            return "ok", json.load(stream)
    except (ValueError, UnicodeError):
        return "invalid", None
    except OSError:
        return "unsafe", None


def _child_group_paths(directory: Path, agent_id: str) -> dict[str, Path]:
    return {name: directory / f"{agent_id}{suffix}"
            for name, suffix in _CHILD_SUFFIXES}


def _is_real_directory(path: Path) -> bool:
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def _is_session(data: Any) -> bool:
    return (isinstance(data, dict) and isinstance(data.get("id"), str)
            and isinstance(data.get("messages"), list))


def _snapshot_seq(data: Any) -> int:
    try:
        return max(0, int(data.get("log_seq") or 0))
    except (AttributeError, TypeError, ValueError):
        return 0


def _log_records(path: Path) -> list[tuple[int | None, dict[str, Any]]]:
    """Read incremental log rows as (sequence, message).

    Rows written by older releases are bare messages and get ``None`` as their
    sequence. New rows are ``{"seq": n, "message": {...}}``.
    """
    records: list[tuple[int | None, dict[str, Any]]] = []
    try:
        lines = path.read_bytes().splitlines()
    except FileNotFoundError:
        return records
    for line in lines:
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(row, dict):
            continue
        if isinstance(row.get("message"), dict):
            try:
                sequence = int(row.get("seq"))
            except (TypeError, ValueError):
                sequence = None
            records.append((sequence, row["message"]))
        elif "role" in row:
            records.append((None, row))
    return records


def _new_records(records: list[tuple[int | None, dict[str, Any]]],
                 snapshot_seq: int) -> list[dict[str, Any]]:
    """Rows not already present in the snapshot, preserving file order."""
    new: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for sequence, message in records:
        if sequence is None:
            # A snapshot with log_seq already contains every legacy row; only
            # use bare rows while recovering a pre-sequence session.
            if snapshot_seq == 0:
                new.append(message)
            continue
        if sequence <= snapshot_seq:
            continue
        # Duplicate sequence rows are only dropped when they are byte-for-byte
        # the same message. Two distinct messages with a reused sequence are
        # both preserved (the file order is the best available truth).
        fingerprint = json.dumps(message, sort_keys=True, default=str)
        key = (sequence, fingerprint)
        if key in seen:
            continue
        seen.add(key)
        new.append(message)
    return new


class SessionConflictError(RuntimeError):
    """Another client changed a session while this client was editing it."""


@contextmanager
def _file_lock(path: Path, operation: int):
    # Keep the sidecar inode stable, including after deleting a session.
    fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0), 0o600)
    try:
        if os.name == "nt":
            while True:
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    if operation & LOCK_NB:
                        raise BlockingIOError(errno.EAGAIN, "Session lock is busy") from exc
                    time.sleep(0.05)
        else:
            fcntl.flock(fd, operation)
        yield
    finally:
        os.close(fd)


def _stamp(path: Path) -> tuple[int, ...]:
    try:
        stat = path.stat()
        return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    except FileNotFoundError:
        return ()


def _activity_version(path: Path) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return _stamp(path), _stamp(path.with_suffix(".jsonl"))


# Bounded, process-local metadata cache for Session.list. Entries hold only
# displayed row fields plus the hidden filter flag, never message/JSONL data.
# A row is reused only while both the snapshot and log keep the exact same
# (inode, size, mtime_ns, ctime_ns) stamps at the same absolute path.
_SESSION_LIST_CACHE_MAX = 512
_SESSION_LIST_FIELD_MAX = 1024


@dataclass(frozen=True)
class _SessionListEntry:
    id: str
    title: str
    updated: str
    messages: str
    hidden: bool


_SESSION_LIST_CACHE: OrderedDict[
    tuple[str, tuple[tuple[int, ...], tuple[int, ...]]],
    _SessionListEntry,
] = OrderedDict()
_SESSION_LIST_CACHE_LOCK = threading.Lock()


def _session_list_cache_get(key):
    with _SESSION_LIST_CACHE_LOCK:
        entry = _SESSION_LIST_CACHE.get(key)
        if entry is not None:
            _SESSION_LIST_CACHE.move_to_end(key)
        return entry


def _session_list_cache_put(key, entry: _SessionListEntry) -> None:
    # Refuse oversized metadata instead of retaining unbounded titles.
    if max(len(entry.id), len(entry.title), len(entry.updated),
           len(entry.messages)) > _SESSION_LIST_FIELD_MAX:
        return
    with _SESSION_LIST_CACHE_LOCK:
        _SESSION_LIST_CACHE[key] = entry
        _SESSION_LIST_CACHE.move_to_end(key)
        limit = max(1, int(_SESSION_LIST_CACHE_MAX))
        while len(_SESSION_LIST_CACHE) > limit:
            _SESSION_LIST_CACHE.popitem(last=False)


class WorkspaceConflictError(RuntimeError):
    """Another Ember process owns the project's turn lease."""


@contextmanager
def workspace_turn(workdir: Path | str, session_dir: Path | str,
                   wait: float = 0.0) -> Iterator[None]:
    """One writer lease per project, independent of session IDs.

    This prevents two terminal clients from interleaving edits in one
    workspace. It is single-host coordination, not a multi-user gate.
    ``wait`` lets non-interactive work queue behind a foreground turn.
    """
    from contextlib import ExitStack

    root = Path(workdir).resolve()
    state = Path(session_dir).resolve() / ".workspace"
    state.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(str(root).encode()).hexdigest()[:24]
    owner = state / f"{identity}.owner"
    lock_path = state / f"{identity}.lock"
    deadline = time.monotonic() + max(0.0, wait)
    with ExitStack() as lease:
        while True:
            try:
                lease.enter_context(_file_lock(lock_path, LOCK_EX | LOCK_NB))
                break
            except BlockingIOError as exc:
                if time.monotonic() >= deadline:
                    try:
                        details = owner.read_text(encoding="utf-8")[:200]
                    except OSError:
                        details = "owner details unavailable"
                    raise WorkspaceConflictError(
                        f"Another Ember process or turn is working in {root}. ({details}) "
                        "Wait for it to finish, or use a separate checkout.") from exc
                time.sleep(0.1)
        # Holding the lock proves the previous owner is gone. Its sidecar may
        # remain after a crash, and must not block this new turn forever.
        try:
            owner.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise WorkspaceConflictError(
                f"Could not clear a stale workspace owner in {root}.") from exc
        try:
            fd = os.open(owner, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except OSError as exc:
            raise WorkspaceConflictError(
                f"Could not record the workspace owner in {root}.") from exc
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(f"pid={os.getpid()} since={datetime.now(timezone.utc).isoformat()}")
                stream.flush()
                os.fsync(stream.fileno())
            yield
        finally:
            try:
                owner.unlink(missing_ok=True)
            except OSError:
                pass


def _fsync_directory(path: Path) -> None:
    # Windows cannot fsync a directory through the POSIX descriptor API.
    # File flushes and atomic replacement still apply; metadata durability
    # after power loss is not equivalent to POSIX directory fsync.
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _recover_log_tail(stream) -> None:
    """Finish a valid last row or discard an interrupted one before appending."""
    stream.seek(0, os.SEEK_END)
    end = stream.tell()
    if not end:
        return
    stream.seek(-1, os.SEEK_END)
    if stream.read(1) == b"\n":
        return
    stream.seek(0)
    last = stream.read().rpartition(b"\n")[2]
    try:
        json.loads(last)
    except (json.JSONDecodeError, UnicodeDecodeError):
        stream.truncate(end - len(last))
    else:
        stream.write(b"\n")


@dataclass
class Session:
    id: str
    path: Path
    title: str = ""
    # "", "auto" (first-prompt fallback), "ai", or "manual". Older sessions
    # have no source; a nonempty title there is treated as manual.
    title_source: str = ""
    title_attempted: bool = False
    # Agent-interface metadata: child sessions carry their lineage/agent.
    parent_id: str = ""
    root_id: str = ""
    agent: str = ""
    depth: int = 0
    kind: str = "main"
    status: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    created: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated: str = ""
    todos: list[dict[str, str]] = field(default_factory=list)
    # Highest incremental-log sequence already covered by the snapshot.
    log_seq: int = 0
    _last_index: float = field(default=0.0, repr=False, compare=False)
    _log_count: int = field(default=0, repr=False, compare=False)
    _compact_every: int = field(default=20, repr=False, compare=False)
    _lock: threading.RLock = field(default_factory=threading.RLock,
                                   repr=False, compare=False)

    _version: tuple[tuple[int, ...], tuple[int, ...]] = field(
        default=((), ()), init=False, repr=False, compare=False)
    _saved_messages: list[dict[str, Any]] | None = field(
        default=None, init=False, repr=False, compare=False)
    _saved_count: int = field(default=0, init=False, repr=False, compare=False)
    # Invalidate a client's protocol cache on reload, external edits or clear.
    _history_epoch: object = field(default_factory=object, init=False, repr=False, compare=False)
    _saved_todos: list[dict[str, str]] = field(default_factory=list, init=False,
                                               repr=False, compare=False)

    @classmethod
    def new(cls, storage_dir: Path, title: str = "", *,
            session_id: str | None = None, parent_id: str = "",
            root_id: str = "", agent: str = "", depth: int = 0,
            kind: str = "main", status: str = "") -> "Session":
        storage_dir.mkdir(parents=True, exist_ok=True)
        if session_id:
            sid = session_id
        else:
            for _ in range(_SESSION_ID_ATTEMPTS):
                sid = (datetime.now().strftime("%Y%m%d-%H%M%S")
                       + "-" + uuid.uuid4().hex[:6])
                if not _session_id_occupied(storage_dir, sid):
                    break
            else:
                raise SessionConflictError("Could not allocate a unique session id.")
        if "/" in sid or "\\" in sid or sid in {".", ".."}:
            raise ValueError("Invalid session id")
        return cls(id=sid, path=storage_dir / f"{sid}.json", title=title,
                   title_source="manual" if title else "",
                   title_attempted=bool(title), parent_id=parent_id,
                   root_id=root_id, agent=agent, depth=max(0, int(depth)),
                   kind=str(kind or "main"), status=str(status or ""))

    @classmethod
    def load(cls, storage_dir: Path, session_id: str) -> "Session":
        if (not session_id or "/" in session_id or "\\" in session_id
                or session_id in {".", ".."}):
            raise ValueError(f"Invalid session id: {session_id}")
        if session_id in CONTROL_FILES:
            raise ValueError(f"Not a session: {session_id}")
        path = storage_dir / f"{session_id}.json"
        if not path.exists():
            raise ValueError(f"No session named {session_id}")
        with _file_lock(path.with_suffix(".lock"), LOCK_SH):
            return cls._read(path, session_id)

    @classmethod
    def _read(cls, path: Path, session_id: str) -> "Session":
        if not path.exists():
            raise ValueError(f"No session named {session_id}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise ValueError(f"Cannot read session {session_id}: {exc}") from exc
        if not _is_session(data):
            raise ValueError(f"Invalid session file: {path.name}")
        fields = {key: data[key] for key in cls.__dataclass_fields__
                  if key in data and key != "path"
                  and not key.startswith("_")}
        if "log_seq" in fields:
            fields["log_seq"] = _snapshot_seq(data)
        session = cls(**fields, path=path)
        log_path = path.with_suffix(".jsonl")
        if log_path.exists():
            records = _log_records(log_path)
            snapshot_seq = _snapshot_seq(data)
            if snapshot_seq:
                extra = _new_records(records, snapshot_seq)
            else:
                # Legacy snapshot: suffix-match only bare rows, which have no
                # sequence and may duplicate the snapshot. Wrapped rows carry
                # an explicit sequence and are always newer than a legacy
                # snapshot, so a repeated message must not be discarded.
                extra = [message for sequence, message in records
                         if sequence is None]
                wrapped = [message for sequence, message in records
                           if sequence is not None]
                if extra and session.messages:
                    for size in range(min(len(extra), len(session.messages)), 0, -1):
                        if session.messages[-size:] == extra[:size]:
                            extra = extra[size:]
                            break
                extra.extend(wrapped)
            session.messages.extend(extra)
            session._log_count = len(extra)
            if extra:
                session.updated = datetime.fromtimestamp(
                    log_path.stat().st_mtime, timezone.utc).isoformat()
            sequences = [sequence for sequence, _ in records
                         if sequence is not None]
            if sequences:
                session.log_seq = max(session.log_seq, max(sequences))
        session._restore_legacy_prompts()
        session._remember_disk()
        return session

    def _restore_legacy_prompts(self) -> None:
        """Remove old generated suffixes only when corroborated by local receipts."""
        starts = None
        for message in self.messages:
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            turn = message.get("ui_turn")
            content = message.get("content")
            if not isinstance(turn, str) or not turn or not isinstance(content, str):
                continue
            pos = content.rfind("\n\nEmber turn timing:")
            if pos < 0 or not (match := _LEGACY_TIMING.match(content, pos)):
                continue
            if starts is None:
                starts = {str(r.get("id")): r.get("started_at") for r in self.ui_turns()}
            if starts.get(turn) == match["start"]:
                message["content"] = content[:pos] + content[match.end():]

    @classmethod
    def latest(cls, storage_dir: Path) -> "Session | None":
        rows = cls.list(storage_dir)
        if not rows:
            return None
        return cls.load(storage_dir, rows[0]["id"])

    @classmethod
    def list(cls, storage_dir: Path, *, include_subagents: bool = False) -> list[dict[str, str]]:
        storage_dir = Path(storage_dir)
        candidates = []
        for path in storage_dir.glob("*.json"):
            if path.stem in CONTROL_FILES or path.name.endswith(".ui.json"):
                continue
            try:
                version = _activity_version(path)
            except OSError:
                version = None
            if version is not None and version[0]:
                mtime_ns = max(stamp[2] for stamp in version if len(stamp) > 2)
            else:
                mtime_ns = 0
            candidates.append((path, version, mtime_ns))
        candidates.sort(key=lambda item: item[2], reverse=True)
        items = []
        for path, version, _mtime_ns in candidates:
            absolute = os.path.abspath(os.fspath(path))
            entry = None
            if version is not None and version[0]:
                entry = _session_list_cache_get((absolute, version))
            if entry is None:
                entry = cls._list_entry(path, version, absolute)
            if entry is None:
                continue
            if entry.hidden and not include_subagents:
                continue
            # Always return a fresh mutable copy; callers may edit rows.
            items.append({
                "id": entry.id, "title": entry.title,
                "updated": entry.updated, "messages": entry.messages,
            })
        return items

    @classmethod
    def _list_entry(cls, path: Path, before, absolute: str) -> _SessionListEntry | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return None
        if not _is_session(data):
            return None
        kind = str(data.get("kind") or "main")
        legacy_title = str(data.get("title") or "")
        hidden = kind in {"subagent", "background"} or (
            "kind" not in data
            and legacy_title.startswith(("sub: ", "background: ")))
        messages = data.get("messages", [])
        extra = []
        count = len(messages)
        updated = str(data.get("updated") or "")
        log = path.with_suffix(".jsonl")
        cacheable = before is not None
        try:
            records = _log_records(log)
            extra = _new_records(records, _snapshot_seq(data))
            count += len(extra)
            if records:
                updated = datetime.fromtimestamp(
                    log.stat().st_mtime, timezone.utc).isoformat()
        except OSError:
            # A concurrent save can replace the log while we list sessions.
            cacheable = False
        entry = _SessionListEntry(
            path.stem,
            _display_title(path.stem, str(data.get("title") or ""),
                           chain(messages, extra)),
            updated, str(count), hidden)
        if cacheable:
            try:
                after = _activity_version(path)
            except OSError:
                after = None
            if after == before:
                _session_list_cache_put((absolute, before), entry)
        return entry

    @classmethod
    def prune(cls, storage_dir: Path, *, days: int = 0,
              max_count: int = 0) -> dict[str, int]:
        """Delete old/extra sessions and their sidecars.

        ``days`` is an age threshold (0 keeps all by age); ``max_count`` keeps
        the newest N sessions (0 keeps all by count). Both can be combined.
        This is explicit or startup-only retention, never a background deleter.
        """
        if days < 0 or max_count < 0:
            raise ValueError("retention days/count must be nonnegative")
        storage_dir = Path(storage_dir)
        # Snapshot versions before listing. If any candidate was touched while
        # ranking or waiting for locks, leave it for a later retention pass.
        versions = {}
        for path in storage_dir.glob("*.json"):
            try:
                versions[path.stem] = _activity_version(path)
            except OSError:
                continue
        rows = cls.list(storage_dir)
        cutoff = time.time_ns() - days * 86400 * 10**9 if days else 0
        removed = kept = 0
        for index, row in enumerate(rows):
            session_id = str(row.get("id") or "")
            path = storage_dir / f"{session_id}.json"
            version = versions.get(session_id)
            too_old = bool(version and version[0] and cutoff and
                           max(stamp[2] for stamp in version if stamp) < cutoff)
            over_count = bool(max_count and index >= max_count)
            if not version or not version[0] or not (too_old or over_count):
                kept += 1
                continue
            try:
                # Match Session.turn's lock order and never remove lock
                # sidecars: another process may still hold the file open.
                with (_file_lock(path.with_suffix(".turn.lock"), LOCK_EX | LOCK_NB),
                      _file_lock(path.with_suffix(".lock"), LOCK_EX | LOCK_NB)):
                    if _activity_version(path) != version:
                        kept += 1
                        continue
                    path.unlink()
                    removed += 1
                    cls._remove_sidecars(path)
                    _fsync_directory(storage_dir)
            except BlockingIOError:
                kept += 1
            except OSError as exc:
                if path.exists():
                    kept += 1
                logger.debug("session prune operation failed", exc_info=exc)
        # Child/background sessions live under the hidden subagents directory,
        # outside the visible session listing above. Prune them separately so
        # main sessions and legacy hidden files in the root keep their rules.
        child_dir = (storage_dir if storage_dir.name == "subagents"
                     else storage_dir / "subagents")
        child_report = cls._prune_child_storage(
            child_dir, days=days, max_count=max_count)
        removed += child_report["removed"]
        kept += child_report["kept"]
        return {"removed": removed, "kept": kept}

    @classmethod
    def _inspect_child_group(cls, directory: Path, agent_id: str
                             ) -> dict[str, Any] | None:
        if not _valid_child_id(agent_id):
            return None
        paths = _child_group_paths(directory, agent_id)
        stamps: dict[Path, tuple[int, ...]] = {}
        for path in paths.values():
            stamp = _path_stamp(path)
            if stamp is None:
                return None
            stamps[path] = stamp
        if not any(stamps.values()):
            return None
        session_data = meta_data = None
        if stamps[paths["session"]]:
            state, data = _read_child_json(paths["session"])
            if (state != "ok" or not isinstance(data, dict)
                    or not _is_session(data)
                    or str(data.get("id") or "") != agent_id):
                return None
            kind = str(data.get("kind") or "main")
            title = str(data.get("title") or "")
            hidden = kind in _CHILD_HIDDEN_KINDS or (
                "kind" not in data
                and title.startswith(("sub: ", "background: ")))
            if not hidden:
                # Never let child retention remove a user main session.
                return None
            session_data = data
        if stamps[paths["meta"]]:
            state, data = _read_child_json(paths["meta"])
            if state != "ok" or not isinstance(data, dict):
                return None
            meta_id = data.get("id")
            if meta_id is not None and str(meta_id) != agent_id:
                return None
            meta_data = data
        active = False
        if meta_data is not None:
            status = str(meta_data.get("status") or "done")
            active = status not in _CHILD_DONE
        elif session_data is not None:
            status = str(session_data.get("status") or "")
            # Child snapshots keep an old "running" status after completion,
            # so a valid completed meta record is authoritative above.
            active = status in _CHILD_ACTIVE or (
                bool(status) and status not in _CHILD_DONE)
        mtime_parts: list[int] = []
        if stamps[paths["session"]]:
            # Match Session.list activity ranking: snapshot plus incremental log,
            # not sidecar metadata that can outlive or trail the session itself.
            mtime_parts.append(stamps[paths["session"]][2])
            if stamps[paths["log"]]:
                mtime_parts.append(stamps[paths["log"]][2])
        elif stamps[paths["meta"]]:
            mtime_parts.append(stamps[paths["meta"]][2])
        else:
            mtime_parts.extend(stamp[2] for stamp in stamps.values() if stamp)
        mtime_ns = max(mtime_parts, default=0)
        return {"id": agent_id, "paths": paths, "stamps": stamps,
                "active": active, "mtime_ns": mtime_ns,
                "has_session": session_data is not None}

    @classmethod
    def _delete_child_group(cls, directory: Path,
                            info: dict[str, Any]) -> bool:
        paths: dict[str, Path] = info["paths"]
        before: dict[Path, tuple[int, ...]] = info["stamps"]
        session = paths["session"]
        try:
            # Same lock order as Session.turn/prune; keep lock sidecars.
            with (_file_lock(session.with_suffix(".turn.lock"), LOCK_EX | LOCK_NB),
                  _file_lock(session.with_suffix(".lock"), LOCK_EX | LOCK_NB)):
                if any(_path_stamp(path) != stamp
                       for path, stamp in before.items()):
                    return False
                existing = {path for path, stamp in before.items() if stamp}
                if session in existing:
                    session.unlink()
                cls._remove_sidecars(session)
                for key in ("meta", "events"):
                    path = paths[key]
                    if path in existing:
                        try:
                            path.unlink(missing_ok=True)
                        except OSError as exc:
                            logger.debug("child sidecar cleanup failed",
                                         exc_info=exc)
                _fsync_directory(directory)
                return True
        except BlockingIOError:
            return False
        except OSError as exc:
            logger.debug("child session prune operation failed", exc_info=exc)
            return False

    @classmethod
    def _prune_child_storage(cls, directory: Path, *, days: int = 0,
                             max_count: int = 0) -> dict[str, int]:
        directory = Path(directory)
        if not _is_real_directory(directory):
            return {"removed": 0, "kept": 0}
        ids: set[str] = set()
        try:
            entries = list(os.scandir(directory))
        except OSError:
            return {"removed": 0, "kept": 0}
        suffixes = sorted((suffix for _, suffix in _CHILD_SUFFIXES),
                          key=len, reverse=True)
        for entry in entries:
            name = entry.name
            for suffix in suffixes:
                if not name.endswith(suffix):
                    continue
                agent_id = name[:-len(suffix)]
                if _valid_child_id(agent_id):
                    ids.add(agent_id)
                break
        candidates = []
        for agent_id in sorted(ids):
            info = cls._inspect_child_group(directory, agent_id)
            if info is not None:
                candidates.append(info)
        # Oldest first, deterministic even when files share an mtime.
        candidates.sort(key=lambda item: (item["mtime_ns"], item["id"]))
        cutoff = time.time_ns() - days * 86400 * 10**9 if days else 0
        live = sum(1 for item in candidates
                   if item["has_session"] or item["active"])
        excess = max(0, live - max_count) if max_count else 0
        removed = kept = 0
        for info in candidates:
            if info["active"]:
                kept += 1
                continue
            too_old = bool(cutoff and info["mtime_ns"] < cutoff)
            # Completed metadata/events without a session are stale sidecars,
            # not entries competing with live child sessions for max_count.
            stale_orphan = not info["has_session"] and bool(days or max_count)
            over_count = bool(excess > 0 and info["has_session"])
            if not (too_old or stale_orphan or over_count):
                kept += 1
                continue
            if cls._delete_child_group(directory, info):
                removed += 1
                if over_count:
                    excess -= 1
            else:
                kept += 1
        return {"removed": removed, "kept": kept}

    @classmethod
    def _remove_child_storage(cls, directory: Path, agent_id: str) -> bool:
        """Internal bounded deletion for one validated, finished child."""
        directory = Path(directory)
        if not _is_real_directory(directory):
            return False
        info = cls._inspect_child_group(directory, agent_id)
        if info is None or info["active"]:
            return False
        return cls._delete_child_group(directory, info)

    @staticmethod
    def _remove_sidecars(path: Path) -> None:
        for candidate in (path.with_suffix(".jsonl"), path.with_suffix(".ui.json"),
                          path.with_suffix(".continuations"),
                          path.with_suffix(".trace.jsonl"), path.with_suffix(".trace.jsonl.1")):
            try:
                candidate.unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("session sidecar cleanup failed", exc_info=exc)
        db = path.parent / "index.sqlite"
        if db.exists():
            try:
                with closing(sqlite3.connect(db)) as conn:
                    with conn:
                        conn.execute("DELETE FROM messages WHERE session = ?", (path.stem,))
            except sqlite3.Error as exc:
                logger.debug("session index deletion failed", exc_info=exc)
        try:
            from .task_state import TaskState

            TaskState.delete_session(path.parent / "task_state.sqlite", path.stem)
        except Exception as exc:  # noqa: BLE001
            logger.debug("task state deletion failed", exc_info=exc)

    @property
    def display_title(self) -> str:
        return _display_title(self.id, self.title, self.messages)

    @property
    def log_path(self) -> Path:
        return self.path.with_suffix(".jsonl")

    @property
    def ui_path(self) -> Path:
        return self.path.with_suffix(".ui.json")

    def ui_turns(self) -> list[dict[str, Any]]:
        try:
            rows = json.loads(self.ui_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []

    def latest_trace_finish(self) -> dict[str, Any]:
        """Read a bounded tail so legacy sessions can display the real verdict."""
        try:
            with self.path.with_suffix(".trace.jsonl").open("rb") as stream:
                end = stream.seek(0, os.SEEK_END)
                stream.seek(max(0, end - 65_536))
                lines = stream.read(65_536).splitlines()
        except OSError:
            return {}
        for line in reversed(lines):
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if isinstance(row, dict) and row.get("type") == "finish":
                return row
        return {}

    def _save_ui_turns(self, rows: list[dict[str, Any]]) -> None:
        try:
            with self._write_lock():
                temp = self.ui_path.with_name(f"{self.ui_path.name}.{uuid.uuid4().hex}.tmp")
                try:
                    fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    with os.fdopen(fd, "w", encoding="utf-8") as stream:
                        json.dump(rows[-24:], stream, ensure_ascii=False)
                    os.replace(temp, self.ui_path)
                finally:
                    temp.unlink(missing_ok=True)
        except OSError:
            logger.debug("could not save turn presentation", exc_info=True)

    def record_ui_turn(self, receipt: dict[str, Any]) -> None:
        """Best-effort transcript metadata, separate from provider history."""
        self._save_ui_turns(self.ui_turns() + [receipt])

    def trim_ui_turns(self, keep_ids: set[str]) -> None:
        """Drop receipts for turns removed from the provider transcript."""
        rows = [row for row in self.ui_turns()
                if str(row.get("id") or "") in keep_ids]
        self._save_ui_turns(rows)

    def set_ui_turns(self, rows: list[dict[str, Any]]) -> None:
        self._save_ui_turns(list(rows))

    def _disk_version(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return _activity_version(self.path)

    def _remember_disk(self) -> None:
        self._version = self._disk_version()
        self._saved_messages = self.messages
        self._saved_count = len(self.messages)
        self._saved_todos = [dict(todo) for todo in self.todos]

    @contextmanager
    def _write_lock(self):
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with _file_lock(self.path.with_suffix(".lock"), LOCK_EX):
                yield

    @contextmanager
    def _turn_lease(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with ExitStack() as lease:
            try:
                lease.enter_context(_file_lock(self.path.with_suffix(".turn.lock"),
                                               LOCK_EX | LOCK_NB))
            except BlockingIOError as exc:
                raise SessionConflictError(
                    "This session is running in another client. Wait or open a new session."
                ) from exc
            yield

    @contextmanager
    def turn(self):
        """Hold one writer lease for a complete turn, including its tool calls."""
        with self._turn_lease():
            self.refresh()
            yield

    def _refresh_locked(self) -> None:
        if self._disk_version() == self._version:
            return
        if (self.messages is not self._saved_messages
                or len(self.messages) != self._saved_count):
            raise SessionConflictError("Session changed on disk. Reload before replacing history.")
        try:
            current = self._read(self.path, self.id)
        except ValueError as exc:
            raise SessionConflictError("Session changed or was removed. Reopen the session.") from exc
        self.messages = current.messages
        self._history_epoch = current._history_epoch
        self.log_seq = current.log_seq
        self._log_count = current._log_count
        self.title, self.todos, self.updated = current.title, current.todos, current.updated
        self.title_source = current.title_source
        self.title_attempted = current.title_attempted
        self._remember_disk()

    def refresh(self) -> None:
        with self._write_lock():
            self._refresh_locked()

    def append(self, message: dict[str, Any]) -> None:
        with self._write_lock():
            self._refresh_locked()
            self.messages.append(message)
            self.log_seq += 1
            automatic_title = (_prompt_title(self.id, self.messages)
                               if not _has_title(self.title) else "")
            if automatic_title:
                self.title = automatic_title
                self.title_source = "auto"
                self.title_attempted = False
            if not self._version[0] or automatic_title:
                self._save_locked()
                return
            self.updated = datetime.now(timezone.utc).isoformat()
            clean = self._storage_messages([message])[0]
            try:
                fd = os.open(self.log_path, os.O_CREAT | os.O_APPEND | os.O_RDWR, 0o600)
                with os.fdopen(fd, "a+b") as stream:
                    _recover_log_tail(stream)
                    row = json.dumps({"seq": self.log_seq, "message": clean},
                                     ensure_ascii=False)
                    stream.write((row + "\n").encode("utf-8"))
                    stream.flush()
                    os.fsync(stream.fileno())
                if not self._version[1]:
                    _fsync_directory(self.path.parent)
            except OSError:
                self._save_locked()
                return
            self._log_count += 1
            self._remember_disk()
            self._index_message(clean)
            if self._should_compact():
                self._save_locked()

    def _should_compact(self) -> bool:
        """Compact infrequently for long sessions, but keep the log bounded."""
        threshold = max(self._compact_every,
                        min(200, len(self.messages) // 4))
        if self._log_count >= threshold:
            return True
        try:
            return self.log_path.stat().st_size >= 1_000_000
        except OSError:
            return False

    @staticmethod
    def _storage_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        import copy as _copy
        from .safety import scrub

        clean: list[dict[str, Any]] = []
        for message in messages:
            item = dict(message)
            content = message.get("content")
            if isinstance(content, str):
                item["content"] = scrub(content)
            elif isinstance(content, list):
                item["content"] = _copy.deepcopy(content)
            if isinstance(item.get("reasoning"), str):
                item["reasoning"] = scrub(item["reasoning"])
            calls = message.get("tool_calls")
            if isinstance(calls, list):
                copied = _copy.deepcopy(calls)
                for call in copied:
                    function = call.get("function") if isinstance(call, dict) else None
                    if isinstance(function, dict) and isinstance(
                            function.get("arguments"), str):
                        function["arguments"] = scrub(function["arguments"])
                item["tool_calls"] = copied
            clean.append(item)
        return clean

    def save(self) -> None:
        with self._write_lock():
            self._assert_current()
            self._save_locked()
            # Explicit saves often follow undo/compaction/clear. Do not let
            # the one-second append throttle leave deleted content searchable.
            _index_fts(self)
            self._last_index = time.monotonic()

    def _assert_current(self) -> None:
        if self._disk_version() != self._version:
            raise SessionConflictError("Session changed on disk. Reload before replacing history.")

    def finish(self, todos: list[dict[str, str]],
               messages: list[dict[str, Any]] | None = None) -> None:
        """Persist metadata or compacted history when a turn changed either."""
        with self._write_lock():
            if (self._version[0] and todos == self._saved_todos
                    and (messages is None or messages == self.messages)):
                return
            if messages is None or messages == self.messages:
                self._refresh_locked()
            else:
                self._assert_current()
                self.messages = messages
            self.todos = todos
            self._save_locked()
            if messages is not None:
                _index_fts(self)
                self._last_index = time.monotonic()

    def _save_locked(self) -> None:
        updated = datetime.now(timezone.utc).isoformat()
        sequence = max(self.log_seq, len(self.messages))
        payload = {
            "id": self.id, "title": self.title,
            "title_source": self.title_source,
            "title_attempted": self.title_attempted,
            "messages": self._storage_messages(self.messages),
            "created": self.created, "updated": updated,
            "todos": self.todos, "log_seq": sequence,
        }
        if (self.parent_id or self.root_id or self.agent
                or self.kind != "main" or self.depth or self.status):
            payload.update({
                "parent_id": self.parent_id, "root_id": self.root_id,
                "agent": self.agent, "depth": self.depth,
                "kind": self.kind, "status": self.status,
            })
        temp = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(json.dumps(payload, ensure_ascii=False, indent=2))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self.path)
            _fsync_directory(self.path.parent)
        finally:
            temp.unlink(missing_ok=True)
        self.log_path.unlink(missing_ok=True)
        self.updated, self.log_seq = updated, sequence
        self._log_count = 0
        self._remember_disk()
        now = time.monotonic()
        if now - self._last_index >= 1.0:
            _index_fts(self)
            self._last_index = now

    def clear(self) -> None:
        with self._write_lock():
            self._assert_current()
            self.messages = []
            self._history_epoch = object()
            self._save_locked()
            _index_fts(self)
            self._last_index = time.monotonic()
            self.ui_path.unlink(missing_ok=True)
            self.path.with_suffix(".continuations").unlink(missing_ok=True)

    def rename(self, title: str) -> None:
        with self._write_lock():
            self._refresh_locked()
            self.title = str(title or "").strip()[:200]
            self.title_source = "manual"
            self.title_attempted = True
            self._save_locked()

    def needs_ai_title(self) -> bool:
        """True only for a fresh first-prompt title that nobody renamed."""
        return (self.title_source == "auto" and not self.title_attempted
                and bool(self.title.strip()))

    def mark_title_attempted(self) -> None:
        with self._write_lock():
            self._refresh_locked()
            self.title_attempted = True
            self._save_locked()

    def set_ai_title(self, title: str) -> bool:
        clean = str(title or "").strip()[:200]
        if not clean:
            return False
        with self._write_lock():
            self._refresh_locked()
            if self.title_source == "manual" or self.title_source == "ai":
                return False
            self.title = clean
            self.title_source = "ai"
            self.title_attempted = True
            self._save_locked()
            return True

    def delete(self) -> None:
        """Remove the session file and its FTS rows."""
        with self._turn_lease(), self._write_lock():
            self._assert_current()
            self.path.unlink(missing_ok=True)
            self._remove_sidecars(self.path)
            _fsync_directory(self.path.parent)

    def _index_message(self, message: dict[str, Any]) -> None:
        try:
            with closing(sqlite3.connect(self.path.parent / "index.sqlite")) as conn:
                with conn:
                    conn.execute(
                        "CREATE VIRTUAL TABLE IF NOT EXISTS messages "
                        "USING fts5(session, role, content)")
                    conn.execute(
                        "INSERT INTO messages(session, role, content) VALUES (?, ?, ?)",
                        (self.id, str(message.get("role") or ""),
                         scrub(str(message.get("content") or ""))))
        except Exception as exc:  # noqa: BLE001
            logger.debug("incremental FTS insert failed", exc_info=exc)

    def search(self, query: str, limit: int = 5) -> list[str]:
        needle = query.lower()
        hits = []
        for message in self.messages:
            content = str(message.get("content") or "")
            if needle in content.lower():
                hits.append(f"[{message.get('role')}] {content[:300]}")
            if len(hits) >= limit:
                break
        return hits


def _index_fts(session: "Session") -> None:
    """Maintain a small FTS5 index beside the JSON sessions."""
    try:
        db = session.path.parent / "index.sqlite"
        with closing(sqlite3.connect(db)) as conn:
            with conn:
                conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS messages "
                             "USING fts5(session, role, content)")
                conn.execute("DELETE FROM messages WHERE session = ?", (session.id,))
                rows = [(session.id, str(m.get("role") or ""),
                         scrub(str(m.get("content") or "")))
                        for m in session.messages]
                conn.executemany(
                    "INSERT INTO messages(session, role, content) VALUES (?, ?, ?)",
                    rows)
    except Exception as exc:  # noqa: BLE001
        logger.debug("swallowed exception", exc_info=exc)
        pass


def search_sessions(storage_dir: Path, query: str, limit: int = 8) -> list[dict[str, str]]:
    needle = query.lower()
    hits: list[dict[str, str]] = []
    db = storage_dir / "index.sqlite"
    if db.exists() and query.strip():
        try:
            fts_query = '"' + query.replace('"', '""') + '"'
            with closing(sqlite3.connect(db)) as conn:
                rows = conn.execute(
                    "SELECT session, role, snippet(messages, 2, '[', ' ]', '…', 110) "
                    "FROM messages WHERE messages MATCH ? LIMIT ?",
                    (fts_query, limit),
                ).fetchall()
            if rows:
                return [{"session": str(row[0]), "role": str(row[1]),
                         "match": str(row[2])} for row in rows]
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            pass
    for path in storage_dir.glob("*.json"):
        if path.stem in CONTROL_FILES:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not _is_session(data):
            continue
        for message in data.get("messages", []):
            content = scrub(str(message.get("content") or ""))
            if needle in content.lower():
                hits.append({
                    "session": path.stem,
                    "role": message.get("role", ""),
                    "match": content[:300],
                })
                break
        if len(hits) >= limit:
            break
    return hits
