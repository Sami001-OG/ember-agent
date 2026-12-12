"""Append-only per-turn usage/cost ledger for stats and budgets."""

from __future__ import annotations

import errno
import json
import math
import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .pricing import cost_breakdown
from .session import LOCK_EX, LOCK_SH, _file_lock, _fsync_directory
from .tools.common import atomic_write_text

_lock = threading.Lock()
MAX_LEDGER_BYTES = 5_000_000


def ledger_path(config: Any) -> Path:
    base = Path(os.getenv("AGENT_STATE_DIR") or getattr(config, "state_dir", None)
                or config.session_dir.parent)
    base.mkdir(parents=True, exist_ok=True)
    return base / "usage.jsonl"


def archive_pointer(config: Any) -> Path | None:
    """Return the persisted archive destination, if the operator set one."""
    env = os.getenv("EMBER_USAGE_ARCHIVE_DIR")
    if env:
        return Path(env).expanduser()
    path = ledger_path(config).parent / "usage_archive.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get("directory")
    except (OSError, ValueError, AttributeError):
        return None
    return Path(value).expanduser() if isinstance(value, str) and value else None


def _remember_archive(config: Any, destination: Path) -> None:
    path = ledger_path(config).parent / "usage_archive.json"
    try:
        atomic_write_text(path, json.dumps({"directory": str(destination)},
                                           indent=2) + "\n")
    except Exception as exc:  # noqa: BLE001
        # The archive move already succeeded. A pointer failure must not make
        # the caller believe no segment moved; reporting can use the env var
        # or an explicit archive parameter until the pointer is repaired.
        import logging

        logging.getLogger(__name__).warning(
            "could not persist usage archive pointer: %s", type(exc).__name__)


def _ledger_files(path: Path, archive: Path | None = None) -> list[Path]:
    """Current ledger plus archived monthly/size-rotated segments."""
    files = sorted(path.parent.glob("usage-*.jsonl"))
    if archive is not None and archive.resolve() != path.parent.resolve():
        files.extend(sorted(archive.glob("usage-*.jsonl")))
    if path.exists():
        files.append(path)
    return files


def _rotate_if_needed(path: Path, now: float) -> None:
    """Keep one active segment bounded; archived rows remain readable."""
    try:
        stat = path.stat()
    except OSError:
        return
    month = time.strftime("%Y-%m", time.localtime(now))
    old_month = time.strftime("%Y-%m", time.localtime(stat.st_mtime))
    if old_month == month and stat.st_size < MAX_LEDGER_BYTES:
        return
    if old_month != month:
        target = path.with_name(f"usage-{old_month}.jsonl")
    else:
        target = path.with_name(
            f"usage-{month}-{uuid.uuid4().hex[:8]}.jsonl")
    if target.exists():
        target = path.with_name(f"usage-{old_month}-{uuid.uuid4().hex}.jsonl")
    try:
        os.replace(path, target)
    except OSError:
        pass


def record_turn(config: Any, session_id: str, model: str,
                delta: dict[str, Any], steps: int, note: str = "",
                retries: int = 0, duration: float = 0.0,
                trajectory: dict[str, Any] | None = None,
                now: float | None = None, turn_id: str | None = None) -> None:
    if not any(isinstance(value, (int, float)) for value in delta.values()):
        return
    now = time.time() if now is None else float(now)
    cost = cost_breakdown(delta, model)
    entry = {
        "id": uuid.uuid4().hex,
        "turn_id": turn_id,
        "ts": now,
        "session": session_id,
        "model": model,
        "steps": steps,
        "prompt_tokens": int(delta.get("prompt_tokens") or 0),
        "cached_tokens": int(delta.get("cached_tokens") or 0),
        "completion_tokens": int(delta.get("completion_tokens") or 0),
        "reasoning_tokens": int(delta.get("reasoning_tokens") or 0),
        "cost": cost["total"],
        "cost_source": cost["source"],
        "reported_cost": cost["reported"],
        "estimated_cost": cost["estimated"],
        "retries": int(retries),
        "duration": round(float(duration), 3),
        "trajectory": dict(trajectory or {}),
        "note": note[:200],
    }
    path = ledger_path(config)
    with _lock, _file_lock(path.with_suffix(".lock"), LOCK_EX):
        _rotate_if_needed(path, now)
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a+b") as stream:
            # A crash can leave a partial final row. Appending directly to it
            # would make both the partial row and the new turn unreadable.
            stream.seek(0, os.SEEK_END)
            end = stream.tell()
            if end:
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    stream.seek(0)
                    tail = stream.read().rpartition(b"\n")[2]
                    try:
                        json.loads(tail)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        stream.truncate(end - len(tail))
                        stream.seek(0, os.SEEK_END)
                    else:
                        stream.seek(0, os.SEEK_END)
                        stream.write(b"\n")
            payload = json.dumps(entry, ensure_ascii=False) + "\n"
            stream.write(payload.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())


def archive_segments(config: Any, destination: Path, days: int) -> int:
    """Move old, closed segments to an explicit directory. Keep all rows.

    The active file is a live append target and is never moved here. Report
    totals continue to read archived segments through ``summarize``.
    """
    if days < 0:
        raise ValueError("Archive age must be non-negative")
    path = ledger_path(config)
    destination = destination.expanduser().resolve()
    if destination == path.parent.resolve():
        return 0
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    cutoff = time.time() - days * 86400
    moved = 0
    with _lock, _file_lock(path.with_suffix(".lock"), LOCK_EX):
        for segment in sorted(path.parent.glob("usage-*.jsonl")):
            if not segment.exists() or segment.stat().st_mtime > cutoff:
                continue
            target = destination / segment.name
            if target.exists():
                target = destination / f"{segment.stem}-{uuid.uuid4().hex}.jsonl"
            try:
                os.replace(segment, target)
                _fsync_directory(destination)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                fd, name = tempfile.mkstemp(dir=destination, prefix=".usage-")
                temp = Path(name)
                try:
                    with os.fdopen(fd, "wb") as out, segment.open("rb") as source:
                        shutil.copyfileobj(source, out)
                        out.flush()
                        os.fsync(out.fileno())
                    os.replace(temp, target)
                    _fsync_directory(destination)
                    segment.unlink()
                finally:
                    temp.unlink(missing_ok=True)
            _fsync_directory(path.parent)
            moved += 1
    # Persist the destination so later budget checks still see archived spend
    # when the environment variable is not carried into a new process.
    _remember_archive(config, destination)
    return moved


def load_entries(path: Path, days: int = 0, archive: Path | None = None, *,
                 session_id: str | None = None) -> list[dict[str, Any]]:
    cutoff = time.time() - days * 86400 if days > 0 else 0
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    if not path.parent.exists():
        return rows
    with _file_lock(path.with_suffix(".lock"), LOCK_SH):
        for source in _ledger_files(path, archive):
            try:
                with source.open("r", encoding="utf-8", errors="replace") as stream:
                    for line in stream:
                        try:
                            row = json.loads(line)
                            if not isinstance(row, dict):
                                continue
                            if session_id is not None and row.get("session") != session_id:
                                continue
                            if float(row.get("ts") or 0) < cutoff:
                                continue
                        except (json.JSONDecodeError, TypeError, ValueError):
                            continue
                        identity = row.get("id")
                        if isinstance(identity, str) and identity:
                            if identity in seen:
                                continue
                            seen.add(identity)
                        rows.append(row)
            except OSError:
                continue
    rows.sort(key=lambda row: float(row.get("ts") or 0))
    return rows


def session_spend(config: Any, session_id: str,
                  receipts: list[dict[str, Any]]) -> tuple[float, bool]:
    """Sum ledger rows without double-counting their bounded UI receipts."""
    archive = archive_pointer(config)
    rows = load_entries(ledger_path(config), archive=archive, session_id=session_id)
    by_turn: dict[str, float] = {}
    known, legacy, fallback, diffs = 0.0, 0.0, 0.0, 0.0
    complete = True
    for row in rows:
        cost = row.get("cost")
        if type(cost) not in {int, float} or not math.isfinite(cost) or cost < 0:
            complete = False
            # A partially priced turn may still have known spend.
            cost = sum(row[key] for key in ("reported_cost", "estimated_cost")
                       if type(row.get(key)) in {int, float} and
                       math.isfinite(row[key]) and row[key] >= 0)
        turn_id = row.get("turn_id")
        if turn_id:
            known += cost
            by_turn[str(turn_id)] = by_turn.get(str(turn_id), 0.0) + cost
        else:
            legacy += cost
    for receipt in receipts:
        receipt_id = receipt.get("id")
        cost = receipt.get("cost")
        known_cost = (type(cost) in {int, float} and math.isfinite(cost)
                      and cost >= 0)
        if receipt_id in by_turn:
            # A multi-model turn writes one ledger row per model. If one row
            # was lost, the durable receipt still carries the full turn cost.
            if known_cost:
                diffs += max(0.0, float(cost) - by_turn[str(receipt_id)])
        elif known_cost:
            fallback += float(cost)
        elif receipt.get("tokens") or (
                receipt.get("steps") and receipt.get("outcome") == "error"):
            complete = False
    # Old ledger rows lack join IDs. Their receipts may overlap, so don't
    # add both subtotals when we can't establish that they're disjoint.
    # Per-turn differences are not alternatives to legacy rows; always add
    # them so a partial multi-model turn cannot disappear.
    return known + diffs + max(legacy, fallback), complete


def summarize(config: Any, days: int = 0,
              archive: Path | None = None) -> dict[str, Any]:
    if archive is None:
        archive = archive_pointer(config)
    rows = load_entries(ledger_path(config), days, archive)
    by_model: dict[str, dict[str, float]] = {}
    totals: dict[str, float] = {"turns": 0, "steps": 0, "prompt_tokens": 0,
                                "cached_tokens": 0, "completion_tokens": 0,
                                "cost": 0.0, "retries": 0,
                                "unknown_cost_turns": 0, "reported_cost": 0.0,
                                "estimated_cost": 0.0, "legacy_cost": 0.0}
    turns: set[str] = set()
    unknown_turns: set[str] = set()
    for index, row in enumerate(rows):
        turn_id = str(row.get("turn_id") or f"legacy:{index}")
        if turn_id not in turns:
            turns.add(turn_id)
            totals["steps"] += float(row.get("steps") or 0)
            totals["retries"] += float(row.get("retries") or 0)
        model = str(row.get("model") or "unknown")
        slot = by_model.setdefault(model, {
            "turns": 0, "prompt_tokens": 0, "cached_tokens": 0,
            "completion_tokens": 0, "cost": 0.0, "unknown_cost_turns": 0})
        slot["turns"] += 1
        slot["prompt_tokens"] += float(row.get("prompt_tokens") or 0)
        slot["cached_tokens"] += float(row.get("cached_tokens") or 0)
        slot["completion_tokens"] += float(row.get("completion_tokens") or 0)
        slot_cost = row.get("cost")
        if isinstance(slot_cost, (int, float)):
            slot["cost"] += float(slot_cost)
        else:
            slot["unknown_cost_turns"] += 1
        totals["prompt_tokens"] += float(row.get("prompt_tokens") or 0)
        totals["cached_tokens"] += float(row.get("cached_tokens") or 0)
        totals["completion_tokens"] += float(row.get("completion_tokens") or 0)
        cost = row.get("cost")
        if isinstance(cost, (int, float)):
            totals["cost"] += float(cost)
        else:
            unknown_turns.add(turn_id)
        if "cost_source" in row:
            totals["reported_cost"] += float(row.get("reported_cost") or 0)
            totals["estimated_cost"] += float(row.get("estimated_cost") or 0)
        elif isinstance(cost, (int, float)):
            totals["legacy_cost"] += float(cost)
    totals["turns"] = len(turns)
    totals["unknown_cost_turns"] = len(unknown_turns)
    from .variance import report as variance_report
    return {"days": days or "all", "totals": totals, "models": by_model,
            "variance": variance_report(rows, float(getattr(
                config, "variance_alert_sigma", 3.0) or 3.0))}
