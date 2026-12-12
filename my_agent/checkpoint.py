"""Lightweight file checkpoints for safe autonomous edits.

Before an edit tool runs, the original file is snapshotted. ``undo`` restores
the most recent snapshot (or a chosen one), so a bad autonomous edit is one
command away from being reversed without git.
"""

from __future__ import annotations

import base64
import json
import os
import time
import uuid
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Iterator

from .safety import is_control, is_sensitive, scrub
from .tools.common import atomic_write_text

MAX_FILE_BYTES = 512_000
MAX_CHECKPOINTS = 25
MIN_SCAN_ENTRIES = 4096
SNAPSHOT_IGNORE = {
    ".git", ".venv", "__pycache__", ".agent_checkpoints", ".sessions",
    ".context_dumps", "node_modules", ".mypy_cache", ".pytest_cache",
    ".agent_hooks", ".worktrees", ".agent_memory.json", "custom_models.json",
    "permissions.json", "approvals.json", "cron.json", ".agent_goals.json",
}


class _ScanLimitExceeded(Exception):
    """The automatic snapshot could not enumerate the whole workspace."""


class CheckpointStore:
    def __init__(self, root: Path, directory: Path | None = None,
                 max_files: int = 500) -> None:
        self.root = root.resolve()
        default = self.root / ".agent_checkpoints"
        if directory is None and default.is_symlink():
            # A repository can commit this symlink. Refusing it prevents a
            # checkpoint prune from walking and deleting arbitrary JSON.
            raise ValueError("Refusing a symlinked .agent_checkpoints directory")
        self.directory = (directory or default).resolve()
        if directory is None and not self.directory.is_relative_to(self.root):
            raise ValueError("Checkpoint directory escapes the workspace")
        self.max_files = max(1, int(max_files))
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _record(path: Path) -> dict[str, Any] | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeError):
            return None
        if (not isinstance(data, dict) or not isinstance(data.get("id"), str)
                or not isinstance(data.get("files"), dict)):
            return None
        return data

    # ------------------------------------------------------------------ #
    def capture(self, paths: Iterable[Path], label: str = "") -> str | None:
        """Snapshot *paths*; return the checkpoint id, or None if nothing to save."""
        files: dict[str, str | None] = {}
        skipped: list[str] = []
        for path in paths:
            try:
                resolved = path.resolve()
                relative = str(resolved.relative_to(self.root))
            except (ValueError, OSError):
                continue
            if is_sensitive(resolved) or is_control(resolved):
                skipped.append(relative)
                continue
            try:
                if resolved.is_file() and resolved.stat().st_size > MAX_FILE_BYTES:
                    skipped.append(relative)
                    continue
                data = resolved.read_bytes()
            except (FileNotFoundError, IsADirectoryError, OSError):
                data = None
            if data is None:
                files[relative] = None
            else:
                try:
                    text = data.decode("utf-8")
                except UnicodeDecodeError:
                    # Binary or non-UTF-8 content must round-trip byte-for-byte.
                    files[relative] = "base64:" + base64.b64encode(data).decode("ascii")
                else:
                    if scrub(text) != text:
                        # Never persist a secret into a checkpoint snapshot.
                        skipped.append(relative)
                        continue
                    if text.startswith("base64:"):
                        # Keep the text/binary tag unambiguous on restore.
                        files[relative] = ("base64:" +
                                           base64.b64encode(data).decode("ascii"))
                    else:
                        files[relative] = text
        if not files and not label.startswith("step-"):
            return None
        cid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:5]
        record = {
            "id": cid,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "label": label,
            "files": files,
            "skipped": skipped,
        }
        target = self.directory / f"{cid}.json"
        atomic_write_text(target, json.dumps(record, ensure_ascii=False, indent=2))
        self._prune()
        return cid

    def _iter_workspace_paths(self, entry_limit: int | None = None) -> Iterator[Path]:
        pending = [self.root]
        seen = 0
        while pending:
            try:
                with os.scandir(pending.pop()) as entries:
                    for entry in entries:
                        seen += 1
                        if entry_limit is not None and seen > entry_limit:
                            raise _ScanLimitExceeded
                        if entry.name in SNAPSHOT_IGNORE or entry.name.endswith(".pyc"):
                            continue
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                pending.append(Path(entry.path))
                            elif entry.is_file():
                                yield Path(entry.path)
                        except OSError:
                            continue
            except OSError:
                continue

    def workspace_paths(self, limit: int | None = None, *,
                        entry_limit: int | None = None) -> list[Path]:
        paths = self._iter_workspace_paths(entry_limit)
        try:
            return list(islice(paths, limit))
        finally:
            paths.close()

    def _scan_budget(self) -> int:
        return max(MIN_SCAN_ENTRIES, 8 * (self.max_files + 1))

    def capture_workspace(self, label: str = "step") -> str | None:
        """Snapshot all eligible files, bounded by file and traversal counts.

        Large trees such as a home directory are skipped rather than copied
        into every step checkpoint. Edit-level snapshots still protect edits.
        """
        try:
            paths = self.workspace_paths(limit=self.max_files + 1,
                                         entry_limit=self._scan_budget())
        except _ScanLimitExceeded:
            return None
        if len(paths) > self.max_files:
            return None
        return self.capture(paths, label=label)

    def _eligible(self, path: Path) -> bool:
        """Mirror capture()'s skip rules so undo never deletes skipped files."""
        try:
            resolved = path.resolve()
            resolved.relative_to(self.root)
            if is_sensitive(resolved) or is_control(resolved):
                return False
            if resolved.is_file() and resolved.stat().st_size > MAX_FILE_BYTES:
                return False
        except (ValueError, OSError):
            return False
        return True

    def record_creations(self, checkpoint_id: str, *, bounded: bool = False) -> None:
        """Mark files created since a checkpoint as absent in that checkpoint."""
        path = self.directory / f"{checkpoint_id}.json"
        data = self._record(path)
        if data is None:
            return
        label = str(data.get("label") or "")
        if not label.startswith(("step-", "redo")):
            # Edit-only snapshots contain one file; treating them as a
            # full-workspace snapshot would mark everything else as deleted.
            return
        files = data.get("files") or {}
        skipped = set(data.get("skipped") or [])
        changed = False
        try:
            for item in self._iter_workspace_paths(self._scan_budget() if bounded else None):
                if not self._eligible(item):
                    continue
                try:
                    relative = str(item.resolve().relative_to(self.root))
                except ValueError:
                    continue
                if relative in skipped:
                    continue
                if relative not in files:
                    files[relative] = None
                    changed = True
        except _ScanLimitExceeded:
            # Do not persist an incomplete scan. Explicit undo and rewind
            # rescan without a budget before restoring a whole-step snapshot.
            return
        if changed:
            data["files"] = files
            atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))

    def list(self) -> list[dict[str, Any]]:
        rows = []
        for path in sorted(self.directory.glob("*.json"), reverse=True):
            data = self._record(path)
            if data is None:
                continue
            rows.append({
                "id": data.get("id", path.stem),
                "created": data.get("created", ""),
                "label": data.get("label", ""),
                "files": len(data.get("files") or {}),
            })
        return rows

    def restore(self, cid: str = "") -> list[str]:
        """Restore the requested (or latest) checkpoint; return restored paths."""
        paths = sorted(self.directory.glob("*.json"), reverse=True)
        if cid:
            matches = [p for p in paths if p.stem == cid or p.stem.startswith(cid)]
            if not matches:
                raise ValueError(f"No checkpoint matching {cid}")
            paths = matches
        data = None
        for path in paths:
            data = self._record(path)
            if data is not None:
                break
        if data is None:
            raise ValueError("No valid checkpoints available")
        restored: list[str] = []
        for relative, content in data["files"].items():
            target = (self.root / relative).resolve()
            try:
                target.relative_to(self.root)
            except ValueError:
                continue
            if is_sensitive(target) or is_control(target) or target.is_dir():
                continue
            if content is None:
                if target.exists():
                    target.unlink()
            elif not isinstance(content, str):
                continue
            elif content.startswith("base64:"):
                try:
                    payload = base64.b64decode(content[7:], validate=True)
                except (ValueError, TypeError):
                    raise ValueError(f"Invalid base64 checkpoint entry: {relative}") from None
                target.parent.mkdir(parents=True, exist_ok=True)
                from .tools.common import atomic_write_bytes
                atomic_write_bytes(target, payload, mode=None)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                # Preserve the captured line endings exactly; Windows text mode
                # would otherwise turn every CRLF into CRCRLF.
                from .tools.common import atomic_write_bytes
                atomic_write_bytes(target, content.encode("utf-8"), mode=None)
            restored.append(relative)
        return restored

    # ------------------------------------------------------------------ #
    def _prune(self) -> None:
        paths = sorted(self.directory.glob("*.json"), reverse=True)
        edits, steps = [], []
        for path in paths:
            data = self._record(path)
            if data is None:
                # Foreign or damaged JSON is not ours to delete.
                continue
            label = data.get("label", "")
            (steps if str(label).startswith("step-") else edits).append(path)
        keep = set(edits[:10] + steps[: max(0, MAX_CHECKPOINTS - len(edits[:10]))])
        for path in paths:
            if path not in keep and self._record(path) is not None:
                try:
                    path.unlink()
                except OSError:
                    pass
