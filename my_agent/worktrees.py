"""Safe git worktree management (OpenCode / Hermes worktree lanes)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


class WorktreeError(RuntimeError):
    pass


class WorktreeManager:
    def __init__(self, root: Path, *, allow_mutations: bool = True) -> None:
        self.root = root.resolve()
        raw_base = self.root / ".worktrees"
        if raw_base.is_symlink():
            raise WorktreeError("Refusing a symlinked .worktrees directory")
        self.base = raw_base.resolve()
        if not self.base.is_relative_to(self.root):
            raise WorktreeError("Worktree directory escapes the workspace")
        self.allow_mutations = allow_mutations

    def _git(self, *args: str, cwd: Path | None = None) -> str:
        proc = subprocess.run(
            ["git", *args], cwd=cwd or self.root, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode:
            raise WorktreeError((proc.stderr or proc.stdout).strip()[:400])
        return proc.stdout.strip()

    def is_repo(self) -> bool:
        proc = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"],
                              cwd=self.root, capture_output=True, text=True, encoding="utf-8", errors="replace")
        return proc.returncode == 0 and proc.stdout.strip() == "true"

    def create(self, name: str) -> Path:
        if not self.allow_mutations:
            raise WorktreeError("Host worktree mutations are disabled when kernel isolation is required")
        if not self.is_repo():
            raise WorktreeError("workspace is not a git repository")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in name)
        if not safe:
            raise WorktreeError("invalid worktree name")
        self.base.mkdir(parents=True, exist_ok=True)
        target = self.base / safe
        if target.exists():
            raise WorktreeError(f"worktree {safe} already exists")
        try:
            self._git("worktree", "add", "-b", safe, str(target))
        except WorktreeError:
            # Branch already exists: attach it instead of creating a new one.
            self._git("worktree", "add", str(target), safe)
        return target

    def list(self) -> list[dict[str, Any]]:
        if not self.is_repo():
            return []
        output = self._git("worktree", "list", "--porcelain")
        rows: list[dict[str, str]] = []
        current: dict[str, str] = {}
        for line in output.splitlines():
            if not line:
                if current:
                    rows.append(current)
                current = {}
                continue
            key, _, value = line.partition(" ")
            current[key] = value
        if current:
            rows.append(current)
        return [{"path": row.get("worktree", ""),
                 "branch": row.get("branch", "detached"),
                 "state": row.get("state", "")} for row in rows]

    def remove(self, name: str, force: bool = False) -> str:
        if not self.allow_mutations:
            raise WorktreeError("Host worktree mutations are disabled when kernel isolation is required")
        target = (self.base / name).resolve()
        if not target.exists() or not target.is_relative_to(self.base):
            raise WorktreeError(f"no managed worktree named {name}")
        args = ["worktree", "remove"]
        if force:
            args.append("--force")
        args.append(str(target))
        self._git(*args)
        return f"removed worktree {name}"
