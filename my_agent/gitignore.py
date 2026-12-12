"""Portable .gitignore-aware file walking, with optional ripgrep acceleration.

The walker is pure Python so it works on Termux and any platform without
native tooling. When ``rg`` is installed, :func:`ripgrep_hits` uses it for a
fast first pass; ripgrep honours .gitignore natively.
"""

from __future__ import annotations

import fnmatch
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterator


# Always skipped: harness state, virtualenvs and bytecode caches.
BUILTIN_IGNORES = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".sessions",
    ".agent_checkpoints", ".agent_hooks", ".context_dumps", ".worktrees",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode",
})


class IgnoreMatcher:
    """A small, line-oriented .gitignore matcher."""

    def __init__(self, root: Path, extra: list[str] | None = None) -> None:
        self.root = root
        self.patterns: list[tuple[bool, str]] = []
        for gitignore in (root / ".gitignore", root / ".emberignore"):
            if gitignore.is_file():
                self._load(gitignore)
        for pattern in extra or []:
            if pattern.strip():
                self.patterns.append((False, pattern.strip()))

    def _load(self, path: Path) -> None:
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            negated = line.startswith("!")
            if negated:
                line = line[1:]
            self.patterns.append((negated, line.rstrip("/")))

    @staticmethod
    def _matches(rel: str, is_dir: bool, pattern: str) -> bool:
        if pattern.startswith("/"):
            pattern = pattern[1:]
            return fnmatch.fnmatch(rel, pattern) or (is_dir and rel == pattern)
        if "/" in pattern:
            return (fnmatch.fnmatch(rel, pattern)
                    or fnmatch.fnmatch(rel, pattern + "/**"))
        return any(fnmatch.fnmatch(part, pattern) for part in rel.split("/"))

    def ignored(self, rel: str, is_dir: bool = False) -> bool:
        rel = rel.replace(os.sep, "/").strip("/")
        if not rel:
            return False
        result = False
        for negated, pattern in self.patterns:
            if self._matches(rel, is_dir, pattern):
                result = not negated
        parts = rel.split("/")
        if any(part in BUILTIN_IGNORES for part in parts):
            result = True
        return result


def _is_reparse(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(os.path, "isjunction", None)
    if os.name == "nt" and is_junction is not None:
        try:
            return bool(is_junction(path))
        except OSError:
            return True
    return False


def _inside(path: Path, base: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except (ValueError, OSError):
        return False


def iter_files(base: Path, matcher: IgnoreMatcher | None = None,
               file_glob: str = "*") -> Iterator[Path]:
    """Yield non-ignored files under *base*, never through reparse points."""
    matcher = matcher or IgnoreMatcher(base)
    for current, dirs, files in os.walk(base):
        kept: list[str] = []
        for name in dirs:
            path = Path(current) / name
            rel = os.path.relpath(path, base)
            if _is_reparse(path) or not _inside(path, base):
                continue
            if not matcher.ignored(rel, is_dir=True):
                kept.append(name)
        dirs[:] = kept
        for name in files:
            path = Path(current) / name
            if _is_reparse(path) or not _inside(path, base):
                continue
            rel = path.relative_to(base).as_posix()
            if matcher.ignored(rel):
                continue
            if file_glob not in {"*", "**/*"}:
                if not (fnmatch.fnmatch(rel, file_glob)
                        or fnmatch.fnmatch(name, file_glob)):
                    continue
            yield path


def ripgrep_hits(pattern: str, base: Path, file_glob: str = "*",
                 limit: int = 150) -> list[str] | None:
    """Use ``rg`` when installed; return ``None`` when unavailable/failed."""
    executable = shutil.which("rg")
    if not executable:
        return None
    args = [executable, "-n", "--no-heading", "--color", "never", "--no-require-git",
            "--max-count", "1", "-e", pattern]
    if file_glob not in {"*", "**/*"}:
        args += ["--glob", file_glob]
    for name in sorted(BUILTIN_IGNORES):
        args += ["--glob", f"!{name}/**"]
    args.append(".")
    try:
        proc = subprocess.run(args, cwd=base, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode not in (0, 1):
        return None
    from .safety import scrub
    return [scrub(line.strip())[:200] for line in proc.stdout.splitlines()[:limit]]
