"""Portable .gitignore-aware file walking, with optional ripgrep acceleration.

The walker is pure Python so it works on Termux and any platform without
native tooling. When ``rg`` is installed, :func:`ripgrep_hits` uses it for a
fast first pass; ripgrep honours .gitignore natively.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import stat
import subprocess
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Iterator


# Always skipped: harness state, virtualenvs and bytecode caches.
BUILTIN_IGNORES = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".sessions",
    ".agent_checkpoints", ".agent_hooks", ".context_dumps", ".worktrees",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode",
})
IGNORE_FILE_NAMES = (".gitignore", ".emberignore")
_MATCHER_CACHE_MAX = 32
_MATCHER_CACHE: "OrderedDict[tuple, IgnoreMatcher]" = OrderedDict()
_MATCHER_LOCK = threading.RLock()


def _read_ignore_text(path: Path) -> str | None:
    """Read a regular, non-symlink ignore file completely."""
    try:
        info = os.lstat(path)
    except OSError:
        return None
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        handle = os.fdopen(fd, "rb")
    except (OSError, ValueError):
        try:
            os.close(fd)
        except OSError:
            pass
        return None
    try:
        with handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode):
                return None
            return handle.read().decode("utf-8", errors="ignore")
    except (OSError, ValueError):
        return None


def _file_stamp(path: Path) -> tuple | None:
    try:
        info = os.lstat(path)
    except OSError:
        return None
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        return None
    return (str(path), info.st_dev, info.st_ino, info.st_mtime_ns,
            info.st_ctime_ns, info.st_size)


def _ignore_stamps(root: Path) -> tuple:
    return tuple(_file_stamp(root / name) for name in IGNORE_FILE_NAMES)


def clear_matcher_cache() -> None:
    """Drop cached ignore matchers (used by tests and config reloads)."""
    with _MATCHER_LOCK:
        _MATCHER_CACHE.clear()


def _compile_fnmatch(pattern: str) -> re.Pattern[str]:
    """Compile using stdlib fnmatch.translate so malformed ranges stay safe."""
    try:
        translated = fnmatch.translate(pattern)
        return re.compile(translated)
    except (re.error, ValueError):
        return re.compile(r"(?!)")


def _component_prefilter(pattern: str) -> re.Pattern[str] | None:
    try:
        translated = fnmatch.translate(pattern)
        if not translated.startswith("(?s:") or not translated.endswith(("\\z", "\\Z")):
            return None
        return re.compile("(?s:^(?:.*/)?" + translated[4:-3] + r"(?:/.*)?\Z)")
    except (re.error, ValueError):
        return None


@lru_cache(maxsize=4096)
def _prepare_pattern(pattern: str) -> tuple:
    anchored = pattern.startswith("/")
    body = pattern[1:] if anchored else pattern
    if "/" in body or anchored:
        segments = tuple(
            None if segment == "**" else _compile_fnmatch(segment)
            for segment in body.split("/")
        )
        return ("path", segments)
    return ("component", _compile_fnmatch(pattern),
            _component_prefilter(pattern))


def _match_parts(parts: list[str], segments: tuple) -> bool:
    matched = [True] + [False] * len(parts)
    for segment in segments:
        if segment is None:
            for index in range(1, len(matched)):
                if matched[index - 1]:
                    matched[index] = True
        else:
            updated = [False] * (len(parts) + 1)
            for index, part in enumerate(parts):
                if matched[index] and segment.match(part) is not None:
                    updated[index + 1] = True
            matched = updated
        if not any(matched):
            return False
    return matched[-1]


def _rule_matches(prepared: tuple, parts: list[str], rel: str) -> bool:
    if prepared[0] == "component":
        exact, candidate = prepared[1], prepared[2]
        if candidate is not None and candidate.match(rel) is None:
            return False
        return any(exact.match(part) is not None for part in parts)
    return _match_parts(parts, prepared[1])


def _evaluate_rules(rules: tuple[tuple[bool, tuple], ...],
                    parts: list[str], rel: str) -> bool | None:
    result: bool | None = None
    for negated, prepared in rules:
        if _rule_matches(prepared, parts, rel):
            result = not negated
    return result


def _prepare_rules(patterns: list[tuple[bool, str]]) -> tuple[tuple[bool, tuple], ...]:
    return tuple((negated, _prepare_pattern(pattern))
                 for negated, pattern in patterns if pattern)


class IgnoreMatcher:
    """A small, compiled .gitignore matcher.

    Instances are immutable once constructed so they can be shared from the
    bounded cache in :func:`matcher_for`.
    """

    def __init__(self, root: Path, extra: list[str] | None = None,
                 texts: tuple[str | None, ...] | None = None) -> None:
        self.root = root
        if texts is None:
            texts = tuple(_read_ignore_text(root / name)
                          for name in IGNORE_FILE_NAMES)
        self._texts = tuple(texts)
        patterns: list[tuple[bool, str]] = []
        for text in self._texts:
            if text:
                patterns.extend(self._patterns_from_text(text))
        for pattern in extra or []:
            if pattern.strip():
                patterns.append((False, pattern.strip()))
        self.patterns: tuple[tuple[bool, str], ...] = tuple(patterns)
        self._rules = _prepare_rules(patterns)

    @staticmethod
    def _patterns_from_text(text: str) -> list[tuple[bool, str]]:
        """Parse every rule; ignore files are never silently truncated."""
        patterns: list[tuple[bool, str]] = []
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            negated = line.startswith("!")
            if negated:
                line = line[1:]
            line = line.rstrip("/")
            if line:
                patterns.append((negated, line))
        return patterns

    def ignored(self, rel: str, is_dir: bool = False) -> bool:
        rel = rel.replace(os.sep, "/").strip("/")
        if not rel:
            return False
        parts = rel.split("/")
        # Builtin ignores are enforced after user patterns and cannot be
        # re-enabled with a negation rule, so check them first.
        if any(part in BUILTIN_IGNORES for part in parts):
            return True
        return bool(_evaluate_rules(self._rules, parts, rel))


def matcher_for(root: Path, extra: tuple[str, ...] | list[str] | None = None) -> IgnoreMatcher:
    """Return a cached immutable matcher for *root*'s ignore files.

    Cache entries are keyed by the root path, each ignore file's identity and
    timestamps (device, inode, mtime_ns, ctime_ns, size), and its current
    text, so edits and replacements invalidate even within one timestamp tick.
    The cache is an LRU bounded by ``_MATCHER_CACHE_MAX``.
    """
    extra_key = tuple(
        str(pattern).strip() for pattern in (extra or ()) if str(pattern).strip()
    )
    texts = tuple(_read_ignore_text(root / name) for name in IGNORE_FILE_NAMES)
    key = (os.path.abspath(os.fspath(root)), extra_key,
           _ignore_stamps(root), texts)
    with _MATCHER_LOCK:
        cached = _MATCHER_CACHE.get(key)
        if cached is not None:
            _MATCHER_CACHE.move_to_end(key)
            return cached
    matcher = IgnoreMatcher(root, list(extra_key) if extra_key else None,
                            texts=texts)
    with _MATCHER_LOCK:
        existing = _MATCHER_CACHE.get(key)
        if existing is not None:
            _MATCHER_CACHE.move_to_end(key)
            return existing
        _MATCHER_CACHE[key] = matcher
        while len(_MATCHER_CACHE) > _MATCHER_CACHE_MAX:
            _MATCHER_CACHE.popitem(last=False)
        return matcher


def _is_junction(path: Path) -> bool:
    is_junction = getattr(os.path, "isjunction", None)
    if os.name == "nt" and is_junction is not None:
        try:
            return bool(is_junction(path))
        except OSError:
            return True
    return False


def _inside(path: Path, base: Path, base_resolved: Path | None = None) -> bool:
    try:
        root = base_resolved if base_resolved is not None else base.resolve()
        path.resolve().relative_to(root)
        return True
    except (ValueError, OSError, RuntimeError):
        return False


def _scandir_sorted(path: Path) -> list[os.DirEntry[str]]:
    try:
        with os.scandir(path) as entries:
            return sorted(entries, key=lambda entry: entry.name)
    except OSError:
        return []


def _file_glob_matches(rel: str, name: str, file_glob: str) -> bool:
    if file_glob in {"*", "**/*"}:
        return True
    return fnmatch.fnmatch(rel, file_glob) or fnmatch.fnmatch(name, file_glob)


def _local_gitignore_rules(directory: Path) -> tuple:
    text = _read_ignore_text(directory / ".gitignore")
    if not text:
        return ()
    return _prepare_rules(IgnoreMatcher._patterns_from_text(text))


def iter_files(base: Path, matcher: IgnoreMatcher | None = None,
               file_glob: str = "*") -> Iterator[Path]:
    """Yield non-ignored regular files under *base* in deterministic order.

    Traversal never follows symlinks or directory junctions. Entries are
    sorted by name at every level so repeated scans are stable. Each directory
    is resolved and verified inside the walk root before descent, and nested
    ``.gitignore`` files are applied relative to their directory.
    """
    base = Path(base)
    matcher = matcher or matcher_for(base)
    root_resolved = base.resolve()
    layers: list[tuple[int, tuple]] = []

    def ignored(rel: str, is_dir: bool = False) -> bool:
        parts = rel.split("/")
        if any(part in BUILTIN_IGNORES for part in parts):
            return True
        result = _evaluate_rules(matcher._rules, parts, rel)
        for depth, rules in layers:
            if len(parts) <= depth:
                continue
            local_parts = parts[depth:]
            local = _evaluate_rules(rules, local_parts, "/".join(local_parts))
            if local is not None:
                result = local
        return bool(result)

    stack: list[tuple[str, Iterator[os.DirEntry[str]], int | None]] = [
        ("", iter(_scandir_sorted(base)), None)
    ]
    while stack:
        rel_dir, entries, added_depth = stack[-1]
        try:
            entry = next(entries)
        except StopIteration:
            stack.pop()
            if (added_depth is not None and layers
                    and layers[-1][0] == added_depth):
                layers.pop()
            continue
        name = entry.name
        rel = f"{rel_dir}/{name}" if rel_dir else name
        try:
            if entry.is_symlink():
                continue
        except OSError:
            continue
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
        except OSError:
            continue
        path = Path(entry.path)
        if is_dir:
            if _is_junction(path):
                continue
            if ignored(rel, is_dir=True):
                continue
            if not _inside(path, base, root_resolved):
                continue
            if path.is_symlink():
                continue
            depth = len(rel.split("/"))
            local_rules = _local_gitignore_rules(path)
            added: int | None = None
            if local_rules:
                layers.append((depth, local_rules))
                added = depth
            stack.append((rel, iter(_scandir_sorted(path)), added))
            continue
        if _is_junction(path):
            continue
        try:
            if not entry.is_file(follow_symlinks=False):
                continue
        except OSError:
            continue
        if ignored(rel):
            continue
        if not _file_glob_matches(rel, name, file_glob):
            continue
        yield path


class RipgrepHits(list):
    """List of hit strings that also reports whether output was truncated."""

    def __init__(self, items: list[str] | tuple[str, ...] = (),
                 truncated: bool = False) -> None:
        super().__init__(items)
        self.truncated = bool(truncated)


def _rg_exclude_globs() -> list[str]:
    globs: list[str] = []
    for name in sorted(BUILTIN_IGNORES):
        globs.extend((f"!**/{name}", f"!**/{name}/**"))
    # Keep ripgrep away from the same protected names/suffixes the tool layer
    # refuses to expose. Hits are filtered again by the caller.
    try:
        from .safety import PROTECTED_NAMES, PROTECTED_PARTS, PROTECTED_SUFFIXES
    except Exception:  # pragma: no cover - defensive circular-import guard
        return globs
    for name in sorted(PROTECTED_NAMES):
        globs.append(f"!**/{name}")
    for part in sorted(PROTECTED_PARTS):
        globs.append(f"!**/{part}/**")
    for suffix in sorted(PROTECTED_SUFFIXES):
        globs.append(f"!**/*{suffix}")
    return globs


def _simple_rg_glob(file_glob: str) -> bool:
    if file_glob in {"*", "**/*"}:
        return False
    if any(char in file_glob for char in "/[]\\"):
        return False
    return "**" not in file_glob


def ripgrep_hits(pattern: str, base: Path, file_glob: str = "*",
                 limit: int = 150) -> list[str] | None:
    """Use ``rg`` when installed; return ``None`` when unavailable/failed.

    Returns a :class:`RipgrepHits` list (a normal list subclass) with
    ``truncated`` when more than *limit* matching lines were produced.
    Falls back to the Python engine whenever ripgrep cannot faithfully apply
    Ember's rules (unsupported ``file_glob``, custom ``.emberignore``,
    unsupported regex/flag) and never buffers unbounded output.
    """
    try:
        if not base.is_dir():
            return None
        if (base / ".emberignore").exists():
            # ripgrep does not discover Ember's custom ignore file; use the
            # Python walker when one is present so results stay consistent.
            return None
        if (base / ".gitignore").is_symlink():
            return None
    except OSError:
        return None
    if file_glob not in {"*", "**/*"} and not _simple_rg_glob(file_glob):
        # Filtering after rg's limited output could discard every kept hit;
        # fall back before capping so the Python walker applies file_glob.
        return None
    executable = shutil.which("rg")
    if not executable:
        return None
    limit = max(1, int(limit))
    args = [
        executable, "-n", "--no-heading", "--color", "never",
        "--no-require-git", "--hidden", "--no-config",
        "--max-filesize", "2M",
        "-e", pattern,
    ]
    if _simple_rg_glob(file_glob):
        args += ["--glob", file_glob]
    for glob in _rg_exclude_globs():
        args += ["--glob", glob]
    args.append(".")
    try:
        proc = subprocess.Popen(
            args, cwd=base, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace",
        )
    except (OSError, ValueError):
        return None
    timed_out = threading.Event()

    def _kill() -> None:
        timed_out.set()
        try:
            proc.kill()
        except OSError:
            pass

    timer = threading.Timer(20.0, _kill)
    timer.daemon = True
    timer.start()
    from .safety import scrub

    lines: list[str] = []
    hit_limit = False
    return_code: int | None = None
    try:
        if proc.stdout is None:
            return None
        for raw in proc.stdout:
            if len(lines) >= limit:
                hit_limit = True
                break
            line = raw.strip()
            if line:
                lines.append(scrub(line)[:200])
        if hit_limit:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                return_code = proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    return_code = proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    return_code = None
        else:
            return_code = proc.wait(timeout=2.0)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    finally:
        timer.cancel()
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except OSError:
            pass
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=1.0)
            except subprocess.SubprocessError:
                pass
    if timed_out.is_set():
        return None
    if hit_limit:
        return RipgrepHits(lines[:limit], truncated=True)
    if return_code not in (0, 1):
        return None
    return RipgrepHits(lines[:limit], truncated=False)
