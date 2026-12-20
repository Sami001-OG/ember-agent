"""Core tools: files, search, terminal, processes, code execution, math, time."""

from __future__ import annotations

import ast
import difflib
import fnmatch
import operator
import re
import shlex
import sqlite3
import time
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..gitignore import iter_files, ripgrep_hits
from ..verify import check_command_hint
from ..verify import detect_command as detect_verify_command, run as run_verify
from ..safety import (hardline, is_control, is_sensitive, safe_env,
                      scan_injection, scrub)
from .common import (atomic_write_bytes, denied_result, invalidate_bytecode,
                     json_result, redact, safe_path, truncate)
from .processes import ProcessManager, run_foreground
from .registry import Tool, ToolContext, register

# ---------- safe arithmetic ----------
def _bounded_pow(base, exp):
    if not isinstance(exp, int) or exp < 0 or exp > 4096:
        raise ValueError("exponent out of range (0..4096)")
    result = operator.pow(base, exp)
    if isinstance(result, int) and result.bit_length() > 100_000:
        raise ValueError("result too large")
    return result


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def calculator(ctx: ToolContext, expression: str) -> str:
    try:
        value = _eval_node(ast.parse(expression, mode="eval").body)
        return json_result(result=value)
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def current_time(ctx: ToolContext) -> str:
    return json_result(utc=datetime.now(timezone.utc).isoformat())


def read_file(ctx: ToolContext, path: str, offset: int = 0, limit: int = 0) -> str:
    try:
        import os
        import stat as _stat

        target = safe_path(ctx.config.workdir, path)
        if is_sensitive(target) or is_control(target):
            return json_result(error="Refusing to read a protected path")
        if target.exists() and not target.is_file():
            return json_result(error="Refusing to read a non-regular file")
        try:
            offset = int(offset)
            limit = int(limit)
        except (TypeError, ValueError):
            return json_result(error="offset and limit must be integers")
        if offset < 0 or limit < 0:
            return json_result(error="offset and limit must be non-negative")

        cache = getattr(ctx, "read_cache", None)
        raw = b""
        info = None
        stable = False
        try:
            for _attempt in range(2):
                with open(target, "rb") as handle:
                    before = os.fstat(handle.fileno())
                    if not _stat.S_ISREG(before.st_mode):
                        return json_result(error="Refusing to read a non-regular file")
                    if before.st_size > 2_000_000:
                        return json_result(error="Refusing to read a file larger than 2 MB")
                    data = handle.read(2_000_001)
                    after = os.fstat(handle.fileno())
                if len(data) > 2_000_000:
                    return json_result(error="Refusing to read a file larger than 2 MB")
                before_stamp = (before.st_dev, before.st_ino,
                                before.st_ctime_ns, before.st_mtime_ns,
                                before.st_size)
                after_stamp = (after.st_dev, after.st_ino,
                               after.st_ctime_ns, after.st_mtime_ns,
                               after.st_size)
                raw, info = data, after
                if before_stamp == after_stamp and len(data) == after.st_size:
                    stable = True
                    break
        except FileNotFoundError:
            return json_result(error="cannot stat file")
        except OSError as exc:
            return json_result(error=str(exc))

        cache_key = None
        if cache is not None and info is not None:
            cache_key = (str(target), info.st_dev, info.st_ino,
                         info.st_ctime_ns, info.st_mtime_ns, info.st_size,
                         offset, limit)
            if stable and cache_key in cache:
                duplicate = {"path": str(target), "cached": True,
                             "note": ("Already read with the same range in this turn; "
                                      "content is above. Use a different offset/limit "
                                      "to force a full read.")}
                if not getattr(ctx.config, "compact_report_metadata", False):
                    duplicate["excerpt"] = str(cache.get(cache_key) or "")[:800]
                return json_result(**duplicate)

        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            encoding = "utf-16"
        else:
            encoding = "utf-8"
        content = raw.decode(encoding, errors="replace")
        all_lines = content.splitlines()
        total_lines = len(all_lines)
        if limit:
            lines = all_lines[offset:offset + limit]
        elif offset:
            lines = all_lines[offset:]
        else:
            lines = all_lines
        numbered = ("\n".join(f"{i + offset + 1}| {line}" for i, line in enumerate(lines))
                    if getattr(ctx.config, "compact_read_numbers", False)
                    else "\n".join(f"{i + offset + 1:5d} | {line}"
                                   for i, line in enumerate(lines)))
        scrubbed = scrub(numbered)
        max_output = ctx.config.max_output
        truncated = len(scrubbed) > max_output
        rendered = truncate(scrubbed, max_output)
        if truncated:
            shown = scrubbed[:max_output]
            complete_lines = shown.count("\n")
            returned_lines = complete_lines + (
                1 if shown and not shown.endswith("\n") else 0)
            next_offset = offset + complete_lines
        else:
            returned_lines = len(lines)
            next_offset = offset + len(lines)
        result: dict[str, Any] = {
            "path": str(target), "total_lines": total_lines,
            "offset": offset, "limit": limit,
            "returned_lines": returned_lines, "truncated": truncated,
            "content": rendered,
        }
        if truncated:
            result["next_offset"] = next_offset
            result["hint"] = (
                f"Output truncated after {returned_lines} line(s); call read_file "
                f"with offset={next_offset} (and optionally a smaller limit) "
                "to read the rest.")
        if cache is not None and cache_key is not None and stable and not truncated:
            if len(cache) >= 64:
                try:
                    cache.pop(next(iter(cache)))
                except (StopIteration, TypeError):
                    pass
            cache[cache_key] = (
                "" if getattr(ctx.config, "compact_report_metadata", False)
                else rendered[:800])
        return json_result(**result)
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


import threading as _threading

_WRITE_LOCKS: dict[str, _threading.Lock] = {}
_WRITE_LOCKS_GUARD = _threading.Lock()


def _path_write_lock(target: Path) -> _threading.Lock:
    """Per-file lock serializing workspace writes within this process.

    Sibling subagents share one workspace by default; without coordination
    two writers can interleave/tear each other's files. The lock is held
    only for the atomic replace itself -- stale-read patch conflicts still
    surface as patch errors instead of silent corruption.
    """
    key = str(target.resolve())
    with _WRITE_LOCKS_GUARD:
        return _WRITE_LOCKS.setdefault(key, _threading.Lock())


def _record_change(ctx: ToolContext, path: str, added: int, removed: int,
                   action: str) -> None:
    hub = getattr(ctx, "activity_hub", None)
    if hub is not None:
        hub.publish("change.recorded", getattr(ctx, "lineage", None),
                    label=str(path)[:200], path=str(path)[:1000],
                    action=action, added=int(added), removed=int(removed))


def _write_workspace(target: Path, data: bytes) -> None:
    """Atomically replace a regular workspace file without widening its mode."""
    import stat

    with _path_write_lock(target):
        mode: int | None = None
        if target.exists():
            info = target.stat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"not a regular file: {target.name}")
            mode = stat.S_IMODE(info.st_mode)
            if not mode & stat.S_IWUSR:
                raise PermissionError(f"file is read-only: {target.name}")
        atomic_write_bytes(target, data, mode=mode)


def _diffstat(old_text: str, new_text: str) -> tuple[int, int]:
    """(added, removed) line counts for a text change, via SequenceMatcher."""
    added = removed = 0
    matcher = difflib.SequenceMatcher(
        None, old_text.splitlines(), new_text.splitlines())
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in {"replace", "insert"}:
            added += j2 - j1
        if tag in {"replace", "delete"}:
            removed += i2 - i1
    return added, removed


def write_file(ctx: ToolContext, path: str, content: str) -> str:
    try:
        target = safe_path(ctx.config.workdir, path)
        if is_control(target) or is_sensitive(target):
            return json_result(error="Refusing to write a protected path")
        existing_text: str | None = "" if not target.is_file() else None
        if target.is_file():
            try:
                with open(target, "r", encoding="utf-8", newline="") as handle:
                    existing = handle.read()
                existing_text = existing
                if existing == content:
                    return json_result(
                        path=str(target), bytes=len(content.encode()),
                        changed=False,
                        note="file already had this exact content; nothing written")
            except (OSError, UnicodeDecodeError):
                pass
        _write_workspace(target, content.encode("utf-8"))
        if target.suffix == ".py":
            invalidate_bytecode(target)
        report = {"path": str(target), "bytes": len(content.encode()),
                  "changed": True}
        if existing_text is not None:
            added, removed = _diffstat(existing_text, content)
            report["added"], report["removed"] = added, removed
            _record_change(ctx, str(target), added, removed, "write")
        if target.suffix == ".py":
            try:
                compile(content, str(target), "exec")
                report["syntax_ok"] = True
            except SyntaxError as exc:
                report["syntax_ok"] = False
                report["syntax_error"] = f"{exc.msg} (line {exc.lineno})"
        return json_result(**report)
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def _patch_hints(text: str, old: str) -> dict[str, Any]:
    """Give the model concrete nearby lines when an exact patch misses."""
    needle = (old.splitlines() or [""])[0].strip()
    if not needle:
        return {}
    scored: list[tuple[float, int, str]] = []
    for number, line in enumerate(text.splitlines(), 1):
        candidate = line.strip()
        if not candidate:
            continue
        ratio = difflib.SequenceMatcher(None, needle, candidate).ratio()
        if ratio >= 0.45:
            scored.append((ratio, number, candidate[:200]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return {
        "candidates": [{"line": number, "text": value}
                       for _, number, value in scored[:3]],
        "hint": "Use the exact text from a candidate line, or read_file "
                "with offset/limit before retrying.",
    }


def patch(ctx: ToolContext, path: str, old: str = "", new: str = "",
          mode: str = "replace", replace_all: bool = False) -> str:
    """Search/replace, append, or prepend text in a file."""
    try:
        target = safe_path(ctx.config.workdir, path)
        if is_control(target) or is_sensitive(target):
            return json_result(error="Refusing to edit a protected path")
        if target.exists() and not target.is_file():
            return json_result(error="Refusing to edit a non-regular file")
        text = target.read_bytes().decode("utf-8") if target.exists() else ""
        target_crlf = "\r\n" in text
        match_text = text.replace("\r\n", "\n") if target_crlf else text
        match_old = old.replace("\r\n", "\n") if target_crlf else old
        match_new = new.replace("\r\n", "\n") if target_crlf else new
        if mode == "append":
            if target_crlf:
                new = new.replace("\r\n", "\n").replace("\n", "\r\n")
            result = text + new
        elif mode == "prepend":
            if target_crlf:
                new = new.replace("\r\n", "\n").replace("\n", "\r\n")
            result = new + text
        elif mode == "replace":
            if not old:
                raise ValueError("'old' is required for replace mode")
            count = match_text.count(match_old)
            if count == 0:
                return json_result(error="'old' text not found in file",
                                   **_patch_hints(match_text, match_old))
            if count > 1 and not replace_all:
                line = match_text[:match_text.find(match_old)].count("\n") + 1
                return json_result(
                    error=f"'old' matches {count} times; set replace_all=true",
                    first_line=line)
            result = match_text.replace(match_old, match_new,
                                        -1 if replace_all else 1)
            if target_crlf:
                result = result.replace("\n", "\r\n")
        else:
            raise ValueError("mode must be replace, append, or prepend")
        if result == text:
            return json_result(path=str(target), changed=False, mode=mode,
                               note="content unchanged")
        _write_workspace(target, result.encode("utf-8"))
        added, removed = _diffstat(text, result)
        _record_change(ctx, str(target), added, removed, mode)
        return json_result(path=str(target), changed=True, mode=mode,
                           delta=len(result) - len(text),
                           added=added, removed=removed)
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def list_directory(ctx: ToolContext, path: str = ".") -> str:
    try:
        target = safe_path(ctx.config.workdir, path)
        entries = []
        if is_sensitive(target) or is_control(target):
            return json_result(error="Refusing to list a protected path")
        for entry in sorted(target.iterdir()):
            if is_sensitive(entry) or is_control(entry):
                continue
            entries.append(f"{'d' if entry.is_dir() else 'f'}  {entry.name}")
        return json_result(path=str(target), entries=entries[:300])
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def _recursive_glob_matches(name: str, pattern: tuple[str, ...]) -> bool:
    """Match a standalone ** component against zero or more path components."""
    parts = name.split("/")
    if sum(part != "**" for part in pattern) > len(parts):
        return False
    matched = [True] + [False] * len(parts)
    for part in pattern:
        if part == "**":
            # Carry the match forward for every additional component ** eats.
            for i in range(1, len(matched)):
                matched[i] = matched[i] or matched[i - 1]
        else:
            matched = [False] + [matched[i] and fnmatch.fnmatch(name_part, part)
                                 for i, name_part in enumerate(parts)]
        if not any(matched):
            return False
    return matched[-1]


_MAX_GLOB_MATCHES = 300
_MAX_GREP_HITS = 150
_MAX_GREP_FILE_BYTES = 2_000_000


def _glob_name_matches(name: str, alternatives: list[str],
                       components: tuple[str, ...], recursive: bool) -> bool:
    return any(
        fnmatch.fnmatch(name, item)
        or fnmatch.fnmatch(name.rsplit("/", 1)[-1], item)
        for item in alternatives
    ) or (recursive and _recursive_glob_matches(name, components))


def glob(ctx: ToolContext, pattern: str, path: str = ".") -> str:
    try:
        base = safe_path(ctx.config.workdir, path)
        if is_sensitive(base) or is_control(base):
            return json_result(error="Refusing to list a protected path")
        if not base.exists():
            return json_result(error=f"path does not exist: {path}")
        alternatives = [pattern]
        if pattern.startswith("**/"):
            alternatives.append(pattern[3:])
        components = tuple(pattern.split("/"))
        recursive = "**" in components
        if base.is_file():
            try:
                display = base.relative_to(ctx.config.workdir.resolve()).as_posix()
            except (ValueError, OSError):
                display = base.name
            matched = _glob_name_matches(display, alternatives, components,
                                         recursive)
            matches = [display] if matched else []
            return json_result(pattern=pattern, matches=matches,
                               truncated=False)
        if not base.is_dir():
            return json_result(
                error=f"path is not a regular file or directory: {path}")
        matches: list[str] = []
        truncated = False
        for candidate in iter_files(base):
            if is_sensitive(candidate) or is_control(candidate):
                continue
            rel = candidate.relative_to(base).as_posix()
            if not _glob_name_matches(rel, alternatives, components,
                                      recursive):
                continue
            if len(matches) >= _MAX_GLOB_MATCHES:
                truncated = True
                break
            matches.append(rel)
        matches.sort()
        return json_result(pattern=pattern, matches=matches,
                           truncated=truncated)
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def _grep_file_glob_matches(rel: str, file_glob: str) -> bool:
    if file_glob in {"*", "**/*"}:
        return True
    name = rel.rsplit("/", 1)[-1]
    return (fnmatch.fnmatch(rel, file_glob)
            or fnmatch.fnmatch(name, file_glob))


def _grep_hit_key(hit: str) -> tuple[str, int, str]:
    rel, _, rest = hit.partition(":")
    line = rest.split(":", 1)[0]
    try:
        number = int(line)
    except ValueError:
        number = 0
    return (rel, number, hit)


def _normalize_rg_hit(hit: object) -> tuple[str, str] | None:
    text = str(hit)
    rel, sep, rest = text.partition(":")
    if not sep:
        return None
    rel = rel.replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    if not rel:
        return None
    return rel, rest


def _grep_python_hits(files: Any, rel_for: Any, regex: re.Pattern[str],
                      limit: int) -> tuple[list[str], bool]:
    hits: list[str] = []
    truncated = False
    for file in files:
        if is_sensitive(file) or is_control(file):
            continue
        try:
            if file.stat().st_size > _MAX_GREP_FILE_BYTES:
                continue
            raw = file.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:8192]:
            continue
        rel = rel_for(file)
        text = raw.decode("utf-8", errors="ignore")
        for number, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                if len(hits) >= limit:
                    truncated = True
                    break
                hits.append(scrub(f"{rel}:{number}: {line.strip()}")[:200])
        if truncated:
            break
    return hits, truncated


def grep(ctx: ToolContext, pattern: str, path: str = ".",
         file_glob: str = "*") -> str:
    try:
        base = safe_path(ctx.config.workdir, path)
        if is_sensitive(base) or is_control(base):
            return json_result(error="Refusing to search a protected path")
        if not base.exists():
            return json_result(error=f"path does not exist: {path}")
        if not base.is_file() and not base.is_dir():
            return json_result(
                error=f"path is not a regular file or directory: {path}")
        regex = re.compile(pattern)  # fail fast on an invalid regex
        if base.is_file():
            try:
                workdir = ctx.config.workdir.resolve()

                def _file_rel(_file: Path) -> str:
                    try:
                        return base.relative_to(workdir).as_posix()
                    except ValueError:
                        return base.name
            except OSError:
                def _file_rel(_file: Path) -> str:
                    return base.name
            rel = _file_rel(base)
            if not _grep_file_glob_matches(rel, file_glob):
                return json_result(pattern=pattern, hits=[], engine="python",
                                   truncated=False)
            hits, truncated = _grep_python_hits(
                [base], _file_rel, regex, _MAX_GREP_HITS)
            hits.sort(key=_grep_hit_key)
            return json_result(pattern=pattern, hits=hits, engine="python",
                               truncated=truncated)
        fast = ripgrep_hits(pattern, base, file_glob)
        if fast is not None:
            filtered: list[str] = []
            for hit in fast:
                parsed = _normalize_rg_hit(hit)
                if parsed is None:
                    continue
                rel, rest = parsed
                candidate = base / rel
                if is_sensitive(candidate) or is_control(candidate):
                    continue
                if not _grep_file_glob_matches(rel, file_glob):
                    continue
                filtered.append(f"{rel}:{rest}")
            filtered.sort(key=_grep_hit_key)
            truncated = (bool(getattr(fast, "truncated", False))
                         or len(filtered) > _MAX_GREP_HITS)
            return json_result(pattern=pattern,
                               hits=filtered[:_MAX_GREP_HITS],
                               engine="ripgrep", truncated=truncated)

        def _walk_rel(file: Path) -> str:
            return file.relative_to(base).as_posix()

        hits, truncated = _grep_python_hits(
            iter_files(base, file_glob=file_glob), _walk_rel, regex,
            _MAX_GREP_HITS)
        hits.sort(key=_grep_hit_key)
        return json_result(pattern=pattern, hits=hits, engine="python",
                           truncated=truncated)
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


# Applied inside the child interpreter, not with preexec_fn (unsafe when the
# parent has threads). The user's source arrives as argv[1].
_PYTHON_LIMIT_WRAPPER = """
import os, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024,
                                               10 * 1024 * 1024))
except (ImportError, OSError, ValueError):
    pass
source = sys.argv[1]
workspace = sys.argv[2] if len(sys.argv) > 2 else ""
sys.argv = ["-c"]
if workspace:
    sys.path.insert(0, workspace)
exec(compile(source, "<ember>", "exec"), {"__name__": "__main__"})
"""


def _run_with_cancel(ctx: ToolContext, args: list[str] | str, cwd: Path,
                     timeout: int, shell: bool = False,
                     env: dict[str, str] | None = None) -> dict[str, Any]:
    return run_foreground(args, cwd, timeout, shell=shell, env=env, cancelled=ctx.cancelled)


def _shell_cancel(ctx: ToolContext, command: str, label: str = ""):
    """Register a foreground shell on the activity hub.

    Returns ``(shell_id, cancelled_callable)``. The callable combines the
    turn-level cancel with a per-shell event the activity panel can set to
    stop just this command without ending the turn. ``finish`` publishes
    the terminal record.
    """
    hub = getattr(ctx, "activity_hub", None)
    lineage = getattr(ctx, "lineage", None)
    shell_id = f"fg-{uuid.uuid4().hex[:10]}"
    if hub is None:
        return shell_id, ctx.cancelled, lambda result: None, None
    cancel_event = hub.new_shell_cancel(shell_id)
    display = label or command
    started_at = time.monotonic()
    hub.publish("shell.started", lineage, label=display[:200],
                shell_id=shell_id, command=scrub(display)[:500])
    sequences: dict[str, int] = {"stdout": 0, "stderr": 0}
    seq_lock = _threading.Lock()
    finished = _threading.Event()

    def cancelled() -> bool:
        return bool(cancel_event.is_set() or (ctx.cancelled and ctx.cancelled()))

    def on_output(stream: str, chunk: str) -> None:
        # Sequence-numbered slices: the hub drops redeliveries, and slicing
        # keeps every piece inside the hub's per-value cleanliness cap
        # without losing the tail of large chunks.
        clean = redact(chunk)
        for offset in range(0, len(clean), 2000):
            with seq_lock:
                sequences[stream] = sequences.get(stream, 0) + 1
                seq = sequences[stream]
            hub.publish("shell.output", lineage, label=display[:200],
                        shell_id=shell_id, seq=seq,
                        **{stream: clean[offset:offset + 2000]})

    def finish(result: dict[str, Any]) -> None:
        if finished.is_set():
            return
        finished.set()
        if result.get("error"):
            status = "failed"
        elif result.get("cancelled"):
            status = "cancelled"
        elif result.get("timed_out"):
            status = "timeout"
        elif result.get("exit_code") not in (0, None):
            status = "failed"
        else:
            status = "done"
        hub.publish("shell.finished", lineage, label=display[:200],
                    shell_id=shell_id, command=scrub(display)[:500],
                    status=status, exit_code=result.get("exit_code"),
                    elapsed=round(time.monotonic() - started_at, 3),
                    stdout=redact(result.get("stdout") or "")[-4000:],
                    stderr=redact(result.get("stderr") or "")[-4000:])
        hub.release_shell_cancel(shell_id)

    return shell_id, cancelled, finish, on_output


def _shell_tokens(command: str) -> list[str]:
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars="&|;")
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:
        return []


def _has_background_operator(tokens: list[str]) -> bool:
    """True for shell `&`, ignoring `2>&1` and `&>` redirections."""
    for index, token in enumerate(tokens):
        if token != "&":
            continue
        previous = tokens[index - 1] if index else ""
        following = tokens[index + 1] if index + 1 < len(tokens) else ""
        if following == ">" or (
                following in {"1", "2"} and previous.endswith(">")):
            continue
        return True
    return False


def _is_self_matching_kill(tokens: list[str]) -> bool:
    return bool(tokens and tokens[0] in {"pkill", "killall"}
                and any(token in {"-f", "--full"} for token in tokens[1:]))


def terminal(ctx: ToolContext, command: str, timeout: int = 0, cwd: str = "") -> str:
    policy = getattr(ctx, "timeouts", None)
    limit = policy.decide(command, timeout) if policy else (
        timeout or ctx.config.shell_timeout)
    started = time.monotonic()
    finish_shell = None
    try:
        blocked = hardline(command)
        if blocked:
            return denied_result(f"Refusing hardline command: {', '.join(blocked)}",
                                 "execution_policy")
        if re.search(r"\brm\s+-[rfRF]+\s+(/|~|\$HOME|\*)\b", command):
            return denied_result("Refusing obviously destructive command", "execution_policy")
        tokens = _shell_tokens(command)
        if _has_background_operator(tokens):
            return denied_result(
                "Background commands must use process(action='start'); a shell "
                "'&' keeps the output pipe open and makes terminal time out. "
                "Use process(action='kill') to stop a managed process.",
                "execution_policy")
        if _is_self_matching_kill(tokens):
            return denied_result(
                "pkill -f can match the shell running this command because the "
                "pattern appears in its own command line. Use "
                "process(action='kill') or kill a specific PID.",
                "execution_policy")
        workdir = safe_path(ctx.config.workdir, cwd) if cwd else ctx.config.workdir
        from ..sandbox import command_shell, shell_flag, wrap as sandbox_wrap
        from ..security import analyze, denial_code, sandbox_env
        if getattr(ctx.config, "structural_shell", True):
            problems = analyze(command, workdir)
            if problems:
                return denied_result("Refusing unsafe command: " + "; ".join(problems),
                                     denial_code(problems))
        sandbox = getattr(ctx.config, "sandbox", "auto")
        if sandbox == "none":
            argv, isolation = command, "none"
        elif sandbox == "limits":
            argv, isolation = [command_shell(), shell_flag(), command], "limits"
        else:
            argv, isolation = sandbox_wrap(command, workdir, required=sandbox == "required")
            if sandbox == "required" and isolation != "bwrap":
                return denied_result("Required bubblewrap isolation could not be verified",
                                     "execution_policy")
        _sid, combined_cancel, finish_shell, on_output = _shell_cancel(ctx, command)
        result = run_foreground(argv, workdir, limit,
                                shell=isolation == "none", env=sandbox_env(),
                                cancelled=combined_cancel, on_output=on_output)
        finish_shell(result)
        if result.get("cancelled"):
            return json_result(command=command, error="Command cancelled", cancelled=True)
        if result.get("timed_out"):
            if policy:
                policy.record(command, time.monotonic() - started, timed_out=True)
            return json_result(error=f"Command timed out after {limit}s",
                               timeout=limit,
                               retry_hint="Next run uses a longer limit automatically.")
        output = redact(result["stdout"])
        errors = redact(result["stderr"])
        code = result["exit_code"]
        note = f" (timeout policy: {limit}s)"
        if code < 0:
            note += f" (terminated by signal {-code}: {_signal_name(-code)})"
        if getattr(ctx.config, "compress_tool_output", False):
            from ..compression import compress
            output, out_report = compress(
                output, ctx.config.max_output, ctx.config.context_dump_dir)
            errors, err_report = compress(
                errors, ctx.config.max_output // 2, ctx.config.context_dump_dir)
            if out_report["duplicates"] or out_report["truncated"]:
                note += (f" (compressed {out_report['before']}→"
                         f"{out_report['after']} chars)")
        return json_result(command=command, exit_code=code, ok=code == 0, note=note,
                           isolation="bubblewrap" if isolation == "bwrap" else "none",
                           stdout=output,
                           stderr=errors)
    except Exception as exc:  # noqa: BLE001
        if finish_shell is not None:
            # The shell record was registered before the failure: settle it
            # as failed instead of leaving it "running" forever.
            finish_shell({"error": str(exc), "exit_code": -1,
                          "stdout": "", "stderr": ""})
        from .common import error_class
        kind = error_class(exc)
        hint = ""
        if kind == "harness":
            hint = ("Ember's command runner failed before the command could run; "
                    "this is not a test failure. Do not repeat the same call.")
        return json_result(error=str(exc), error_class=kind, retry_hint=hint)
    finally:
        if policy and "result" in locals() and not (
                result.get("timed_out") or result.get("cancelled")):
            policy.record(command, time.monotonic() - started)


def _signal_name(number: int) -> str:
    import signal
    try:
        return signal.Signals(number).name
    except ValueError:
        return "unknown"


def process(ctx: ToolContext, action: str, session_id: str = "", command: str = "",
             data: str = "", timeout: int = 30, cwd: str = "", *, id: str = "") -> str:
    manager: ProcessManager | None = ctx.processes
    if manager is None:
        return json_result(error="Process manager unavailable")
    try:
        if action == "start":
            if getattr(ctx.config, "sandbox", "auto") == "required":
                return json_result(error="Background process execution has no kernel isolation")
            p = manager.start(command, cwd)
            return json_result(id=p.id, pid=p.process.pid, command=p.command,
                                isolation="none",
                                message=f"Launched, not verified. Pass id='{p.id}' to "
                                        "process(action='wait') for the exit status or "
                                        "process(action='log') for output.")
        if action == "list":
            return json_result(processes=manager.list())
        if action not in {"poll", "log", "wait", "write", "kill"}:
            return json_result(error=f"Unknown action: {action}")
        if id and session_id and id != session_id:
            return json_result(error="Conflicting process IDs; pass only the returned `id`")
        handle = id or session_id
        if not handle:
            return json_result(error=f"process action '{action}' requires `id`. "
                               "Use the id from process start or process(action='list').")
        if action == "poll":
            return json_result(**manager.poll(handle))
        if action == "log":
            return json_result(id=handle, output=manager.log(handle))
        if action == "wait":
            return json_result(**manager.wait(handle, timeout, ctx.cancelled))
        if action == "write":
            return json_result(id=handle, result=manager.write(
                handle, data, cancelled=ctx.cancelled))
        return json_result(id=handle, result=manager.kill(handle))
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def execute_code(ctx: ToolContext, code: str, language: str = "python") -> str:
    if language != "python":
        return json_result(error="Only python is supported")
    if getattr(ctx.config, "sandbox", "auto") == "required":
        return denied_result("The Python runner has no kernel isolation", "isolation_required")
    findings = scan_injection(code)
    if re.search(r"(?:open|read_text|read_bytes)\s*\(\s*['\"][^'\"]*"
                 r"(?:\.env|\.ssh|id_rsa|credentials)", code):
        findings.append("sensitive file access")
    try:
        import ast as _ast
        tree = _ast.parse(code)
        root = Path(ctx.config.workdir).resolve()
        file_api = {
            "open", "Path", "read_text", "read_bytes", "write_text",
            "write_bytes", "remove", "unlink", "rmdir", "mkdir", "rename",
            "listdir", "scandir", "walk", "glob", "copy", "copyfile",
            "copytree", "move", "rmtree",
        }
        # Resolve the common `p = "literal"; open(p)` spelling. Dynamic file
        # paths are refused rather than treated as implicitly safe.
        constants: dict[str, str] = {}
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Assign):
                value = node.value
                for target in node.targets:
                    if (isinstance(target, _ast.Name)
                            and isinstance(value, _ast.Constant)
                            and isinstance(value.value, str)):
                        constants[target.id] = value.value
            elif (isinstance(node, _ast.AnnAssign)
                  and isinstance(node.target, _ast.Name)
                  and isinstance(node.value, _ast.Constant)
                  and isinstance(node.value.value, str)):
                constants[node.target.id] = node.value.value

        def path_value(argument):
            if isinstance(argument, _ast.Constant) and isinstance(argument.value, str):
                return argument.value
            if isinstance(argument, _ast.Name) and argument.id in constants:
                return constants[argument.id]
            return None

        def check_path(value: str) -> str:
            if is_sensitive(value) or is_control(value):
                return f"sensitive path: {value[:60]}"
            if ".." in Path(value.replace("\\", "/")).parts:
                return f"parent-relative path: {value[:60]}"
            absolute = (value.startswith(("/", "~"))
                        or re.match(r"^[A-Za-z]:[\\/]", value))
            if absolute and not (
                    Path(value).expanduser().resolve().is_relative_to(root)):
                return f"absolute path outside workspace: {value[:60]}"
            return ""

        for node in _ast.walk(tree):
            if not isinstance(node, _ast.Call):
                continue
            function = node.func
            name = (function.id if isinstance(function, _ast.Name)
                    else function.attr if isinstance(function, _ast.Attribute)
                    else "")
            if name not in file_api:
                continue
            arguments = [*node.args, *(item.value for item in node.keywords)]
            for argument in arguments:
                value = path_value(argument)
                if value is None:
                    # Constants nested inside an expression (for example an
                    # f-string) still get the checks below; a completely
                    # dynamic path is not accepted as safe.
                    embedded = [item.value for item in _ast.walk(argument)
                                if isinstance(item, _ast.Constant)
                                and isinstance(item.value, str)]
                    if not embedded:
                        findings.append("dynamic file path")
                        break
                    for item in embedded:
                        problem = check_path(item)
                        if problem:
                            findings.append(problem)
                            break
                    else:
                        findings.append("dynamic file path")
                        break
                else:
                    problem = check_path(value)
                    if problem:
                        findings.append(problem)
                        break
    except (SyntaxError, ValueError):
        pass
    if findings:
        from ..security import denial_code

        return denied_result(f"Refusing code with unsafe pattern: {', '.join(findings)}",
                             denial_code(findings))
    finish_shell = None
    try:
        workspace = Path(ctx.config.workdir).resolve()
        _sid, combined_cancel, finish_shell, on_output = _shell_cancel(
            ctx, code, label="python: " + code.strip().splitlines()[0][:120]
            if code.strip() else "python")
        result = run_foreground(
            [sys.executable, "-I", "-c", _PYTHON_LIMIT_WRAPPER, code,
             str(workspace)],
            workspace, ctx.config.shell_timeout, env=safe_env(),
            cancelled=combined_cancel, on_output=on_output,
        )
        finish_shell(result)
        if result.get("cancelled"):
            return json_result(error="Code execution cancelled", cancelled=True)
        if result.get("timed_out"):
            return json_result(error="Code execution timed out")
        return json_result(exit_code=result["exit_code"], ok=result["exit_code"] == 0,
                           isolation="none",
                           stdout=truncate(scrub(result["stdout"]), ctx.config.max_output),
                           stderr=truncate(scrub(result["stderr"]), ctx.config.max_output // 2))
    except Exception as exc:  # noqa: BLE001
        if finish_shell is not None:
            finish_shell({"error": str(exc), "exit_code": -1,
                          "stdout": "", "stderr": ""})
        return json_result(error=str(exc))


def parse_patch_operations(patch_text: str) -> list[tuple[str, str, str, str]]:
    """Parse the operations used by both policy and patch execution."""
    operations: list[tuple[str, str, str, str]] = []
    action = ""
    path = ""
    old_lines: list[str] = []
    new_lines: list[str] = []
    def flush() -> None:
        if action and path:
            operations.append((action, path, "\n".join(old_lines), "\n".join(new_lines)))
    for raw in (patch_text or "").splitlines():
        line = raw.rstrip("\n")
        if line == "*** Begin Patch":
            continue
        if line == "*** End Patch":
            flush()
            action, path, old_lines, new_lines = "", "", [], []
            continue
        if line.startswith("*** Add File:"):
            flush()
            action, path, old_lines, new_lines = "add", line.split(":", 1)[1].strip(), [], []
        elif line.startswith("*** Delete File:"):
            flush()
            action, path, old_lines, new_lines = "delete", line.split(":", 1)[1].strip(), [], []
        elif line.startswith("*** Update File:"):
            flush()
            action, path, old_lines, new_lines = "update", line.split(":", 1)[1].strip(), [], []
        elif line.startswith("@@"):
            continue
        elif action == "update":
            if line.startswith("-"):
                old_lines.append(line[1:])
            elif line.startswith("+"):
                new_lines.append(line[1:])
            elif line.startswith(" "):
                old_lines.append(line[1:])
                new_lines.append(line[1:])
        elif action == "add" and line.startswith("+"):
            new_lines.append(line[1:])
    if action and path:
        flush()
    return operations


def apply_patch(ctx: ToolContext, patch_text: str) -> str:
    """Apply a small multi-file patch (Add/Delete/Update File)."""
    operations = parse_patch_operations(patch_text)
    if not operations:
        return json_result(error="no Add/Update/Delete File sections found in patch")
    changes: list[dict[str, str]] = []
    backups: dict[Path, str | None] = {}
    try:
        targets = []
        for operation, raw_path, old, new in operations:
            target = safe_path(ctx.config.workdir, raw_path)
            if is_control(target) or is_sensitive(target):
                raise ValueError(f"protected path: {raw_path}")
            targets.append((operation, raw_path, target, old, new))
        for operation, raw_path, target, old, new in targets:
            if target not in backups:
                backups[target] = (target.read_text(encoding="utf-8")
                                   if target.exists() else None)
            if operation == "add":
                if target.exists():
                    raise ValueError(f"file already exists: {raw_path}")
                _write_workspace(target, (new + ("\n" if new else "")).encode("utf-8"))
                invalidate_bytecode(target)
            elif operation == "delete":
                if not target.exists():
                    raise ValueError(f"file missing: {raw_path}")
                target.unlink()
            elif operation == "update":
                if not target.is_file():
                    raise ValueError(f"not a regular file: {raw_path}")
                text = target.read_text(encoding="utf-8")
                if not old:
                    raise ValueError("empty 'old' context is not allowed")
                if old not in text:
                    raise ValueError(f"context not found in {raw_path}")
                _write_workspace(target, text.replace(old, new, 1).encode("utf-8"))
                invalidate_bytecode(target)
            try:
                import hashlib as _hash
                digest = _hash.sha256(target.read_bytes()).hexdigest()[:12] \
                    if target.exists() else ""
            except OSError:
                digest = ""
            if operation == "add":
                stat_old, stat_new = "", new
            elif operation == "delete":
                stat_old, stat_new = backups.get(target) or "", ""
            else:
                stat_old, stat_new = old, new
            added, removed = _diffstat(stat_old, stat_new)
            changes.append({"action": operation, "path": str(target),
                            "sha": digest, "added": added, "removed": removed})
    except Exception as exc:  # noqa: BLE001
        for target, original in backups.items():
            try:
                if original is None:
                    if target.exists():
                        target.unlink()
                else:
                    _write_workspace(target, original.encode("utf-8"))
            except OSError:
                pass
        return json_result(error=str(exc), applied=[], rolled_back=True)
    for item in changes:
        _record_change(ctx, str(item.get("path") or ""),
                       int(item.get("added") or 0), int(item.get("removed") or 0),
                       str(item.get("action") or "patch"))
    return json_result(applied=changes, files=len(changes))


def task_state(ctx: ToolContext, action: str, field: str = "",
               value: str = "") -> str:
    """Incremental structured task state: set/append/get/list/clear."""
    store = getattr(ctx, "task_state", None)
    if store is None:
        return json_result(error="Task state unavailable")
    action = str(action or "").lower()
    try:
        if action in {"set", "append"}:
            if field == "verification":
                return json_result(
                    error="verification is controlled by the harness; "
                          "run verify instead")
            store.update(field, value, append=action == "append")
            return json_result(field=field, state=store.context())
        if action == "get":
            return json_result(field=field, value=store.get(field))
        if action == "list":
            return json_result(state=store.snapshot())
        if action == "clear":
            store.clear()
            return json_result(cleared=True)
        return json_result(error=f"unknown action: {action}")
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def project_context(ctx: ToolContext, query: str = "", limit: int = 8,
                    rebuild: bool = False) -> str:
    """Compact project overview plus files relevant to the current task."""
    from ..project_index import ProjectIndex

    if limit is None or limit == "":
        limit_value = 8
    elif isinstance(limit, bool):
        return json_result(error="limit must be an integer")
    elif isinstance(limit, int):
        limit_value = limit or 8
    elif isinstance(limit, str):
        try:
            limit_value = int(limit)
        except (TypeError, ValueError):
            return json_result(error="limit must be an integer")
    else:
        return json_result(error="limit must be an integer")
    try:
        index = ProjectIndex(ctx.config.session_dir / "project_index.sqlite",
                             ctx.config.workdir)
        stats = index.build(force=bool(rebuild))
        overview = index.overview()
        relevant = index.relevant(query, limit_value)
    except (sqlite3.Error, OSError):
        return json_result(error="project index unavailable")
    return json_result(indexed=stats, overview=overview, relevant=relevant)


def verify(ctx: ToolContext, final: bool = False, summary: str = "") -> str:
    """Run the project's own checks and return a compact, structured result."""
    command = detect_verify_command(ctx.config.workdir,
                                    str(getattr(ctx.config, "verify_command", "") or ""))
    if not command:
        return json_result(error="no verification command detected",
                           passed=False, command="")
    if ctx.config.model_led and ctx.emit:
        ctx.emit("status", {"text": "Verifying: " + scrub(command)})
    check = run_verify(command, ctx.config.workdir,
                       getattr(ctx.config, "verify_timeout", 180),
                       ctx.config.max_output, cancelled=ctx.cancelled,
                       sandbox=getattr(ctx.config, "sandbox", "auto"))
    hint = (None if ctx.config.model_led else getattr(check, "hint", "")
            or check_command_hint(ctx.config.workdir, check.command, check.output))
    return json_result(command=check.command, passed=check.passed,
                       status=check.status,
                       infrastructure=check.infrastructure,
                       verified_at=check.verified_at,
                       exit_code=check.exit_code,
                       hint=hint or None,
                       output=check.output[:4000])


def register_builtins() -> None:
    register(Tool(
        "calculator", "Evaluate a basic arithmetic expression (+ - * / ** %).",
        {"type": "object", "properties": {"expression": {"type": "string"}},
         "required": ["expression"]}, calculator, "low", "core", True,
    ))
    register(Tool(
        "task_state", "Record structured task state: objective, completed, "
                      "pending, decisions, constraints, files, execution, "
                      "errors and verification. action=set|append|get|list|clear.",
        {"type": "object", "properties": {
            "action": {"type": "string"}, "field": {"type": "string"},
            "value": {"type": "string"}}, "required": ["action"]},
        task_state, "low", "intel", True,
    ))
    register(Tool(
        "project_context", "Get a compact project overview and files relevant "
                           "to a task, without reading the whole repository.",
        {"type": "object", "properties": {
            "query": {"type": "string"}, "limit": {"type": "integer"},
            "rebuild": {"type": "boolean"}}},
        project_context, "low", "core", False,
    ))
    register(Tool(
        "verify", "Run the configured or detected project check command. "
                  "It may run the entire project test suite.",
        {"type": "object", "properties": {
            "final": {"type": "boolean", "description":
                      "In guided mode, request a final answer if the check "
                      "and requirements pass."},
            "summary": {"type": "string", "maxLength": 1000, "description":
                        "Optional ready-to-send answer for final=true. Ember "
                        "uses it only after successful verification. Omit if "
                        "the answer needs information from the check."}}},
        verify, "low", "core", False,
    ))
    register(Tool(
        "current_time", "Get the current UTC date and time.",
        {"type": "object", "properties": {}}, current_time, "low", "core", True,
    ))
    register(Tool(
        "read_file", "Read a text file with line numbers. Use offset/limit for long files.",
        {"type": "object", "properties": {
            "path": {"type": "string"}, "offset": {"type": "integer"},
            "limit": {"type": "integer"}}, "required": ["path"]},
        read_file, "low", "core", True,
    ))
    register(Tool(
        "write_file", "Create or overwrite a text file inside the workspace.",
        {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
         "required": ["path", "content"]}, write_file, "medium", "core",
    ))
    register(Tool(
        "patch", "Edit a file: mode=replace (old->new), append, or prepend.",
        {"type": "object", "properties": {
            "path": {"type": "string"}, "old": {"type": "string"},
            "new": {"type": "string"}, "mode": {"type": "string"},
            "replace_all": {"type": "boolean"}},
         "required": ["path"]}, patch, "medium", "core",
    ))
    register(Tool(
        "apply_patch", "Apply a multi-file patch with Add/Delete/Update File sections.",
        {"type": "object", "properties": {"patch_text": {"type": "string"}},
         "required": ["patch_text"]}, apply_patch, "medium", "core",
    ))
    register(Tool(
        "list_directory", "List files and folders in a directory.",
        {"type": "object", "properties": {"path": {"type": "string"}},
         "required": ["path"]}, list_directory, "low", "core", True,
    ))
    register(Tool(
        "glob", "Find files matching a glob pattern (e.g. '**/*.py').",
        {"type": "object", "properties": {
            "pattern": {"type": "string"}, "path": {"type": "string"}},
         "required": ["pattern"]}, glob, "low", "core", True,
    ))
    register(Tool(
        "grep", "Search file contents with a regular expression.",
        {"type": "object", "properties": {
            "pattern": {"type": "string"}, "path": {"type": "string"},
            "file_glob": {"type": "string"}}, "required": ["pattern"]},
        grep, "low", "core", True,
    ))
    register(Tool(
        "terminal", "Run a shell command in the workspace (captured output, timeout).",
        {"type": "object", "properties": {
            "command": {"type": "string"}, "timeout": {"type": "integer"},
            "cwd": {"type": "string"}}, "required": ["command"]},
        terminal, "high", "core",
    ))
    register(Tool(
        "process", "Start/list background processes, or poll/log/wait/write/kill "
        "using the exact `id` returned by start or list.",
        {"type": "object", "properties": {
            "action": {"type": "string",
                       "enum": ["start", "list", "poll", "log", "wait", "write", "kill"]},
            "id": {"type": "string", "description": "Process handle returned by start or list."},
            "session_id": {"type": "string", "description": "Legacy alias for id, not a chat session."},
            "command": {"type": "string"}, "data": {"type": "string"},
            "timeout": {"type": "integer"}, "cwd": {"type": "string"}},
         "required": ["action"]}, process, "medium", "core",
    ))
    register(Tool(
        "execute_code", "Run Python in a separate process with a scrubbed environment and timeout.",
        {"type": "object", "properties": {
            "code": {"type": "string"}, "language": {"type": "string"}},
         "required": ["code"]}, execute_code, "high", "core",
    ))
