"""Expand `@path`, `@folder:` and `@diff` context references in prompts."""

from __future__ import annotations

import re
from pathlib import Path

from .gitdiff import run as git_diff
from .safety import is_control, is_sensitive, scrub
from .tools.common import safe_path, truncate

REFERENCE = re.compile(r"@([^\s]+)")


def _read_range(path: Path, start: int, end: int) -> str:
    try:
        if path.stat().st_size > 2_000_000:
            return "[reference skipped: file larger than 2 MB]"
    except OSError:
        return "[reference unavailable]"
    data = path.read_bytes()
    if b"\x00" in data[:4096]:
        return "[binary file omitted]"
    lines = data.decode("utf-8", errors="replace").splitlines()
    selected = lines[max(0, start - 1): max(0, end)]
    numbered = "\n".join(f"{i + start:5d} | {line}" for i, line in enumerate(selected))
    return numbered or "[empty range]"


def expand_references(prompt: str, workdir: Path, max_chars: int = 30000) -> str:
    """Append referenced context to *prompt*; unknown @tokens are left alone."""
    workdir = Path(workdir).resolve()
    attached: list[str] = []
    used = 0
    seen: set[tuple[object, ...]] = set()
    for match in REFERENCE.finditer(prompt or ""):
        token = match.group(1)
        range_match = None
        folder_raw = ""
        if token == "diff":
            key: tuple[object, ...] = ("diff",)
        elif token.startswith("folder:"):
            folder_raw = token.split(":", 1)[1]
            key = ("folder", folder_raw)
        else:
            raw = token
            start, end = 1, 10 ** 9
            range_match = re.match(r"^(.*?):(\d+)(?:-(\d+))?$", token)
            if range_match:
                raw = range_match.group(1)
                start_digits = range_match.group(2)
                end_digits = range_match.group(3)
                if len(start_digits) > 20 or (
                        end_digits is not None and len(end_digits) > 20):
                    continue
                start = int(start_digits)
                end = int(end_digits) if end_digits is not None else start
            key = ("file", raw, start, end)
        if key in seen:
            continue
        if used >= max_chars:
            attached.append("[...attached context truncated]")
            break
        seen.add(key)
        target_text = ""
        label = token
        if token == "diff":
            output, _ok = git_diff(workdir, "all")
            target_text = truncate(output, 30_000)
            label = "@diff"
        elif token.startswith("folder:"):
            try:
                folder = safe_path(workdir, folder_raw)
            except ValueError:
                continue
            if is_sensitive(folder) or is_control(folder) or not folder.is_dir():
                continue
            entries = []
            for path in sorted(folder.rglob("*"))[:200]:
                try:
                    relative = path.relative_to(workdir)
                except ValueError:
                    continue
                if any(part in {".git", ".venv", "__pycache__", ".agent_checkpoints"}
                       for part in relative.parts):
                    continue
                if is_sensitive(path) or is_control(path):
                    continue
                entries.append(str(path.relative_to(folder)) + ("/" if path.is_dir() else ""))
            target_text = "\n".join(entries) or "(empty folder)"
            label = f"@folder:{folder_raw}"
        else:
            try:
                path = safe_path(workdir, raw)
            except ValueError:
                continue
            if not path.is_file() or is_sensitive(path) or is_control(path):
                continue
            target_text = _read_range(path, start, end)
            label = f"@{raw}" + (f":{start}-{end}" if range_match else "")
        if not target_text:
            continue
        chunk = f"--- {label} ---\n{truncate(scrub(target_text), max_chars - used)}"
        attached.append(chunk)
        used += len(chunk)
    if not attached:
        return prompt
    return prompt.rstrip() + "\n\n--- Attached Context ---\n" + "\n\n".join(attached)
