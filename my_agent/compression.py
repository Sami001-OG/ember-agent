"""Deterministic tool-output compression.

Long command output is mostly noise: ANSI colour, progress redraws, repeated
lines and blank runs. Compressing it before it enters the context cuts tokens
without hiding failures (the head and tail are always kept, and a truncated
result is saved to disk with a pointer).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _duplicates(lines: list[str], max_repeat: int = 200) -> tuple[list[str], int]:
    out: list[str] = []
    repeated = 0
    index = 0
    while index < len(lines):
        line = lines[index]
        run = 1
        while (index + run < len(lines) and lines[index + run] == line
               and run < max_repeat):
            run += 1
        if run >= 3 and line.strip():
            out.append(f"{line}  ... (x{run})")
            repeated += run - 1
        else:
            out.extend(lines[index:index + run])
        index += run
    return out, repeated


def compress(text: str, limit: int = 20000, dump_dir: Path | None = None) -> tuple[str, dict]:
    """Return (compressed_text, report). Never drops the first or last lines."""
    raw = str(text or "")
    report = {"before": len(raw), "after": len(raw), "duplicates": 0,
              "truncated": False, "dump": ""}
    if not raw:
        return raw, report
    clean = _ANSI.sub("", raw).replace("\r\n", "\n").replace("\r", "\n")
    clean = _CTRL.sub("", clean)
    lines = clean.split("\n")

    def progress_bar(line: str) -> bool:
        if not re.fullmatch(r"[\s#=\->\.\[\]0-9%]+", line):
            return False
        stripped = line.strip()
        # A bare number or percentage is data, not a redraw. Require a bar
        # signature and enough width to avoid dropping scan results.
        return len(stripped) >= 8 and (
            any(char in stripped for char in "#=>")
            or ("[" in stripped and "]" in stripped)
            or ("%" in stripped and len(stripped) >= 12)
        )

    lines = [line for line in lines if not progress_bar(line)]
    collapsed: list[str] = []
    blank = 0
    for line in lines:
        if not line.strip():
            blank += 1
            if blank > 1:
                continue
        else:
            blank = 0
        if len(line) > 600:
            line = line[:400] + f"...[{len(line) - 500} chars]..." + line[-100:]
        collapsed.append(line.rstrip())
    deduped, repeated = _duplicates(collapsed)
    report["duplicates"] = repeated
    body = "\n".join(deduped).strip("\n")
    if len(body) > limit:
        head = body[: int(limit * 0.65)]
        tail = body[-int(limit * 0.25):]
        body = (head + f"\n...[compressed {len(body) - limit} chars]...\n" + tail)
        report["truncated"] = True
        if dump_dir is not None:
            dump_dir = Path(dump_dir)
            dump_dir.mkdir(parents=True, exist_ok=True)
            name = f"tool_{hashlib.sha256(raw.encode()).hexdigest()[:12]}.txt"
            path = dump_dir / name
            if not path.exists():
                path.write_text(raw, encoding="utf-8")
                try:
                    import os
                    os.chmod(path, 0o600)
                except OSError:
                    pass
            body += f"\n[full output: {path}]"
            report["dump"] = str(path)
    report["after"] = len(body)
    if report["after"] < report["before"]:
        body += (f"\n[output compressed {report['before']}→{report['after']} chars]")
    return body, report
