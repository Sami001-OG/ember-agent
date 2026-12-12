"""Git-backed diff views for /diff (Hermes staged/all/session modes)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .safety import scrub


def run(root: Path, mode: str = "", paths: tuple[str, ...] = ()) -> tuple[str, bool]:
    """Return (output, ok) for a git diff mode."""
    try:
        probe = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"],
                               cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
        if probe.returncode or probe.stdout.strip() != "true":
            return "git diff failed: workspace is not a git repository", False
    except Exception as exc:  # noqa: BLE001
        return f"git diff failed: {type(exc).__name__}: {exc}", False
    args = ["git", "--no-pager", "diff", "--no-ext-diff", "--no-textconv"]
    if mode in {"staged", "cached"}:
        args.append("--cached")
    elif mode == "all":
        args.append("HEAD")
    elif mode in {"stat", "summary"}:
        args.append("--stat")
    if paths:
        args += ["--", *paths]
    try:
        proc = subprocess.run(args, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=60, check=False)
        output = scrub((proc.stdout or "") + (proc.stderr or "")).strip()
        if proc.returncode:
            return output or f"git diff failed with exit {proc.returncode}", False
        return output or "(no changes)", True
    except Exception as exc:  # noqa: BLE001
        return f"git diff failed: {type(exc).__name__}: {exc}", False
