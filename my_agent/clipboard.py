"""Best-effort clipboard output for copied replies and snippets."""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys


def _platform_commands() -> list[list[str]]:
    commands: list[list[str]] = []
    if os.name == "nt":
        commands.append(["clip.exe"])
    for name, args in (
        ("termux-clipboard-set", []),
        ("pbcopy", []),
        ("wl-copy", []),
        ("xclip", ["-selection", "clipboard"]),
        ("xsel", ["--clipboard", "--input"]),
    ):
        if shutil.which(name):
            commands.append([name, *args])
    return commands


def copy_text(text: str) -> str:
    """Copy text to the clipboard; returns the method used or ''."""
    payload = str(text or "")
    if not payload:
        return ""
    from .security import sandbox_env

    env = dict(sandbox_env())
    for argv in _platform_commands():
        try:
            proc = subprocess.run(
                argv, input=payload.encode("utf-8"),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=3, check=False, env=env)
            if proc.returncode == 0:
                return argv[0]
        except (OSError, subprocess.SubprocessError):
            continue
    stream = getattr(sys, "__stdout__", None)
    try:
        if stream is None or not stream.isatty():
            return ""
        encoded = base64.b64encode(payload.encode("utf-8")).decode("ascii")
        stream.write(f"\x1b]52;c;{encoded}\x07")
        stream.flush()
        return "osc52"
    except (OSError, ValueError):
        return ""
