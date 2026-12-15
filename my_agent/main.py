"""Entry point: python -m my_agent.main"""

from __future__ import annotations

import os
import sys

COMMANDS = {"run", "chat", "tools", "config", "models", "sessions", "memory",
            "skills", "skill", "context", "mcp", "undo", "rewind", "goal",
             "worktree", "trajectory", "timeout", "custom-model", "stats",
             "export-session", "doctor", "connect", "disconnect", "help",
             "--version", "-V", "version"}
SKIP_PERMISSION_FLAGS = {"--dangerously-skip-permissions", "--yolo"}


def _apply_retention(cfg) -> None:
    """Apply optional session retention only at the top-level entrypoint."""
    if not (cfg.session_retention_days or cfg.session_max_count):
        return
    from .session import Session

    try:
        Session.prune(cfg.session_dir, days=cfg.session_retention_days,
                      max_count=cfg.session_max_count)
    except OSError:
        pass


def main() -> None:
    if sys.platform == "win32" and not os.getenv("PYTHONIOENCODING"):
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure") and not stream.isatty():
                stream.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    if any(arg in SKIP_PERMISSION_FLAGS for arg in args):
        os.environ["EMBER_SKIP_PERMISSIONS"] = "1"
        args = [arg for arg in args if arg not in SKIP_PERMISSION_FLAGS]
        sys.argv = [sys.argv[0]] + args

    # Fast paths avoid importing Typer/Rich/Textual and the full session layer.
    if args and args[0] in {"--version", "-V", "version"}:
        from . import __version__

        print(f"Ember {__version__} — same model. fewer tokens. more finished work.")
        return
    if not args:
        from .config import load_config
        from .tui import run_tui

        cfg = load_config()
        _apply_retention(cfg)
        # Interactive sessions: diagnostics go to the rotating log file,
        # never onto the TUI canvas.
        from .diagnostics import configure_diagnostics

        configure_diagnostics(cfg, interactive=True)
        run_tui()
        return
    from .config import load_config
    from .cli import app

    cfg = load_config()
    _apply_retention(cfg)
    from .diagnostics import configure_diagnostics

    configure_diagnostics(cfg, interactive=False)
    first = args[0]
    if first in {"help", "--help", "-h"}:
        app(["--help"])
        return
    if first not in COMMANDS:
        # Shorthand: `my_agent "goal"` or `my_agent -m model "goal"` -> run.
        sys.argv.insert(1, "run")
    app()


if __name__ == "__main__":
    main()
