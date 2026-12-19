"""Credential-redacted file logging that never writes to the TUI canvas.

Interactive (Textual) sessions route every diagnostic -- stdlib logging,
HTTPX/httpcore connection chatter, warnings, uncaught thread exceptions and
background ``print`` calls -- into a single rotating log file instead of the
terminal. The TUI surfaces that file through its Logs tab; nothing in this
module writes to ``sys.stdout``/``sys.stderr`` on behalf of background work.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from .safety import scrub

_HTTP_LOGGERS = ("httpx", "httpcore", "urllib3", "hpack", "h2")
_LOG_PATH: Path | None = None
_HANDLER: logging.Handler | None = None


class _RedactingFormatter(logging.Formatter):
    """Format a record, then scrub credentials from the rendered line."""

    def format(self, record: logging.LogRecord) -> str:
        return scrub(super().format(record))


def log_path_for(config: Any) -> Path:
    """Resolve the diagnostics file for *config* (env override wins)."""
    configured = str(getattr(config, "log_file", "") or "").strip()
    if configured:
        return Path(configured).expanduser()
    session_dir = getattr(config, "session_dir", None) or Path.cwd() / ".sessions"
    return Path(session_dir) / "logs" / "ember.log"


def current_log_path() -> Path | None:
    return _LOG_PATH


def configure_diagnostics(config: Any = None, *, interactive: bool = False,
                          level: str | int | None = None,
                          path: Path | str | None = None) -> Path:
    """Point root and HTTP-client logging at a rotating, redacted file.

    Returns the log path. Safe to call more than once: the previous file
    handler installed here is replaced, and stream handlers (which would
    splash onto a TUI) are removed from the root logger.
    """
    global _LOG_PATH, _HANDLER
    cfg_level = level if level is not None else getattr(config, "log_level", "INFO")
    numeric = logging.getLevelName(str(cfg_level).upper()) if isinstance(cfg_level, str) else cfg_level
    if not isinstance(numeric, int):
        numeric = logging.INFO
    target = Path(path).expanduser() if path else log_path_for(config)
    target.parent.mkdir(parents=True, exist_ok=True)
    max_bytes = int(getattr(config, "log_max_bytes", 2_000_000) or 2_000_000)
    backups = int(getattr(config, "log_backups", 3) or 0)
    handler = logging.handlers.RotatingFileHandler(
        target, maxBytes=max(10_000, max_bytes), backupCount=max(0, backups),
        encoding="utf-8")
    handler.setFormatter(_RedactingFormatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s"))

    root = logging.getLogger()
    for existing in list(root.handlers):
        if isinstance(existing, logging.StreamHandler) or existing is _HANDLER:
            root.removeHandler(existing)
            try:
                existing.close()
            except Exception:  # noqa: BLE001
                pass
    root.addHandler(handler)
    root.setLevel(numeric)

    http_level_name = str(getattr(config, "http_log_level", "") or "").strip().upper()
    if http_level_name:
        http_level = logging.getLevelName(http_level_name)
        if not isinstance(http_level, int):
            http_level = logging.WARNING
    else:
        http_level = logging.DEBUG if numeric <= logging.DEBUG else logging.WARNING
    for name in _HTTP_LOGGERS:
        child = logging.getLogger(name)
        child.handlers = [handler]
        child.propagate = False
        child.setLevel(http_level)

    logging.captureWarnings(True)
    _install_exception_hooks(interactive=interactive)
    _LOG_PATH = target
    _HANDLER = handler
    return target


def _install_exception_hooks(*, interactive: bool) -> None:
    previous = sys.excepthook

    def hook(exc_type, exc, tb):
        logging.getLogger("my_agent.uncaught").error(
            "uncaught exception", exc_info=(exc_type, exc, tb))
        if not interactive and previous is not None and previous is not hook:
            previous(exc_type, exc, tb)

    sys.excepthook = hook

    def thread_hook(args):
        logging.getLogger("my_agent.uncaught").error(
            "uncaught thread exception in %s",
            getattr(args.thread, "name", "?"), exc_info=args)

    threading.excepthook = thread_hook


def log_cursor(path: Path | str | None = None) -> tuple[int, int]:
    """Rotation-proof cursor: (file identity/inode, byte offset)."""
    target = Path(path) if path else _LOG_PATH
    if target is None:
        return (0, 0)
    try:
        stat = target.stat()
        return (stat.st_ino, stat.st_size)
    except OSError:
        return (0, 0)


def count_new_log_lines(path: Path | str | None = None,
                        cursor: tuple[int, int] = (0, 0)) -> tuple[int, tuple[int, int]]:
    """New complete lines since *cursor*, correct across rotation.

    Returns ``(count, new_cursor)``. A changed inode (rotation renames the
    old file) or a shrunk size (truncation) restarts counting from the
    beginning of the current file instead of going negative.
    """
    target = Path(path) if path else _LOG_PATH
    if target is None:
        return 0, (0, 0)
    try:
        stat = target.stat()
    except OSError:
        return 0, cursor
    identity, size = stat.st_ino, stat.st_size
    start = cursor[1] if cursor[0] == identity and size >= cursor[1] else 0
    try:
        with target.open("rb") as stream:
            if start:
                stream.seek(start, os.SEEK_SET)
            data = stream.read()
    except OSError:
        return 0, (identity, size)
    return data.count(b"\n"), (identity, size)


def count_log_lines(path: Path | str | None = None) -> int:
    """Total lines in the current log file (for new-activity detection)."""
    target = Path(path) if path else _LOG_PATH
    if target is None:
        return 0
    try:
        size = target.stat().st_size
        with target.open("rb") as stream:
            if size > 8_388_608:
                stream.seek(size - 8_388_608)
            return stream.read().count(b"\n")
    except (OSError, ValueError):
        return 0


def create_diagnostic_bundle(config: Any, destination: Path | str) -> Path:
    """Write a privacy-safe zip: environment, safe config subset, log tail."""
    import json as _json
    import platform
    import time as _time
    import zipfile

    target = Path(destination).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    safe_fields = (
        "model", "llm_transport", "responses_cache_mode", "log_level",
        "http_log_level", "reasoning_effort_auto", "reasoning_effort_adaptive",
        "autonomy_mode", "max_steps", "max_tokens", "context_window",
        "tool_catalog_mode", "sandbox", "stream",
        "subagent_max_concurrency", "subagent_max_depth", "notify_command",
        "statusline",
    )
    summary = {
        "created": _time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "config": {name: str(getattr(config, name, "")) for name in safe_fields},
    }
    log_path = log_path_for(config)
    lines = read_recent_logs(log_path, limit=3000)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("summary.json", _json.dumps(summary, indent=2))
        archive.writestr("logs/ember.log", "\n".join(lines) + "\n")
    try:
        target.chmod(0o600)
    except OSError:
        pass
    return target


def read_recent_logs(path: Path | str | None = None, *, limit: int = 80,
                     max_chars: int = 30_000) -> list[str]:
    """Return the newest redacted log lines (bounded) for the log viewer."""
    target = Path(path) if path else _LOG_PATH
    if target is None:
        return []
    try:
        size = target.stat().st_size
        with target.open("rb") as stream:
            if size > 262_144:
                stream.seek(size - 262_144)
            raw = stream.read().decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return []
    lines = [scrub(line).rstrip() for line in raw.splitlines() if line.strip()]
    lines = lines[-max(1, int(limit)):]
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        lines = joined[-max_chars:].splitlines()
    return lines


class _GuardedStream:
    """Pass the renderer thread through; divert every other thread to a sink."""

    def __init__(self, real, label: str, sink: Callable[[str, str], None],
                 app_thread_id: int | None) -> None:
        self._real = real
        self._label = label
        self._sink = sink
        self._app_thread_id = app_thread_id
        self._buffer = ""
        self._lock = threading.Lock()
        self.encoding = getattr(real, "encoding", "utf-8")
        self.errors = getattr(real, "errors", "replace")

    def _passthrough(self) -> bool:
        return self._app_thread_id is None or threading.get_ident() == self._app_thread_id

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            text = str(text)
        if self._passthrough():
            return self._real.write(text)
        with self._lock:
            self._buffer += text
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                self._sink(line.rstrip("\r"), self._label)
        return len(text)

    def flush(self) -> None:
        if self._passthrough():
            self._real.flush()
            return
        with self._lock:
            if self._buffer.strip():
                self._sink(self._buffer.rstrip("\r\n"), self._label)
            self._buffer = ""

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return bool(self._passthrough() and self._real.isatty())

    def fileno(self) -> int:
        return self._real.fileno()


class StdioGuard:
    """Install diverting ``sys.stdout``/``sys.stderr`` proxies.

    The thread that owns the renderer keeps the real streams; prints and
    writes from worker threads land in the diagnostics log instead. Restore
    always puts the originals back.
    """

    def __init__(self, sink: Callable[[str, str], None] | None = None,
                 app_thread_id: int | None = None) -> None:
        self._sink = sink or (lambda line, label: logging.getLogger(
            "my_agent.stdio").info("[%s] %s", label, line))
        self._thread_id = app_thread_id
        self._saved: tuple[Any, Any] | None = None

    def install(self) -> "StdioGuard":
        if self._saved is None:
            self._saved = (sys.stdout, sys.stderr)
            tid = self._thread_id if self._thread_id is not None else threading.get_ident()
            sys.stdout = _GuardedStream(self._saved[0], "stdout", self._sink, tid)  # type: ignore[assignment]
            sys.stderr = _GuardedStream(self._saved[1], "stderr", self._sink, tid)  # type: ignore[assignment]
        return self

    def restore(self) -> None:
        if self._saved is not None:
            sys.stdout, sys.stderr = self._saved
            self._saved = None

    def __enter__(self) -> "StdioGuard":
        return self.install()

    def __exit__(self, *exc: Any) -> None:
        self.restore()
