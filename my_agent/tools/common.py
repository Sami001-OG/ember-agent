"""Shared helpers for tools: path safety, output truncation, secret redaction."""

from __future__ import annotations

import os
import re
import time
import uuid
from pathlib import Path

_SECRET_PATTERNS = [
    re.compile(r"nvapi-[A-Za-z0-9_-]{8,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._-]{12,}"),
]
_STRUCTURED_SECRETS = [
    re.compile(
        r'(?i)("(?:api[_-]?key|token|secret|password|authorization)"\s*:\s*")'
        r'([^"]{4,})(")'),
    re.compile(
        r"(?i)((?:x-)?api[_-]?key\s*[:=]\s*)([^\s,;'\"}]+)"),
    re.compile(
        r"(?i)(authorization\s*:\s*(?:basic|bearer)\s+)"
        r"([A-Za-z0-9+/=._-]{8,})"),
]
_PEM = re.compile(r"-----BEGIN [A-Z ]+-----.*?-----END [A-Z ]+-----", re.S)


def redact(text: str) -> str:
    """Strip API keys and tokens from tool output before it reaches the model."""
    if not text:
        return text
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(lambda m: (m.group(1) if m.lastindex else "") + "***REDACTED***", text)
    for pattern in _STRUCTURED_SECRETS:
        text = pattern.sub(lambda m: m.group(1) + "***REDACTED***" + (
            m.group(3) if m.lastindex and m.lastindex >= 3 else ""), text)
    text = _PEM.sub("***REDACTED PEM BLOCK***", text)
    for name, value in os.environ.items():
        if (value and len(value) > 8
                and any(word in name for word in
                        ("KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH", "CREDENTIAL"))):
            text = text.replace(value, "***REDACTED***")
    return text


def safe_path(workdir: Path, path: str) -> Path:
    """Resolve *path* and ensure it stays inside *workdir*."""
    target = (workdir / path).resolve()
    root = workdir.resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Path escapes the allowed working directory: {path}")
    return target


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def json_result(**kwargs: object) -> str:
    import json
    return json.dumps(kwargs, ensure_ascii=False, default=str)


def denied_result(message: str, code: str) -> str:
    return json_result(error=message, error_class="policy_denied",
                       denial_code=code, retryable=False)


# Ember-internal or host failures that say nothing about the user's code. They
# are reported with ``error_class`` so the agent loop can stop instead of
# retrying a broken tool until the step budget runs out.
_HARNESS_EXCEPTIONS = (NameError, AttributeError, ImportError,
                       ModuleNotFoundError, TypeError, AssertionError)
_ENVIRONMENT_EXCEPTIONS = (FileNotFoundError, PermissionError,
                           NotADirectoryError, IsADirectoryError)


def error_class(exc: BaseException) -> str:
    """Classify an exception raised while executing a tool."""
    if isinstance(exc, _HARNESS_EXCEPTIONS):
        return "harness"
    if isinstance(exc, _ENVIRONMENT_EXCEPTIONS):
        return "environment"
    if isinstance(exc, (TimeoutError,)):
        return "timeout"
    if isinstance(exc, (ValueError, KeyError)):
        return "invalid_arguments"
    if isinstance(exc, (OSError,)):
        return "environment"
    return "harness"




def invalidate_bytecode(path: Path) -> int:
    """Delete cached .pyc files for *path* so a new run cannot import old code."""
    cache = path.parent / "__pycache__"
    if not cache.is_dir():
        return 0
    removed = 0
    for candidate in cache.glob(f"{path.stem}.*.pyc"):
        try:
            candidate.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def atomic_write_bytes(path: Path, data: bytes, *, mode: int | None = 0o600) -> None:
    """Durably replace *path*; a crash cannot leave a half-written file.

    ``mode=None`` leaves a new file at the process umask. Existing workspace
    files pass their current mode so an edit does not silently widen access.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                 0o666 if mode is None else mode)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            try:
                os.chmod(temp, mode)
            except OSError:
                pass
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    """Durably replace *path*; a crash cannot leave a half-written file."""
    atomic_write_bytes(path, text.encode("utf-8"), mode=0o600)


def preserve_corrupt(path: Path) -> None:
    """Move an unreadable state file aside instead of silently discarding it."""
    try:
        if path.exists():
            backup = path.with_name(
                f"{path.name}.corrupt-{int(time.time())}")
            path.replace(backup)
    except OSError:
        pass
