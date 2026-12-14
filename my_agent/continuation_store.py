"""Session-local protocol records. The transcript is never a source of replay data."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
from pathlib import Path

from .continuation import ContinuationRecord, assistant_fingerprint
from .safety import scrub
from .tools.common import atomic_write_bytes


_FIELDS = {"anthropic": "anthropic_blocks", "openrouter": "reasoning_details",
           "deepseek": "reasoning_content", "gemini": "thought_signatures"}
_MAX_BYTES = 16 * 1024 * 1024


def _key(session, scope, credential: str) -> bytes:
    # Authenticate local data before it can become input to a provider. A
    # separate session, credential, endpoint or model cannot reuse these MACs.
    binding = json.dumps(["ember-continuation-v1", session.id, str(session.path.absolute()),
                          *scope], separators=(",", ":")).encode()
    return hmac.digest(credential.encode(), binding, "sha256")


def _read(path: Path) -> list[bytes]:
    try:
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BYTES
                or (os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077))):
            return []
        with path.open("rb") as stream:
            data = stream.read(_MAX_BYTES + 1)
        return data.rstrip(b"\n").rsplit(b"\n", 256)[-256:] if len(data) <= _MAX_BYTES else []
    except OSError:
        return []


def _identity(message: dict) -> tuple[str, str]:
    return (message["ui_turn"], assistant_fingerprint(
        message.get("content"), message.get("tool_calls")))


def load(session, scope, credential: str) -> list[ContinuationRecord]:
    rows = _read(session.path.with_suffix(".continuations"))
    if not rows:
        return []
    key = _key(session, scope, credential)
    history = {_identity(m) for m in session.messages if m.get("role") == "assistant"
               and isinstance(m.get("ui_turn"), str) and m["ui_turn"]}
    records = []
    for row in rows:
        signature, _, body = row.partition(b" ")
        expected = hmac.new(key, body, hashlib.sha256).hexdigest().encode()
        if not hmac.compare_digest(signature, expected):
            continue
        kind, turn, fingerprint, ids, data = json.loads(body)
        if (turn, fingerprint) in history:
            records.append(ContinuationRecord(kind, scope, turn, fingerprint,
                                              tool_call_ids=tuple(ids), **{_FIELDS[kind]: data}))
    return records


def save(session, record: ContinuationRecord, credential: str) -> None:
    """Commit only the accepted assistant response, never an abandoned attempt."""
    data = getattr(record, _FIELDS[record.kind])
    text = json.dumps([record.kind, record.turn_id, record.fingerprint,
                       record.tool_call_ids, data], ensure_ascii=False, separators=(",", ":"))
    # Altering a signed block would invalidate it. Omit the whole record if
    # the normal session redactor would have changed the original content.
    if len(text) > _MAX_BYTES or credential in text or scrub(text) != text:
        return
    body = text.encode()
    key = _key(session, record.scope, credential)
    row = hmac.new(key, body, hashlib.sha256).hexdigest().encode() + b" " + body
    if len(row) + 1 > _MAX_BYTES:
        return
    path = session.path.with_suffix(".continuations")
    lines = [line for line in _read(path) if line != row][-255:] + [row]
    size = sum(len(line) + 1 for line in lines)
    while size > _MAX_BYTES:
        size -= len(lines.pop(0)) + 1
    atomic_write_bytes(path, b"\n".join(lines) + b"\n")
