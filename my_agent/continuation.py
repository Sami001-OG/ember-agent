"""Transient provider reasoning-continuation state.

Records are held only in memory on the owning ``LLM`` instance.  They are
keyed by endpoint scope, the assistant message's effective ``ui_turn`` and a
fingerprint of that message's content/tool calls, so a record can only be
replayed onto the exact assistant message it came from.  Nothing here is
persisted, logged or returned through the session ``reasoning`` field.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterable


def _canonical(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), default=str)
    except (TypeError, ValueError, RecursionError):
        return repr(value)


def normalize_arguments(value: Any) -> str:
    """Canonical JSON for tool arguments, tolerant of graph compaction."""
    if isinstance(value, dict):
        return _canonical(value)
    if not isinstance(value, str):
        return _canonical(value)
    try:
        parsed = json.loads(value)
    except (ValueError, RecursionError):
        return value.strip()
    if isinstance(parsed, dict):
        return _canonical(parsed)
    return _canonical(parsed)


def _call_parts(call: Any) -> tuple[str, str, str]:
    if isinstance(call, dict):
        call_id = str(call.get("id") or "")
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(fn.get("name") or call.get("name") or "")
        arguments = fn.get("arguments")
        if arguments is None:
            arguments = call.get("arguments", "")
        if call.get("type") == "tool_use" or "input" in call:
            # Anthropic-shaped call dicts, if ever fingerprinted directly.
            name = str(call.get("name") or name)
            arguments = call.get("input", arguments)
        return call_id, name, normalize_arguments(arguments)
    return (str(getattr(call, "id", "") or ""),
            str(getattr(call, "name", "") or ""),
            normalize_arguments(getattr(call, "arguments", "") or ""))


def assistant_fingerprint(content: Any, tool_calls: Iterable[Any] | None) -> str:
    parts = [_canonical(content or "")]
    for call in tool_calls or []:
        call_id, name, arguments = _call_parts(call)
        parts.append(json.dumps([call_id, name, arguments],
                                ensure_ascii=False, separators=(",", ":")))
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def merge_fragment_into(target: dict[str, Any], fragment: dict[str, Any]) -> None:
    """Merge one streamed fragment into an accumulated opaque item."""
    for key, value in fragment.items():
        if key == "index":
            target[key] = value
            continue
        if value is None:
            target.setdefault(key, None)
            continue
        current = target.get(key)
        if key in {"text", "data", "signature", "thought_signature"} \
                and isinstance(value, str) and isinstance(current, str):
            target[key] = current + value
        elif isinstance(value, dict) and isinstance(current, dict):
            merge_fragment_into(current, value)
        elif isinstance(value, list) and isinstance(current, list):
            for position, item in enumerate(value):
                if position < len(current) and isinstance(item, dict) \
                        and isinstance(current[position], dict):
                    merge_fragment_into(current[position], item)
                elif position < len(current) and isinstance(item, str) \
                        and isinstance(current[position], str):
                    current[position] += item
                elif position >= len(current):
                    current.append(copy.deepcopy(item))
                else:
                    current[position] = copy.deepcopy(item)
        else:
            target[key] = copy.deepcopy(value)


class ReasoningDetailsCollector:
    """Accumulate fragmented OpenRouter ``reasoning_details`` items."""

    def __init__(self) -> None:
        self._items: dict[Any, dict[str, Any]] = {}
        self._order: list[Any] = []
        self._next = 0

    def add(self, items: Any) -> None:
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            index = item.get("index")
            if type(index) is int:
                key: Any = ("index", index)
            elif isinstance(item.get("id"), str) and item.get("id"):
                key = ("id", item["id"])
            elif self._order:
                key = self._order[-1]
            else:
                key = ("index", self._next)
            if key not in self._items:
                self._items[key] = {"index": self._next if key[0] == "id" else key[1]}
                self._order.append(key)
                if key[0] == "index":
                    self._next = max(self._next, key[1] + 1)
                else:
                    self._next += 1
            merge_fragment_into(self._items[key], item)

    def finalize(self) -> list[dict[str, Any]]:
        out = []
        for key in self._order:
            item = copy.deepcopy(self._items[key])
            out.append(item)
        return out


def extract_thought_signature(call: Any) -> dict[str, Any] | None:
    """Gemini thought signature carried on an OpenAI-compatible tool call."""
    if not isinstance(call, dict):
        return None
    found: dict[str, Any] = {}
    if isinstance(call.get("extra_content"), dict):
        found["extra_content"] = copy.deepcopy(call["extra_content"])
    if isinstance(call.get("thought_signature"), str):
        found["thought_signature"] = call["thought_signature"]
    return found or None


def merge_thought_signature(target: dict[str, Any], fragment: dict[str, Any]) -> None:
    extra = fragment.get("extra_content")
    if isinstance(extra, dict):
        current = target.get("extra_content")
        if not isinstance(current, dict):
            current = {}
            target["extra_content"] = current
        merge_fragment_into(current, extra)
    if isinstance(fragment.get("thought_signature"), str):
        current = target.get("thought_signature")
        target["thought_signature"] = (current or "") + fragment["thought_signature"] \
            if isinstance(current, str) else fragment["thought_signature"]


def strip_thought_signature(call: dict[str, Any]) -> None:
    call.pop("thought_signature", None)
    extra = call.get("extra_content")
    if isinstance(extra, dict):
        cleaned = copy.deepcopy(extra)
        google = cleaned.get("google")
        if isinstance(google, dict):
            google.pop("thought_signature", None)
            if not google:
                cleaned.pop("google", None)
        else:
            # Any carried extra_content is provider-opaque; only the Gemini
            # google signature is re-added from the transient store, but a
            # whole extra_content copied from persisted history must not be
            # replayed blindly.
            cleaned = {}
        if cleaned:
            call["extra_content"] = cleaned
        else:
            call.pop("extra_content", None)


def apply_thought_signature(call: dict[str, Any], signature: dict[str, Any]) -> None:
    if isinstance(signature.get("extra_content"), dict):
        call["extra_content"] = copy.deepcopy(signature["extra_content"])
    if isinstance(signature.get("thought_signature"), str):
        call["thought_signature"] = signature["thought_signature"]


@dataclass
class ContinuationRecord:
    kind: str
    scope: tuple[str, str, str, str]
    turn_id: str | None
    fingerprint: str
    anthropic_blocks: list[dict[str, Any]] = field(default_factory=list)
    reasoning_details: list[dict[str, Any]] = field(default_factory=list)
    reasoning_content: str = ""
    thought_signatures: dict[str, dict[str, Any]] = field(default_factory=dict)
    tool_call_ids: tuple[str, ...] = ()

    def matches(self, scope: tuple[str, str, str, str], fingerprint: str,
                effective_turn: str | None) -> bool:
        return (self.scope == scope and self.fingerprint == fingerprint
                and (self.turn_id is None or effective_turn is None
                     or self.turn_id == effective_turn))
