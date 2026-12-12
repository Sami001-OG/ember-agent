"""Opt-in observations of serialized requests, not provider cache keys."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from typing import Any


_HISTORY_COMPONENTS = ("assistant_content", "action_arguments", "tool_results",
                       "verification_results", "user_content")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def _span_bytes(signatures: list[tuple[int, bytes]], start: int = 0) -> int:
    span = signatures[start:]
    # Include the comma separating this suffix from a non-empty prefix.
    return sum(length for length, _ in span) + max(0, len(span) - int(start == 0))


def _suffix_values(history: list[dict], start: int, api_mode: str) -> Iterator[tuple[str, Any]]:
    """Select non-overlapping JSON values; nothing here is retained or emitted."""
    verification_calls: set[str] = set()

    def track(call_id: Any, name: Any) -> None:
        if isinstance(call_id, str) and call_id:
            if name == "verify":
                verification_calls.add(call_id)
            else:
                verification_calls.discard(call_id)

    def result_kind(call_id: Any) -> str:
        if isinstance(call_id, str) and call_id in verification_calls:
            return "verification_results"
        return "tool_results"

    for index, message in enumerate(history):
        role, content = message.get("role"), message.get("content")
        suffix = index >= start
        if api_mode == "anthropic" and isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                kind = block.get("type")
                if role == "assistant" and kind == "tool_use":
                    track(block.get("id"), block.get("name"))
                    if suffix and "input" in block:
                        yield "action_arguments", block["input"]
                if not suffix:
                    continue
                if role == "user" and kind == "tool_result" and "content" in block:
                    yield result_kind(block.get("tool_use_id")), block["content"]
                elif role in {"assistant", "user"} and kind == "text" and "text" in block:
                    yield f"{role}_content", block["text"]
            continue
        if api_mode != "anthropic" and role == "assistant":
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict) or not isinstance(fn := call.get("function"), dict):
                    continue
                track(call.get("id"), fn.get("name"))
                if suffix and "arguments" in fn:
                    yield "action_arguments", fn["arguments"]
        if suffix and content is not None:
            if role in {"assistant", "user"}:
                yield f"{role}_content", content
            elif role == "tool":
                yield result_kind(message.get("tool_call_id")), content


class RequestCacheObserver:
    def __init__(self) -> None:
        self._key = os.urandom(16)
        self._previous: tuple | None = None

    def _signature(self, value: Any) -> tuple[int, bytes]:
        # Keep insertion order and array order as emitted by HTTPX. Never
        # retain the payload, and never persist the salted signatures.
        raw = _json_bytes(value)
        return len(raw), hashlib.blake2b(raw, key=self._key, digest_size=16).digest()

    def observe(self, body: bytes, api_mode: str) -> dict[str, int | bool]:
        payload = json.loads(body)
        messages = payload.get("messages") or []
        if api_mode == "anthropic":
            system = payload.get("system")
            history = messages
        else:
            split = next((i for i, msg in enumerate(messages)
                          if msg.get("role") != "system"), len(messages))
            system, history = messages[:split], messages[split:]
        prefix = [self._signature(message) for message in history]
        tools_sig, system_sig = (self._signature(payload.get("tools")),
                                 self._signature(system))
        model_sig = self._signature(payload.get("model"))
        tool_choice = self._signature(payload.get("tool_choice"))
        out: dict[str, int | bool] = {"request_bytes": len(body),
                                       "system_json_bytes": system_sig[0],
                                       "tools_json_bytes": tools_sig[0],
                                       "tool_count": len(payload.get("tools") or []),
                                       "history_messages": len(prefix),
                                       "history_json_bytes": _span_bytes(prefix)}
        if self._previous is not None:
            previous_model, previous_tools, previous_system, previous_prefix, choice = self._previous
            start = 0
            for signature, old in zip(prefix, previous_prefix):
                if signature != old:
                    break
                start += 1
            suffix_bytes = _span_bytes(prefix, start)
            counts = dict.fromkeys(_HISTORY_COMPONENTS, 0)
            if start < len(history):
                for kind, value in _suffix_values(history, start, api_mode):
                    counts[kind] += len(_json_bytes(value))
            out.update(model_changed=model_sig != previous_model,
                       tools_changed=tools_sig != previous_tools,
                       tool_choice_changed=tool_choice != choice,
                       system_changed=system_sig != previous_system,
                       history_rewritten=start < len(previous_prefix),
                       history_prefix_messages=start,
                       history_prefix_json_bytes=_span_bytes(prefix[:start]),
                       history_previous_suffix_json_bytes=_span_bytes(previous_prefix, start),
                       history_suffix_messages=len(prefix) - start,
                       history_suffix_json_bytes=suffix_bytes,
                       history_suffix_other_json_bytes=suffix_bytes - sum(counts.values()))
            out.update({f"history_suffix_{kind}_json_bytes": n for kind, n in counts.items()})
        self._previous = (model_sig, tools_sig, system_sig, prefix, tool_choice)
        return out
