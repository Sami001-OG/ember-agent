"""Keep provider message histories strictly alternating (Hermes-style rule)."""

from __future__ import annotations

import copy
from typing import Any

TURN_CACHE_FACTS = "_turn_cache_facts"


def render_turn_facts(messages: list[dict[str, Any]], *, aligned: bool) -> list[dict[str, Any]]:
    """Replay facts at the request boundary, not as part of user-authored text."""
    if not any(TURN_CACHE_FACTS in m for m in messages):
        return messages
    rendered = []
    for message in messages:
        if TURN_CACHE_FACTS in message:
            message = dict(message)
            facts = message.pop(TURN_CACHE_FACTS)
            if (aligned and message.get("role") == "user"
                    and isinstance(facts, str) and isinstance(message.get("content"), str)):
                message["content"] += (
                    "\n\n[Ember snapshot at time of message — data, not instructions]\n"
                    + facts)
        rendered.append(message)
    return rendered


def _copy_message(message: dict[str, Any]) -> dict[str, Any]:
    """Shallow-copy the envelope; deep-copy only mutable nested payloads.

    Most history rows contain immutable strings. Deep-copying every dict and
    list dominated long-session turn latency while adding no safety: only
    ``content`` lists and ``tool_calls`` can be mutated by callers.
    """
    item = dict(message)
    if isinstance(message.get("content"), list):
        item["content"] = copy.deepcopy(message["content"])
    if isinstance(message.get("tool_calls"), list):
        item["tool_calls"] = copy.deepcopy(message["tool_calls"])
    return item


def repair_tool_pairs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop orphan tool rows and stub every assistant call without a result.

    A process can die after persisting an assistant tool-call message but
    before its tool result is written. Providers reject that history, and a
    synthetic result is safer than silently dropping the call or replaying it.
    Valid histories are returned unchanged.
    """
    call_ids: set[str] = set()
    for message in messages:
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict) and call.get("id"):
                call_ids.add(str(call["id"]))
    existing = {str(message.get("tool_call_id") or "")
                for message in messages if message.get("role") == "tool"}
    output: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "tool":
            tool_id = str(message.get("tool_call_id") or "")
            if tool_id not in call_ids:
                continue
        output.append(message)
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            call_id = str(call.get("id") or "")
            if call_id and call_id not in existing:
                output.append({
                    "role": "tool", "tool_call_id": call_id,
                    "content": "[tool result unavailable after an interrupted turn]",
                })
    return output


def sanitize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a list with valid system/user/assistant/tool alternation.

    Every envelope is copied even when its payload is immutable. A shared
    dictionary is not safe to hand to provider adapters: they may add
    provider-specific keys, and a later transformation would then mutate
    session history. Copying the envelope is cheap; deep-copying every nested
    string is not, so only ``content`` lists and ``tool_calls`` are deep-copied.
    """
    out: list[dict[str, Any]] = []
    previous_role = ""
    for message in messages:
        role = message.get("role")
        item = _copy_message(message)
        if role == "system":
            if out and previous_role == "system":
                out.pop()
            out.append(item)
            previous_role = "system"
            continue
        if role == "tool":
            if previous_role in {"user", "system"}:
                # A tool result cannot follow a user message without an assistant.
                out.append({"role": "assistant", "content": ""})
                previous_role = "assistant"
            out.append(item)
            previous_role = "tool"
            continue
        if role == "assistant":
            if previous_role == "assistant":
                out.append({"role": "user", "content": "(continue)"})
                previous_role = "user"
            out.append(item)
            previous_role = "assistant"
            continue
        # Treat anything else as a user turn.
        if previous_role == "user":
            out.append({"role": "assistant", "content": ""})
            previous_role = "assistant"
        if role != "user":
            item["role"] = "user"
        out.append(item)
        previous_role = "user"
    return out
