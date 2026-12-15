"""Pure, privacy-safe comparison of consecutive provider payloads.

The profiler compares two already-serialized payload shapes (OpenAI Chat
Completions, Anthropic Messages, or OpenAI Responses) and reports only
counts, change flags, rates, sanitized diagnostics, and generic
recommendations.  Payload text, tool names, model names, cache keys, and
hashes are never included in the result; canonical-JSON hashes are computed
internally only to compare segments without retaining payload content in
the output.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

__all__ = ["profile_bodies", "profile_payloads"]


# --------------------------------------------------------------------------- #
# Canonicalisation (internal only)
# --------------------------------------------------------------------------- #

def _canonical(value: Any) -> str:
    """Return deterministic JSON text for internal comparison/hashing."""
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), default=str,
        )
    except (TypeError, ValueError):
        # Mixed-type mapping keys (not possible in parsed JSON) cannot be
        # sorted; fall back to insertion order rather than leaking content
        # into an exception or failing the whole profile.
        return json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), default=str,
        )


def _hash_text(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def _hash(value: Any) -> bytes:
    return _hash_text(_canonical(value))


def _signature(value: Any) -> tuple[bytes, int]:
    text = _canonical(value)
    return _hash_text(text), len(text.encode("utf-8"))


_CACHE_MARKER_KEYS = frozenset({"prompt_cache_breakpoint", "cache_control"})


def _without_cache_markers(value: Any) -> Any:
    """Strip cache-breakpoint metadata from an item for content hashing.

    Breakpoint dictionaries (``prompt_cache_breakpoint`` in Responses
    content blocks, ``cache_control`` in Anthropic blocks) describe where
    a cache entry ends and its TTL, not rendered prompt text.  Their
    mode/ttl values are aggregated into settings instead (see
    ``_collect_cache_markers``), so a history breakpoint moving forward
    on an append-only turn is not mistaken for a history rewrite.
    """
    if isinstance(value, dict):
        return {
            key: _without_cache_markers(item)
            for key, item in value.items() if key not in _CACHE_MARKER_KEYS
        }
    if isinstance(value, list):
        return [_without_cache_markers(item) for item in value]
    if isinstance(value, tuple):
        return [_without_cache_markers(item) for item in value]
    return value


def _collect_cache_markers(value: Any) -> list[str]:
    """Collect unique normalized breakpoint options anywhere in a payload."""
    found: set[str] = set()
    seen: set[int] = set()
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, (dict, list, tuple)):
            identity = id(item)
            if identity in seen:
                continue
            seen.add(identity)
        if isinstance(item, dict):
            for key, child in item.items():
                if key in _CACHE_MARKER_KEYS:
                    if isinstance(child, dict):
                        normalized = {
                            subkey: child.get(subkey)
                            for subkey in ("mode", "ttl", "retention", "type")
                            if subkey in child
                        }
                    else:
                        normalized = child
                    found.add(_canonical(normalized))
                stack.append(child)
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return sorted(found)


# --------------------------------------------------------------------------- #
# Segment extraction
# --------------------------------------------------------------------------- #

def _detect_shape(payload: dict, hint: str | None) -> str:
    hint_norm = str(hint or "").strip().lower().replace("-", "_")
    if "response" in hint_norm:
        return "responses"
    if hint_norm == "anthropic":
        return "anthropic"
    if "input" in payload and "messages" not in payload:
        return "responses"
    if hint_norm in {"openai", "chat", "chat_completions", "openai_chat"}:
        return "chat"
    if "system" in payload:
        return "anthropic"
    return "chat"


def _sequence_items(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return list(value)
    return [value]


def _segment_from_items(items: list[Any]) -> list[tuple[int, bytes]]:
    return [(index, _hash(_without_cache_markers(item)))
            for index, item in enumerate(items)]


def _segment(value: Any) -> list[tuple[int, bytes]]:
    return _segment_from_items(_sequence_items(value))


def _split_leading(items: list[Any]) -> tuple[list[tuple[int, bytes]],
                                                 list[tuple[int, bytes]],
                                                 list[Any]]:
    """Split leading system/developer items from the remaining history."""
    system: list[tuple[int, bytes]] = []
    developer: list[tuple[int, bytes]] = []
    index = 0
    while index < len(items):
        item = items[index]
        if not isinstance(item, dict) or item.get("role") not in {"system", "developer"}:
            break
        target = system if item.get("role") == "system" else developer
        target.append((index, _hash(_without_cache_markers(item))))
        index += 1
    return system, developer, items[index:]


def _tool_name(tool: Any) -> str:
    if isinstance(tool, dict):
        name = tool.get("name")
        if isinstance(name, str):
            return name
        function = tool.get("function")
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            return function["name"]
    return ""


def _tools_hashes(payload: dict) -> list[bytes]:
    raw = payload.get("tools")
    if raw is None:
        return []
    tools = raw if isinstance(raw, list) else [raw]
    # Normalise each tool by its (internal) name plus canonical JSON of the
    # whole definition.  Order is preserved because rendered tool order is
    # part of the serialized prefix.
    return [_hash([_tool_name(tool), _without_cache_markers(tool)])
            for tool in tools]


def _first_present(payload: dict, keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in payload:
            return payload.get(key)
    return None


def _settings(payload: dict) -> dict[str, Any]:
    """Extract only cache-relevant settings.

    ``comparison_response_id`` and ``prewarm`` are deliberately absent, as
    is ``prompt_cache_key`` (tracked separately).  ``model`` and
    ``tool_choice`` are part of this aggregate fingerprint; they also have
    dedicated flags and earlier divergence classification.
    """
    options = payload.get("prompt_cache_options")
    if isinstance(options, dict):
        options_value = {key: options.get(key) for key in ("mode", "ttl", "retention")}
    else:
        options_value = options
    cache_control = payload.get("cache_control")
    if isinstance(cache_control, dict):
        cache_control_value = {
            key: cache_control.get(key) for key in ("type", "ttl")
        }
    else:
        cache_control_value = cache_control
    return {
        "model": payload.get("model"),
        "temperature": payload.get("temperature"),
        "tool_choice": payload.get("tool_choice"),
        "text": payload.get("text"),
        "response_format": payload.get("response_format"),
        "reasoning": payload.get("reasoning"),
        "reasoning_effort": payload.get("reasoning_effort"),
        "effort": payload.get("effort"),
        "output_config": payload.get("output_config"),
        "thinking": payload.get("thinking"),
        "chat_template_kwargs": payload.get("chat_template_kwargs"),
        "max_tokens": _first_present(
            payload, ("max_tokens", "max_output_tokens", "max_completion_tokens")),
        "service_tier": payload.get("service_tier"),
        "parallel_tool_calls": payload.get("parallel_tool_calls"),
        "prompt_cache_options": options_value,
        "prompt_cache_retention": payload.get("prompt_cache_retention"),
        "cache_control": cache_control_value,
        # Nested breakpoint options (Responses content blocks and
        # Anthropic blocks), aggregated by value so marker position and
        # count do not masquerade as content changes.
        "cache_markers": _collect_cache_markers(payload),
    }


def _extract(payload: dict, hint: str | None) -> dict[str, Any]:
    shape = _detect_shape(payload, hint)
    instructions: list[tuple[int, bytes]] = []
    system: list[tuple[int, bytes]] = []
    developer: list[tuple[int, bytes]] = []
    history: list[Any] = []

    if shape == "responses":
        instructions = _segment(payload.get("instructions"))
        raw_input = payload.get("input")
        if isinstance(raw_input, str):
            history = [raw_input] if raw_input else []
        elif isinstance(raw_input, list):
            system, developer, history = _split_leading(raw_input)
        elif raw_input is None:
            messages = payload.get("messages")
            if isinstance(messages, list):
                system, developer, history = _split_leading(messages)
        else:
            history = [raw_input]
        if "system" in payload:
            system = _segment(payload.get("system")) + system
        if "developer" in payload:
            developer = _segment(payload.get("developer")) + developer
    elif shape == "anthropic":
        system = _segment(payload.get("system"))
        if "instructions" in payload:
            instructions = _segment(payload.get("instructions"))
        if "developer" in payload:
            developer = _segment(payload.get("developer"))
        messages = payload.get("messages")
        history = list(messages) if isinstance(messages, list) else []
    else:  # chat / openai-compatible chat completions
        messages = payload.get("messages")
        items = list(messages) if isinstance(messages, list) else []
        system, developer, history = _split_leading(items)
        if "system" in payload:
            system = _segment(payload.get("system")) + system
        if "developer" in payload:
            developer = _segment(payload.get("developer")) + developer
        if "instructions" in payload:
            instructions = _segment(payload.get("instructions"))

    history_hashes: list[bytes] = []
    history_lengths: list[int] = []
    for item in history:
        item_hash, item_length = _signature(_without_cache_markers(item))
        history_hashes.append(item_hash)
        history_lengths.append(item_length)

    settings = _settings(payload)
    settings_other = {
        key: value for key, value in settings.items()
        if key not in {"model", "tool_choice"}
    }
    return {
        "shape": shape,
        "model_hash": _hash(payload.get("model")),
        "tools_hashes": _tools_hashes(payload),
        "tool_choice_hash": _hash(payload.get("tool_choice")),
        "instructions": instructions,
        "system": system,
        "developer": developer,
        "history_hashes": history_hashes,
        "history_lengths": history_lengths,
        "settings_hash": _hash(settings),
        "settings_other_hash": _hash(settings_other),
        "prompt_cache_key_hash": _hash(payload.get("prompt_cache_key")),
        "payload_bytes": len(_canonical(payload).encode("utf-8")),
    }


def _segment_diff(previous: list[tuple[int, bytes]],
                  current: list[tuple[int, bytes]]) -> tuple[bool, int | None]:
    previous_hashes = [item_hash for _, item_hash in previous]
    current_hashes = [item_hash for _, item_hash in current]
    if previous_hashes == current_hashes:
        return False, None
    index = 0
    limit = min(len(previous_hashes), len(current_hashes))
    while index < limit and previous_hashes[index] == current_hashes[index]:
        index += 1
    if index < len(current):
        return True, current[index][0]
    if index < len(previous):
        return True, previous[index][0]
    return True, index


# --------------------------------------------------------------------------- #
# Usage and diagnostics (scalars only)
# --------------------------------------------------------------------------- #

def _number(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value < 0:
        return None
    return value


def _first_number(values: Any) -> float | int | None:
    for value in values:
        number = _number(value)
        if number is not None:
            return number
    return None


def _detail_number(usage: dict, key: str, subkey: str) -> float | int | None:
    details = usage.get(key)
    if isinstance(details, dict):
        return _number(details.get(subkey))
    return None


def _usage_totals(usage: Any) -> tuple[float | int | None, float | int | None]:
    """Return (prompt_tokens, cached_tokens) for known usage shapes."""
    if not isinstance(usage, dict):
        return None, None
    cached = _first_number((
        usage.get("cached_tokens"),
        _detail_number(usage, "prompt_tokens_details", "cached_tokens"),
        _detail_number(usage, "input_tokens_details", "cached_tokens"),
        usage.get("cache_read_input_tokens"),
        usage.get("cache_read_tokens"),
        usage.get("prompt_cache_hit_tokens"),
        usage.get("cachedContentTokenCount"),
        usage.get("cached_content_token_count"),
    ))
    prompt = _number(usage.get("prompt_tokens"))
    if prompt is None:
        input_tokens = _number(usage.get("input_tokens"))
        if input_tokens is not None:
            cache_read = _number(usage.get("cache_read_input_tokens"))
            cache_created = _number(usage.get("cache_creation_input_tokens"))
            if cache_read is not None or cache_created is not None:
                # Anthropic-style usage: input_tokens excludes cache reads
                # and creations.
                prompt = input_tokens + (cache_read or 0) + (cache_created or 0)
            else:
                # Responses-style usage: input_tokens already includes hits.
                prompt = input_tokens
    if prompt is None:
        prompt = _first_number((
            usage.get("promptTokenCount"),
            usage.get("prompt_token_count"),
        ))
    if prompt is None:
        hits = _number(usage.get("prompt_cache_hit_tokens"))
        misses = _number(usage.get("prompt_cache_miss_tokens"))
        if hits is not None and misses is not None:
            prompt = hits + misses
    return prompt, cached


_SENSITIVE_KEY_FRAGMENTS = (
    "api_key", "apikey", "secret", "password", "passwd",
    "authorization", "credential", "cookie", "private_key",
)


def _sanitize_diagnostics(value: Any) -> dict[str, Any] | None:
    """Keep only scalar diagnostics; drop nested values and secrets."""
    if not isinstance(value, dict):
        return None
    sanitized: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key or len(key) > 80:
            continue
        lowered = key.lower()
        if lowered == "key" or lowered.endswith("_key"):
            continue
        if any(fragment in lowered for fragment in _SENSITIVE_KEY_FRAGMENTS):
            continue
        if isinstance(item, bool) or item is None:
            sanitized[key] = item
        elif isinstance(item, int):
            sanitized[key] = item
        elif isinstance(item, float):
            if math.isfinite(item):
                sanitized[key] = item
        elif isinstance(item, str):
            cleaned = "".join(
                char for char in item[:128] if char.isprintable() or char == "\t"
            )
            sanitized[key] = cleaned
        # Nested mappings, sequences, bytes, and other objects are dropped.
    return sanitized


# --------------------------------------------------------------------------- #
# Result construction
# --------------------------------------------------------------------------- #

_MALFORMED_RECOMMENDATION = (
    "The payload could not be parsed as JSON; fix serialization before "
    "comparing cache prefixes."
)


def _malformed_result(provider_diagnostics: Any) -> dict[str, Any]:
    return {
        "available": False,
        "first_divergence_kind": "malformed_payload",
        "first_divergence_index": None,
        "reusable_prefix_items": 0,
        "reusable_prefix_json_bytes": 0,
        "previous_items": 0,
        "current_items": 0,
        "model_changed": False,
        "tools_changed": False,
        "tool_choice_changed": False,
        "instructions_changed": False,
        "system_changed": False,
        "developer_changed": False,
        "history_rewritten": False,
        "history_appended_only": False,
        "prompt_cache_key_changed": False,
        "settings_changed": False,
        "provider_cache_hit_rate": None,
        "theoretical_prefix_hit_rate": None,
        "suspected_expired": False,
        "provider_diagnostics": _sanitize_diagnostics(provider_diagnostics),
        "recommendations": [_MALFORMED_RECOMMENDATION],
        "reason": "malformed_payload",
    }


def _hit_rate(prompt: float | int | None,
              cached: float | int | None) -> float | None:
    if prompt is None or cached is None or prompt <= 0:
        return None
    return min(1.0, max(0.0, float(cached) / float(prompt)))


def _profile(previous: dict | None, current: Any, hint: str | None,
             previous_usage: Any, current_usage: Any,
             provider_diagnostics: Any) -> dict[str, Any]:
    # previous_usage is accepted for caller symmetry; the reported provider
    # hit rate and expiry inference are properties of the current request.
    _ = previous_usage
    diagnostics = _sanitize_diagnostics(provider_diagnostics)
    if not isinstance(current, dict):
        return _malformed_result(provider_diagnostics)
    if previous is not None and not isinstance(previous, dict):
        return _malformed_result(provider_diagnostics)
    try:
        current_info = _extract(current, hint)
        previous_info = _extract(previous, hint) if previous is not None else None
    except (RecursionError, TypeError, ValueError, OverflowError, AttributeError):
        return _malformed_result(provider_diagnostics)

    prompt_tokens, cached_tokens = _usage_totals(current_usage)
    provider_rate = _hit_rate(prompt_tokens, cached_tokens)

    if previous_info is None:
        return {
            "available": False,
            "first_divergence_kind": "none",
            "first_divergence_index": None,
            "reusable_prefix_items": 0,
            "reusable_prefix_json_bytes": 0,
            "previous_items": 0,
            "current_items": len(current_info["history_hashes"]),
            "model_changed": False,
            "tools_changed": False,
            "tool_choice_changed": False,
            "instructions_changed": False,
            "system_changed": False,
            "developer_changed": False,
            "history_rewritten": False,
            "history_appended_only": False,
            "prompt_cache_key_changed": False,
            "settings_changed": False,
            "provider_cache_hit_rate": provider_rate,
            "theoretical_prefix_hit_rate": None,
            "suspected_expired": False,
            "provider_diagnostics": diagnostics,
            "recommendations": [
                "No previous payload is available; record this request and "
                "compare the next consecutive request."
            ],
        }

    model_changed = previous_info["model_hash"] != current_info["model_hash"]
    tools_changed = previous_info["tools_hashes"] != current_info["tools_hashes"]
    tool_choice_changed = (
        previous_info["tool_choice_hash"] != current_info["tool_choice_hash"])
    instructions_changed, instructions_index = _segment_diff(
        previous_info["instructions"], current_info["instructions"])
    developer_changed, developer_index = _segment_diff(
        previous_info["developer"], current_info["developer"])
    system_changed, system_index = _segment_diff(
        previous_info["system"], current_info["system"])
    settings_changed = previous_info["settings_hash"] != current_info["settings_hash"]
    settings_other_changed = (
        previous_info["settings_other_hash"] != current_info["settings_other_hash"])
    prompt_cache_key_changed = (
        previous_info["prompt_cache_key_hash"]
        != current_info["prompt_cache_key_hash"])

    previous_hashes = previous_info["history_hashes"]
    current_hashes = current_info["history_hashes"]
    common = 0
    for previous_hash, current_hash in zip(previous_hashes, current_hashes):
        if previous_hash != current_hash:
            break
        common += 1
    history_rewritten = common < len(previous_hashes)
    history_appended_only = common == len(previous_hashes)

    # Rendered-order classification: model, tools, instructions/developer/
    # system, settings (including tool choice), prompt cache key, history.
    if model_changed:
        kind, index = "model", None
    elif tools_changed:
        kind, index = "tools", None
    elif instructions_changed:
        kind, index = "instructions", instructions_index
    elif developer_changed:
        kind, index = "developer", developer_index
    elif system_changed:
        kind, index = "system", system_index
    elif settings_changed:
        kind, index = "settings", None
    elif prompt_cache_key_changed:
        kind, index = "prompt_cache_key", None
    elif history_rewritten:
        kind, index = "history", common
    else:
        kind, index = "none", None

    pre_history_changed = (
        model_changed or tools_changed or instructions_changed
        or developer_changed or system_changed or settings_changed
        or prompt_cache_key_changed
    )
    reusable_items = 0 if pre_history_changed else common
    reusable_bytes = sum(current_info["history_lengths"][:reusable_items])
    payload_bytes = current_info["payload_bytes"]
    theoretical_rate = (
        min(1.0, max(0.0, reusable_bytes / payload_bytes))
        if payload_bytes > 0 else None
    )

    suspected_expired = False
    if (
        kind == "none"
        and reusable_bytes > 0
        and payload_bytes > 0
        and prompt_tokens is not None
        and cached_tokens is not None
    ):
        estimate = float(prompt_tokens) * reusable_bytes / payload_bytes
        if estimate > 0 and float(cached_tokens) < 0.5 * estimate:
            suspected_expired = True

    recommendations: list[str] = []
    if model_changed:
        recommendations.append(
            "Keep consecutive requests on the same model when prompt-cache "
            "reuse matters; treat a model switch as a deliberate cold start.")
    if tools_changed:
        recommendations.append(
            "Freeze tool definitions and their order between consecutive "
            "requests to preserve the cached prefix.")
    if tool_choice_changed:
        recommendations.append(
            "Keep tool choice stable between consecutive requests, including "
            "the final no-tools step where applicable.")
    if instructions_changed:
        recommendations.append(
            "Keep instructions stable and move volatile task text later in "
            "the prompt.")
    if developer_changed:
        recommendations.append(
            "Keep developer instructions stable and move volatile task text "
            "later in the prompt.")
    if system_changed:
        recommendations.append(
            "Keep system instructions stable and move volatile task state "
            "later in the prompt.")
    if settings_other_changed:
        recommendations.append(
            "Keep sampling, reasoning, output limits, service tier, and "
            "prompt-cache options stable between consecutive requests.")
    if prompt_cache_key_changed:
        recommendations.append(
            "Keep the prompt cache key stable for a conversation unless a "
            "rotation is intentional.")
    if history_rewritten:
        recommendations.append(
            "Append to history instead of editing earlier items; make "
            "compaction or replay changes at a clear turn boundary.")
    if suspected_expired:
        recommendations.append(
            "Check prompt-cache TTL expiry, routing or account affinity, "
            "and whether prewarm economics justify a warm-up request.")

    return {
        "available": True,
        "first_divergence_kind": kind,
        "first_divergence_index": index,
        "reusable_prefix_items": reusable_items,
        "reusable_prefix_json_bytes": reusable_bytes,
        "previous_items": len(previous_hashes),
        "current_items": len(current_hashes),
        "model_changed": model_changed,
        "tools_changed": tools_changed,
        "tool_choice_changed": tool_choice_changed,
        "instructions_changed": instructions_changed,
        "system_changed": system_changed,
        "developer_changed": developer_changed,
        "history_rewritten": history_rewritten,
        "history_appended_only": history_appended_only,
        "prompt_cache_key_changed": prompt_cache_key_changed,
        "settings_changed": settings_changed,
        "provider_cache_hit_rate": provider_rate,
        "theoretical_prefix_hit_rate": theoretical_rate,
        "suspected_expired": suspected_expired,
        "provider_diagnostics": diagnostics,
        "recommendations": recommendations,
    }


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def profile_payloads(previous: dict | None, current: dict, *,
                     previous_usage: dict | None = None,
                     current_usage: dict | None = None,
                     provider_diagnostics: dict | None = None) -> dict:
    """Compare two parsed provider payloads without exposing their content."""
    return _profile(previous, current, None, previous_usage, current_usage,
                    provider_diagnostics)


def _parse_body(body: Any) -> Any:
    if isinstance(body, (bytes, bytearray, memoryview)):
        return json.loads(bytes(body))
    if isinstance(body, str):
        return json.loads(body)
    raise ValueError("payload body must be JSON bytes")


def profile_bodies(previous: bytes | None, current: bytes, *,
                   api_mode: str = 'openai',
                   previous_usage: dict | None = None,
                   current_usage: dict | None = None,
                   provider_diagnostics: dict | None = None) -> dict:
    """Parse serialized payload bodies safely, then compare them.

    Malformed JSON (or a JSON value that is not an object) yields an
    unavailable profile with ``reason == "malformed_payload"`` and zeroed
    numeric counts instead of raising.
    """
    try:
        current_payload = _parse_body(current)
        previous_payload = _parse_body(previous) if previous is not None else None
    except (ValueError, TypeError, RecursionError):
        return _malformed_result(provider_diagnostics)
    return _profile(previous_payload, current_payload, api_mode,
                    previous_usage, current_usage, provider_diagnostics)
