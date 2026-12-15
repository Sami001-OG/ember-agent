"""Pure conversion helpers for a native OpenAI Responses adapter.

No I/O and no LLM wiring live here: callers pass Ember Chat-style
messages/tools in and plain Responses-shaped dicts out.

Cache-breakpoint policy (only when ``explicit_breakpoints=True``):

* Developer segments are eligible in the stable/core, project and skills
  kinds; the volatile tail never gets a breakpoint.
* A segment qualifies when its estimated token count ``len(text) / 4``
  reaches ``min_cacheable_tokens``.  When that argument is ``None`` the
  threshold is 256 estimated tokens (~1024 chars), which keeps tiny noisy
  breakpoints from fragmenting the reusable prefix.
* At most three explicit breakpoints are emitted in total.  The history
  breakpoint (when it qualifies) reserves one slot, and qualifying
  developer segments are kept in order (first stable segment, then
  project/skills segments).  Extra segments stay unmarked.
* The history breakpoint marks the last ``function_call_output`` item
  when one exists; otherwise it marks the last content block of the
  last user/assistant message item that is not the final output item.
  It qualifies when the cumulative estimated tokens up to and
  including that item reach the same threshold.  Tool-output marking
  has two spellings selected by ``tool_output_breakpoint_style``:
  ``"content"`` (default, documented shape) converts string output to
  a single ``input_text`` block carrying the marker; ``"item"`` keeps
  string output and puts ``prompt_cache_breakpoint`` on the item
  itself (some gateways accept only that spelling).
"""

from __future__ import annotations

import copy
import json
import math
from typing import Any

# Mirrors ``TURN_CACHE_FACTS`` in ``my_agent.sanitize``; kept as a literal
# so this pure module has no package-internal imports.
TURN_CACHE_FACTS_KEY = "_turn_cache_facts"

CACHE_BOUNDARY_MARKER = "<!-- cache-boundary -->"

_EMBER_ONLY_KEYS = frozenset({
    "ui_turn",
    "pinned",
    "reasoning",
    "reasoning_details",
    "reasoning_content",
    TURN_CACHE_FACTS_KEY,
    "TURN_CACHE_FACTS",
})
_FACT_KEYS = (TURN_CACHE_FACTS_KEY, "TURN_CACHE_FACTS")

_PROJECT_MARKERS = (
    "\n\nProject instructions (AGENTS.md):",
    "\n\nWorkspace:",
)
_VOLATILE_MARKERS = (
    "\n\n# Requirements",
    "\n\nRelevant memory:",
    "\n\nTask state:",
    "\n\n## Harness awareness",
    "\n\nCurrent plan:",
)

_DEFAULT_MIN_CACHEABLE_TOKENS = 256
_MAX_EXPLICIT_BREAKPOINTS = 3


# --------------------------------------------------------------------- #
# Canonical JSON
# --------------------------------------------------------------------- #

def canonical_json(value: Any) -> str:
    """Serialize ``value`` deterministically (sorted keys, compact)."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _safe_canonical(value: Any) -> str:
    try:
        return canonical_json(value)
    except (TypeError, ValueError):
        return str(value)


def _sorted_deep(value: Any) -> Any:
    """Deep-copy ``value`` with every dict's keys in sorted order."""
    if isinstance(value, dict):
        return {
            key: _sorted_deep(value[key])
            for key in sorted(value, key=str)
        }
    if isinstance(value, (list, tuple)):
        return [_sorted_deep(item) for item in value]
    return copy.deepcopy(value)


# --------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------- #

def freeze_responses_tools(chat_tools: Any) -> list[dict[str, Any]]:
    """Freeze Chat/Responses tools into sorted flat Responses tools.

    Accepts nested Chat tools (``{"type": "function", "function": {...}}``)
    and already-flat Responses tools, and emits
    ``{"type": "function", "name", "description", "parameters"}`` dicts
    sorted by name (canonical form breaks ties).  ``strict`` is preserved
    only when present (inside ``function`` or at the top level).
    Malformed entries (non-dicts, missing/blank names, non-function
    types, non-dict ``parameters``) are ignored deterministically.  The
    input is deep-copied first, so results never alias caller data.
    """
    if not isinstance(chat_tools, (list, tuple)):
        return []
    frozen: list[dict[str, Any]] = []
    for entry in copy.deepcopy(list(chat_tools)):
        if not isinstance(entry, dict):
            continue
        entry_type = entry.get("type")
        if entry_type is not None and entry_type != "function":
            continue
        fn = entry.get("function")
        source = fn if isinstance(fn, dict) else entry
        name = source.get("name")
        if not isinstance(name, str) or not name:
            continue
        parameters = source.get("parameters")
        if parameters is None:
            parameters = {}
        if not isinstance(parameters, dict):
            continue
        description = source.get("description")
        tool: dict[str, Any] = {
            "type": "function",
            "name": name,
            "description": description if isinstance(description, str) else "",
            "parameters": _sorted_deep(parameters),
        }
        if "strict" in source:
            tool["strict"] = copy.deepcopy(source["strict"])
        elif "strict" in entry:
            tool["strict"] = copy.deepcopy(entry["strict"])
        frozen.append(tool)
    frozen.sort(key=lambda tool: (tool["name"], _safe_canonical(tool)))
    return frozen


# --------------------------------------------------------------------- #
# Text flattening helpers
# --------------------------------------------------------------------- #

def _flatten_to_text(value: Any) -> str:
    """Flatten content to text: text blocks verbatim, other blocks JSON."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("text"), str) \
                    and "type" in item:
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
            elif item is None:
                continue
            else:
                parts.append(_flatten_to_text(item))
        return "".join(parts)
    if isinstance(value, dict):
        if isinstance(value.get("text"), str) and "type" in value:
            return value["text"]
        return _safe_canonical(value)
    return str(value)


def _extract_text(value: Any) -> str:
    """Collect only textual content (used for assistant turns)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    if isinstance(value, dict):
        text = value.get("text")
        return text if isinstance(text, str) else ""
    return str(value)


def _id_str(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return ""


def _message_facts(message: dict[str, Any]) -> str | None:
    for key in _FACT_KEYS:
        if key in message and isinstance(message[key], str):
            return message[key]
    return None


# --------------------------------------------------------------------- #
# System -> developer segmentation
# --------------------------------------------------------------------- #

def _find_heading(text: str, markers: tuple[str, ...]) -> tuple[int, int] | None:
    """Return ``(separator_index, content_start)`` for the earliest marker.

    Markers carry a leading blank line (the separator); bare headings at
    the very start of the text match with index/content-start 0.
    """
    best: tuple[int, int] | None = None
    for marker in markers:
        index = text.find(marker)
        if index >= 0 and (best is None or index < best[0]):
            best = (index, index + 2)
    for marker in markers:
        bare = marker[2:] if marker.startswith("\n\n") else marker
        if text.startswith(bare):
            return (0, 0)
    return best


def _split_before(text: str) -> list[tuple[str, str]]:
    """Split pre-boundary text into core / project segments."""
    cleaned = text.strip("\n")
    if not cleaned:
        return []
    found = _find_heading(cleaned, _PROJECT_MARKERS)
    if found is None:
        return [("core", cleaned)]
    index, content_start = found
    core = cleaned[:index].strip("\n")
    project = cleaned[content_start:].strip("\n")
    segments: list[tuple[str, str]] = []
    if core:
        segments.append(("core", core))
    if project:
        segments.append(("project", project))
    if not segments:
        segments.append(("core", cleaned))
    return segments


def _split_after(text: str) -> list[tuple[str, str]]:
    """Split post-boundary text into skills / volatile segments."""
    cleaned = text.strip("\n")
    if not cleaned:
        return []
    for marker in _VOLATILE_MARKERS:
        bare = marker[2:]
        if cleaned.startswith(bare):
            return [("volatile", cleaned)]
    found = _find_heading(cleaned, _VOLATILE_MARKERS)
    if found is not None:
        index, content_start = found
        pre = cleaned[:index].strip("\n")
        volatile = cleaned[content_start:].strip("\n")
        if "Available skills" in pre:
            segments = []
            if pre:
                segments.append(("skills", pre))
            if volatile:
                segments.append(("volatile", volatile))
            return segments
        return [("volatile", cleaned)]
    if "Available skills" in cleaned:
        return [("skills", cleaned)]
    return [("volatile", cleaned)]


def _split_system(text: str) -> list[tuple[str, str]]:
    """Hierarchically segment system text for developer messages.

    With a cache-boundary marker, the before part splits into
    core/project and the after part into skills/volatile.  Without a
    marker only the core/project split applies.  All text and order are
    preserved apart from separator blank lines around split points and
    the marker itself.
    """
    segments: list[tuple[str, str]]
    if CACHE_BOUNDARY_MARKER in text:
        before, after = text.split(CACHE_BOUNDARY_MARKER, 1)
        segments = _split_before(before) + _split_after(after)
    else:
        segments = _split_before(text)
    return [(kind, segment) for kind, segment in segments if segment.strip()]


# --------------------------------------------------------------------- #
# Message conversion
# --------------------------------------------------------------------- #

def _convert_image_block(block: dict[str, Any]) -> dict[str, Any] | None:
    url: str | None = None
    raw_url = block.get("image_url")
    if isinstance(raw_url, str):
        url = raw_url
    elif isinstance(raw_url, dict) and isinstance(raw_url.get("url"), str):
        url = raw_url["url"]
    if url is None and isinstance(block.get("url"), str):
        url = block["url"]
    file_id = block.get("file_id")
    if not isinstance(file_id, str):
        file_id = None
    if url is None and file_id is None:
        return None
    converted: dict[str, Any] = {"type": "input_image"}
    if url is not None:
        converted["image_url"] = url
    if file_id is not None:
        converted["file_id"] = file_id
    if isinstance(block.get("detail"), str):
        converted["detail"] = block["detail"]
    return converted


def _convert_user_content(content: Any, facts: str | None) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    is_list = isinstance(content, list)
    if is_list:
        for block in content:
            if isinstance(block, str):
                blocks.append({"type": "input_text", "text": block})
            elif isinstance(block, dict):
                block_type = block.get("type")
                if block_type in ("image_url", "input_image", "image") or (
                    block_type not in ("text", "input_text", "output_text")
                    and ("image_url" in block or "file_id" in block
                         or "url" in block)
                ):
                    image = _convert_image_block(block)
                    if image is not None:
                        blocks.append(image)
                elif isinstance(block.get("text"), str):
                    blocks.append({"type": "input_text", "text": block["text"]})
                elif block_type in ("text", "input_text", "output_text"):
                    blocks.append({
                        "type": "input_text",
                        "text": _flatten_to_text(block.get("text")),
                    })
                # Unknown non-text blocks are dropped deterministically.
    else:
        blocks.append({"type": "input_text", "text": _flatten_to_text(content)})
    if facts:
        # Callers should render TURN_CACHE_FACTS before conversion (see
        # sanitize.render_turn_facts); if the key still arrives, append
        # its string value verbatim and never emit the key itself.
        if is_list:
            blocks.append({"type": "input_text", "text": facts})
        elif blocks:
            blocks[0]["text"] = blocks[0]["text"] + facts
        else:
            blocks.append({"type": "input_text", "text": facts})
    return blocks


def _convert_assistant(message: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    text = _extract_text(message.get("content"))
    if text:
        items.append({
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        })
    calls = message.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            if not isinstance(call, dict):
                continue
            fn = call.get("function")
            fn = fn if isinstance(fn, dict) else {}
            name = fn.get("name") if isinstance(fn.get("name"), str) \
                and fn.get("name") else call.get("name")
            if not isinstance(name, str) or not name:
                continue
            # Replayed function_call items need both ids (TokenRouter
            # rejects id-less replay); distinct id/call_id fields win.
            raw_id = _id_str(call.get("id")) or _id_str(fn.get("id"))
            raw_call_id = _id_str(call.get("call_id")) \
                or _id_str(fn.get("call_id"))
            if raw_id and raw_call_id:
                item_id, call_id = raw_id, raw_call_id
            elif raw_call_id:
                item_id = call_id = raw_call_id
            elif raw_id:
                item_id = call_id = raw_id
            else:
                item_id = call_id = ""
            if "arguments" in fn:
                raw_arguments = fn.get("arguments")
            elif "arguments" in call:
                raw_arguments = call.get("arguments")
            else:
                raw_arguments = None
            if isinstance(raw_arguments, str):
                arguments = raw_arguments
            elif raw_arguments is None:
                arguments = "{}"
            else:
                arguments = _safe_canonical(raw_arguments)
            items.append({
                "type": "function_call",
                "id": item_id,
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
                "status": "completed",
            })
    return items


def _threshold(min_cacheable_tokens: Any) -> int:
    if min_cacheable_tokens is None or isinstance(min_cacheable_tokens, bool):
        return _DEFAULT_MIN_CACHEABLE_TOKENS
    try:
        value = int(min_cacheable_tokens)
    except (TypeError, ValueError, OverflowError):
        return _DEFAULT_MIN_CACHEABLE_TOKENS
    return max(0, value)


def convert_messages(
    messages: Any,
    *,
    explicit_breakpoints: bool = False,
    min_cacheable_tokens: Any = None,
    ttl: str = "30m",
    history_breakpoint: bool = True,
    tool_output_breakpoint_style: str = "content",
) -> list[dict[str, Any]]:
    """Convert Ember Chat messages to Responses input items.

    System messages become developer messages (segmented hierarchically,
    see the module docstring); Ember-only keys are never emitted.
    ``TURN_CACHE_FACTS`` (``_turn_cache_facts``) should be rendered by
    the caller before conversion; a string value still present is
    appended verbatim to that user message and a non-string is dropped.
    Explicit breakpoints follow the policy in the module docstring.
    """
    if not isinstance(messages, (list, tuple)):
        return []
    output: list[dict[str, Any]] = []
    developer_kinds: dict[int, str] = {}
    for message in messages:
        if not isinstance(message, dict):
            continue
        role_value = message.get("role")
        role = role_value.strip().lower() if isinstance(role_value, str) else ""
        if role in ("system", "developer"):
            text = _flatten_to_text(message.get("content"))
            for kind, segment in _split_system(text):
                developer_kinds[len(output)] = kind
                output.append({
                    "role": "developer",
                    "content": [{"type": "input_text", "text": segment}],
                })
        elif role == "assistant":
            output.extend(_convert_assistant(message))
        elif role in ("tool", "function"):
            call_id = _id_str(message.get("tool_call_id")) \
                or _id_str(message.get("call_id")) \
                or _id_str(message.get("id"))
            output.append({
                "type": "function_call_output",
                "call_id": call_id,
                "output": _flatten_to_text(message.get("content")),
            })
        else:
            # User and any unknown/missing role (matches sanitize).
            output.append({
                "role": "user",
                "content": _convert_user_content(
                    message.get("content"), _message_facts(message)),
            })

    if explicit_breakpoints:
        _apply_breakpoints(
            output, developer_kinds,
            threshold=_threshold(min_cacheable_tokens),
            ttl=ttl.strip() if isinstance(ttl, str) and ttl.strip() else "30m",
            history=bool(history_breakpoint),
            tool_output_style=tool_output_breakpoint_style,
        )
    return output


def _apply_breakpoints(
    output: list[dict[str, Any]],
    developer_kinds: dict[int, str],
    *,
    threshold: int,
    ttl: str,
    history: bool,
    tool_output_style: str = "content",
) -> None:
    def breakpoint() -> dict[str, Any]:
        return {"mode": "explicit", "ttl": ttl}

    candidate: int | None = None
    if history:
        # A trailing tool result is the highest-value history boundary: it
        # is the newest large prefix the next request must replay.
        for index in range(len(output) - 1, -1, -1):
            if output[index].get("type") == "function_call_output":
                candidate = index
                break
        if candidate is None:
            for index in range(len(output) - 2, -1, -1):
                item = output[index]
                if item.get("role") in ("user", "assistant") \
                        and isinstance(item.get("content"), list) \
                        and item["content"]:
                    candidate = index
                    break
    history_qualifies = False
    if candidate is not None:
        cumulative = sum(
            len(_safe_canonical(item)) / 4
            for item in output[: candidate + 1])
        history_qualifies = cumulative >= threshold

    qualifying: list[int] = []
    for index in sorted(developer_kinds):
        if developer_kinds[index] == "volatile":
            continue
        block = output[index]["content"][0]
        if len(block["text"]) / 4 >= threshold:
            qualifying.append(index)

    budget = _MAX_EXPLICIT_BREAKPOINTS - (1 if history_qualifies else 0)
    for index in qualifying[: max(0, budget)]:
        output[index]["content"][0]["prompt_cache_breakpoint"] = breakpoint()
    if history_qualifies and candidate is not None:
        item = output[candidate]
        if item.get("type") == "function_call_output":
            marker = breakpoint()
            if tool_output_style == "item":
                item["prompt_cache_breakpoint"] = marker
                return
            raw_output = item.get("output")
            if isinstance(raw_output, list) and raw_output:
                last = raw_output[-1]
                if isinstance(last, dict):
                    last["prompt_cache_breakpoint"] = marker
                else:
                    raw_output.append({
                        "type": "input_text", "text": str(last),
                        "prompt_cache_breakpoint": marker})
            else:
                item["output"] = [{
                    "type": "input_text",
                    "text": raw_output if isinstance(raw_output, str) else "",
                    "prompt_cache_breakpoint": marker,
                }]
        else:
            item["content"][-1]["prompt_cache_breakpoint"] = breakpoint()


# --------------------------------------------------------------------- #
# Usage
# --------------------------------------------------------------------- #

def _nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if math.isfinite(value) and value >= 0 and value.is_integer():
            return int(value)
        return None
    if isinstance(value, str):
        try:
            parsed = int(value.strip(), 10)
        except ValueError:
            return None
        return parsed if parsed >= 0 else None
    return None


def _first_nonneg(usage: dict[str, Any], paths: tuple[tuple[str, ...], ...]) -> int | None:
    for path in paths:
        current: Any = usage
        for key in path:
            if not isinstance(current, dict):
                current = None
                break
            current = current.get(key)
        value = _nonneg_int(current)
        if value is not None:
            return value
    return None


def _cache_write_details(usage: dict[str, Any]) -> dict[str, Any] | None:
    paths = (
        ("cache_write_tokens_details",),
        ("input_tokens_details", "cache_write_tokens_details"),
        ("prompt_tokens_details", "cache_write_tokens_details"),
    )
    for path in paths:
        current: Any = usage
        for key in path:
            if not isinstance(current, dict):
                current = None
                break
            current = current.get(key)
        if isinstance(current, dict):
            sanitized: dict[str, Any] = {}
            for key, value in current.items():
                parsed = _nonneg_int(value)
                if isinstance(key, str) and parsed is not None:
                    sanitized[key] = parsed
            if sanitized:
                return sanitized
    return None


def convert_usage(usage: Any) -> dict[str, Any]:
    """Normalize Responses or Chat usage into Ember's flat usage dict.

    Responses ``input_tokens`` already includes cached and cache-write
    tokens, so ``prompt_tokens`` is copied verbatim (never inflated by
    adding cached/write counts, unlike the legacy Anthropic-style
    flattening in ``llm.LLM._flatten_usage``).  Only non-negative ints
    survive; missing/invalid values are omitted.
    """
    if not isinstance(usage, dict):
        return {}
    result: dict[str, Any] = {}

    prompt_tokens = _first_nonneg(usage, (
        ("prompt_tokens",),
        ("input_tokens",),
        ("promptTokenCount",),
        ("prompt_token_count",),
    ))
    if prompt_tokens is not None:
        result["prompt_tokens"] = prompt_tokens

    completion_tokens = _first_nonneg(usage, (
        ("completion_tokens",),
        ("output_tokens",),
        ("candidatesTokenCount",),
        ("candidates_token_count",),
    ))
    if completion_tokens is not None:
        result["completion_tokens"] = completion_tokens

    total_tokens = _nonneg_int(usage.get("total_tokens"))
    if total_tokens is not None:
        result["total_tokens"] = total_tokens

    cached_tokens = _first_nonneg(usage, (
        ("input_tokens_details", "cached_tokens"),
        ("prompt_tokens_details", "cached_tokens"),
        ("cached_tokens",),
        ("cache_read_input_tokens",),
        ("prompt_cache_hit_tokens",),
        ("cachedContentTokenCount",),
        ("cached_content_token_count",),
    ))
    if cached_tokens is not None:
        result["cached_tokens"] = cached_tokens

    cache_write_tokens = _first_nonneg(usage, (
        ("cache_write_tokens",),
        ("input_tokens_details", "cache_write_tokens"),
        ("prompt_tokens_details", "cache_write_tokens"),
        ("cache_creation_input_tokens",),
        ("input_tokens_details", "cache_creation_input_tokens"),
        ("prompt_tokens_details", "cache_creation_input_tokens"),
    ))
    if cache_write_tokens is not None:
        result["cache_write_tokens"] = cache_write_tokens

    cache_write_details = _cache_write_details(usage)
    if cache_write_details is not None:
        result["cache_write_tokens_details"] = cache_write_details

    reasoning_tokens = _first_nonneg(usage, (
        ("output_tokens_details", "reasoning_tokens"),
        ("completion_tokens_details", "reasoning_tokens"),
        ("reasoning_tokens",),
        ("thoughtsTokenCount",),
        ("thoughts_token_count",),
    ))
    if reasoning_tokens is not None:
        result["reasoning_tokens"] = reasoning_tokens

    return result


# --------------------------------------------------------------------- #
# Response parsing
# --------------------------------------------------------------------- #

def _diagnostics(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    result: dict[str, Any] = {}
    for key in ("type", "reason"):
        value = raw.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (str, int, float)) and (
                not isinstance(value, float) or math.isfinite(value)):
            result[key] = value
    for key in ("comparison_reusable_tokens", "cache_missed_tokens"):
        value = _nonneg_int(raw.get(key))
        if value is not None:
            result[key] = value
    return result


def _error_string(raw: Any) -> str | None:
    """Reduce an error payload to its type/code only (never the message)."""
    if raw is None or raw == "" or raw == {} or raw == []:
        return None
    if isinstance(raw, dict):
        parts: list[str] = []
        for key in ("type", "code"):
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
            elif isinstance(value, int) and not isinstance(value, bool):
                parts.append(str(value))
        return ":".join(parts) if parts else "error"
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        if len(stripped) <= 80 and not any(ch.isspace() for ch in stripped):
            return stripped
        return "error"
    return "error"


def _reasoning_text(item: dict[str, Any]) -> str:
    pieces: list[str] = []
    for field in ("summary", "content"):
        value = item.get(field)
        if isinstance(value, list):
            for block in value:
                if isinstance(block, str):
                    pieces.append(block)
                elif isinstance(block, dict) \
                        and isinstance(block.get("text"), str):
                    pieces.append(block["text"])
        elif isinstance(value, str):
            pieces.append(value)
    if not pieces and isinstance(item.get("text"), str):
        pieces.append(item["text"])
    return "".join(pieces)


def parse_response(data: Any) -> dict[str, Any]:
    """Parse a Responses payload into Ember's flat response dict.

    Returns keys ``id``, ``status``, ``text``, ``tool_calls``, ``usage``,
    ``finish_reason``, ``reasoning``, ``diagnostics``, ``error``.
    Tool-call ``id`` is the provider ``call_id`` (so Ember tool outputs
    match); ``call_id`` is repeated when present and ``item_id`` carries
    the distinct Responses output-item ``id`` when there is one.
    Finish mapping: completed+tools -> ``tool_calls``, completed ->
    ``stop``, incomplete/max_output_tokens -> ``length``, any error ->
    ``error``.
    """
    if not isinstance(data, dict):
        data = {}

    response_id = data.get("id")
    status_value = data.get("status")
    status = status_value.strip().lower() if isinstance(status_value, str) else ""

    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    output_items = data.get("output")
    if isinstance(output_items, list):
        for item in output_items:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "message":
                content = item.get("content")
                if isinstance(content, str):
                    text_parts.append(content)
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, str):
                            text_parts.append(block)
                        elif isinstance(block, dict) \
                                and block.get("type") in ("output_text", "text") \
                                and isinstance(block.get("text"), str):
                            text_parts.append(block["text"])
                elif isinstance(item.get("text"), str):
                    text_parts.append(item["text"])
            elif item_type == "function_call":
                name = item.get("name")
                if not isinstance(name, str) or not name:
                    continue
                call_id = _id_str(item.get("call_id"))
                item_id = _id_str(item.get("id"))
                raw_arguments = item.get("arguments")
                if isinstance(raw_arguments, str):
                    arguments = raw_arguments
                elif raw_arguments is None:
                    arguments = "{}"
                else:
                    arguments = _safe_canonical(raw_arguments)
                entry: dict[str, Any] = {
                    "id": call_id or item_id,
                    "name": name,
                    "arguments": arguments,
                }
                if call_id:
                    entry["call_id"] = call_id
                if item_id and call_id and item_id != call_id:
                    entry["item_id"] = item_id
                tool_calls.append(entry)
            elif item_type == "reasoning":
                reasoning_parts.append(_reasoning_text(item))

    error = _error_string(data.get("error"))
    failed = status in ("failed", "cancelled", "canceled")
    if error is not None or failed:
        finish_reason = "error"
        if error is None:
            error = "error"
    elif status == "completed":
        finish_reason = "tool_calls" if tool_calls else "stop"
    elif status == "incomplete":
        details = data.get("incomplete_details")
        reason = details.get("reason") if isinstance(details, dict) else None
        if reason == "max_output_tokens" or not isinstance(reason, str) \
                or not reason.strip():
            finish_reason = "length"
        elif reason == "content_filter":
            finish_reason = "content_filter"
        else:
            finish_reason = reason.strip()
    else:
        finish_reason = ""

    return {
        "id": response_id if isinstance(response_id, str) else "",
        "status": status,
        "text": "".join(text_parts),
        "tool_calls": tool_calls,
        "usage": convert_usage(data.get("usage")),
        "finish_reason": finish_reason,
        "reasoning": "".join(reasoning_parts),
        "diagnostics": _diagnostics(data.get("prompt_cache_diagnostics")),
        "error": error,
    }
