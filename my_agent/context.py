"""Context-window budgeting: estimation, offloading, trimming, summarization.


Strategy applied before every model call:
  1. Estimate tokens (chars/4, calibrated against real API usage when available).
  2. Offload oversized tool results to disk, leaving a readable pointer.
  3. Collapse older tool results to one-line placeholders.
  4. Summarize the older half of the conversation into a handoff.
  5. As a last resort, hard-trim the oldest messages (always keeping the goal).
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import copy
import json
import re
import uuid
from pathlib import Path
from typing import Any, Callable

from . import pricing
from .cache_capabilities import capability_for, compaction_decision
from .sanitize import render_turn_facts, repair_tool_pairs
from .usage import CompactionCooldown, ImageTokenCost, UsageAnchor, rough_tokens


# Known context windows (conservative values). Prefix-matched against model id.
MODEL_WINDOWS: dict[str, int] = {
    "nvidia/nemotron": 128_000,
    "nvidia/llama": 128_000,
    "mistralai/mistral-large": 256_000,
    "moonshotai/kimi": 200_000,
    "gpt-4o": 128_000,
    "gpt-4.1": 1_000_000,
    "o3": 200_000,
    "claude-sonnet": 200_000,
    "claude-opus": 200_000,
    "gemini-2": 1_000_000,
    "llama-3.3": 128_000,
    # Check the free 1214 route before the broader deepseek-v4.1 prefix so a
    # provider-prefixed id such as openrouter/deepseek/deepseek-v4.1-flash-free
    # keeps its 200k cap instead of inheriting the 1M parent window.
    "deepseek-v4.1-flash-free": 200_000,
    "deepseek/deepseek-v4.1": 1_048_576,
}


def config_model(config: Any) -> str:
    return str(getattr(config, "model", "") or "")


# Fields persisted for the harness or local replay that providers never see.
_PROVIDER_HIDDEN = ("reasoning", "reasoning_details", "reasoning_content",
                    "ui_turn", "pinned")


def _strip_hidden(message: dict[str, Any]) -> dict[str, Any]:
    if not any(key in message for key in _PROVIDER_HIDDEN):
        return message
    return {key: value for key, value in message.items()
            if key not in _PROVIDER_HIDDEN}


def _without_reasoning(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop persisted reasoning and harness-only fields for estimation."""
    if not any(key in message for message in messages for key in _PROVIDER_HIDDEN):
        return messages
    return [_strip_hidden(message) for message in messages]


def _message_json_chars(message: dict[str, Any]) -> int:
    """Exact serialized length of one provider-visible message."""
    return len(json.dumps(_strip_hidden(message), ensure_ascii=False,
                          default=str))


def _serialized_chars(messages: list[dict[str, Any]]) -> int:
    """Exact character length of ``json.dumps`` for a list of messages."""
    if not messages:
        return 2
    text = json.dumps(_without_reasoning(messages), ensure_ascii=False,
                      default=str)
    return len(text)


def estimate_tokens(messages: list[dict[str, Any]], calibration: float = 1.0) -> int:
    """Cheap, provider-independent estimate. Calibration corrects systematic drift."""
    return max(1, int(_serialized_chars(messages) / 4 * calibration))


_SCALAR_TYPES = (str, int, float, bool, type(None))
# Bound retained scalar snapshots so long sessions cannot pin unbounded
# history strings. Rows beyond these limits are still priced exactly, but are
# re-serialized fresh on each estimate instead of being retained.
_CACHE_MAX_ENTRIES = 4096
_CACHE_MAX_CHARS = 4 * 1024 * 1024


def _hidden_count(message: dict[str, Any]) -> int:
    return sum(1 for key in _PROVIDER_HIDDEN if key in message)


def _scalar_snapshot(message: Any) -> tuple[dict[Any, Any], bool] | None:
    """Exact, copy-free snapshot of a scalar-only message.

    Returns None when a field is nested or mutable; those payloads must be
    serialized fresh on every estimate so in-place list/dict mutations are
    always observed. Scalar snapshots are shallow dictionaries holding
    references to immutable values (never copies of content) and are checked
    by exact key/value/type equality.
    """
    if type(message) is not dict:
        return None
    snapshot: dict[Any, Any] = {}
    simple = True
    for key, value in message.items():
        if key in _PROVIDER_HIDDEN:
            continue
        if type(key) is not str or type(value) not in _SCALAR_TYPES:
            return None
        snapshot[key] = value
        if type(value) is not str and value is not None:
            simple = False
    return snapshot, simple


def _scalar_snapshot_matches(snapshot: tuple[dict[Any, Any], bool],
                             message: Any) -> bool:
    """True only when every provider-visible scalar field is unchanged."""
    cached, simple = snapshot
    if type(message) is not dict:
        return False
    if simple and cached == message:
        # For str/None-only rows dict equality is exact and runs in C.
        return True
    if len(cached) != len(message) - _hidden_count(message):
        return False
    for key, value in message.items():
        if key in _PROVIDER_HIDDEN:
            continue
        if key not in cached:
            return False
        old = cached[key]
        if type(old) is not type(value):
            return False
        if type(old) is float:
            # repr distinguishes -0.0/NaN, whose serialized lengths differ.
            if repr(old) != repr(value):
                return False
        elif old != value:
            return False
    return True


def _message_images(message: dict[str, Any]) -> int:
    content = message.get("content")
    if not isinstance(content, list):
        return 0
    return sum(
        1 for block in content
        if isinstance(block, dict)
        and block.get("type") in {"image", "image_url"}
    )


# --- Compaction constraint preservation ------------------------------------
#
# Compaction used to rebuild a deterministic summary from only the first 400
# characters of the goal plus a fixed progress line. Any later user constraint
# or instruction was silently dropped. The helpers below extract the full
# authored goal and every user instruction (including ones carried inside an
# earlier summary), keep mandatory/instruction-bearing text verbatim, and
# return the goal plus instructions unchanged when they are irreducible (too
# large for the budget) so callers can fail honestly instead of truncating.

_SUMMARY_PREFIX = "CONVERSATION SUMMARY:"
_SUMMARY_FORMAT_MARKER = "[ember-compact-v2]"
_CHILD_NOTE_PREFIX = "[UNTRUSTED CHILD RESULT"
_USER_INSTRUCTION_HEADINGS = (
    "user instructions", "constraints", "constraints and instructions",
    "instructions",
)
_CHILD_NOTE_HEADING = "untrusted child results"
_BLOCK_HEADER = re.compile(
    r"<<<EMBER_(TEXT|ITEM|NOTE) len=(\d+)(?: mandatory=([01]))?>>>")


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _is_summary_text(text: str) -> bool:
    stripped = text.lstrip()
    if not stripped.startswith(_SUMMARY_PREFIX):
        return False
    body = stripped[len(_SUMMARY_PREFIX):].lstrip()
    # Only generated v2 handoffs are parsed as summaries. Arbitrary authored
    # text beginning with the legacy prefix (even with Markdown headings) is
    # preserved verbatim as user content.
    return body.startswith(_SUMMARY_FORMAT_MARKER)


def _is_child_note(text: str) -> bool:
    stripped = text.lstrip()
    if not stripped:
        return False
    first = stripped.splitlines()[0]
    return first.startswith(_CHILD_NOTE_PREFIX)


def _parse_summary_sections(text: str) -> dict[str, str]:
    body = text.strip()
    if body.startswith(_SUMMARY_PREFIX):
        body = body[len(_SUMMARY_PREFIX):].strip()
    sections: dict[str, str] = {}
    current: str | None = None
    content_start = 0
    pos = 0
    n = len(body)
    while pos < n:
        line_end = body.find("\n", pos)
        if line_end == -1:
            line_end = n
        line = body[pos:line_end]
        if line.startswith("## "):
            if current is not None:
                sections[current] = body[content_start:pos].strip()
            current = " ".join(line[3:].strip().lower().split())
            content_start = line_end + 1 if line_end < n else n
            pos = content_start
            continue
        if line.startswith("<<<EMBER_"):
            match = _BLOCK_HEADER.fullmatch(line)
            if match:
                length = int(match.group(2))
                tag = match.group(1)
                body_start = line_end + 1 if line_end < n else n
                p = body_start + length
                if p < n and body[p] == "\n":
                    p += 1
                end_marker = f"<<<END_EMBER_{tag}>>>"
                if body.startswith(end_marker, p):
                    p += len(end_marker)
                    next_line = body.find("\n", p)
                    pos = n if next_line == -1 else next_line + 1
                    continue
        pos = line_end + 1 if line_end < n else n
    if current is not None:
        sections[current] = body[content_start:].strip()
    return sections


def _parse_bullet_items(text: str) -> list[str]:
    items: list[str] = []
    current: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("- "):
            if current is not None:
                items.append("\n".join(current))
            current = [line[2:]]
        elif current is not None and line.startswith("  "):
            current.append(line[2:])
        elif current is not None:
            current.append(line)
    if current is not None:
        items.append("\n".join(current))
    return items


def _render_text_block(text: str, *, tag: str = "TEXT",
                       mandatory: bool | None = None) -> str:
    attrs = f" len={len(text)}"
    if mandatory is not None:
        attrs += f" mandatory={1 if mandatory else 0}"
    return (f"<<<EMBER_{tag}{attrs}>>>\n{text}\n"
            f"<<<END_EMBER_{tag}>>>")


def _extract_text_field(section: str) -> str:
    section = section.strip()
    if not section.startswith("<<<EMBER_TEXT"):
        return section
    line_end = section.find("\n")
    if line_end == -1:
        return section
    match = _BLOCK_HEADER.fullmatch(section[:line_end])
    if not match or match.group(1) != "TEXT":
        return section
    start = line_end + 1
    return section[start:start + int(match.group(2))]


def _parse_text_blocks(section: str, tag: str) -> list[tuple[str, bool | None]]:
    section = section.strip()
    if not section.startswith(f"<<<EMBER_{tag}"):
        return []
    items: list[tuple[str, bool | None]] = []
    pos = 0
    n = len(section)
    end_marker = f"<<<END_EMBER_{tag}>>>"
    while pos < n:
        while pos < n and section[pos] in "\r\n\t ":
            pos += 1
        if pos >= n or not section.startswith(f"<<<EMBER_{tag}", pos):
            break
        line_end = section.find("\n", pos)
        if line_end == -1:
            break
        match = _BLOCK_HEADER.fullmatch(section[pos:line_end])
        if not match or match.group(1) != tag:
            break
        length = int(match.group(2))
        start = line_end + 1
        raw = section[start:start + length]
        flag = None if match.group(3) is None else match.group(3) == "1"
        items.append((raw, flag))
        pos = start + length
        if pos < n and section[pos] == "\n":
            pos += 1
        if section.startswith(end_marker, pos):
            pos += len(end_marker)
    return items


def _parse_instruction_items(section: str) -> list[tuple[str, bool]]:
    section = section.strip()
    if not section:
        return []
    if "<<<EMBER_ITEM" not in section:
        return [(item, _instruction_is_mandatory(item))
                for item in _parse_bullet_items(section)]
    items: list[tuple[str, bool]] = []
    pos = 0
    n = len(section)
    end_marker = "<<<END_EMBER_ITEM>>>"
    while pos < n:
        while pos < n and section[pos] in "\r\n\t ":
            pos += 1
        if pos >= n:
            break
        if section.startswith("<<<EMBER_ITEM", pos):
            line_end = section.find("\n", pos)
            if line_end == -1:
                break
            match = _BLOCK_HEADER.fullmatch(section[pos:line_end])
            if not match or match.group(1) != "ITEM":
                break
            length = int(match.group(2))
            start = line_end + 1
            raw = section[start:start + length]
            items.append((raw, match.group(3) == "1"))
            pos = start + length
            if pos < n and section[pos] == "\n":
                pos += 1
            if section.startswith(end_marker, pos):
                pos += len(end_marker)
            continue
        if section.startswith("- ", pos):
            line_end = section.find("\n", pos)
            if line_end == -1:
                line_end = n
            item = section[pos + 2:line_end].rstrip("\r")
            items.append((item, _instruction_is_mandatory(item)))
            pos = line_end + 1 if line_end < n else n
            continue
        break
    return items


def _is_repeated_filler(text: str) -> bool:
    """True only for uniform repetition covering the whole text.

    Mixed text with a repeated prefix/suffix and one unique constraint is
    substantive user content, not disposable filler.
    """
    stripped = " ".join(text.split())
    if len(stripped) <= 320:
        return False
    tokens = stripped.lower().split()
    n = len(tokens)
    if n >= 8:
        for period in range(1, min(8, n // 2) + 1):
            if all(tokens[index] == tokens[index % period]
                   for index in range(n)):
                return True
    compact = "".join(stripped.split())
    m = len(compact)
    if m >= 8:
        for period in range(1, min(25, m // 2) + 1):
            unit = compact[:period]
            if unit * (m // period) + unit[:m % period] == compact:
                return True
    return False


def _instruction_is_mandatory(text: str) -> bool:
    """All substantive user text is mandatory; only repeated filler is optional."""
    return not _is_repeated_filler(text)


def _escape_run_literal(text: str) -> str:
    return (text.replace("\\", "\\\\")
                .replace("⟦", "\\⟦")
                .replace("⟧", "\\⟧"))


def _unescape_run_literal(text: str) -> str:
    return re.sub(r"\\(.)", r"\1", text, flags=re.DOTALL)


def _compress_repeated_runs(text: str, threshold: int = 64) -> str:
    """Reversibly encode long single-character runs (non-whitespace)."""
    if not text or threshold < 2:
        return text
    pattern = re.compile(r"([^\s])\1{" + str(threshold - 1) + r",}")
    matches = list(pattern.finditer(text))
    if not matches:
        return text
    out: list[str] = []
    pos = 0
    for match in matches:
        out.append(_escape_run_literal(text[pos:match.start()]))
        count = len(match.group(0))
        out.append(
            f"⟦{count}:{_escape_run_literal(match.group(1))}⟧")
        pos = match.end()
    out.append(_escape_run_literal(text[pos:]))
    return "".join(out)


def _expand_repeated_runs(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            out.append(text[i + 1])
            i += 2
            continue
        if ch == "⟦":
            j = i + 1
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == "⟧":
                    break
                j += 1
            if j < n:
                body = text[i + 1:j]
                colon = body.find(":")
                if colon > 0 and body[:colon].isdigit():
                    count = int(body[:colon])
                    char = _unescape_run_literal(body[colon + 1:])
                    if char:
                        out.append(char * count)
                        i = j + 1
                        continue
        out.append(ch)
        i += 1
    return "".join(out)


def _collect_compact_state(
    messages: list[dict[str, Any]], goal_hint: str = ""
) -> dict[str, Any]:
    goal = ""
    instructions: list[str] = []
    mandatory: list[bool] = []
    seen: dict[str, int] = {}
    files: list[str] = []
    child_notes: list[str] = []
    seen_notes: set[str] = set()

    def add_file(value: Any) -> None:
        item = str(value or "").strip()
        if item and item.lower() != "none" and item not in files:
            files.append(item)

    def add_note(value: Any) -> None:
        item = str(value or "").strip()
        if not item or item in seen_notes:
            return
        seen_notes.add(item)
        child_notes.append(item)

    def add_instruction(text: Any, *, force_mandatory: bool = False,
                        mandatory_override: bool | None = None) -> None:
        item = str(text or "").strip()
        if not item:
            return
        if goal and " ".join(item.split()) == " ".join(goal.split()):
            return
        index = seen.get(item)
        if index is not None:
            if force_mandatory or mandatory_override:
                mandatory[index] = True
            return
        seen[item] = len(instructions)
        instructions.append(item)
        if mandatory_override is not None:
            mandatory.append(bool(mandatory_override) or force_mandatory)
        else:
            mandatory.append(force_mandatory or _instruction_is_mandatory(item))

    def absorb_summary(text: str) -> None:
        nonlocal goal
        sections = _parse_summary_sections(text)
        if not sections:
            return
        embedded_goal = _extract_text_field(sections.get("goal", ""))
        if embedded_goal and embedded_goal != "(see original goal)" and not goal:
            goal = embedded_goal
        for heading in _USER_INSTRUCTION_HEADINGS:
            if heading in sections:
                for item, mandatory_flag in _parse_instruction_items(
                        sections[heading]):
                    add_instruction(item, mandatory_override=mandatory_flag)
        if _CHILD_NOTE_HEADING in sections:
            for note, _ in _parse_text_blocks(
                    sections[_CHILD_NOTE_HEADING], "NOTE"):
                add_note(note)
        relevant = sections.get("relevant files", "").strip()
        if relevant:
            for item in relevant.split(","):
                add_file(item)

    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        text = _message_text(message).strip()
        if not text:
            continue
        if _is_child_note(text):
            # Keep untrusted child results out of goals and user instructions.
            add_note(text)
            continue
        if _is_summary_text(text):
            absorb_summary(text)
            continue
        if not goal:
            goal = text
        else:
            add_instruction(text)

    hint = str(goal_hint or "").strip()
    if hint:
        if _is_child_note(hint):
            add_note(hint)
        elif _is_summary_text(hint):
            absorb_summary(hint)
        elif not goal:
            goal = hint
        elif " ".join(hint.split()) != " ".join(goal.split()):
            # An explicit full goal outranks an implicitly discovered one;
            # keep the older text as an instruction rather than losing it.
            previous = goal
            goal = hint
            add_instruction(previous)

    for message in messages:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            raw = (call.get("function") or {}).get("arguments") or ""
            try:
                data = json.loads(raw) if isinstance(raw, str) else raw
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(data, dict) and data.get("path"):
                add_file(data["path"])

    if goal:
        normalized_goal = " ".join(goal.split())
        keep = [i for i, item in enumerate(instructions)
                if " ".join(item.split()) != normalized_goal]
        if len(keep) != len(instructions):
            instructions = [instructions[i] for i in keep]
            mandatory = [mandatory[i] for i in keep]
    return {
        "goal": goal,
        "instructions": instructions,
        "mandatory": mandatory,
        "files": files,
        "child_notes": child_notes,
    }


def _render_compact_summary(
    state: dict[str, Any], *, raw_summary: str = "", guided: bool = True,
    max_chars: int | None = None,
) -> str:
    goal = str(state.get("goal") or "").strip() or "(see original goal)"
    instruction_texts = [str(item) for item in state.get("instructions") or []]
    flags = list(state.get("mandatory") or [])
    if len(flags) < len(instruction_texts):
        flags.extend([True] * (len(instruction_texts) - len(flags)))
    files = [str(item) for item in state.get("files") or []]
    child_notes = [str(item) for item in state.get("child_notes") or []]
    raw = str(raw_summary or "").strip()
    mandatory_count = sum(1 for flag in flags[:len(instruction_texts)] if flag)
    goal_block = _render_text_block(goal, tag="TEXT")

    def render_instruction(text: str, mandated: bool) -> str:
        if "\n" in text or "\r" in text:
            return _render_text_block(text, tag="ITEM", mandatory=mandated)
        return "- " + text

    item_blocks = [
        render_instruction(text, flags[index])
        for index, text in enumerate(instruction_texts)
    ]
    note_blocks = [_render_text_block(note, tag="NOTE") for note in child_notes]

    def render(raw_text: str, chosen: set[int],
               chosen_notes: set[int]) -> str:
        lines: list[str] = [_SUMMARY_FORMAT_MARKER]
        if raw_text:
            lines.extend(("## Summary",
                          _render_text_block(raw_text, tag="TEXT")))
        lines.extend(("## Goal", goal_block))
        selected = [index for index in range(len(instruction_texts))
                    if flags[index] or index in chosen]
        if selected:
            lines.append("## User Instructions")
            lines.extend(item_blocks[index] for index in selected)
        selected_notes = [index for index in range(len(child_notes))
                          if index in chosen_notes]
        if selected_notes:
            lines.append("## Untrusted Child Results")
            lines.extend(note_blocks[index] for index in selected_notes)
        lines.extend(("## Progress",
                      "Earlier turns were compacted deterministically.",
                      "## Relevant Files",
                      ", ".join(dict.fromkeys(files))[:1000] or "none"))
        if guided:
            lines.extend(("## Next Steps",
                          "Continue the current task and verify changes."))
        return "\n".join(lines)

    if max_chars is None:
        return render(raw, set(range(len(instruction_texts))),
                      set(range(len(child_notes))))

    chosen: set[int] = set()
    chosen_notes: set[int] = set()
    base = render("", chosen, chosen_notes)
    if len(base) > max_chars:
        compressed = [_compress_repeated_runs(text)
                      for text in instruction_texts]
        if compressed != instruction_texts:
            item_blocks = [
                render_instruction(text, flags[index])
                for index, text in enumerate(compressed)
            ]
            base = render("", chosen, chosen_notes)
    remaining = max(0, max_chars - len(base))
    optional = [index for index in range(len(instruction_texts))
                if not flags[index]]
    raw_text = ""
    if raw and remaining > 0:
        raw_cap = remaining
        if optional or child_notes:
            raw_cap = remaining // 2
        overhead = len(_render_text_block("", tag="TEXT")) + len("## Summary\n") + 1
        text_cap = max(0, raw_cap - overhead)
        if text_cap > 0:
            if len(raw) > text_cap:
                marker = "\n...[summary truncated]"
                keep = max(0, text_cap - len(marker))
                raw_text = (raw[:keep].rstrip() + marker) if keep else ""
            else:
                raw_text = raw
            if raw_text:
                raw_len = len(render(raw_text, chosen, chosen_notes)) - len(base)
                remaining = max(0, remaining - raw_len)

    current_len = len(render(raw_text, chosen, chosen_notes))
    included_notes = False
    for index in range(len(child_notes)):
        block = note_blocks[index]
        extra = len(block) + 1
        if not included_notes:
            extra += len("\n## Untrusted Child Results")
        if current_len + extra <= max_chars:
            chosen_notes.add(index)
            included_notes = True
            current_len += extra
    included_any = mandatory_count > 0
    for index in optional:
        block = item_blocks[index]
        extra = len(block) + 1
        if not included_any:
            extra += len("\n## User Instructions")
        if current_len + extra <= max_chars:
            chosen.add(index)
            included_any = True
            current_len += extra
    return render(raw_text, chosen, chosen_notes)


class ContextManager:
    def __init__(self, config: Any, llm: Any = None) -> None:
        self.config = config
        self.llm = llm
        self.window = config.context_window or self._infer_window(config.model)
        self.reserve = config.context_reserve
        self.max_tool_result = config.context_max_tool_result
        self.dump_dir = Path(config.context_dump_dir)
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        self.calibration = 1.0
        self.eager_compact = getattr(config, "eager_compact", True)
        self.offloads: list[dict[str, str]] = []
        self.last_report: dict[str, Any] = {}
        self.anchor: UsageAnchor | None = None
        self._anchor_limit = int(getattr(config, "context_anchor_limit", 2000))
        self.cooldown = CompactionCooldown()
        self.image_costs = ImageTokenCost(
            Path(config.context_dump_dir) / "image_costs.json")
        self.threshold = float(getattr(config, "compression_threshold", 0.5))
        self.hygiene = float(getattr(config, "hygiene_threshold", 0.85))
        self.last_cached_tokens: int | None = None
        self.last_input_tokens: int | None = None
        # Bounded prefix of (scalar_snapshot | None, serialized_chars)
        # records. Nested payloads keep None and are always re-serialized so
        # in-place mutations cannot go stale; rows past the count/char bounds
        # are priced fresh without retaining their strings.
        self._entries: list[
            tuple[tuple[dict[Any, Any], bool] | None, int]] = []
        self.incremental_hits = 0

    def set_model(self, model: str) -> None:
        """Recompute an inferred window and drop stale provider estimates.

        A fallback/primary swap changes tokenization and cache scope even when
        CONTEXT_WINDOW fixes the window, so the anchor, cached shapes, and
        provider cache-hit statistics must always be invalidated.
        """
        if not getattr(self.config, "context_window", 0):
            self.window = self._infer_window(model)
        self.invalidate_history()

    @staticmethod
    def _infer_window(model: str) -> int:
        lowered = model.lower()
        for prefix, size in MODEL_WINDOWS.items():
            if prefix in lowered:
                return size
        return 32_000

    @property
    def budget(self) -> int:
        return max(1024, self.window - self.reserve)

    def fits_summary(self, messages: list[dict[str, Any]], output_budget: int) -> bool:
        return self._estimate(messages) <= self.window - max(self.reserve, output_budget)

    def input_size(self, messages: list[dict[str, Any]]) -> int:
        """Estimated input tokens, calibrated when the provider supplies usage."""
        return self._estimate(messages)

    def _tokens_from_chars(self, chars: int) -> int:
        return max(1, int(chars / 4 * self.calibration))

    def _refresh_estimate_entries(
        self, messages: list[dict[str, Any]]
    ) -> tuple[int, bool]:
        """Validate/extend the bounded per-message cache and return totals.

        Exact serialized character lengths (including the list brackets and
        ``", "`` separators) are accumulated, and token rounding happens once
        in the caller. Ordinary scalar messages reuse immutable snapshots;
        nested payloads are re-serialized every call so in-place edits are
        detected without probabilistic hashes or content copies. Only a
        bounded prefix is retained; excess rows are still priced exactly.
        """
        entries = self._entries
        previous_len = len(entries)
        total_chars = 2 if not messages else 2 * len(messages)
        reused = False
        retained_chars = 0
        retained_count = 0
        retain = True
        for index, message in enumerate(messages):
            cached = entries[index] if index < previous_len else None
            if (cached is not None and cached[0] is not None
                    and _scalar_snapshot_matches(cached[0], message)):
                entry = cached
                reused = True
            else:
                snapshot = _scalar_snapshot(message)
                # Mutable/nested content is always priced fresh.
                entry = (snapshot, _message_json_chars(message))
            total_chars += entry[1]
            if retain and retained_count < _CACHE_MAX_ENTRIES:
                if entry[0] is None or retained_chars + entry[1] <= _CACHE_MAX_CHARS:
                    if index < len(entries):
                        entries[index] = entry
                    else:
                        entries.append(entry)
                    retained_count += 1
                    if entry[0] is not None:
                        retained_chars += entry[1]
                else:
                    retain = False
            else:
                retain = False
        if len(entries) > retained_count:
            del entries[retained_count:]
        return (total_chars,
                reused and previous_len > 0 and len(messages) >= previous_len)

    def _estimate(self, messages: list[dict[str, Any]]) -> int:
        if self.anchor is not None and self.anchor.applies(messages):
            tail = messages[self.anchor.count:]
            delta = int(_serialized_chars(tail) / 4) if tail else 0
            return self.anchor.prompt_tokens + self.anchor.completion_tokens + delta
        total_chars, reused = self._refresh_estimate_entries(messages)
        if reused:
            self.incremental_hits += 1
        return self._tokens_from_chars(total_chars)

    def _reset_estimate(self) -> None:
        self._entries = []

    def reset_estimate(self) -> None:
        """Drop cached estimate entries, keeping the usage anchor."""
        self._reset_estimate()

    def invalidate_history(self) -> None:
        """Drop cached estimates and provider cache stats after history changes.

        Row edits and appends are detected automatically by the estimate
        cache. Rewind, redo, compaction, session switching, and model/route
        changes still replace the provider-visible history or cache scope, so
        the anchor, retained snapshots, and cache-hit statistics are cleared.
        """
        self.anchor = None
        self.last_cached_tokens = None
        self.last_input_tokens = None
        self._reset_estimate()

    def stats(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        used = self._estimate(messages)
        return {
            "window": self.window,
            "budget": self.budget,
            "used": used,
            "remaining": max(0, self.budget - used),
            "percent": round(100 * used / self.budget, 1),
            "messages": len(messages),
            "tool_results": sum(1 for m in messages if m.get("role") == "tool"),
            "offloaded": len(self.offloads),
            "image_token_cost": self.image_costs.get(config_model(self.config)),
        }

    def calibrate(self, usage: dict[str, Any], messages: list[dict[str, Any]]) -> None:
        actual = usage.get("prompt_tokens") or usage.get("input_tokens")
        cached = usage.get("cached_tokens")
        if type(cached) is int and cached >= 0:
            self.last_cached_tokens = cached
        else:
            # Missing/invalid cache data must not leave the previous route's
            # cache-hit statistics influencing cache-aware compaction.
            self.last_cached_tokens = None
        if type(actual) is int and actual >= 0:
            self.last_input_tokens = actual
        else:
            self.last_input_tokens = None
        guess = self._estimate(messages)
        if actual and guess and 0.5 <= actual / guess <= 2.5:
            self.calibration = 0.9 * self.calibration + 0.1 * (actual / guess)
        if actual:
            images = self._image_count(messages)
            self.image_costs.observe(
                config_model(self.config), guess or rough_tokens(messages),
                int(actual), images)
            # The anchor's prefix fingerprint is O(history). For very long
            # sessions the incremental estimator is already append-only and
            # avoids re-hashing thousands of unchanged messages every step.
            if len(messages) <= self._anchor_limit:
                self.anchor = UsageAnchor.capture(
                    usage, messages, config_model(self.config))
            else:
                self.anchor = None

    def _image_count(self, messages: list[dict[str, Any]]) -> int:
        # Count directly instead of re-serializing history: content lists are
        # always inspected, so same-length/in-place image edits cannot go
        # stale and calibrate never pays a second full JSON serialization.
        return sum(_message_images(message) for message in messages)

    # ------------------------------------------------------------------ #
    def fit(self, messages: list[dict[str, Any]], emit: Callable | None = None, *,
            observe_usage: Callable | None = None,
            warm_summarize: Callable[[list[dict[str, Any]]], str | None] | None = None,
            allow_llm: bool = True,
            expected_future_calls: float | None = None,
            ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not self.eager_compact:
            before = self._estimate(messages)
            if (before <= self.budget
                    and before < self.window * self.threshold):
                report = {"changed": False, "offloaded": 0, "collapsed": 0,
                          "summarized": False, "trimmed": 0,
                          "fits_budget": True}
                self.last_report = {**self.stats(messages), **report}
                return self._sanitize_tool_pairs(messages), report
        working: list[dict[str, Any]] = copy.deepcopy(messages)
        report: dict[str, Any] = {
            "changed": False, "offloaded": 0, "collapsed": 0,
            "summarized": False, "trimmed": 0,
        }
        if self.eager_compact:
            report.update(self._compact_history(working))
            if report["collapsed"] or report["compacted_calls"]:
                report["changed"] = True
                self.invalidate_history()
        before = self._estimate(working)
        # Provider-grounded early compaction: two tiers, like the leaders.
        limit = self.window * self.threshold
        emergency = before >= self.window * self.hygiene
        length_trigger = (self.eager_compact
                          and len(working) > int(getattr(self.config, "compact_after", 24)))
        if ((before >= limit or length_trigger) and len(working) > 8
                and (emergency or before > self.budget or not self.cooldown.blocked())):
            defer_compaction = False
            if getattr(self.config, "cache_aware_compaction", False) \
                    and not emergency:
                cache_decision = self._cache_compaction_decision(
                    working, before, expected_future_calls)
                if cache_decision and cache_decision.get("action") == "defer":
                    defer_compaction = True
                    report["cache_compaction"] = {
                        "action": "defer",
                        "reason": cache_decision.get("reason"),
                        "estimated_net_saving_usd": cache_decision.get(
                            "estimated_net_saving_usd"),
                        "cache_hit_rate": cache_decision.get("cache_hit_rate"),
                    }
            if not defer_compaction and self._compact_early(
                    working, report, observe_usage=observe_usage,
                    warm_summarize=warm_summarize,
                    original=messages, allow_llm=allow_llm):
                before = self._estimate(working)
        if before <= self.budget:
            report["fits_budget"] = True
            self.last_report = {**self.stats(working), **report}
            working = self._sanitize_tool_pairs(working)
            return working, report

        # 1. offload oversized tool results
        for message in working:
            if message.get("role") != "tool":
                continue
            content = str(message.get("content") or "")
            if len(content) <= self.max_tool_result:
                continue
            path = self.dump_dir / f"tool_{uuid.uuid4().hex[:12]}.txt"
            path.write_text(content, encoding="utf-8")
            try:
                import os
                os.chmod(path, 0o600)
            except OSError:
                pass
            message["content"] = (
                f"[Large tool result offloaded: {len(content)} chars]\n"
                f"Saved to: {path}\n"
                "Use read_file with that absolute path if you need the full content."
            )
            self.offloads.append({"path": str(path), "chars": str(len(content))})
            del self.offloads[:-200]
            report["offloaded"] += 1

        # 2. collapse old tool results (keep the most recent 4)
        tool_messages = [m for m in working if m.get("role") == "tool"]
        for message in tool_messages[:-4]:
            content = str(message.get("content") or "")
            if len(content) > 240:
                message["content"] = content[:180] + "...[old result collapsed]"
                report["collapsed"] += 1

        if self._estimate(working) <= self.budget:
            report["changed"] = True
            report["fits_budget"] = True
            self.last_report = {**self.stats(working), **report}
            self._emit(emit, report)
            working = self._sanitize_tool_pairs(working)
            return working, report

        # 3. summarize the older half, keeping the goal and recent turns
        #    (skip if the early pass already produced a handoff)
        keep = 6
        if not report["summarized"] and len(working) > 3:
            prefix = int(bool(working and working[0].get("role") == "system"))
            # With few messages (or little room for a tail) keep only the
            # final message so every earlier user instruction is inside the
            # preserved handoff before hard trimming can drop it.
            tail_keep = keep if len(working) > 9 else 1
            older = working[prefix:-tail_keep]
            if older:
                summary = (self._summarize(older, observe_usage=observe_usage)
                           if allow_llm else "")
                summary = self._compose_summary(
                    summary, older, guided=not self.config.model_led,
                    max_chars=self._summary_char_budget())
                if summary:
                    working = [*working[:prefix], {
                        "role": "user",
                        "content": f"CONVERSATION SUMMARY:\n{summary}",
                    }] + working[-tail_keep:]
                    report["summarized"] = True
                    self._reset_estimate()

        # 4. hard trim as a last resort. A removed user instruction is folded
        #    into the handoff first so each distinct instruction survives once
        #    across the handoff and retained tail.
        prefix = int(bool(working and working[0].get("role") == "system"))
        while (self._estimate(working) > self.budget
               and len(working) > 3):
            # Keep the first user turn or summary, and any system prefix.
            index = prefix + 1
            if index >= len(working) - 1:
                break
            candidate = working[index]
            summary_message = working[prefix]
            if (isinstance(candidate, dict) and candidate.get("role") == "user"
                    and isinstance(summary_message, dict)
                    and summary_message.get("role") == "user"
                    and _is_summary_text(_message_text(summary_message))):
                merged = self._merge_into_summary(
                    _message_text(summary_message), candidate,
                    guided=not self.config.model_led)
                working[prefix] = {
                    "role": "user",
                    "content": f"CONVERSATION SUMMARY:\n{merged}",
                }
            working.pop(index)
            report["trimmed"] += 1

        report["changed"] = True
        self._mark_budget_fit(working, report)
        self.last_report = {**self.stats(working), **report}
        self._emit(emit, report)
        working = self._sanitize_tool_pairs(working)
        return working, report

    def _cache_compaction_decision(
        self, messages: list[dict[str, Any]], estimated: int,
        expected_future_calls: float | None,
    ) -> dict[str, Any] | None:
        try:
            llm = self.llm
            capability = getattr(llm, "cache_capability", None) if llm else None
            if capability is None:
                model = config_model(self.config)
                provider, separator, model_name = model.partition("/")
                if not separator:
                    provider, model_name = "openai", model
                provider = str(getattr(llm, "provider", "") or provider)
                model_name = str(getattr(llm, "model_name", "") or model_name)
                base_url = str(getattr(llm, "base_url", "")
                               or getattr(self.config, "base_url", "") or "")
                capability = capability_for(
                    provider, model_name, base_url,
                    bool(getattr(llm, "is_custom_endpoint", False)),
                    requested_transport=getattr(
                        self.config, "llm_transport", "auto"))
            price = pricing.model_price(config_model(self.config))
            input_price = price[0] if price else None
            keep = 6
            prefix = int(bool(messages and messages[0].get("role") == "system"))
            older = messages[prefix:-keep] if len(messages) > keep + prefix else []
            if any(message.get("pinned") for message in older):
                info_loss = 0.9
            else:
                total_chars = sum(
                    len(str(message.get("content") or "")) for message in older)
                tool_chars = sum(
                    len(str(message.get("content") or ""))
                    for message in older if message.get("role") == "tool")
                info_loss = tool_chars / total_chars if total_chars else 0.0
            return compaction_decision(
                capability, estimated_tokens=int(estimated),
                budget_tokens=int(self.budget), window_tokens=int(self.window),
                last_cached_tokens=self.last_cached_tokens,
                last_input_tokens=self.last_input_tokens,
                input_price_per_million=input_price,
                expected_future_calls=(
                    4 if expected_future_calls is None else expected_future_calls),
                summary_tokens=min(2000, max(200, int(estimated) // 10)),
                info_loss=info_loss)
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            return None

    def _summary_char_budget(self) -> int:
        """Conservative character allowance for a compacted handoff summary.

        Mandatory instructions are never truncated to this limit; the limit
        only bounds optional older messages and narrative summaries so the
        fitted result can stay inside the token budget. If the mandatory
        content itself exceeds the actual budget the caller marks failure.
        """
        budget_chars = int(self.budget * 4 / max(self.calibration, 0.01))
        return max(200, int(budget_chars * 0.65))

    def _compose_summary(self, raw_summary: str | None,
                         messages: list[dict[str, Any]], *,
                         goal: str = "", guided: bool = True,
                         max_chars: int | None = None) -> str:
        state = _collect_compact_state(messages, goal)
        return _render_compact_summary(
            state, raw_summary=raw_summary or "", guided=guided,
            max_chars=max_chars)

    def _merge_into_summary(self, summary_text: str,
                            message: dict[str, Any], *,
                            guided: bool = True) -> str:
        raw = ""
        if _is_summary_text(summary_text):
            sections = _parse_summary_sections(summary_text)
            if "summary" in sections:
                raw = _extract_text_field(sections["summary"])
        state_messages = [{"role": "user", "content": summary_text}]
        text = _message_text(message).strip()
        if text:
            state_messages.append({"role": "user", "content": text})
        state = _collect_compact_state(state_messages)
        return _render_compact_summary(
            state, raw_summary=raw, guided=guided,
            max_chars=self._summary_char_budget())

    def _mark_budget_fit(self, messages: list[dict[str, Any]],
                         report: dict[str, Any]) -> None:
        used = self._estimate(messages)
        fits = used <= self.budget
        report["fits_budget"] = fits
        if not fits:
            report["over_budget"] = True
            report["budget_exceeded_by"] = used - self.budget
            report["error"] = (
                "Preserved user instructions and goal exceed the context "
                "budget; refusing to silently drop them.")
            logger.warning(
                "context compaction left %s tokens over budget (%s > %s)",
                used - self.budget, used, self.budget)

    def _compact_early(self, messages: list[dict[str, Any]],
                       report: dict[str, Any], *,
                       observe_usage: Callable | None = None,
                       warm_summarize: Callable[[list[dict[str, Any]]], str | None] | None = None,
                       original: list[dict[str, Any]] | None = None,
                       allow_llm: bool = True,
                       ) -> bool:
        keep = 6
        prefix = int(bool(messages and messages[0].get("role") == "system"))
        older = messages[prefix:-keep]
        if not older:
            return False
        state_messages = older
        max_chars = self._summary_char_budget()
        raw_summary = (self._summarize(
            older, observe_usage=observe_usage, full_messages=original,
            warm_summarize=warm_summarize) if allow_llm else "")
        if not raw_summary:
            self.cooldown.record_failure()
            summary = self._compose_summary(
                None, state_messages, guided=not self.config.model_led,
                max_chars=max_chars)
        else:
            self.cooldown.reset()
            summary = self._compose_summary(
                raw_summary, state_messages, guided=not self.config.model_led,
                max_chars=max_chars)
        if not summary:
            return False
        messages[:] = [*messages[:prefix], {
            "role": "user", "content": f"CONVERSATION SUMMARY:\n{summary}",
        }] + messages[-keep:]
        self.anchor = None
        self._reset_estimate()
        report["summarized"] = True
        report["changed"] = True  # persist so we do not re-summarize every step
        return True

    @staticmethod
    def _deterministic_summary(messages: list[dict[str, Any]],
                               goal: str = "", *, guided: bool = True,
                               max_chars: int | None = None) -> str:
        state = _collect_compact_state(messages, goal)
        return _render_compact_summary(
            state, guided=guided, max_chars=max_chars)

    def _compact_history(self, messages: list[dict[str, Any]]) -> dict[str, int]:
        """Trim old tool calls/results even when the window is not full.

        Large tool arguments (whole file contents) otherwise get resent on every
        step, which dominates token use in build tasks. Only the two most
        recent assistant turns keep their full arguments.
        """
        report = {"collapsed": 0, "compacted_calls": 0}
        assistant_indices = [i for i, m in enumerate(messages)
                             if m.get("role") == "assistant"]
        keep_from = assistant_indices[-2] if len(assistant_indices) >= 2 else -1
        for index, message in enumerate(messages):
            if message.get("role") == "assistant" and index < keep_from:
                calls = message.get("tool_calls") or []
                for call in calls:
                    function = call.get("function") or {}
                    raw = function.get("arguments") or ""
                    if len(raw) <= 180:
                        continue
                    try:
                        args = json.loads(raw)
                    except json.JSONDecodeError:
                        args = {}
                    if isinstance(args, dict):
                        compact = {k: str(args[k])[:80] for k in (
                            "path", "query", "url", "command", "goal", "name",
                            "pattern", "expression", "action", "tool", "task_id"
                        ) if k in args}
                        compact["_compacted"] = True
                        function["arguments"] = json.dumps(compact, ensure_ascii=False)
                        report["compacted_calls"] += 1
                content = str(message.get("content") or "")
                if len(content) > 600:
                    message["content"] = content[:300] + "...[older thought collapsed]"
                    report["collapsed"] += 1
            elif (message.get("role") == "tool" and not message.get("pinned")
                  and index < len(messages) - 4):
                content = str(message.get("content") or "")
                if len(content) > 240:
                    message["content"] = content[:140] + "...[old result collapsed]"
                    report["collapsed"] += 1
        return report

    def _summarize(self, messages: list[dict[str, Any]], *,
                   observe_usage: Callable | None = None,
                   full_messages: list[dict[str, Any]] | None = None,
                   warm_summarize: Callable[[list[dict[str, Any]]], str | None] | None = None,
                   ) -> str:
        if self.llm is None:
            return ""
        if not getattr(self.config, "compaction_llm_summary", False):
            # Deterministic summaries cost zero model calls; opt in explicitly
            # when narrative quality matters more than token cost.
            return ""
        if (warm_summarize is not None and full_messages is not None
                and getattr(self.config, "warm_compaction", False)):
            # None means no request was attempted. An attempted failure uses
            # the deterministic path, not a second paid summarizer request.
            summary = warm_summarize(self._sanitize_tool_pairs(full_messages))
            if summary is not None:
                return summary
        prompt = (
            "Summarize this conversation into a compact factual handoff. Preserve "
            "the goal, decisions, file paths, commands, and key results. Return "
            "only the summary.\n\n"
            + json.dumps(_without_reasoning(render_turn_facts(messages, aligned=False)),
                         ensure_ascii=False)[:30000]
        )
        response = None
        try:
            response = self.llm.ask([
                {"role": "system", "content": "You summarize conversations faithfully."},
                {"role": "user", "content": prompt},
            ], [], None)
            if (response.tool_calls or response.tool_output_truncated
                    or response.finish_reason in {"length", "max_tokens"}):
                return ""
            return (response.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            return ""
        finally:
            if observe_usage:
                snapshots = getattr(self.llm, "last_interrupted_usage", ())
                for usage in snapshots:
                    observe_usage(usage, incomplete=True)
                if response is not None:
                    observe_usage(response.usage)
                elif not snapshots:
                    observe_usage({}, incomplete=True)

    @staticmethod
    def _sanitize_tool_pairs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop orphan tool results and inject stubs for removed tool calls."""
        return repair_tool_pairs(messages)

    @staticmethod
    def _emit(emit: Callable | None, report: dict[str, Any]) -> None:
        if emit:
            try:
                emit("context", report)
            except Exception as exc:  # noqa: BLE001
                logger.debug("swallowed exception", exc_info=exc)
                pass
