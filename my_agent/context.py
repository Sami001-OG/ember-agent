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
                          "summarized": False, "trimmed": 0}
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
            self.last_report = {**self.stats(working), **report}
            self._emit(emit, report)
            working = self._sanitize_tool_pairs(working)
            return working, report

        # 3. summarize the older half, keeping the goal and recent turns
        #    (skip if the early pass already produced a handoff)
        keep = 6
        if not report["summarized"] and len(working) > keep + 3:
            prefix = int(bool(working and working[0].get("role") == "system"))
            older = working[prefix:-keep]
            summary = (self._summarize(older, observe_usage=observe_usage)
                       if allow_llm else "")
            if summary:
                working = [*working[:prefix], {
                    "role": "user", "content": f"CONVERSATION SUMMARY:\n{summary}",
                }] + working[-keep:]
                report["summarized"] = True
                self._reset_estimate()

        # 4. hard trim as a last resort
        prefix = int(bool(working and working[0].get("role") == "system"))
        while (self._estimate(working) > self.budget
               and len(working) > 3):
            # Keep the first user turn or summary, and any system prefix.
            index = prefix + 1
            if index >= len(working) - 1:
                break
            working.pop(index)
            report["trimmed"] += 1

        report["changed"] = True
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
        goal = ""
        for message in messages[prefix:prefix + 2]:
            if message.get("role") == "user" and str(message.get("content") or "").strip():
                goal = str(message["content"])[:400]
                break
        summary = (self._summarize(older, observe_usage=observe_usage,
                                   full_messages=original, warm_summarize=warm_summarize)
                   if allow_llm else "")
        if not summary:
            self.cooldown.record_failure()
            summary = self._deterministic_summary(
                older, goal, guided=not self.config.model_led)
        else:
            self.cooldown.reset()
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
                               goal: str = "", *, guided: bool = True) -> str:
        goals = [goal] if goal else [
            str(m.get("content") or "")[:200] for m in messages
            if m.get("role") == "user"]
        files: list[str] = []
        for message in messages:
            for call in message.get("tool_calls") or []:
                args = (call.get("function") or {}).get("arguments") or ""
                try:
                    data = json.loads(args)
                except json.JSONDecodeError:
                    continue
                if isinstance(data, dict) and data.get("path"):
                    files.append(str(data["path"]))
        lines = ["## Goal", goals[-1] if goals else "(see original goal)",
                 "## Progress", "Earlier turns were compacted deterministically.",
                 "## Relevant Files", ", ".join(dict.fromkeys(files))[:1000] or "none"]
        if guided:
            lines.extend(("## Next Steps", "Continue the current task and verify changes."))
        return "\n".join(lines)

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
