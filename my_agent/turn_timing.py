"""Model-visible timing for a single agent turn."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import monotonic
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _receipt_time(value: Any) -> str:
    if isinstance(value, str) and len(value) <= 32:
        try:
            parsed = datetime.fromisoformat(value)
            if parsed.utcoffset() is not None:
                return parsed.astimezone(timezone.utc).isoformat(timespec="milliseconds")
        except (ValueError, OverflowError):
            pass
    return "unknown"


def _receipt_number(value: Any, unit: str, digits: int) -> str:
    if type(value) in (int, float) and 0 <= value <= 1e30:
        return f"{value:.{digits}f} {unit}"
    return "unknown"


@dataclass
class TurnTiming:
    started_at: str = field(default_factory=lambda: _utc_now())
    _start: float = field(default_factory=lambda: monotonic())
    _tokens: int = 0
    _has_usage: bool = False
    _usage_complete: bool = True
    _prompt: int = 0
    _cached: int = 0
    _has_prompt: bool = False
    _prompt_complete: bool = True
    _cache_complete: bool = True

    def observe_usage(self, usage: dict[str, Any], *, incomplete: bool = False) -> None:
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        cached = usage.get("cached_tokens")
        if incomplete or type(prompt) is not int or not 0 <= prompt <= 2**63 - 1:
            self._prompt_complete = False
        else:
            self._has_prompt = True
            self._prompt += prompt
            if type(cached) is int and 0 <= cached <= prompt:
                self._cached += cached
            else:
                self._cache_complete = False
        if (incomplete or type(prompt) is not int or type(completion) is not int
                or not (0 <= prompt <= 2**63 - 1 and 0 <= completion <= 2**63 - 1)):
            self._usage_complete = False
        else:
            self._has_usage = True
            self._tokens += prompt + completion

    def finish(self) -> dict[str, Any]:
        """Capture the end once work settles, before writing the receipt."""
        finished_at = _utc_now()
        duration = max(0.0, monotonic() - self._start)
        rate = (self._tokens / duration
                if duration > 0 and self._has_usage and self._usage_complete else None)
        prompt = self._prompt if self._has_prompt and self._prompt_complete else None
        cached = self._cached if prompt is not None and self._cache_complete else None
        return {
            "started_at": self.started_at, "finished_at": finished_at,
            "duration": duration,
            "tokens_per_second": rate if rate is not None and math.isfinite(rate) else None,
            "prompt_tokens": prompt,
            "cached_tokens": cached,
            "cache_hit_rate": round(100.0 * cached / prompt, 1)
            if prompt and cached is not None else None,
        }

    def prompt(self, previous: dict[str, Any] | None) -> str:
        current = (f"Ember turn timing: user prompt given at {self.started_at}; "
                   f"task delivery pending.")
        if previous is None:
            return current + "\nPrevious session turn: none recorded."
        # Use only typed metadata, never arbitrary receipt text, in the prompt.
        outcome = previous.get("outcome")
        if outcome not in ("complete", "incomplete", "cancelled", "error",
                           "verification_failed", "blocked", "timeout",
                           "limit_reached"):
            outcome = "unknown"
        verification = previous.get("verification")
        if verification not in ("passed", "failed", "blocked", "unverified"):
            verification = "unknown"
        model = previous.get("model")
        # Model ids have no whitespace; reject anything that could carry
        # instructions from a hand-edited receipt.
        if not (isinstance(model, str)
                and re.fullmatch(r"[A-Za-z0-9._:/@+-]{1,120}", model)):
            model = "unknown"
        start = _receipt_time(previous.get("started_at"))
        finish = _receipt_time(previous.get("finished_at"))
        elapsed = _receipt_number(previous.get("duration"), "s", 3)
        rate = _receipt_number(previous.get("tokens_per_second"), "tokens/s", 2)
        return (f"{current}\n"
                f"Previous session turn ({outcome}, verification {verification}, "
                f"model {model}): user prompt given at {start}; "
                f"task delivered at {finish}; elapsed {elapsed}; "
                f"prompt + completion rate {rate}.")
