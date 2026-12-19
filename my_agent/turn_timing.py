"""Local timing and usage measurements for one turn's UI receipt."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import monotonic
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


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
    _reasoning: int | None = 0
    _output_tokens: int = 0
    _output_duration: float = 0.0
    _output_calls: int = 0
    _output_complete: bool = True

    def observe_usage(self, usage: dict[str, Any], *, incomplete: bool = False) -> None:
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        cached = usage.get("cached_tokens")
        # Reasoning is a subset of completion, not another billable total.
        reasoning = usage.get("reasoning_tokens")
        if (incomplete or type(reasoning) is not int or type(completion) is not int
                or not 0 <= reasoning <= completion <= 2**63 - 1):
            self._reasoning = None
        elif self._reasoning is not None:
            self._reasoning += reasoning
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

    def observe_output(self, usage: dict[str, Any], duration: Any, *,
                       incomplete: bool = False) -> None:
        """Record one completed main model call's output generation time."""
        self._output_calls += 1
        prompt = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        completion = (usage.get("completion_tokens")
                      if isinstance(usage, dict) else None)
        try:
            duration_ok = (isinstance(duration, (int, float))
                           and not isinstance(duration, bool)
                           and math.isfinite(duration) and duration > 0)
        except (TypeError, ValueError, OverflowError):
            duration_ok = False
        if (incomplete or not duration_ok
                or type(prompt) is not int or type(completion) is not int
                or not (0 <= prompt <= 2**63 - 1
                        and 0 <= completion <= 2**63 - 1)):
            self._output_complete = False
            return
        self._output_tokens += completion
        self._output_duration += float(duration)
        if not math.isfinite(self._output_duration):
            self._output_complete = False

    def output_tokens_per_second(self) -> float | None:
        if (not self._output_calls or not self._output_complete
                or self._output_duration <= 0):
            return None
        try:
            rate = self._output_tokens / self._output_duration
        except OverflowError:
            return None
        return rate if math.isfinite(rate) else None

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
            "output_tokens_per_second": self.output_tokens_per_second(),
            "prompt_tokens": prompt,
            "reasoning_tokens": self._reasoning if self._has_usage and self._usage_complete else None,
            "cached_tokens": cached,
            "cache_hit_rate": round(100.0 * cached / prompt, 1)
            if prompt and cached is not None else None,
        }


def finite_rate(value: Any) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        rate = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(rate) or rate < 0:
        return None
    return rate


def receipt_rate(data: dict[str, Any]) -> float | None:
    if "output_tokens_per_second" in data:
        return finite_rate(data.get("output_tokens_per_second"))
    return finite_rate(data.get("tokens_per_second"))
