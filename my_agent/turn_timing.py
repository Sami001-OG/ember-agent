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
            "reasoning_tokens": self._reasoning if self._has_usage and self._usage_complete else None,
            "cached_tokens": cached,
            "cache_hit_rate": round(100.0 * cached / prompt, 1)
            if prompt and cached is not None else None,
        }
