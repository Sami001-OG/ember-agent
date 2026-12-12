"""Provider-grounded token accounting and learned media costs."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _fingerprint(messages: list[dict[str, Any]]) -> str:
    text = json.dumps(messages, ensure_ascii=False, default=str, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def rough_tokens(messages: list[dict[str, Any]]) -> int:
    text = json.dumps(messages, ensure_ascii=False, default=str)
    return max(0, int(len(text) / 4))


@dataclass
class UsageAnchor:
    """Last provider-confirmed token counts plus an estimate of appended messages."""

    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    count: int
    fingerprint: str
    host_model: str = ""

    @classmethod
    def capture(cls, usage: dict[str, Any], messages: list[dict[str, Any]],
                host_model: str = "") -> "UsageAnchor":
        prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        reasoning = int(usage.get("reasoning_tokens") or 0)
        return cls(prompt, completion, reasoning, len(messages),
                   _fingerprint(messages), host_model)

    def applies(self, messages: list[dict[str, Any]]) -> bool:
        if len(messages) < self.count:
            return False
        return _fingerprint(messages[: self.count]) == self.fingerprint

    def estimate(self, messages: list[dict[str, Any]]) -> int:
        if not self.applies(messages):
            return rough_tokens(messages)
        delta = rough_tokens(messages[self.count:])
        # Provider completion_tokens already include reasoning tokens; adding
        # reasoning again would double-count the replayed assistant turn.
        return self.prompt_tokens + self.completion_tokens + delta

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "count": self.count,
            "fingerprint": self.fingerprint,
        }


class ImageTokenCost:
    """Learn per-image input cost from provider usage residuals."""

    DEFAULT = 1500

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.costs: dict[str, int] = {}
        if path and path.exists():
            try:
                self.costs.update(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                pass

    def get(self, model: str) -> int:
        return self.costs.get(model, self.DEFAULT)

    def observe(self, model: str, text_estimate: int, prompt_tokens: int,
                images: int) -> None:
        if images <= 0 or prompt_tokens <= text_estimate:
            return
        learned = (prompt_tokens - text_estimate) // images
        if 0 < learned < 100_000:
            self.costs[model] = learned
            self.save()

    def save(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.costs), encoding="utf-8")
        except OSError:
            pass


class CompactionCooldown:
    """Escalating cooldown so a broken summarizer cannot re-fire every turn."""

    LADDER = (60, 300, 900)

    def __init__(self) -> None:
        self.failures = 0
        self.until = 0.0

    def blocked(self) -> bool:
        return time.monotonic() < self.until

    def record_failure(self) -> None:
        delay = self.LADDER[min(self.failures, len(self.LADDER) - 1)]
        self.failures += 1
        self.until = time.monotonic() + delay

    def reset(self) -> None:
        self.failures = 0
        self.until = 0.0
