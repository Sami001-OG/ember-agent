"""Dynamic command timeouts: rules + learned history + escalation.

A fixed timeout is either too short for builds or too generous for `echo`.
This policy picks a limit per command, remembers how long commands actually
took, and backs off after a timeout instead of failing the same way forever.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .tools.common import atomic_write_text, preserve_corrupt
from typing import Any

# Last matching rule wins, like permission rules.
BUILTIN_RULES: list[tuple[str, int]] = [
    (r"(^|\s)(pwd|echo|true|false|date)(\s|$)", 15),
    (r"\b(ls|cat|head|tail|grep|rg|find)\b", 30),
    (r"\b(pytest|unittest|npm test|pnpm test|go test|cargo test|make)\b", 300),
    (r"\b(pip install|pip3 install|npm install|pnpm install|yarn install|git clone|docker|apt|pkg install)\b", 600),
]


@dataclass
class TimeoutRule:
    pattern: str
    seconds: int

    def matches(self, command: str) -> bool:
        try:
            return re.search(self.pattern, command, re.IGNORECASE) is not None
        except re.error:
            return command.lower().startswith(self.pattern.lower())


class TimeoutPolicy:
    def __init__(self, config: Any) -> None:
        self.config = config
        self.base = int(getattr(config, "shell_timeout", 60) or 60)
        self.minimum = max(1, int(getattr(config, "shell_timeout_min", 5)))
        self.maximum = max(self.minimum, int(
            getattr(config, "shell_timeout_max", 900)))
        self.adaptive = bool(getattr(config, "shell_timeout_adaptive", True))
        self.rules = [TimeoutRule(pattern, seconds)
                      for pattern, seconds in BUILTIN_RULES]
        raw = str(getattr(config, "shell_timeout_rules", "") or "")
        if raw:
            try:
                for item in json.loads(raw):
                    if isinstance(item, dict) and item.get("pattern"):
                        self.rules.append(TimeoutRule(
                            str(item["pattern"]), int(item.get("seconds", self.base))))
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        self.path = Path(config.session_dir) / "shell_timeouts.json"
        self.stats: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.stats = loaded
            except (json.JSONDecodeError, OSError):
                preserve_corrupt(self.path)

    @staticmethod
    def key(command: str) -> str:
        tokens = command.strip().lower().split()
        if not tokens:
            return "empty"
        if tokens[0] in {"pytest", "python", "python3", "npm", "pnpm", "go",
                         "cargo", "make", "git", "pip", "pip3"}:
            return " ".join(tokens[:3])
        return tokens[0]

    def decide(self, command: str, requested: int = 0) -> int:
        limit = self.base
        for rule in self.rules:
            if rule.matches(command):
                limit = rule.seconds
        if self.adaptive:
            entry = self.stats.get(self.key(command)) or {}
            samples = [float(value) for value in entry.get("samples", [])[-20:]]
            if samples:
                ordered = sorted(samples)
                p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
                learned = int(p95 * 2) + 5
                limit = max(limit, learned)
            failures = int(entry.get("timeouts", 0))
            if failures:
                limit = int(limit * (1.5 ** min(failures, 4)))
        if requested and requested > limit:
            limit = requested
        return max(self.minimum, min(self.maximum, int(limit)))

    def record(self, command: str, elapsed: float, timed_out: bool = False) -> None:
        if not self.adaptive:
            return
        key = self.key(command)
        entry = self.stats.setdefault(key, {"samples": [], "timeouts": 0})
        samples = entry.setdefault("samples", [])
        samples.append(round(elapsed, 3))
        entry["samples"] = samples[-20:]
        if timed_out:
            entry["timeouts"] = int(entry.get("timeouts", 0)) + 1
        elif elapsed < self.decide(command) / 2:
            entry["timeouts"] = max(0, int(entry.get("timeouts", 0)) - 1)
        self.save()

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(self.path, json.dumps(self.stats, indent=2))
        except OSError:
            pass

    def snapshot(self) -> dict[str, Any]:
        return {
            "base": self.base, "min": self.minimum, "max": self.maximum,
            "adaptive": self.adaptive,
            "rules": [{"pattern": r.pattern, "seconds": r.seconds} for r in self.rules],
            "learned": self.stats,
        }
