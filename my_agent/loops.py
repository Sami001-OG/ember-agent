"""Detect repeated failing tool strategies before they burn the step budget."""

from __future__ import annotations

import json
import re
from typing import Any

_ERROR_DIGITS = re.compile(r"\d+")


class RecentCallGuard:
    """Bound duplicate-call tracking to a rolling step window."""

    def __init__(self) -> None:
        self._history: dict[str, list[int]] = {}

    def advance(self, step: int) -> None:
        self._history = {
            key: recent for key, steps in self._history.items()
            if (recent := [seen for seen in steps if step - seen < 4])
        }

    def blocks(self, step: int, name: str, args: dict[str, Any]) -> bool:
        if name == "process" and args.get("action") in ("poll", "log", "list"):
            return False
        signature = name + ":" + json.dumps(args, sort_keys=True, default=str)
        recent = self._history.setdefault(signature, [])
        if len(recent) >= 3:
            self._history.pop(signature)
            return True
        recent.append(step)
        return False


class LoopGuard:
    """Warn when the same call signature or the same error keeps repeating.

    Two signals matter. Repeating an identical call that fails wastes steps.
    Repeating *different* calls that fail with the same underlying error is
    often worse: it means the model is not looking at the failure, or the
    harness itself is broken. Both are surfaced with actionable text instead
    of silently retrying.
    """

    KEYS = ("path", "command", "pattern", "query", "symbol", "url",
            "goal", "name", "id", "mode", "action")

    def __init__(self, threshold: int = 3, window: int = 14,
                 max_warnings: int = 2, error_threshold: int = 3) -> None:
        self.threshold = max(2, int(threshold))
        self.window = max(4, int(window))
        self.max_warnings = max(1, int(max_warnings))
        self.error_threshold = max(2, int(error_threshold))
        self.history: list[tuple[str, bool]] = []
        self.error_history: list[tuple[str, str]] = []
        self.warnings = 0

    @classmethod
    def signature(cls, name: str, args: dict[str, Any]) -> str:
        parts = [str(name)]
        for key in cls.KEYS:
            if key in args:
                parts.append(f"{key}={str(args[key])[:80]}")
        return "|".join(parts)

    @staticmethod
    def error_signature(name: str, result: str) -> str:
        """A stable fingerprint of a tool failure, ignoring volatile numbers."""
        text = ""
        try:
            data = json.loads(result)
            if isinstance(data, dict):
                text = str(data.get("error") or data.get("output") or "")
        except (json.JSONDecodeError, TypeError):
            text = str(result or "")
        text = " ".join(text.split())[:200]
        return f"{name}|{_ERROR_DIGITS.sub('#', text)}"

    @classmethod
    def denial_key(cls, name: str, args: dict[str, Any], result: str) -> str:
        if '"policy_denied"' not in result:
            return ""
        try:
            data = json.loads(result)
        except json.JSONDecodeError:
            return ""
        if not isinstance(data, dict) or data.get("error_class") != "policy_denied":
            return ""
        code = data.get("denial_code")
        if code in {"workspace_boundary", "isolation_required"}:
            return code
        if code == "execution_policy":
            return cls.error_signature(name, result)
        return cls.signature(name, args)

    def observe(self, name: str, args: dict[str, Any], ok: bool,
                result: str = "") -> str:
        signature = self.signature(name, args)
        self.history.append((signature, bool(ok)))
        self.history = self.history[-self.window:]
        failures = sum(1 for sig, success in self.history
                       if sig == signature and not success)

        if not ok and result:
            error = self.error_signature(name, result)
            self.error_history.append((name, error))
            self.error_history = self.error_history[-self.window:]
            repeated = sum(1 for tool, item in self.error_history
                           if tool == name and item == error)
            if repeated >= self.error_threshold and self.warnings < self.max_warnings:
                self.warnings += 1
                return (
                    f"The same {name} failure has now occurred {repeated} times "
                    "even across different arguments. Stop retrying it. Read the "
                    "error text, verify the tool/environment, and change approach; "
                    "if this is an Ember tool failure, report it instead of looping."
                )

        if failures >= self.threshold and self.warnings < self.max_warnings:
            self.warnings += 1
            return (
                f"You have repeated the same failing {name} call {failures} times. "
                "Stop repeating it: inspect the actual file/error, then change "
                "strategy (different tool, different arguments, or a smaller edit)."
            )
        return ""
