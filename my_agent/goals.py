"""Durable per-session goals (OpenClaw /goal and Hermes goal state)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from .tools.common import atomic_write_text, preserve_corrupt
from typing import Any

VALID = {"active", "paused", "blocked", "achieved", "cleared"}


@dataclass
class Goal:
    objective: str
    status: str = "active"
    created: str = ""
    updated: str = ""
    subgoals: list[str] | None = None

    def __post_init__(self) -> None:
        self.subgoals = self.subgoals or []
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        self.created = self.created or now
        self.updated = self.updated or now

    def as_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective, "status": self.status,
            "created": self.created, "updated": self.updated,
            "subgoals": self.subgoals or [],
        }


class GoalStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.goal: Goal | None = None
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("objective"):
                    self.goal = Goal(**{k: v for k, v in data.items()
                                        if k in Goal.__dataclass_fields__})
            except (json.JSONDecodeError, OSError, TypeError):
                preserve_corrupt(path)

    def _save(self) -> None:
        if self.goal is None:
            if self.path.exists():
                self.path.unlink()
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.goal.updated = time.strftime("%Y-%m-%d %H:%M:%S")
        atomic_write_text(self.path, json.dumps(self.goal.as_dict(),
                                                ensure_ascii=False, indent=2))

    def set(self, objective: str) -> Goal:
        self.goal = Goal(objective.strip(), "active")
        self._save()
        return self.goal

    def status(self, status: str) -> Goal | None:
        if self.goal is None:
            return None
        if status not in VALID:
            raise ValueError(f"status must be one of {', '.join(sorted(VALID))}")
        self.goal.status = status
        self._save()
        return self.goal

    def add_subgoal(self, text: str) -> Goal | None:
        if self.goal is None:
            return None
        self.goal.subgoals = self.goal.subgoals or []
        self.goal.subgoals.append(text.strip())
        self._save()
        return self.goal

    def remove_subgoal(self, index: int) -> Goal | None:
        if self.goal is None or not self.goal.subgoals:
            return None
        if 0 <= index < len(self.goal.subgoals):
            self.goal.subgoals.pop(index)
            self._save()
        return self.goal

    def clear_subgoals(self) -> Goal | None:
        if self.goal is None:
            return None
        self.goal.subgoals = []
        self._save()
        return self.goal

    def clear(self) -> None:
        self.goal = None
        self._save()

    def context(self) -> str:
        if self.goal is None or self.goal.status == "cleared":
            return ""
        lines = [f"Active goal [{self.goal.status}]: {self.goal.objective}"]
        if self.goal.subgoals:
            lines.append("Subgoals: " + json.dumps(self.goal.subgoals, ensure_ascii=False))
        lines.append("Keep working toward this goal until it is achieved or the user changes it.")
        return "\n".join(lines)
