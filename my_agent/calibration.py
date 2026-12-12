"""Effort calibration from observed, verified outcomes.

The heuristic in `Agent.choose_effort` is a prior. This module replaces it with
evidence once a task class has enough verified runs: choose the cheapest effort
that actually completes work, instead of always escalating to `high`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

LADDER = ("none", "low", "medium", "high", "xhigh", "max")
_CLASSES = {
    "code": ("implement", "create", "write", "fix", "refactor", "build",
             "debug", "test", "repair", "migrate"),
    "analysis": ("analyze", "compare", "review", "explain", "investigate",
                 "why", "audit"),
    "ops": ("deploy", "install", "run ", "configure", "setup", "upgrade"),
}


def store_path(config: Any) -> Path:
    import os
    base = Path(os.getenv("AGENT_STATE_DIR") or getattr(config, "state_dir", "")
                or config.session_dir.parent)
    base.mkdir(parents=True, exist_ok=True)
    return base / "effort_calibration.json"


def classify(goal: str) -> str:
    text = f" {str(goal or '').lower()} "
    for name, markers in _CLASSES.items():
        if any(marker in text for marker in markers):
            return name
    return "qa" if len(text) < 200 else "general"


def scope(goal: str) -> str:
    """Class plus size bucket: low effort may suffice for small code tasks
    without silently downgrading a large refactor."""
    text = str(goal or "")
    return f"{classify(text)}:{'large' if len(text) >= 400 else 'small'}"


def load(path: Path) -> dict[str, Any]:
    if not Path(path).exists():
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def record(path: Path, task_class: str, effort: str, success: bool,
           tokens: int = 0, cost: float = 0.0) -> None:
    if effort not in LADDER:
        return
    from .tools.common import atomic_write_text
    data = load(path)
    slot = data.setdefault(task_class, {}).setdefault(
        effort, {"runs": 0, "successes": 0, "tokens": 0, "cost": 0.0})
    slot["runs"] = int(slot.get("runs") or 0) + 1
    slot["successes"] = int(slot.get("successes") or 0) + (1 if success else 0)
    slot["tokens"] = int(slot.get("tokens") or 0) + max(0, int(tokens))
    slot["cost"] = round(float(slot.get("cost") or 0.0) + max(0.0, cost), 8)
    try:
        atomic_write_text(Path(path), json.dumps(data, indent=2, sort_keys=True))
    except OSError:
        pass


def suggest(path: Path, task_class: str, fallback: str,
            min_runs: int = 2, min_success: float = 0.85) -> str:
    """Cheapest level with enough evidence; otherwise the heuristic fallback."""
    data = load(path)
    slots = data.get(task_class) or {}
    adequate: list[str] = []
    for level in LADDER:
        slot = slots.get(level) or {}
        runs = int(slot.get("runs") or 0)
        wins = int(slot.get("successes") or 0)
        if runs >= min_runs and wins / runs >= min_success:
            adequate.append(level)
    if not adequate:
        return fallback
    cheapest = adequate[0]
    order = {level: index for index, level in enumerate(LADDER)}
    return cheapest if order[cheapest] <= order.get(fallback, 3) + 1 else fallback


def report(config: Any) -> dict[str, Any]:
    data = load(store_path(config))
    rows = []
    for task_class, levels in sorted(data.items()):
        for level, slot in sorted(levels.items()):
            runs = int(slot.get("runs") or 0)
            wins = int(slot.get("successes") or 0)
            rows.append({"class": task_class, "effort": level, "runs": runs,
                         "success_rate": round(wins / runs, 2) if runs else 0.0,
                         "mean_tokens": round(int(slot.get("tokens") or 0) / runs)
                         if runs else 0,
                         "mean_cost": round(float(slot.get("cost") or 0) / runs, 6)
                         if runs else 0.0})
    return {"path": str(store_path(config)), "rows": rows}
