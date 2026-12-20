"""Effort calibration from observed, verified outcomes.

The heuristic in `Agent.choose_effort` is a prior. This module replaces it with
evidence once a task class has enough verified runs: choose the cheapest effort
that actually completes work, instead of always escalating to `high`.

Route-aware evidence is stored separately under a hash of the route so old,
unscoped records remain readable by the legacy API but are never extrapolated
to a specific model route. Unknown costs are tracked explicitly and are never
treated as free.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

from .session import LOCK_EX, LOCK_SH, _file_lock

LADDER = ("none", "low", "medium", "high", "xhigh", "max")
_CLASSES = {
    "code": ("implement", "create", "write", "fix", "refactor", "build",
             "debug", "test", "repair", "migrate"),
    "analysis": ("analyze", "compare", "review", "explain", "investigate",
                 "why", "audit"),
    "ops": ("deploy", "install", "run ", "configure", "setup", "upgrade"),
}
_ORDER = {level: index for index, level in enumerate(LADDER)}
_ALLOWED_VERIFIED = ("low", "medium")
MAX_ROUTES_PER_SLOT = 16
MAX_COST_SOURCE_CHARS = 64
MIN_VERIFIED_OUTCOMES = 5
MIN_PREFERRED_SUCCESS = 0.90
MAX_COST_RATIO = 0.90
_MAX_COUNT = (1 << 53) - 1
_SOURCES = {"reported", "estimated"}
_ROUTE_COUNTERS = (
    "verified_runs", "verified_successes", "unverified_runs",
    "unverified_successes", "cost_known_runs", "cost_unknown_runs",
    "cost_positive_runs",
)
_lock = threading.Lock()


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
    except (json.JSONDecodeError, OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _count(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        if isinstance(value, float) and not math.isfinite(value):
            return 0
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    return number if 0 <= number <= _MAX_COUNT else 0


def _strict_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value <= _MAX_COUNT else None


def _number(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(number) or number < 0:
        return 0.0
    return number


def _stored_cost(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _cost_value(cost: Any) -> float | None:
    """Return a finite non-negative cost, or None when it is unknown."""
    if cost is None or isinstance(cost, bool):
        return None
    try:
        value = float(cost)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _source(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip().lower()[:MAX_COST_SOURCE_CHARS]
    return text if text in _SOURCES else ""


def _route_entry_ok(entry: Any, *, require_all: bool = False) -> bool:
    if not isinstance(entry, dict):
        return False
    for key in _ROUTE_COUNTERS:
        if key not in entry:
            if require_all:
                return False
            continue
        if _strict_count(entry[key]) is None:
            return False
    if "cost_total" in entry:
        if _stored_cost(entry["cost_total"]) is None:
            return False
    elif require_all:
        return False
    if "cost_source" in entry:
        if not isinstance(entry["cost_source"], str):
            return False
    elif require_all:
        return False
    if "cost_source_mixed" in entry:
        if not isinstance(entry["cost_source_mixed"], bool):
            return False
    elif require_all:
        return False
    return True


def _route_key(route: Any) -> str:
    text = str(route or "").strip()
    if not text:
        return ""
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _load_shared(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        with _file_lock(path.with_suffix(".lock"), LOCK_SH):
            return load(path)
    except OSError:
        return load(path)


def _trim_routes(routes: dict[str, Any], keep: str = "") -> None:
    while len(routes) > MAX_ROUTES_PER_SLOT:
        candidates = [key for key in routes if key != keep] or list(routes)
        victim = min(
            candidates,
            key=lambda key: (
                _number(routes[key].get("last_seen"))
                if isinstance(routes[key], dict) else 0.0,
                str(key),
            ),
        )
        routes.pop(victim, None)


def record(path: Path, task_class: str, effort: str, success: bool,
           tokens: int = 0, cost: float | None = 0.0, *,
           route: str = "", verified: bool = True,
           cost_source: str = "") -> None:
    if effort not in LADDER:
        return
    from .tools.common import atomic_write_text
    path = Path(path)
    key = str(task_class)
    tokens = max(0, _count(tokens))
    cost_value = _cost_value(cost)
    source = _source(cost_source)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, _file_lock(path.with_suffix(".lock"), LOCK_EX):
            data = load(path)
            levels = data.get(key)
            if not isinstance(levels, dict):
                levels = {}
                data[key] = levels
            slot = levels.get(effort)
            if not isinstance(slot, dict):
                slot = {}
                levels[effort] = slot
            prior_runs = _count(slot.get("runs"))
            existing_cost = _stored_cost(slot.get("cost"))
            prior_unknown = _count(slot.get("cost_unknown_runs"))
            if (prior_runs > 0 and existing_cost is None
                    and prior_unknown == 0
                    and _count(slot.get("cost_known_runs")) == 0):
                prior_unknown = prior_runs
            slot["runs"] = prior_runs + 1
            slot["successes"] = (
                _count(slot.get("successes")) + (1 if success else 0))
            slot["tokens"] = _count(slot.get("tokens")) + tokens
            if cost_value is None:
                prior_unknown += 1
            else:
                slot["cost"] = (
                    existing_cost if existing_cost is not None else 0.0
                ) + cost_value
            slot["cost_unknown_runs"] = prior_unknown
            if verified:
                slot["verified_runs"] = _count(slot.get("verified_runs")) + 1
                slot["verified_successes"] = (
                    _count(slot.get("verified_successes"))
                    + (1 if success else 0))
            route_key = _route_key(route)
            if route_key:
                routes = slot.get("routes")
                if not isinstance(routes, dict):
                    routes = {}
                    slot["routes"] = routes
                entry = routes.get(route_key)
                if not _route_entry_ok(entry, require_all=True):
                    entry = {
                        **dict.fromkeys(_ROUTE_COUNTERS, 0),
                        "cost_total": 0.0,
                        "cost_source": "",
                        "cost_source_mixed": False,
                        "last_seen": 0.0,
                    }
                    routes[route_key] = entry
                _trim_routes(routes, route_key)
                entry["last_seen"] = time.time()
                if verified:
                    entry["verified_runs"] += 1
                    if success:
                        entry["verified_successes"] += 1
                    if cost_value is None:
                        entry["cost_unknown_runs"] += 1
                    else:
                        entry["cost_known_runs"] += 1
                        entry["cost_total"] = entry["cost_total"] + cost_value
                        if cost_value > 0:
                            entry["cost_positive_runs"] += 1
                        if not source:
                            entry["cost_source_mixed"] = True
                        elif entry["cost_source_mixed"]:
                            pass
                        elif not entry["cost_source"]:
                            entry["cost_source"] = source
                        elif entry["cost_source"] != source:
                            entry["cost_source_mixed"] = True
                else:
                    entry["unverified_runs"] += 1
                    if success:
                        entry["unverified_successes"] += 1
            try:
                atomic_write_text(path, json.dumps(data, indent=2,
                                                   sort_keys=True))
            except OSError:
                pass
    except OSError:
        pass


def suggest(path: Path, task_class: str, fallback: str,
            min_runs: int = 2, min_success: float = 0.85) -> str:
    """Cheapest level with enough evidence; otherwise the heuristic fallback."""
    data = load(path)
    slots = data.get(task_class) or {}
    if not isinstance(slots, dict):
        return fallback
    adequate: list[str] = []
    for level in LADDER:
        slot = slots.get(level)
        if not isinstance(slot, dict):
            continue
        runs = _count(slot.get("runs"))
        wins = _count(slot.get("successes"))
        if runs >= min_runs and wins / runs >= min_success:
            adequate.append(level)
    if not adequate:
        return fallback
    cheapest = adequate[0]
    return cheapest if _ORDER[cheapest] <= _ORDER.get(fallback, 3) + 1 else fallback


def _verified_evidence(routes: dict[str, Any],
                       route_key: str) -> dict[str, Any] | None:
    entry = routes.get(route_key)
    if not _route_entry_ok(entry, require_all=True):
        return None
    assert isinstance(entry, dict)
    runs = _strict_count(entry.get("verified_runs", 0))
    successes = _strict_count(entry.get("verified_successes", 0))
    known = _strict_count(entry.get("cost_known_runs", 0))
    unknown = _strict_count(entry.get("cost_unknown_runs", 0))
    positive = _strict_count(entry.get("cost_positive_runs", 0))
    if runs is None or successes is None or known is None:
        return None
    if unknown is None or positive is None:
        return None
    if (runs < MIN_VERIFIED_OUTCOMES or successes <= 0 or successes > runs):
        return None
    if entry.get("cost_source_mixed") is True:
        return None
    source = _source(entry.get("cost_source"))
    if not source:
        return None
    if unknown:
        return None
    if known != runs:
        return None
    if positive != runs:
        return None
    total = _stored_cost(entry.get("cost_total"))
    if total is None or not math.isfinite(total) or total <= 0:
        return None
    return {
        "runs": runs,
        "successes": successes,
        "rate": successes / runs,
        "source": source,
        "total": total,
        "cost_per_success": total / successes,
    }


def suggest_verified(path: Path, task_class: str, fallback: str, *,
                     route: str, supported: Any) -> str:
    """Conservatively lower effort from verified, same-route cost evidence.

    Only low/medium are compared; `none` is never selected and `high` is never
    downgraded. Both levels need at least five verified outcomes with complete,
    positive, single-source costs from the same source. A downgrade must be
    perfect on quality; overall candidate quality must be at least the fallback
    rate and at least 90%. The candidate's total cost per success (including
    failed-run costs) must be at least 10% lower. Otherwise keep *fallback*.
    """
    if fallback not in _ALLOWED_VERIFIED:
        return fallback
    try:
        supported_levels = set(supported or ())
    except TypeError:
        return fallback
    if fallback not in supported_levels:
        return fallback
    candidates = [level for level in _ALLOWED_VERIFIED
                  if level != fallback and level in supported_levels]
    if not candidates:
        return fallback
    route_key = _route_key(route)
    if not route_key:
        return fallback
    data = _load_shared(Path(path))
    slots = data.get(task_class)
    if not isinstance(slots, dict):
        return fallback
    fallback_slot = slots.get(fallback)
    if not isinstance(fallback_slot, dict):
        return fallback
    fallback_routes = fallback_slot.get("routes")
    if not isinstance(fallback_routes, dict):
        return fallback
    base = _verified_evidence(fallback_routes, route_key)
    if base is None:
        return fallback
    best: tuple[str, dict[str, Any]] | None = None
    for candidate in candidates:
        candidate_slot = slots.get(candidate)
        if not isinstance(candidate_slot, dict):
            continue
        candidate_routes = candidate_slot.get("routes")
        if not isinstance(candidate_routes, dict):
            continue
        evidence = _verified_evidence(candidate_routes, route_key)
        if evidence is None:
            continue
        if evidence["source"] != base["source"]:
            continue
        if evidence["rate"] + 1e-12 < base["rate"]:
            continue
        if evidence["rate"] + 1e-12 < MIN_PREFERRED_SUCCESS:
            continue
        if (_ORDER[candidate] < _ORDER[fallback]
                and evidence["successes"] < evidence["runs"]):
            continue
        limit = base["cost_per_success"] * MAX_COST_RATIO
        if (evidence["cost_per_success"] > limit
                and not math.isclose(evidence["cost_per_success"], limit,
                                     rel_tol=1e-12, abs_tol=0.0)):
            continue
        if (best is None
                or evidence["cost_per_success"] < best[1]["cost_per_success"]):
            best = (candidate, evidence)
    return best[0] if best is not None else fallback


def report(config: Any) -> dict[str, Any]:
    path = store_path(config)
    data = _load_shared(path)
    rows = []
    for task_class, levels in sorted(data.items()):
        if not isinstance(levels, dict):
            continue
        for level, slot in sorted(levels.items()):
            if not isinstance(slot, dict):
                continue
            runs = _count(slot.get("runs"))
            wins = min(_count(slot.get("successes")), runs)
            verified_runs = min(_count(slot.get("verified_runs")), runs)
            unknown_cost = _count(slot.get("cost_unknown_runs"))
            stored_cost = _stored_cost(slot.get("cost"))
            if unknown_cost or stored_cost is None:
                mean_cost = None
            elif runs:
                mean_cost = round(stored_cost / runs, 6)
            else:
                mean_cost = 0.0
            rows.append({"class": task_class, "effort": level, "runs": runs,
                         "verified_runs": verified_runs,
                         "success_rate": round(wins / runs, 2) if runs else 0.0,
                         "mean_tokens": round(_count(slot.get("tokens")) / runs)
                         if runs else 0,
                         "mean_cost": mean_cost})
    return {"path": str(path), "rows": rows}
