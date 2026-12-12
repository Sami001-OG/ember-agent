"""Model-variance monitoring over the usage ledger."""

from __future__ import annotations

import statistics
from typing import Any

FIELDS = ("prompt_tokens", "completion_tokens", "cost")


def _values(rows: list[dict], field: str) -> list[float]:
    return [float(row.get(field) or 0) for row in rows]


def summarize(rows: list[dict], field: str) -> dict[str, float]:
    values = _values(rows, field)
    if not values:
        return {"n": 0, "mean": 0.0, "stdev": 0.0, "cv": 0.0}
    mean = statistics.fmean(values)
    stdev = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"n": len(values), "mean": round(mean, 4),
            "stdev": round(stdev, 4),
            "cv": round(stdev / mean, 3) if mean else 0.0}


def report(rows: list[dict], sigma: float = 3.0) -> dict[str, Any]:
    """Per-field stats and rows that deviate wildly from their model's norm."""
    by_model: dict[str, list[dict]] = {}
    for row in rows:
        by_model.setdefault(str(row.get("model") or "unknown"), []).append(row)
    output: dict[str, Any] = {"models": {}, "alerts": []}
    for model, items in by_model.items():
        stats = {field: summarize(items, field) for field in FIELDS}
        output["models"][model] = stats
        for field, values in ((f, summarize(items, f)) for f in FIELDS):
            mean, stdev = values["mean"], values["stdev"]
            if stdev <= 0:
                continue
            for row in items:
                value = float(row.get(field) or 0)
                if abs(value - mean) > sigma * stdev:
                    output["alerts"].append({
                        "model": model, "field": field,
                        "value": round(value, 4), "mean": mean,
                        "sigma": round(abs(value - mean) / stdev, 1),
                        "session": row.get("session", ""),
                    })
    return output
