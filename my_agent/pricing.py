"""Runtime token estimates and provider-reported costs in USD.

Rate keys are exact (provider, API model ID) pairs. Benchmark shadow rates
live exclusively in the benchmark harness.
"""

from __future__ import annotations

import math
from typing import Any

# USD per million tokens (uncached input, cached input, completion).
# None means the cached-input price has not been recorded for this rate.
_RATES: dict[tuple[str, str], tuple[float, float | None, float]] = {
    ("tokenrouter", "deepseek/deepseek-v4.1-flash-1017-free"): (0, 0, 0),
    ("tokenrouter", "deepseek/deepseek-v4.1-flash-1017"): (0.075, None, 0.30),
    # DeepSeek V4.1 Flash 1214 (free) is served by OpenCode Zen, not TokenRouter.
    ("opencode-zen", "deepseek-v4.1-flash-free"): (0, 0, 0),
    ("deepseek", "deepseek-chat"): (0.27, None, 1.10),
    ("deepseek", "deepseek-reasoner"): (0.55, None, 2.19),
    ("openai", "gpt-4.1"): (2.00, None, 8.00),
    ("openai", "o3"): (2.00, None, 8.00),
    ("openai", "gpt-4o-mini"): (0.15, None, 0.60),
    ("openai", "gpt-4o"): (2.50, None, 10.00),
    ("gemini", "gemini-2.5-pro"): (1.25, None, 10.00),
    ("gemini", "gemini-2.5-flash"): (0.30, None, 2.50),
    ("gemini", "gemini-2.0-flash"): (0.10, None, 0.40),
    ("xai", "grok-4"): (3.00, None, 15.00),
    ("mistral", "mistral-large-latest"): (2.00, None, 6.00),
}


def _identity(model: str, provider: str = "") -> tuple[str, str]:
    model, provider = model.lower(), provider.lower()
    if provider:
        return provider, model.removeprefix(provider + "/")
    first, separator, rest = model.partition("/")
    return (first, rest) if separator else ("openai", first)


def model_price(model: str, provider: str = "") -> tuple[float, float] | None:
    rate = _RATES.get(_identity(model, provider))
    return (rate[0], rate[2]) if rate is not None else None


def pricing_note(model: str, provider: str = "") -> str:
    issuer, model_id = _identity(model, provider)
    if (issuer, model_id) not in _RATES:
        return "unknown (no provider/model rate)"
    return f"{issuer} list-price estimate for {model_id}"


def cost_breakdown(usage: dict[str, Any], model: str,
                   provider: str = "") -> dict[str, Any]:
    """Bill completion once. Reasoning is a subset of completion."""
    usage = usage or {}
    prompt = max(0, int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0))
    cached = max(0, min(prompt, int(usage.get("cached_tokens") or 0)))
    completion = max(0, int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0))
    result: dict[str, Any] = {
        "known": False, "prompt_tokens": prompt, "cached_tokens": cached,
        "uncached_tokens": prompt - cached, "completion_tokens": completion,
        "reasoning_tokens": max(0, int(usage.get("reasoning_tokens") or 0)),
        "total": None, "source": "unknown", "basis": pricing_note(model, provider),
        "reported": 0.0, "estimated": 0.0,
    }
    aggregate_cost = ("_cost_unknown_calls" in usage
                      or any(key.startswith("_cost_") for key in usage))
    if aggregate_cost:
        reported = float(usage.get("_cost_reported_usd") or 0)
        estimated = float(usage.get("_cost_estimated_usd") or 0)
        if usage.get("_cost_unknown_calls"):
            result.update(reported=reported, estimated=estimated,
                          basis="one or more responses have unknown cost")
            return result
        has_reported = bool(usage.get("_cost_reported_calls"))
        has_estimated = bool(usage.get("_cost_estimated_calls"))
        if has_reported or has_estimated:
            source = "mixed" if has_reported and has_estimated else (
                "reported" if has_reported else "estimated")
            result.update(known=True, total=reported + estimated, source=source,
                          reported=reported, estimated=estimated,
                          basis="provider-reported cost and list-price estimates"
                          if source == "mixed" else
                          "provider-reported USD cost" if source == "reported"
                          else result["basis"])
            return result
    actual = usage.get("provider_cost_usd")
    if (isinstance(actual, (float, int)) and not isinstance(actual, bool)
            and math.isfinite(actual) and actual >= 0):
        result.update(known=True, total=float(actual), source="reported",
                      reported=float(actual), basis="provider-reported USD cost")
        return result
    rate = _RATES.get(_identity(model, provider))
    if rate is None:
        return result
    input_rate, cache_rate, output_rate = rate
    if cached and cache_rate is None:
        result["basis"] += "; cached-token price unknown"
        return result
    cached_cost = cached * (cache_rate or 0) / 1_000_000
    uncached_cost = (prompt - cached) * input_rate / 1_000_000
    output_cost = completion * output_rate / 1_000_000
    total = cached_cost + uncached_cost + output_cost
    result.update(known=True, total=total, source="estimated", estimated=total,
                  cached_cost=cached_cost, uncached_cost=uncached_cost,
                  output_cost=output_cost)
    return result


def estimate_cost(usage: dict[str, Any], model: str,
                  provider: str = "") -> float | None:
    return cost_breakdown(usage, model, provider)["total"]


def format_cost(value: float | None) -> str:
    return "unknown" if value is None else f"${value:.6f}"
