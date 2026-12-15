"""Provider prompt-cache capability registry.

This module is a small, deterministic policy table for later LLM/context
integration.  It performs no I/O and never invents pricing: a capability that
has not been verified for a route carries ``None`` multipliers, and the
economic helpers then refuse to estimate savings (``None``) instead of
guessing.

Capability policy summary:

* ``auto`` transport selects Responses only for official OpenAI GPT-5.6+
  models on the official endpoint (``https://api.openai.com/v1``,
  non-custom) — the first family with explicit cache breakpoints.
  Earlier official models stay on chat completions in auto mode (forced
  Responses remains available).  Every other route uses chat completions,
  except Anthropic-mode providers which always use the Messages transport.
* ``requested_transport="responses"`` forces the Responses transport for any
  non-Anthropic route, including custom/OpenAI-compatible endpoints.  Such
  forced routes are claimed conservatively: implicit prefix caching only, no
  diagnostics, no prompt-cache-key claim, no pricing multipliers, and no
  ``previous_response_id`` claim, unless the route is the official OpenAI
  endpoint itself.  The one evidence-backed exception is the tested
  TokenRouter DeepSeek route, whose gateway accepted Responses requests with
  tools, ``tool_choice="none"``, a prompt cache key, and an explicit 30m
  breakpoint (and returned cache-write/read counts) in live probes; its
  ``previous_response_id`` lookup returned 404, so continuation stays
  unclaimed there.
* Official OpenAI models at ``gpt-5.6`` and later (including ``gpt-6.x``)
  claim explicit breakpoints with a 1024-token minimum and 30m/12h TTLs.
  Earlier official models claim implicit prefix caching only.
* Anthropic-mode routes claim explicit ``cache_control``-style breakpoints
  semantically, with no Responses support.
* TokenRouter, DeepSeek, and other compatible chat routes claim an implicit
  provider prefix only.  Even the tested TokenRouter route claims no cache
  pricing multipliers, because its cache-read price is unknown here.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "CacheCapability",
    "capability_for",
    "responses_supported",
    "cache_cost_estimate",
    "should_warm_cache",
    "compaction_decision",
]

_ANTHROPIC_PROVIDERS = frozenset({"anthropic", "minimax-oauth"})
_OFFICIAL_OPENAI_HOST = "api.openai.com"
_OFFICIAL_OPENAI_PATH = "/v1"
_TOKENROUTER_HOST = "api.tokenrouter.com"
_TOKENROUTER_TESTED_MODEL = "deepseek/deepseek-v4.1-flash-1017-free"
# Official gpt-5.6+ models whose cache reads are billed at 0.05x ordinary
# input; every other gpt-5.6+ model uses 0.1x.
_NEW_READ_DISCOUNT_MODELS = frozenset({
    "gpt-6.3-astra",
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
})
_TTL_SECONDS = {"5m": 300, "30m": 1800, "1h": 3600, "12h": 43200, "24h": 86400}
_MIN_PREDICTED_REUSES_TO_WARM = 2
_HIGH_CACHE_HIT_RATE = 0.8
_EMERGENCY_WINDOW_FRACTION = 0.85
_HIGH_INFO_LOSS = 0.8


@dataclass(frozen=True)
class CacheCapability:
    """Cache-relevant capabilities for one provider/model/transport route.

    ``None`` multipliers and ``None`` minimums mean "not claimed/unknown",
    not zero.  ``retention_options`` and ``ttl_options`` are empty unless the
    route claims specific values.
    """

    provider: str
    model: str
    transport: str
    supports_responses: bool
    explicit_breakpoints: bool = False
    implicit_breakpoints: bool = False
    prompt_cache_key: bool = False
    diagnostics: bool = False
    previous_response_id: bool = False
    retention_options: tuple[str, ...] = ()
    ttl_options: tuple[str, ...] = ()
    min_cacheable_tokens: int | None = None
    cache_read_multiplier: float | None = None
    cache_write_30m_multiplier: float | None = None
    cache_write_12h_multiplier: float | None = None
    tool_choice_none: bool = False
    streaming: bool = False


def _number(value: Any) -> float | None:
    """Return ``value`` as a finite float, or None when unknown/invalid."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _multiplier(value: Any) -> float | None:
    number = _number(value)
    return number if number is not None and number >= 0 else None


def _normalize_transport(requested_transport: Any) -> str:
    raw = str(requested_transport or "auto").strip().lower().replace("-", "_")
    if raw in {"responses", "response"}:
        return "responses"
    if raw in {"chat", "chat_completions", "chatcompletions", "completions"}:
        return "chat"
    if raw in {"anthropic", "messages"}:
        return "anthropic"
    return "auto"


def _normalize_route(provider: Any, model: Any) -> tuple[str, str, str]:
    """Return (provider, display model, lower-case core model id).

    The display model is the bare model id as supplied (provider prefix
    stripped, case preserved); the core id is its lower-case form used for
    all policy matching.  An empty provider follows Ember's model-string
    convention: ``provider/model`` splits, and a bare model defaults to
    OpenAI.
    """
    provider_name = str(provider or "").strip().lower()
    model_name = str(model or "").strip()
    if provider_name and model_name.lower().startswith(provider_name + "/"):
        model_name = model_name[len(provider_name) + 1:]
    elif not provider_name and "/" in model_name:
        provider_name, model_name = model_name.split("/", 1)
        provider_name = provider_name.strip().lower()
        model_name = model_name.strip()
    elif not provider_name and model_name:
        provider_name = "openai"
    return provider_name, model_name.strip(), model_name.strip().lower()


def _is_official_openai_base_url(base_url: Any) -> bool:
    raw = str(base_url or "").strip()
    if not raw:
        return True  # The provider default is https://api.openai.com/v1.
    parsed = urlsplit(raw if "://" in raw else f"https://{raw}")
    return (
        parsed.scheme.lower() == "https"
        and (parsed.hostname or "") == _OFFICIAL_OPENAI_HOST
        and parsed.path.rstrip("/") == _OFFICIAL_OPENAI_PATH
    )


def _is_official_tokenrouter_base_url(base_url: Any) -> bool:
    raw = str(base_url or "").strip()
    if not raw:
        return True  # The provider default is https://api.tokenrouter.com/v1.
    parsed = urlsplit(raw if "://" in raw else f"https://{raw}")
    return (
        parsed.scheme.lower() == "https"
        and (parsed.hostname or "") == _TOKENROUTER_HOST
        and parsed.path.rstrip("/") == _OFFICIAL_OPENAI_PATH
    )


def _gpt_version(core_model: str) -> tuple[int, int] | None:
    match = re.search(r"gpt-(\d+)(?:\.(\d+))?", core_model)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def _is_new_official_model(core_model: str) -> bool:
    version = _gpt_version(core_model)
    if version is None:
        return False
    major, minor = version
    return major > 5 or (major == 5 and minor >= 6)


def _is_read_discount_model(core_model: str) -> bool:
    return any(
        core_model == name or core_model.startswith(name + "-")
        for name in _NEW_READ_DISCOUNT_MODELS
    )


def capability_for(provider: str, model: str, base_url: str = "",
                   custom_endpoint: bool = False,
                   requested_transport: str = "auto") -> CacheCapability:
    """Resolve the cache capability for one provider/model route.

    ``requested_transport`` accepts ``auto`` (default), ``responses``,
    ``chat``, and ``anthropic`` (aliases such as ``chat_completions`` are
    normalized; unknown values fall back to ``auto``).  An Anthropic-mode
    provider always resolves to the ``anthropic`` transport, even when
    Responses is requested, because its native route is Messages.

    ``tool_choice_none`` is claimed only where retaining tools with tool
    selection off is part of the claimed transport semantics: any Responses
    route, official OpenAI chat, or a non-custom Anthropic route.  Unknown
    or custom chat gateways may reject ``tool_choice="none"`` alongside
    tools, so they do not claim it.
    """
    provider_name, display_model, core_model = _normalize_route(provider, model)
    requested = _normalize_transport(requested_transport)
    official_openai = (
        provider_name == "openai"
        and not custom_endpoint
        and _is_official_openai_base_url(base_url)
    )
    is_anthropic = provider_name in _ANTHROPIC_PROVIDERS

    if is_anthropic or requested == "anthropic":
        transport = "anthropic"
    elif requested == "responses":
        transport = "responses"
    elif requested == "chat":
        transport = "chat"
    else:  # auto: Responses only for official OpenAI GPT-5.6+ models.
        transport = (
            "responses"
            if official_openai and _is_new_official_model(core_model)
            else "chat")
    supports_responses = transport == "responses"

    if transport == "anthropic":
        return CacheCapability(
            provider=provider_name, model=display_model, transport=transport,
            supports_responses=False, explicit_breakpoints=True,
            implicit_breakpoints=False, prompt_cache_key=False,
            diagnostics=False, previous_response_id=False,
            retention_options=(), ttl_options=(), min_cacheable_tokens=None,
            cache_read_multiplier=None, cache_write_30m_multiplier=None,
            cache_write_12h_multiplier=None,
            tool_choice_none=not custom_endpoint, streaming=True,
        )

    if official_openai and _is_new_official_model(core_model):
        return CacheCapability(
            provider=provider_name, model=display_model, transport=transport,
            supports_responses=supports_responses,
            # Explicit breakpoints are a Responses claim; a forced chat route
            # for the same model falls back to implicit prefix caching.
            explicit_breakpoints=supports_responses,
            implicit_breakpoints=not supports_responses,
            prompt_cache_key=True, diagnostics=supports_responses,
            previous_response_id=supports_responses,
            retention_options=(), ttl_options=("30m", "12h"),
            min_cacheable_tokens=1024,
            cache_read_multiplier=(
                0.05 if _is_read_discount_model(core_model) else 0.1),
            cache_write_30m_multiplier=1.25, cache_write_12h_multiplier=2.5,
            tool_choice_none=True, streaming=True,
        )

    if official_openai:
        retention = (
            ("24h",) if _gpt_version(core_model) in {(5, 4), (5, 5)}
            else ("in_memory", "24h")
        )
        return CacheCapability(
            provider=provider_name, model=display_model, transport=transport,
            supports_responses=supports_responses,
            explicit_breakpoints=False, implicit_breakpoints=True,
            prompt_cache_key=True, diagnostics=False,
            previous_response_id=supports_responses,
            retention_options=retention, ttl_options=(),
            min_cacheable_tokens=None, cache_read_multiplier=None,
            cache_write_30m_multiplier=1.0, cache_write_12h_multiplier=None,
            tool_choice_none=True, streaming=True,
        )

    if (
        provider_name == "tokenrouter"
        and core_model == _TOKENROUTER_TESTED_MODEL
        and transport == "responses"
        and not custom_endpoint
        and _is_official_tokenrouter_base_url(base_url)
    ):
        # Live-probed gateway behaviour: Responses + tools + tool_choice none
        # + prompt_cache_key + one explicit 30m breakpoint are accepted and
        # cache_write/cached counts are reported; previous_response_id
        # lookups returned 404, so continuation remains unclaimed.
        return CacheCapability(
            provider=provider_name, model=display_model, transport=transport,
            supports_responses=True,
            explicit_breakpoints=True, implicit_breakpoints=True,
            prompt_cache_key=True, diagnostics=False,
            previous_response_id=False,
            retention_options=(), ttl_options=("30m",),
            min_cacheable_tokens=256,
            cache_read_multiplier=None, cache_write_30m_multiplier=None,
            cache_write_12h_multiplier=None,
            tool_choice_none=True, streaming=True,
        )

    # Every remaining route is an OpenAI-compatible chat route in auto mode,
    # or a caller-forced Responses route.  Claim only the implicit provider
    # prefix; pricing, diagnostics, explicit breakpoints, and server-side
    # continuation stay unclaimed.
    return CacheCapability(
        provider=provider_name, model=display_model, transport=transport,
        supports_responses=supports_responses,
        explicit_breakpoints=False, implicit_breakpoints=True,
        prompt_cache_key=False, diagnostics=False,
        previous_response_id=False,
        retention_options=(), ttl_options=(), min_cacheable_tokens=None,
        cache_read_multiplier=None, cache_write_30m_multiplier=None,
        cache_write_12h_multiplier=None,
        tool_choice_none=supports_responses,
        streaming=supports_responses or not custom_endpoint,
    )


def responses_supported(provider: str, model: str, base_url: str = "",
                        custom_endpoint: bool = False,
                        requested_transport: str = "auto") -> bool:
    """Whether ``capability_for(...)`` selects the Responses transport."""
    return capability_for(
        provider, model, base_url=base_url, custom_endpoint=custom_endpoint,
        requested_transport=requested_transport,
    ).supports_responses


def cache_cost_estimate(capability: CacheCapability, *, input_tokens: int,
                        cached_tokens: int, cache_write_30m_tokens: int = 0,
                        cache_write_12h_tokens: int = 0,
                        input_price_per_million: float) -> float | None:
    """Estimate input-token cost in USD, or None when it cannot be known.

    Ordinary (uncached, unwritten) tokens are
    ``input - cached - write30 - write12``.  The estimate is::

        price_per_million / 1e6 * (ordinary
            + cached * read_multiplier
            + write30 * write30_multiplier
            + write12 * write12_multiplier)

    Returns None when the price is unknown/invalid, any token count is
    negative or non-finite, the counts are inconsistent (ordinary < 0), or a
    multiplier needed for a non-zero token class is unknown.  A known price
    of exactly 0 (a free route) legitimately estimates to 0.0.
    """
    counts = [_number(value) for value in (
        input_tokens, cached_tokens, cache_write_30m_tokens,
        cache_write_12h_tokens)]
    if any(count is None or count < 0 for count in counts):
        return None
    price = _number(input_price_per_million)
    if price is None or price < 0:
        return None
    total, cached, write30, write12 = (float(count) for count in counts)
    ordinary = total - cached - write30 - write12
    if ordinary < 0:
        return None
    if price == 0:
        return 0.0
    read = _multiplier(getattr(capability, "cache_read_multiplier", None))
    write_30 = _multiplier(getattr(capability, "cache_write_30m_multiplier", None))
    write_12 = _multiplier(getattr(capability, "cache_write_12h_multiplier", None))
    if cached > 0 and read is None:
        return None
    if write30 > 0 and write_30 is None:
        return None
    if write12 > 0 and write_12 is None:
        return None
    weighted = ordinary
    if cached > 0:
        weighted += cached * (read or 0.0)
    if write30 > 0:
        weighted += write30 * (write_30 or 0.0)
    if write12 > 0:
        weighted += write12 * (write_12 or 0.0)
    return weighted * price / 1_000_000


def _warm_write_multiplier(capability: Any,
                           idle_seconds: float) -> tuple[float | None, bool]:
    """Pick the write tier for a warm, and whether it would expire first.

    Returns ``(multiplier, expired)``.  With claimed TTL tiers the cheapest
    tier that outlives ``idle_seconds`` is charged; an idle gap beyond every
    claimed TTL means a warmed prefix expires before reuse (``expired``).
    Without claimed TTLs the 30m write multiplier (falling back to the 12h
    one) is used and expiry is left to the caller's hit probability.
    """
    write_30 = _multiplier(getattr(capability, "cache_write_30m_multiplier", None))
    write_12 = _multiplier(getattr(capability, "cache_write_12h_multiplier", None))
    ttl_options = {
        str(option).strip().lower()
        for option in (getattr(capability, "ttl_options", ()) or ())
    }
    tiers: list[tuple[int, float | None]] = []
    if "30m" in ttl_options:
        tiers.append((_TTL_SECONDS["30m"], write_30))
    if "12h" in ttl_options:
        tiers.append((_TTL_SECONDS["12h"], write_12))
    if not tiers:
        return (write_30 if write_30 is not None else write_12), False
    eligible = [mult for seconds, mult in tiers
                if mult is not None and seconds >= idle_seconds]
    if eligible:
        return min(eligible), False
    if idle_seconds > max(seconds for seconds, _ in tiers):
        known = [mult for _, mult in tiers if mult is not None]
        return (known[-1] if known else None), True
    return None, False


def should_warm_cache(capability: CacheCapability, *, prefix_tokens: int,
                      predicted_reuses: float, hit_probability: float,
                      input_price_per_million: float, idle_seconds: float = 0,
                      latency_value_usd: float = 0.0) -> dict[str, Any]:
    """Decide whether explicitly warming a prefix is worth paying for.

    Formula (``unit = price_per_million / 1e6``)::

        write_cost     = prefix * write_multiplier * unit
        per_hit_net    = prefix * unit * (1 - read_multiplier)
                         + latency_value_usd
        expected_net   = predicted_reuses * hit_probability * per_hit_net
                         - write_cost

    Warming only pays when the avoided-miss value of expected hits (the
    ordinary-input cost a hit avoids, minus what the cache read still costs,
    plus the caller's per-hit latency value) exceeds the extra write cost.
    The write tier follows ``idle_seconds`` against the claimed TTLs: a gap
    beyond 30m charges the 12h write tier where claimed, and a gap beyond
    every claimed TTL makes the effective hit probability zero.  For routes
    with no claimed TTLs, ``hit_probability`` must already condition on the
    idle gap.

    The decision is deliberately conservative: ``warm`` requires explicit
    breakpoints, a prefix at or above any claimed minimum, at least
    ``_MIN_PREDICTED_REUSES_TO_WARM`` (2) predicted reuses, and a positive
    expected net saving.  When the price or a needed multiplier is unknown
    the result is ``warm=False`` with ``expected_net_saving_usd=None``; the
    saving is still reported when computable even if a gate rejects warming.
    """
    if capability is None:
        return {"warm": False, "expected_net_saving_usd": None,
                "reason": "cache capability unavailable"}
    price = _number(input_price_per_million)
    if price is None or price < 0:
        return {"warm": False, "expected_net_saving_usd": None,
                "reason": "input price unknown; cannot estimate warming economics"}
    prefix = _number(prefix_tokens)
    reuses = _number(predicted_reuses)
    hit = _number(hit_probability)
    idle = _number(idle_seconds)
    latency = _number(latency_value_usd)
    if (prefix is None or reuses is None or hit is None or idle is None
            or latency is None or prefix < 0 or reuses < 0 or idle < 0
            or latency < 0 or not 0 <= hit <= 1):
        return {"warm": False, "expected_net_saving_usd": None,
                "reason": "invalid warming inputs"}
    if prefix == 0:
        return {"warm": False, "expected_net_saving_usd": None,
                "reason": "prefix is empty"}

    write_mult, expired = _warm_write_multiplier(capability, idle)
    read_mult = _multiplier(getattr(capability, "cache_read_multiplier", None))
    effective_hit = 0.0 if expired else hit
    expect_hits = reuses > 0 and effective_hit > 0
    if price > 0:
        if expect_hits and read_mult is None:
            return {"warm": False, "expected_net_saving_usd": None,
                    "reason": "cache read multiplier unknown; "
                              "cannot estimate warming economics"}
        if write_mult is None:
            return {"warm": False, "expected_net_saving_usd": None,
                    "reason": "cache write multiplier unknown; "
                              "cannot estimate warming economics"}
    unit = price / 1_000_000
    write_cost = prefix * (write_mult or 0.0) * unit
    gross = 0.0
    if expect_hits:
        per_hit_net = prefix * unit * (1 - (read_mult or 0.0)) + latency
        gross = reuses * effective_hit * per_hit_net
    elif price == 0 and reuses > 0 and effective_hit > 0:
        gross = reuses * effective_hit * latency
    expected_net = gross - write_cost

    minimum = _number(getattr(capability, "min_cacheable_tokens", None))
    if not getattr(capability, "explicit_breakpoints", False):
        reason = "explicit cache breakpoints are required to warm a prefix"
    elif minimum is not None and minimum > 0 and prefix < minimum:
        reason = "prefix below minimum cacheable length"
    elif reuses < _MIN_PREDICTED_REUSES_TO_WARM:
        reason = "fewer than 2 predicted reuses"
    elif expired:
        reason = "idle gap exceeds claimed cache TTL; warmed prefix would expire"
    elif expected_net <= 0:
        reason = ("expected avoided-miss and latency value does not exceed "
                  "write and read cost")
    else:
        return {"warm": True, "expected_net_saving_usd": expected_net,
                "reason": "expected avoided-miss and latency value exceeds "
                          "write and read cost"}
    return {"warm": False, "expected_net_saving_usd": expected_net,
            "reason": reason}


def _cache_hit_rate(last_cached_tokens: Any,
                    last_input_tokens: Any) -> float | None:
    cached = _number(last_cached_tokens)
    total = _number(last_input_tokens)
    if cached is None or total is None or total <= 0 or cached < 0 \
            or cached > total:
        return None
    return cached / total


def _compaction_net_saving(capability: Any, *, estimated: float,
                           summary_tokens: float, future_calls: float,
                           hit_rate: float | None,
                           price: float | None) -> float | None:
    """Cache-economics saving of compacting now, or None when unknown.

    Per future call, removing ``estimated - summary`` tokens saves their
    modelled cost: a fraction ``hit_rate`` would have been cache reads and
    the rest ordinary input, i.e. a factor ``(1 - hit) + hit * read`` of the
    ordinary price.  When no hit rate was observed, the conservative lower
    bound factor ``min(1, read)`` is used (as if every removed token would
    have hit).  One rewrite of the summary prefix into cache at the 30m
    write multiplier is charged once; summarizer generation/output cost is
    not modelled (no inputs price it), so a positive result is a cache-only
    saving, not a full accounting of an LLM summarization call.
    """
    if capability is None or price is None or price < 0 or future_calls < 0:
        return None
    if price == 0:
        return 0.0
    removed = estimated - summary_tokens
    read = _multiplier(getattr(capability, "cache_read_multiplier", None))
    write_30 = _multiplier(getattr(capability, "cache_write_30m_multiplier", None))
    if hit_rate is not None:
        if removed != 0 and hit_rate > 0 and read is None:
            return None
        factor = (1 - hit_rate) + hit_rate * (read or 0.0)
    elif removed != 0:
        if read is None:
            return None
        factor = min(1.0, read)
    else:
        factor = 0.0
    if summary_tokens > 0 and write_30 is None:
        return None
    unit = price / 1_000_000
    rebuild_cost = summary_tokens * (write_30 or 0.0) * unit
    return float(future_calls) * removed * unit * factor - rebuild_cost


def compaction_decision(capability: CacheCapability, *, estimated_tokens: int,
                        budget_tokens: int, window_tokens: int,
                        last_cached_tokens: int | None = None,
                        last_input_tokens: int | None = None,
                        input_price_per_million: float,
                        expected_future_calls: float,
                        summary_tokens: int,
                        info_loss: float = 0.5) -> dict[str, Any]:
    """Decide whether to compact now or defer, with the modelled saving.

    ``summary_tokens`` is treated as the post-compaction context size.
    ``estimated_net_saving_usd`` follows ``_compaction_net_saving`` and is
    None when a price or multiplier needed to compute it is unknown;
    ``cache_hit_rate`` is ``last_cached / last_input`` when both were
    observed validly, else None.

    Precedence: emergency window pressure (>= 85% of ``window_tokens``) or
    being over ``budget_tokens`` always compacts (even at unknown pricing or
    high info loss).  Otherwise the decision defers when no future calls are
    expected, when ``info_loss`` is at least 0.8, when pricing is unknown,
    or when the expected net saving is not positive (called out separately
    for a high cache hit rate >= 0.8).  It compacts when the estimated net
    saving is positive.
    """
    hit_rate = _cache_hit_rate(last_cached_tokens, last_input_tokens)
    estimated = _number(estimated_tokens)
    budget = _number(budget_tokens)
    window = _number(window_tokens)
    summary = _number(summary_tokens)
    if (estimated is None or budget is None or window is None
            or summary is None or estimated < 0 or budget < 0 or window <= 0
            or summary < 0):
        return {"action": "defer",
                "reason": "invalid token estimates for compaction decision",
                "estimated_net_saving_usd": None, "cache_hit_rate": hit_rate}

    price = _number(input_price_per_million)
    future = _number(expected_future_calls)
    info = _number(info_loss)
    emergency = estimated >= _EMERGENCY_WINDOW_FRACTION * window
    over_budget = estimated > budget
    urgent = emergency or over_budget
    urgent_reason = ("emergency window pressure" if emergency
                     else "estimated tokens over budget")
    net = None
    if future is not None and future >= 0:
        net = _compaction_net_saving(
            capability, estimated=estimated, summary_tokens=summary,
            future_calls=future, hit_rate=hit_rate, price=price)

    if future is None or future < 0:
        if urgent:
            return {"action": "compact", "reason": urgent_reason,
                    "estimated_net_saving_usd": None,
                    "cache_hit_rate": hit_rate}
        return {"action": "defer",
                "reason": "invalid expected future calls",
                "estimated_net_saving_usd": None, "cache_hit_rate": hit_rate}
    if info is None:
        if urgent:
            return {"action": "compact", "reason": urgent_reason,
                    "estimated_net_saving_usd": net, "cache_hit_rate": hit_rate}
        return {"action": "defer", "reason": "info loss unknown",
                "estimated_net_saving_usd": net, "cache_hit_rate": hit_rate}

    if urgent:
        return {"action": "compact", "reason": urgent_reason,
                "estimated_net_saving_usd": net, "cache_hit_rate": hit_rate}
    if future <= 0:
        return {"action": "defer", "reason": "no expected future calls",
                "estimated_net_saving_usd": net, "cache_hit_rate": hit_rate}
    info_loss_value = min(1.0, max(0.0, info))
    if info_loss_value >= _HIGH_INFO_LOSS:
        return {"action": "defer",
                "reason": "info loss too high for non-emergency compaction",
                "estimated_net_saving_usd": net, "cache_hit_rate": hit_rate}
    if price is None or price < 0 or net is None:
        return {"action": "defer",
                "reason": "pricing unknown; expected saving cannot be estimated",
                "estimated_net_saving_usd": None, "cache_hit_rate": hit_rate}
    if hit_rate is not None and hit_rate >= _HIGH_CACHE_HIT_RATE and net <= 0:
        return {"action": "defer",
                "reason": "high cache hit rate and expected net saving "
                          "is not positive",
                "estimated_net_saving_usd": net, "cache_hit_rate": hit_rate}
    if net <= 0:
        return {"action": "defer",
                "reason": "expected net saving is not positive",
                "estimated_net_saving_usd": net, "cache_hit_rate": hit_rate}
    return {"action": "compact",
            "reason": "expected net saving is positive",
            "estimated_net_saving_usd": net, "cache_hit_rate": hit_rate}
