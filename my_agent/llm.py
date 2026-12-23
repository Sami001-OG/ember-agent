"""Multi-provider LLM layer using plain HTTP (no Rust/native dependencies).


Model strings use ``provider/model``. Supported providers:

  OpenAI-compatible: openai, nim/nvidia, gemini, groq, mistral, deepseek,
    openrouter, together, fireworks, ollama, vllm, lmstudio, custom
  Native: anthropic (Messages API)
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import atexit
import copy
import hashlib
import json
import math
import os
import random
import socket
import ssl
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Iterable, Iterator
from urllib.parse import urlsplit

import httpx

from .auth import AuthStore
from .config import DEFAULT_MAX_TOKENS, Config
from .continuation import (
    ContinuationRecord, ReasoningDetailsCollector, apply_thought_signature,
    assistant_fingerprint, extract_thought_signature, merge_thought_signature,
    strip_thought_signature,
)
from . import cache_profiler, pricing, responses_adapter
from .cache_capabilities import capability_for, should_warm_cache
from .model_defaults import NIM_LIGHTNING, NIM_ULTRA
from .request_deadline import DeadlineTransport, RequestDeadlineExceeded


_clients: list[httpx.Client] = []


@atexit.register
def _close_clients() -> None:
    for client in _clients:
        try:
            client.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            pass

ALL_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")
_FULL_EFFORTS = set(ALL_EFFORTS)
ANTHROPIC_COMPATIBLE = {"anthropic", "minimax-oauth"}
TOKENROUTER_CACHE_TESTED_MODEL = "deepseek/deepseek-v4.1-flash-1017-free"
TOKENROUTER_OUTAGE_RECOVERY_MODEL = "deepseek/deepseek-v4.1-flash-1214-free"
TOKENROUTER_OUTAGE_RECOVERY_ROUTE = (
    f"tokenrouter/{TOKENROUTER_OUTAGE_RECOVERY_MODEL}")
_DEFAULT_LLM_MAX_RETRIES = 3
_OUTAGE_RECOVERY_MAX_ATTEMPTS = 6
_ADAPTIVE_FAILURE_STATUSES = frozenset({429, 502, 503, 504})
_ADAPTIVE_RETRY_DELAYS = (3.0, 6.0, 12.0, 24.0, 30.0)
_ADAPTIVE_RETRY_SLEEP_BUDGET = 90.0

PROVIDER_HEADERS: dict[str, dict[str, str]] = {
    "copilot": {
        "Copilot-Integration-Id": "vscode-chat",
        "Editor-Version": "vscode/1.95.0",
    },
}

ANTHROPIC_VERSION = "2026-10-21"

EFFORT_SUPPORT: dict[str, set[str]] = {
    "anthropic": {"low", "medium", "high", "xhigh", "max"},
    "nim": {"low", "medium", "high"},
    "nvidia": {"low", "medium", "high"},
    "openrouter": _FULL_EFFORTS,
    "vercel": _FULL_EFFORTS,
    "tokenrouter": {"none", "low", "medium", "high", "max"},
    "openai": {"low", "medium", "high"},
    "gemini": {"low", "medium", "high"},
    "groq": {"low", "medium", "high"},
    "mistral": {"low", "medium", "high"},
    "deepseek": {"low", "medium", "high"},
    "together": {"low", "medium", "high"},
    "fireworks": {"low", "medium", "high"},
}

# Some gateways publish only "reasoning: true", not the levels they accept.
# Keep verified model-specific levels here; a provider fallback must not invent
# a middle level that the model rejects.
MODEL_EFFORT_SUPPORT: dict[str, set[str]] = {
    "zenmux-ai/z-ai/glm-5.4": {"low", "high", "max"},
}

_EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_EFFORT_ALIAS = {"minimal": "low", "xhigh": "max"}


def effort_support(provider: str, model: str = "",
                   levels: set[str] | None = None) -> set[str]:
    # None means no catalog has been fetched; a fetched catalog with no match
    # is an empty set and must not be replaced by a provider-wide guess. An
    # explicit empty model set is likewise honoured (no ``or`` fallback).
    if levels is not None:
        return set(levels)
    provider_key = str(provider or "").strip().lower()
    route = f"{provider_key}/{model}".strip("/") if model else provider_key
    if route in MODEL_EFFORT_SUPPORT:
        return set(MODEL_EFFORT_SUPPORT[route])
    if provider_key in EFFORT_SUPPORT:
        return set(EFFORT_SUPPORT[provider_key])
    # Unrecognized provider and no exact model entry: invent no levels.
    return set()


def _nearest_effort(effort: str, allowed: set[str]) -> str:
    """Choose the closest supported level, preferring one at or above."""
    if not allowed:
        return ""
    if effort in allowed:
        return effort
    alias = _EFFORT_ALIAS.get(effort, effort)
    if alias in allowed:
        return alias
    if effort not in _EFFORT_ORDER:
        return "medium" if "medium" in allowed else sorted(
            allowed, key=_EFFORT_ORDER.index)[0]
    index = _EFFORT_ORDER.index(effort)
    ranked = sorted(
        (item for item in allowed if item in _EFFORT_ORDER),
        key=lambda item: (abs(_EFFORT_ORDER.index(item) - index),
                          0 if _EFFORT_ORDER.index(item) >= index else 1),
    )
    if ranked:
        return ranked[0]
    return "medium" if "medium" in allowed else sorted(allowed)[0]


def sanitize_effort(effort: str, provider: str, model: str = "",
                    levels: set[str] | None = None) -> str:
    """Clamp an effort to a level the exact model accepts."""
    if not effort:
        return ""
    allowed = effort_support(provider, model, levels)
    if not allowed:
        return ""
    return _nearest_effort(effort, allowed)


NIM_BASE = "https://integrate.api.nvidia.com/v1"

# provider -> (default base URL, env var with API key)
OPENAI_COMPATIBLE: dict[str, tuple[str, str | None]] = {
    "openai":     ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "tokenrouter": ("https://api.tokenrouter.com/v1", "TOKENROUTER_API_KEY"),
    "nim":        (NIM_BASE, "NIM_API_KEY"),
    "nvidia":     (NIM_BASE, "NIM_API_KEY"),
    "gemini":     ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "groq":       ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "mistral":    ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "deepseek":   ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "together":   ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "fireworks":  ("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY"),
    "xai":        ("https://api.x.ai/v1", "XAI_API_KEY"),
    "cerebras":   ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY"),
    "cohere":     ("https://api.cohere.ai/compatibility/v1", "COHERE_API_KEY"),
    "perplexity": ("https://api.perplexity.ai", "PERPLEXITY_API_KEY"),
    "deepinfra":  ("https://api.deepinfra.com/v1/openai", "DEEPINFRA_API_KEY"),
    "moonshot":   ("https://api.moonshot.ai/v1", "KIMI_API_KEY"),
    "moonshot-cn": ("https://api.moonshot.cn/v1", "KIMI_CN_API_KEY"),
    "zai":        ("https://api.z.ai/api/paas/v4", "GLM_API_KEY"),
    "alibaba":    ("https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                   "DASHSCOPE_API_KEY"),
    "alibaba-cn": ("https://dashscope.aliyuncs.com/compatible-mode/v1",
                   "DASHSCOPE_API_KEY"),
    "minimax":    ("https://api.minimax.io/v1", "MINIMAX_API_KEY"),
    "minimax-cn": ("https://api.minimaxi.com/v1", "MINIMAX_CN_API_KEY"),
    "siliconflow": ("https://api.siliconflow.cn/v1", "SILICONFLOW_API_KEY"),
    "hyperbolic": ("https://api.hyperbolic.xyz/v1", "HYPERBOLIC_API_KEY"),
    "nebius":     ("https://api.studio.nebius.ai/v1", "NEBIUS_API_KEY"),
    "novita":     ("https://api.novita.ai/v3/openai", "NOVITA_API_KEY"),
    "sambanova":  ("https://api.sambanova.ai/v1", "SAMBANOVA_API_KEY"),
    "scaleway":   ("https://api.scaleway.ai/v1", "SCALEWAY_API_KEY"),
    "vercel":     ("https://ai-gateway.vercel.sh/v1", "AI_GATEWAY_API_KEY"),
    "requesty":   ("https://router.requesty.ai/v1", "REQUESTY_API_KEY"),
    "opencode-go": ("https://opencode.ai/zen/go/v1", "OPENCODE_GO_API_KEY"),
    "opencode-zen": ("https://opencode.ai/zen/v1", "OPENCODE_ZEN_API_KEY"),
    "huggingface": ("https://router.huggingface.co/v1", "HF_TOKEN"),
    "stepfun":    ("https://api.stepfun.com/v1", "STEPFUN_API_KEY"),
    "gmi":        ("https://api.gmi-serving.com/v1", "GMI_API_KEY"),
    "baseten":    ("https://inference.baseten.co/v1", "BASETEN_API_KEY"),
    "chutes":     ("https://llm.chutes.ai/v1", "CHUTES_API_KEY"),
    "featherless": ("https://api.featherless.ai/v1", "FEATHERLESS_API_KEY"),
    "venice":     ("https://api.venice.ai/api/v1", "VENICE_API_KEY"),
    "qianfan":    ("https://qianfan.baidubce.com/v2", "QIANFAN_API_KEY"),
    "volcengine": ("https://ark.cn-beijing.volces.com/api/v3", "ARK_API_KEY"),
    "longcat":    ("https://api.longcat.chat/openai/v1", "LONGCAT_API_KEY"),
    "poolside":   ("https://api.poolside.ai/v1", "POOLSIDE_API_KEY"),
    "nous":       ("https://inference-api.nousresearch.com/v1", "NOUS_API_KEY"),
    "copilot":    ("https://api.githubcopilot.com", "COPILOT_TOKEN"),
    "qwen-oauth": ("https://portal.qwen.ai/v1", "QWEN_OAUTH_TOKEN"),
    "minimax-oauth": ("https://api.minimax.io/anthropic", "MINIMAX_OAUTH_TOKEN"),
    "arcee":      ("https://api.arcee.ai/api/v1", "ARCEEAI_API_KEY"),
    "actual":     ("https://api.actual.inc", "ACTUAL_API_KEY"),
    "ollama-cloud": ("https://ollama.com/v1", "OLLAMA_API_KEY"),
    "tencent-tokenhub": ("https://api.lkeap.cloud.tencent.com/v1",
                          "TOKENHUB_API_KEY"),
    "ollama":     ("http://localhost:11434/v1", None),
    "vllm":       ("http://localhost:8000/v1", None),
    "lmstudio":   ("http://localhost:1234/v1", None),
    "llamacpp":   ("http://localhost:8080/v1", None),
    "sglang":     ("http://localhost:30000/v1", None),
}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON string


class ProviderError(RuntimeError):
    def __init__(self, status: int, message: str, retry_after: float = 0.0,
                 *, adaptive_eligible: bool = False, quota_exhausted: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after
        self.adaptive_eligible = adaptive_eligible
        self.quota_exhausted = quota_exhausted

    @property
    def retryable(self) -> bool:
        # Do not retry before the provider's requested delay if it is longer
        # than this client's automatic wait budget.
        return (not self.quota_exhausted and self.retry_after <= _MAX_RETRY_DELAY
                and (self.status in {408, 409, 425, 429} or self.status >= 500))


_EMPTY_OUTPUT_LIMIT = (
    "output limit reached before any answer or tool calls; "
    "lower reasoning effort or raise MAX_TOKENS"
)


class StreamInterrupted(ProviderError):
    """An attempt ended without a response safe to commit or execute."""

    _REASONS = {
        "provider sent an error event": "provider_error_event",
        "missing completion marker": "missing_completion_marker",
        "no assistant output": "no_assistant_output",
        "only reasoning, no answer or tool calls": "reasoning_only",
        _EMPTY_OUTPUT_LIMIT: "output_limit",
        "incomplete event at EOF": "incomplete_event",
        "malformed event": "malformed_event",
        "oversized event": "oversized_event",
        "invalid tool arguments": "invalid_tool_arguments",
        "incomplete or duplicate tool call": "invalid_tool_call",
        "inconsistent tool completion marker": "inconsistent_tool_completion",
        "inconsistent content block completion": "inconsistent_tool_completion",
        "ReadTimeout": "read_timeout",
        "ReadError": "read_error",
        "RemoteProtocolError": "remote_protocol_error",
        "DecodingError": "decoding_error",
    }

    def __init__(self, detail: str, usage: dict[str, Any], status: int = 502,
                 *, provider_detail: str = "", retry_after: float = 0.0,
                 adaptive_eligible: bool = False):
        message = f"LLM stream interrupted: {detail}"
        if provider_detail:
            message += f": {provider_detail}"
        super().__init__(status, message, retry_after,
                         adaptive_eligible=adaptive_eligible)
        self.reason_code = self._REASONS.get(detail, "other")
        self.usage = LLM._flatten_usage(usage)

    @property
    def retryable(self) -> bool:
        # Repeating the same bounded request does not address output exhaustion.
        return self.reason_code != "output_limit" and super().retryable


class StreamCancelled(Exception):
    usage: dict[str, Any] | None = None


class StreamDeadlineExceeded(StreamCancelled):
    """The turn's time budget expired while a response was outstanding."""


_ERROR_BODY_LIMIT = 8192
_MAX_RETRY_DELAY = 30.0
_BEFORE_SEND = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


def _attempt_failure(exc: ProviderError | httpx.TransportError) -> str:
    if isinstance(exc, StreamInterrupted):
        return "interrupted_response"
    if isinstance(exc, ProviderError):
        return "provider_error"
    if isinstance(exc, httpx.PoolTimeout):
        return "pool_timeout"
    if not isinstance(exc, _BEFORE_SEND):
        return "unknown_transport"
    # HTTPX and httpcore wrap socket exceptions. Inspect types only, never the
    # exception text (it may contain a URL, request data or credentials).
    cause: BaseException | None = exc
    for _ in range(12):
        if isinstance(cause, socket.gaierror):
            return "dns"
        if isinstance(cause, ssl.SSLError):
            return "tls"
        if cause is None:
            break
        cause = cause.__cause__ or cause.__context__
    return "connect_timeout" if isinstance(exc, httpx.ConnectTimeout) else "connect"


def _is_adaptive_failure(exc: ProviderError | httpx.TransportError) -> bool:
    """Whether a failure may use the bounded 1214-free outage budget."""
    if isinstance(exc, ProviderError):
        return (exc.adaptive_eligible
                and exc.status in _ADAPTIVE_FAILURE_STATUSES
                and exc.retryable)
    return isinstance(exc, _BEFORE_SEND)


def retry_attempt_ceiling(config: Any) -> int:
    """Maximum total attempts for this config (not retries after the first).

    The exact TokenRouter 1214-free route gets up to six attempts only while
    LLM_MAX_RETRIES is unconfigured and only for eligible outage failures;
    every other route and every explicit setting keeps its configured base.
    """
    raw = getattr(config, "llm_max_retries", None)
    try:
        base = max(1, int(raw if raw is not None else _DEFAULT_LLM_MAX_RETRIES) or 1)
    except (TypeError, ValueError):
        base = _DEFAULT_LLM_MAX_RETRIES
    explicit = getattr(config, "llm_max_retries_explicit", None)
    if explicit is None:
        env_raw = os.getenv("LLM_MAX_RETRIES")
        explicit = bool(env_raw and env_raw.strip()) or base != _DEFAULT_LLM_MAX_RETRIES
    if explicit or base != _DEFAULT_LLM_MAX_RETRIES:
        return base
    endpoint = str(getattr(config, "base_url", "") or "").strip().rstrip("/")
    if (getattr(config, "model", "") == TOKENROUTER_OUTAGE_RECOVERY_ROUTE
            and endpoint in ("", OPENAI_COMPATIBLE["tokenrouter"][0])):
        return _OUTAGE_RECOVERY_MAX_ATTEMPTS
    return base


def _adaptive_retry_delay(attempt: int, retry_after: float = 0.0) -> float:
    schedule = _ADAPTIVE_RETRY_DELAYS[min(
        max(0, int(attempt)), len(_ADAPTIVE_RETRY_DELAYS) - 1)]
    delay = max(float(retry_after or 0.0), schedule)
    delay += random.uniform(0, 0.25 * delay)
    return min(_MAX_RETRY_DELAY, max(0.2, delay))


def _retry_after(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            seconds = when.timestamp() - time.time()
        except (ValueError, OverflowError, TypeError, OSError):
            return 0.0
    return seconds if math.isfinite(seconds) and seconds > 0 else 0.0


def _retry_after_ms(value: str) -> float:
    try:
        millis = float(value)
    except ValueError:
        return 0.0
    return millis / 1000 if math.isfinite(millis) and millis > 0 else 0.0


def _error_detail(response: httpx.Response) -> str:
    # Do not decompress potentially unbounded error bodies from untrusted
    # gateways. Previously buffered responses are already decoded by HTTPX.
    if (response.headers.get("content-encoding", "identity").lower() != "identity"
            and not response.is_stream_consumed):
        return "encoded error body omitted"
    body = bytearray()
    try:
        for chunk in response.iter_bytes():
            if len(body) + len(chunk) > _ERROR_BODY_LIMIT:
                return "error body exceeded diagnostic limit"
            body.extend(chunk)
    except (httpx.HTTPError, httpx.StreamError):
        return "error body unavailable"
    if not body:
        return "empty error body"

    try:
        detail = json.loads(body)
    except (ValueError, RecursionError):
        detail = body.decode("utf-8", errors="replace")
    if isinstance(detail, dict):
        # Keep the diagnostic, not arbitrary echoed payloads or credentials.
        detail = detail.get("error", detail)
        if isinstance(detail, dict):
            detail = " ".join(str(value) for key in ("type", "code", "message")
                              if isinstance(value := detail.get(key), (str, int)))
    if not isinstance(detail, str) or not detail.strip():
        return "no provider error message"

    try:
        request = response.request
    except RuntimeError:  # Response constructed without a request.
        request = None
    return _redact_error_text(detail, request)


# --------------------------------------------------------------------- #
# Provider error envelopes returned inside HTTP 200 responses
# --------------------------------------------------------------------- #

_GENERIC_ERROR_TYPES = {"error", "failed", "response_failed"}
_ERROR_TOKEN_GROUPS = (
    (402, "insufficient_quota", (
        "insufficient_quota", "quota_exceeded", "billing_hard_limit_reached",
        "billing_not_active")),
    (401, "authentication_error", (
        "authentication_error", "authentication_failed", "auth_error",
        "unauthorized", "unauthenticated", "invalid_api_key",
        "missing_api_key", "invalid_credentials", "account_deactivated")),
    (403, "permission_error", (
        "permission_error", "permission_denied", "forbidden", "access_denied")),
    (422, "invalid_request", ("unprocessable_entity",)),
    (413, "invalid_request", ("request_too_large",)),
    (400, "invalid_request", (
        "invalid_request_error", "invalid_request", "invalid_parameter",
        "invalid_parameter_error", "invalid_parameter_value",
        "invalid_argument", "invalid_value", "missing_required_parameter",
        "missing_parameter", "bad_request", "validation_error",
        "string_above_max_length")),
    (400, "context_overflow", (
        "context_length_exceeded", "maximum_context_length_exceeded",
        "model_context_window_exceeded")),
    (429, "rate_limit", (
        "rate_limit_error", "rate_limit_exceeded", "rate_limit", "rate_limited",
        "too_many_requests")),
    (503, "overloaded", (
        "overloaded_error", "overloaded", "api_overloaded",
        "service_unavailable")),
    (500, "server_error", (
        "server_error", "internal_server_error", "internal_error", "api_error")),
    (408, "timeout", ("request_timeout", "timeout_error")),
    (504, "timeout", ("gateway_timeout",)),
)
_ERROR_TOKEN_CATEGORIES = {
    token: (status, category)
    for status, category, tokens in _ERROR_TOKEN_GROUPS
    for token in tokens
}
_MESSAGE_OVERFLOW_TOKENS = (
    "context length", "context window", "too many tokens", "maximum context",
    "prompt is too long", "request too large", "context_length_exceeded",
)


def _error_token(value: Any) -> str:
    if isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return str(value)
    if not isinstance(value, str):
        return ""
    return (value.strip().lower().replace("-", "_")
            .replace(" ", "_").replace(".", "_"))


def _numeric_http_status(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 400 <= value <= 599 else None
    if isinstance(value, str):
        text = value.strip()
        if len(text) == 3 and text.isascii() and text.isdigit():
            number = int(text)
            if 400 <= number <= 599:
                return number
    return None


def _classify_error_token(value: Any) -> tuple[int, str] | None:
    token = _error_token(value)
    if not token:
        return None
    if token in _ERROR_TOKEN_CATEGORIES:
        return _ERROR_TOKEN_CATEGORIES[token]
    if "insufficient_quota" in token or "billing" in token:
        return 402, "insufficient_quota"
    # Only exact auth codes above can trigger a configured credential refresh.
    if ("context_length" in token or "maximum_context" in token
            or "context_window" in token):
        return 400, "context_overflow"
    if ("invalid_request" in token or "invalid_parameter" in token
            or "invalid_argument" in token or "invalid_value" in token
            or "bad_request" in token or "validation_error" in token):
        return 400, "invalid_request"
    if "rate_limit" in token or "too_many_requests" in token:
        return 429, "rate_limit"
    if "overload" in token or "service_unavailable" in token:
        return 503, "overloaded"
    if ("internal_server" in token or token in {
            "server_error", "internal_error", "api_error"}):
        return 500, "server_error"
    if "timeout" in token:
        return 408, "timeout"
    return None


def _classify_error_message(message: Any) -> tuple[int, str] | None:
    text = str(message or "").lower()
    if not text:
        return None
    if any(token in text for token in (
            "insufficient_quota", "insufficient quota",
            "exceeded your current quota", "billing")):
        return 402, "insufficient_quota"
    if any(token in text for token in _MESSAGE_OVERFLOW_TOKENS):
        return 400, "context_overflow"
    if any(token in text for token in (
            "rate limit", "rate_limit", "too many requests")):
        return 429, "rate_limit"
    if any(token in text for token in (
            "overloaded", "over capacity", "service unavailable")):
        return 503, "overloaded"
    if any(token in text for token in (
            "invalid request", "invalid_request", "invalid parameter",
            "invalid_parameter", "bad request", "validation error",
            "missing required parameter")):
        return 400, "invalid_request"
    return None


def _category_for_status(status: int) -> str:
    return {
        401: "authentication_error", 402: "insufficient_quota",
        403: "permission_error", 408: "timeout", 429: "rate_limit",
        503: "overloaded", 504: "timeout",
    }.get(status, "invalid_request" if status < 500 else "server_error")


_ERROR_USAGE_FIELDS = frozenset("""
    prompt_tokens completion_tokens input_tokens output_tokens total_tokens
    cached_tokens reasoning_tokens cache_write_tokens cache_read_input_tokens
    cache_creation_input_tokens prompt_cache_hit_tokens prompt_cache_miss_tokens
    cachedContentTokenCount cached_content_token_count promptTokenCount
    prompt_token_count candidatesTokenCount thoughtsTokenCount
    candidates_token_count thoughts_token_count cost provider_cost_usd
""".split())


def _merge_numeric_usage(target: dict[str, Any], raw: Any) -> None:
    """Keep only bounded numeric token accounting from an error envelope."""
    if not isinstance(raw, dict):
        return
    for key in _ERROR_USAGE_FIELDS:
        value = raw.get(key)
        if type(value) in (int, float) and 0 <= value <= 2**63 - 1:
            target[key] = value
    for key in ("prompt_tokens_details", "input_tokens_details",
                "completion_tokens_details", "output_tokens_details"):
        details = raw.get(key)
        if isinstance(details, dict):
            for name in ("cached_tokens", "cache_write_tokens", "reasoning_tokens"):
                value = details.get(name)
                if type(value) is int and 0 <= value <= 2**63 - 1:
                    if not isinstance(target.get(key), dict):
                        target[key] = {}
                    target[key][name] = value


def _collect_error_usage(data: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}

    def visit(mapping: Any, depth: int = 0) -> None:
        if not isinstance(mapping, dict) or depth > 3:
            return
        for key in ("usage", "usageMetadata", "usage_metadata"):
            if isinstance(mapping.get(key), dict):
                _merge_numeric_usage(result, mapping[key])
        for key in ("response", "error"):
            if isinstance(mapping.get(key), dict):
                visit(mapping[key], depth + 1)

    visit(data)
    return result


def _positive_float(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return number if math.isfinite(number) and number > 0 else 0.0


def _error_envelope(data: Any) -> dict[str, Any] | None:
    """Normalize a provider error envelope, including nested error objects.

    Only type/code/message fields, numeric status/retry hints and numeric
    usage are extracted; arbitrary payload fields are never retained.
    """
    if not isinstance(data, dict):
        return None
    response = data.get("response")
    if not isinstance(response, dict):
        response = None
    event_type = _error_token(data.get("type"))
    status_text = _error_token(data.get("status"))
    response_status = _error_token(response.get("status")) if response else ""
    response_failed = response is not None and (
        response_status in {"failed", "cancelled", "canceled"}
        or response.get("error") is not None)
    is_error = (
        data.get("error") is not None
        or event_type == "error"
        or event_type in {"response_failed", "response_cancelled",
                          "response_canceled"}
        or status_text in {"failed", "cancelled", "canceled"}
        or response_failed
    )
    if not is_error:
        return None

    sources: list[dict[str, Any]] = []

    def add_source(raw: Any, depth: int = 0) -> None:
        if raw is None or depth > 4:
            return
        if isinstance(raw, dict):
            sources.append(raw)
            if raw.get("error") is not None:
                add_source(raw.get("error"), depth + 1)
        elif isinstance(raw, str):
            sources.append({"message": raw})
        elif isinstance(raw, int) and not isinstance(raw, bool):
            sources.append({"code": raw})

    add_source(data.get("error"))
    if response is not None:
        if response.get("error") is not None:
            add_source(response.get("error"))
        sources.append(response)
    sources.append(data)

    def pick(key: str, *, skip_generic_type: bool = False) -> Any:
        fallback = None
        for source in sources:
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                text = value.strip()
                if skip_generic_type and _error_token(text) in _GENERIC_ERROR_TYPES:
                    if fallback is None:
                        fallback = text
                    continue
                return text
            if (key != "message" and isinstance(value, int)
                    and not isinstance(value, bool)):
                return value
        return fallback

    type_value = pick("type", skip_generic_type=True)
    code_value = pick("code")
    message_value = pick("message") or ""

    status_hint = None
    for source in sources:
        for key in ("status", "status_code", "http_status", "http_status_code"):
            candidate = _numeric_http_status(source.get(key))
            if candidate is not None:
                status_hint = candidate
                break
        if status_hint is not None:
            break
    retry_after = 0.0
    for source in sources:
        if source.get("retry_after_ms") is not None:
            retry_after = max(
                retry_after, _positive_float(source.get("retry_after_ms")) / 1000)
        if source.get("retry_after") is not None:
            retry_after = max(
                retry_after, _positive_float(source.get("retry_after")))

    code_info = _classify_error_token(code_value)
    type_info = _classify_error_token(type_value)
    message_info = _classify_error_message(message_value)
    numeric = (status_hint
               or _numeric_http_status(code_value)
               or _numeric_http_status(type_value))
    billing = next(
        (info for info in (code_info, type_info, message_info)
         if info and info[1] == "insufficient_quota"),
        None,
    )
    if billing is not None:
        status, category = billing
    elif numeric is not None:
        status = numeric
        category = next(
            (info[1] for info in (code_info, type_info, message_info)
             if info and info[0] == status),
            _category_for_status(status),
        )
    else:
        chosen = next(
            (info for info in (code_info, type_info, message_info) if info),
            (502, "unknown_error"),
        )
        status, category = chosen
    if (any(token in str(message_value).lower()
            for token in _MESSAGE_OVERFLOW_TOKENS)
            and category in {"invalid_request", "unknown_error", "server_error"}):
        status, category = 400, "context_overflow"
    return {
        "status": status,
        "category": category,
        "retry_after": retry_after,
        "usage": _collect_error_usage(data),
    }


def _redact_error_text(detail: str, request: httpx.Request | None) -> str:
    detail = str(detail)
    if request is not None:
        try:
            headers = request.headers
        except Exception:  # noqa: BLE001
            headers = {}
        for name in ("authorization", "proxy-authorization", "x-api-key"):
            secret = headers.get(name)
            if secret:
                detail = detail.replace(secret, "***REDACTED***")
                if name in {"authorization", "proxy-authorization"}:
                    _, _, credential = secret.partition(" ")
                    if credential:
                        detail = detail.replace(credential, "***REDACTED***")
    from .safety import scrub

    return json.dumps(scrub(detail)[:1000])[:1200]


def _envelope_detail(info: dict[str, Any]) -> str:
    status = int(info.get("status") or 502)
    category = str(info.get("category") or "unknown_error")
    allowed = {
        "authentication_error", "permission_error", "insufficient_quota",
        "invalid_request", "context_overflow", "rate_limit", "overloaded",
        "server_error", "timeout", "unknown_error",
    }
    if category not in allowed:
        category = "unknown_error"
    parts = [f"HTTP {status}", category]
    if category == "context_overflow":
        parts.append("maximum context length exceeded")
    parts.append("provider detail REDACTED")
    return json.dumps("; ".join(parts))[:1200]


def _response_retry_after(response: httpx.Response) -> float:
    return max(_retry_after(response.headers.get("retry-after", "")),
               _retry_after_ms(response.headers.get("retry-after-ms", "")))


def _error_event_exception(
    info: dict[str, Any], usage: dict[str, Any],
    retry_after: float = 0.0,
) -> StreamInterrupted:
    delay = max(float(retry_after or 0.0),
                float(info.get("retry_after") or 0.0))
    status = int(info.get("status") or 502)
    return StreamInterrupted(
        "provider sent an error event", usage,
        status,
        provider_detail=_envelope_detail(info),
        retry_after=delay,
        adaptive_eligible=info.get("category") in {"rate_limit", "overloaded"},
    )


def _retry_delay(config: Any, attempt: int, retry_after: float = 0.0) -> float:
    base = float(getattr(config, "llm_retry_base", 0.8) or 0.8)
    delay = retry_after or base * (2 ** attempt)
    return min(_MAX_RETRY_DELAY, max(0.2, delay + random.uniform(0, 0.25 * delay)))


@dataclass
class ChatResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    reasoning: str = ""
    finish_reason: str = ""
    tool_output_truncated: bool = False
    interrupted_usage: list[dict[str, Any]] = field(default_factory=list)


DeltaCallback = Callable[[str], None] | None


@dataclass
class StreamOutput:
    """An optional reset for consumers that show live, provisional output."""

    publish: Callable[[str], None]
    reset: Callable[[], None]
    cancelled: Callable[[], bool] | None = None
    activity: Callable[[str], None] | None = None
    reasoning: Callable[[str], None] | None = None
    expired: Callable[[], bool] | None = None

    def check(self) -> None:
        if self.cancelled and self.cancelled():
            raise StreamCancelled("Interrupted by user.")
        if self.expired and self.expired():
            raise StreamDeadlineExceeded("Stopped: task time budget reached.")

    def __call__(self, piece: str) -> None:
        self.publish(piece)

    def report(self, text: str) -> None:
        if self.activity:
            self.activity(text)

    def report_reasoning(self, text: str) -> None:
        if self.reasoning:
            self.reasoning(text)


class _StreamProgress:
    """Report meaningful stream activity without publishing any payload."""

    def __init__(self, report: Callable[[str], None] | None) -> None:
        self.report = report
        self.phase = ""
        self.updated = 0.0
        self.argument_chars = 0

    def update(self, phase: str, argument_chars: int = 0) -> None:
        if self.report is None:
            return
        self.argument_chars += argument_chars
        now = time.monotonic()
        if phase == self.phase and now - self.updated < 4.0:
            return
        self.phase, self.updated = phase, now
        if phase == "Receiving tool call" and self.argument_chars:
            phase += f" · {self.argument_chars:,} chars"
        self.report(phase)


def _stream_events(lines: Iterator[str], usage: dict[str, Any],
                   check: Callable[[], None], *,
                   retry_after: float = 0.0,
                   ) -> Iterator[dict[str, Any] | None]:
    """Decode SSE data, allowing multi-line JSON and one-line gateway frames."""
    pending: list[str] = []
    pending_chars = 0
    try:
        for line in lines:
            check()
            if not line:
                if pending:
                    raise StreamInterrupted("malformed event", usage)
                continue
            if not line.startswith("data:"):
                continue
            data = line[5:].lstrip()
            if not pending and not data.strip():
                continue
            if not pending and data.strip() == "[DONE]":
                yield None
                return
            pending.append(data)
            pending_chars += len(data)
            if len(pending) > 64 or pending_chars > 1_048_576:
                raise StreamInterrupted("oversized event", usage)
            try:
                chunk = json.loads("\n".join(pending))
            except json.JSONDecodeError:
                continue
            except RecursionError:
                raise StreamInterrupted("malformed event", usage) from None
            pending.clear()
            pending_chars = 0
            if not isinstance(chunk, dict):
                raise StreamInterrupted("unexpected event shape", usage)
            info = _error_envelope(chunk)
            if info is not None:
                _merge_numeric_usage(usage, info.get("usage") or {})
                raise _error_event_exception(
                    info, usage, retry_after=retry_after)
            yield chunk
    except (StreamCancelled, RequestDeadlineExceeded) as exc:
        exc.usage = LLM._flatten_usage(usage)
        raise
    except httpx.HTTPError as exc:
        raise StreamInterrupted(type(exc).__name__, usage) from None
    if pending:
        raise StreamInterrupted("incomplete event at EOF", usage)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Not a JSON value: {value}")


def _reasoning_text(payload: dict[str, Any]) -> str:
    """Reasoning field variants used by OpenAI-compatible gateways."""
    value = payload.get("reasoning_content") or payload.get("reasoning")
    if isinstance(value, str) and value:
        return value
    details = payload.get("reasoning_details")
    if isinstance(details, list):
        text = "".join(str(item.get("text") or "") for item in details
                       if isinstance(item, dict))
        if text:
            return text
    thinking = payload.get("thinking")
    return thinking if isinstance(thinking, str) else ""


def _validate_calls(calls: list[ToolCall], usage: dict[str, Any]) -> None:
    seen: set[str] = set()
    for call in calls:
        try:
            args = json.loads(call.arguments, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            raise StreamInterrupted("invalid tool arguments", usage) from None
        if not isinstance(args, dict) or not call.id or not call.name or call.id in seen:
            raise StreamInterrupted("incomplete or duplicate tool call", usage)
        seen.add(call.id)


class LLM:
    def __init__(self, config: Config) -> None:
        self.config = config
        raw = config.model
        if "/" in raw:
            self.provider, self.model_name = raw.split("/", 1)
        else:
            self.provider, self.model_name = "openai", raw
        self.base_url = (config.base_url or OPENAI_COMPATIBLE.get(
            self.provider, ("", None)
        )[0]).rstrip("/")
        env_name = OPENAI_COMPATIBLE.get(self.provider, ("", None))[1]
        self.auth = AuthStore()
        self.api_key = (config.api_key or self.auth.get(self.provider)
                        or (os.getenv(env_name) if env_name else None))
        # A custom endpoint can be addressed as `<name>/<model>`.
        from .providers import ProviderCatalog

        self.api_mode = ("anthropic" if self.provider in ANTHROPIC_COMPATIBLE
                         else "openai")
        if self.api_mode == "anthropic" and not self.base_url:
            self.base_url = "https://api.anthropic.com/v1"
        custom = ProviderCatalog(config).endpoints.get(self.provider)
        if custom is not None:
            self.base_url = custom.base_url
            self.api_key = custom.key() or self.api_key
            if custom.kind == "anthropic":
                self.api_mode = "anthropic"
        official_base = OPENAI_COMPATIBLE.get(self.provider, ("", None))[0].rstrip("/")
        if self.api_mode == "anthropic" and self.provider in ANTHROPIC_COMPATIBLE:
            official_base = self.base_url if not config.base_url and not custom else official_base
        # A custom base URL is a separate trust domain. Never silently send the
        # official provider's environment key to it.
        self.is_custom_endpoint = bool(
            custom is not None
            or (config.base_url and self.base_url != official_base)
        )
        self.cache_capability = capability_for(
            self.provider, self.model_name, self.base_url,
            self.is_custom_endpoint,
            requested_transport=getattr(config, "llm_transport", "auto"))
        if custom is not None and custom.kind == "anthropic":
            self.api_mode = "anthropic"
            if self.cache_capability.transport != "anthropic":
                self.cache_capability = capability_for(
                    self.provider, self.model_name, self.base_url,
                    self.is_custom_endpoint, requested_transport="anthropic")
        elif self.cache_capability.transport == "anthropic":
            self.api_mode = "anthropic"
        elif self.cache_capability.transport == "responses":
            self.api_mode = "responses"
        else:
            self.api_mode = "openai"
        if self.provider == "anthropic" and not self.is_custom_endpoint and not self.api_key:
            self.api_key = os.getenv("ANTHROPIC_API_KEY")
        from .efforts import levels_for

        self.effort_levels = levels_for(config, self.provider, self.model_name)
        self.usage_model = f"{self.provider}/{self.model_name}"
        if custom is not None or (config.base_url and self.base_url != official_base):
            host = urlsplit(self.base_url).hostname or "endpoint"
            identity = hashlib.sha256(self.base_url.encode()).hexdigest()[:8]
            self.usage_model = f"custom@{host}~{identity}/{self.usage_model}"
        waits = config.model_timeouts()
        self._model_timeout = httpx.Timeout(
            180.0, connect=waits["connect"] or None, read=waits["read"] or None)
        self._header_timeout = waits["header"] or None
        transport = DeadlineTransport(waits["request"]) if waits["request"] else None
        self.client = httpx.Client(timeout=self._model_timeout,
                                    follow_redirects=False, transport=transport,
                                    event_hooks=({"request": [self._profile_request]}
                                                 if getattr(config, "trace_request_cache", False)
                                                 else None))
        self.retries = 0
        self.last_retries = 0
        self.last_interrupted_usage: list[dict[str, Any]] = []
        self.last_attempt_diagnostics: list[dict[str, int | float | str | None]] = []
        self._cache_observer = None
        self._retry_output_budget: int | None = None
        self._output_ceiling: int | None = None
        self._effort_override: str | None = None
        self._continuations: dict[tuple[Any, ...], ContinuationRecord] = {}
        self._auxiliary_depth = 0
        self.last_request_profile: dict[str, Any] | None = None
        self._responses_payload_meta: dict[str, Any] | None = None
        self.last_cache_diagnostics: dict[str, Any] | None = None
        self._frozen_response_tools: list[dict[str, Any]] | None = None
        self._responses_state: dict[str, Any] | None = None
        self._profile_previous_body: bytes | None = None
        self._last_response_id: str | None = None
        _clients.append(self.client)

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        self._responses_state = None
        self._last_response_id = None
        self._profile_previous_body = None
        self._continuation_binding = None
        self._resumed_loop = (None, None)
        records = getattr(self, "_continuations", None)
        if isinstance(records, dict):
            records.clear()
        try:
            self.client.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            pass
        try:
            _clients.remove(self.client)
        except ValueError:
            pass

    def ask(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_delta: DeltaCallback = None,
    ) -> ChatResponse:
        if self.api_mode == "anthropic":
            return self._anthropic(messages, tools or [], on_delta)
        if self.api_mode == "responses":
            return self._responses(messages, tools or [], on_delta)
        response = self._openai_compatible(messages, tools or [], on_delta)
        if self.usage_model.startswith("openrouter/") and "cost" in response.usage:
            response.usage["provider_cost_usd"] = response.usage["cost"]
        return response

    @contextmanager
    def auxiliary_budget(self, *, ceiling: int | None = None) -> Iterator[None]:
        """Bound an auxiliary request without changing the task's configuration."""
        old_ceiling = getattr(self, "_output_ceiling", None)
        old_effort = getattr(self, "_effort_override", None)
        self._auxiliary_depth = getattr(self, "_auxiliary_depth", 0) + 1
        self._output_ceiling = ceiling
        if (getattr(self, "usage_model", "") == f"tokenrouter/{TOKENROUTER_CACHE_TESTED_MODEL}"
                and self.uses_tested_tokenrouter_cache_route()):
            levels = effort_support(self.provider, self.model_name, self.effort_levels)
            # The live route rejects "none" even when the catalog advertises it.
            self._effort_override = "low" if "low" in levels else old_effort
        try:
            yield
        finally:
            self._output_ceiling = old_ceiling
            self._effort_override = old_effort
            self._auxiliary_depth = max(0, getattr(self, "_auxiliary_depth", 1) - 1)

    def uses_tested_tokenrouter_cache_route(self) -> bool:
        return (self.api_mode in {"openai", "responses"}
                and self.usage_model == f"tokenrouter/{TOKENROUTER_CACHE_TESTED_MODEL}"
                and self.base_url == OPENAI_COMPATIBLE["tokenrouter"][0])

    def _official_messages(self) -> bool:
        return (self.provider == "anthropic" and not self.is_custom_endpoint
                and self.base_url == "https://api.anthropic.com/v1")

    def retain_final_tools(self) -> bool:
        """Tool disabling is a separate capability from implicit prefix caching."""
        mode = self.config.final_tool_cache
        if not self.config.prompt_cache or mode == "never":
            return False
        if mode == "always":
            return self.api_mode in {"openai", "responses"} or self._official_messages()
        if self.config.tool_catalog_mode != "deferred" or self.config.fallback_models:
            return False
        if self.api_mode == "responses":
            return bool(getattr(
                getattr(self, "cache_capability", None), "tool_choice_none", False))
        if self.uses_tested_tokenrouter_cache_route():
            return self.config.tokenrouter_final_tool_cache
        return (self._official_messages()
                or (not self.is_custom_endpoint and self.api_mode == "openai"
                    and self.provider in {"openai", "deepseek"}
                    and self.base_url == OPENAI_COMPATIBLE[self.provider][0]))

    def ask_final(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
        on_delta: DeltaCallback = None, *, retain_tools: bool = False,
    ) -> ChatResponse:
        """Stable tool prefix with tool selection explicitly off."""
        retain = retain_tools or self.retain_final_tools()
        if retain and self._official_messages():
            return self._anthropic(messages, tools, on_delta, disable_tools=True)
        if self.api_mode == "responses":
            if retain and bool(getattr(
                    getattr(self, "cache_capability", None),
                    "tool_choice_none", False)):
                return self._responses(
                    messages, tools, on_delta, tool_choice="none")
            return self._responses(messages, [], on_delta)
        if retain and self.api_mode == "openai":
            response = self._openai_compatible(messages, tools, on_delta, tool_choice="none")
            if self.usage_model.startswith("openrouter/") and "cost" in response.usage:
                response.usage["provider_cost_usd"] = response.usage["cost"]
            return response
        return self.ask(messages, [], on_delta)

    def bind_graph_tool_schema(self, tools: list[dict[str, Any]]) -> None:
        """Bind the graph's active tool schema to this Responses client.

        Direct ``ask`` calls keep the first frozen tool list for prefix
        stability. The graph owns the schema across turns: a changed non-empty
        schema replaces the frozen tools and drops any previous-response chain
        that referenced the old tools. Empty requests (final/direct tool-free
        turns) and unchanged schemas preserve both tools and continuation.
        """
        if getattr(self, "api_mode", "") != "responses":
            return
        candidate = responses_adapter.freeze_responses_tools(tools)
        if not candidate:
            return
        tools_json = responses_adapter.canonical_json(candidate)
        stored = getattr(self, "_frozen_response_tools", None)
        if isinstance(stored, list) and stored and (
                responses_adapter.canonical_json(stored) == tools_json):
            return
        self._frozen_response_tools = copy.deepcopy(candidate)
        self._responses_state = None
        self._responses_payload_meta = None
        self._last_response_id = None

    def _run_attempts(self, send, on_delta: DeltaCallback) -> ChatResponse:
        raw_attempts = getattr(self.config, "llm_max_retries", 3)
        base_attempts = max(1, int(raw_attempts if raw_attempts is not None else 3) or 1)
        attempts = max(base_attempts, retry_attempt_ceiling(self.config))
        adaptive_ok = attempts > base_attempts
        adaptive_slept = 0.0
        self.last_retries = 0
        self.last_interrupted_usage = []
        self.last_attempt_diagnostics = []
        self.last_request_profile = None
        observe_attempts = getattr(self.config, "trace_request_cache", False)
        out = on_delta
        control = on_delta if isinstance(on_delta, StreamOutput) else None
        check = control.check if control else (lambda: None)
        visible = False

        def publish(piece: str) -> None:
            nonlocal visible
            if out and piece:
                visible = True
                out(piece)

        def report_reasoning(piece: str) -> None:
            if control is not None:
                control.report_reasoning(piece)

        def note(index: int, start: float, kind: str, status: int | None = None,
                 stream_reason: str | None = None) -> None:
            if observe_attempts:
                self.last_attempt_diagnostics.append({
                    "attempt": index + 1, "kind": kind, "status": status,
                    "seconds": round(time.monotonic() - start, 4),
                    "stream_reason": stream_reason,
                })

        for attempt in range(attempts):
            check()
            started = time.monotonic() if observe_attempts else 0.0
            try:
                result = send(publish if on_delta else None, check,
                              report_reasoning if control else None)
                try:
                    check()
                except StreamCancelled as exc:
                    exc.usage = result.usage
                    raise
                result.interrupted_usage = self.last_interrupted_usage
                note(attempt, started, "completed")
                return result
            except RequestDeadlineExceeded as exc:
                self.last_interrupted_usage.append(exc.usage or {})
                note(attempt, started, "request_deadline")
                raise
            except StreamCancelled as exc:
                if exc.usage is not None:
                    self.last_interrupted_usage.append(exc.usage)
                note(attempt, started, "deadline" if isinstance(exc, StreamDeadlineExceeded)
                     else "cancelled")
                raise
            except (ProviderError, httpx.TransportError) as exc:
                if isinstance(exc, StreamInterrupted):
                    self.last_interrupted_usage.append(exc.usage)
                elif isinstance(exc, httpx.TransportError) and not isinstance(exc, _BEFORE_SEND):
                    # The request may have reached the provider (e.g. timed
                    # out waiting for headers). A later success does not make
                    # the earlier attempt's usage known.
                    self.last_interrupted_usage.append({})
                if observe_attempts:
                    note(attempt, started, _attempt_failure(exc),
                         exc.status if isinstance(exc, ProviderError) else None,
                         exc.reason_code if isinstance(exc, StreamInterrupted) else None)
                # A blocked read can return an error after Escape was pressed.
                # Keep any observed usage, but do not report failure or retry.
                check()
                # The entire failure sequence must consist of eligible outages.
                adaptive_ok = adaptive_ok and _is_adaptive_failure(exc)
                limit = attempts if adaptive_ok else base_attempts
                if (attempt >= limit - 1
                        or isinstance(exc, ProviderError) and not exc.retryable):
                    raise
                if adaptive_ok:
                    delay = _adaptive_retry_delay(
                        attempt, getattr(exc, "retry_after", 0.0))
                    # Never truncate a provider's minimum wait to fit our budget.
                    if delay > _ADAPTIVE_RETRY_SLEEP_BUDGET - adaptive_slept:
                        raise
                else:
                    delay = _retry_delay(
                        self.config, attempt, getattr(exc, "retry_after", 0.0))
                if control:
                    # Reset provisional text and reasoning for every rejected
                    # attempt, even when only reasoning was visible.
                    control.reset()
                    visible = False
                elif visible:
                    # Plain callbacks cannot retract text. Never append a
                    # different attempt to an already displayed prefix.
                    out = None
                    visible = False
                if control:
                    control.report(f"Retrying model request ({attempt + 2}/{limit})")
                if control and (control.cancelled or control.expired):
                    until = time.monotonic() + delay
                    while (remaining := until - time.monotonic()) > 0:
                        check()
                        time.sleep(min(0.1, remaining))
                else:
                    time.sleep(delay)
                if adaptive_ok:
                    adaptive_slept += delay
                check()
                self.retries += 1
                self.last_retries += 1
        raise AssertionError("retry loop exhausted")

    def _profile_request(self, request: httpx.Request) -> None:
        # Run at the last local point before transmission. Retry payloads for
        # this call are identical and should not replace the first comparison.
        if request.method != "POST" or self.last_request_profile is not None:
            return
        if getattr(self, "api_mode", None) == "responses":
            try:
                current = bytes(request.content or b"")
                profile = cache_profiler.profile_bodies(
                    getattr(self, "_profile_previous_body", None), current,
                    api_mode="responses", current_usage=None)
                self._profile_previous_body = (
                    current if len(current) <= 8 * 1024 * 1024 else None)
                self.last_request_profile = profile
            except (ValueError, TypeError, AttributeError, RecursionError, OSError):
                logger.debug("Request cache profile unavailable")
            return
        from .request_cache import RequestCacheObserver

        try:
            if self._cache_observer is None:
                self._cache_observer = RequestCacheObserver()
            self.last_request_profile = self._cache_observer.observe(request.content, self.api_mode)
        except (ValueError, TypeError, AttributeError, RecursionError, OSError):
            logger.debug("Request cache profile unavailable")

    def list_models(self) -> list[str]:
        if not self.base_url:
            return []
        key = self.api_key or ""
        if self.api_mode == "anthropic":
            self.base_url = (self.base_url
                             or "https://api.anthropic.com/v1")
            headers = {"anthropic-version": "2023-06-01"}
            if key:
                headers["x-api-key"] = key
        else:
            headers = {"Authorization": f"Bearer {key}"} if key else {}
        response = self.client.get(
            f"{self.base_url}/models", headers=headers,
        )
        self._raise_for_status(response)
        return [m["id"] for m in response.json().get("data", [])]

    # ------------------------------------------------------------------ #
    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json",
                   **PROVIDER_HEADERS.get(self.provider, {})}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://localhost"
            headers["X-Title"] = "my_agent"
        return headers

    @staticmethod
    def _flatten_usage(usage: dict[str, Any]) -> dict[str, Any]:
        """Surface nested token details so the ledger can account for them."""
        flat = dict(usage or {})
        for source, target in (("prompt_tokens_details", "cached_tokens"),
                                ("input_tokens_details", "cached_tokens"),
                                ("completion_tokens_details", "reasoning_tokens"),
                                ("output_tokens_details", "reasoning_tokens")):
            details = flat.pop(source, None)
            if (isinstance(details, dict) and details.get(target) is not None
                    and flat.get(target) is None):
                flat[target] = details[target]
            if (source == "prompt_tokens_details" and isinstance(details, dict)
                    and details.get("cache_write_tokens") is not None):
                flat.setdefault("cache_write_tokens", details["cache_write_tokens"])
        def count(key: str) -> int | None:
            try:
                return int(flat[key])
            except (KeyError, TypeError, ValueError, OverflowError):
                return None

        cached = count("cache_read_input_tokens")
        created = count("cache_creation_input_tokens")
        if "prompt_tokens" not in flat and (value := count("input_tokens")) is not None:
            flat["prompt_tokens"] = value + (cached or 0) + (created or 0)
        if "completion_tokens" not in flat and (value := count("output_tokens")) is not None:
            flat["completion_tokens"] = value
        for source in ("prompt_cache_hit_tokens", "cachedContentTokenCount",
                       "cached_content_token_count"):
            if flat.get("cached_tokens") is None and (value := count(source)) is not None:
                flat["cached_tokens"] = value
        if "prompt_tokens" not in flat:
            hits, misses = count("prompt_cache_hit_tokens"), count("prompt_cache_miss_tokens")
            if hits is not None and misses is not None:
                flat["prompt_tokens"] = hits + misses
            else:
                for key in ("promptTokenCount", "prompt_token_count"):
                    if (value := count(key)) is not None:
                        flat["prompt_tokens"] = value
                        break
        if "completion_tokens" not in flat:
            for candidates, thoughts in (("candidatesTokenCount", "thoughtsTokenCount"),
                                         ("candidates_token_count", "thoughts_token_count")):
                if (value := count(candidates)) is not None:
                    reasoning = flat.get(thoughts)
                    flat["completion_tokens"] = value
                    if type(reasoning) is int and reasoning >= 0:
                        flat["completion_tokens"] += reasoning
                        flat.setdefault("reasoning_tokens", reasoning)
                    break
        for source, target in (("cache_read_input_tokens", "cached_tokens"),
                               ("cache_creation_input_tokens", "cache_write_tokens")):
            if source in flat and target not in flat:
                flat[target] = flat.pop(source)
        return flat

    @contextmanager
    def retry_output_budget(self, limit: int) -> Iterator[None]:
        """Increase the budget for one request without changing user settings."""
        previous = self._retry_output_budget
        self._retry_output_budget = limit
        try:
            yield
        finally:
            self._retry_output_budget = previous

    def _hard_output_cap(self) -> int | None:
        """Provider-documented ceiling for models with a known hard limit."""
        if (self.api_mode == "openai"
                and self.base_url == "https://zenmux.ai/api/v1"
                and self.model_name == "z-ai/glm-5.4"):
            return 128_000
        if (self.api_mode == "openai"
                and self.provider in {"nim", "nvidia"}
                and self.model_name == "nvidia/nemotron-3-ultra-550b-a55b"):
            return 32_768
        return None

    def output_budget(self) -> int:
        if self.config.max_tokens is not None:
            budget = max(1, self.config.max_tokens)
        elif cap := self._hard_output_cap():
            budget = cap
        else:
            budget = DEFAULT_MAX_TOKENS
        if self._retry_output_budget is not None:
            budget = max(budget, self._retry_output_budget)
        if (ceiling := getattr(self, "_output_ceiling", None)) is not None:
            budget = min(budget, ceiling)
        cap = self._hard_output_cap()
        return min(budget, cap) if cap is not None else budget

    # -- reasoning-effort contract ------------------------------------- #
    # reasoning_effort_auto=True + reasoning_effort_adaptive=False is
    # provider-controlled: no explicit effort control on any transport.
    # adaptive=True + auto=True sends the level selected in
    # reasoning_effort; auto=False is manual.  A Config without the new
    # adaptive attribute (legacy) keeps the historical provider exemptions
    # for auto, while an explicit manual (auto=False) level always applies.
    def _provider_controlled_effort(self) -> bool:
        adaptive = getattr(self.config, "reasoning_effort_adaptive", None)
        return bool(getattr(self.config, "reasoning_effort_auto", True)) \
            and adaptive is False

    def _requested_effort(self) -> str:
        override = getattr(self, "_effort_override", None)
        if override:
            return "" if self._provider_controlled_effort() else str(override)
        raw = str(getattr(self.config, "reasoning_effort", "") or "")
        if not raw or raw.strip().lower() in {"auto", "adaptive"}:
            # Pseudo-levels carry no selected level at this layer; the graph
            # classifier (adaptive mode) writes a real level before asking.
            return ""
        auto = bool(getattr(self.config, "reasoning_effort_auto", True))
        adaptive = getattr(self.config, "reasoning_effort_adaptive", None)
        if auto and adaptive is False:
            return ""
        if auto and adaptive is None and getattr(self, "api_mode", "openai") != "anthropic" \
                and self.provider not in {
                    "nim", "nvidia", "tokenrouter", "openrouter", "vercel"}:
            return ""
        return raw

    def _nim_bundle(self) -> str:
        if self.provider in {"nim", "nvidia"}:
            if self.model_name == NIM_LIGHTNING:
                return "lightning"
            if self.model_name == NIM_ULTRA:
                return "ultra"
        return ""

    def _effective_effort(self) -> str:
        requested = self._requested_effort()
        if not requested:
            return ""
        levels = getattr(self, "effort_levels", None)
        explicit_empty = levels is not None and not levels
        # Documented on/off encodings supersede the effort scale for these
        # routes: DeepSeek thinking disabled, NIM Lightning/Ultra thinking
        # off.  An explicit empty catalog set still means unsupported.
        if (requested.strip().lower() == "none" and not explicit_empty
                and getattr(self, "api_mode", "openai") == "openai"
                and (self.provider == "deepseek" or self._nim_bundle())):
            return "none"
        return sanitize_effort(requested, self.provider, self.model_name, levels)

    # -- provider reasoning continuation -------------------------------- #
    def _session_binding(self, session) -> tuple:
        return (session.path, session.id, session._history_epoch, self._continuation_scope(),
                self.api_key, self.config.persist_continuations)

    def restore_continuations(self, session) -> None:
        """Bind to this chat before sending history, including after a tab or model switch."""
        if (getattr(self, "api_mode", None) != "anthropic"
                and getattr(self, "provider", None) not in {"deepseek", "openrouter", "gemini", "google"}):
            return
        binding = self._session_binding(session)
        changed = getattr(self, "_continuation_binding", None) != binding
        if changed:
            self._resumed_loop = (None, None)
        # Agent.run gives a resumed request a new turn ID. If the prior
        # transcript stops inside a tool loop, its signed tool calls still
        # need their original blocks when the results are delivered.
        if session.messages and session.messages[-1].get("role") == "user":
            current = self._turn_id_of(session.messages[-1])
            history = reversed(session.messages)
            next(history)
            previous = next((m for m in history if m.get("role") != "tool"), {})
            pending = previous.get("role") == "assistant" and previous.get("tool_calls")
            self._resumed_loop = (current, self._turn_id_of(previous) if pending else None)
        if not changed:
            return
        self._continuation_binding = binding
        records = self._continuation_records()
        records.clear()
        if not self.api_key or not self.config.persist_continuations:
            return
        from . import continuation_store
        scope = self._continuation_scope()
        try:
            for item in continuation_store.load(session, scope, self.api_key):
                records[(scope, item.kind, item.turn_id, item.fingerprint)] = item
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            logger.debug("Continuation data unavailable; using transcript only")

    def save_continuations(self, session) -> None:
        records = self._continuation_records()
        if (not records or not self.config.persist_continuations or not self.api_key
                or not session.messages
                or getattr(self, "_continuation_binding", None) != self._session_binding(session)):
            return
        message = session.messages[-1]
        turn = self._turn_id_of(message)
        if not turn or message.get("role") != "assistant":
            return
        record = next(reversed(records.values()))
        if (record.turn_id != turn or record.scope != self._continuation_scope()
                or record.fingerprint != assistant_fingerprint(
                    message.get("content"), message.get("tool_calls"))):
            return
        from . import continuation_store
        try:
            continuation_store.save(session, record, self.api_key)
        except (OSError, ValueError, TypeError, RecursionError):
            logger.debug("Could not save continuation; keeping it in memory")

    def _continuation_scope(self) -> tuple[str, str, str, str]:
        return (str(getattr(self, "provider", "") or ""),
                str(getattr(self, "model_name", "") or ""),
                str(getattr(self, "base_url", "") or ""),
                str(getattr(self, "api_mode", "") or ""))

    def _continuation_records(self) -> dict[tuple[Any, ...], ContinuationRecord]:
        records = getattr(self, "_continuations", None)
        if not isinstance(records, dict):
            records = {}
            self._continuations = records
        return records

    @staticmethod
    def _turn_id_of(message: Any) -> str | None:
        if isinstance(message, dict):
            value = message.get("ui_turn")
            if isinstance(value, str) and value:
                return value
        return None

    @classmethod
    def _last_turn_id(cls, messages: Iterable[Any]) -> str | None:
        turn = None
        for message in messages or []:
            if (value := cls._turn_id_of(message)) is not None:
                turn = value
        return turn

    def _prune_continuations(self, messages: list[dict[str, Any]]) -> None:
        current = self._last_turn_id(messages)
        if current is None:
            return
        records = self._continuation_records()
        resumed, previous = getattr(self, "_resumed_loop", (None, None))
        for key, record in list(records.items()):
            # DeepSeek records live for the chat (identity-matched, capped);
            # every other provider is scoped to its originating turn.
            if (record.kind != "deepseek" and record.turn_id is not None
                    and record.turn_id != current
                    and not (resumed == current and previous == record.turn_id)):
                del records[key]

    def _find_continuation(self, kind: str, fingerprint: str,
                           effective_turn: str | None) -> ContinuationRecord | None:
        key = (self._continuation_scope(), kind, effective_turn, fingerprint)
        return self._continuation_records().get(key)

    def _capture_continuation(self, messages: list[dict[str, Any]],
                              tools_present: bool, result: ChatResponse) -> None:
        data = getattr(result, "_continuation", None)
        if data is not None:
            try:
                delattr(result, "_continuation")
            except AttributeError:
                pass
        if getattr(result, "tool_output_truncated", False):
            return
        if getattr(self, "_auxiliary_depth", 0):
            return
        records = self._continuation_records()
        turn = self._last_turn_id(messages)
        # Lifecycle: non-DeepSeek records are pruned when a request arrives
        # for a new turn (_prune_continuations), DeepSeek records are
        # identity-matched for the life of this client, both are capped in
        # _store below and cleared by close().  A tool-free answer inside a
        # turn does not clear records: the graph may still ask again in the
        # same turn with the tool-use history attached.
        if not isinstance(data, dict) or data is None:
            return
        scope = self._continuation_scope()
        fingerprint = assistant_fingerprint(result.content, result.tool_calls)
        created: list[ContinuationRecord] = []
        ids = tuple(c.id for c in result.tool_calls)
        if getattr(self, "api_mode", "") == "anthropic":
            blocks = data.get("anthropic_blocks")
            if result.tool_calls and isinstance(blocks, list) and blocks:
                created.append(ContinuationRecord(
                    "anthropic", scope, turn, fingerprint,
                    anthropic_blocks=copy.deepcopy(blocks), tool_call_ids=ids))
        elif getattr(self, "api_mode", "") == "openai":
            if self.provider == "deepseek":
                content = data.get("reasoning_content")
                if isinstance(content, str) and content:
                    created.append(ContinuationRecord(
                        "deepseek", scope, turn, fingerprint,
                        reasoning_content=content, tool_call_ids=ids))
            if self.provider == "openrouter" and result.tool_calls:
                details = data.get("reasoning_details")
                if isinstance(details, list) and details:
                    created.append(ContinuationRecord(
                        "openrouter", scope, turn, fingerprint,
                        reasoning_details=copy.deepcopy(details), tool_call_ids=ids))
            if self.provider in {"gemini", "google"} and result.tool_calls:
                signatures = data.get("thought_signatures")
                if isinstance(signatures, dict) and signatures:
                    created.append(ContinuationRecord(
                        "gemini", scope, turn, fingerprint,
                        thought_signatures=copy.deepcopy(signatures), tool_call_ids=ids))
        for record in created:
            key = (record.scope, record.kind, record.turn_id, record.fingerprint)
            records.pop(key, None)
            records[key] = record
            while len(records) > 256:
                records.pop(next(iter(records)))

    def _outgoing_openai_messages(
        self, messages: list[dict[str, Any]], *, tools_present: bool,
    ) -> list[dict[str, Any]]:
        self._prune_continuations(messages)
        out: list[dict[str, Any]] = []
        running_turn: str | None = None
        for message in messages:
            if (value := self._turn_id_of(message)) is not None:
                running_turn = value
            # Harness-only annotations and any pre-existing opaque reasoning
            # fields must never reach a provider from persisted history;
            # only LLM-local records captured above are re-attached below.
            clean = {key: value for key, value in message.items()
                     if key not in {"ui_turn", "pinned", "reasoning",
                                    "reasoning_details", "reasoning_content"}}
            calls = clean.get("tool_calls")
            if isinstance(calls, list):
                copied = []
                for call in calls:
                    if isinstance(call, dict):
                        item = copy.deepcopy(call)
                        strip_thought_signature(item)
                        copied.append(item)
                    else:
                        copied.append(call)
                clean["tool_calls"] = copied
            if clean.get("role") == "assistant" and getattr(self, "api_mode", "") == "openai":
                fingerprint = assistant_fingerprint(
                    clean.get("content"), clean.get("tool_calls") or [])
                if self.provider == "deepseek":
                    if tools_present:
                        record = self._find_continuation("deepseek", fingerprint, running_turn)
                        if record is not None and record.reasoning_content:
                            clean["reasoning_content"] = record.reasoning_content
                elif self.provider == "openrouter":
                    record = self._find_continuation("openrouter", fingerprint, running_turn)
                    if record is not None and record.reasoning_details:
                        clean["reasoning_details"] = copy.deepcopy(record.reasoning_details)
                elif self.provider in {"gemini", "google"}:
                    record = self._find_continuation("gemini", fingerprint, running_turn)
                    if record is not None:
                        for call in clean.get("tool_calls") or []:
                            if isinstance(call, dict):
                                signature = record.thought_signatures.get(str(call.get("id") or ""))
                                if signature:
                                    apply_thought_signature(call, signature)
            out.append(clean)
        return out

    def _payload(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], stream: bool,
        *, tool_choice: str = "auto",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": self._outgoing_openai_messages(
                messages, tools_present=bool(tools)),
            "temperature": self.config.temperature,
            "max_tokens": self.output_budget(),
        }
        effort = self._effective_effort()
        if effort:
            bundle = self._nim_bundle()
            if bundle == "lightning":
                # NIM 2.0.10 Lightning: chat-template thinking controls,
                # not a native reasoning_effort scale.
                if effort == "none":
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                else:
                    kwargs: dict[str, Any] = {"enable_thinking": True}
                    cap = {"low": 512, "minimal": 512, "medium": 2048}.get(effort)
                    if cap is not None:
                        budget = min(cap, self.output_budget() // 2)
                        if budget > 0:
                            kwargs["thinking_token_budget"] = budget
                    payload["chat_template_kwargs"] = kwargs
            elif bundle == "ultra" and effort == "none":
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            elif effort == "none" and self.provider == "deepseek":
                payload["thinking"] = {"type": "disabled"}
            elif self.provider == "openrouter":
                # OpenRouter's nested control only; never duplicate it as a
                # top-level reasoning_effort key.
                payload["reasoning"] = {"effort": effort}
            else:
                payload["reasoning_effort"] = effort
                if self.provider == "vercel":
                    payload["reasoning"] = {"effort": effort}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        key = str(getattr(self.config, "prompt_cache_key", "") or "").strip()
        if key and self.config.prompt_cache:
            payload["prompt_cache_key"] = key[:128]
        if stream:
            payload["stream"] = True
            if self.provider in {"nim", "nvidia", "openai", "tokenrouter"} or (
                    self.provider == "deepseek" and not self.is_custom_endpoint):
                payload["stream_options"] = {"include_usage": True}
        return payload

    def _openai_compatible(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_delta: DeltaCallback,
        *, tool_choice: str = "auto",
    ) -> ChatResponse:
        if not self.base_url:
            raise ValueError(
                f"Unknown provider '{self.provider}'. Set LLM_BASE_URL to an "
                "OpenAI-compatible endpoint."
            )
        url = f"{self.base_url}/chat/completions"

        def send(publish: DeltaCallback, check: Callable[[], None],
                 reasoning: Callable[[str], None] | None = None) -> ChatResponse:
            if publish and self.config.stream:
                with self._model_stream(
                    url, self._headers(),
                    self._payload(messages, tools, True, tool_choice=tool_choice)
                ) as response:
                    self._raise_for_status(response)
                    activity = on_delta.report if isinstance(on_delta, StreamOutput) else None
                    return self._parse_sse(response.iter_lines(), publish, check, activity,
                                           reasoning,
                                           retry_after=_response_retry_after(response))
            response = self._model_json(
                url, self._headers(),
                self._payload(messages, tools, False, tool_choice=tool_choice))
            self._raise_for_status(response)
            try:
                data = response.json()
                info = _error_envelope(data)
                if info is not None:
                    raise _error_event_exception(
                        info, info.get("usage") or {},
                        retry_after=_response_retry_after(response))
                choices = data.get("choices")
                if (not isinstance(choices, list) or not choices
                        or not isinstance(choices[0], dict)):
                    raise ValueError("missing choices")
                message = choices[0].get("message")
                if not isinstance(message, dict):
                    raise ValueError("missing message")
                content = message.get("content") or ""
                if not isinstance(content, str):
                    raise ValueError("invalid content")
                raw_calls = message.get("tool_calls") or []
                if not isinstance(raw_calls, list):
                    raise ValueError("invalid tool calls")
                calls = [
                    ToolCall(
                        id=c["id"],
                        name=c["function"]["name"],
                        arguments=c["function"].get("arguments") or "{}",
                    )
                    for c in raw_calls
                    if isinstance(c, dict)
                ]
                if len(calls) != len(raw_calls):
                    raise ValueError("invalid tool call")
                usage = self._flatten_usage(data.get("usage") or data.get("usageMetadata")
                                            or data.get("usage_metadata") or {})
                finish = str(choices[0].get("finish_reason") or "")
                if finish == "max_tokens":
                    finish = "length"
                _validate_calls(calls, usage)
                if finish in {"tool_calls", "function_call"} and not calls:
                    raise ValueError("tool completion without tool calls")
                if not content.strip() and not calls:
                    raise ProviderError(
                        502, "provider returned no assistant output")
                result = ChatResponse(
                    content=content,
                    tool_calls=calls,
                    usage=usage,
                    model=data.get("model") or self.config.model,
                    reasoning=_reasoning_text(message),
                    finish_reason=finish,
                )
                details = message.get("reasoning_details")
                signatures: dict[str, dict[str, Any]] = {}
                for raw in raw_calls:
                    if isinstance(raw, dict):
                        found = extract_thought_signature(raw)
                        if found and isinstance(raw.get("id"), str):
                            signatures[raw["id"]] = found
                rc = message.get("reasoning_content")
                result._continuation = {  # type: ignore[attr-defined]
                    "reasoning_details": copy.deepcopy(details)
                    if isinstance(details, list) else None,
                    "reasoning_content": rc if isinstance(rc, str) else "",
                    "thought_signatures": signatures,
                }
                return result
            except ProviderError:
                raise
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                raise ProviderError(
                    502, f"malformed provider response: {type(exc).__name__}") from None

        result = self._run_attempts(send, on_delta)
        self._capture_continuation(messages, bool(tools), result)
        return result

    def _responses_payload(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
        *, tool_choice: str = "auto", prewarm: bool = False,
    ) -> dict[str, Any]:
        cap = getattr(self, "cache_capability", None)
        if cap is None:
            cap = capability_for(
                getattr(self, "provider", "openai"),
                getattr(self, "model_name", ""),
                getattr(self, "base_url", ""),
                bool(getattr(self, "is_custom_endpoint", False)),
                requested_transport=getattr(self.config, "llm_transport", "auto"))
            self.cache_capability = cap
        ttl_options = tuple(getattr(cap, "ttl_options", ()) or ())
        config_ttl = str(getattr(
            self.config, "responses_cache_ttl", "30m") or "30m").strip().lower()
        valid_ttl = config_ttl if config_ttl in ttl_options else (
            ttl_options[0] if ttl_options else "30m")
        prompt_cache = bool(getattr(self.config, "prompt_cache", True))
        mode = str(getattr(
            self.config, "responses_cache_mode", "implicit")
            or "implicit").strip().lower()
        explicit = bool(prompt_cache and mode == "explicit"
                        and getattr(cap, "explicit_breakpoints", False))
        converted = responses_adapter.convert_messages(
            messages, explicit_breakpoints=explicit,
            min_cacheable_tokens=getattr(cap, "min_cacheable_tokens", None),
            ttl=valid_ttl,
            tool_output_breakpoint_style=(
                "item" if getattr(self, "provider", "") == "tokenrouter"
                else "content"))
        if prewarm:
            # Prewarm uses the caller's explicit tools and never reads or
            # writes the real frozen schema/continuation state.
            frozen = responses_adapter.freeze_responses_tools(tools)
        else:
            candidate = responses_adapter.freeze_responses_tools(tools)
            if candidate:
                stored = getattr(self, "_frozen_response_tools", None)
                if stored is None:
                    stored = copy.deepcopy(candidate)
                    self._frozen_response_tools = copy.deepcopy(stored)
                frozen = copy.deepcopy(stored)
            else:
                frozen = []
        tools_json = responses_adapter.canonical_json(frozen)
        chain_enabled = bool(
            getattr(self.config, "responses_previous_response", False)
            and getattr(cap, "previous_response_id", False))
        input_items = converted
        previous_response_id: str | None = None
        used_previous = False
        state = getattr(self, "_responses_state", None)
        if (chain_enabled and not prewarm and isinstance(state, dict)
                and state.get("response_id")):
            virtual = state.get("virtual_items")
            virtual = virtual if isinstance(virtual, list) else []
            if (str(state.get("model") or "") == str(self.model_name)
                    and state.get("tools_json") == tools_json
                    and len(virtual) <= len(converted)
                    and all(
                        responses_adapter.canonical_json(old)
                        == responses_adapter.canonical_json(new)
                        for old, new in zip(virtual, converted))):
                input_items = copy.deepcopy(converted[len(virtual):])
                previous_response_id = str(state["response_id"])
                used_previous = True
        if not prewarm:
            self._responses_payload_meta = {
                "converted": copy.deepcopy(converted),
                "frozen": copy.deepcopy(frozen),
                "tools_json": tools_json,
                "model": self.model_name,
                "used_previous": used_previous,
                "previous_response_id": previous_response_id,
            } if chain_enabled else None
        options: dict[str, Any] | None = None
        if prompt_cache and mode != "off":
            if mode == "explicit" and getattr(cap, "explicit_breakpoints", False):
                options = {"mode": "explicit", "ttl": valid_ttl}
            elif ttl_options:
                options = {"mode": "implicit", "ttl": valid_ttl}
            # Routes without claimed TTL options use provider-default implicit
            # caching; prompt_cache_options is a 5.6+ control surface.
        if prewarm and options is not None:
            options["prewarm"] = True
        last_id = getattr(self, "_last_response_id", None)
        if (not prewarm and getattr(cap, "diagnostics", False)
                and bool(getattr(self.config, "responses_diagnostics", True))
                and last_id):
            if options is None:
                options = {}
            options["comparison_response_id"] = last_id
        payload: dict[str, Any] = {"model": self.model_name, "input": input_items}
        if previous_response_id is not None:
            payload["previous_response_id"] = previous_response_id
        if frozen:
            payload["tools"] = frozen
            payload["tool_choice"] = tool_choice
        payload["max_output_tokens"] = self.output_budget()
        effort = self._effective_effort()
        model_key = str(getattr(self, "model_name", "") or "").lower()
        official_reasoning = (
            getattr(self, "provider", "") == "openai"
            and getattr(self, "base_url", "") == "https://api.openai.com/v1"
            and (model_key.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))))
        official_nonreasoning = (
            getattr(self, "provider", "") == "openai"
            and getattr(self, "base_url", "") == "https://api.openai.com/v1"
            and not official_reasoning)
        temperature = getattr(self.config, "temperature", None)
        # GPT-5+ reasoning models reject non-default sampling parameters
        # while reasoning is active; omit temperature there (benchmark
        # gateways that accept it are unaffected).
        if temperature is not None and not (
                official_reasoning and effort != "none"):
            payload["temperature"] = temperature
        if effort and not official_nonreasoning:
            payload["reasoning"] = {"effort": effort}
        payload["store"] = chain_enabled
        if prompt_cache and getattr(cap, "prompt_cache_key", False):
            configured = str(getattr(
                self.config, "prompt_cache_key", "") or "").strip()
            if configured:
                payload["prompt_cache_key"] = configured[:128]
            else:
                digest = hashlib.sha256(
                    f"{self.provider}|{self.model_name}|{self.base_url}".encode()
                ).hexdigest()[:32]
                payload["prompt_cache_key"] = f"ember-{digest}"
        if options is not None:
            payload["prompt_cache_options"] = options
        retention = str(getattr(
            self.config, "responses_cache_retention", "") or "").strip().lower()
        if retention and retention in (
                getattr(cap, "retention_options", ()) or ()):
            payload["prompt_cache_retention"] = retention
        return payload

    def _responses_result(
        self, *, text: str, reasoning: str, finish_reason: str,
        usage: dict[str, Any], response_id: str,
        diagnostics: dict[str, Any], tool_calls: list[ToolCall],
        model: str,
    ) -> ChatResponse:
        _validate_calls(tool_calls, usage)
        result = ChatResponse(
            content=text, tool_calls=tool_calls, usage=usage,
            model=model or self.config.model, reasoning=reasoning,
            finish_reason=finish_reason)
        result._continuation = {"response_id": response_id}  # type: ignore[attr-defined]
        result._cache_diagnostics = copy.deepcopy(diagnostics or {})  # type: ignore[attr-defined]
        result._response_id = response_id  # type: ignore[attr-defined]
        return result

    def _record_responses_result(self, result: ChatResponse) -> None:
        diagnostics = getattr(result, "_cache_diagnostics", None)
        self.last_cache_diagnostics = (
            copy.deepcopy(diagnostics) if isinstance(diagnostics, dict) else {})
        response_id = getattr(result, "_response_id", "") or ""
        if response_id:
            self._last_response_id = str(response_id)
        if isinstance(getattr(self, "last_request_profile", None), dict):
            self.last_request_profile["provider_diagnostics"] = copy.deepcopy(
                self.last_cache_diagnostics)
            cache_write = (result.usage or {}).get("cache_write_tokens")
            if type(cache_write) is int and cache_write >= 0:
                self.last_request_profile["cache_write_tokens"] = cache_write
        cap = getattr(self, "cache_capability", None)
        meta = getattr(self, "_responses_payload_meta", None)
        if (not response_id or not isinstance(meta, dict)
                or not getattr(cap, "previous_response_id", False)
                or not bool(getattr(
                    self.config, "responses_previous_response", False))):
            return
        converted = meta.get("converted")
        if not isinstance(converted, list):
            return
        synthetic_calls = [{
            "id": call.id, "type": "function",
            "function": {"name": call.name, "arguments": call.arguments},
        } for call in result.tool_calls]
        output_items = responses_adapter.convert_messages([{
            "role": "assistant", "content": result.content or "",
            "tool_calls": synthetic_calls,
        }])
        self._responses_state = {
            "response_id": str(response_id),
            "virtual_items": copy.deepcopy(converted) + output_items,
            "model": meta.get("model", self.model_name),
            "tools_json": meta.get(
                "tools_json",
                responses_adapter.canonical_json(meta.get("frozen") or [])),
        }

    def _parse_responses_sse(
        self, lines: Iterator[str], publish: DeltaCallback,
        check: Callable[[], None] = lambda: None,
        reasoning_callback: Callable[[str], None] | None = None,
        activity: Callable[[str], None] | None = None,
        *, retry_after: float = 0.0,
    ) -> ChatResponse:
        raw_usage: dict[str, Any] = {}
        streamed_text = ""
        reasoning_parts: list[str] = []
        calls_by_index: dict[int, dict[str, str]] = {}
        completed_raw: dict[str, Any] | None = None
        response_id_seen = ""
        progress = _StreamProgress(activity)

        def find_call(event: dict[str, Any],
                      item: dict[str, Any] | None = None) -> dict[str, str]:
            index = event.get("output_index")
            entry: dict[str, str] | None = None
            if type(index) is int and index >= 0:
                entry = calls_by_index.get(index)
            if entry is None:
                wanted: list[str] = []
                for source in (event, item or {}):
                    for key in ("item_id", "call_id", "id"):
                        value = source.get(key)
                        if isinstance(value, str) and value and value not in wanted:
                            wanted.append(value)
                for existing in calls_by_index.values():
                    if any(existing.get(key) in wanted
                           for key in ("id", "item_id", "call_id")):
                        entry = existing
                        break
            if entry is None:
                if type(index) is not int or index < 0:
                    index = len(calls_by_index)
                entry = {"id": "", "item_id": "", "call_id": "",
                         "name": "", "arguments": ""}
                calls_by_index[index] = entry
            return entry

        def update_call(entry: dict[str, str], item: dict[str, Any],
                        *, final: bool = False) -> None:
            for source_key, entry_key in (("id", "item_id"), ("call_id", "call_id")):
                value = item.get(source_key)
                if isinstance(value, str) and value:
                    entry[entry_key] = value
            entry["id"] = entry.get("call_id") or entry.get("item_id") or entry["id"]
            name = item.get("name")
            if isinstance(name, str) and name:
                entry["name"] = name
            arguments = item.get("arguments")
            if isinstance(arguments, str) and (final or arguments):
                entry["arguments"] = arguments

        for event in _stream_events(lines, raw_usage, check,
                                    retry_after=retry_after):
            if event is None:
                break
            event_type = event.get("type")
            if isinstance(event.get("response_id"), str) and event["response_id"]:
                response_id_seen = event["response_id"]
            if isinstance(event.get("usage"), dict):
                raw_usage.update(event["usage"])
            response_obj = event.get("response")
            if not isinstance(response_obj, dict):
                response_obj = None
            if event_type in {"response.completed", "response.incomplete"} \
                    and response_obj is not None:
                completed_raw = response_obj
                break
            if event_type in {"response.failed", "response.cancelled",
                              "response.canceled"}:
                info = _error_envelope(event)
                if info is None:
                    info = {
                        "type": event_type, "code": None, "message": "",
                        "status": 502, "retry_after": 0.0, "usage": {},
                    }
                _merge_numeric_usage(raw_usage, info.get("usage") or {})
                raise _error_event_exception(
                    info, raw_usage, retry_after=retry_after)
            if event_type == "response.output_text.delta":
                piece = event.get("delta")
                if not isinstance(piece, str):
                    piece = event.get("text") if isinstance(
                        event.get("text"), str) else ""
                if piece:
                    streamed_text += piece
                    progress.update("Receiving answer")
                    if publish:
                        publish(piece)
            elif event_type in {
                    "response.reasoning_text.delta",
                    "response.reasoning_summary_text.delta"}:
                piece = event.get("delta")
                if not isinstance(piece, str):
                    piece = event.get("text") if isinstance(
                        event.get("text"), str) else ""
                if piece:
                    reasoning_parts.append(piece)
                    progress.update("Receiving reasoning")
                    if reasoning_callback is not None:
                        reasoning_callback(piece)
            elif event_type == "response.output_item.added":
                item = event.get("item")
                if isinstance(item, dict) and item.get("type") == "function_call":
                    update_call(find_call(event, item), item)
                    progress.update("Receiving tool call")
            elif event_type == "response.function_call_arguments.delta":
                piece = event.get("delta")
                if isinstance(piece, str) and piece:
                    entry = find_call(event)
                    entry["arguments"] += piece
                    progress.update("Receiving tool call", len(piece))
            elif event_type == "response.function_call_arguments.done":
                entry = find_call(event)
                arguments = event.get("arguments")
                if isinstance(arguments, str):
                    entry["arguments"] = arguments
                name = event.get("name")
                if isinstance(name, str) and name:
                    entry["name"] = name
            elif event_type == "response.output_item.done":
                item = event.get("item")
                if isinstance(item, dict) and item.get("type") == "function_call":
                    update_call(find_call(event, item), item, final=True)
                    progress.update("Receiving tool call")
        else:
            # EOF alone is not a completion. Only a terminal event or an
            # explicit gateway [DONE] may commit the current segment.
            raise StreamInterrupted("missing completion marker", raw_usage)
        if completed_raw is not None:
            failed_info = _error_envelope(completed_raw)
            if failed_info is not None:
                _merge_numeric_usage(raw_usage, failed_info.get("usage") or {})
                raise _error_event_exception(
                    failed_info, raw_usage,
                    retry_after=retry_after)
            parsed = responses_adapter.parse_response(completed_raw)
            if parsed["error"] is not None:
                classified = _classify_error_token(parsed["error"])
                info = {
                    "status": classified[0] if classified else 502,
                    "category": classified[1] if classified else "unknown_error",
                    "retry_after": 0.0, "usage": _collect_error_usage(completed_raw),
                }
                _merge_numeric_usage(raw_usage, info.get("usage") or {})
                raise _error_event_exception(
                    info, raw_usage, retry_after=retry_after)
            usage = parsed["usage"]
            if parsed["finish_reason"] == "length" and (calls_by_index or parsed["tool_calls"]):
                return ChatResponse("", usage=usage, finish_reason="length",
                                    tool_output_truncated=True)
            calls = [
                ToolCall(id=item["id"], name=item["name"],
                         arguments=item["arguments"])
                for item in parsed["tool_calls"]
            ]
            _validate_calls(calls, usage)
            if not parsed["text"].strip() and not calls:
                if parsed["finish_reason"] == "length":
                    raise StreamInterrupted(_EMPTY_OUTPUT_LIMIT, usage)
                raise StreamInterrupted("no assistant output", usage)
            if publish and not streamed_text and parsed["text"]:
                publish(parsed["text"])
            model = completed_raw.get("model")
            return self._responses_result(
                text=parsed["text"],
                reasoning=parsed["reasoning"] or "".join(reasoning_parts),
                finish_reason=parsed["finish_reason"], usage=usage,
                response_id=parsed["id"],
                diagnostics=parsed["diagnostics"], tool_calls=calls,
                model=model if isinstance(model, str) else "",
            )
        usage = responses_adapter.convert_usage(raw_usage)
        calls = []
        for index in sorted(calls_by_index):
            entry = calls_by_index[index]
            calls.append(ToolCall(
                id=entry.get("id") or entry.get("call_id")
                or entry.get("item_id") or "",
                name=entry.get("name") or "",
                arguments=entry.get("arguments") or "{}"))
        if not streamed_text.strip() and not calls:
            if reasoning_parts:
                raise StreamInterrupted(
                    "only reasoning, no answer or tool calls", raw_usage)
            raise StreamInterrupted("no assistant output", raw_usage)
        return self._responses_result(
            text=streamed_text, reasoning="".join(reasoning_parts),
            finish_reason="tool_calls" if calls else "stop", usage=usage,
            response_id=response_id_seen, diagnostics={}, tool_calls=calls,
            model="")

    def _responses(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
        on_delta: DeltaCallback = None, *, tool_choice: str = "auto",
        prewarm: bool = False,
    ) -> ChatResponse:
        if not self.base_url:
            raise ValueError(
                f"Unknown provider '{self.provider}'. Set LLM_BASE_URL to an "
                "OpenAI-compatible endpoint.")
        url = f"{self.base_url}/responses"
        cap = getattr(self, "cache_capability", None)

        def send(publish: DeltaCallback, check: Callable[[], None],
                 reasoning: Callable[[str], None] | None = None) -> ChatResponse:
            payload = self._responses_payload(
                messages, tools, tool_choice=tool_choice, prewarm=prewarm)
            if prewarm:
                payload["max_output_tokens"] = 1
            if (publish and getattr(self.config, "stream", True)
                    and getattr(getattr(self, "cache_capability", None) or cap,
                                "streaming", False)):
                payload["stream"] = True
                with self._model_stream(url, self._headers(), payload) as response:
                    self._raise_for_status(response)
                    activity = on_delta.report \
                        if isinstance(on_delta, StreamOutput) else None
                    return self._parse_responses_sse(
                        response.iter_lines(), publish, check, reasoning, activity,
                        retry_after=_response_retry_after(response))
            response = self._model_json(url, self._headers(), payload)
            self._raise_for_status(response)
            try:
                data = response.json()
            except (ValueError, TypeError, RecursionError) as exc:
                raise ProviderError(
                    502, f"malformed provider response: {type(exc).__name__}"
                ) from None
            info = _error_envelope(data)
            if info is not None:
                raise _error_event_exception(
                    info, info.get("usage") or {},
                    retry_after=_response_retry_after(response))
            parsed = responses_adapter.parse_response(data)
            if parsed["error"] is not None:
                classified = _classify_error_token(parsed["error"])
                info = {
                    "status": classified[0] if classified else 502,
                    "category": classified[1] if classified else "unknown_error",
                    "retry_after": 0.0, "usage": _collect_error_usage(data),
                }
                raise _error_event_exception(
                    info, info.get("usage") or {},
                    retry_after=_response_retry_after(response))
            calls = [
                ToolCall(id=item["id"], name=item["name"],
                         arguments=item["arguments"])
                for item in parsed["tool_calls"]
            ]
            _validate_calls(calls, parsed["usage"])
            if not prewarm and not parsed["text"].strip() and not calls:
                raise ProviderError(502, "provider returned no assistant output")
            model = data.get("model") if isinstance(data, dict) else None
            return self._responses_result(
                text=parsed["text"], reasoning=parsed["reasoning"],
                finish_reason=parsed["finish_reason"], usage=parsed["usage"],
                response_id=parsed["id"], diagnostics=parsed["diagnostics"],
                tool_calls=calls,
                model=model if isinstance(model, str) else "")

        result = self._run_attempts(send, on_delta)
        if not prewarm:
            self._capture_continuation(messages, bool(tools), result)
            self._record_responses_result(result)
        return result

    def warm_cache(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
        *, predicted_reuses: float = 4, hit_probability: float = 0.8,
        idle_seconds: float = 0, latency_value_usd: float = 0.0,
    ) -> dict[str, Any]:
        price = pricing.model_price(
            getattr(self.config, "model", ""), getattr(self, "provider", ""))
        input_price = price[0] if price else None
        converted = responses_adapter.convert_messages(messages)
        prefix_tokens = max(
            1, int(len(responses_adapter.canonical_json(converted)) / 4)) \
            if converted else 0
        decision = should_warm_cache(
            getattr(self, "cache_capability", None),
            prefix_tokens=prefix_tokens, predicted_reuses=predicted_reuses,
            hit_probability=hit_probability,
            input_price_per_million=input_price, idle_seconds=idle_seconds,
            latency_value_usd=latency_value_usd)
        if (not getattr(self.config, "cache_warming", False)
                or getattr(self, "api_mode", None) != "responses"
                or not decision.get("warm")):
            return {**decision, "sent": False, "usage": None}
        try:
            response = self._responses(messages, tools, None, prewarm=True)
        except Exception as exc:  # noqa: BLE001
            return {**decision, "sent": False, "usage": None,
                    "error_type": type(exc).__name__}
        return {**decision, "sent": True, "usage": response.usage}

    @contextmanager
    def _model_stream(self, url: str, headers: dict[str, str],
                      payload: dict[str, Any]) -> Iterator[httpx.Response]:
        if self._header_timeout == self._model_timeout.read:
            with self.client.stream("POST", url, headers=headers, json=payload) as response:
                yield response
            return
        header_timeout = httpx.Timeout(**(
            self._model_timeout.as_dict() | {"read": self._header_timeout}))
        with self.client.stream("POST", url, headers=headers, json=payload,
                                timeout=header_timeout) as response:
            # HTTPX's timeout extension is shared with the sync transport.
            # The body iterator reads it lazily, after headers have returned.
            response.request.extensions["timeout"]["read"] = self._model_timeout.read
            yield response

    def _model_json(self, url: str, headers: dict[str, str],
                    payload: dict[str, Any]) -> httpx.Response:
        with self._model_stream(url, headers, payload) as response:
            response.read()
            return response

    @staticmethod
    def _parse_sse(lines: Iterator[str], on_delta: DeltaCallback,
                   check: Callable[[], None] = lambda: None,
                   activity: Callable[[str], None] | None = None,
                   reasoning_callback: Callable[[str], None] | None = None,
                   *, retry_after: float = 0.0) -> ChatResponse:
        text = ""
        reasoning = ""
        reasoning_content = ""
        detail_collector = ReasoningDetailsCollector()
        thought_by_index: dict[int, dict[str, Any]] = {}
        calls: dict[int, dict[str, str]] = {}
        usage: dict[str, Any] = {}
        model = ""
        finish_reason = ""
        done = False
        streamed: list[str] = []
        last_flush = time.monotonic()
        progress = _StreamProgress(activity)
        for chunk in _stream_events(lines, usage, check,
                                    retry_after=retry_after):
            if chunk is None:
                done = True
                break
            model = chunk.get("model") or model
            details = chunk.get("usage") or chunk.get("usageMetadata") or chunk.get("usage_metadata")
            if isinstance(details, dict):
                usage.update(details)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            if not isinstance(choices, list) or not isinstance(choices[0], dict):
                raise StreamInterrupted("invalid choice", usage)
            reason = choices[0].get("finish_reason")
            if reason == "max_tokens":
                reason = "length"
            if reason:
                if finish_reason and reason != finish_reason:
                    raise StreamInterrupted("conflicting finish reasons", usage)
                finish_reason = reason
            delta = choices[0].get("delta") or {}
            if not isinstance(delta, dict):
                raise StreamInterrupted("invalid delta", usage)
            piece = delta.get("content")
            if piece:
                if not isinstance(piece, str):
                    raise StreamInterrupted("invalid text delta", usage)
                text += piece
                if on_delta:
                    streamed.append(piece)
                    now = time.monotonic()
                    if len(streamed) >= 24 or now - last_flush >= 0.04:
                        on_delta("".join(streamed))
                        streamed.clear()
                        last_flush = now
            thought_piece = _reasoning_text(delta)
            if thought_piece:
                reasoning += thought_piece
                if reasoning_callback is not None:
                    reasoning_callback(thought_piece)
            if isinstance(delta.get("reasoning_content"), str):
                reasoning_content += delta["reasoning_content"]
            detail_collector.add(delta.get("reasoning_details"))
            items = delta.get("tool_calls") or []
            if not isinstance(items, list):
                raise StreamInterrupted("invalid tool delta", usage)
            argument_chars = 0
            for item in items:
                if not isinstance(item, dict):
                    raise StreamInterrupted("invalid tool delta", usage)
                index = item.get("index", 0)
                if type(index) is not int or index < 0:
                    raise StreamInterrupted("invalid tool index", usage)
                entry = calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                found_signature = extract_thought_signature(item)
                if found_signature:
                    merge_thought_signature(
                        thought_by_index.setdefault(index, {}), found_signature)
                if item.get("id"):
                    if not isinstance(item["id"], str) or (
                        entry["id"] and entry["id"] != item["id"]
                    ):
                        raise StreamInterrupted("invalid tool id", usage)
                    entry["id"] = item["id"]
                fn = item.get("function") or {}
                if not isinstance(fn, dict):
                    raise StreamInterrupted("invalid tool function", usage)
                for key in ("name", "arguments"):
                    value = fn.get(key)
                    if value is not None:
                        if not isinstance(value, str):
                            raise StreamInterrupted("invalid tool fragment", usage)
                        entry[key] += value
                        if key == "arguments":
                            argument_chars += len(value)
            if items:
                progress.update("Receiving tool call", argument_chars)
            elif piece:
                progress.update("Receiving answer")
            elif thought_piece:
                progress.update("Receiving reasoning")
        if not isinstance(finish_reason, str):
            raise StreamInterrupted("invalid finish reason", usage)
        if not done and finish_reason not in {
            "stop", "tool_calls", "function_call", "length", "content_filter", "eos",
        }:
            raise StreamInterrupted("missing completion marker", usage)
        truncated = finish_reason == "length" and bool(calls)
        tool_calls = [] if truncated else [
            ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"])
            for _, c in sorted(calls.items())
        ]
        if (finish_reason in {"tool_calls", "function_call"} and not tool_calls
                or tool_calls and finish_reason not in {
                    "", "stop", "tool_calls", "function_call", "eos", "end_turn",
                }):
            raise StreamInterrupted("inconsistent tool completion marker", usage)
        if not (text.strip() or tool_calls or truncated or finish_reason == "content_filter"):
            if finish_reason == "length":
                raise StreamInterrupted(_EMPTY_OUTPUT_LIMIT, usage)
            if reasoning:
                raise StreamInterrupted("only reasoning, no answer or tool calls", usage)
            raise StreamInterrupted("no assistant output", usage)
        _validate_calls(tool_calls, usage)
        if streamed and on_delta:
            on_delta("".join(streamed))
        result = ChatResponse(
            content=text,
            tool_calls=tool_calls,
            usage=LLM._flatten_usage(usage),
            model=model,
            reasoning=reasoning,
            finish_reason=finish_reason,
            tool_output_truncated=truncated,
        )
        signatures = {
            calls[index]["id"]: found
            for index, found in thought_by_index.items()
            if index in calls and calls[index]["id"] and found
        }
        result._continuation = {  # type: ignore[attr-defined]
            "reasoning_details": detail_collector.finalize(),
            "reasoning_content": reasoning_content,
            "thought_signatures": signatures,
        }
        return result

    # ------------------------------------------------------------------ #
    def _anthropic(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
        on_delta: DeltaCallback = None, *, disable_tools: bool = False,
    ) -> ChatResponse:
        fallback_key = "" if self.is_custom_endpoint else os.getenv("ANTHROPIC_API_KEY")
        api_key = self.api_key or fallback_key
        if not api_key:
            raise ValueError(
                "Set ANTHROPIC_API_KEY (or LLM_API_KEY) to use Anthropic; "
                "custom endpoints must use their own key or api_key_env."
            )
        headers = {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }
        system_text = "\n".join(
            m["content"] for m in messages
            if m.get("role") == "system" and m.get("content")
        )
        marker = "<!-- cache-boundary -->"
        cache_control = {"type": "ephemeral"}
        if self._official_messages() and self.config.anthropic_cache_ttl == "1h":
            cache_control["ttl"] = "1h"
        if self.config.prompt_cache and (marker in system_text or (
                self._official_messages() and tools and system_text.strip())):
            stable, _, volatile = system_text.partition(marker)
            system: Any = [{"type": "text", "text": stable,
                            "cache_control": cache_control}]
            if volatile.strip():
                system.append({"type": "text", "text": volatile})
        else:
            system = system_text
        converted: list[dict[str, Any]] = []
        pending_results: list[dict[str, Any]] = []
        self._prune_continuations(messages)
        running_turn: str | None = None

        def flush_results() -> None:
            if pending_results:
                converted.append({"role": "user", "content": list(pending_results)})
                pending_results.clear()

        for m in messages:
            if (value := self._turn_id_of(m)) is not None:
                running_turn = value
            role = m.get("role")
            if role == "system":
                continue
            if role == "tool":
                pending_results.append({
                    "type": "tool_result",
                    "tool_use_id": m.get("tool_call_id"),
                    "content": m.get("content") or "",
                })
                continue
            flush_results()
            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                fingerprint = assistant_fingerprint(
                    m.get("content"), m.get("tool_calls") or [])
                record = self._find_continuation("anthropic", fingerprint, running_turn)
                if record is not None:
                    blocks.extend(copy.deepcopy(record.anthropic_blocks))
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for c in m.get("tool_calls") or []:
                    fn = c["function"]
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    blocks.append({
                        "type": "tool_use", "id": c["id"],
                        "name": fn["name"], "input": args,
                    })
                converted.append({"role": "assistant", "content": blocks or [
                    {"type": "text", "text": ""}
                ]})
            else:
                converted.append({"role": "user", "content": m.get("content") or ""})
        flush_results()

        anthropic_tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in tools
        ]
        payload: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": self.output_budget(),
            "messages": converted,
        }
        if getattr(self.config, "temperature", None) is not None:
            payload["temperature"] = self.config.temperature
        if system:
            payload["system"] = system
        if (self.config.prompt_cache and self.config.anthropic_cache_history
                and self._official_messages() and converted):
            payload["cache_control"] = cache_control
        if anthropic_tools:
            if getattr(self.config, "prompt_cache", True):
                anthropic_tools[-1]["cache_control"] = cache_control
            payload["tools"] = anthropic_tools
            if disable_tools:
                payload["tool_choice"] = {"type": "none"}
        effort = self._effective_effort()
        if effort:
            payload["output_config"] = {"effort": effort}
        base = self.base_url or "https://api.anthropic.com/v1"
        url = f"{base}/messages"

        def send(publish: DeltaCallback, check: Callable[[], None],
                 reasoning: Callable[[str], None] | None = None) -> ChatResponse:
            if publish and getattr(self.config, "stream", True):
                activity = on_delta.report if isinstance(on_delta, StreamOutput) else None
                return self._anthropic_stream(url, headers, payload, publish, check,
                                              reasoning, activity)
            response = self._model_json(url, headers, payload)
            self._raise_for_status(response)
            try:
                data = response.json()
                info = _error_envelope(data)
                if info is not None:
                    raise _error_event_exception(
                        info, info.get("usage") or {},
                        retry_after=_response_retry_after(response))
                blocks = data.get("content")
                if not isinstance(blocks, list):
                    raise ValueError("missing content")
                text, calls, kept_blocks = "", [], []
                for block in blocks:
                    if not isinstance(block, dict):
                        raise ValueError("invalid content block")
                    if block.get("type") == "thinking":
                        if isinstance(block.get("signature"), str) and block["signature"]:
                            thinking = block.get("thinking", "")
                            kept_blocks.append({
                                "type": "thinking",
                                "thinking": thinking if isinstance(thinking, str) else "",
                                "signature": block["signature"],
                            })
                    elif block.get("type") == "redacted_thinking":
                        if isinstance(block.get("data"), str) and block["data"]:
                            kept_blocks.append({
                                "type": "redacted_thinking", "data": block["data"]})
                    if block.get("type") == "text":
                        piece = block.get("text", "")
                        if not isinstance(piece, str):
                            raise ValueError("invalid text block")
                        text += piece
                    elif block.get("type") == "tool_use":
                        calls.append(ToolCall(
                            id=block["id"], name=block["name"],
                            arguments=json.dumps(block.get("input") or {}),
                        ))
                usage = self._flatten_usage(data.get("usage") or {})
                finish = str(data.get("stop_reason") or "")
                if finish == "max_tokens":
                    finish = "length"
                _validate_calls(calls, usage)
                if finish == "tool_use" and not calls:
                    raise ValueError("tool completion without tool calls")
                if not text.strip() and not calls:
                    raise ProviderError(
                        502, "provider returned no assistant output")
                result = ChatResponse(content=text, tool_calls=calls,
                                      usage=usage,
                                      model=self.config.model,
                                      finish_reason=finish)
                result._continuation = {"anthropic_blocks": kept_blocks}  # type: ignore[attr-defined]
                return result
            except ProviderError:
                raise
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                raise ProviderError(
                    502, f"malformed provider response: {type(exc).__name__}") from None

        result = self._run_attempts(send, on_delta)
        self._capture_continuation(messages, bool(tools), result)
        return result

    def _anthropic_stream(self, url: str, headers: dict[str, str],
                          payload: dict[str, Any],
                          on_delta: DeltaCallback,
                          check: Callable[[], None] = lambda: None,
                          reasoning_callback: Callable[[str], None] | None = None,
                          activity: Callable[[str], None] | None = None) -> ChatResponse:
        text = ""
        reasoning = ""
        calls: dict[int, ToolCall] = {}
        fragments: dict[int, list[str]] = {}
        thinking_blocks: dict[int, dict[str, str]] = {}
        open_blocks: dict[int, str] = {}
        usage: dict[str, Any] = {}
        finish_reason = ""
        started = done = False
        progress = _StreamProgress(activity)
        # Anthropic chooses SSE only when the request body asks for it. The
        # client-side branch alone is not enough; without this the API returns
        # a normal JSON message that the SSE parser cannot read.
        payload = {**payload, "stream": True}
        with self._model_stream(url, headers, payload) as response:
            self._raise_for_status(response)
            for event in _stream_events(response.iter_lines(), usage, check,
                                        retry_after=_response_retry_after(response)):
                if event is None:
                    break
                kind = event.get("type")
                index = event.get("index", 0)
                if type(index) is not int or index < 0:
                    raise StreamInterrupted("invalid content block index", usage)
                if kind == "message_start":
                    message = event.get("message")
                    if started or not isinstance(message, dict):
                        raise StreamInterrupted("invalid start marker", usage)
                    started = True
                    if isinstance(message.get("usage"), dict):
                        usage.update(message["usage"])
                elif kind == "content_block_start":
                    block = event.get("content_block") or {}
                    if (not isinstance(block, dict) or not started
                            or index in open_blocks or index in calls):
                        raise StreamInterrupted("invalid content block start", usage)
                    block_type = block.get("type")
                    open_blocks[index] = block_type
                    if block_type == "thinking":
                        initial = block.get("thinking")
                        signature = block.get("signature")
                        thinking_blocks[index] = {
                            "type": "thinking",
                            "thinking": initial if isinstance(initial, str) else "",
                            "signature": signature if isinstance(signature, str) else "",
                        }
                    elif block_type == "redacted_thinking":
                        data_value = block.get("data")
                        thinking_blocks[index] = {
                            "type": "redacted_thinking",
                            "data": data_value if isinstance(data_value, str) else "",
                        }
                    if block_type == "tool_use":
                        call_id, name = block.get("id"), block.get("name")
                        if not isinstance(call_id, str) or not isinstance(name, str):
                            raise StreamInterrupted("invalid tool identity", usage)
                        args = block.get("input")
                        calls[index] = ToolCall(call_id, name, json.dumps(args))
                        fragments[index] = []
                        progress.update("Receiving tool call")
                    elif block_type == "text" and isinstance(block.get("text"), str):
                        text += block["text"]
                        if block["text"]:
                            progress.update("Receiving answer")
                            if on_delta:
                                on_delta(block["text"])
                elif kind == "content_block_delta":
                    delta = event.get("delta") or {}
                    if not isinstance(delta, dict) or index not in open_blocks:
                        raise StreamInterrupted("invalid content block delta", usage)
                    delta_type = delta.get("type")
                    if delta_type == "text_delta":
                        piece = delta.get("text", "")
                        if not isinstance(piece, str) or open_blocks[index] != "text":
                            raise StreamInterrupted("invalid text delta", usage)
                        text += piece
                        if piece:
                            progress.update("Receiving answer")
                            if on_delta:
                                on_delta(piece)
                    elif delta_type == "input_json_delta":
                        part = delta.get("partial_json")
                        if index not in fragments or not isinstance(part, str):
                            raise StreamInterrupted("invalid tool fragment", usage)
                        fragments[index].append(part)
                        if part:
                            progress.update("Receiving tool call", len(part))
                    elif (delta_type == "thinking_delta"
                          and isinstance(delta.get("thinking"), str)):
                        piece = delta["thinking"]
                        reasoning += piece
                        entry_block = thinking_blocks.setdefault(index, {
                            "type": "thinking", "thinking": "", "signature": ""})
                        entry_block["thinking"] = entry_block.get("thinking", "") + piece
                        if piece:
                            progress.update("Receiving reasoning")
                            if reasoning_callback is not None:
                                reasoning_callback(piece)
                    elif delta_type == "signature_delta":
                        piece = delta.get("signature")
                        if not isinstance(piece, str):
                            raise StreamInterrupted("invalid signature delta", usage)
                        entry_block = thinking_blocks.setdefault(index, {
                            "type": "thinking", "thinking": "", "signature": ""})
                        entry_block["signature"] = entry_block.get("signature", "") + piece
                elif kind == "content_block_stop":
                    if index not in open_blocks:
                        raise StreamInterrupted("unexpected content block stop", usage)
                    del open_blocks[index]
                    if fragments.get(index):
                        calls[index].arguments = "".join(fragments[index])
                elif kind == "message_delta":
                    if isinstance(event.get("usage"), dict):
                        usage.update(event["usage"])
                    delta = event.get("delta") or {}
                    if not isinstance(delta, dict):
                        raise StreamInterrupted("invalid message delta", usage)
                    stop = delta.get("stop_reason")
                    if stop is not None:
                        if (not isinstance(stop, str) or
                                finish_reason and stop != finish_reason):
                            raise StreamInterrupted("invalid stop reason", usage)
                        finish_reason = stop
                elif kind == "message_stop":
                    done = True
                    break
        if not started or not done or not finish_reason:
            raise StreamInterrupted("missing completion marker", usage)
        truncated = finish_reason == "max_tokens" and bool(calls)
        tool_calls = [] if truncated else list(calls.values())
        if (open_blocks and not truncated or finish_reason == "tool_use" and not tool_calls
                or tool_calls and finish_reason != "tool_use"):
            raise StreamInterrupted("inconsistent content block completion", usage)
        _validate_calls(tool_calls, usage)
        if not (text.strip() or tool_calls or truncated or finish_reason == "refusal"):
            raise StreamInterrupted("no assistant output", usage)
        kept_blocks = []
        for index in sorted(thinking_blocks):
            block = thinking_blocks[index]
            if block.get("type") == "thinking" and block.get("signature"):
                kept_blocks.append({
                    "type": "thinking",
                    "thinking": block.get("thinking", ""),
                    "signature": block["signature"],
                })
            elif block.get("type") == "redacted_thinking" and block.get("data"):
                kept_blocks.append({
                    "type": "redacted_thinking", "data": block["data"]})
        result = ChatResponse(
            content=text, tool_calls=tool_calls,
            usage=self._flatten_usage(usage),
            model=self.config.model,
            reasoning=reasoning,
            finish_reason="length" if finish_reason == "max_tokens" else finish_reason,
            tool_output_truncated=truncated)
        result._continuation = {"anthropic_blocks": kept_blocks}  # type: ignore[attr-defined]
        return result

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        if response.is_success:
            return
        retry_after = _response_retry_after(response)
        detail = _error_detail(response)
        quota = response.status_code == 429 and any(
            marker in detail.lower() for marker in (
                "insufficient_quota", "billing_hard_limit_reached",
                "billing_not_active", "exceeded your current quota"))
        raise ProviderError(response.status_code,
                            f"LLM request failed ({response.status_code}): {detail}",
                            retry_after, adaptive_eligible=True, quota_exhausted=quota)
