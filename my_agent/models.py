"""Bundled models plus discovery for explicitly connected providers."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

import httpx

from .auth import AuthStore
from .llm import OPENAI_COMPATIBLE
from .model_defaults import BUNDLED_MODELS
from .providers import usable_model
from .session import LOCK_EX, _file_lock

_CACHE_LOCK = threading.Lock()
_CACHE_INFLIGHT_LOCK = threading.Lock()
_CACHE_INFLIGHT: dict[tuple[str, str], threading.Event] = {}
_CACHE_WAIT_SECONDS = 15.0


def _clean_models(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return [item.strip() for item in value
            if isinstance(item, str) and item.strip()]


def _cache_at(value: Any, now: float) -> float:
    if isinstance(value, bool):
        return 0.0
    try:
        at = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(at) or at <= 0 or at > now:
        return 0.0
    return at


def _cache_entry(value: Any, now: float) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    models = _clean_models(value.get("models"))
    if not models:
        return None
    return {"models": models, "at": _cache_at(value.get("at"), now)}


PROVIDER_NAMES = {
    "nim": "NVIDIA NIM",
    "tokenrouter": "TokenRouter",
    "zenmux": "ZenMux",
    "zenmux-ai": "ZenMux",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "deepseek": "DeepSeek",
    "gemini": "Google Gemini",
    "groq": "Groq",
    "mistral": "Mistral",
    "openrouter": "OpenRouter",
    "together": "Together",
    "fireworks": "Fireworks",
    "ollama": "Ollama (local)",
    "vllm": "vLLM (local)",
    "lmstudio": "LM Studio (local)",
    "llamacpp": "llama.cpp (local)",
    "sglang": "SGLang (local)",
    "moonshot": "Moonshot / Kimi",
    "moonshot-cn": "Moonshot / Kimi (China)",
    "zai": "Z.AI / GLM",
    "alibaba": "Alibaba DashScope",
    "alibaba-cn": "Alibaba DashScope (China)",
    "minimax": "MiniMax",
    "minimax-cn": "MiniMax (China)",
    "siliconflow": "SiliconFlow",
    "hyperbolic": "Hyperbolic",
    "nebius": "Nebius",
    "novita": "NovitaAI",
    "sambanova": "SambaNova",
    "scaleway": "Scaleway",
    "vercel": "Vercel AI Gateway",
    "requesty": "Requesty",
    "opencode-go": "OpenCode Go",
    "opencode-zen": "OpenCode Zen",
    "huggingface": "Hugging Face",
    "stepfun": "StepFun",
    "gmi": "GMI Cloud",
    "baseten": "Baseten",
    "chutes": "Chutes",
    "featherless": "Featherless",
    "venice": "Venice AI",
    "qianfan": "Qianfan",
    "volcengine": "Volcengine",
    "longcat": "LongCat",
    "poolside": "Poolside",
    "nous": "Nous Research",
    "copilot": "GitHub Copilot",
    "qwen-oauth": "Qwen OAuth",
    "minimax-oauth": "MiniMax OAuth",
    "arcee": "Arcee AI",
    "actual": "Actual Computer",
    "ollama-cloud": "Ollama Cloud",
    "tencent-tokenhub": "Tencent TokenHub",
}

LOCAL_PROVIDERS = {"ollama", "vllm", "lmstudio", "llamacpp", "sglang"}
ORDER = ["nim", "tokenrouter", "openai", "anthropic", "deepseek", "gemini",
         "xai", "groq", "mistral", "openrouter", "together", "fireworks",
         "cerebras", "cohere", "perplexity", "deepinfra", "moonshot",
         "moonshot-cn", "zai", "alibaba", "alibaba-cn", "minimax",
         "minimax-cn", "siliconflow", "hyperbolic", "nebius", "novita",
         "sambanova", "scaleway", "vercel", "requesty", "opencode-go",
         "opencode-zen", "huggingface", "stepfun", "gmi", "baseten",
         "chutes", "featherless", "venice", "qianfan", "volcengine",
         "longcat", "poolside", "nous", "copilot", "qwen-oauth",
         "minimax-oauth", "arcee", "actual", "ollama-cloud",
         "tencent-tokenhub", "ollama", "vllm", "lmstudio",
         "llamacpp", "sglang"]


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    name: str
    base_url: str
    env: str
    kind: str = "openai"
    models: tuple[str, ...] = ()
    headers: dict[str, str] | None = None
    custom: bool = False


@dataclass(frozen=True)
class ModelChoice:
    model: str
    provider: str
    name: str
    key_set: bool
    source: str = "suggested"
    stale: bool = False
    current: bool = False
    favorite: bool = False
    recent: int = 0

    @property
    def detail(self) -> str:
        bits = [provider_label(self.provider)]
        if self.source not in {"current"}:
            bits.append(self.source)
        if self.stale:
            bits.append("stale")
        if self.current:
            bits.append("current")
        if self.favorite:
            bits.append("favorite")
        if self.recent:
            bits.append("recent")
        if not self.key_set and self.provider not in LOCAL_PROVIDERS:
            bits.append("key missing · /connect")
        return "  ·  ".join(bits)


def provider_label(provider: str) -> str:
    return PROVIDER_NAMES.get(provider, provider)


def model_label(route: str) -> str:
    """Friendly label only; the original route remains the selection key."""
    slug = route.rsplit("/", 1)[-1]
    if not re.fullmatch(r"[\w.-]+", slug):
        return slug
    slug = re.sub(r"(?i)^(claude-[a-z]+-\d+)-(\d+)(?=-|$)", r"\1.\2", slug)
    names = {"glm": "GLM", "gpt": "GPT", "deepseek": "DeepSeek", "qwen": "Qwen",
             "minimax": "MiniMax", "ai": "AI"}
    return " ".join(names.get(part.lower(), part[:1].upper() + part[1:])
                    for part in re.split("[-_]+", slug) if part) or slug


def derive_provider_name(url: str) -> str:
    from urllib.parse import urlparse
    host = urlparse(url).hostname or "custom"
    name = re.sub(r"[^a-z0-9]+", "-", host.lower()).strip("-")
    return name or "custom"


def _state_dir(config: Any) -> Path:
    base = Path(os.getenv("AGENT_STATE_DIR") or getattr(config, "state_dir", "")
                or config.session_dir.parent)
    base.mkdir(parents=True, exist_ok=True)
    return base


def provider_specs(config: Any) -> list[ProviderSpec]:
    specs: list[ProviderSpec] = [
        ProviderSpec(id="anthropic", name="Anthropic",
                     base_url="https://api.anthropic.com/v1",
                     env="ANTHROPIC_API_KEY", kind="anthropic"),
    ]
    kinds = {"minimax-oauth": "anthropic"}
    from .llm import PROVIDER_HEADERS
    for name, (base_url, env) in OPENAI_COMPATIBLE.items():
        if name == "nvidia":
            continue
        specs.append(ProviderSpec(
            id=name, name=PROVIDER_NAMES.get(name, name), base_url=base_url,
            env=env or "", kind=kinds.get(name, "openai"),
            headers=dict(PROVIDER_HEADERS.get(name, {})) or None))
    from .providers import ProviderCatalog
    for endpoint in ProviderCatalog(config).endpoints.values():
        specs.append(ProviderSpec(
            id=endpoint.name, name=endpoint.name, base_url=endpoint.base_url,
            env=endpoint.api_key_env, kind=endpoint.kind,
            models=tuple(endpoint.models), custom=True))
    return specs


def probe_models(base_url: str, key: str, kind: str = "openai",
                 timeout: float = 12.0,
                 extra_headers: dict[str, str] | None = None) -> list[str]:
    """Fetch a provider's model ids; raises on authentication failure."""
    headers = {"Accept": "application/json", **(extra_headers or {})}
    if kind == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
        if key:
            headers["x-api-key"] = key
    elif key:
        headers["Authorization"] = f"Bearer {key}"
    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        response = client.get(f"{base_url.rstrip('/')}/models", headers=headers)
    if response.status_code in {401, 403}:
        raise ValueError("API key was rejected")
    if not 200 <= response.status_code < 300:
        raise ValueError(f"provider returned HTTP {response.status_code}")
    try:
        data = response.json()
    except ValueError as exc:
        raise ValueError("provider did not return JSON") from exc
    items = data.get("data", data if isinstance(data, list) else [])
    models = []
    for item in items:
        model_id = item.get("id") if isinstance(item, dict) else str(item)
        if model_id and usable_model(str(model_id)):
            models.append(str(model_id))
    return sorted(dict.fromkeys(models))


class ModelCatalog:
    def __init__(self, config: Any, auth: AuthStore | None = None) -> None:
        self.config = config
        self.auth = auth or AuthStore()
        base = _state_dir(config)
        self.state_path = base / "model_choice_state.json"
        self.cache_path = base / "model_catalog.json"
        self.state = self._read(self.state_path, {"recent": [], "favorites": []})
        self.cache = self._load_cache(self.cache_path)
        self.errors: dict[str, str] = {}
        self._lock = _CACHE_LOCK

    @staticmethod
    def _read(path: Path, default: dict) -> dict:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return dict(default)
        return data if isinstance(data, dict) else dict(default)

    @classmethod
    def _load_cache(cls, path: Path, now: float | None = None) -> dict[str, dict]:
        raw = cls._read(path, {})
        current = time.time() if now is None else now
        cache: dict[str, dict] = {}
        for provider, value in raw.items():
            if not isinstance(provider, str) or not provider:
                continue
            entry = _cache_entry(value, current)
            if entry is not None:
                cache[provider] = entry
        return cache

    def _reload_cache(self) -> None:
        self.cache = self._load_cache(self.cache_path)

    def _merge_cache(self, updates: dict[str, list[str]], *,
                     append: bool = False) -> None:
        cleaned = {str(provider): _clean_models(models)
                   for provider, models in updates.items()}
        cleaned = {provider: models for provider, models in cleaned.items()
                   if provider and models}
        if not cleaned:
            return
        lock_path = self.cache_path.with_suffix(".lock")
        with self._lock, _file_lock(lock_path, LOCK_EX):
            now = time.time()
            disk = self._load_cache(self.cache_path, now=now)
            for provider, models in cleaned.items():
                if append:
                    existing = list((disk.get(provider) or {}).get("models") or [])
                    models = existing + [item for item in models if item not in existing]
                disk[provider] = {"models": models, "at": now}
            self._write(self.cache_path, disk)
            self.cache = disk

    def _write(self, path: Path, data: dict) -> None:
        from .tools.common import atomic_write_text
        atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True))

    # ------------------------------------------------------------------ #
    def key_for(self, spec: ProviderSpec) -> str:
        if spec.custom:
            from .providers import ProviderCatalog
            endpoint = ProviderCatalog(self.config).endpoints.get(spec.id)
            return endpoint.key() if endpoint else ""
        return self.auth.get(spec.id) or (os.getenv(spec.env, "") if spec.env else "")

    def is_connected(self, spec: ProviderSpec) -> bool:
        """Only an explicit connection unlocks non-bundled models."""
        if spec.custom:
            return True  # A user-defined endpoint is already an explicit connection.
        return self.auth.enrolled(spec.id) and (
            spec.id in LOCAL_PROVIDERS or bool(self.key_for(spec)))

    def _remember(self, model: str) -> None:
        recent = [m for m in self.state.get("recent", []) if m != model]
        recent.insert(0, model)
        self.state["recent"] = recent[:8]
        self._write(self.state_path, self.state)

    def toggle_favorite(self, model: str) -> bool:
        favorites = list(self.state.get("favorites", []))
        if model in favorites:
            favorites.remove(model)
            enabled = False
        else:
            favorites.insert(0, model)
            enabled = True
        self.state["favorites"] = favorites[:20]
        self._write(self.state_path, self.state)
        return enabled

    def record(self, model: str) -> None:
        self._remember(model)

    def set_models(self, provider: str, models: list[str]) -> None:
        cleaned = _clean_models(models)
        if not cleaned:
            return
        self._merge_cache({provider: cleaned})

    def add_model(self, provider: str, model: str) -> None:
        spec = next((item for item in provider_specs(self.config)
                     if item.id == provider), None)
        if spec is None or not self.is_connected(spec):
            raise ValueError("Connect the provider before adding a model.")
        self._merge_cache({provider: [model]}, append=True)

    def _cache_models(self, provider: str) -> list[str]:
        entry = _cache_entry(self.cache.get(provider), time.time())
        return list(entry["models"]) if entry else []

    def ensure(self, provider: str, ttl: float = 3600.0) -> None:
        if not self.is_stale(provider, ttl):
            return
        key = (str(self.cache_path.resolve()), str(provider))
        event: threading.Event | None = None
        with _CACHE_INFLIGHT_LOCK:
            current = _CACHE_INFLIGHT.get(key)
            if current is None:
                current = threading.Event()
                _CACHE_INFLIGHT[key] = current
                leader = True
            else:
                event = current
                leader = False
        if not leader:
            event.wait(_CACHE_WAIT_SECONDS)
            self._reload_cache()
            return
        try:
            self._reload_cache()
            if self.is_stale(provider, ttl):
                self.refresh([provider])
        finally:
            with _CACHE_INFLIGHT_LOCK:
                _CACHE_INFLIGHT.pop(key, None)
            current.set()

    def is_stale(self, provider: str, ttl: float) -> bool:
        now = time.time()
        entry = _cache_entry(self.cache.get(provider), now)
        if entry is None:
            return True
        return entry["at"] <= 0 or now - entry["at"] > ttl

    def refresh(self, providers: list[str] | None = None,
                max_workers: int = 4, timeout: float = 12.0,
                progress: Callable[[str, int, int, str], None] | None = None,
                cancel: Callable[[], bool] | None = None, *,
                connect: bool = False) -> dict[str, str]:
        """Fetch connected provider catalogs with bounded concurrency.

        ``progress(provider, completed, total, error)`` is called as each
        provider settles. ``cancel`` is checked before a probe starts and again
        before its result is cached; cancelled results are never written.
        """
        if connect and (not providers or len(providers) != 1):
            raise ValueError("Connect one named provider at a time")
        specs = [spec for spec in provider_specs(self.config)
                 if (not providers or spec.id in providers)
                 and (connect or self.is_connected(spec))]
        errors: dict[str, str] = {}
        updates: dict[str, list[str]] = {}
        total = len(specs)

        def probe(spec):
            if cancel is not None and cancel():
                return spec.id, [], "cancelled"
            key = self.key_for(spec)
            if not key and not spec.custom and spec.id not in LOCAL_PROVIDERS:
                return spec.id, [], "no API key"
            try:
                models = probe_models(spec.base_url, key, spec.kind,
                                      timeout=timeout,
                                      extra_headers=spec.headers)
            except Exception as exc:  # noqa: BLE001
                return spec.id, [], f"{type(exc).__name__}: {exc}"
            return spec.id, models, ""

        completed = 0
        workers = max(1, min(int(max_workers or 1), max(1, total)))
        if total:
            with ThreadPoolExecutor(max_workers=workers,
                                    thread_name_prefix="model-refresh") as pool:
                futures = {pool.submit(probe, spec): spec for spec in specs}
                for future in as_completed(futures):
                    spec = futures[future]
                    try:
                        provider, models, error = future.result()
                    except Exception as exc:  # noqa: BLE001
                        provider, models, error = (
                            spec.id, [], f"{type(exc).__name__}: {exc}")
                    completed += 1
                    if cancel is not None and cancel():
                        errors[provider] = "cancelled"
                    elif error:
                        errors[provider] = error
                    else:
                        if connect and not spec.custom:
                            self.auth.enroll_without_key(
                                provider, local=provider in LOCAL_PROVIDERS)
                        if models:
                            updates[provider] = models
                    if progress is not None:
                        try:
                            progress(provider, completed, total, error)
                        except Exception:  # noqa: BLE001
                            pass
        if updates:
            self._merge_cache(updates)
        # Exact effort levels come from the public models.dev catalog, not the
        # provider's model-id-only response. Refresh it with the model list.
        try:
            from .efforts import refresh_if_stale

            refresh_if_stale(self.config)
        except Exception as exc:  # noqa: BLE001
            logger.debug("effort catalog refresh failed", exc_info=exc)
        self.errors = dict(errors)
        return errors

    def choices(self, provider: str = "", ttl: float = 3600.0) -> list[ModelChoice]:
        specs = provider_specs(self.config)
        current = str(getattr(self.config, "model", "") or "")
        favorites = list(self.state.get("favorites", []))
        recent = list(self.state.get("recent", []))
        models: dict[str, ModelChoice] = {}

        def add(full: str, key_set: bool, source: str = "suggested",
                stale: bool = False) -> None:
            full = str(full or "").strip()
            if not full or "/" not in full or full in models:
                return
            name = full.split("/", 1)[1]
            provider_id = full.split("/", 1)[0]
            models[full] = ModelChoice(
                model=full, provider=provider_id, name=name, key_set=key_set,
                source=source, stale=stale, current=full == current,
                favorite=full in favorites,
                recent=(recent.index(full) + 1 if full in recent else 0))

        now = time.time()
        for spec in specs:
            if provider and spec.id != provider:
                continue
            key_set = bool(self.key_for(spec) or (
                current.partition("/")[0] == spec.id and getattr(self.config, "api_key", None)))
            for name in BUNDLED_MODELS.get(spec.id, ()):
                add(f"{spec.id}/{name}", key_set, "bundled")
            if not self.is_connected(spec):
                continue
            entry = _cache_entry(self.cache.get(spec.id), now)
            cached = list(entry["models"]) if entry else []
            at = entry["at"] if entry else 0.0
            age = now - at
            live_fresh = bool(cached) and at > 0 and age <= ttl
            for name in spec.models:
                add(f"{spec.id}/{name}", key_set, "discovered",
                    stale=not live_fresh)
            for name in cached:
                add(f"{spec.id}/{name}", key_set, "live", stale=not live_fresh)
        return sorted(models.values(), key=self._sort_key)

    def _sort_key(self, choice: ModelChoice) -> tuple:
        provider_rank = (ORDER.index(choice.provider)
                         if choice.provider in ORDER else len(ORDER))
        return (0 if choice.current else 1,
                0 if choice.favorite else 1,
                choice.recent or 99,
                provider_rank, choice.name.lower())

    def resolve(self, query: str) -> tuple[ModelChoice | None, list[ModelChoice]]:
        text = str(query or "").strip()
        choices = self.choices()
        if not text:
            return None, choices
        lowered = text.lower()
        exact = [choice for choice in choices
                 if choice.model.lower() == lowered
                 or choice.model.split("/", 1)[-1].lower() == lowered]
        if exact:
            return exact[0], []
        candidates = [choice for choice in choices
                      if lowered in choice.model.lower()
                      or lowered in choice.provider.lower()
                      or lowered in choice.name.lower()
                      or lowered in model_label(choice.model).lower()
                      or lowered in provider_label(choice.provider).lower()]
        if len(candidates) == 1:
            return candidates[0], []
        return None, candidates

    def apply(self, choice: ModelChoice) -> str:
        self.record(choice.model)
        return choice.model

    def require(self, query: str, *, setting: str = "model") -> str:
        choice, candidates = self.resolve(query)
        if choice is not None:
            return choice.model
        if candidates:
            raise ValueError(f"ambiguous {setting}; choose one of: "
                             + ", ".join(item.model for item in candidates[:8]))
        raise ValueError(f"{setting} is not available. Use /connect or `ember connect` "
                         "to add a provider, then select one of its discovered models.")

    def configured(self, model: str | None = None):
        """Validate normal CLI/TUI entry before any inference or fallback."""
        route = self.require(model or self.config.model)
        cfg = self.config.for_model(route)
        provider = route.partition("/")[0]
        spec = next(spec for spec in provider_specs(cfg) if spec.id == provider)
        if cfg.base_url and cfg.base_url.rstrip("/") != spec.base_url.rstrip("/"):
            raise ValueError("LLM_BASE_URL cannot replace the selected provider's endpoint. "
                             "Connect a custom provider instead.")
        fallbacks = [self.require(value, setting="fallback model")
                     for value in cfg.fallback_models]
        return replace(cfg, fallback_models=fallbacks)
