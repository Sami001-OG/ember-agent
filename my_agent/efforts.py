"""Dynamic reasoning-effort capabilities from the public models.dev catalog.

Providers' own /models endpoints often expose only ``reasoning: true``.
models.dev publishes ``reasoning_options`` with exact effort values; fetch it
when the model catalog refreshes, but keep the last good copy for offline use.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

URL = "https://models.dev/api.json"
CACHE_TTL = 6 * 60 * 60
_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_LEVEL_SET = set(_LEVELS)

# Ember provider id -> models.dev provider id where they differ.
PROVIDER_ALIASES = {
    "nim": "nvidia",
    "nvidia": "nvidia",
    "gemini": "google",
    "google": "google",
    "zenmux-ai": "zenmux",
    "moonshot": "moonshotai",
    "moonshot-cn": "moonshotai-cn",
    "opencode-zen": "opencode",
    "qwen-oauth": "alibaba",
    "minimax-oauth": "minimax",
    "ollama-cloud": "ollama",
}


def _state_dir(config: Any) -> Path:
    base = Path(os.getenv("AGENT_STATE_DIR") or getattr(config, "state_dir", "")
                or config.session_dir.parent)
    base.mkdir(parents=True, exist_ok=True)
    return base


def cache_path(config: Any) -> Path:
    return _state_dir(config) / "effort_catalog.json"


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(path: Path, data: dict[str, Any]) -> None:
    from .tools.common import atomic_write_text

    atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True))


def _levels(value: Any) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {str(item).lower() for item in value
            if str(item).lower() in _LEVEL_SET}


def _combined(options: list[frozenset[str]]) -> list[str]:
    """Prefer the intersection so a gateway never advertises an invalid level."""
    if not options:
        return []
    common = set(options[0])
    for item in options[1:]:
        common &= set(item)
    if common:
        chosen = common
    else:
        # Disjoint listings for one model are contradictory. The most common
        # set is safer than inventing a union, and ties prefer the widest.
        counts = Counter(options)
        chosen = set(max(counts, key=lambda item: (counts[item], len(item),
                                                  sorted(item))))
    return [item for item in _LEVELS if item in chosen]


def _detail(data: Any) -> dict[str, dict]:
    """Return provider-scoped and global model -> levels maps."""
    if not isinstance(data, dict):
        return {"providers": {}, "models": {}}
    providers: dict[str, dict[str, list[frozenset[str]]]] = {}
    groups: dict[str, list[frozenset[str]]] = {}
    for pid, provider in data.items():
        if not isinstance(provider, dict):
            continue
        models = provider.get("models")
        if not isinstance(models, dict):
            continue
        scope = providers.setdefault(str(pid).lower(), {})
        for model in models.values():
            if not isinstance(model, dict) or model.get("reasoning") is not True:
                continue
            found: set[str] = set()
            for option in model.get("reasoning_options") or []:
                if isinstance(option, dict) and option.get("type") == "effort":
                    found |= _levels(option.get("values"))
            if not found:
                continue
            frozen = frozenset(found)
            full = str(model.get("id") or "").lower()
            canonical = str(model.get("canonical_model_id") or "").lower()
            keys = {full, canonical, full.rsplit("/", 1)[-1],
                    canonical.rsplit("/", 1)[-1]}
            for key in keys:
                if key:
                    scope.setdefault(key, []).append(frozen)
                    groups.setdefault(key, []).append(frozen)
    return {
        "providers": {
            pid: {key: _combined(items) for key, items in scope.items()}
            for pid, scope in providers.items()
        },
        "models": {key: _combined(items) for key, items in groups.items()},
    }


def parse_catalog(data: Any) -> dict[str, list[str]]:
    """Extract the global model -> exact effort levels map."""
    return _detail(data)["models"]


def load(config: Any) -> dict[str, Any]:
    data = _read(cache_path(config))
    if isinstance(data.get("models"), dict):
        return data
    return {}


def _names(model_name: str) -> list[str]:
    name = str(model_name or "").strip().lower()
    if not name:
        return []
    names = [name]
    unfree = re.sub(r"(?::free|-free)$", "", name)
    if unfree != name:
        base = re.sub(r"-\d{3,4}$", "", unfree)
        # Free aliases are often versioned gateway wrappers. Start from the
        # stable family, then the versioned id, then the exact free id.
        names = [base, unfree, name]
    else:
        base = re.sub(r"-\d{3,4}$", "", name)
        if base != name:
            names.append(base)
    return list(dict.fromkeys(item for item in names if item))


def levels_for(config: Any, provider: str, model_name: str) -> set[str] | None:
    """Exact levels for a route, or None when no catalog has been fetched yet.

    An empty set means the catalog is present but has no exact entry, so callers
    must not substitute a provider-wide guess for that model.
    """
    data = load(config)
    providers = data.get("providers") or {}
    global_models = data.get("models") or {}
    if not global_models:
        return None
    names = _names(model_name)
    if not names:
        return set()
    pid = PROVIDER_ALIASES.get(str(provider or "").lower(),
                                str(provider or "").lower())
    scoped = providers.get(pid) or {}
    for name in names:
        values = scoped.get(name)
        if isinstance(values, list) and values:
            return {str(item) for item in values}
    for name in names:
        values = global_models.get(name)
        if isinstance(values, list) and values:
            return {str(item) for item in values}
    # Older caches may contain only provider-qualified keys. Accept a bare
    # lookup when every matching qualified key agrees.
    bare = names[0].rsplit("/", 1)[-1]
    matches = {
        frozenset(str(item) for item in values)
        for key, values in global_models.items()
        if key.rsplit("/", 1)[-1] == bare and isinstance(values, list) and values
    }
    return set(next(iter(matches))) if len(matches) == 1 else set()


def refresh(config: Any, timeout: float = 20.0) -> dict[str, Any]:
    """Fetch models.dev, reusing its ETag so unchanged catalogs cost a 304."""
    path = cache_path(config)
    cached = _read(path)
    headers = {"Accept": "application/json"}
    etag = cached.get("etag")
    if isinstance(etag, str) and etag:
        headers["If-None-Match"] = etag
    try:
        response = httpx.get(URL, headers=headers, timeout=timeout,
                             follow_redirects=False)
    except httpx.HTTPError as exc:
        logger.debug("models.dev refresh failed: %s", type(exc).__name__)
        return cached
    if response.status_code == 304:
        cached["at"] = time.time()
        _write(path, cached)
        return cached
    if response.status_code != 200:
        logger.debug("models.dev returned HTTP %s", response.status_code)
        return cached
    try:
        payload = response.json()
    except ValueError:
        return cached
    detail = _detail(payload)
    if not detail["models"]:
        return cached
    fresh = {"at": time.time(), "etag": response.headers.get("etag", ""),
             **detail}
    _write(path, fresh)
    return fresh


def refresh_if_stale(config: Any, ttl: float = CACHE_TTL) -> dict[str, Any]:
    cached = load(config)
    if os.getenv("EMBER_OFFLINE") == "1":
        return cached
    if cached and time.time() - float(cached.get("at") or 0) < ttl:
        return cached
    return refresh(config)
