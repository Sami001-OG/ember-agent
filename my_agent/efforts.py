"""Dynamic reasoning-effort capabilities from the public models.dev catalog.

Providers' own /models endpoints often expose only ``reasoning: true``.
models.dev publishes ``reasoning_options`` with exact effort values; fetch it
when the model catalog refreshes, but keep the last good copy for offline use.

Lookup contract (``levels_for``):

* ``None`` -- unknown: no catalog has been fetched and the route is not a
  verified bundled model. Callers (``llm.effort_support``) may then apply
  their provider/model fallbacks.
* ``set()`` -- known no effort: the catalog explicitly says ``reasoning`` is
  false or offers no ``effort``-typed option for this model, or a fetched
  catalog has no usable entry. Callers must not substitute a guess.
* a non-empty set -- the exact levels for the queried route.

Exact model/provider entries always outrank family/version-stripped and
bare-id fuzzy matches, and verified offline levels for an exact route
outrank global cross-provider listings. Explicit unsupported entries are
stored separately from positive levels so they block those fallbacks
without appearing in ``parse_catalog`` (which stays a positive-levels-only
map). The verified TokenRouter 1017 free route never exposes ``none``; the verified
TokenRouter 1214 free route accepts exactly ``none``/``low``/``high``/``max``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

URL = "https://models.dev/api.json"
CACHE_TTL = 6 * 60 * 60
_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_LEVEL_SET = set(_LEVELS)

# Verified exact-model levels usable before/without a fetched catalog.
# These are level tables only; they register no selectable models.
# NIM entries are the bundled-route levels from the verified catalog.
# The live catalog lists Lightning with a toggle-only reasoning option;
# its verified profiles still apply (the llm layer maps them through
# NIM's thinking_token_budget), so toggle-only/no-effort listings for a
# verified model never mark that route unsupported.
# Direct DeepSeek entries follow the official thinking-mode guide
# (api-docs.deepseek.com/guides/thinking_mode): reasoning_effort accepts
# low/high/max and thinking can be disabled, advertised here as "none"
# (the llm layer owns that custom encoding). Gateways serving models with
# the same bare ids must use catalog entries instead.
_DEEPSEEK_DIRECT = frozenset(("none", "low", "high", "max"))
# TokenRouter's DeepSeek V4.1 Flash 1214 free route accepts exactly
# none/low/high/max (live 400 evidence); unlike the 1017 build it does accept
# "none". Any catalog result for that route is intersected with these levels so
# a provider-scoped listing can never re-introduce a rejected level.
_TOKENROUTER_1214_MODEL = "deepseek/deepseek-v4.1-flash-1214-free"
_TOKENROUTER_1214 = frozenset(("none", "low", "high", "max"))
_VERIFIED_LEVELS: dict[str, dict[str, frozenset[str]]] = {
    "nvidia": {
        "nvidia/nemotron-3.5-lightning-30b-a3b": frozenset(
            ("none", "low", "medium", "high")),
        "nemotron-3.5-lightning-30b-a3b": frozenset(
            ("none", "low", "medium", "high")),
        "nvidia/nemotron-3-ultra-550b-a55b": frozenset(
            ("none", "medium", "high")),
        "nemotron-3-ultra-550b-a55b": frozenset(("none", "medium", "high")),
    },
    "deepseek": {
        "deepseek-flash": _DEEPSEEK_DIRECT,
        "deepseek/deepseek-flash": _DEEPSEEK_DIRECT,
        "deepseek-v4-pro": _DEEPSEEK_DIRECT,
        "deepseek/deepseek-v4-pro": _DEEPSEEK_DIRECT,
    },
    # OpenCode Zen's own /models lists the free 1214 build at low/high/max.
    "opencode": {
        "deepseek-v4.1-flash-free": frozenset(("low", "high", "max")),
    },
    "tokenrouter": {
        _TOKENROUTER_1214_MODEL: _TOKENROUTER_1214,
        _TOKENROUTER_1214_MODEL.rsplit("/", 1)[-1]: _TOKENROUTER_1214,
    },
}

# The verified TokenRouter free 1017 route rejects "none" even when a catalog
# advertises it (see llm.TOKENROUTER_CACHE_TESTED_MODEL; kept as a literal
# here to avoid a circular import). Its levels never include "none".
_TOKENROUTER_FREE_MODEL = "deepseek/deepseek-v4.1-flash-1017-free"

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


def _read_checked(path: Path) -> tuple[dict[str, Any], bool]:
    """Read a catalog file; the flag is False on a transient OS read error.

    A missing file is a stable empty catalog (its stat identity is None) and
    malformed content is a stable on-disk state; callers cache both keyed by
    the file's stat identity. Other OS errors may clear without the file
    changing, so those must never be cached.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, True
    except OSError:
        return {}, False
    except ValueError:
        return {}, True
    return (data if isinstance(data, dict) else {}), True


def _read(path: Path) -> dict[str, Any]:
    return _read_checked(path)[0]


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


def _present_levels(values: Any) -> set[str] | None:
    """Levels for a cache entry, or None when the entry is absent/corrupt.

    An empty list is a present entry with no levels (explicit unsupported in
    hand-written/older caches), not a missing entry.
    """
    if not isinstance(values, list):
        return None
    return {str(item) for item in values}


def _key_set(value: Any) -> set[str]:
    if isinstance(value, list):
        return {str(item).lower() for item in value
                if isinstance(item, str) and item}
    if isinstance(value, dict):
        return {str(item).lower() for item in value if item}
    return set()


def _unsupported_maps(data: Any) -> tuple[dict[str, set[str]], set[str]]:
    """Explicit-unsupported maps from a cache, tolerating older shapes."""
    raw = data.get("unsupported") if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        return {}, set()
    providers: dict[str, set[str]] = {}
    raw_providers = raw.get("providers")
    if isinstance(raw_providers, dict):
        for pid, keys in raw_providers.items():
            providers[str(pid).lower()] = _key_set(keys)
    return providers, _key_set(raw.get("models"))


def _verified_levels(provider: str, model_name: str) -> set[str] | None:
    """Offline verified levels for an exact route, or None when unverified."""
    raw_provider = str(provider or "").strip().lower()
    canonical = PROVIDER_ALIASES.get(raw_provider, raw_provider)
    table = _VERIFIED_LEVELS.get(canonical)
    if not table:
        return None
    name = str(model_name or "").strip().lower()
    if not name:
        return None
    forms = [name]
    if name.startswith("nim/"):
        forms.append(name[len("nim/"):])
    forms.append(name.rsplit("/", 1)[-1])
    for form in forms:
        levels = table.get(form)
        if levels is not None:
            return set(levels)
    return None


def _detail(data: Any) -> dict[str, dict]:
    """Provider/global positive levels plus explicit-unsupported key lists.

    A model is positively listed only when ``reasoning`` is true and an
    ``effort``-typed option yields valid levels; values under any other
    option type are never reinterpreted as effort levels. Explicit
    unsupported means ``reasoning`` is false, or reasoning is true but no
    effort-typed option yields levels. A missing/non-boolean ``reasoning``
    flag is unknown and recorded in neither map. Within one scope a
    positive listing wins over a contradictory unsupported listing (the
    same most-common/widest rule ``_combined`` applies to disjoint sets).

    Two verified-route exceptions, both driven by a ``toggle`` option
    (thinking on/off) that a known adapter can map: for a verified model
    a toggle alongside effort values also yields ``none`` (disabled),
    and a reasoning model with no effort values at all (e.g. Lightning's
    toggle-only listing) is recorded in neither map, so the verified
    offline levels apply instead of an unsupported verdict.
    """
    empty = {"providers": {}, "models": {},
             "unsupported": {"providers": {}, "models": []}}
    if not isinstance(data, dict):
        return empty
    providers: dict[str, dict[str, list[frozenset[str]]]] = {}
    groups: dict[str, list[frozenset[str]]] = {}
    unsupported_providers: dict[str, set[str]] = {}
    unsupported_models: set[str] = set()
    for pid, provider in data.items():
        if not isinstance(provider, dict):
            continue
        models = provider.get("models")
        if not isinstance(models, dict):
            continue
        pid_key = str(pid).lower()
        scope = providers.setdefault(pid_key, {})
        for model in models.values():
            if not isinstance(model, dict):
                continue
            reasoning = model.get("reasoning")
            if reasoning is not True and reasoning is not False:
                continue
            found: set[str] = set()
            has_toggle = False
            options = model.get("reasoning_options")
            if isinstance(options, list):
                for option in options:
                    if not isinstance(option, dict):
                        continue
                    if option.get("type") == "effort":
                        found |= _levels(option.get("values"))
                    elif option.get("type") == "toggle":
                        has_toggle = True
            full = str(model.get("id") or "").lower()
            canonical = str(model.get("canonical_model_id") or "").lower()
            keys = {full, canonical, full.rsplit("/", 1)[-1],
                    canonical.rsplit("/", 1)[-1]}
            keys.discard("")
            verified = (_verified_levels(pid_key, full) is not None
                        or _verified_levels(pid_key, canonical) is not None)
            if reasoning is True and found:
                if has_toggle and verified:
                    found.add("none")
                frozen = frozenset(found)
                for key in keys:
                    scope.setdefault(key, []).append(frozen)
                    groups.setdefault(key, []).append(frozen)
            elif reasoning is True and verified:
                # Toggle-only/no-effort listing for a verified model: the
                # adapter maps Ember profiles itself, so record neither a
                # positive listing nor an unsupported verdict.
                continue
            else:
                unsupported_providers.setdefault(pid_key, set()).update(keys)
                unsupported_models.update(keys)
    combined_providers = {
        pid: {key: _combined(items) for key, items in scope.items()}
        for pid, scope in providers.items()
    }
    combined_models = {key: _combined(items) for key, items in groups.items()}
    clean_providers = {
        pid: sorted(keys - set(combined_providers.get(pid, {})))
        for pid, keys in unsupported_providers.items()
    }
    return {
        "providers": combined_providers,
        "models": combined_models,
        "unsupported": {
            "providers": {pid: keys for pid, keys in clean_providers.items()
                          if keys},
            "models": sorted(unsupported_models - set(combined_models)),
        },
    }


def _detail_has_entries(detail: Any) -> bool:
    if not isinstance(detail, dict):
        return False
    unsupported = detail.get("unsupported")
    if not isinstance(unsupported, dict):
        unsupported = {}
    return bool(detail.get("models") or detail.get("providers")
                or unsupported.get("models") or unsupported.get("providers"))


def parse_catalog(data: Any) -> dict[str, list[str]]:
    """Extract the global model -> exact effort levels map.

    Positive levels only: explicitly unsupported models are omitted here
    and distinguished via the cache's ``unsupported`` section instead.
    """
    return _detail(data)["models"]


def _usable_catalog(data: dict[str, Any]) -> dict[str, Any]:
    # Older caches carry only "models"; accept any section our writer emits
    # so a catalog of only explicit-unsupported models still loads.
    if any(isinstance(data.get(key), dict)
           for key in ("models", "providers", "unsupported")):
        return data
    return {}


def _load_path(path: Path) -> tuple[dict[str, Any], bool]:
    data, readable = _read_checked(path)
    return _usable_catalog(data), readable


def load(config: Any) -> dict[str, Any]:
    return _load_path(cache_path(config))[0]


# Repeated lookups are hot: the shipped catalog is a couple of megabytes and
# every uncached call pays a JSON read. Reuse computed levels per process,
# keyed by the catalog file's resolved path, its stat identity (so an atomic
# replace, rewrite, deletion, or reappearance invalidates), the route, and
# the active loader (so a patched ``load`` is never served another loader's
# result). Only level sets are kept -- never catalog contents or config -- and
# values are frozen, copied out per call. Results produced across a read error
# or a file change during the read are returned but not cached.
_LOAD = load
_REUSE_MAX = 512
_REUSE_MISSING = object()
_reuse_lock = threading.Lock()
_reuse: OrderedDict[tuple, frozenset[str] | None] = OrderedDict()


def _resolved_path(path: Path) -> str:
    try:
        return str(path.resolve())
    except (OSError, ValueError, RuntimeError):
        return str(path)


def _stat_identity(path: Path) -> tuple | None:
    try:
        info = path.stat()
    except (OSError, ValueError):
        return None
    return (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns,
            info.st_size)


def _reset_reuse_cache() -> None:
    """Drop the per-process lookup reuse (tests, or after a state reset)."""
    with _reuse_lock:
        _reuse.clear()


def _name_candidates(model_name: str) -> tuple[list[str], bool]:
    """(exact-first candidate names, is_free_alias) for a model id.

    Order is exact id, then the un-free id, then the stable family with a
    trailing version number stripped. Free aliases are often versioned
    gateway wrappers, so callers treat the un-free/family tiers specially
    (see ``levels_for``) -- but an exact free entry still wins outright.
    """
    name = str(model_name or "").strip().lower()
    if not name:
        return [], False
    unfree = re.sub(r"(?::free|-free)$", "", name)
    is_free = unfree != name
    family = re.sub(r"-\d{3,4}$", "", unfree if is_free else name)
    candidates = list(dict.fromkeys(
        item for item in (name, unfree, family) if item))
    return candidates, is_free


def _names(model_name: str) -> list[str]:
    return _name_candidates(model_name)[0]


def _levels_for_data(data: Any, provider: str,
                     model_name: str) -> set[str] | None:
    """Exact levels for a route against loaded catalog data; see the module
    docstring for the contract.

    Precedence, highest first:

    1. exact model id, provider-scoped (queried provider id, then its
       models.dev alias). A positive entry wins; an explicit unsupported
       entry returns ``set()`` and blocks every lower tier.
    2. verified offline levels for an exact route (bundled NIM models and
       the direct DeepSeek models). These outrank global entries, so a
       cross-provider global listing can never replace the verified
       levels for the NIM/DeepSeek-direct route itself.
    3. exact model id, global. An explicit unsupported entry returns
       ``set()`` and blocks the fuzzy tiers below.
    4. free-alias tiers: with no exact free entry, the family id is tried
       before the un-free id, per scope (provider first, then global) --
       the historical candidate order. The global un-free entry is itself
       an intersection across every provider listing that id, so
       intersecting it again with the family entry would collapse the
       verified free route to a single level. An explicit unsupported
       alias in that scope returns ``set()``.
    5. family id (version suffix stripped), provider-scoped then global.
    6. legacy bare-id suffix match over qualified global keys, only when
       every matching key agrees.

    A fetched catalog with no deciding entry returns ``set()``; with no
    catalog at all (and no verified route) the result is ``None``.
    """
    providers = data.get("providers") if isinstance(
        data.get("providers"), dict) else {}
    global_models = data.get("models") if isinstance(
        data.get("models"), dict) else {}
    unsupported_providers, unsupported_models = _unsupported_maps(data)
    unsupported_raw = data.get("unsupported")
    catalog_present = bool(
        global_models or providers
        or (isinstance(unsupported_raw, dict)
            and (unsupported_raw.get("models")
                 or unsupported_raw.get("providers"))))
    candidates, is_free = _name_candidates(model_name)
    if not candidates:
        return set() if catalog_present else None

    raw_provider = str(provider or "").strip().lower()
    pid_candidates = list(dict.fromkeys(
        item for item in (raw_provider,
                          PROVIDER_ALIASES.get(raw_provider, raw_provider))
        if item))

    def scoped_lookup(name: str) -> set[str] | None:
        for pid in pid_candidates:
            scoped = providers.get(pid)
            if isinstance(scoped, dict):
                result = _present_levels(scoped.get(name))
                if result is not None:
                    return result
            if name in unsupported_providers.get(pid, set()):
                return set()
        return None

    def global_lookup(name: str) -> set[str] | None:
        result = _present_levels(global_models.get(name))
        if result is not None:
            return result
        if name in unsupported_models:
            return set()
        return None

    def lookup(name: str) -> set[str] | None:
        """Provider-scoped then global entry for one name; None if absent."""
        result = scoped_lookup(name)
        if result is not None:
            return result
        return global_lookup(name)

    exact = scoped_lookup(candidates[0])
    if exact is not None:
        return exact

    verified = _verified_levels(raw_provider, candidates[0])
    if verified is not None:
        return verified

    exact = global_lookup(candidates[0])
    if exact is not None:
        return exact

    if is_free and len(candidates) > 1:
        # Historical order: stable family first, then the un-free id.
        aliases = list(reversed(candidates[1:]))
        scopes: list[tuple[dict, set[str]]] = []
        for pid in pid_candidates:
            scoped = providers.get(pid)
            if isinstance(scoped, dict):
                scopes.append((scoped,
                               unsupported_providers.get(pid, set())))
        scopes.append((global_models, unsupported_models))
        for mapping, unsupported in scopes:
            for alias in aliases:
                result = _present_levels(mapping.get(alias))
                if result is not None:
                    return result
                if alias in unsupported:
                    return set()

    for alias in candidates[1:]:
        result = lookup(alias)
        if result is not None:
            return result

    # Older caches may contain only provider-qualified keys. Accept a bare
    # lookup when every matching qualified key agrees. The bare source is
    # the family id for free aliases and the exact id otherwise, matching
    # the historical candidate order for such caches.
    primary = candidates[-1] if is_free else candidates[0]
    bare = primary.rsplit("/", 1)[-1]
    matches = {
        frozenset(str(item) for item in values)
        for key, values in global_models.items()
        if isinstance(key, str) and key.rsplit("/", 1)[-1] == bare
        and isinstance(values, list)
    }
    if len(matches) == 1:
        return set(next(iter(matches)))
    return set() if catalog_present else None


def _levels_for_route(config: Any, provider: str,
                      model_name: str) -> set[str] | None:
    return _levels_for_data(load(config), provider, model_name)


def levels_for(config: Any, provider: str, model_name: str) -> set[str] | None:
    """Exact levels for a route (see ``_levels_for_data`` for precedence).

    Results are reused per process while the catalog file, route, and loader
    are unchanged; each call still gets its own mutable set, and a missing
    catalog stays ``None`` rather than becoming an empty set. Results from a
    transient read error or a file that changed during the read are returned
    but not stored.

    The verified TokenRouter 1017 free route rejects ``none`` even when a
    catalog advertises it, so that level is stripped for that exact route
    regardless of which tier produced it. The verified TokenRouter 1214 free
    route accepts exactly ``none``/``low``/``high``/``max``, so any non-None
    result for that route (including provider-scoped exact catalog listings)
    is intersected with those levels; explicit unsupported stays ``set()``.
    """
    path = cache_path(config)
    before = _stat_identity(path)
    loader = load
    key = None
    try:
        hash(loader)
    except TypeError:
        pass
    else:
        key = (_resolved_path(path), before,
               str(provider or "").strip().lower(),
               str(model_name or "").strip().lower(), loader)
        with _reuse_lock:
            cached = _reuse.get(key, _REUSE_MISSING)
            if cached is not _REUSE_MISSING:
                _reuse.move_to_end(key)
                return None if cached is None else set(cached)
    if loader is _LOAD:
        data, readable = _load_path(path)
    else:
        data = loader(config)
        readable = True
    stable = readable and _stat_identity(path) == before
    result = _levels_for_data(data, provider, model_name)
    if str(provider or "").strip().lower() == "tokenrouter":
        name = str(model_name or "").strip().lower()
        bare = name.rsplit("/", 1)[-1]
        if name == _TOKENROUTER_FREE_MODEL or \
                bare == _TOKENROUTER_FREE_MODEL.rsplit("/", 1)[-1]:
            # Fresh sessions may have no catalog yet. Do not fall through
            # to provider-wide levels that this particular route rejects.
            if result is None:
                result = {"low", "high", "max"}
            else:
                result.discard("none")
        elif name == _TOKENROUTER_1214_MODEL or \
                bare == _TOKENROUTER_1214_MODEL.rsplit("/", 1)[-1]:
            # A provider-scoped exact catalog listing outranks the verified
            # table, but cannot add levels this route rejects. An explicit
            # unsupported set() stays empty.
            if result is not None:
                result &= _TOKENROUTER_1214
    if key is not None and stable:
        with _reuse_lock:
            _reuse[key] = None if result is None else frozenset(result)
            _reuse.move_to_end(key)
            while len(_reuse) > _REUSE_MAX:
                _reuse.popitem(last=False)
    return result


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
    if not _detail_has_entries(detail):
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
