"""Custom OpenAI-compatible providers with automatic model discovery."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .tools.common import redact

logger = logging.getLogger(__name__)

# Models that cannot serve ordinary chat/tool calls.
UNUSABLE_HINTS = (
    "embed", "embedding", "rerank", "whisper", "transcribe", "tts", "audio",
    "image", "vision-only", "moderation", "video", "ocr", "reward", "judge",
)


def usable_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return not any(hint in lowered for hint in UNUSABLE_HINTS)


def reserved_name(name: str) -> bool:
    """Built-in provider routes cannot be replaced by a custom endpoint."""
    from .llm import OPENAI_COMPATIBLE

    return str(name).lower() in {key.lower() for key in OPENAI_COMPATIBLE} | {"anthropic"}


@dataclass
class Endpoint:
    name: str
    base_url: str
    api_key_env: str = ""
    api_key: str = ""
    kind: str = "openai"  # openai | anthropic
    models: list[str] = field(default_factory=list)
    fetched_at: float = 0.0

    def key(self) -> str:
        if self.api_key:
            return self.api_key
        if self.api_key_env and os.getenv(self.api_key_env):
            return os.getenv(self.api_key_env, "")
        from .auth import AuthStore
        return AuthStore().get(self.name)

    def as_dict(self, reveal_key: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name, "base_url": self.base_url,
            "api_key_env": self.api_key_env,
            "kind": self.kind, "key_set": bool(self.key()),
            "models": self.models,
        }
        if reveal_key:
            data["api_key"] = self.api_key
        return data


class ProviderCatalog:
    def __init__(self, config: Any) -> None:
        self.config = config
        path = getattr(config, "custom_models_file", None)
        self.path = Path(path) if path else Path(config.workdir) / "custom_models.json"
        self.ttl = int(getattr(config, "model_cache_ttl", 3600) or 3600)
        cache_path = Path(config.session_dir) / "model_cache.json"
        self.cache_path = cache_path
        self.endpoints: dict[str, Endpoint] = {}
        self._load()
        self._load_cache()

    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                entries = data.get("endpoints", data) if isinstance(data, dict) else data
                for item in entries or []:
                    if isinstance(item, dict) and item.get("name") and item.get("base_url"):
                        name = str(item["name"]).strip()
                        if reserved_name(name):
                            logger.warning(
                                "ignoring saved custom endpoint %r: reserved provider name", name)
                            continue
                        self.endpoints[name] = Endpoint(
                            name=name,
                            base_url=str(item["base_url"]).rstrip("/"),
                            api_key_env=str(item.get("api_key_env") or ""),
                            api_key=str(item.get("api_key") or ""),
                            kind=str(item.get("kind") or item.get("type") or "openai"),
                        )
            except (json.JSONDecodeError, OSError, TypeError):
                pass
        raw = os.getenv("LLM_CUSTOM_ENDPOINTS", "")
        if raw:
            try:
                for item in json.loads(raw):
                    if isinstance(item, dict) and item.get("name") and item.get("base_url"):
                        name = str(item["name"]).strip()
                        if reserved_name(name):
                            logger.warning(
                                "ignoring inline custom endpoint %r: reserved provider name", name)
                            continue
                        self.endpoints[name] = Endpoint(
                            name=name,
                            base_url=str(item["base_url"]).rstrip("/"),
                            api_key_env=str(item.get("api_key_env") or ""),
                            api_key=str(item.get("api_key") or ""),
                            kind=str(item.get("kind") or item.get("type") or "openai"),
                        )
            except (json.JSONDecodeError, TypeError):
                pass
        single_url = os.getenv("LLM_CUSTOM_BASE_URL", "")
        if single_url:
            self.endpoints["custom"] = Endpoint(
                name="custom", base_url=single_url.rstrip("/"),
                api_key=str(os.getenv("LLM_CUSTOM_API_KEY", "") or ""),
                api_key_env="LLM_CUSTOM_API_KEY",
                kind=os.getenv("LLM_CUSTOM_TYPE", "openai").lower(),
            )

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"endpoints": [
            {k: v for k, v in endpoint.as_dict().items()
             if k in {"name", "base_url", "api_key_env", "kind"}}
            for endpoint in self.endpoints.values()
        ]}
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        try:
            import os
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            for name, entry in (data or {}).items():
                endpoint = self.endpoints.get(name)
                if endpoint and isinstance(entry, dict):
                    endpoint.models = list(entry.get("models") or [])
                    endpoint.fetched_at = float(entry.get("fetched_at") or 0)
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            pass

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {name: {"models": ep.models, "fetched_at": ep.fetched_at}
                   for name, ep in self.endpoints.items()}
        self.cache_path.write_text(json.dumps(payload, ensure_ascii=False),
                                   encoding="utf-8")

    # ------------------------------------------------------------------ #
    def add(self, name: str, base_url: str, api_key_env: str = "",
            api_key: str = "", kind: str = "openai") -> Endpoint:
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in {".", ".."}:
            raise ValueError("endpoint name may use only letters, digits, '.', '_' and '-'")
        if reserved_name(name):
            raise ValueError(f"'{name}' is a built-in provider; choose another name")
        endpoint = Endpoint(name=name, base_url=base_url.strip().rstrip("/"),
                            api_key_env=api_key_env.strip(), api_key=api_key.strip(),
                            kind=kind if kind in {"openai", "anthropic"} else "openai")
        self.endpoints[endpoint.name] = endpoint
        self._save()
        return endpoint

    def remove(self, name: str) -> bool:
        if name not in self.endpoints:
            return False
        del self.endpoints[name]
        self._save()
        return True

    def fetch(self, name: str, force: bool = False) -> tuple[list[str], str]:
        endpoint = self.endpoints.get(name)
        if endpoint is None:
            return [], f"No custom endpoint named {name}"
        now = time.time()
        if not force and endpoint.models and now - endpoint.fetched_at < self.ttl:
            return list(endpoint.models), ""
        headers = {"Accept": "application/json"}
        key = endpoint.key()
        if endpoint.kind == "anthropic":
            headers["anthropic-version"] = "2023-06-01"
            if key:
                headers["x-api-key"] = key
        elif key:
            headers["Authorization"] = f"Bearer {key}"
        try:
            data: dict[str, Any] | None = None
            last_status = 0
            with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0),
                              follow_redirects=False) as client:
                for path in ("/models", "/v1/models"):
                    if endpoint.base_url.endswith("/v1") and path == "/v1/models":
                        continue
                    response = client.get(f"{endpoint.base_url}{path}", headers=headers)
                    last_status = response.status_code
                    if response.status_code == 200:
                        data = response.json()
                        break
            if data is None:
                return [], f"model list unavailable (HTTP {last_status or 'error'})"
            ids = []
            for item in (data.get("data") or []):
                if isinstance(item, dict):
                    model_id = item.get("id") or item.get("name")
                    if model_id:
                        ids.append(model_id)
            models = sorted({str(model) for model in ids if usable_model(str(model))})
            if not models:
                return [], "model list was empty; keeping the cached list"
            endpoint.models = models
            endpoint.fetched_at = now
            self._save_cache()
            return list(models), ""
        except Exception as exc:  # noqa: BLE001
            return [], f"{type(exc).__name__}: {redact(str(exc))}"

    def fetch_all(self, force: bool = False) -> dict[str, list[str]]:
        result = {}
        for name in self.endpoints:
            result[name], _ = self.fetch(name, force)
        return result

    def lookup(self, model_id: str) -> tuple[str, str]:
        """Resolve a model id or 'provider/model' to (full_model, endpoint_name)."""
        if "/" in model_id:
            provider, name = model_id.split("/", 1)
            if provider in self.endpoints:
                return model_id, provider
            return model_id, ""
        for endpoint in self.endpoints.values():
            if model_id in endpoint.models:
                return f"{endpoint.name}/{model_id}", endpoint.name
        return model_id, ""

    def rows(self) -> list[tuple[str, str, str, str, str]]:
        rows = []
        for endpoint in self.endpoints.values():
            rows.append((
                endpoint.name,
                endpoint.base_url,
                endpoint.kind,
                "set" if endpoint.key() else "missing",
                ", ".join(endpoint.models[:5]) or "not fetched",
            ))
        return rows
