"""Provider credentials stored outside config files.

Keys are kept in ``~/.config/ember/auth.json`` (mode 600) or
``EMBER_AUTH_FILE``. They are never printed by commands; tools treat the file
as sensitive.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path.home() / ".config" / "ember" / "auth.json"


def path() -> Path:
    return Path(os.getenv("EMBER_AUTH_FILE") or DEFAULT_PATH).expanduser()


class AuthStore:
    def __init__(self, file: Path | None = None) -> None:
        self.path = Path(file) if file else path()
        self.entries: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        if isinstance(data, dict):
            for name, entry in data.items():
                if isinstance(entry, dict) and isinstance(entry.get("key"), str):
                    self.entries[str(name)] = entry
                elif isinstance(entry, str) and entry:
                    self.entries[str(name)] = {"key": entry}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.entries, indent=2, sort_keys=True)
        temp = self.path.with_name(
            f"{self.path.name}.{__import__('uuid').uuid4().hex[:8]}.tmp")
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self.path)
            os.chmod(self.path, 0o600)
        finally:
            if temp.exists():
                try:
                    temp.unlink()
                except OSError:
                    pass

    def get(self, provider: str) -> str:
        entry = self.entries.get(str(provider)) or {}
        return str(entry.get("key") or "")

    def set(self, provider: str, key: str, kind: str = "api_key") -> None:
        key = str(key or "").strip()
        if not key:
            raise ValueError("API key is empty")
        self.entries[str(provider)] = {
            "key": key, "kind": kind,
            "added": datetime.now(timezone.utc).isoformat(),
        }
        self._save()

    def remove(self, provider: str) -> bool:
        if str(provider) not in self.entries:
            return False
        self.entries.pop(str(provider), None)
        self._save()
        return True

    def connected(self, provider: str) -> bool:
        return bool(self.get(provider))

    def enrolled(self, provider: str) -> bool:
        entry = self.entries.get(provider) or {}
        return bool(entry.get("key") or entry.get("kind") in {"local", "environment"})

    def enroll_without_key(self, provider: str, *, local: bool) -> None:
        """Remember explicit connect for local or environment-authenticated providers."""
        if self.get(provider):
            return
        self.entries[provider] = {"key": "", "kind": "local" if local else "environment"}
        self._save()
