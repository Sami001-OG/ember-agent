"""Atomic runtime snapshots and harness registry (OpenClaw-style run isolation)."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from .config import Config


@dataclass
class RuntimeSnapshot:
    """An immutable view of the settings that govern one agent run."""

    id: str
    created: str
    model: str
    provider: str
    toolsets: tuple[str, ...]
    autonomy_mode: str
    deny_tools: tuple[str, ...]
    danger_patterns: bool
    hooks: tuple[str, ...]

    @classmethod
    def capture(cls, config: Config) -> "RuntimeSnapshot":
        return cls(
            id=uuid.uuid4().hex[:12],
            created=time.strftime("%Y-%m-%d %H:%M:%S"),
            model=config.model,
            provider=config.model.split("/", 1)[0],
            toolsets=tuple(sorted(config.toolsets)),
            autonomy_mode=config.autonomy_mode,
            deny_tools=tuple(sorted(config.deny_tools)),
            danger_patterns=bool(getattr(config, "danger_patterns", True)),
            hooks=tuple(getattr(config, "hooks", []) or []),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            key: (list(value) if isinstance(value, tuple) else value)
            for key, value in self.__dict__.items()
        }

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), ensure_ascii=False, indent=2)


class HarnessRegistry:
    """Named runtimes; the built-in one is always available."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[..., Any]] = {}
        self._descriptions: dict[str, str] = {}

    def register(self, name: str, factory: Callable[..., Any],
                 description: str = "") -> None:
        self._factories[name] = factory
        self._descriptions[name] = description

    def get(self, name: str) -> Callable[..., Any] | None:
        return self._factories.get(name)

    def list(self) -> list[dict[str, str]]:
        return [{"id": name, "description": self._descriptions.get(name, "")}
                for name in sorted(self._factories)]


HARNESSES = HarnessRegistry()
