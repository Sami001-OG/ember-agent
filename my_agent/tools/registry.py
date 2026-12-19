"""Tool registry with runtime context, schemas, and toolsets."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable

from ..config import Config

ToolHandler = Callable[..., str]


@dataclass
class ToolContext:
    config: Config
    session: Any = None
    memory: Any = None
    todos: Any = None
    processes: Any = None
    skills: Any = None
    checkpoints: Any = None
    verify: Any = None
    goals: Any = None
    tasks: Any = None
    worktrees: Any = None
    timeouts: Any = None
    mcp: Any = None
    task_state: Any = None
    read_cache: dict[str, Any] | None = None
    verify_cache: dict[str, Any] | None = None
    ask_user: Callable[[str, list[str] | None], str] | None = None
    emit: Callable[[str, dict[str, Any]], None] | None = None
    cancelled: Callable[[], bool] | None = None
    # Hierarchical activity/lineage for subagents, shell and background work.
    lineage: Any = None
    activity_hub: Any = None
    subagents: Any = None
    inject_note: Callable[[str], None] | None = None


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    risk: str = "low"          # low | medium | high
    toolset: str = "core"      # core | web | intel
    read_only: bool = False
    requires_env: tuple[str, ...] = field(default_factory=tuple)

    def available(self) -> bool:
        return all(os.getenv(name) for name in self.requires_env)

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


_REGISTRY: dict[str, Tool] = {}
_ORIGINS: dict[str, str] = {}
_REVISION = 0


def revision() -> int:
    """Monotonic generation for schema caches.

    Every registration or removal changes the catalogue. Callers that cache
    serialized schemas compare this value instead of assuming that a stable
    tool-name set implies stable definitions.
    """
    return _REVISION


def register(tool: Tool, override: bool = False) -> None:
    global _REVISION
    existing = _REGISTRY.get(tool.name)
    if (existing is not None and not override
            and _ORIGINS.get(tool.name, existing.toolset) != tool.toolset):
        # Never let a plugin silently replace a built-in from another toolset.
        return
    _REGISTRY[tool.name] = tool
    _ORIGINS[tool.name] = tool.toolset
    _REVISION += 1


def unregister(name: str) -> None:
    global _REVISION
    if name in _REGISTRY:
        _REVISION += 1
    _REGISTRY.pop(name, None)
    _ORIGINS.pop(name, None)


def get(name: str) -> Tool | None:
    return _REGISTRY.get(name)


def all_tools() -> list[Tool]:
    return sorted(_REGISTRY.values(), key=lambda t: t.name)


def enabled(toolsets: set[str] | None = None) -> list[Tool]:
    """Tools that are both enabled by toolset and available in this environment."""
    tools = all_tools()
    if toolsets is not None and "all" not in toolsets:
        tools = [t for t in tools if t.toolset in toolsets]
    return [t for t in tools if t.available()]


def schemas(toolsets: set[str] | None = None,
            config: Config | None = None) -> list[dict[str, Any]]:
    tools = enabled(toolsets)
    if config is not None and getattr(config, "tool_catalog_mode", "all") == "deferred":
        from .catalog import DIRECT_TOOLS
        tools = [t for t in tools if t.name in DIRECT_TOOLS]
    return [t.schema() for t in tools]


def tools_for(toolsets: set[str] | None = None) -> list[Tool]:
    return enabled(toolsets)
