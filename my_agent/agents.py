"""Agent definitions: primary and subagent roles (OpenCode-style).

Built-ins mirror OpenCode's Build/Plan/General/Explore split.  Custom agents
are Markdown files with simple frontmatter under ``.ember/agents/*.md``
(project) and ``~/.config/ember/agents/*.md`` (user) or ``EMBER_AGENTS_DIR``.
Project agents override user agents; user agents override built-ins.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

VALID_MODES = {"primary", "subagent", "all"}
VALID_WORKSPACES = {"shared", "readonly", "worktree"}
VALID_CONTEXTS = {"isolated", "fork"}


def _csv(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple, set)):
        items = value
    else:
        text = str(value).strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        items = text.replace("\n", ",").split(",")
    result = []
    for item in items:
        cleaned = str(item).strip().strip("'\"").lower()
        if cleaned:
            result.append(cleaned)
    return tuple(result)


def _bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _int(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(str(value).strip()))
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, float(str(value).strip()))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class AgentDefinition:
    name: str
    description: str = ""
    mode: str = "subagent"  # primary | subagent | all
    hidden: bool = False
    model: str = ""  # explicit route; empty inherits current agent model
    effort: str = ""
    color: str = ""
    system_prompt: str = ""
    toolsets: tuple[str, ...] = ("core", "web")
    tools_allow: tuple[str, ...] = ()
    tools_deny: tuple[str, ...] = ()
    read_only: bool = False
    workspace: str = "shared"  # shared | readonly | worktree
    context: str = "isolated"  # isolated | fork
    background: bool = False
    max_steps: int = 10
    allowed_subagents: tuple[str, ...] = ("*",)
    token_budget: int = 0
    cost_budget: float = 0.0
    source: str = "builtin"

    def __post_init__(self) -> None:
        mode = str(self.mode or "subagent").lower()
        if mode not in VALID_MODES:
            mode = "subagent"
        workspace = str(self.workspace or "shared").lower()
        if workspace not in VALID_WORKSPACES:
            workspace = "shared"
        context = str(self.context or "isolated").lower()
        if context not in VALID_CONTEXTS:
            context = "isolated"
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "workspace", workspace)
        object.__setattr__(self, "context", context)
        object.__setattr__(self, "toolsets",
                           _csv(self.toolsets) or ("core", "web"))
        object.__setattr__(self, "tools_allow", _csv(self.tools_allow))
        object.__setattr__(self, "tools_deny", _csv(self.tools_deny))
        allowed_subagents = _csv(self.allowed_subagents)
        if allowed_subagents in {("none",), ("off",), ("no",), ("false",)}:
            allowed_subagents = ()
        object.__setattr__(self, "allowed_subagents", allowed_subagents)

    @property
    def can_be_primary(self) -> bool:
        return self.mode in {"primary", "all"}

    @property
    def can_be_subagent(self) -> bool:
        return self.mode in {"subagent", "all"}

    def permits_subagent(self, name: str) -> bool:
        if "*" in self.allowed_subagents:
            return True
        return str(name).lower() in self.allowed_subagents

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "description": self.description,
            "mode": self.mode, "hidden": self.hidden, "model": self.model,
            "effort": self.effort, "color": self.color,
            "toolsets": list(self.toolsets),
            "tools_allow": list(self.tools_allow),
            "tools_deny": list(self.tools_deny),
            "read_only": self.read_only, "workspace": self.workspace,
            "context": self.context, "background": self.background,
            "max_steps": self.max_steps,
            "allowed_subagents": list(self.allowed_subagents),
            "token_budget": self.token_budget,
            "cost_budget": self.cost_budget, "source": self.source,
        }


BUILTIN_AGENTS: tuple[AgentDefinition, ...] = (
    AgentDefinition(
        name="build",
        description="Default coding agent with workspace tools",
        mode="primary",
        toolsets=("core", "web", "intel"),
        workspace="shared",
        context="isolated",
        allowed_subagents=("*",),
    ),
    AgentDefinition(
        name="plan",
        description="Read-only planner: explores and plans without edits",
        mode="primary",
        read_only=True,
        toolsets=("core", "web", "intel"),
        workspace="readonly",
        context="isolated",
        allowed_subagents=("*",),
        system_prompt=("You are in read-only planning mode. Explore the "
                       "repository, design a concrete plan, and do not edit "
                       "files or run mutating commands."),
    ),
    AgentDefinition(
        name="general",
        description=("General-purpose delegated worker for multi-step "
                     "implementation and research"),
        mode="subagent",
        toolsets=("core", "web", "intel"),
        workspace="shared",
        context="isolated",
        allowed_subagents=("*",),
        system_prompt=("You are a focused delegated worker. Complete the "
                       "assigned task with tools and return a concise result."),
    ),
    AgentDefinition(
        name="explore",
        description=("Read-only codebase explorer for search, mapping and "
                     "research"),
        mode="subagent",
        read_only=True,
        toolsets=("core", "web"),
        workspace="readonly",
        context="isolated",
        allowed_subagents=(),
        system_prompt=("You are a read-only explorer. Search, read and map "
                       "the workspace; do not edit files or run mutating "
                       "commands."),
    ),
)


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    meta: dict[str, Any] = {}
    body = text
    if str(text).lstrip().startswith("---"):
        stripped = text.lstrip()
        pieces = stripped.split("---", 2)
        if len(pieces) == 3:
            header = pieces[1]
            body = pieces[2].lstrip("\n")
            for raw in header.splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or ":" not in line:
                    continue
                key, value = line.split(":", 1)
                key = key.strip().lower().replace("-", "_")
                value = value.strip()
                if value.startswith(("\"", "'")) and value.endswith(value[0]) \
                        and len(value) >= 2:
                    value = value[1:-1]
                meta[key] = value
    return meta, body.strip()


def _definition_from_file(path: Path, *, source: str, name: str = "") -> AgentDefinition:
    text = path.read_text(encoding="utf-8", errors="replace")
    meta, body = _parse_frontmatter(text)
    agent_name = str(meta.get("name") or name or path.stem).strip().lower()
    if not agent_name:
        raise ValueError("agent name is empty")
    description = str(meta.get("description") or "").strip()
    if not description and body.splitlines():
        description = body.splitlines()[0][:120]
    if not description:
        raise ValueError("agent definition needs a description or prompt body")
    toolsets = _csv(meta.get("toolsets") or meta.get("tools") or ("core", "web"))
    if toolsets == ("",):
        toolsets = ("core", "web")
    system_prompt = str(meta.get("system") or meta.get("system_prompt") or body).strip()
    return AgentDefinition(
        name=agent_name,
        description=description,
        mode=str(meta.get("mode") or "subagent").strip().lower(),
        hidden=_bool(meta.get("hidden"), False),
        model=str(meta.get("model") or "").strip(),
        effort=str(meta.get("effort") or meta.get("reasoning_effort") or "").strip(),
        color=str(meta.get("color") or "").strip(),
        system_prompt=system_prompt,
        toolsets=toolsets,
        tools_allow=_csv(meta.get("tools_allow") or meta.get("allow_tools") or meta.get("tools_allowlist")),
        tools_deny=_csv(meta.get("tools_deny") or meta.get("deny_tools") or meta.get("tools_disallow")),
        read_only=_bool(meta.get("read_only") or meta.get("readonly"), False),
        workspace=str(meta.get("workspace") or "shared").strip().lower(),
        context=str(meta.get("context") or "isolated").strip().lower(),
        background=_bool(meta.get("background"), False),
        max_steps=_int(meta.get("max_steps") or meta.get("steps"), 10),
        allowed_subagents=(_csv(meta.get("allowed_subagents") or meta.get("subagents"))
                           or (("*",) if str(meta.get("mode") or "subagent").lower() in
                               {"primary", "all"} else ())),
        token_budget=_int(meta.get("token_budget"), 0),
        cost_budget=_float(meta.get("cost_budget"), 0.0),
        source=source,
    )


def agent_dirs(config: Any) -> list[tuple[Path, str]]:
    """Return (directory, source-label) pairs in ascending precedence."""
    dirs: list[tuple[Path, str]] = []
    home = Path.home()
    dirs.append((home / ".config" / "ember" / "agents", "user"))
    workdir = Path(getattr(config, "workdir", Path.cwd()))
    dirs.append((workdir / ".ember" / "agents", "project"))
    raw = os.getenv("EMBER_AGENTS_DIR", "").strip()
    if raw:
        for item in raw.split(os.pathsep):
            if item.strip():
                dirs.append((Path(item).expanduser(), "env"))
    return dirs


def agent_signature(config: Any) -> tuple[tuple[Any, ...], ...]:
    """Cheap stat signature for Markdown agent definitions.

    Includes the precedence source and file identity/metadata so content
    edits, replacements (inode changes), and added/removed files invalidate
    caches without reading each definition on every check.
    """
    if config is None:
        return ()
    entries = []
    for directory, source in agent_dirs(config):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.md")):
            try:
                info = path.stat()
            except OSError:
                continue
            entries.append((source, str(path), info.st_ino, info.st_size,
                            info.st_ctime_ns, info.st_mtime_ns))
    return tuple(entries)


class AgentRegistry:
    """Built-in + loaded custom agent definitions."""

    def __init__(self, config: Any = None) -> None:
        self.config = config
        self.agents: dict[str, AgentDefinition] = {
            item.name: item for item in BUILTIN_AGENTS
        }
        self.errors: list[str] = []
        self.reload()

    def reload(self) -> None:
        self.agents = {item.name: item for item in BUILTIN_AGENTS}
        self.errors = []
        if self.config is None:
            return
        for directory, source in agent_dirs(self.config):
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("*.md")):
                try:
                    definition = _definition_from_file(path, source=source)
                except Exception as exc:  # noqa: BLE001
                    self.errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
                    continue
                if not definition.name or not all(
                        ch.isalnum() or ch in "-_" for ch in definition.name):
                    self.errors.append(f"{path.name}: invalid agent name")
                    continue
                # User/env/project files override built-ins and earlier dirs.
                self.agents[definition.name] = definition

    def refresh_if_changed(self) -> None:
        # Cheap stat signature: reload only when a file appeared/disappeared
        # or changed.
        new_signature = agent_signature(self.config)
        if getattr(self, "_signature", None) != new_signature:
            self._signature = new_signature
            self.reload()

    def get(self, name: str) -> AgentDefinition | None:
        key = str(name or "").strip().lower().lstrip("@")
        if not key:
            return None
        if key in self.agents:
            return self.agents[key]
        # Accept provider/model-ish display names only when unambiguous prefix.
        matches = [definition for key_name, definition in self.agents.items()
                   if key_name.startswith(key)]
        return matches[0] if len(matches) == 1 else None

    def names(self, *, mode: str | None = None, include_hidden: bool = False) -> list[str]:
        result = []
        for name, definition in sorted(self.agents.items()):
            if mode == "primary" and not definition.can_be_primary:
                continue
            if mode == "subagent" and not definition.can_be_subagent:
                continue
            if definition.hidden and not include_hidden:
                continue
            result.append(name)
        return result

    def primary(self) -> list[AgentDefinition]:
        return [self.agents[name] for name in self.names(mode="primary")]

    def subagents(self, *, include_hidden: bool = False) -> list[AgentDefinition]:
        return [self.agents[name] for name in
                self.names(mode="subagent", include_hidden=include_hidden)
                if not self.agents[name].hidden or include_hidden]

    def default_primary(self) -> AgentDefinition:
        configured = str(getattr(self.config, "agent_name", "") or "").strip().lower()
        if configured:
            candidate = self.get(configured)
            if candidate is not None and candidate.can_be_primary:
                return candidate
        build = self.agents.get("build")
        if build is not None and build.can_be_primary:
            return build
        primaries = self.primary()
        return primaries[0] if primaries else BUILTIN_AGENTS[0]

    def describe_subagents(self) -> str:
        lines = []
        for definition in self.subagents():
            description = definition.description or "no description"
            lines.append(f"- {definition.name}: {description}")
        return "\n".join(lines)
