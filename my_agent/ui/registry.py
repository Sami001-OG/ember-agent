"""One authoritative catalog for slash commands.

Discovery, help rows, argument prompts and dispatch all read from the same
``CommandRegistry``. The legacy ``COMMANDS``/``COMMAND_HELP`` lists in
``theme`` remain as import-compatible views that are refreshed from here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class CommandSpec:
    name: str
    usage: str
    description: str
    handler: Callable | None = None
    argument_prompt: str = ""
    custom: bool = False


@dataclass
class CommandRegistry:
    _specs: dict[str, CommandSpec] = field(default_factory=dict)

    def add(self, usage: str, description: str,
            handler: Callable | None = None, argument_prompt: str = "",
            *, custom: bool = False) -> CommandSpec:
        name = str(usage).split()[0]
        spec = CommandSpec(name=name, usage=usage, description=description,
                           handler=handler, argument_prompt=argument_prompt,
                           custom=custom)
        self._specs[name] = spec
        return spec

    def get(self, name: str) -> CommandSpec | None:
        return self._specs.get(str(name).lower())

    def specs(self) -> list[CommandSpec]:
        return list(self._specs.values())

    def names(self) -> list[str]:
        return list(self._specs)

    def help_rows(self) -> list[tuple[str, str]]:
        return [(spec.usage, spec.description) for spec in self._specs.values()]

    def handler(self, name: str) -> Callable | None:
        spec = self.get(name)
        return spec.handler if spec else None

    def argument_prompt(self, name: str) -> str:
        spec = self.get(name)
        return spec.argument_prompt if spec else ""

    def custom(self, name: str) -> bool:
        spec = self.get(name)
        return bool(spec and spec.custom)

    def with_custom(self, commands: dict) -> "CommandRegistry":
        """Return a per-session copy with current custom commands only.

        Built-ins always win: a Markdown file may not shadow ``/help`` or any
        other built-in handler. The returned registry is isolated, so two
        sessions with different workspaces cannot leak commands into each
        other or keep commands that were deleted from disk.
        """
        clone = CommandRegistry(_specs=dict(self._specs))
        for name, command in (commands or {}).items():
            name = str(name)
            if name in clone._specs:
                continue
            description = str(getattr(command, "description", "") or
                              "Custom command")
            clone.add(name, description, None, custom=True)
        return clone

    def missing_handlers(self) -> list[str]:
        return [name for name, spec in self._specs.items()
                if spec.handler is None and not spec.custom]

    def missing_help(self, handlers: set[str]) -> list[str]:
        return sorted(handlers - set(self._specs))
