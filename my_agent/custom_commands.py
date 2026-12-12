"""OpenCode-style reusable slash commands from Markdown files.

Files live in `<workspace>/.agent/commands/*.md` (project) or
`~/.config/my_agent/commands/*.md` (user). Nested directories become `/`
separated names. The body is a prompt template with `$ARGUMENTS`, `$1`, `$2`
and ``!`shell``` blocks.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sandbox import command_shell
from .safety import limited_shell_command, safe_env
from .tools.common import redact


@dataclass
class CustomCommand:
    name: str
    description: str
    template: str
    source: str

    def _substitute(self, arguments: str) -> str:
        positional = re.findall(r"'[^']*'|\"[^\"]*\"|\S+", arguments)
        clean = [token.strip("'\"") for token in positional]
        replacements = {"$ARGUMENTS": arguments}
        for index in range(1, 100):
            replacements[f"${index}"] = clean[index - 1] if index - 1 < len(clean) else ""
        pattern = re.compile("|".join(
            re.escape(key) for key in sorted(replacements, key=len, reverse=True)))
        # One pass: substituted values are never re-expanded.
        return pattern.sub(lambda match: replacements[match.group(0)], self.template)

    def shell_blocks(self, arguments: str) -> list[str]:
        """All shell blocks that would execute for these arguments."""
        return [block.strip() for block in
                re.findall(r"!`([^`]+)`", self._substitute(arguments))]

    def expand(self, arguments: str, workdir: Path, max_output: int = 12000,
               check: Any = None) -> str:
        text = self._substitute(arguments)

        def run_shell(match: re.Match[str]) -> str:
            command = match.group(1)
            if check is not None:
                allowed, reason = check(command)
                if not allowed:
                    return f"[shell blocked: {reason}]"
            try:
                result = subprocess.run(
                    limited_shell_command(command), shell=True,
                    executable=command_shell(), cwd=workdir,
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, check=False,
                    env=safe_env(),
                )
                output = redact((result.stdout or "") + (result.stderr or "")).strip()
                if len(output) > max_output:
                    output = output[:max_output] + "\n...[truncated]"
                return output
            except Exception as exc:  # noqa: BLE001
                return f"[shell failed: {type(exc).__name__}: {exc}]"

        return re.sub(r"!`([^`]+)`", run_shell, text)


def shell_commands(template: str) -> list[str]:
    """Shell blocks embedded in a command template."""
    return [match.strip() for match in re.findall(r"!`([^`]+)`", template or "")]


def load_custom_commands(config: Any) -> dict[str, CustomCommand]:
    roots = [
        Path.home() / ".config" / "my_agent" / "commands",
        Path(config.workdir) / ".agent" / "commands",
    ]
    found: dict[str, CustomCommand] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.md")):
            relative = path.relative_to(root).with_suffix("")
            name = "/" + "/".join(relative.parts)
            raw = path.read_text(encoding="utf-8", errors="replace")
            description = ""
            body = raw
            if raw.startswith("---"):
                head, _, rest = raw[3:].partition("\n---")
                for line in head.splitlines():
                    if ":" in line:
                        key, value = line.split(":", 1)
                        if key.strip() == "description":
                            description = value.strip().strip("'\"")
                body = rest.strip()
            found[name] = CustomCommand(name, description, body.strip(), str(path))
    return found
