"""Skills v2: configurable, parameterized, hot-reloaded markdown playbooks.

A skill is a directory containing SKILL.md with optional frontmatter:

    ---
    name: web-research
    description: Research a topic with citations
    version: 1.0
    tags: research, web
    args: query, depth
    tools: web_search, web_fetch
    ---

    Research {{query}} at depth {{depth:brief}} ...

Use `{{name}}` or `{{name:default}}` placeholders. `invoke()` fills them from
the args dict. Skills are discovered in every configured root; later roots
override earlier ones with the same name, so user skills can override bundled
ones. Files are hot-reloaded when their mtime changes.
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][\w-]*)(?::([^}]*))?\s*\}\}")


@dataclass
class Skill:
    name: str
    description: str
    content: str
    path: Path
    version: str = "1.0"
    tags: list[str] = field(default_factory=list)
    args: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    mtime: float = 0.0

    def render(self, values: dict[str, str] | None = None) -> str:
        values = values or {}

        def replace(match: re.Match[str]) -> str:
            key, default = match.group(1), match.group(2)
            return str(values.get(key) or (default if default is not None else f"{{{key}}}"))

        return _PLACEHOLDER.sub(replace, self.content)

    def metadata(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "tags": self.tags,
            "args": self.args,
            "tools": self.tools,
            "file": str(self.path),
        }


class SkillRegistry:
    def __init__(self, roots: list[Path], user_root: Path | None = None) -> None:
        self.roots = [Path(p) for p in roots]
        self.user_root = user_root or (self.roots[-1] if self.roots else Path("skills"))
        self._cache: dict[str, Skill] = {}
        self._signature = ""
        self.refresh()

    def _signature_of_files(self) -> str:
        parts: list[str] = []
        for root in self.roots:
            if not root.exists():
                continue
            for path in sorted(root.rglob("SKILL.md")):
                stat = path.stat()
                parts.append(f"{path}:{stat.st_mtime_ns}:{stat.st_size}")
        return "|".join(parts)

    def refresh(self) -> None:
        """Hot-reload skills when any SKILL.md changed on disk."""
        signature = self._signature_of_files()
        if signature == self._signature and self._cache:
            return
        self._signature = signature
        skills: dict[str, Skill] = {}
        for root in self.roots:
            if not root.exists():
                continue
            for path in sorted(root.rglob("SKILL.md")):
                try:
                    skill = self._parse(path)
                except OSError:
                    continue
                # Earlier roots are user/workspace skills; they win over bundled.
                skills.setdefault(skill.name, skill)
        self._cache = skills

    @staticmethod
    def _parse(path: Path) -> Skill:
        text = path.read_text(encoding="utf-8", errors="replace")
        meta: dict[str, str] = {}
        body = text
        if text.startswith("---"):
            pieces = text.split("---", 2)
            if len(pieces) >= 3:
                for line in pieces[1].splitlines():
                    if ":" in line:
                        key, value = line.split(":", 1)
                        meta[key.strip().lower()] = value.strip()
                body = pieces[2].strip()
        stat = path.stat()
        return Skill(
            name=meta.get("name") or path.parent.name,
            description=meta.get("description", ""),
            content=body,
            path=path,
            version=meta.get("version", "1.0"),
            tags=[t.strip() for t in meta.get("tags", "").split(",") if t.strip()],
            args=[a.strip() for a in meta.get("args", "").split(",") if a.strip()],
            tools=[t.strip() for t in meta.get("tools", "").split(",") if t.strip()],
            mtime=stat.st_mtime,
        )

    def list(self) -> list[dict[str, object]]:
        self.refresh()
        return [self._cache[name].metadata() for name in sorted(self._cache)]

    def get(self, name: str) -> Skill | None:
        self.refresh()
        return self._cache.get(name)

    def load(self, name: str) -> str:
        skill = self.get(name)
        if not skill:
            raise ValueError(f"No skill named '{name}'. Available: {', '.join(sorted(self._cache))}")
        return skill.content

    def invoke(self, name: str, values: dict[str, str] | None = None) -> dict[str, object]:
        skill = self.get(name)
        if not skill:
            raise ValueError(f"No skill named '{name}'")
        return {"skill": name, "content": skill.render(values), "suggested_tools": skill.tools}

    def create(self, name: str, description: str, content: str,
               args: list[str] | None = None, tools: list[str] | None = None) -> Path:
        """Create a user skill on disk; it becomes available immediately."""
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name or "") or len(name) > 64:
            raise ValueError("Skill name must be lowercase kebab-case (max 64 chars)")
        root = (self.user_root / name).resolve()
        if root.parent != self.user_root.resolve():
            raise ValueError("Skill name escapes the skills directory")
        if len(content) > 200_000:
            raise ValueError("Skill content is too large")
        root.mkdir(parents=True, exist_ok=True)
        front = [
            "---",
            f"name: {name}",
            f"description: {description}",
            "version: 1.0",
        ]
        if args:
            front.append("args: " + ", ".join(args))
        if tools:
            front.append("tools: " + ", ".join(tools))
        front.append("---")
        body = "\n".join(front) + "\n\n" + content.strip() + "\n"
        handle, temp_path = tempfile.mkstemp(dir=root, prefix=".skill-", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(body)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path, root / "SKILL.md")
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        self._signature = ""
        self.refresh()
        return root / "SKILL.md"

    def context(self) -> str:
        self.refresh()  # placeholder marker
        if not self._cache:
            return ""
        rows = [
            f"- {name} ({', '.join(self._cache[name].args) or 'no args'}): "
            f"{self._cache[name].description}"
            for name in sorted(self._cache)
        ]
        return ("Available skills (use the `use_skill` tool; `/skill <name> [args]` "
                "loads one into the conversation):\n" + "\n".join(rows))


def registry_for(config: Any) -> SkillRegistry:
    """Build the registry with the same roots the agent uses."""
    from pathlib import Path

    roots = list(config.skills_dirs) + [
        config.workdir / "skills",
        Path(__file__).resolve().parent / "assets" / "skills",
        Path(__file__).resolve().parent.parent / "skills",
    ]
    return SkillRegistry(roots, user_root=config.workdir / "skills")
