"""Parse requirement documents into a small, checkable ledger.

The ledger is created once per turn, pinned into the system prompt so
compaction cannot erase it, and evaluated before a final answer is accepted.
It is deliberately stdlib-only and deterministic.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import probes as behaviour

DOC_NAMES = ("SPEC.md", "TASK.md", "REQUIREMENTS.md")
_IMPERATIVE = re.compile(
    r"^\s*(?:\d+[.)]|[-*])\s+|^\s*(?:implement|create|define|add|build|fix)\b",
    re.IGNORECASE)
_FUNCTION_LINE = re.compile(r"^\s*(?:\d+[.)]|[-*])\s+.*?([A-Za-z_]\w*)\s*\(")
_INLINE_FUNCTION = re.compile(r"\b([A-Za-z_]\w*)\s*\([^)]*\)")
_USE = re.compile(r"\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b")
_IGNORE = {"print", "str", "int", "list", "dict", "sum", "len", "range",
           "set", "tuple", "float", "open", "Path", "json", "assertEqual",
           "assertTrue", "assertRaises", "isinstance", "re", "os", "sys",
           "self", "None", "True", "False"}
_SKIP_PARTS = {".git", ".venv", "venv", "node_modules", "site-packages",
               "build", "dist", ".tox", ".mypy_cache", ".pytest_cache",
               "__pycache__"}
_PROSE_REQUIREMENT = re.compile(
    r"\b(?:must|should|shall|required|needs? to|has to|have to)\b",
    re.IGNORECASE)


def _source_paths(workdir: Path):
    """Yield application Python files, never tests or installed dependencies."""
    for path in workdir.rglob("*.py"):
        try:
            relative = path.relative_to(workdir)
        except ValueError:
            continue
        parts = set(relative.parts)
        if parts & _SKIP_PARTS or "tests" in parts:
            continue
        if path.name.startswith("test_"):
            continue
        yield path


@dataclass
class Requirement:
    id: str
    text: str
    kind: str            # function | constraint | behaviour | prose
    target: str = ""
    satisfied: bool = False
    evidence: str = ""
    probes: list = field(default_factory=list)


@dataclass
class Ledger:
    requirements: list[Requirement] = field(default_factory=list)

    def missing(self, *, allow_unchecked_prose: bool = False) -> list[Requirement]:
        return [item for item in self.requirements if not item.satisfied
                and not (allow_unchecked_prose and item.kind == "prose")]

    def unverified(self) -> list[Requirement]:
        return [item for item in self.requirements
                if item.kind == "behaviour" and item.evidence.startswith("unverifiable")]

    def render(self, limit: int = 1200, *, compact: bool = False) -> str:
        if not self.requirements:
            return ""
        lines = ["# Requirements (acceptance criteria)"]
        if compact:
            by_text: dict[str, dict[str, None]] = {}
            for item in self.requirements:
                names = by_text.setdefault(item.text, {})
                if item.target:
                    names[item.target] = None
            lines.extend(f"- {', '.join(names)}: {text}" if names else f"- {text}"
                         for text, names in by_text.items())
            return "\n".join(lines)[:limit]
        for item in self.requirements:
            text = item.text if not item.target else f"{item.target}: {item.text}"
            lines.append(f"- {text[:200]}")
        return "\n".join(lines)[:limit]


def _doc_text(workdir: Path) -> str:
    for name in DOC_NAMES:
        path = workdir / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if text.strip():
            return text
    return ""


def looks_like_implementation(goal: str) -> bool:
    text = str(goal or "").lower()
    return any(word in text for word in (
        "implement", "build", "create", "fix", "repair", "add ", "write ",
        "complete", "refactor", "make the tests", "read spec"))


def tests_are_acceptance(goal: str) -> bool:
    """Recognize explicit test-driven repair, not incidental mentions of tests."""
    return bool(re.search(
        r"\b(?:fix|repair)\b(?:(?![.!?]\s)[^\n]){0,160}?\bso (?:that )?(?:the )?(?:[\w -]{0,35} )?"
        r"tests? (?:suite )?pass(?:es)?\b|\bmake (?:the )?(?:[\w -]{0,35} )?"
        r"tests? (?:suite )?pass\b", goal, re.IGNORECASE))


def python_test_snapshot(workdir: Path) -> dict[str, str] | None:
    """Bounded test-input fingerprint for the explicit Python repair path."""
    root = workdir / "tests"
    if root.is_symlink() or not root.is_dir():
        return None
    manifest: dict[str, str] = {}
    total = 0
    try:
        for path in root.rglob("*"):
            if "__pycache__" in path.relative_to(root).parts:
                continue
            if path.is_symlink():
                return None
            if not path.is_file():
                continue
            if len(manifest) >= 256:
                return None
            with path.open("rb") as stream:
                data = stream.read(4_000_001 - total)
            total += len(data)
            if total > 4_000_000:
                return None
            manifest[path.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
    except OSError:
        return None
    return manifest if any(Path(name).name.startswith("test_") and name.endswith(".py")
                           for name in manifest) else None


def parse_requirements(workdir: Path, goal: str = "") -> Ledger:
    if not looks_like_implementation(goal):
        return Ledger()
    text = _doc_text(workdir)
    if not text:
        return Ledger()
    ledger = Ledger()
    seen: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        imperative = bool(_IMPERATIVE.search(line))
        names: list[str] = []
        named = _FUNCTION_LINE.match(line) if imperative else None
        if named:
            names.append(named.group(1))
        if imperative or _PROSE_REQUIREMENT.search(line):
            # One sentence can name several deliverables: "add(a) and sub(b)".
            # Prose specifications such as "read_file(root, name) must ..."
            # still name the deliverable.
            names.extend(_INLINE_FUNCTION.findall(line))
        for name in names:
            if name in _IGNORE or name in seen:
                continue
            seen.add(name)
            ledger.requirements.append(Requirement(
                id=f"fn:{name}", text=stripped[:200],
                kind="function", target=name))
        found = behaviour.extract(stripped)
        if found:
            grouped: dict[str, list] = {}
            for probe in found:
                grouped.setdefault(probe.function, []).append(probe)
            for function, items in grouped.items():
                key = "behaviour:" + function + ":" + items[0].describe()
                if key in seen:
                    continue
                seen.add(key)
                ledger.requirements.append(Requirement(
                    id=key, text=stripped[:200], kind="behaviour",
                    target=function, probes=items))
        if re.search(r"\buse\b", stripped, re.IGNORECASE):
            for module, attr in _USE.findall(stripped):
                if attr in {"py", "md", "json", "toml", "txt"} or module in _IGNORE:
                    continue
                target = f"{module}.{attr}"
                if target not in seen:
                    seen.add(target)
                    ledger.requirements.append(Requirement(
                        id=f"use:{target}", text=stripped[:200],
                        kind="constraint", target=target))
    if not ledger.requirements:
        # A prose specification is still a contract. Do not turn it into an
        # empty (therefore automatically satisfied) ledger just because it has
        # no bullet points or function signatures.
        for index, sentence in enumerate(
                re.split(r"(?<=[.!?])\s+", " ".join(text.split()))):
            if not _PROSE_REQUIREMENT.search(sentence):
                continue
            ledger.requirements.append(Requirement(
                id=f"prose:{index}", text=sentence[:240], kind="prose"))
    return ledger


def _defined(workdir: Path) -> tuple[set[str], set[str]]:
    """Return top-level definitions and actually-used imported attributes.

    Only module-level functions/classes satisfy a deliverable: a nested helper
    or an unrelated installed dependency must not make a missing top-level
    requirement look present.
    """
    names: set[str] = set()
    used: set[str] = set()
    for path in _source_paths(workdir):
        try:
            source = path.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(source)
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                names.add(node.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    used.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    if module:
                        used.add(f"{module}.{alias.name}")
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                used.add(f"{node.value.id}.{node.attr}")
    return names, used


def evaluate(workdir: Path, ledger: Ledger,
             probe_behaviours: bool = True) -> Ledger:
    if not ledger.requirements:
        return ledger
    defined, used = _defined(workdir)
    behaviour_results: dict[int, list] = {}
    if probe_behaviours:
        pending: dict[str, list] = {}
        for item in ledger.requirements:
            if item.kind == "behaviour" and item.probes:
                pending.setdefault(item.target, []).extend(item.probes)
        for function, probes in pending.items():
            try:
                results = behaviour.run(workdir, probes)
            except RuntimeError:
                results = None
            cursor = 0
            for item in ledger.requirements:
                if item.kind != "behaviour" or item.target != function:
                    continue
                if results is None:
                    behaviour_results[id(item)] = [{
                        "ok": False, "detail": "probe execution failed"}]
                else:
                    behaviour_results[id(item)] = results[
                        cursor:cursor + len(item.probes)]
                cursor += len(item.probes)
    for item in ledger.requirements:
        if item.kind == "function":
            item.satisfied = item.target in defined
            item.evidence = f"def {item.target}" if item.satisfied else ""
        elif item.kind == "constraint":
            item.satisfied = item.target in used
            item.evidence = item.target if item.satisfied else ""
        elif item.kind == "prose":
            item.satisfied = False
            item.evidence = "prose requirement cannot be verified automatically"
        elif item.kind == "behaviour":
            if not probe_behaviours or not item.probes:
                item.satisfied = not item.probes or item.target in defined
                item.evidence = ("unverifiable (behavioural probes were unavailable)"
                                 if item.satisfied else "no implementation to probe")
                continue
            results = behaviour_results.get(id(item)) or []
            if results and results[0].get("detail") == "probe execution failed":
                item.satisfied = False
                item.evidence = "probe error: execution failed"
                continue
            usable = [row for row in results if row.get("ok") is not None]
            if not usable:
                item.satisfied = False
                item.evidence = "behavioural probe could not run against an implementation"
                continue
            failures = [row for row in results if row.get("ok") is not True]
            item.satisfied = not failures and len(results) == len(item.probes)
            if failures:
                item.evidence = "; ".join(
                    f"{row.get('probe')}: {row.get('detail')}"
                    for row in failures[:3])[:240]
            elif item.satisfied:
                item.evidence = f"{len(usable)} behavioural probe(s) passed"
            else:
                item.evidence = "one or more behavioural probes returned no result"
    return ledger
