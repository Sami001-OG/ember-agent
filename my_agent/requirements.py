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
_CALL_NAME = re.compile(r"(?<![\w.])([A-Za-z_]\w*)(\s*)\(")
_CALL_KEYWORDS = {"if", "elif", "while", "for", "return", "with", "assert",
                  "lambda", "and", "or", "not", "in", "is", "else"}
_USAGE_WORDS = {"call", "calls", "calling", "use", "uses", "using",
                "invoke", "invokes", "return", "returns", "returning", "via"}
# Only consulted for spaced ``name (args)`` candidates, which are otherwise
# treated as parenthetical prose.
_SPACED_CUES = {"implement", "create", "define", "add", "build", "write",
                "fix", "provide", "expose", "include", "support", "def",
                "function", "functions", "helper", "helpers", "method",
                "methods", "routine", "callable", "procedure", "called",
                "named", "required"}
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
        "complete", "refactor", "make the tests", "read spec")) or tests_are_acceptance(goal)


_LEGACY_TESTS_ACCEPTANCE = re.compile(
    r"\b(?:fix|repair)\b(?:(?![.!?]\s)[^\n]){0,160}?\bso (?:that )?(?:the )?(?:[\w -]{0,35} )?"
    r"tests? (?:suite )?pass(?:es)?\b|\bmake (?:the )?(?:[\w -]{0,35} )?"
    r"tests? (?:suite )?pass\b", re.IGNORECASE)
_TEST_OBJECT = (
    r"\s+(?:(?:all|the|any|our|your|existing|current|visible|provided|new|"
    r"unit|integration|regression|project|original)\s+){0,5}tests?\b")
_KEEP_TESTS_PASSING = re.compile(
    r"\b(?:keep|keeping|leave|leaving)" + _TEST_OBJECT +
    r"\s+(?:passing|green)\b", re.IGNORECASE)
_TESTS_IMMUTABLE = re.compile(
    r"\b(?:do\s+not|don['\u2019]?t|never)\s+"
    r"(?:modify|change|edit|alter|rewrite|touch|update|overwrite|patch)\b"
    + _TEST_OBJECT +
    r"|\bwithout\s+"
    r"(?:modifying|changing|editing|altering|rewriting|touching|updating|overwriting|patching)\b"
    + _TEST_OBJECT +
    r"|\btests?\b[^.!?\n]{0,40}?\b(?:must|should|shall)\s+"
    r"not\s+be\s+(?:modified|changed|edited|altered|rewritten|touched|updated|overwritten|patched)\b"
    r"|\btests?\b[^.!?\n]{0,40}?\b(?:must|should|shall)\s+"
    r"(?:remain|stay)\s+(?:unchanged|untouched|unmodified|intact)\b"
    r"|\btests?\b[^.!?\n]{0,40}?\b(?:must|should|shall)\s+"
    r"be\s+left\s+(?:unchanged|untouched|unmodified)\b"
    r"|\b(?:leave|leaving|keep|keeping)\b[^.!?\n]{0,30}?\btests?\b"
    r"[^.!?\n]{0,20}?\b(?:unchanged|untouched|unmodified)\b", re.IGNORECASE)
_TESTS_RUN_PROHIBITED = re.compile(
    r"\b(?:do\s+not|don['\u2019]?t|never)\s+(?:run|execute|perform)\b"
    r"[^.!?\n]{0,60}?\b(?:tests?|test suite|checks?|verification)\b"
    r"|\bwithout\s+(?:running|executing)\b[^.!?\n]{0,60}?"
    r"\b(?:tests?|test suite|checks?|verification)\b"
    r"|\bno\s+(?:tests?|checks?|verification)\b", re.IGNORECASE)
_KEEP_TESTS_PROHIBITED = re.compile(
    r"\b(?:do\s+not|don['\u2019]?t|never|not|without)\s+"
    r"(?:ever\s+)?(?:keep|keeping|leave|leaving)\b[^.!?\n]{0,60}?"
    r"\btests?\b[^.!?\n]{0,30}?\b(?:pass(?:es|ing)?|green)\b", re.IGNORECASE)
_AFFIRMATIVE_TEST_EDIT = re.compile(
    r"\b(?P<verb>modify|modifying|modified|change|changing|changed|"
    r"edit|editing|edited|alter|altering|altered|rewrite|rewriting|rewritten|"
    r"update|updating|updated|overwrite|overwriting|overwritten|"
    r"delete|deleting|deleted|remove|removing|removed|add|adding|added|"
    r"create|creating|created|extend|extending|extended|"
    r"expand|expanding|expanded|patch|patching|patched)\b"
    + _TEST_OBJECT, re.IGNORECASE)


def _negated_directive(text: str, index: int) -> bool:
    prefix = re.split(r"[.!?;]", text[max(0, index - 32):index])[-1]
    return bool(re.search(
        r"\b(?:do\s+not|don['\u2019]?t|never|not|without|no)\b[^,;]{0,20}$",
        prefix, re.IGNORECASE))


def _has_affirmative_test_edit(text: str) -> bool:
    return any(not _negated_directive(text, match.start("verb"))
               for match in _AFFIRMATIVE_TEST_EDIT.finditer(text))


def tests_are_acceptance(goal: str) -> bool:
    """Recognize explicit test-driven repair, not incidental mentions of tests.

    In addition to legacy "fix/so tests pass" and "make tests pass" phrasings,
    accept a goal that explicitly keeps existing visible tests passing as the
    acceptance contract *and* explicitly forbids modifying the tests.  Conflicting
    instructions (edit tests, do not run tests, do not keep tests passing) never
    arm this path; even when armed, the graph still requires the unchanged
    snapshot to pass before prose can be waived.
    """
    text = str(goal or "")
    if (_has_affirmative_test_edit(text)
            or _TESTS_RUN_PROHIBITED.search(text)
            or _KEEP_TESTS_PROHIBITED.search(text)):
        return False
    if _LEGACY_TESTS_ACCEPTANCE.search(text):
        return True
    return bool(_TESTS_IMMUTABLE.search(text) and any(
        not _negated_directive(text, match.start())
        for match in _KEEP_TESTS_PASSING.finditer(text)))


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


def _split_top_level(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    quote = ""
    escaped = False
    start = 0
    for index, char in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return parts


def _call_args(line: str, paren: int) -> tuple[str, int]:
    """Return the text inside the call at *paren* and the index just past it."""
    depth = 0
    quote = ""
    escaped = False
    for index in range(paren, len(line)):
        char = line[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return line[paren + 1:index], index + 1
    return line[paren + 1:], len(line)


def _args_are_prose(args: str) -> bool:
    """True when a parenthetical reads as prose, not parameters or literals."""
    for raw in _split_top_level(args):
        part = raw.strip()
        if re.fullmatch(r"\*{0,2}[A-Za-z_]\w*(?:\s+[A-Za-z_]\w*)+", part):
            return True
        if re.match(r"\d+(?:\.\d+)?\s+[A-Za-z_]", part):
            return True
    return False


def _args_are_signature(args: str) -> bool:
    """True for parameter/literal argument lists (caller excludes prose)."""
    for raw in _split_top_level(args):
        part = raw.strip()
        if not part or part in {"*", "/"}:
            continue
        if re.fullmatch(r"\*{0,2}[A-Za-z_]\w*", part):
            continue
        if re.match(r"\*{0,2}[A-Za-z_]\w*\s*[:=]", part):
            continue
        if part[0] in "'\"[{-" or part[0].isdigit():
            continue
        return False
    return True


def _deliverable_names(line: str) -> list[str]:
    """Call-shaped names on *line*, minus lightweight incidental exclusions.

    Unqualified ``name(...)`` is kept by default: heads, deliverable verbs,
    ``The `group(values)` function must …``, ``must expose `finish()```,
    and ``Required functions are `fetch(k)` and …`` are all genuine.
    Excluded only: qualified calls (regex lookbehind), calls nested in a
    previous call's arguments, prose arguments, assignment formulas
    (``discount = round_half_up(...)``), obvious example/usage phrases
    (``for example``, ``calls foo(...)``), binary-operator operands, and
    spaced parentheticals without a signature cue. Context is a bounded
    80-char window since the previous candidate, so scanning is linear.
    """
    line = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", line)  # Consume list marker.
    names: list[str] = []
    previous_end = 0
    kept_end: int | None = None
    for match in _CALL_NAME.finditer(line):
        name = match.group(1)
        gap = match.group(2)
        start = match.start(1)
        if start < previous_end:
            continue  # Nested in the previous call: skip without rescanning.
        args, end = _call_args(line, match.end() - 1)
        before = previous_end
        previous_end = end
        if (name in _IGNORE or name.lower() in _CALL_KEYWORDS
                or _args_are_prose(args)):
            continue
        window = line[max(before, start - 80):start]
        # Protect ``e.g.`` so its dots do not reset the sentence tail.
        protected = re.sub(r"\be\.g\.", "eg", window, flags=re.IGNORECASE)
        sentence_tail = re.split(r"[.!?;:]\s+", protected)[-1]
        words = re.findall(r"[A-Za-z_][\w-]*", window.lower())
        immediate = words[-1] if words else ""
        list_gap = (
            kept_end is not None and 0 <= start - kept_end <= 24
            and bool(re.fullmatch(
                r"[\s,;+`'\"\[\](){}]*(?:and|or|plus)?[\s,;+`'\"\[\](){}]*",
                line[kept_end:start].lower())))
        if immediate in _USAGE_WORDS:
            continue
        if re.search(r"\b(?:for example|such as|eg)\b",
                     sentence_tail.lower()):
            continue
        if not list_gap and re.search(r"(?<![=!<>])=(?!=)|:=",
                                      sentence_tail):
            continue
        preceding = window.rstrip(" \t`'\"")[-1:]
        if (preceding and preceding in "*+/%(" and not list_gap
                and immediate not in _SPACED_CUES):
            continue
        if name == "O" and (
                re.fullmatch(r"\d+(?:\.\d+)?", args.strip())
                or immediate == "in"
                or line[end:end + 8].lower().lstrip().startswith("time")):
            continue  # Complexity notation, e.g. ``in O(1) time``.
        if gap:
            # ``name (prose)`` is a parenthetical unless the spaced form is
            # clearly a signature: at a bullet/sentence head (``compute (x)``),
            # after a deliverable cue (``Implement add (a, b)``), continuing
            # a kept list, or followed by ``function``.
            if not _args_are_signature(args):
                continue
            explicit_cue = (
                list_gap
                or any(word in _SPACED_CUES for word in words[-4:])
                or re.match(r"[\s`'\"]*(?:function|helper|method)\b",
                            line[end:end + 16].lower()))
            # Dubious: a title-cased noun at a bullet head with prose after
            # it (``Items (red, blue) must …``), absent an explicit cue.
            # Lowercase headed signatures (``compute (x)``) are kept.
            if (name[:1].isupper() and not explicit_cue
                    and re.match(r"[\s`'\"]*[A-Za-z_]",
                                 line[end:end + 8])):
                continue
            if not (explicit_cue
                    or not re.search(r"[A-Za-z_]", sentence_tail)):
                continue
        names.append(name)
        kept_end = end
    return names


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
        if imperative or _PROSE_REQUIREMENT.search(line):
            # One sentence can name several deliverables: "add(a) and sub(b)".
            # Prose specifications such as "read_file(root, name) must ..."
            # still name the deliverable; incidental parentheticals,
            # qualified calls, and assignment formulas do not.
            names.extend(_deliverable_names(line))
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
