"""AST-aware Python tools: symbol index, references and lightweight diagnostics.

These are deliberately dependency-free (stdlib ``ast``) so they work on any
platform, including Termux. They stay in the deferred catalog and are
discovered via ``tool_search``.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from ..gitignore import IgnoreMatcher, iter_files
from .common import json_result, safe_path, truncate
from .registry import Tool, ToolContext, register

MAX_FILES = 400
MAX_RESULTS = 120


def _python_files(ctx: ToolContext, path: str) -> list[Path]:
    base = safe_path(ctx.config.workdir, path)
    if base.is_file():
        return [base] if base.suffix == ".py" else []
    matcher = IgnoreMatcher(base)
    return list(iter_files(base, matcher, "*.py"))[:MAX_FILES]


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _signature(node: ast.AST) -> str:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ""
    args = node.args
    parts = [a.arg for a in args.posonlyargs + args.args]
    if args.vararg:
        parts.append("*" + args.vararg.arg)
    elif args.kwonlyargs:
        parts.append("*")
    parts.extend(a.arg for a in args.kwonlyargs)
    if args.kwarg:
        parts.append("**" + args.kwarg.arg)
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {node.name}({', '.join(parts)})"


def ast_symbols(ctx: ToolContext, path: str = ".", kind: str = "") -> str:
    """Index functions, classes and imports with line numbers."""
    wanted = kind.strip().lower()
    symbols: list[dict[str, Any]] = []
    files = _python_files(ctx, path)
    for file in files:
        try:
            tree = ast.parse(_read(file), filename=str(file))
        except (SyntaxError, ValueError):
            continue
        rel = file.relative_to(ctx.config.workdir).as_posix()
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                child._parent = parent  # type: ignore[attr-defined]
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                entry = {"file": rel, "kind": "function", "name": node.name,
                         "line": node.lineno, "end_line": node.end_lineno,
                         "signature": _signature(node)}
                parent = getattr(node, "_parent", None)
                if isinstance(parent, ast.ClassDef):
                    entry["kind"] = "method"
                    entry["class"] = parent.name
            elif isinstance(node, ast.ClassDef):
                bases = []
                for base in node.bases:
                    if isinstance(base, ast.Name):
                        bases.append(base.id)
                    elif isinstance(base, ast.Attribute):
                        bases.append(base.attr)
                entry = {"file": rel, "kind": "class", "name": node.name,
                         "line": node.lineno, "end_line": node.end_lineno,
                         "bases": bases}
            elif isinstance(node, ast.Import):
                entry = {"file": rel, "kind": "import", "name": ", ".join(
                    alias.asname or alias.name for alias in node.names),
                    "line": node.lineno}
            elif isinstance(node, ast.ImportFrom):
                entry = {"file": rel, "kind": "import",
                         "name": f"from {node.module or '.'} import " + ", ".join(
                             alias.asname or alias.name for alias in node.names),
                         "line": node.lineno}
            else:
                continue
            if wanted and wanted not in entry["kind"]:
                continue
            symbols.append(entry)
    symbols.sort(key=lambda item: (item["file"], item["line"]))
    return json_result(symbols=symbols[:MAX_RESULTS], files=len(files),
                       truncated=len(symbols) > MAX_RESULTS)


def ast_references(ctx: ToolContext, symbol: str, path: str = ".",
                   definitions_only: bool = False) -> str:
    """Find definitions and references of a Python identifier."""
    name = symbol.strip()
    if not name or not name.isidentifier():
        return json_result(error="symbol must be a valid Python identifier")
    refs: list[dict[str, Any]] = []
    for file in _python_files(ctx, path):
        try:
            tree = ast.parse(_read(file), filename=str(file))
        except (SyntaxError, ValueError):
            continue
        rel = file.relative_to(ctx.config.workdir).as_posix()
        for node in ast.walk(tree):
            kind = ""
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name == name:
                    kind = "definition"
            elif isinstance(node, ast.Name) and node.id == name:
                kind = "write" if isinstance(node.ctx, ast.Store) else "read"
            elif isinstance(node, ast.Attribute) and node.attr == name:
                kind = "attribute"
            elif isinstance(node, ast.alias) and (node.asname or node.name) == name:
                kind = "import"
            if not kind:
                continue
            if definitions_only and kind not in {"definition", "write", "import"}:
                continue
            refs.append({"file": rel, "line": getattr(node, "lineno", 0),
                         "kind": kind})
    refs.sort(key=lambda item: (item["file"], item["line"]))
    return json_result(symbol=name, references=refs[:MAX_RESULTS],
                       count=len(refs), truncated=len(refs) > MAX_RESULTS)


def ast_diagnostics(ctx: ToolContext, path: str = ".") -> str:
    """Syntax errors, duplicate definitions and unused imports."""
    issues: list[dict[str, Any]] = []
    checked = 0
    for file in _python_files(ctx, path):
        checked += 1
        source = _read(file)
        rel = file.relative_to(ctx.config.workdir).as_posix()
        try:
            tree = ast.parse(source, filename=str(file))
        except SyntaxError as exc:
            issues.append({"file": rel, "line": exc.lineno or 0,
                           "level": "error", "code": "syntax",
                           "message": truncate(exc.msg, 200)})
            if len(issues) >= MAX_RESULTS:
                break
            continue
        except ValueError as exc:
            issues.append({"file": rel, "line": 0, "level": "error",
                           "code": "parse", "message": truncate(str(exc), 200)})
            continue

        seen: dict[tuple[str, str, int], int] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                key = (node.name, type(node).__name__)
                seen[key] = seen.get(key, 0) + 1
                if seen[key] > 1:
                    issues.append({"file": rel, "line": node.lineno,
                                   "level": "warning", "code": "duplicate-definition",
                                   "message": f"redefinition of {node.name}"})
        imported: dict[str, int] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported[alias.asname or alias.name.split(".")[0]] = node.lineno
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        imported[alias.asname or alias.name] = node.lineno
        used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        for name, line in imported.items():
            if name not in used and name != "annotations":
                issues.append({"file": rel, "line": line, "level": "warning",
                               "code": "unused-import",
                               "message": f"imported name '{name}' is not referenced"})
        if len(issues) >= MAX_RESULTS:
            break
    return json_result(issues=issues[:MAX_RESULTS], files=checked,
                       truncated=len(issues) > MAX_RESULTS)


def register_ast_tools() -> None:
    register(Tool(
        "ast_symbols", "List Python functions, classes, methods and imports with line numbers.",
        {"type": "object", "properties": {
            "path": {"type": "string"}, "kind": {"type": "string"}}},
        ast_symbols, "low", "core", True,
    ))
    register(Tool(
        "ast_references", "Find definitions and references of a Python identifier.",
        {"type": "object", "properties": {
            "symbol": {"type": "string"}, "path": {"type": "string"},
            "definitions_only": {"type": "boolean"}},
         "required": ["symbol"]},
        ast_references, "low", "core", True,
    ))
    register(Tool(
        "ast_diagnostics", "Report Python syntax errors, duplicate definitions and unused imports.",
        {"type": "object", "properties": {"path": {"type": "string"}}},
        ast_diagnostics, "low", "core", True,
    ))
