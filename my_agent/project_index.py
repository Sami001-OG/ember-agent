"""Persistent, compact project index with task-relevant retrieval.

Built from the stdlib AST — no LSP server or native parser required. Only
changed files are re-parsed (mtime_ns/size check), and the index is keyed by
workspace root so one SQLite file can serve several projects.
"""

from __future__ import annotations

import ast
import json
from contextlib import closing
import re
import sqlite3
import stat
from pathlib import Path
from typing import Any

from .gitignore import IgnoreMatcher, iter_files
from .safety import is_control, is_sensitive

_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    root TEXT NOT NULL,
    path TEXT NOT NULL,
    mtime REAL NOT NULL,
    mtime_ns INTEGER,
    size INTEGER NOT NULL,
    symbols TEXT NOT NULL,
    imports TEXT NOT NULL,
    entrypoint INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (root, path)
)
"""
_SQLITE_TIMEOUT = 5.0
_BUSY_TIMEOUT_MS = 5000


class ProjectIndex:
    def __init__(self, db_path: Path, root: Path) -> None:
        self.db_path = db_path
        self.root = Path(root).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(_SCHEMA)
                self._migrate(conn)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=_SQLITE_TIMEOUT)
        try:
            conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
        except sqlite3.Error:
            pass
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.Error:
            pass
        return conn

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(files)")}
        if "mtime_ns" in columns:
            return
        try:
            conn.execute("ALTER TABLE files ADD COLUMN mtime_ns INTEGER")
        except sqlite3.OperationalError:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(files)")}
            if "mtime_ns" not in columns:
                raise

    @staticmethod
    def _protected(path: Path) -> bool:
        return is_sensitive(path) or is_control(path)

    @staticmethod
    def _parse(path: Path) -> tuple[list[dict[str, Any]], list[str], bool]:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, SyntaxError, ValueError):
            return [], [], False
        symbols: list[dict[str, Any]] = []
        imports: list[str] = []
        entrypoint = False
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.append({"name": node.name, "kind": "function",
                                "line": node.lineno})
            elif isinstance(node, ast.ClassDef):
                symbols.append({"name": node.name, "kind": "class",
                                "line": node.lineno})
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module.split(".")[0])
            elif isinstance(node, ast.If):
                test = node.test
                if (isinstance(test, ast.Compare)
                        and isinstance(test.left, ast.Name)
                        and test.left.id == "__name__"):
                    entrypoint = True
        return symbols, imports, entrypoint

    def build(self, force: bool = False) -> dict[str, int]:
        root_key = str(self.root)
        current: dict[str, tuple[int, int]] = {}
        for path in iter_files(self.root, IgnoreMatcher(self.root), "*.py"):
            try:
                info = path.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode) or self._protected(path):
                continue
            try:
                rel = path.relative_to(self.root).as_posix()
            except ValueError:
                continue
            current[rel] = (info.st_mtime_ns, info.st_size)
        with closing(self._connect()) as conn:
            existing = {
                path: (mtime_ns, size)
                for path, mtime_ns, size in conn.execute(
                    "SELECT path, mtime_ns, size FROM files WHERE root=?",
                    (root_key,))
            }
        pending: list[tuple[Any, ...]] = []
        updated = 0
        for rel, stamp in current.items():
            if existing.get(rel) == stamp and not force:
                continue
            symbols, imports, entrypoint = self._parse(self.root / rel)
            mtime_ns, size = stamp
            pending.append((
                root_key, rel, mtime_ns / 1_000_000_000, mtime_ns, size,
                json.dumps(symbols), json.dumps(imports), int(entrypoint)))
            updated += 1
        # Newly protected files are absent from current, just like deleted files.
        removed = existing.keys() - current.keys()
        if pending or removed:
            with closing(self._connect()) as conn:
                with conn:
                    if pending:
                        conn.executemany(
                            "INSERT OR REPLACE INTO files "
                            "(root, path, mtime, mtime_ns, size, symbols, "
                            "imports, entrypoint) VALUES (?,?,?,?,?,?,?,?)",
                            pending)
                    if removed:
                        conn.executemany(
                            "DELETE FROM files WHERE root=? AND path=?",
                            ((root_key, rel) for rel in removed))
        return {"files": len(current), "updated": updated}

    def _rows(self) -> list[tuple[str, str, str, int]]:
        with closing(self._connect()) as conn:
            rows = list(conn.execute(
                "SELECT path, symbols, imports, entrypoint FROM files WHERE root=?",
                (str(self.root),)))
        return [row for row in rows
                if not self._protected(self.root / row[0])]

    def overview(self) -> dict[str, Any]:
        rows = self._rows()
        dirs = sorted({path.split("/")[0] for path, _, _, _ in rows
                       if "/" in path})
        entrypoints = [path for path, _, _, flag in rows if flag]
        names: list[str] = []
        for _, symbols, _, _ in rows:
            for symbol in json.loads(symbols):
                if symbol.get("name"):
                    names.append(symbol["name"])
        return {
            "files": len(rows),
            "directories": dirs[:20],
            "entrypoints": entrypoints[:10],
            "symbols": list(dict.fromkeys(names))[:30],
        }

    def relevant(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        terms = [term.lower() for term in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}",
                                                     query or "")]
        if not terms:
            return []
        scored: list[tuple[int, dict[str, Any]]] = []
        for path, raw_symbols, raw_imports, _ in self._rows():
            symbols = json.loads(raw_symbols)
            imports = json.loads(raw_imports)
            lowered = path.lower()
            score = 0
            hits: list[str] = []
            for term in terms:
                if term in lowered:
                    score += 3
                    hits.append(term)
                for symbol in symbols:
                    if term in str(symbol.get("name", "")).lower():
                        score += 2
                        if symbol["name"] not in hits:
                            hits.append(symbol["name"])
                if any(term in item.lower() for item in imports):
                    score += 1
            if score:
                scored.append((score, {
                    "path": path,
                    "score": score,
                    "symbols": [s["name"] for s in symbols[:8]],
                    "matched": hits[:8],
                }))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["path"]))
        return [row for _, row in scored[: max(1, min(limit, 20))]]
