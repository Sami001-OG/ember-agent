"""Persistent, compact project index with dependency-aware retrieval.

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
_IMPORTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS file_imports (
    root TEXT NOT NULL,
    path TEXT NOT NULL,
    imports TEXT NOT NULL,
    PRIMARY KEY (root, path)
)
"""
_SQLITE_TIMEOUT = 5.0
_BUSY_TIMEOUT_MS = 5000
_MAX_DEPENDENCIES = 3
_MAX_CALLERS = 3
_MAX_TESTS = 3
_MAX_EXPANSIONS = 8
_MAX_QUERY_TERMS = 8
_MAX_QUERY_TOKENS = 16
_MAX_LEVEL = 16
_PRIMARY_BOOST = 100
_WEAK_EXPANSION_SCORE = 3
_STRONG_LEXICAL_SCORE = 3
_NON_APP_PARTS = {
    "bench", "benchmark", "benchmarks", "benches", "example", "examples",
    "script", "scripts",
}
_NON_APP_PREFIXES = ("bench_", "benchmark_", "script_")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PATH_TOKEN = re.compile(r"[A-Za-z0-9_./\\-]+\.py\b")


class ProjectIndex:
    def __init__(self, db_path: Path, root: Path) -> None:
        self.db_path = db_path
        self.root = Path(root).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(_SCHEMA)
                conn.execute(_IMPORTS_SCHEMA)
                self._migrate(conn)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=_SQLITE_TIMEOUT)
        for pragma in (f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}",
                       "PRAGMA journal_mode=WAL"):
            try:
                conn.execute(pragma)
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
    def _parse_full(path: Path) -> tuple[list[dict[str, Any]], list[str],
                                         list[dict[str, Any]], bool]:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, SyntaxError, ValueError):
            return [], [], [], False
        symbols: list[dict[str, Any]] = []
        legacy: list[str] = []
        detailed: list[dict[str, Any]] = []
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
                    legacy.append(alias.name.split(".")[0])
                    detailed.append({"kind": "import", "module": alias.name,
                                     "level": 0, "names": [],
                                     "line": node.lineno})
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.module:
                    legacy.append(node.module.split(".")[0])
                detailed.append({"kind": "from", "module": module,
                                 "level": int(node.level or 0),
                                 "names": [a.name for a in node.names],
                                 "line": node.lineno})
            elif (isinstance(node, ast.If)
                  and isinstance(node.test, ast.Compare)
                  and isinstance(node.test.left, ast.Name)
                  and node.test.left.id == "__name__"):
                entrypoint = True
        detailed.sort(key=lambda item: (item["line"], item["kind"],
                                        item["module"], tuple(item["names"])))
        return symbols, legacy, detailed, entrypoint

    @staticmethod
    def _parse(path: Path) -> tuple[list[dict[str, Any]], list[str], bool]:
        """Compatibility wrapper returning legacy symbol/import shapes."""
        symbols, imports, _, entrypoint = ProjectIndex._parse_full(path)
        return symbols, imports, entrypoint

    def build(self, force: bool = False) -> dict[str, int]:
        root_key = str(self.root)
        current: dict[str, tuple[int, int]] = {}
        for path in iter_files(self.root, IgnoreMatcher(self.root), "*.py"):
            try:
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or self._protected(path):
                    continue
                rel = path.relative_to(self.root).as_posix()
            except (OSError, ValueError):
                continue
            current[rel] = (info.st_mtime_ns, info.st_size)
        with closing(self._connect()) as conn:
            existing = {
                path: (mtime_ns, size)
                for path, mtime_ns, size in conn.execute(
                    "SELECT path, mtime_ns, size FROM files WHERE root=?",
                    (root_key,))
            }
            detailed_paths = {
                row[0] for row in conn.execute(
                    "SELECT path FROM file_imports WHERE root=?", (root_key,))
            }
        pending: list[tuple[Any, ...]] = []
        pending_imports: list[tuple[str, str, str]] = []
        updated = 0
        for rel, stamp in current.items():
            # Old cache rows without detailed imports refresh lazily on build.
            if (existing.get(rel) == stamp and rel in detailed_paths
                    and not force):
                continue
            symbols, imports, detailed, entrypoint = self._parse_full(
                self.root / rel)
            mtime_ns, size = stamp
            pending.append((root_key, rel, mtime_ns / 1_000_000_000, mtime_ns,
                            size, json.dumps(symbols), json.dumps(imports),
                            int(entrypoint)))
            pending_imports.append((root_key, rel, json.dumps(detailed)))
            updated += 1
        # Newly protected files are absent from current, just like deleted files.
        removed = existing.keys() - current.keys()
        stale_imports = detailed_paths - current.keys()
        if pending or removed or stale_imports:
            with closing(self._connect()) as conn:
                with conn:
                    if pending:
                        conn.executemany(
                            "INSERT OR REPLACE INTO files "
                            "(root, path, mtime, mtime_ns, size, symbols, "
                            "imports, entrypoint) VALUES (?,?,?,?,?,?,?,?)",
                            pending)
                        conn.executemany(
                            "INSERT OR REPLACE INTO file_imports "
                            "(root, path, imports) VALUES (?,?,?)",
                            pending_imports)
                    if removed:
                        conn.executemany(
                            "DELETE FROM files WHERE root=? AND path=?",
                            ((root_key, rel) for rel in removed))
                    if removed or stale_imports:
                        conn.executemany(
                            "DELETE FROM file_imports WHERE root=? AND path=?",
                            ((root_key, rel)
                             for rel in (removed | stale_imports)))
        return {"files": len(current), "updated": updated}

    @staticmethod
    def _json_list(raw: Any) -> list[Any]:
        try:
            value = json.loads(raw)
        except (TypeError, ValueError):
            return []
        return value if isinstance(value, list) else []

    @staticmethod
    def _valid_path(path: Any) -> bool:
        if (not isinstance(path, str) or not path or "\x00" in path
                or path.startswith(("/", "\\")) or "\\" in path
                or ":" in path.split("/")[0]):
            return False
        return all(part not in {"", ".", ".."} for part in path.split("/"))

    @staticmethod
    def _valid_descriptors(raw: Any) -> list[dict[str, Any]] | None:
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (TypeError, ValueError):
                return None
        if not isinstance(raw, list):
            return None
        cleaned: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            module = item.get("module", "")
            kind = item.get("kind", "import")
            names = item.get("names", [])
            if not isinstance(module, str) or kind not in {"import", "from"}:
                continue
            try:
                level = int(item.get("level") or 0)
                line = max(0, int(item.get("line") or 0))
            except (TypeError, ValueError, OverflowError):
                continue
            if not 0 <= level <= _MAX_LEVEL:
                continue
            if not isinstance(names, list):
                names = []
            cleaned.append({
                "kind": kind, "module": module, "level": level,
                "names": [name for name in names if isinstance(name, str)][:64],
                "line": line,
            })
        return cleaned

    @staticmethod
    def _safe_source(full: Path, root: Path) -> bool:
        try:
            if not stat.S_ISREG(full.lstat().st_mode):
                return False
            resolved = full.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            return False
        return resolved == full and resolved.is_relative_to(root)

    def _load_records(self) -> list[dict[str, Any]]:
        root_key = str(self.root)
        with closing(self._connect()) as conn:
            rows = list(conn.execute(
                "SELECT f.path, f.symbols, f.imports, f.entrypoint, i.imports "
                "FROM files f LEFT JOIN file_imports i "
                "ON i.root=f.root AND i.path=f.path WHERE f.root=?",
                (root_key,)))
        records: list[dict[str, Any]] = []
        for path, raw_symbols, raw_imports, entrypoint, raw_detailed in rows:
            if not self._valid_path(path):
                continue
            full = self.root / path
            if self._protected(full):
                continue
            symbols = self._json_list(raw_symbols)
            legacy = [item for item in self._json_list(raw_imports)
                      if isinstance(item, str)]
            detailed = (self._valid_descriptors(raw_detailed)
                        if raw_detailed is not None else None)
            if detailed is None:
                # Legacy rows migrate lazily only from a regular file whose
                # resolved path is exactly the indexed path inside the root.
                if not self._safe_source(full, self.root):
                    continue
                symbols, legacy, detailed, entrypoint = self._parse_full(full)
            records.append({
                "path": path,
                "symbols": [s for s in symbols if isinstance(s, dict)],
                "imports": detailed,
                "legacy_imports": legacy,
                "entrypoint": bool(entrypoint),
            })
        return records

    @staticmethod
    def _module_name(path: str) -> str:
        parts = path.split("/")
        rel = parts[1:] if len(parts) > 1 and parts[0] == "src" else parts
        if not rel:
            return ""
        name = rel[-1]
        if name == "__init__.py":
            module_parts = rel[:-1]
        elif name.endswith(".py"):
            module_parts = rel[:-1] + [name[:-3]]
        else:
            module_parts = rel[:-1] + [name]
        return ".".join(module_parts)

    @staticmethod
    def _module_map(records: list[dict[str, Any]]) -> dict[str, list[str]]:
        mapping: dict[str, list[str]] = {}
        for record in records:
            path = record["path"]
            module = ProjectIndex._module_name(path)
            if not module:
                continue
            mapping.setdefault(module, []).append(path)
            if path.startswith("src/"):
                mapping.setdefault("src." + module, []).append(path)
        for candidates in mapping.values():
            candidates.sort()
        return mapping

    @staticmethod
    def _resolve_module(module: str, importer: str,
                        module_map: dict[str, list[str]]) -> list[str]:
        candidates = module_map.get(module) if module else None
        if not candidates and module.startswith("src."):
            candidates = module_map.get(module[4:])
        if not candidates:
            return []
        if len(candidates) == 1:
            return list(candidates)
        importer_src = importer.startswith("src/")
        importer_parts = (importer.rsplit("/", 1)[0].split("/")
                          if "/" in importer else [])

        def key(candidate: str) -> tuple[int, int, str]:
            candidate_src = candidate.startswith("src/")
            candidate_parts = (candidate.rsplit("/", 1)[0].split("/")
                               if "/" in candidate else [])
            common = 0
            for left, right in zip(importer_parts, candidate_parts):
                if left != right:
                    break
                common += 1
            return (0 if candidate_src == importer_src else 1, -common,
                    candidate)
        return [min(candidates, key=key)]

    def _build_graph(self, records: list[dict[str, Any]]
                     ) -> tuple[dict[str, dict[str, dict[str, Any]]],
                                dict[str, dict[str, dict[str, Any]]],
                                dict[str, list[str]]]:
        module_map = self._module_map(records)
        edges: dict[str, dict[str, dict[str, Any]]] = {}
        reverse: dict[str, dict[str, dict[str, Any]]] = {}

        def add_edge(importer: str, target: str, names: list[str],
                     line: int) -> None:
            if importer == target:
                return
            by_target = edges.setdefault(importer, {})
            info = by_target.get(target)
            if info is None:
                info = {"names": set(names), "line": line}
                by_target[target] = info
                reverse.setdefault(target, {})[importer] = info
            else:
                info["names"].update(names)
                if line and (not info["line"] or line < info["line"]):
                    info["line"] = line

        for record in records:
            importer = record["path"]
            base_parts = importer.split("/")
            package = (base_parts[1:-1]
                       if len(base_parts) > 1 and base_parts[0] == "src"
                       else base_parts[:-1])
            for descriptor in record["imports"]:
                module = str(descriptor.get("module", "") or "")
                names = [name for name in descriptor.get("names", [])
                         if isinstance(name, str)]
                line = int(descriptor.get("line") or 0)
                if descriptor.get("kind") == "import":
                    for target in self._resolve_module(
                            module, importer, module_map):
                        add_edge(importer, target, [], line)
                    continue
                level = int(descriptor.get("level") or 0)
                if level:
                    drop = level - 1
                    if drop >= len(package):
                        continue
                    base = ".".join(package[:len(package) - drop]
                                    + (module.split(".") if module else []))
                else:
                    base = module
                base_paths = self._resolve_module(base, importer, module_map)
                unresolved: list[str] = []
                for name in names:
                    targets = self._resolve_module(
                        f"{base}.{name}" if base else name, importer,
                        module_map)
                    if targets:
                        for target in targets:
                            add_edge(importer, target, [], line)
                    else:
                        unresolved.append(name)
                if base_paths and (unresolved or not names):
                    for target in base_paths:
                        add_edge(importer, target, unresolved, line)
        # Follow one __init__ re-export hop for package-level symbol imports.
        for importer in sorted(edges):
            additions: list[tuple[str, list[str], int]] = []
            for target, info in list(edges[importer].items()):
                if target.endswith("__init__.py") and info["names"]:
                    for re_target, re_info in edges.get(target, {}).items():
                        shared = sorted(info["names"] & re_info["names"])
                        if shared and re_target != importer:
                            additions.append((re_target, shared, info["line"]))
            for target, names, line in additions:
                add_edge(importer, target, names, line)
        return edges, reverse, module_map

    @staticmethod
    def _is_test(path: str) -> bool:
        parts = path.split("/")
        return (parts[-1].startswith("test_") or parts[-1].endswith("_test.py")
                or any(part in {"tests", "test", "__tests__"}
                       for part in parts[:-1]))

    @staticmethod
    def _is_script(path: str) -> bool:
        parts = path.lower().split("/")
        return (any(part in _NON_APP_PARTS for part in parts[:-1])
                or parts[-1].startswith(_NON_APP_PREFIXES))

    def _rows(self) -> list[tuple[str, str, str, int]]:
        return [(r["path"], json.dumps(r["symbols"]),
                 json.dumps(r["legacy_imports"]), int(r["entrypoint"]))
                for r in self._load_records()]

    def overview(self) -> dict[str, Any]:
        records = self._load_records()
        return {
            "files": len(records),
            "directories": sorted({
                r["path"].split("/")[0] for r in records if "/" in r["path"]
            })[:20],
            "entrypoints": [r["path"] for r in records
                            if r["entrypoint"]][:10],
            "symbols": list(dict.fromkeys(
                str(s["name"]) for r in records for s in r["symbols"]
                if s.get("name")))[:30],
        }

    @staticmethod
    def _evidence(reverse: dict[str, dict[str, dict[str, Any]]],
                  path: str, symbol: str) -> tuple[int, int, int, int]:
        test_direct = test_any = consumer_direct = consumer_any = 0
        for importer, info in reverse.get(path, {}).items():
            direct = symbol in info["names"]
            if ProjectIndex._is_test(importer):
                test_any += 1
                test_direct += int(direct)
            else:
                consumer_any += 1
                consumer_direct += int(direct)
        return test_direct, test_any, consumer_any, consumer_direct

    @staticmethod
    def _exact_paths(query: str, paths: set[str]) -> list[str]:
        normalized = (query or "").strip().strip("`'\"").replace("\\", "/")
        while normalized.startswith("./"):
            normalized = normalized[2:]
        if normalized in paths:
            return [normalized]
        tokens: list[str] = []
        for raw in _PATH_TOKEN.findall(query or ""):
            token = raw.replace("\\", "/")
            while token.startswith("./"):
                token = token[2:]
            if token not in tokens:
                tokens.append(token)
        exact = [token for token in tokens if token in paths]
        if exact:
            return exact
        suffixes = [sorted(p for p in paths if p.endswith("/" + token))[0]
                    for token in tokens
                    if "/" in token and len([p for p in paths
                                             if p.endswith("/" + token)]) == 1]
        return list(dict.fromkeys(suffixes))

    @staticmethod
    def _locations(record: dict[str, Any],
                   exact_symbols: set[str]) -> list[dict[str, Any]]:
        locations: list[dict[str, Any]] = []
        for symbol in record["symbols"]:
            name = str(symbol.get("name", ""))
            if name not in exact_symbols:
                continue
            try:
                line = int(symbol.get("line") or 0)
            except (TypeError, ValueError):
                line = 0
            entry = {"name": name, "kind": str(symbol.get("kind", "")),
                     "line": line}
            if entry not in locations:
                locations.append(entry)
            if len(locations) >= 4:
                break
        return locations

    def relevant(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        if not (query or "").strip():
            return []
        raw_limit = max(1, min(int(limit), 20))
        records = self._load_records()
        if not records:
            return []
        by_path = {record["path"]: record for record in records}
        edges, reverse, _ = self._build_graph(records)

        terms: list[str] = []
        identifiers: list[str] = []
        seen_terms: set[str] = set()
        seen_ids: set[str] = set()
        for token in _IDENTIFIER.findall(query or ""):
            if token not in seen_ids and len(identifiers) < _MAX_QUERY_TOKENS:
                seen_ids.add(token)
                identifiers.append(token)
            lowered = token.lower()
            if (len(lowered) >= 3 and lowered not in seen_terms
                    and len(terms) < _MAX_QUERY_TERMS):
                seen_terms.add(lowered)
                terms.append(lowered)
        identifier_set = set(identifiers)
        lowered_ids = {item.lower() for item in identifiers}

        exact_paths = self._exact_paths(query or "", set(by_path))
        exact_symbols: set[str] = set()
        symbol_candidates: dict[tuple[str, str], tuple[int, int, int, int]] = {}
        if not exact_paths:
            for record in records:
                for symbol in record["symbols"]:
                    name = str(symbol.get("name", ""))
                    if name in identifier_set or name.lower() in lowered_ids:
                        exact_symbols.add(name)
                        symbol_candidates[(record["path"], name)] = (
                            self._evidence(reverse, record["path"], name))
        primary_path: str | None = None
        primary_symbol: str | None = None
        if exact_paths:
            primary_path = exact_paths[0]
        elif symbol_candidates:
            primary_path, primary_symbol = min(
                symbol_candidates, key=lambda item: (
                    tuple(-value for value in symbol_candidates[item]),
                    item[0], item[1]))

        lexical: dict[str, int] = {}
        matched: dict[str, list[str]] = {}
        for record in records:
            path = record["path"]
            lowered_path = path.lower()
            symbols = [(str(s.get("name", "")), str(s.get("name", "")).lower())
                       for s in record["symbols"]]
            import_texts = []
            for descriptor in record["imports"]:
                module = str(descriptor.get("module", "") or "")
                level = min(int(descriptor.get("level") or 0), _MAX_LEVEL)
                display = ("." * level + module) if level else module
                if descriptor.get("names") and not module:
                    display = "." * level + ",".join(
                        str(name) for name in descriptor["names"])
                if display:
                    import_texts.append(display.lower())
            score = 0
            hits: list[str] = []
            for term in terms:
                if term in lowered_path:
                    score += 3
                    hits.append(term)
                for name, lowered_name in symbols:
                    if term in lowered_name:
                        score += 2
                        if name not in hits:
                            hits.append(name)
                if any(term in item for item in import_texts):
                    score += 1
            if score:
                lexical[path] = score
                matched[path] = hits[:8]

        dependencies: list[str] = []
        callers: list[str] = []
        tests: list[str] = []
        if primary_path is not None and primary_path in by_path:
            outgoing = edges.get(primary_path, {})
            for target in sorted(outgoing, key=lambda item: (
                    int(outgoing[item].get("line") or 0), item)):
                if target in by_path and target != primary_path:
                    dependencies.append(target)
                    if len(dependencies) >= _MAX_DEPENDENCIES:
                        break
            caller_ranked: list[tuple[int, int, str]] = []
            test_ranked: list[tuple[int, str]] = []
            for importer, info in reverse.get(primary_path, {}).items():
                if importer == primary_path or importer not in by_path:
                    continue
                direct = 0 if (primary_symbol is not None
                               and primary_symbol in info["names"]) else 1
                if self._is_test(importer):
                    test_ranked.append((direct, importer))
                else:
                    caller_ranked.append(
                        (direct, 1 if self._is_script(importer) else 0,
                         importer))
            caller_ranked.sort()
            callers = [p for _, _, p in caller_ranked[:_MAX_CALLERS]]
            test_ranked.sort()
            tests = [p for _, p in test_ranked[:_MAX_TESTS]]

        expansion_order: list[str] = []
        chosen = {primary_path} if primary_path is not None else set()
        width = max(len(dependencies), len(callers), len(tests))
        for index in range(width):
            for group in (dependencies, callers, tests):
                if index >= len(group):
                    continue
                path = group[index]
                if (path in chosen or path not in by_path
                        or lexical.get(path, 0) >= _STRONG_LEXICAL_SCORE):
                    continue
                chosen.add(path)
                expansion_order.append(path)
                if len(expansion_order) >= _MAX_EXPANSIONS:
                    break
            if len(expansion_order) >= _MAX_EXPANSIONS:
                break

        meta: dict[str, tuple[int, int]] = {}
        for path, base in lexical.items():
            if path in by_path:
                category = (0 if path == primary_path else
                            1 if base >= _STRONG_LEXICAL_SCORE else 1000)
                meta[path] = (category, base)
        if primary_path is not None and primary_path in by_path:
            meta[primary_path] = (0, meta.get(primary_path, (0, 0))[1])
        for rank, path in enumerate(expansion_order, start=2):
            existing = meta.get(path)
            if existing is None or existing[0] not in {0, 1}:
                meta[path] = (rank, lexical.get(path, 0))

        max_lexical = max(lexical.values(), default=0)
        ordered = sorted(meta, key=lambda path: (
            meta[path][0], -meta[path][1], path))[:raw_limit]
        results: list[dict[str, Any]] = []
        for path in ordered:
            record = by_path[path]
            category, base = meta[path]
            if category == 0:
                score = base + _PRIMARY_BOOST + max_lexical
            elif category == 1 or category >= 1000:
                score = base
            else:
                score = max(base, _WEAK_EXPANSION_SCORE)
            row: dict[str, Any] = {
                "path": path, "score": score,
                "symbols": [str(s.get("name", ""))
                            for s in record["symbols"][:8]],
                "matched": matched.get(path, []),
            }
            if category == 0 and exact_symbols:
                locations = self._locations(record, exact_symbols)
                if locations:
                    row["locations"] = locations
            results.append(row)
        return results
