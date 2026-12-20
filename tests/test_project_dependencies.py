"""Dependency-aware project index retrieval and migration tests."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from my_agent.project_index import ProjectIndex
from my_agent.safety import register_control_root


class ProjectDependencyTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "workspace"
        self.root.mkdir()
        self.db = self.root / ".sessions" / "project_index.sqlite"

    def write(self, rel: str, text: str) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def build(self, force: bool = False) -> tuple[ProjectIndex, dict[str, int]]:
        index = ProjectIndex(self.db, self.root)
        return index, index.build(force=force)

    def paths(self, index: ProjectIndex, query: str, limit: int = 8) -> list[str]:
        return [row["path"] for row in index.relevant(query, limit=limit)]

    def test_exact_symbol_orders_primary_dependency_caller_test_with_lines(self) -> None:
        self.write("pkg/__init__.py", '"""Package."""\n')
        self.write(
            "pkg/storage.py",
            "def persist(rows):\n"
            "    return list(rows)\n",
        )
        self.write(
            "pkg/engine.py",
            '"""Engine."""\n'
            "from . import storage\n\n"
            "def run_pipeline(rows):\n"
            "    return storage.persist(rows)\n",
        )
        self.write(
            "pkg/cli.py",
            "from . import engine\n\n"
            "def main(rows):\n"
            "    return engine.run_pipeline(rows)\n",
        )
        self.write(
            "tests/test_pipeline.py",
            "from pkg.engine import run_pipeline\n\n"
            "def test_run_pipeline():\n"
            "    assert run_pipeline([1]) == [1]\n",
        )
        index, stats = self.build()
        self.assertEqual(stats, {"files": 5, "updated": 5})
        self.assertEqual(index.build(), {"files": 5, "updated": 0})
        results = index.relevant("run_pipeline", limit=5)
        paths = [row["path"] for row in results]
        self.assertEqual(paths[0], "pkg/engine.py")
        self.assertEqual(
            set(paths[:4]),
            {"pkg/engine.py", "pkg/storage.py", "pkg/cli.py",
             "tests/test_pipeline.py"},
        )
        self.assertEqual(len(paths), len(set(paths)))
        primary = results[0]
        self.assertGreater(primary["score"], results[1]["score"])
        self.assertIn(
            {"name": "run_pipeline", "kind": "function", "line": 4},
            primary.get("locations", []),
        )
        for row in results:
            self.assertIn("path", row)
            self.assertIn("score", row)
            self.assertIn("symbols", row)
            self.assertIn("matched", row)

    def test_exact_path_hit_and_ambiguous_symbol_avoid_decoy(self) -> None:
        self.write(
            "payments/invoice_store.py",
            "def load_invoice(value):\n"
            "    return value\n",
        )
        self.write(
            "payments/invoice_router.py",
            "from payments.invoice_store import load_invoice\n\n"
            "def invoice_router(value):\n"
            "    return load_invoice(value)\n",
        )
        self.write(
            "payments/checkout.py",
            "from payments.invoice_router import invoice_router\n\n"
            "def use_invoice_router(value):\n"
            "    return invoice_router(value)\n",
        )
        self.write(
            "tests/test_invoice_router.py",
            "from payments.invoice_router import invoice_router\n\n"
            "def test_invoice_router():\n"
            "    assert invoice_router(1) == 1\n",
        )
        self.write(
            "legacy/invoice_router.py",
            "from . import legacy_support\n\n"
            "def invoice_router(value):\n"
            "    return legacy_support.ENABLED\n",
        )
        self.write("legacy/legacy_support.py", "ENABLED = True\n")
        self.write(
            "legacy/adapter.py",
            "from .invoice_router import invoice_router\n\n"
            "def forward(value):\n"
            "    return invoice_router(value)\n",
        )
        index, _ = self.build()

        path_rows = index.relevant("payments/invoice_router.py", limit=5)
        path_names = [row["path"] for row in path_rows]
        self.assertEqual(path_names[0], "payments/invoice_router.py")
        self.assertNotEqual(path_names[0], "legacy/invoice_router.py")
        for expected in (
            "payments/invoice_store.py",
            "payments/checkout.py",
            "tests/test_invoice_router.py",
        ):
            self.assertIn(expected, path_names)

        first = self.paths(index, "invoice_router", limit=5)
        second = self.paths(index, "invoice_router", limit=5)
        self.assertEqual(first, second)
        self.assertEqual(first[0], "payments/invoice_router.py")
        self.assertIn("tests/test_invoice_router.py", first)
        self.assertNotIn("legacy/invoice_router.py", first[:1])

    def test_relative_parent_init_reexport_and_src_layout(self) -> None:
        self.write("src/wh_pkg/__init__.py", "from .engine import seal_manifest\n")
        self.write(
            "src/wh_pkg/shared.py",
            "def helper(value):\n"
            "    return value\n",
        )
        self.write(
            "src/wh_pkg/storage.py",
            "from . import shared\n\n"
            "def persist(rows):\n"
            "    return shared.helper(rows)\n",
        )
        self.write(
            "src/wh_pkg/engine.py",
            "from . import storage\n\n"
            "def seal_manifest(rows):\n"
            "    return storage.persist(rows)\n",
        )
        self.write(
            "src/wh_pkg/cli.py",
            "from . import engine\n\n"
            "def main(rows):\n"
            "    return engine.seal_manifest(rows)\n",
        )
        self.write(
            "src/wh_pkg/sub/__init__.py",
            '"""Sub package."""\n',
        )
        self.write(
            "src/wh_pkg/sub/worker.py",
            "from ..shared import helper\n\n"
            "def work(value):\n"
            "    return helper(value)\n",
        )
        self.write(
            "tests/test_behavior.py",
            "from wh_pkg import seal_manifest\n\n"
            "def test_behavior():\n"
            "    assert seal_manifest([1]) == [1]\n",
        )
        index, _ = self.build()
        paths = self.paths(index, "seal_manifest", limit=6)
        self.assertEqual(paths[0], "src/wh_pkg/engine.py")
        for expected in (
            "src/wh_pkg/storage.py",
            "src/wh_pkg/cli.py",
            "src/wh_pkg/__init__.py",
            "tests/test_behavior.py",
        ):
            self.assertIn(expected, paths)
        self.assertNotIn("src/wh_pkg/sub/worker.py", paths)

        worker_paths = self.paths(index, "work", limit=5)
        self.assertEqual(worker_paths[0], "src/wh_pkg/sub/worker.py")

    def test_build_never_executes_indexed_modules(self) -> None:
        self.write(
            "danger.py",
            "from pathlib import Path\n"
            "Path(__file__).with_name('executed.marker').write_text('bad')\n"
            "raise RuntimeError('must not be imported')\n\n"
            "def harmless_symbol():\n"
            "    return 1\n",
        )
        index, _ = self.build()
        self.assertFalse((self.root / "executed.marker").exists())
        self.assertEqual(self.paths(index, "harmless_symbol")[0], "danger.py")

    def test_migrates_legacy_import_cache_lazily(self) -> None:
        self.write("pkg/__init__.py", '"""Package."""\n')
        self.write(
            "pkg/base.py",
            "def base_value():\n"
            "    return 1\n",
        )
        self.write(
            "pkg/main.py",
            "from . import base\n\n"
            "def legacy_entry():\n"
            "    return base.base_value()\n",
        )
        self.db.parent.mkdir(parents=True, exist_ok=True)
        root_key = str(self.root.resolve())
        with sqlite3.connect(self.db) as conn:
            conn.execute(
                "CREATE TABLE files ("
                "root TEXT NOT NULL, path TEXT NOT NULL, mtime REAL NOT NULL, "
                "mtime_ns INTEGER, size INTEGER NOT NULL, symbols TEXT NOT NULL, "
                "imports TEXT NOT NULL, entrypoint INTEGER NOT NULL DEFAULT 0, "
                "PRIMARY KEY (root, path))")
            for rel, symbols in (
                ("pkg/__init__.py", []),
                ("pkg/base.py", [{"name": "base_value", "kind": "function",
                                  "line": 1}]),
                ("pkg/main.py", [{"name": "legacy_entry", "kind": "function",
                                  "line": 3}]),
            ):
                stat = (self.root / rel).stat()
                conn.execute(
                    "INSERT INTO files VALUES (?,?,?,?,?,?,?,?)",
                    (root_key, rel, stat.st_mtime, stat.st_mtime_ns,
                     stat.st_size, json.dumps(symbols), "[]", 0))
            tables = {row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertNotIn("file_imports", tables)

        index = ProjectIndex(self.db, self.root)
        # Reading a legacy row before rebuilding lazily parses its source.
        before_build = self.paths(index, "legacy_entry", limit=5)
        self.assertEqual(before_build[0], "pkg/main.py")
        self.assertIn("pkg/base.py", before_build)

        stats = index.build()
        self.assertEqual(stats, {"files": 3, "updated": 3})
        self.assertEqual(index.build(), {"files": 3, "updated": 0})
        with sqlite3.connect(self.db) as conn:
            detailed = conn.execute(
                "SELECT imports FROM file_imports WHERE root=? AND path=?",
                (root_key, "pkg/main.py")).fetchone()
        self.assertIsNotNone(detailed)
        records = json.loads(detailed[0])
        self.assertEqual(records[0]["kind"], "from")
        self.assertEqual(records[0]["level"], 1)
        self.assertEqual(records[0]["names"], ["base"])
        after_build = self.paths(index, "legacy_entry", limit=5)
        self.assertIn("pkg/base.py", after_build)

    def test_changes_deletions_and_protected_scope_are_not_stale(self) -> None:
        self.write("pkg/__init__.py", '"""Package."""\n')
        self.write("pkg/old_dep.py", "def old_value():\n    return 1\n")
        self.write("pkg/new_dep.py", "def new_value():\n    return 2\n")
        self.write(
            "pkg/primary.py",
            "from . import old_dep\n\n"
            "def primary_entry():\n"
            "    return old_dep.old_value()\n",
        )
        self.write("private/__init__.py", '"""Private package."""\n')
        self.write("private/secret.py", "def secret_value():\n    return 3\n")
        self.write(
            "pkg/uses_private.py",
            "from private import secret\n\n"
            "def private_call():\n"
            "    return secret.secret_value()\n",
        )
        index, _ = self.build()
        first = self.paths(index, "primary_entry", limit=5)
        self.assertIn("pkg/old_dep.py", first)
        self.assertNotIn("pkg/new_dep.py", first)

        # Change an import: the old dependency must disappear after rebuild.
        self.write(
            "pkg/primary.py",
            "from . import new_dep\n\n"
            "def primary_entry():\n"
            "    return new_dep.new_value()\n",
        )
        index, stats = self.build()
        self.assertEqual(stats["updated"], 1)
        changed = self.paths(index, "primary_entry", limit=5)
        self.assertIn("pkg/new_dep.py", changed)
        self.assertNotIn("pkg/old_dep.py", changed)

        # Delete both dependency files and make sure rows/side metadata go.
        (self.root / "pkg/new_dep.py").unlink()
        (self.root / "pkg/old_dep.py").unlink()
        index, stats = self.build()
        self.assertEqual(stats["files"], 5)
        deleted = self.paths(index, "primary_entry", limit=5)
        self.assertEqual(deleted[0], "pkg/primary.py")
        self.assertNotIn("pkg/new_dep.py", deleted)
        with sqlite3.connect(self.db) as conn:
            side_paths = [row[0] for row in conn.execute(
                "SELECT path FROM file_imports WHERE root=?",
                (str(self.root.resolve()),))]
        self.assertNotIn("pkg/new_dep.py", side_paths)
        self.assertNotIn("pkg/old_dep.py", side_paths)

        # A newly protected root is hidden from graph reads even before build.
        private_before = self.paths(index, "private_call", limit=5)
        self.assertIn("private/secret.py", private_before)
        register_control_root(self.root / "private")
        private_after = self.paths(index, "private_call", limit=5)
        self.assertEqual(private_after[0], "pkg/uses_private.py")
        self.assertNotIn("private/secret.py", private_after)
        index.build()
        self.assertEqual(self.paths(index, "private_call", limit=5),
                         ["pkg/uses_private.py"])

    def test_ambiguous_symbols_use_consumer_and_test_evidence_deterministically(self) -> None:
        self.write("alpha/__init__.py", '"""Alpha."""\n')
        self.write("alpha/core.py", "def shared_name():\n    return 1\n")
        self.write(
            "alpha/consumer.py",
            "from . import core\n\n"
            "def alpha_use():\n"
            "    return core.shared_name()\n",
        )
        self.write(
            "tests/test_alpha.py",
            "from alpha.core import shared_name\n\n"
            "def test_shared():\n"
            "    assert shared_name() == 1\n",
        )
        self.write("beta/__init__.py", '"""Beta."""\n')
        self.write("beta/core.py", "def shared_name():\n    return 2\n")
        self.write(
            "beta/consumer.py",
            "from .core import shared_name\n\n"
            "def beta_use():\n"
            "    return shared_name()\n",
        )
        self.write("zeta.py", "def tie_symbol():\n    return 1\n")
        self.write("alpha_tie.py", "def tie_symbol():\n    return 2\n")
        index, _ = self.build()
        runs = [self.paths(index, "shared_name", limit=5) for _ in range(3)]
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[1], runs[2])
        self.assertEqual(runs[0][0], "alpha/core.py")
        self.assertIn("tests/test_alpha.py", runs[0])
        ties = [self.paths(index, "tie_symbol", limit=5) for _ in range(2)]
        self.assertEqual(ties[0][0], "alpha_tie.py")
        self.assertEqual(ties[0], ties[1])

    def test_ambiguous_imports_resolve_by_package_and_layout(self) -> None:
        self.write("shared.py", "def shared_value():\n    return 1\n")
        self.write("src/shared.py", "def shared_value():\n    return 2\n")
        self.write(
            "root_user.py",
            "from shared import shared_value\n\n"
            "def root_entry():\n"
            "    return shared_value()\n",
        )
        self.write(
            "src/src_user.py",
            "from shared import shared_value\n\n"
            "def src_entry():\n"
            "    return shared_value()\n",
        )
        self.write(
            "explicit_src_user.py",
            "from src.shared import shared_value\n\n"
            "def explicit_src_entry():\n"
            "    return shared_value()\n",
        )
        self.write("alpha/__init__.py", '"""Alpha."""\n')
        self.write("alpha/util.py", "def helper():\n    return 1\n")
        self.write(
            "alpha/main.py",
            "from . import util\n\n"
            "def alpha_entry():\n"
            "    return util.helper()\n",
        )
        self.write("beta/__init__.py", '"""Beta."""\n')
        self.write("beta/util.py", "def helper():\n    return 2\n")
        self.write(
            "beta/main.py",
            "from . import util\n\n"
            "def beta_entry():\n"
            "    return util.helper()\n",
        )
        index, _ = self.build()
        root_paths = self.paths(index, "root_entry", limit=5)
        self.assertIn("shared.py", root_paths)
        self.assertNotIn("src/shared.py", root_paths)
        src_paths = self.paths(index, "src_entry", limit=5)
        self.assertIn("src/shared.py", src_paths)
        self.assertNotIn("shared.py", src_paths)
        explicit_paths = self.paths(index, "explicit_src_entry", limit=5)
        self.assertIn("src/shared.py", explicit_paths)
        self.assertNotIn("shared.py", explicit_paths)
        alpha_paths = self.paths(index, "alpha_entry", limit=5)
        self.assertIn("alpha/util.py", alpha_paths)
        self.assertNotIn("beta/util.py", alpha_paths)
        beta_paths = self.paths(index, "beta_entry", limit=5)
        self.assertIn("beta/util.py", beta_paths)
        self.assertNotIn("alpha/util.py", beta_paths)

    def test_cycles_and_duplicate_edges_are_bounded_and_unique(self) -> None:
        self.write(
            "pkg/__init__.py",
            '"""Package."""\n',
        )
        self.write(
            "pkg/a.py",
            "from . import b\n"
            "import pkg.a\n\n"
            "def cycle_a():\n"
            "    return b.cycle_b()\n",
        )
        self.write(
            "pkg/b.py",
            "from . import a\n\n"
            "def cycle_b():\n"
            "    return a.cycle_a()\n",
        )
        self.write(
            "pkg/c.py",
            "from . import a\n"
            "from . import a as again\n\n"
            "def cycle_c():\n"
            "    return a.cycle_a()\n",
        )
        index, _ = self.build()
        rows = index.relevant("cycle_a", limit=20)
        paths = [row["path"] for row in rows]
        self.assertEqual(paths[0], "pkg/a.py")
        self.assertEqual(len(paths), len(set(paths)))
        self.assertIn("pkg/b.py", paths)
        self.assertIn("pkg/c.py", paths)

    def test_expansions_are_capped_and_do_not_flood(self) -> None:
        self.write("pkg/__init__.py", '"""Package."""\n')
        dep_names = ", ".join(f"dep_{number:02d}" for number in range(10))
        self.write(
            "pkg/core.py",
            f"from . import {dep_names}\n\n"
            "def hub():\n"
            "    return 1\n",
        )
        for number in range(10):
            self.write(
                f"pkg/dep_{number:02d}.py",
                f"def dep_value_{number:02d}():\n    return {number}\n",
            )
            self.write(
                f"pkg/caller_{number:02d}.py",
                "from . import core\n\n"
                f"def invoke_core_{number:02d}():\n"
                "    return core.hub()\n",
            )
            self.write(
                f"tests/test_caller_{number:02d}.py",
                "from pkg.core import hub\n\n"
                f"def test_module_{number:02d}():\n"
                "    assert hub() == 1\n",
            )
        index, _ = self.build()
        rows = index.relevant("hub", limit=20)
        paths = [row["path"] for row in rows]
        self.assertEqual(paths[0], "pkg/core.py")
        self.assertEqual(len(paths), len(set(paths)))
        dependencies = [path for path in paths
                        if path.startswith("pkg/dep_")]
        callers = [path for path in paths
                   if path.startswith("pkg/caller_")]
        tests = [path for path in paths
                 if path.startswith("tests/test_caller_")]
        self.assertLessEqual(len(dependencies), 3)
        self.assertLessEqual(len(callers), 3)
        self.assertLessEqual(len(tests), 3)
        self.assertLessEqual(len(paths) - 1, 8)
        self.assertLessEqual(len(index.relevant("hub", limit=2)), 2)
        self.assertEqual(self.paths(index, "hub", limit=0), ["pkg/core.py"])

    def test_round_robin_expansions_and_application_caller_priority(self) -> None:
        self.write("pkg/__init__.py", '"""Package."""\n')
        self.write("pkg/dep_a.py", "def dep_a():\n    return 1\n")
        self.write("pkg/dep_b.py", "def dep_b():\n    return 2\n")
        self.write(
            "pkg/core.py",
            "from . import dep_a\n"
            "from . import dep_b\n\n"
            "def round_robin_symbol():\n"
            "    return dep_a() + dep_b()\n\n"
            "def round_robin_symbol_helper():\n"
            "    return round_robin_symbol()\n",
        )
        self.write(
            "app/app_caller.py",
            "from pkg.core import round_robin_symbol\n\n"
            "def invoke_app():\n"
            "    return round_robin_symbol()\n",
        )
        self.write(
            "benchmarks/bench.py",
            "from pkg.core import round_robin_symbol\n\n"
            "def invoke_bench():\n"
            "    return round_robin_symbol()\n",
        )
        self.write(
            "tests/test_one.py",
            "from pkg.core import round_robin_symbol\n\n"
            "def test_one():\n"
            "    assert round_robin_symbol() == 3\n",
        )
        self.write(
            "tests/test_two.py",
            "from pkg.core import round_robin_symbol\n\n"
            "def test_two():\n"
            "    assert round_robin_symbol() == 3\n",
        )
        index, _ = self.build()
        rows = index.relevant("round_robin_symbol", limit=8)
        self.assertEqual(
            [row["path"] for row in rows],
            [
                "pkg/core.py",
                "pkg/dep_a.py",
                "app/app_caller.py",
                "tests/test_one.py",
                "pkg/dep_b.py",
                "benchmarks/bench.py",
                "tests/test_two.py",
            ],
        )
        self.assertEqual(
            [item["name"] for item in rows[0]["locations"]],
            ["round_robin_symbol"],
        )
        self.assertTrue(all("locations" not in row for row in rows[1:]))

    def test_legacy_cache_skips_symlink_escape_and_invalid_paths(self) -> None:
        outside = self.root.parent / "outside"
        outside.mkdir()
        (outside / "leak.py").write_text(
            "def outside_leak_symbol():\n    return 1\n",
            encoding="utf-8",
        )
        link = self.root / "linked"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("filesystem does not support symlinks")
        self.db.parent.mkdir(parents=True, exist_ok=True)
        root_key = str(self.root.resolve())
        with sqlite3.connect(self.db) as conn:
            conn.execute(
                "CREATE TABLE files ("
                "root TEXT NOT NULL, path TEXT NOT NULL, mtime REAL NOT NULL, "
                "mtime_ns INTEGER, size INTEGER NOT NULL, symbols TEXT NOT NULL, "
                "imports TEXT NOT NULL, entrypoint INTEGER NOT NULL DEFAULT 0, "
                "PRIMARY KEY (root, path))")
            for path in ("linked/leak.py", "../outside/leak.py",
                         str(outside / "leak.py")):
                conn.execute(
                    "INSERT INTO files VALUES (?,?,?,?,?,?,?,?)",
                    (root_key, path, 1.0, 1, 1, "[]", "[]", 0))
        index = ProjectIndex(self.db, self.root)
        self.assertEqual(index.overview(), {
            "files": 0, "directories": [], "entrypoints": [], "symbols": [],
        })
        self.assertEqual(index.relevant("outside_leak_symbol"), [])
        self.assertEqual(index.relevant("leak"), [])

    def test_malformed_descriptor_level_is_ignored_safely(self) -> None:
        self.write("pkg/__init__.py", '"""Package."""\n')
        self.write("pkg/base.py", "def base_value():\n    return 1\n")
        self.write(
            "pkg/main.py",
            "from . import base\n\n"
            "def malformed_level_entry():\n"
            "    return base.base_value()\n",
        )
        index, _ = self.build()
        with sqlite3.connect(self.db) as conn:
            conn.execute(
                "UPDATE file_imports SET imports=? WHERE root=? AND path=?",
                (json.dumps([{
                    "kind": "from", "module": "", "level": 10 ** 9,
                    "names": ["base"], "line": 1,
                }]), str(self.root.resolve()), "pkg/main.py"))
        rows = index.relevant("malformed_level_entry", limit=5)
        self.assertEqual(rows[0]["path"], "pkg/main.py")
        self.assertNotIn("pkg/base.py", [row["path"] for row in rows])

    def test_legacy_parse_api_and_compact_result_shape_preserved(self) -> None:
        self.write(
            "legacy.py",
            "import os.path\n"
            "from pkg.sub import value\n\n"
            "def legacy_func():\n"
            "    return value\n",
        )
        symbols, imports, entrypoint = ProjectIndex._parse(
            self.root / "legacy.py")
        self.assertEqual([symbol["name"] for symbol in symbols],
                         ["legacy_func"])
        self.assertEqual(imports, ["os", "pkg"])
        self.assertFalse(entrypoint)
        index, _ = self.build()
        self.assertEqual(index.overview()["symbols"], ["legacy_func"])
        rows = index.relevant("legacy_func")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["path"], "legacy.py")
        self.assertIn("locations", rows[0])
        self.assertEqual(rows[0]["locations"][0]["line"], 4)


if __name__ == "__main__":
    unittest.main()
