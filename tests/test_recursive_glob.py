from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from my_agent.config import Config
from my_agent.tools.builtin import glob
from my_agent.tools.registry import ToolContext


class RecursiveGlobTests(unittest.TestCase):
    def test_scoped_recursive_patterns_include_zero_and_multiple_directories(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            names = ("top.py", "app/config.py", "app/nested/deep/config.py", "app/example.txt",
                     "tests/test_config.py", "tests/unit/test_extra.py", "other/test_config.py")
            for name in names:
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("# Fixture\n", encoding="utf-8")
            ctx = ToolContext(Config(workdir=root))

            def matches(pattern, path="."):
                return set(json.loads(glob(ctx, pattern, path))["matches"])

            self.assertEqual(matches("app/**/*.py"), {"app/config.py", "app/nested/deep/config.py"})
            self.assertEqual(matches("tests/**/**/test_*.py"), {"tests/test_config.py",
                                                               "tests/unit/test_extra.py"})
            self.assertEqual(matches("**/*.py", "tests"), {"test_config.py", "unit/test_extra.py"})
            self.assertEqual(matches("**/*.py"), {name for name in names if name.endswith(".py")})
            self.assertEqual(matches("config.py"), {"app/config.py", "app/nested/deep/config.py"})
            self.assertEqual(matches("other/*.py"), {"other/test_config.py"})
            self.assertEqual(matches("missing/**/*.py"), set())

    def test_recursive_matching_keeps_existing_safety_and_scan_filters(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp).resolve()
            root = parent / "workspace"
            root.mkdir()
            external = parent / "external.py"
            external.write_text("# Outside\n", encoding="utf-8")
            for name in ("app/ok.py", "app/ignored.py", "app/.env", "app/.git/config",
                         "app/__pycache__/cached.py"):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("# Fixture\n", encoding="utf-8")
            (root / ".gitignore").write_text("app/ignored.py\n", encoding="utf-8")
            try:
                (root / "app" / "linked.py").symlink_to(external)
            except (OSError, NotImplementedError):
                pass  # Symlink creation is not available on every host.
            ctx = ToolContext(Config(workdir=root))
            self.assertEqual(json.loads(glob(ctx, "app/**/*"))["matches"], ["app/ok.py"])
            self.assertIn("error", json.loads(glob(ctx, "**/*.py", "..")))

    def test_result_limit_is_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            directory = root / "app"
            directory.mkdir()
            for index in range(305):
                (directory / f"item{index:03}.py").touch()
            ctx = ToolContext(Config(workdir=root))
            self.assertEqual(len(json.loads(glob(ctx, "app/**/*.py"))["matches"]), 300)
