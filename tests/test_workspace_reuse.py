from __future__ import annotations

import json
import os
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from my_agent import gitignore
from my_agent.config import Config
from my_agent.tools.builtin import glob, grep
from my_agent.tools.registry import ToolContext


def _ctx(root: Path) -> ToolContext:
    return ToolContext(config=Config(
        workdir=root,
        session_dir=root / ".sessions",
        mcp_config=root / "mcp.json",
        memory_file=root / "memory.json",
        goals_file=root / "goals.json",
        permissions_file=root / "permissions.json",
    ))


def _write_fake_rg(directory: Path, body: str) -> Path:
    script = directory / "fake_rg"
    script.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


@unittest.skipUnless(os.name == "posix", "POSIX shell fake ripgrep")
class FakeRipgrepTests(unittest.TestCase):
    def setUp(self) -> None:
        gitignore.clear_matcher_cache()
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name).resolve()
        self.ctx = _ctx(self.root)
        (self.root / "a.py").write_text("alpha\nbeta\nalpha\n", encoding="utf-8")

    def tearDown(self) -> None:
        gitignore.clear_matcher_cache()
        self._temp.cleanup()

    def test_rg_keeps_multiple_matches_and_uses_consistent_flags(self) -> None:
        script = _write_fake_rg(
            self.root,
            'saw_hidden=0\nsaw_size=0\nsaw_env=0\nexpect_size=0\n'
            'for arg in "$@"; do\n'
            '  if [ "$expect_size" = 1 ]; then\n'
            '    [ "$arg" = "2M" ] || exit 9\n'
            '    saw_size=1; expect_size=0\n'
            '  fi\n'
            '  case "$arg" in\n'
            '    --max-count|--no-ignore) exit 9 ;;\n'
            '    --hidden) saw_hidden=1 ;;\n'
            '    --max-filesize) expect_size=1 ;;\n'
            '  esac\n'
            '  if [ "$arg" = "!**/.env" ]; then saw_env=1; fi\n'
            'done\n'
            '[ "$saw_hidden" = 1 ] || exit 9\n'
            '[ "$saw_size" = 1 ] || exit 9\n'
            '[ "$saw_env" = 1 ] || exit 9\n'
            "printf 'a.py:1: alpha\\na.py:2: alpha\\n'\n",
        )
        (self.root / ".gitignore").write_text("*.log\n", encoding="utf-8")
        with mock.patch.object(gitignore.shutil, "which", return_value=str(script)):
            data = json.loads(grep(self.ctx, "alpha"))
        self.assertEqual(data["engine"], "ripgrep")
        self.assertEqual(data["hits"], ["a.py:1: alpha", "a.py:2: alpha"])
        self.assertFalse(data["truncated"])

    def test_rg_args_exclude_protected_env_without_guarding_example(self) -> None:
        globs = gitignore._rg_exclude_globs()
        self.assertIn("!**/.env", globs)
        self.assertIn("!**/.env.local", globs)
        self.assertNotIn("!**/.env.example", globs)

    def test_rg_stderr_noise_does_not_deadlock(self) -> None:
        script = _write_fake_rg(
            self.root,
            'i=0\n'
            'while [ "$i" -lt 400 ]; do\n'
            '  i=$((i + 1))\n'
            '  printf "0123456789abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz0123456789\\n" >&2\n'
            'done\n'
            "printf 'a.py:1: alpha\\n'\n",
        )
        with mock.patch.object(gitignore.shutil, "which", return_value=str(script)):
            data = json.loads(grep(self.ctx, "alpha"))
        self.assertEqual(data["engine"], "ripgrep")
        self.assertEqual(data["hits"], ["a.py:1: alpha"])

    def test_unsupported_file_glob_falls_back_before_capping(self) -> None:
        (self.root / "src").mkdir()
        (self.root / "src" / "a.py").write_text("alpha\n", encoding="utf-8")
        script = _write_fake_rg(
            self.root,
            'touch rg_marker\n'
            'i=0\n'
            'while [ "$i" -lt 200 ]; do\n'
            '  i=$((i + 1))\n'
            '  printf "other.py:%s: alpha\\n" "$i"\n'
            'done\n',
        )
        with mock.patch.object(gitignore.shutil, "which", return_value=str(script)):
            data = json.loads(grep(self.ctx, "alpha", file_glob="src/*.py"))
        self.assertEqual(data["engine"], "python")
        self.assertEqual(data["hits"], ["src/a.py:1: alpha"])
        self.assertFalse((self.root / "rg_marker").exists())

    def test_rg_output_is_bounded_and_marked_truncated(self) -> None:
        script = _write_fake_rg(
            self.root,
            'i=0\n'
            'while [ "$i" -lt 3000 ]; do\n'
            '  i=$((i + 1))\n'
            '  printf "a.py:%s: alpha\\n" "$i"\n'
            'done\n',
        )
        with mock.patch.object(gitignore.shutil, "which", return_value=str(script)):
            data = json.loads(grep(self.ctx, "alpha"))
        self.assertEqual(data["engine"], "ripgrep")
        self.assertEqual(len(data["hits"]), 150)
        self.assertTrue(data["truncated"])

    def test_rg_falls_back_when_custom_ignore_rules_exist(self) -> None:
        script = _write_fake_rg(self.root, "exit 9")
        (self.root / ".emberignore").write_text("a.py\n", encoding="utf-8")
        with mock.patch.object(gitignore.shutil, "which", return_value=str(script)):
            self.assertIsNone(gitignore.ripgrep_hits("alpha", self.root))
            # Python fallback honours the .emberignore rule instead of calling rg.
            (self.root / ".emberignore").write_text("unrelated.txt\n", encoding="utf-8")
            data = json.loads(grep(self.ctx, "alpha"))
        self.assertEqual(data["engine"], "python")
        self.assertEqual(len(data["hits"]), 2)

    def test_rg_error_falls_back_to_python_engine(self) -> None:
        script = _write_fake_rg(self.root, "exit 2")
        with mock.patch.object(gitignore.shutil, "which", return_value=str(script)):
            data = json.loads(grep(self.ctx, "alpha"))
        self.assertEqual(data["engine"], "python")
        self.assertEqual(data["hits"], ["a.py:1: alpha", "a.py:3: alpha"])

    def test_rg_hits_are_filtered_for_protected_and_glob_paths(self) -> None:
        script = _write_fake_rg(
            self.root,
            "printf '.env:1: alpha\\n.env.example:1: alpha\\nb.txt:1: alpha\\n'",
        )
        (self.root / ".env").write_text("alpha\n", encoding="utf-8")
        (self.root / ".env.example").write_text("alpha\n", encoding="utf-8")
        (self.root / "b.txt").write_text("alpha\n", encoding="utf-8")
        with mock.patch.object(gitignore.shutil, "which", return_value=str(script)):
            data = json.loads(grep(self.ctx, "alpha"))
        self.assertEqual(data["engine"], "ripgrep")
        self.assertEqual(data["hits"],
                         [".env.example:1: alpha", "b.txt:1: alpha"])


class WorkspaceReuseTests(unittest.TestCase):
    def setUp(self) -> None:
        gitignore.clear_matcher_cache()
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name).resolve()
        self.ctx = _ctx(self.root)

    def tearDown(self) -> None:
        gitignore.clear_matcher_cache()
        self._temp.cleanup()

    def test_matcher_cache_reuses_and_invalidates_by_stamps(self) -> None:
        ignore = self.root / ".gitignore"
        ignore.write_text("*.log\n", encoding="utf-8")
        first = gitignore.matcher_for(self.root)
        second = gitignore.matcher_for(self.root)
        self.assertIs(first, second)
        self.assertTrue(first.ignored("debug.log"))
        self.assertFalse(first.ignored("debug.tmp"))

        ignore.write_text("*.tmp\n", encoding="utf-8")
        third = gitignore.matcher_for(self.root)
        self.assertIsNot(first, third)
        self.assertFalse(third.ignored("debug.log"))
        self.assertTrue(third.ignored("debug.tmp"))

        # Replacement with a new inode and different content invalidates too.
        ignore.unlink()
        ignore.write_text("build/\n", encoding="utf-8")
        fourth = gitignore.matcher_for(self.root)
        self.assertIsNot(fourth, third)
        self.assertTrue(fourth.ignored("build", is_dir=True))

    def test_matcher_cache_is_bounded(self) -> None:
        for index in range(gitignore._MATCHER_CACHE_MAX + 12):
            root = self.root / f"m{index:02d}"
            root.mkdir()
            (root / ".gitignore").write_text(f"*.{index}\n", encoding="utf-8")
            gitignore.matcher_for(root)
        self.assertLessEqual(len(gitignore._MATCHER_CACHE),
                             gitignore._MATCHER_CACHE_MAX)

    def test_traversal_is_deterministic_and_skips_defenses(self) -> None:
        for name in ("keep.py", "ignored.py", "custom.py", ".env",
                     "z.py", "app/one.py", "app/.git/config",
                     "app/__pycache__/cache.py", ".sessions/state.json"):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("# Fixture\n", encoding="utf-8")
        (self.root / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
        (self.root / ".emberignore").write_text("custom.py\n", encoding="utf-8")
        external = self.root.parent / f"outside_{self.root.name}.py"
        external.write_text("alpha\n", encoding="utf-8")
        self.addCleanup(lambda: external.unlink(missing_ok=True))
        try:
            (self.root / "linked.py").symlink_to(external)
        except (OSError, NotImplementedError):
            pass  # Symlink creation is not available on every host.
        first = [p.relative_to(self.root).as_posix()
                 for p in gitignore.iter_files(self.root)]
        second = [p.relative_to(self.root).as_posix()
                  for p in gitignore.iter_files(self.root)]
        self.assertEqual(first, second)
        self.assertEqual(first, [".emberignore", ".env", ".gitignore",
                                 "app/one.py", "keep.py", "z.py"])

        with mock.patch("my_agent.tools.builtin.ripgrep_hits", return_value=None):
            data = json.loads(grep(self.ctx, "Fixture"))
        self.assertNotIn("error", data)
        self.assertEqual({hit.split(":", 1)[0] for hit in data["hits"]},
                         {"app/one.py", "keep.py", "z.py"})
        self.assertIn("error", json.loads(grep(self.ctx, "x", path=".sessions")))
        self.assertIn("error", json.loads(glob(self.ctx, "*.json", path=".sessions")))

    def test_grep_and_glob_file_targets_errors_and_truncation(self) -> None:
        (self.root / "a.py").write_text("alpha\nbeta\nalpha\n", encoding="utf-8")
        (self.root / ".hidden.py").write_text("alpha\n", encoding="utf-8")
        (self.root / "many.py").write_text("alpha\n" * 155, encoding="utf-8")
        with mock.patch("my_agent.tools.builtin.ripgrep_hits", return_value=None):
            file_hits = json.loads(grep(self.ctx, "alpha", "a.py"))
            self.assertEqual(file_hits["engine"], "python")
            self.assertFalse(file_hits["truncated"])
            self.assertEqual(file_hits["hits"],
                             ["a.py:1: alpha", "a.py:3: alpha"])
            missing = json.loads(grep(self.ctx, "alpha", "missing.py"))
            self.assertIn("error", missing)
            self.assertIn("error", json.loads(glob(self.ctx, "*.py", "missing")))

            single = json.loads(glob(self.ctx, "*.py", "a.py"))
            self.assertEqual(single["matches"], ["a.py"])
            self.assertFalse(single["truncated"])

            hidden = json.loads(grep(self.ctx, "alpha", "."))
            self.assertIn(".hidden.py:1: alpha", hidden["hits"])

            capped = json.loads(grep(self.ctx, "alpha", "many.py"))
            self.assertEqual(len(capped["hits"]), 150)
            self.assertTrue(capped["truncated"])

            for index in range(305):
                (self.root / f"item{index:03d}.py").touch()
            capped_glob = json.loads(glob(self.ctx, "*.py"))
            self.assertEqual(len(capped_glob["matches"]), 300)
            self.assertTrue(capped_glob["truncated"])

    def test_python_grep_caps_file_size_and_skips_binary(self) -> None:
        (self.root / "big.py").write_text("alpha\n" * 400000, encoding="utf-8")
        (self.root / "binary.py").write_bytes(b"\x00alpha\n")
        (self.root / "ok.py").write_text("alpha\n", encoding="utf-8")
        with mock.patch("my_agent.tools.builtin.ripgrep_hits", return_value=None):
            data = json.loads(grep(self.ctx, "alpha"))
        self.assertEqual(data["hits"], ["ok.py:1: alpha"])

    def test_single_file_grep_applies_file_glob(self) -> None:
        (self.root / "a.py").write_text("alpha\n", encoding="utf-8")
        with mock.patch("my_agent.tools.builtin.ripgrep_hits", return_value=None):
            excluded = json.loads(
                grep(self.ctx, "alpha", "a.py", file_glob="*.txt"))
            included = json.loads(
                grep(self.ctx, "alpha", "a.py", file_glob="*.py"))
        self.assertEqual(excluded["hits"], [])
        self.assertFalse(excluded["truncated"])
        self.assertEqual(included["hits"], ["a.py:1: alpha"])

    def test_malformed_ignore_range_does_not_break_matching(self) -> None:
        (self.root / ".gitignore").write_text("[z-a]\n*.log\n",
                                              encoding="utf-8")
        (self.root / "a.py").write_text("# Fixture\n", encoding="utf-8")
        (self.root / "b.log").write_text("# Fixture\n", encoding="utf-8")
        matcher = gitignore.matcher_for(self.root)
        self.assertFalse(matcher.ignored("a.py"))
        self.assertTrue(matcher.ignored("b.log"))
        names = [p.name for p in gitignore.iter_files(self.root)]
        self.assertIn("a.py", names)
        self.assertNotIn("b.log", names)

    def test_ignore_rules_beyond_old_caps_are_not_dropped(self) -> None:
        lines = ["# " + ("x" * 120)] * 11000
        lines.append("*.secret")
        ignore = self.root / ".gitignore"
        ignore.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assertGreater(ignore.stat().st_size, 1_000_000)
        matcher = gitignore.matcher_for(self.root)
        self.assertTrue(matcher.ignored("hidden.secret"))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_symlinked_ignore_file_is_not_read(self) -> None:
        outside = self.root.parent / f"outside_ignore_{self.root.name}"
        outside.write_text("*.py\n", encoding="utf-8")
        self.addCleanup(lambda: outside.unlink(missing_ok=True))
        (self.root / "a.py").write_text("# Fixture\n", encoding="utf-8")
        try:
            (self.root / ".gitignore").symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation unavailable")
        matcher = gitignore.matcher_for(self.root)
        self.assertFalse(matcher.ignored("a.py"))
        names = [p.name for p in gitignore.iter_files(self.root)]
        self.assertIn("a.py", names)

    def test_nested_gitignore_overrides_root_rules(self) -> None:
        (self.root / ".gitignore").write_text("*.log\n", encoding="utf-8")
        (self.root / "app").mkdir()
        (self.root / "app" / ".gitignore").write_text(
            "secret.py\n!keep.log\n", encoding="utf-8")
        for name in ("app/secret.py", "app/keep.py", "app/notes.log",
                     "app/keep.log"):
            (self.root / name).write_text("# Fixture\n", encoding="utf-8")
        names = [p.relative_to(self.root).as_posix()
                 for p in gitignore.iter_files(self.root)]
        self.assertIn("app/keep.py", names)
        self.assertIn("app/keep.log", names)
        self.assertNotIn("app/secret.py", names)
        self.assertNotIn("app/notes.log", names)

    def test_matcher_cache_is_thread_safe_under_eviction(self) -> None:
        roots = []
        for index in range(gitignore._MATCHER_CACHE_MAX + 10):
            root = self.root / f"t{index:02d}"
            root.mkdir()
            (root / ".gitignore").write_text(f"*.{index}\n", encoding="utf-8")
            roots.append(root)
        errors: list[BaseException] = []

        def worker(offset: int) -> None:
            try:
                for step in range(80):
                    root = roots[(offset + step * 7) % len(roots)]
                    gitignore.matcher_for(root)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(index,))
                   for index in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertLessEqual(len(gitignore._MATCHER_CACHE),
                             gitignore._MATCHER_CACHE_MAX)


if __name__ == "__main__":
    unittest.main()
