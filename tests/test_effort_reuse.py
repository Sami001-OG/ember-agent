"""Bounded per-process reuse for repeated levels_for lookups."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from my_agent import efforts
from my_agent.config import Config
from my_agent.efforts import cache_path, levels_for


class EffortReuseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            permissions_file=self.root / "permissions.json",
            goals_file=self.root / "goals.json")
        efforts._reset_reuse_cache()

    def tearDown(self) -> None:
        efforts._reset_reuse_cache()
        self.tmp.cleanup()

    def _write(self, models, **extra):
        path = cache_path(self.config)
        path.write_text(json.dumps({"at": 1, "etag": '"x"', **extra,
                                    "models": models}), encoding="utf-8")
        return path

    def _write_full(self, data):
        path = cache_path(self.config)
        path.write_text(json.dumps({"at": 1, "etag": '"x"', **data}),
                        encoding="utf-8")
        return path

    def _counting_route(self):
        calls = []
        real = efforts._levels_for_data

        def counting(data, provider, model_name):
            calls.append((provider, model_name))
            return real(data, provider, model_name)

        return calls, counting

    def test_repeated_lookups_reuse_one_computation(self) -> None:
        self._write({"acme/widget": ["low", "high"]})
        calls, counting = self._counting_route()
        with mock.patch.object(efforts, "_levels_for_data", counting):
            for _ in range(50):
                self.assertEqual(
                    levels_for(self.config, "acme", "acme/widget"),
                    {"low", "high"})
        self.assertEqual(len(calls), 1)
        self.assertLessEqual(len(efforts._reuse), efforts._REUSE_MAX)

    def test_each_call_gets_a_fresh_mutable_set(self) -> None:
        self._write({"acme/widget": ["low", "high"]})
        first = levels_for(self.config, "acme", "acme/widget")
        self.assertIsInstance(first, set)
        first.add("max")
        first.discard("low")
        second = levels_for(self.config, "acme", "acme/widget")
        self.assertEqual(second, {"low", "high"})
        self.assertIsNot(first, second)
        # Empty results are fresh sets too, never a shared/cached set.
        empty_a = levels_for(self.config, "acme", "acme/missing")
        empty_b = levels_for(self.config, "acme", "acme/missing")
        self.assertEqual(empty_a, set())
        self.assertEqual(empty_b, set())
        self.assertIsNot(empty_a, empty_b)
        empty_a.add("low")
        self.assertEqual(levels_for(self.config, "acme", "acme/missing"), set())

    def test_none_is_distinct_from_empty_and_not_sticky(self) -> None:
        # No catalog file: unknown (None), cached under the absence key.
        self.assertIsNone(levels_for(self.config, "acme", "acme/widget"))
        self.assertIsNone(levels_for(self.config, "acme", "acme/widget"))
        path = self._write({"acme/widget": ["low"]})
        # Creation changes the stat identity, so the cached None is dropped.
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})
        # A fetched catalog with no match is known-empty, not None.
        levels = levels_for(self.config, "acme", "acme/other")
        self.assertIsNotNone(levels)
        self.assertEqual(levels, set())
        # Deletion returns to unknown instead of reusing the old set.
        path.unlink()
        self.assertIsNone(levels_for(self.config, "acme", "acme/widget"))
        self.assertIsNone(levels_for(self.config, "acme", "acme/other"))

    def test_provider_and_model_are_part_of_the_key(self) -> None:
        self._write_full({
            "providers": {
                "acme": {"acme/widget": ["low"]},
                "other": {"acme/widget": ["high"]},
            },
            "models": {}})
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})
        self.assertEqual(levels_for(self.config, "other", "acme/widget"),
                         {"high"})
        self.assertEqual(levels_for(self.config, "acme", "acme/other"), set())

    def test_atomic_replace_invalidates(self) -> None:
        path = self._write({"acme/widget": ["low"]})
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})
        efforts._write(path, {"at": 2, "models": {
            "acme/widget": ["high", "max"]}})
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"high", "max"})

    def test_in_place_rewrite_and_mtime_invalidate(self) -> None:
        path = self._write({"acme/widget": ["low"]})
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})
        # Same byte length, new content; bump mtime explicitly so the check
        # does not depend on the filesystem clock's granularity.
        path.write_text(json.dumps({"at": 1, "etag": '"x"', "models":
                                    {"acme/widget": ["max"]}}),
                        encoding="utf-8")
        info = path.stat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"max"})
        self._write({"acme/widget": ["low", "medium"]})
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low", "medium"})

    def test_malformed_catalog_is_not_sticky(self) -> None:
        path = cache_path(self.config)
        path.write_text("{not json", encoding="utf-8")
        self.assertIsNone(levels_for(self.config, "acme", "acme/widget"))
        self.assertIsNone(levels_for(self.config, "acme", "acme/widget"))
        path.write_text("[1, 2, 3]", encoding="utf-8")
        self.assertIsNone(levels_for(self.config, "acme", "acme/widget"))
        self._write({"acme/widget": ["low"]})
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})

    def test_transient_errors_are_not_cached(self) -> None:
        calls = {"n": 0}

        def boom(*args, **kwargs):
            calls["n"] += 1
            raise RuntimeError("transient read failure")

        with mock.patch.object(efforts, "_levels_for_data", boom):
            for _ in range(3):
                with self.assertRaises(RuntimeError):
                    levels_for(self.config, "acme", "acme/widget")
        self.assertEqual(calls["n"], 3)
        self.assertEqual(len(efforts._reuse), 0)
        # Once the failure clears, a normal lookup succeeds.
        self._write({"acme/widget": ["low"]})
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})

    def test_transient_read_failure_is_not_cached(self) -> None:
        self._write({"acme/widget": ["low"]})
        failures = []

        def failing(path):
            failures.append(path)
            return {}, False

        with mock.patch.object(efforts, "_read_checked", failing):
            self.assertIsNone(levels_for(self.config, "acme", "acme/widget"))
        self.assertEqual(len(failures), 1)
        # The stat identity never changed, so the failed read must not stick.
        self.assertEqual(len(efforts._reuse), 0)
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})

    def test_read_race_is_not_cached(self) -> None:
        path = self._write({"acme/widget": ["low"]})
        real = efforts._read_checked

        def racing(path_arg):
            data, readable = real(path_arg)
            # The catalog changes right after this call's read.
            path.write_text(json.dumps({
                "at": 2, "models": {"acme/widget": ["high"]}}),
                encoding="utf-8")
            return data, readable

        with mock.patch.object(efforts, "_read_checked", racing):
            self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                             {"low"})
        # The stamp moved during the call, so the raced result was not stored.
        self.assertEqual(len(efforts._reuse), 0)
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"high"})

    def test_reuse_is_bounded_and_evicts_least_recently_used(self) -> None:
        self._write({})
        calls, counting = self._counting_route()
        with mock.patch.object(efforts, "_REUSE_MAX", 4), \
                mock.patch.object(efforts, "_levels_for_data", counting):
            for index in range(10):
                levels_for(self.config, "acme", f"model-{index}")
            self.assertEqual(len(efforts._reuse), 4)
            before = len(calls)
            # The most recent route is still reused.
            levels_for(self.config, "acme", "model-9")
            self.assertEqual(len(calls), before)
            # The oldest was evicted and recomputed.
            levels_for(self.config, "acme", "model-0")
            self.assertEqual(len(calls), before + 1)
            self.assertEqual(len(efforts._reuse), 4)

    def test_concurrent_lookups_are_thread_safe(self) -> None:
        names = [f"vendor/model-{index}" for index in range(40)]
        self._write({name: ["low", "high"] for name in names})
        errors: list[object] = []
        barrier = threading.Barrier(8)

        def worker(offset: int) -> None:
            try:
                barrier.wait(timeout=10)
                for step in range(40):
                    name = names[(step + offset) % len(names)]
                    got = levels_for(self.config, "acme", name)
                    if got != {"low", "high"}:
                        errors.append((name, got))
                        return
                    # Caller-local mutation must never leak to other threads.
                    got.add("max")
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(index,))
                   for index in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        self.assertEqual(errors, [])
        self.assertLessEqual(len(efforts._reuse), efforts._REUSE_MAX)
        self.assertEqual(levels_for(self.config, "acme", names[0]),
                         {"low", "high"})

    def test_patched_load_is_honoured_without_stale_reuse(self) -> None:
        self._write({"acme/widget": ["low"]})
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})
        fake = {"models": {"acme/widget": ["high"]}}
        with mock.patch.object(efforts, "load", lambda config: fake):
            self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                             {"high"})
            self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                             {"high"})
        # Once the patch is gone, the on-disk catalog applies again.
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})

    def test_swapped_and_repeated_loaders_have_distinct_cache_keys(self) -> None:
        self._write({"acme/widget": ["low"]})
        low_loader = lambda config: {"models": {"acme/widget": ["low"]}}
        high_loader = lambda config: {"models": {"acme/widget": ["high"]}}
        for loader, expected in ((low_loader, {"low"}),
                                 (high_loader, {"high"}),
                                 (low_loader, {"low"})):
            with mock.patch.object(efforts, "load", loader):
                self.assertEqual(
                    levels_for(self.config, "acme", "acme/widget"), expected)
        count = {"n": 0}

        def counting_loader(config):
            count["n"] += 1
            return {"models": {"acme/widget": ["high"]}}

        with mock.patch.object(efforts, "load", counting_loader):
            for _ in range(5):
                self.assertEqual(
                    levels_for(self.config, "acme", "acme/widget"),
                    {"high"})
        self.assertEqual(count["n"], 1)

    def test_path_resolution_errors_fall_back_safely(self) -> None:
        self._write({"acme/widget": ["low"]})
        with mock.patch.object(Path, "resolve",
                               side_effect=OSError("broken symlink")):
            self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                             {"low"})
            with mock.patch.object(
                    efforts, "_levels_for_data",
                    side_effect=AssertionError("should reuse fallback key")):
                self.assertEqual(
                    levels_for(self.config, "acme", "acme/widget"), {"low"})
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})

    def test_load_keeps_returning_a_fresh_mutable_dict(self) -> None:
        self._write({"acme/widget": ["low"]})
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})
        first = efforts.load(self.config)
        first["models"]["acme/widget"] = ["high"]
        second = efforts.load(self.config)
        self.assertIsNot(first, second)
        self.assertEqual(second["models"]["acme/widget"], ["low"])
        # Mutating a loaded dict cannot poison the reuse cache.
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})

    def test_only_levels_are_cached_never_secrets(self) -> None:
        self.config.api_key = "sk-super-secret-value-1234567890"
        self._write({"acme/widget": ["low"]})
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})
        self.assertTrue(efforts._reuse)
        for key, value in efforts._reuse.items():
            self.assertIsInstance(key, tuple)
            self.assertTrue(value is None or isinstance(value, frozenset))
            if value is not None:
                self.assertTrue(all(isinstance(level, str)
                                    for level in value))
        dumped = repr(list(efforts._reuse.items()))
        self.assertNotIn("secret", dumped)
        self.assertNotIn("api_key", dumped)

    def test_tokenrouter_strip_is_cached_per_route(self) -> None:
        free = "deepseek/deepseek-v4.1-flash-1017-free"
        self._write({free: ["none", "low"]})
        self.assertEqual(levels_for(self.config, "tokenrouter", free),
                         {"low"})
        self.assertEqual(levels_for(self.config, "tokenrouter", free),
                         {"low"})
        self.assertEqual(levels_for(self.config, "openrouter", free),
                         {"none", "low"})
        levels = levels_for(self.config, "tokenrouter", free)
        levels.add("max")
        self.assertEqual(levels_for(self.config, "tokenrouter", free),
                         {"low"})

    def test_cache_path_is_keyed_by_resolved_path(self) -> None:
        self._write({"acme/widget": ["low"]})
        link = self.root / "state-link"
        link.symlink_to(self.root, target_is_directory=True)
        self.assertEqual(levels_for(self.config, "acme", "acme/widget"),
                         {"low"})
        # A second config whose state dir resolves to the same file reuses
        # the entry instead of reading the catalog again.
        other = Config(
            workdir=self.root / "other",
            session_dir=link / ".sessions",
            memory_file=self.root / "memory.json",
            permissions_file=self.root / "permissions.json",
            goals_file=self.root / "goals.json")
        calls, counting = self._counting_route()
        with mock.patch.object(efforts, "_levels_for_data", counting):
            self.assertEqual(levels_for(other, "acme", "acme/widget"),
                             {"low"})
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
