from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from my_agent.checkpoint import CheckpointStore


class CheckpointBoundsTests(unittest.TestCase):
    def test_large_workspace_skips_full_step_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for index in range(3):
                (root / f"file{index}.txt").write_text("data\n", encoding="utf-8")
            store = CheckpointStore(root, max_files=2)
            self.assertIsNone(store.capture_workspace("step-1"))
            self.assertEqual(store.list(), [])

            small = CheckpointStore(root, max_files=3)
            self.assertIsNotNone(small.capture_workspace("step-1"))
            self.assertEqual(len(small.list()), 1)

    def test_snapshot_and_creation_scan_never_enter_ignored_subtrees(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            store = CheckpointStore(root, max_files=2)
            src = root / "src"
            for ignored in (root / ".git", src / "node_modules",
                            src / "ignored.pyc", store.directory):
                nested = ignored / "nested"
                nested.mkdir(parents=True)
                (nested / "untouched.txt").write_text("data", encoding="utf-8")
            original = src / "keep.txt"
            original.write_text("before", encoding="utf-8")
            scanned = []

            def scandir(path):
                scanned.append(Path(path))
                return os.scandir(path)

            with patch("my_agent.checkpoint.os", wraps=os) as checkpoint_os:
                checkpoint_os.scandir.side_effect = scandir
                cid = store.capture_workspace("step-1")
                self.assertIsNotNone(cid)
                self.assertEqual(scanned, [root, src])
                created = src / "new.txt"
                created.write_text("new", encoding="utf-8")
                original.write_text("after", encoding="utf-8")
                store.record_creations(cid)
                self.assertEqual(scanned, [root, src, root, src])

            store.restore(cid)
            self.assertFalse(created.exists())
            self.assertEqual(original.read_text(encoding="utf-8"), "before")
            self.assertTrue((src / "node_modules/nested/untouched.txt").exists())

    def test_sparse_tree_reaches_scan_budget_without_saving_partial_snapshots(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = CheckpointStore(root, max_files=2)
            original = root / "keep.txt"
            original.write_text("before", encoding="utf-8")
            cid = store.capture_workspace("step-1")
            self.assertIsNotNone(cid)
            snapshot = store.directory / f"{cid}.json"
            before = snapshot.read_bytes()
            original.write_text("after", encoding="utf-8")
            created = root / "new.txt"
            created.write_text("new", encoding="utf-8")
            for index in range(30):
                (root / f"dir{index}").mkdir()

            with patch("my_agent.checkpoint.MIN_SCAN_ENTRIES", 24):
                self.assertIsNone(store.capture_workspace("step-2"))
                store.record_creations(cid, bounded=True)
                self.assertEqual(snapshot.read_bytes(), before)
                self.assertIsNotNone(store.capture([original], "write_file"))
                store.record_creations(cid)

            store.restore(cid)
            self.assertFalse(created.exists())
            self.assertEqual(original.read_text(encoding="utf-8"), "before")
