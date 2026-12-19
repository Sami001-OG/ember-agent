"""Stable memory context ordering for prompt cache reuse (offline)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from my_agent.memory import Memory


class MemoryPrefixTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.memory = Memory(self.root / "memory.json")
        # IDs run opposite to storage order so an ID sort would be visible.
        self.memory.items = [
            {"id": "zzzzzzzz", "text": "alpha uses python tools",
             "category": "fact", "created": "2026-01-01T00:00:00+00:00"},
            {"id": "aaaaaaaa", "text": "beta uses rust tools",
             "category": "fact", "created": "2026-01-02T00:00:00+00:00"},
            {"id": "mmmmmmmm", "text": "gamma prefers go",
             "category": "fact", "created": "2026-01-03T00:00:00+00:00"},
        ]

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_same_selected_facts_ignore_ranking_order(self) -> None:
        alpha_first = self.memory.search("alpha tools")
        beta_first = self.memory.search("beta tools")
        self.assertEqual([i["text"] for i in alpha_first],
                         ["alpha uses python tools", "beta uses rust tools"])
        self.assertEqual([i["text"] for i in beta_first],
                         ["beta uses rust tools", "alpha uses python tools"])
        self.assertEqual(self.memory.context("alpha tools"),
                         self.memory.context("beta tools"))
        self.assertTrue(self.memory.context("alpha tools").startswith(
            "- [fact] alpha uses python tools\n- [fact] beta uses rust tools"))

    def test_changed_membership_changes_context(self) -> None:
        self.assertNotEqual(self.memory.context("alpha tools"),
                            self.memory.context("beta tools", limit=1))
        self.assertEqual(self.memory.context("alpha tools", limit=1),
                         "- [fact] alpha uses python tools")

    def test_user_search_ranking_and_limit_preserved(self) -> None:
        self.assertEqual(
            [i["id"] for i in self.memory.search("beta tools", limit=1)],
            ["aaaaaaaa"])
        self.assertEqual(
            [i["id"] for i in self.memory.search("alpha tools")],
            ["zzzzzzzz", "aaaaaaaa"])


if __name__ == "__main__":
    unittest.main()
