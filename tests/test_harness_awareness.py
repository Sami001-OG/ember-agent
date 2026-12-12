"""Conditional harness self-awareness tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.harness_awareness import needed, render


class HarnessAwarenessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            context_dump_dir=self.root / ".dumps",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            model="nim/nvidia/nemotron-3.5-lightning-30b-a3b",
            autonomy_mode="hybrid",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_ordinary_work_does_not_load_harness_context(self) -> None:
        for goal in ("implement utilkit.py", "fix the failing test",
                     "refactor the parser", "add a pricing table"):
            with self.subTest(goal=goal):
                self.assertFalse(needed(goal))

    def test_harness_questions_trigger_awareness(self) -> None:
        for goal in ("what can you do?", "can you modify your own source?",
                     "how do you work?", "explain your tools",
                     "customize yourself", "is there a sandbox?"):
            with self.subTest(goal=goal):
                self.assertTrue(needed(goal))

    def test_render_is_truthful_and_secret_free(self) -> None:
        text = render(self.config)
        self.assertIn("Ember", text)
        self.assertIn("my_agent", text)
        self.assertIn("nim/", text)
        self.assertIn("restart", text.lower())
        self.assertTrue(any(term in text for term in (
            "cwd jail", "bubblewrap", "No kernel isolation",
            "structural policy")), text)
        self.assertNotIn("API_KEY=", text)
        self.assertLess(len(text), 2000)

    def test_system_prompt_only_injects_when_relevant(self) -> None:
        agent = Agent(self.config)
        try:
            normal = agent._system_prompt("implement a small parser")
            aware = agent._system_prompt("what can you do in this harness?")
            self.assertNotIn("Harness awareness", normal)
            self.assertIn("Harness awareness", aware)
        finally:
            agent.close()


if __name__ == "__main__":
    unittest.main()
