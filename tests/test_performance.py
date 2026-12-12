"""Deterministic regression tests for performance-focused changes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from my_agent.config import Config
from my_agent.graph import CACHE_BOUNDARY, Agent
from my_agent.sanitize import sanitize_messages


class PerformanceRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self) -> Config:
        return Config(
            workdir=self.root, session_dir=self.root / "sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            mcp_config=self.root / "mcp.json",
            custom_models_file=self.root / "models.json",
            autonomy_mode="auto", auto_compact=False, toolsets={"core"},
            tracing=False, calibrate_effort=False, background_tasks=False,
        )

    def test_system_prompt_cache_prefix_ignores_turn_specific_ledger(self) -> None:
        agent = Agent(self.config())
        try:
            agent.ledger = SimpleNamespace(render=lambda: "requirement A")
            first = agent._system_prompt("goal A").split(CACHE_BOUNDARY, 1)[0]
            agent.ledger = SimpleNamespace(render=lambda: "a different requirement")
            second = agent._system_prompt("goal B").split(CACHE_BOUNDARY, 1)[0]
        finally:
            agent.close()
        self.assertEqual(first, second)
        self.assertNotIn("requirement A", first)

    def test_tool_schema_list_is_reused_within_a_turn(self) -> None:
        agent = Agent(self.config())
        try:
            with mock.patch("my_agent.graph.schemas",
                            wraps=__import__("my_agent.graph",
                                             fromlist=["schemas"]).schemas) as call:
                first = agent._tool_schemas()
                second = agent._tool_schemas()
            self.assertIs(first, second)
            self.assertEqual(call.call_count, 1)
        finally:
            agent.close()

    def test_history_envelopes_are_copied_and_nested_payloads_are_deep_copied(self) -> None:
        plain = {"role": "user", "content": "hello"}
        nested = {"role": "assistant", "tool_calls": [
            {"function": {"arguments": "{}"}}]}
        fixed = sanitize_messages([plain, nested])
        # Provider adapters may annotate messages, so even a plain envelope is
        # copied. The history itself must never be mutated through the result.
        self.assertIsNot(fixed[0], plain)
        fixed[0]["content"] = "changed"
        self.assertEqual(plain["content"], "hello")
        self.assertIsNot(fixed[1], nested)
        fixed[1]["tool_calls"][0]["function"]["arguments"] = "changed"
        self.assertEqual(nested["tool_calls"][0]["function"]["arguments"], "{}")

    def test_large_history_skips_expensive_usage_anchor(self) -> None:
        from my_agent.context import ContextManager

        manager = ContextManager(self.config())
        manager._anchor_limit = 2
        messages = [{"role": "user", "content": "x"} for _ in range(10)]
        manager.calibrate({"prompt_tokens": 10}, messages)
        self.assertIsNone(manager.anchor)


if __name__ == "__main__":
    unittest.main()
