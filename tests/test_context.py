"""Tests for context-window budgeting."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from my_agent.config import Config
from my_agent.context import ContextManager, estimate_tokens


class ContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = Config(
            workdir=self.root, session_dir=self.root / "s",
            context_window=3000, context_reserve=500,
            context_max_tool_result=2000, context_dump_dir=self.root / "dumps",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_estimator_and_inference(self) -> None:
        tokens = estimate_tokens([{"role": "user", "content": "x" * 400}])
        self.assertGreaterEqual(tokens, 100)
        self.assertLess(tokens, 130)
        self.assertGreater(ContextManager._infer_window("gpt-4o-mini"), 100_000)
        self.assertGreater(ContextManager._infer_window("nvidia/nemotron-3-x"), 100_000)
        self.assertGreaterEqual(
            ContextManager._infer_window("tokenrouter/deepseek/deepseek-v4.1-flash-1017-free"),
            1_000_000)
        # OpenCode Zen caps its free 1214 build at 200k (its /models limit).
        self.assertEqual(
            ContextManager._infer_window("opencode-zen/deepseek-v4.1-flash-free"),
            200_000)

    def test_estimator_ignores_persisted_reasoning(self) -> None:
        base = [{"role": "assistant", "content": "x", "ui_turn": "t"}]
        with_reasoning = [{"role": "assistant", "content": "x", "ui_turn": "t",
                           "reasoning": "y" * 2000}]
        self.assertEqual(estimate_tokens(base), estimate_tokens(with_reasoning))

    def test_small_context_fits(self) -> None:
        manager = ContextManager(self.config)
        messages = [{"role": "system", "content": "sys"},
                    {"role": "user", "content": "hello"}]
        fitted, report = manager.fit(messages)
        self.assertEqual(fitted, messages)
        self.assertFalse(report["changed"])
        stats = manager.stats(fitted)
        self.assertEqual(stats["window"], 3000)
        self.assertEqual(stats["budget"], 2500)

    def test_warm_summary_reuses_the_full_prefix(self) -> None:
        config = replace(self.config, context_window=2000, context_reserve=500,
                         compaction_llm_summary=True, warm_compaction=True,
                         eager_compact=True, compact_after=2)
        manager = ContextManager(config, llm=object())
        messages = [{"role": "system", "content": "stable system"}]
        for index in range(5):
            messages.append({"role": "user", "content": f"user {index}"})
            messages.append({"role": "assistant", "content": f"answer {index}"})
        seen: list[list[dict]] = []

        def warm(full_messages):
            seen.append(full_messages)
            return "warm handoff summary"

        working, report = manager.fit(messages, warm_summarize=warm)
        self.assertTrue(seen)
        self.assertTrue(report["summarized"])
        self.assertIn("stable system", seen[0][0]["content"])
        self.assertTrue(any("CONVERSATION SUMMARY" in str(m.get("content") or "")
                            for m in working))

    def test_eager_compaction_of_old_tool_calls(self) -> None:
        manager = ContextManager(replace(self.config, eager_compact=True))
        big = json.dumps({"path": "app.py", "content": "x" * 2000})
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "build it"},
            {"role": "assistant", "content": "writing",
             "tool_calls": [{"id": "1", "type": "function",
                             "function": {"name": "write_file", "arguments": big}}]},
            {"role": "tool", "tool_call_id": "1", "content": "ok"},
            {"role": "assistant", "content": "more work", "tool_calls": []},
            {"role": "assistant", "content": "done", "tool_calls": []},
            {"role": "user", "content": "thanks"},
        ]
        fitted, report = manager.fit(messages)
        self.assertGreaterEqual(report["compacted_calls"], 1)
        compacted = fitted[2]["tool_calls"][0]["function"]["arguments"]
        self.assertIn("_compacted", compacted)
        self.assertLess(len(compacted), 200)
        self.assertEqual(messages[2]["tool_calls"][0]["function"]["arguments"], big)

    def test_large_tool_result_offloaded(self) -> None:
        manager = ContextManager(self.config)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "big result please"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "1", "type": "function",
                 "function": {"name": "terminal", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "x" * 12000},
        ]
        fitted, report = manager.fit(messages)
        self.assertGreaterEqual(report["offloaded"], 1)
        self.assertTrue(any("offloaded" in str(m.get("content"))
                            for m in fitted))
        self.assertEqual(len(list((self.root / "dumps").glob("tool_*.txt"))), 1)

    def test_old_tool_results_collapsed(self) -> None:
        manager = ContextManager(replace(self.config, eager_compact=True))
        messages = [{"role": "system", "content": "sys"}]
        for i in range(8):
            messages.append({"role": "tool", "tool_call_id": str(i), "content": "y" * 1500})
        _, report = manager.fit(messages)
        self.assertGreaterEqual(report["collapsed"] + report["trimmed"], 1)

    def test_history_is_immutable_within_budget(self) -> None:
        # Cache-first default: already-sent history must not be rewritten.
        manager = ContextManager(self.config)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "build it"},
            {"role": "assistant", "content": "writing",
             "tool_calls": [{"id": "1", "type": "function",
                             "function": {"name": "write_file",
                                          "arguments": json.dumps({"content": "x" * 800})}}]},
            {"role": "tool", "tool_call_id": "1", "content": "ok"},
            {"role": "assistant", "content": "done"},
        ]
        before = json.dumps(messages, sort_keys=True)
        fitted, report = manager.fit(messages)
        self.assertFalse(report.get("compacted_calls"))
        self.assertEqual(json.dumps(fitted, sort_keys=True), before)

    def test_cache_first_default_preserves_short_messages_past_eager_threshold(self) -> None:
        manager = ContextManager(replace(self.config, eager_compact=False, compact_after=8))
        messages = [{"role": "user" if index % 2 == 0 else "assistant",
                     "content": f"Message {index}"} for index in range(35)]
        fitted, report = manager.fit(messages)
        self.assertFalse(report["changed"])
        self.assertEqual(fitted, messages)

    def test_calibration(self) -> None:
        manager = ContextManager(self.config)
        messages = [{"role": "user", "content": "a" * 1000}]
        before = manager.calibration
        manager.calibrate({"prompt_tokens": 600}, messages)
        self.assertNotEqual(manager.calibration, before)
        self.assertGreater(manager.calibration, before)


if __name__ == "__main__":
    unittest.main()
