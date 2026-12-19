"""Mutation-safe incremental token estimate cache regression tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from my_agent.config import Config
from my_agent.context import ContextManager, _message_json_chars, estimate_tokens


class ContextReuseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = Config(
            workdir=self.root, session_dir=self.root / "s",
            context_window=100_000, context_reserve=4_096,
            context_dump_dir=self.root / "dumps",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_incremental_estimate_matches_full_serialization_exactly(self) -> None:
        manager = ContextManager(self.config)
        messages = [{"role": "system", "content": "sys"}]
        for index in range(40):
            messages.append({
                "role": "user" if index % 2 == 0 else "assistant",
                "content": "héllo \"quoted\" " + ("x" * (index * 7)) + str(index),
                "ui_turn": f"turn-{index}",
            })
            expected = estimate_tokens(messages, manager.calibration)
            self.assertEqual(manager._estimate(messages), expected)
        self.assertGreater(manager.incremental_hits, 0)
        manager.calibration = 1.73
        self.assertEqual(manager._estimate(messages),
                         estimate_tokens(messages, manager.calibration))

    def test_append_prices_only_the_new_row_and_rounds_once(self) -> None:
        manager = ContextManager(self.config)
        messages = [{"role": "user", "content": "a" * 1001}]
        manager._estimate(messages)
        with mock.patch("my_agent.context._message_json_chars",
                        wraps=_message_json_chars) as measured:
            messages.append({"role": "assistant", "content": "b" * 777})
            result = manager._estimate(messages)
        self.assertEqual(measured.call_count, 1)
        self.assertEqual(result, estimate_tokens(messages))
        # Calibrated total is rounded once over the full serialized length,
        # including list separators, not once per cached row.
        manager.calibration = 1.37
        self.assertEqual(manager._estimate(messages),
                         max(1, int(len(json.dumps(messages, ensure_ascii=False)) / 4 * 1.37)))

    def test_middle_scalar_edit_is_recomputed(self) -> None:
        manager = ContextManager(self.config)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "goal"},
            {"role": "assistant", "content": "small answer"},
            {"role": "user", "content": "tail"},
        ]
        first = manager._estimate(messages)
        messages[2]["content"] = "y" * 40_000
        second = manager._estimate(messages)
        self.assertEqual(second, estimate_tokens(messages))
        self.assertGreater(second, first + 9_000)

    def test_nested_content_and_tool_call_mutations_are_detected(self) -> None:
        manager = ContextManager(self.config)
        messages = [
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aaa"}},
            ]},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "1", "type": "function",
                 "function": {"name": "write_file",
                              "arguments": json.dumps({"path": "a.py", "content": "x"})}},
            ]},
        ]
        first = manager._estimate(messages)
        self.assertEqual(manager._image_count(messages), 1)
        # In-place mutation of a list/dict payload, with no new message added.
        messages[0]["content"][1]["image_url"]["url"] = "data:image/png;base64," + "b" * 4000
        messages[1]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {"path": "a.py", "content": "y" * 8000})
        second = manager._estimate(messages)
        self.assertEqual(second, estimate_tokens(messages))
        self.assertGreater(second, first)
        # Middle image removal/insertion must not use a stale last-row shape.
        messages[0]["content"] = [{"type": "text", "text": "gone"}]
        self.assertEqual(manager._image_count(messages), 0)
        messages[0]["content"].append({"type": "image", "source": {"data": "z"}})
        self.assertEqual(manager._image_count(messages), 1)

    def test_reasoning_is_excluded_from_cache_and_anchor_tail(self) -> None:
        manager = ContextManager(self.config)
        base = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "goal"},
        ]
        manager.calibrate({"prompt_tokens": 100, "completion_tokens": 10}, base)
        self.assertIsNotNone(manager.anchor)
        with_reasoning = base + [
            {"role": "assistant", "content": "ok", "reasoning": "r" * 40_000,
             "ui_turn": "turn-1", "pinned": True},
        ]
        expected = 110 + estimate_tokens([{"role": "assistant", "content": "ok"}])
        self.assertEqual(manager._estimate(with_reasoning), expected)
        # Mutating reasoning in place keeps the same estimate.
        with_reasoning[-1]["reasoning"] = "changed " * 100
        self.assertEqual(manager._estimate(with_reasoning), expected)

    def test_anchor_delta_uses_provider_visible_fields_only(self) -> None:
        manager = ContextManager(self.config)
        base = [{"role": "user", "content": "goal"}]
        manager.calibrate({"prompt_tokens": 50, "completion_tokens": 5}, base)
        tail_only = [{"role": "assistant", "content": "visible"}]
        with_harness = [{**tail_only[0], "ui_turn": "t" * 500,
                         "pinned": True, "reasoning": "r" * 5000}]
        self.assertEqual(manager._estimate(base + with_harness),
                         55 + estimate_tokens(tail_only))
        self.assertEqual(estimate_tokens(with_harness), estimate_tokens(tail_only))

    def test_anchor_estimate_stays_grounded_and_exact(self) -> None:
        manager = ContextManager(self.config)
        messages = [{"role": "system", "content": "s"},
                    {"role": "user", "content": "x" * 800}]
        manager.calibrate({"prompt_tokens": 400, "completion_tokens": 20}, messages)
        self.assertEqual(manager.stats(messages)["used"], 420)
        more = messages + [{"role": "assistant", "content": "tail"}]
        expected = 420 + estimate_tokens([{"role": "assistant", "content": "tail"}])
        self.assertEqual(manager._estimate(more), expected)

    def test_model_switch_invalidates_estimate_even_with_fixed_window(self) -> None:
        config = replace(self.config, context_window=8_000, model="openai/gpt-4.1")
        manager = ContextManager(config)
        messages = [{"role": "user", "content": "x" * 400}]
        manager.calibrate({"prompt_tokens": 150, "completion_tokens": 5}, messages)
        self.assertEqual(manager._estimate(messages), 155)
        manager.set_model("openai/gpt-4o-mini")
        self.assertIsNone(manager.anchor)
        self.assertEqual(manager.window, 8_000)
        self.assertEqual(manager._estimate(messages),
                         estimate_tokens(messages, manager.calibration))
        self.assertEqual(len(manager._entries), len(messages))

    def test_cache_stats_clear_when_missing_or_changing_route(self) -> None:
        config = replace(self.config, context_window=8_000, model="openai/gpt-4.1")
        manager = ContextManager(config)
        messages = [{"role": "user", "content": "x" * 400}]
        manager.calibrate({"prompt_tokens": 200, "cached_tokens": 150}, messages)
        self.assertEqual(manager.last_cached_tokens, 150)
        self.assertEqual(manager.last_input_tokens, 200)
        # Missing cache input must not retain the previous route's stats.
        manager.calibrate({"prompt_tokens": 210}, messages)
        self.assertIsNone(manager.last_cached_tokens)
        self.assertEqual(manager.last_input_tokens, 210)
        manager.calibrate({"input_tokens": 220, "cached_tokens": 40}, messages)
        self.assertEqual(manager.last_cached_tokens, 40)
        self.assertEqual(manager.last_input_tokens, 220)
        manager.set_model("openai/gpt-4o-mini")
        self.assertIsNone(manager.last_cached_tokens)
        self.assertIsNone(manager.last_input_tokens)
        self.assertIsNone(manager.anchor)
        manager.calibrate({"prompt_tokens": 230, "cached_tokens": 30}, messages)
        manager.invalidate_history()
        self.assertIsNone(manager.last_cached_tokens)
        self.assertIsNone(manager.last_input_tokens)

    def test_free_route_window_keeps_its_provider_prefix_cap(self) -> None:
        self.assertEqual(
            ContextManager._infer_window("openrouter/deepseek/deepseek-v4.1-flash-free"),
            200_000)
        self.assertEqual(
            ContextManager._infer_window("opencode-zen/deepseek-v4.1-flash-free"),
            200_000)
        self.assertGreaterEqual(
            ContextManager._infer_window(
                "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free"),
            1_000_000)

    def test_truncate_and_reset_drop_cached_rows(self) -> None:
        manager = ContextManager(self.config)
        messages = [{"role": "user", "content": f"m{i} " + "x" * 50} for i in range(8)]
        first = manager._estimate(messages)
        self.assertEqual(len(manager._entries), 8)
        messages.pop()
        messages.pop()
        self.assertEqual(manager._estimate(messages), estimate_tokens(messages))
        self.assertEqual(len(manager._entries), 6)
        self.assertLess(manager._estimate(messages), first)
        manager.reset_estimate()
        self.assertEqual(manager._entries, [])
        self.assertEqual(manager._estimate(messages), estimate_tokens(messages))

    def test_entries_are_bounded_by_count_and_size(self) -> None:
        manager = ContextManager(self.config)
        with mock.patch("my_agent.context._CACHE_MAX_ENTRIES", 4), \
                mock.patch("my_agent.context._CACHE_MAX_CHARS", 250):
            messages = [{"role": "user", "content": f"m{i} " + "x" * 80}
                        for i in range(12)]
            self.assertEqual(manager._estimate(messages), estimate_tokens(messages))
            self.assertLessEqual(len(manager._entries), 4)
            retained_chars = sum(entry[1] for entry in manager._entries
                                 if entry[0] is not None)
            self.assertLessEqual(retained_chars, 250)
            # Excess rows are not cached but are still priced exactly, and
            # edits in the unretained tail are detected on the next estimate.
            messages[9]["content"] = "z" * 700
            self.assertEqual(manager._estimate(messages), estimate_tokens(messages))
            messages.append({"role": "assistant", "content": "new tail"})
            self.assertEqual(manager._estimate(messages), estimate_tokens(messages))

    def test_oversized_history_stays_within_default_bounds(self) -> None:
        manager = ContextManager(self.config)
        messages = [{"role": "user", "content": f"m{i}"} for i in range(4200)]
        self.assertEqual(manager._estimate(messages), estimate_tokens(messages))
        self.assertLessEqual(len(manager._entries), 4096)
        messages[4199]["content"] = "changed tail " + "x" * 300
        self.assertEqual(manager._estimate(messages), estimate_tokens(messages))

    def test_image_count_does_not_serialize_history(self) -> None:
        manager = ContextManager(self.config)
        messages = [
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:..."}},
            ]},
            {"role": "assistant", "content": "ok"},
        ]
        with mock.patch("my_agent.context._message_json_chars") as measured:
            self.assertEqual(manager._image_count(messages), 1)
            measured.assert_not_called()


if __name__ == "__main__":
    unittest.main()
