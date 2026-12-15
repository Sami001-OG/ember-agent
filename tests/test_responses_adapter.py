"""Tests for the pure OpenAI Responses conversion helpers."""

from __future__ import annotations

import unittest

from my_agent.responses_adapter import (
    canonical_json,
    convert_messages,
    convert_usage,
    freeze_responses_tools,
    parse_response,
)
from my_agent.sanitize import TURN_CACHE_FACTS


def _all_keys(value):
    keys = set()
    if isinstance(value, dict):
        for key, item in value.items():
            keys.add(key)
            keys.update(_all_keys(item))
    elif isinstance(value, list):
        for item in value:
            keys.update(_all_keys(item))
    return keys


def _breakpoint_count(items):
    count = 0
    if isinstance(items, dict):
        if "prompt_cache_breakpoint" in items:
            count += 1
        for item in items.values():
            count += _breakpoint_count(item)
    elif isinstance(items, list):
        for item in items:
            count += _breakpoint_count(item)
    return count


def _dev_texts(items):
    return [item["content"][0]["text"] for item in items
            if item.get("role") == "developer"]


class CanonicalJsonTests(unittest.TestCase):
    def test_sorted_compact_unicode(self):
        self.assertEqual(
            canonical_json({"b": "é", "a": [2, {"d": 1, "c": 2}]}),
            '{"a":[2,{"c":2,"d":1}],"b":"é"}')

    def test_nested_key_order_irrelevant(self):
        self.assertEqual(canonical_json({"x": {"b": 1, "a": 2}}),
                         canonical_json({"x": {"a": 2, "b": 1}}))


class FreezeToolsTests(unittest.TestCase):
    def test_nested_and_flat_sorted_with_strict_rules(self):
        chat_tools = [
            {"type": "function", "function": {
                "name": "zeta",
                "description": "last",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "z": {"type": "string"},
                        "a": {"type": "integer"},
                    },
                    "required": ["a"],
                },
                "strict": True,
            }},
            {"type": "function", "name": "alpha", "description": "first",
             "parameters": {"type": "object", "properties": {}}},
            {"type": "function", "function": {
                "name": "middle", "description": "mid",
                "parameters": {"type": "object", "properties": {}},
            }, "strict": False},
        ]
        frozen = freeze_responses_tools(chat_tools)
        self.assertEqual([tool["name"] for tool in frozen],
                         ["alpha", "middle", "zeta"])
        self.assertEqual(frozen[0], {
            "type": "function", "name": "alpha", "description": "first",
            "parameters": {"type": "object", "properties": {}},
        })
        self.assertNotIn("strict", frozen[0])
        self.assertIs(frozen[1]["strict"], False)
        self.assertIs(frozen[2]["strict"], True)
        self.assertNotIn("function", frozen[2])
        # Parameter objects are recursively key-sorted.
        self.assertEqual(list(frozen[2]["parameters"].keys()),
                         ["properties", "required", "type"])
        self.assertEqual(
            list(frozen[2]["parameters"]["properties"].keys()), ["a", "z"])

    def test_input_is_deep_copied(self):
        chat_tools = [{"type": "function", "function": {
            "name": "tool", "description": "d",
            "parameters": {"type": "object",
                           "properties": {"a": {"type": "string"}}}}}]
        frozen = freeze_responses_tools(chat_tools)
        frozen[0]["parameters"]["properties"]["a"]["type"] = "mutated"
        frozen[0]["name"] = "mutated"
        original = chat_tools[0]["function"]
        self.assertEqual(original["name"], "tool")
        self.assertEqual(
            original["parameters"]["properties"]["a"]["type"], "string")

    def test_malformed_entries_ignored_deterministically(self):
        frozen = freeze_responses_tools([
            None,
            "not-a-tool",
            {},
            {"type": "function"},
            {"function": {}},
            {"type": "other", "name": "bad", "parameters": {}},
            {"type": "function", "name": "bad-params",
             "parameters": "nope"},
            {"type": "function", "name": "beta", "description": "b",
             "parameters": {}},
            {"type": "function", "name": "alpha", "description": "a",
             "parameters": {}},
        ])
        self.assertEqual([tool["name"] for tool in frozen], ["alpha", "beta"])
        self.assertEqual(freeze_responses_tools(None), [])
        self.assertEqual(freeze_responses_tools({"name": "x"}), [])

    def test_missing_description_and_parameters_default(self):
        frozen = freeze_responses_tools([
            {"type": "function", "name": "bare"}])
        self.assertEqual(frozen, [{
            "type": "function", "name": "bare", "description": "",
            "parameters": {},
        }])


class HierarchyTests(unittest.TestCase):
    def _hierarchical_system(self):
        core = "CORE " * 300
        project = ("Workspace: /proj\n\nProject instructions "
                   "(AGENTS.md):\n" + "P" * 1200)
        skills = "Available skills: alpha, beta " + "S" * 1200
        volatile = "# Requirements\nREQ-TEXT"
        system = (core + "\n\n" + project
                  + "\n\n<!-- cache-boundary -->\n" + skills
                  + "\n\n" + volatile)
        return system, [core, project, skills, volatile]

    def test_hierarchical_split_preserves_text_and_order(self):
        system, expected = self._hierarchical_system()
        items = convert_messages([
            {"role": "system", "content": system},
            {"role": "user", "content": "go"},
        ])
        self.assertEqual([item["role"] for item in items],
                         ["developer"] * 4 + ["user"])
        self.assertEqual(_dev_texts(items), expected)
        reconstructed = "\n\n".join(_dev_texts(items))
        self.assertEqual(
            reconstructed,
            system.replace("\n\n<!-- cache-boundary -->\n", "\n\n", 1))

    def test_project_only_split_without_workspace(self):
        core = "CORE TEXT"
        project = "Project instructions (AGENTS.md):\nRULES"
        items = convert_messages([
            {"role": "system", "content": core + "\n\n" + project}])
        self.assertEqual(_dev_texts(items), [core, project])

    def test_no_marker_splits_only_core_and_project(self):
        text = ("CORE\n\nWorkspace: /x\n\nProject instructions "
                "(AGENTS.md):\nRULES\n\nAvailable skills: a"
                "\n\nTask state:\nSTATE")
        items = convert_messages([{"role": "system", "content": text}])
        self.assertEqual(_dev_texts(items), [
            "CORE",
            ("Workspace: /x\n\nProject instructions (AGENTS.md):\nRULES"
             "\n\nAvailable skills: a\n\nTask state:\nSTATE"),
        ])

    def test_after_boundary_without_skills_stays_volatile(self):
        after = "volatile intro\n\nRelevant memory:\nMEM"
        system = "CORE\n\n<!-- cache-boundary -->\n" + after
        items = convert_messages([{"role": "system", "content": system}])
        self.assertEqual(_dev_texts(items), ["CORE", after])

    def test_skills_without_volatile_heading_is_one_segment(self):
        skills = "Available skills: only"
        system = "CORE\n\n<!-- cache-boundary -->\n\n" + skills
        items = convert_messages([{"role": "system", "content": system}])
        self.assertEqual(_dev_texts(items), ["CORE", skills])

    def test_each_volatile_heading_splits_skills(self):
        for heading in ("# Requirements", "Relevant memory:", "Task state:",
                        "## Harness awareness", "Current plan:"):
            with self.subTest(heading=heading):
                skills = "Available skills: alpha"
                volatile = heading + "\nDETAIL"
                system = ("CORE\n\n<!-- cache-boundary -->\n" + skills
                          + "\n\n" + volatile)
                items = convert_messages([
                    {"role": "system", "content": system}])
                self.assertEqual(_dev_texts(items),
                                 ["CORE", skills, volatile])


class BreakpointTests(unittest.TestCase):
    def _hierarchical_messages(self):
        core = "CORE " * 300
        project = ("Workspace: /proj\n\nProject instructions "
                   "(AGENTS.md):\n" + "P" * 1200)
        skills = "Available skills: alpha " + "S" * 1200
        system = (core + "\n\n" + project
                  + "\n\n<!-- cache-boundary -->\n" + skills
                  + "\n\n# Requirements\nREQ")
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": "old question " + "u" * 1200},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "now"},
        ]

    def test_explicit_breakpoints_capped_and_skip_volatile(self):
        items = convert_messages(self._hierarchical_messages(),
                                 explicit_breakpoints=True)
        self.assertEqual(_breakpoint_count(items), 3)
        # Core and project keep theirs; skills yields the slot to history.
        self.assertEqual(
            items[0]["content"][0]["prompt_cache_breakpoint"],
            {"mode": "explicit", "ttl": "30m"})
        self.assertIn("prompt_cache_breakpoint", items[1]["content"][0])
        self.assertNotIn("prompt_cache_breakpoint", items[2]["content"][0])
        self.assertNotIn("prompt_cache_breakpoint", items[3]["content"][0])
        # History marks the last non-final message (the old assistant).
        self.assertEqual(
            items[5]["content"][-1]["prompt_cache_breakpoint"],
            {"mode": "explicit", "ttl": "30m"})
        self.assertNotIn("prompt_cache_breakpoint", items[6]["content"][0])

    def test_no_explicit_breakpoints_by_default(self):
        items = convert_messages(self._hierarchical_messages())
        self.assertEqual(_breakpoint_count(items), 0)

    def test_min_length_default_256_estimated_tokens(self):
        items = convert_messages([
            {"role": "system", "content": "short core"},
            {"role": "user", "content": "hi"},
        ], explicit_breakpoints=True)
        self.assertEqual(_breakpoint_count(items), 0)

    def test_custom_min_cacheable_tokens_and_ttl(self):
        segment = "x" * 40  # 10 estimated tokens
        messages = [
            {"role": "system", "content": segment},
            {"role": "user", "content": "old " + "y" * 40},
            {"role": "user", "content": "final"},
        ]
        items = convert_messages(
            messages, explicit_breakpoints=True,
            min_cacheable_tokens=10, ttl="1h")
        self.assertEqual(items[0]["content"][0]["prompt_cache_breakpoint"],
                         {"mode": "explicit", "ttl": "1h"})
        items = convert_messages(
            messages, explicit_breakpoints=True, min_cacheable_tokens=11)
        self.assertNotIn("prompt_cache_breakpoint", items[0]["content"][0])

    def test_history_breakpoint_skipped_when_disabled(self):
        items = convert_messages(
            self._hierarchical_messages(), explicit_breakpoints=True,
            history_breakpoint=False)
        # Core + project + skills fit in the three-slot budget.
        self.assertEqual(_breakpoint_count(items), 3)
        self.assertNotIn("prompt_cache_breakpoint", items[5]["content"][-1])

    def test_history_breakpoint_marks_last_tool_output(self):
        items = convert_messages([
            {"role": "system", "content": "s" * 2000},
            {"role": "user", "content": "inspect"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_1", "type": "function", "function": {
                    "name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "tool body"},
        ], explicit_breakpoints=True, min_cacheable_tokens=1)
        outputs = [item for item in items
                   if item.get("type") == "function_call_output"]
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0]["output"], [{
            "type": "input_text", "text": "tool body",
            "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"}}])
        # The preceding assistant message carries no marker.
        assistant = [item for item in items if item.get("role") == "assistant"]
        self.assertEqual(assistant, [])

    def test_history_breakpoint_item_style_keeps_string_output(self):
        items = convert_messages([
            {"role": "system", "content": "s" * 2000},
            {"role": "user", "content": "inspect"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_1", "type": "function", "function": {
                    "name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "tool body"},
        ], explicit_breakpoints=True, min_cacheable_tokens=1,
            tool_output_breakpoint_style="item")
        outputs = [item for item in items
                   if item.get("type") == "function_call_output"]
        self.assertEqual(outputs[0]["output"], "tool body")
        self.assertEqual(outputs[0]["prompt_cache_breakpoint"],
                         {"mode": "explicit", "ttl": "30m"})

    def test_history_breakpoint_needs_a_non_final_message(self):
        items = convert_messages([
            {"role": "system", "content": "s" * 2000},
            {"role": "user", "content": "only user " + "u" * 2000},
        ], explicit_breakpoints=True, min_cacheable_tokens=1)
        self.assertIn("prompt_cache_breakpoint", items[0]["content"][0])
        self.assertNotIn("prompt_cache_breakpoint", items[1]["content"][0])
        self.assertEqual(_breakpoint_count(items), 1)


class MessageConversionTests(unittest.TestCase):
    def test_user_string_and_images(self):
        items = convert_messages([
            {"role": "user", "content": "hello"},
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64,AAA"},
                 "detail": "low"},
                {"type": "input_image", "file_id": "file-1"},
            ]},
        ])
        self.assertEqual(items[0], {
            "role": "user",
            "content": [{"type": "input_text", "text": "hello"}],
        })
        self.assertEqual(items[1]["content"], [
            {"type": "input_text", "text": "look"},
            {"type": "input_image",
             "image_url": "data:image/png;base64,AAA", "detail": "low"},
            {"type": "input_image", "file_id": "file-1"},
        ])

    def test_assistant_text_and_tool_calls_in_order(self):
        items = convert_messages([{
            "role": "assistant",
            "content": "working",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {
                    "name": "read", "arguments": '{"path": "a.txt"}'}},
                {"id": "fc_9", "call_id": "call_9", "name": "write",
                 "arguments": {"b": 1, "a": 2}},
                {"call_id": "call_2", "name": "list", "arguments": None},
            ],
        }])
        self.assertEqual(items, [
            {"role": "assistant",
             "content": [{"type": "output_text", "text": "working"}]},
            {"type": "function_call", "id": "call_1", "call_id": "call_1",
             "name": "read", "arguments": '{"path": "a.txt"}',
             "status": "completed"},
            {"type": "function_call", "id": "fc_9", "call_id": "call_9",
             "name": "write", "arguments": '{"a":2,"b":1}',
             "status": "completed"},
            {"type": "function_call", "id": "call_2", "call_id": "call_2",
             "name": "list", "arguments": "{}", "status": "completed"},
        ])

    def test_assistant_empty_text_and_malformed_calls(self):
        items = convert_messages([
            {"role": "assistant", "content": "", "tool_calls": [
                None,
                {"id": "x"},
                {"id": "call_3", "function": {
                    "name": "ok", "arguments": "{}"}},
            ]},
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": [
                {"type": "text", "text": "par"},
                {"type": "output_text", "text": "tial"},
            ]},
        ])
        self.assertEqual(items, [
            {"type": "function_call", "id": "call_3", "call_id": "call_3",
             "name": "ok", "arguments": "{}", "status": "completed"},
            {"role": "assistant",
             "content": [{"type": "output_text", "text": "partial"}]},
        ])

    def test_tool_output_flattens_list_content(self):
        items = convert_messages([
            {"role": "tool", "tool_call_id": "call_1", "content": "done"},
            {"role": "tool", "tool_call_id": "call_2", "content": [
                {"type": "text", "text": "par"},
                {"type": "text", "text": "tial"},
            ]},
            {"role": "tool", "tool_call_id": "call_3",
             "content": {"b": 1, "a": 2}},
        ])
        self.assertEqual(items, [
            {"type": "function_call_output", "call_id": "call_1",
             "output": "done"},
            {"type": "function_call_output", "call_id": "call_2",
             "output": "partial"},
            {"type": "function_call_output", "call_id": "call_3",
             "output": '{"a":2,"b":1}'},
        ])

    def test_unknown_role_becomes_user(self):
        items = convert_messages([{"role": "weird", "content": "hi"}])
        self.assertEqual(items, [{
            "role": "user",
            "content": [{"type": "input_text", "text": "hi"}],
        }])
        self.assertEqual(convert_messages(None), [])
        self.assertEqual(convert_messages([None, "x"]), [])


class EmberKeyStrippingTests(unittest.TestCase):
    def test_ember_only_keys_never_emitted(self):
        ember_keys = {"ui_turn", "pinned", "reasoning",
                      "reasoning_details", "reasoning_content",
                      TURN_CACHE_FACTS}
        messages = [
            {"role": "system", "content": "SYS", "ui_turn": 3,
             "reasoning": "hidden"},
            {"role": "user", "content": "do it", "pinned": True,
             TURN_CACHE_FACTS: "FACTSNIPPET"},
            {"role": "assistant", "content": "answer",
             "reasoning_details": [{"text": "hidden"}],
             "tool_calls": [{
                 "id": "call_1", "type": "function", "function": {
                     "name": "read", "arguments": "{}"}}],
             "reasoning_content": "hidden"},
            {"role": "tool", "tool_call_id": "call_1", "content": "out",
             "ui_turn": 3},
            {"role": "user", "content": [
                {"type": "text", "text": "second"}],
             TURN_CACHE_FACTS: "LISTFACT"},
        ]
        items = convert_messages(messages)
        self.assertTrue(_all_keys(items).isdisjoint(ember_keys))
        serialized = canonical_json(items)
        for secret in ("hidden",):
            self.assertNotIn(secret, serialized)
        # String facts append verbatim to a string user turn...
        self.assertEqual(items[1]["content"],
                         [{"type": "input_text", "text": "do itFACTSNIPPET"}])
        # ...and as an extra text block for list user content.
        self.assertEqual(items[-1]["content"], [
            {"type": "input_text", "text": "second"},
            {"type": "input_text", "text": "LISTFACT"},
        ])

    def test_non_string_facts_dropped(self):
        items = convert_messages([{
            "role": "user", "content": "plain",
            TURN_CACHE_FACTS: {"Task state": "structured"},
        }])
        self.assertEqual(items, [{
            "role": "user",
            "content": [{"type": "input_text", "text": "plain"}],
        }])


class UsageTests(unittest.TestCase):
    def test_responses_usage_does_not_double_count(self):
        usage = convert_usage({
            "input_tokens": 1000,
            "output_tokens": 200,
            "total_tokens": 1200,
            "input_tokens_details": {
                "cached_tokens": 300,
                "cache_write_tokens": 100,
                "cache_write_tokens_details": {
                    "ephemeral_5m_input_tokens": 100,
                    "bogus": "nope",
                },
            },
            "output_tokens_details": {"reasoning_tokens": 50},
        })
        self.assertEqual(usage, {
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "total_tokens": 1200,
            "cached_tokens": 300,
            "cache_write_tokens": 100,
            "cache_write_tokens_details": {
                "ephemeral_5m_input_tokens": 100},
            "reasoning_tokens": 50,
        })

    def test_chat_usage_passthrough(self):
        usage = convert_usage({
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "prompt_tokens_details": {
                "cached_tokens": 4, "cache_write_tokens": 1},
            "completion_tokens_details": {"reasoning_tokens": 1},
        })
        self.assertEqual(usage, {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "cached_tokens": 4,
            "cache_write_tokens": 1,
            "reasoning_tokens": 1,
        })

    def test_invalid_and_missing_values_omitted(self):
        self.assertEqual(convert_usage({
            "prompt_tokens": True,
            "input_tokens": "42",
            "output_tokens": -5,
            "cached_tokens": 3.0,
            "reasoning_tokens": "x",
        }), {"prompt_tokens": 42, "cached_tokens": 3})
        self.assertEqual(convert_usage(None), {})
        self.assertEqual(convert_usage({"input_tokens": []}), {})


class ParseResponseTests(unittest.TestCase):
    def test_completed_text_tools_reasoning_and_diagnostics(self):
        result = parse_response({
            "id": "resp_1",
            "status": "completed",
            "output": [
                {"type": "reasoning", "summary": [
                    {"type": "summary_text", "text": "think "},
                    {"type": "summary_text", "text": "hard"},
                ]},
                {"type": "message", "content": [
                    {"type": "output_text", "text": "Hel"},
                    {"type": "output_text", "text": "lo"},
                ]},
                {"type": "function_call", "id": "fc_1",
                 "call_id": "call_1", "name": "read",
                 "arguments": {"b": 1, "a": 2}, "status": "completed"},
            ],
            "usage": {
                "input_tokens": 100, "output_tokens": 10,
                "input_tokens_details": {"cached_tokens": 40},
            },
            "prompt_cache_diagnostics": {
                "type": "prompt_cache", "reason": "hit",
                "comparison_reusable_tokens": 512,
                "cache_missed_tokens": ["not-scalar"],
                "message": "secret-detail",
                "nested": {"x": 1},
            },
        })
        self.assertEqual(result["id"], "resp_1")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["text"], "Hello")
        self.assertEqual(result["finish_reason"], "tool_calls")
        self.assertEqual(result["reasoning"], "think hard")
        self.assertEqual(result["tool_calls"], [{
            "id": "call_1", "name": "read", "arguments": '{"a":2,"b":1}',
            "call_id": "call_1", "item_id": "fc_1",
        }])
        self.assertEqual(result["usage"], {
            "prompt_tokens": 100, "completion_tokens": 10,
            "cached_tokens": 40,
        })
        self.assertEqual(result["diagnostics"], {
            "type": "prompt_cache", "reason": "hit",
            "comparison_reusable_tokens": 512,
        })
        self.assertNotIn("secret-detail", canonical_json(result["diagnostics"]))
        self.assertIsNone(result["error"])

    def test_tool_call_id_fallbacks(self):
        result = parse_response({
            "status": "completed",
            "output": [
                {"type": "function_call", "call_id": "call_only",
                 "name": "a", "arguments": "{}"},
                {"type": "function_call", "id": "fc_only",
                 "name": "b", "arguments": "{}"},
                {"type": "function_call", "name": "c",
                 "arguments": None},
            ],
        })
        self.assertEqual(result["tool_calls"][0]["id"], "call_only")
        self.assertEqual(result["tool_calls"][0]["call_id"], "call_only")
        self.assertNotIn("item_id", result["tool_calls"][0])
        self.assertEqual(result["tool_calls"][1]["id"], "fc_only")
        self.assertNotIn("call_id", result["tool_calls"][1])
        self.assertNotIn("item_id", result["tool_calls"][1])
        self.assertEqual(result["tool_calls"][2],
                         {"id": "", "name": "c", "arguments": "{}"})
        self.assertEqual(result["finish_reason"], "tool_calls")

    def test_completed_without_tools_is_stop(self):
        result = parse_response({
            "id": "resp_2", "status": "completed",
            "output": [{"type": "message", "content": [
                {"type": "output_text", "text": "done"}]}],
        })
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(result["text"], "done")
        self.assertEqual(result["tool_calls"], [])
        self.assertEqual(result["reasoning"], "")
        self.assertEqual(result["diagnostics"], {})

    def test_incomplete_max_output_tokens_is_length(self):
        result = parse_response({
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{"type": "message", "content": [
                {"type": "output_text", "text": "partial"}]}],
        })
        self.assertEqual(result["finish_reason"], "length")
        self.assertEqual(result["text"], "partial")

    def test_error_reduced_to_type_and_code(self):
        result = parse_response({
            "status": "failed",
            "output": [],
            "error": {"type": "server_error", "code": "overloaded",
                      "message": "secret-message"},
        })
        self.assertEqual(result["finish_reason"], "error")
        self.assertEqual(result["error"], "server_error:overloaded")
        self.assertNotIn("secret-message", result["error"] or "")

    def test_failed_status_without_error_field(self):
        result = parse_response({"status": "failed", "output": []})
        self.assertEqual(result["finish_reason"], "error")
        self.assertEqual(result["error"], "error")

    def test_empty_and_malformed_payloads(self):
        expected = {
            "id": "", "status": "", "text": "", "tool_calls": [],
            "usage": {}, "finish_reason": "", "reasoning": "",
            "diagnostics": {}, "error": None,
        }
        self.assertEqual(parse_response({}), expected)
        self.assertEqual(parse_response(None), expected)
        result = parse_response({
            "status": "completed",
            "output": [None, "junk", {"type": "message", "content": [
                None, {"type": "output_text", "text": "ok"}]}],
            "prompt_cache_diagnostics": "not-a-dict",
        })
        self.assertEqual(result["text"], "ok")
        self.assertEqual(result["diagnostics"], {})


if __name__ == "__main__":
    unittest.main()
