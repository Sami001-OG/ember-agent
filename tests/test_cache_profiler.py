"""Grouped checks for the pure, privacy-safe cache payload profiler."""

from __future__ import annotations

import copy
import json
import unittest

from my_agent.cache_profiler import profile_bodies, profile_payloads


def canonical_bytes(value) -> int:
    return len(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8"))


def chat_tool(name: str, marker: str = "string") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": marker}},
            },
        },
    }


def chat_payload(messages, tools=None, **overrides) -> dict:
    payload = {
        "model": "model-a",
        "messages": messages,
        "temperature": 0.2,
        "tools": tools if tools is not None else [
            chat_tool("alpha_tool"), chat_tool("beta_tool")],
        "tool_choice": "auto",
    }
    payload.update(overrides)
    return payload


def chat_messages(system="SYSTEM_SENTINEL", *history) -> list[dict]:
    return [{"role": "system", "content": system}, *history]


USER_ONE = {"role": "user", "content": "USER_ONE_SECRET_TEXT"}
USER_TWO = {"role": "user", "content": "USER_TWO_SECRET_TEXT"}
ASSISTANT_ONE = {"role": "assistant", "content": "ASSISTANT_SECRET_TEXT"}


class IdenticalAppendOnlyTests(unittest.TestCase):
    def test_output_schema_and_identical_chat_payload(self):
        previous = chat_payload(chat_messages("stable", USER_ONE, ASSISTANT_ONE))
        current = copy.deepcopy(previous)
        result = profile_payloads(previous, current)

        self.assertEqual(set(result), {
            "available", "first_divergence_kind", "first_divergence_index",
            "reusable_prefix_items", "reusable_prefix_json_bytes",
            "previous_items", "current_items", "model_changed",
            "tools_changed", "tool_choice_changed", "instructions_changed",
            "system_changed", "developer_changed", "history_rewritten",
            "history_appended_only", "prompt_cache_key_changed",
            "settings_changed", "provider_cache_hit_rate",
            "theoretical_prefix_hit_rate", "suspected_expired",
            "provider_diagnostics", "recommendations",
        })
        self.assertTrue(result["available"])
        self.assertEqual(result["first_divergence_kind"], "none")
        self.assertIsNone(result["first_divergence_index"])
        self.assertEqual(result["previous_items"], 2)
        self.assertEqual(result["current_items"], 2)
        self.assertEqual(result["reusable_prefix_items"], 2)
        expected_bytes = canonical_bytes(USER_ONE) + canonical_bytes(ASSISTANT_ONE)
        self.assertEqual(result["reusable_prefix_json_bytes"], expected_bytes)
        self.assertAlmostEqual(
            result["theoretical_prefix_hit_rate"],
            expected_bytes / canonical_bytes(current))
        self.assertTrue(result["history_appended_only"])
        self.assertFalse(result["history_rewritten"])
        self.assertFalse(result["suspected_expired"])
        self.assertIsNone(result["provider_cache_hit_rate"])
        self.assertIsNone(result["provider_diagnostics"])
        self.assertEqual(result["recommendations"], [])
        for flag in ("model_changed", "tools_changed", "tool_choice_changed",
                     "instructions_changed", "system_changed",
                     "developer_changed", "prompt_cache_key_changed",
                     "settings_changed"):
            self.assertFalse(result[flag], flag)
            self.assertIs(type(result[flag]), bool, flag)

    def test_append_only_for_chat_anthropic_and_responses(self):
        cases = []

        chat_previous = chat_payload(chat_messages("stable", USER_ONE))
        chat_current = chat_payload(
            chat_messages("stable", USER_ONE, ASSISTANT_ONE, USER_TWO))
        cases.append(("chat", {}, chat_previous, chat_current, 1, 3))

        anthropic_previous = {
            "model": "model-a",
            "system": "stable",
            "messages": [{"role": "user", "content": "USER_ONE_SECRET_TEXT"}],
        }
        anthropic_current = copy.deepcopy(anthropic_previous)
        anthropic_current["messages"] += [
            {"role": "assistant", "content": "ASSISTANT_SECRET_TEXT"},
            {"role": "user", "content": "USER_TWO_SECRET_TEXT"},
        ]
        cases.append(("anthropic", {}, anthropic_previous, anthropic_current, 1, 3))

        responses_previous = {
            "model": "model-a",
            "instructions": "stable",
            "input": [{"role": "user", "content": "USER_ONE_SECRET_TEXT"}],
        }
        responses_current = copy.deepcopy(responses_previous)
        responses_current["input"] += [
            {"role": "assistant", "content": "ASSISTANT_SECRET_TEXT"},
            {"role": "user", "content": "USER_TWO_SECRET_TEXT"},
        ]
        cases.append(("responses", {}, responses_previous, responses_current, 1, 3))

        for name, kwargs, previous, current, reusable, items in cases:
            with self.subTest(shape=name):
                result = profile_payloads(previous, current, **kwargs)
                self.assertTrue(result["available"])
                self.assertEqual(result["first_divergence_kind"], "none")
                self.assertIsNone(result["first_divergence_index"])
                self.assertEqual(result["reusable_prefix_items"], reusable)
                self.assertEqual(result["previous_items"], reusable)
                self.assertEqual(result["current_items"], items)
                self.assertTrue(result["history_appended_only"])
                self.assertFalse(result["history_rewritten"])
                self.assertGreater(result["reusable_prefix_json_bytes"], 0)

    def test_append_only_bodies_use_api_mode_hint(self):
        previous = json.dumps(chat_payload(
            chat_messages("stable", USER_ONE))).encode()
        current = json.dumps(chat_payload(
            chat_messages("stable", USER_ONE, ASSISTANT_ONE))).encode()
        result = profile_bodies(previous, current, api_mode="anthropic")
        # The explicit hint is honoured even for a messages-shaped body: the
        # leading system message is then history, which still appends cleanly.
        self.assertTrue(result["available"])
        self.assertTrue(result["history_appended_only"])


class ToolChangeTests(unittest.TestCase):
    def test_tool_reorder_is_a_divergence_without_leaking_names(self):
        tools = [chat_tool("alpha_secret_tool"), chat_tool("beta_secret_tool")]
        previous = chat_payload(chat_messages("stable", USER_ONE), tools)
        current = chat_payload(
            chat_messages("stable", USER_ONE), list(reversed(tools)))
        result = profile_payloads(previous, current)

        self.assertTrue(result["tools_changed"])
        self.assertEqual(result["first_divergence_kind"], "tools")
        self.assertIsNone(result["first_divergence_index"])
        self.assertEqual(result["reusable_prefix_items"], 0)
        self.assertTrue(any("tool" in item.lower()
                            for item in result["recommendations"]))
        rendered = str(result)
        self.assertNotIn("alpha_secret_tool", rendered)
        self.assertNotIn("beta_secret_tool", rendered)
        self.assertNotIn("USER_ONE_SECRET_TEXT", rendered)

    def test_tool_schema_change_is_a_divergence(self):
        previous = chat_payload(
            chat_messages("stable", USER_ONE), [chat_tool("alpha_tool", "string")])
        current = chat_payload(
            chat_messages("stable", USER_ONE), [chat_tool("alpha_tool", "integer")])
        result = profile_payloads(previous, current)
        self.assertTrue(result["tools_changed"])
        self.assertEqual(result["first_divergence_kind"], "tools")
        self.assertEqual(result["reusable_prefix_items"], 0)

    def test_tool_key_order_is_canonicalized(self):
        previous_tool = chat_tool("alpha_tool")
        reordered_tool = {
            "function": {
                "parameters": previous_tool["function"]["parameters"],
                "description": previous_tool["function"]["description"],
                "name": "alpha_tool",
            },
            "type": "function",
        }
        previous = chat_payload(chat_messages("stable", USER_ONE), [previous_tool])
        current = chat_payload(chat_messages("stable", USER_ONE), [reordered_tool])
        result = profile_payloads(previous, current)
        self.assertFalse(result["tools_changed"])
        self.assertEqual(result["first_divergence_kind"], "none")

    def test_anthropic_tool_schema_change(self):
        def anthropic_payload(marker):
            return {
                "model": "model-a",
                "system": "stable",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{"name": "alpha_tool", "description": "Read",
                           "input_schema": {"type": "object", "properties": {
                               "path": {"type": marker}}}}],
            }

        result = profile_payloads(
            anthropic_payload("string"), anthropic_payload("number"))
        self.assertTrue(result["tools_changed"])
        self.assertEqual(result["first_divergence_kind"], "tools")
        self.assertNotIn("alpha_tool", str(result))


class SystemDeveloperInstructionTests(unittest.TestCase):
    def test_chat_system_change_reports_index_zero(self):
        previous = chat_payload(chat_messages("SYSTEM_V1", USER_ONE))
        current = chat_payload(chat_messages("SYSTEM_V2", USER_ONE))
        result = profile_payloads(previous, current)
        self.assertTrue(result["system_changed"])
        self.assertFalse(result["developer_changed"])
        self.assertEqual(result["first_divergence_kind"], "system")
        self.assertEqual(result["first_divergence_index"], 0)
        self.assertEqual(result["reusable_prefix_items"], 0)
        self.assertNotIn("SYSTEM_V2", str(result))

    def test_chat_developer_change_reports_leading_position(self):
        def messages(developer_text):
            return [
                {"role": "system", "content": "stable system"},
                {"role": "developer", "content": developer_text},
                USER_ONE,
            ]

        result = profile_payloads(
            chat_payload(messages("DEVELOPER_V1")),
            chat_payload(messages("DEVELOPER_V2")))
        self.assertTrue(result["developer_changed"])
        self.assertFalse(result["system_changed"])
        self.assertEqual(result["first_divergence_kind"], "developer")
        self.assertEqual(result["first_divergence_index"], 1)
        self.assertEqual(result["reusable_prefix_items"], 0)
        self.assertNotIn("DEVELOPER_V2", str(result))

    def test_anthropic_system_change_reports_index_zero(self):
        def payload(system):
            return {"model": "model-a", "system": system,
                    "messages": [{"role": "user", "content": "hello"}]}

        result = profile_payloads(payload("stable v1"), payload("stable v2"))
        self.assertTrue(result["system_changed"])
        self.assertEqual(result["first_divergence_kind"], "system")
        self.assertEqual(result["first_divergence_index"], 0)
        self.assertEqual(result["reusable_prefix_items"], 0)

    def test_responses_instructions_change_reports_index_zero(self):
        def payload(instructions):
            return {"model": "model-a", "instructions": instructions,
                    "input": [{"role": "user", "content": "hello"}]}

        result = profile_payloads(payload("INSTRUCTIONS_V1"), payload("INSTRUCTIONS_V2"))
        self.assertTrue(result["instructions_changed"])
        self.assertEqual(result["first_divergence_kind"], "instructions")
        self.assertEqual(result["first_divergence_index"], 0)
        self.assertEqual(result["reusable_prefix_items"], 0)
        self.assertNotIn("INSTRUCTIONS_V2", str(result))

    def test_responses_leading_developer_change(self):
        def payload(developer_text):
            return {
                "model": "model-a",
                "instructions": "stable",
                "input": [
                    {"role": "system", "content": "stable system"},
                    {"role": "developer", "content": developer_text},
                    {"role": "user", "content": "hello"},
                ],
            }

        result = profile_payloads(payload("DEV_V1"), payload("DEV_V2"))
        self.assertTrue(result["developer_changed"])
        self.assertEqual(result["first_divergence_kind"], "developer")
        self.assertEqual(result["first_divergence_index"], 1)
        self.assertEqual(result["previous_items"], 1)
        self.assertEqual(result["current_items"], 1)


class HistoryChangeTests(unittest.TestCase):
    def test_history_rewrite_reports_first_changed_item(self):
        previous = chat_payload(chat_messages("stable", USER_ONE, USER_TWO, ASSISTANT_ONE))
        changed = {"role": "user", "content": "REWRITTEN_SECRET_TEXT"}
        current = chat_payload(chat_messages("stable", USER_ONE, changed, ASSISTANT_ONE))
        result = profile_payloads(previous, current)

        self.assertEqual(result["first_divergence_kind"], "history")
        self.assertEqual(result["first_divergence_index"], 1)
        self.assertEqual(result["reusable_prefix_items"], 1)
        self.assertEqual(result["reusable_prefix_json_bytes"], canonical_bytes(USER_ONE))
        self.assertTrue(result["history_rewritten"])
        self.assertFalse(result["history_appended_only"])
        self.assertNotIn("REWRITTEN_SECRET_TEXT", str(result))

    def test_history_truncation_is_a_rewrite(self):
        previous = chat_payload(chat_messages("stable", USER_ONE, USER_TWO, ASSISTANT_ONE))
        current = chat_payload(chat_messages("stable", USER_ONE))
        result = profile_payloads(previous, current)
        self.assertEqual(result["first_divergence_kind"], "history")
        self.assertEqual(result["first_divergence_index"], 1)
        self.assertEqual(result["reusable_prefix_items"], 1)
        self.assertTrue(result["history_rewritten"])
        self.assertFalse(result["history_appended_only"])

    def test_append_only_is_not_a_rewrite(self):
        previous = chat_payload(chat_messages("stable", USER_ONE))
        current = chat_payload(chat_messages("stable", USER_ONE, USER_TWO))
        result = profile_payloads(previous, current)
        self.assertEqual(result["first_divergence_kind"], "none")
        self.assertIsNone(result["first_divergence_index"])
        self.assertFalse(result["history_rewritten"])
        self.assertTrue(result["history_appended_only"])


class ModelCacheKeySettingsTests(unittest.TestCase):
    def test_model_change_wins_classification(self):
        previous = chat_payload(chat_messages("stable", USER_ONE))
        current = chat_payload(
            chat_messages("stable", USER_ONE), model="secret-model-b")
        result = profile_payloads(previous, current)
        self.assertTrue(result["model_changed"])
        # Model is one of the aggregate settings keys.
        self.assertTrue(result["settings_changed"])
        self.assertEqual(result["first_divergence_kind"], "model")
        self.assertIsNone(result["first_divergence_index"])
        self.assertEqual(result["reusable_prefix_items"], 0)
        self.assertNotIn("secret-model-b", str(result))

    def test_temperature_change_is_settings(self):
        previous = chat_payload(chat_messages("stable", USER_ONE))
        current = chat_payload(chat_messages("stable", USER_ONE), temperature=0.9)
        result = profile_payloads(previous, current)
        self.assertTrue(result["settings_changed"])
        self.assertFalse(result["model_changed"])
        self.assertFalse(result["tool_choice_changed"])
        self.assertFalse(result["prompt_cache_key_changed"])
        self.assertEqual(result["first_divergence_kind"], "settings")
        self.assertEqual(result["reusable_prefix_items"], 0)

    def test_tool_choice_change_is_tool_choice_and_settings(self):
        previous = chat_payload(chat_messages("stable", USER_ONE))
        current = chat_payload(chat_messages("stable", USER_ONE), tool_choice="none")
        result = profile_payloads(previous, current)
        self.assertTrue(result["tool_choice_changed"])
        self.assertTrue(result["settings_changed"])
        self.assertEqual(result["first_divergence_kind"], "settings")
        self.assertTrue(any("tool choice" in item.lower()
                            for item in result["recommendations"]))

    def test_prompt_cache_key_change_is_separate_from_settings(self):
        previous = chat_payload(
            chat_messages("stable", USER_ONE), prompt_cache_key="cache-key-alpha")
        current = chat_payload(
            chat_messages("stable", USER_ONE), prompt_cache_key="cache-key-beta")
        result = profile_payloads(previous, current)
        self.assertTrue(result["prompt_cache_key_changed"])
        self.assertFalse(result["settings_changed"])
        self.assertEqual(result["first_divergence_kind"], "prompt_cache_key")
        self.assertEqual(result["reusable_prefix_items"], 0)
        rendered = str(result)
        self.assertNotIn("cache-key-alpha", rendered)
        self.assertNotIn("cache-key-beta", rendered)

    def test_relevant_settings_variants(self):
        def responses_payload(**overrides):
            payload = {
                "model": "model-a",
                "instructions": "stable",
                "input": [{"role": "user", "content": "hello"}],
                "max_output_tokens": 100,
                "text": {"verbosity": "low"},
                "reasoning": {"effort": "low"},
                "service_tier": "default",
                "parallel_tool_calls": True,
                "prompt_cache_options": {"mode": "auto", "ttl": "5m"},
            }
            payload.update(overrides)
            return payload

        variants = (
            {"max_output_tokens": 200},
            {"text": {"verbosity": "high"}},
            {"reasoning": {"effort": "high"}},
            {"service_tier": "priority"},
            {"parallel_tool_calls": False},
            {"prompt_cache_options": {"mode": "auto", "ttl": "1h"}},
            {"prompt_cache_options": {"mode": "explicit", "ttl": "5m"}},
        )
        for overrides in variants:
            with self.subTest(overrides=overrides):
                result = profile_payloads(
                    responses_payload(), responses_payload(**overrides))
                self.assertTrue(result["settings_changed"])
                self.assertEqual(result["first_divergence_kind"], "settings")

    def test_ignored_keys_do_not_diverge(self):
        previous = chat_payload(
            chat_messages("stable", USER_ONE),
            comparison_response_id="resp-alpha", prewarm=False, stream=False)
        current = chat_payload(
            chat_messages("stable", USER_ONE),
            comparison_response_id="resp-beta", prewarm=True, stream=True)
        result = profile_payloads(previous, current)
        self.assertFalse(result["settings_changed"])
        self.assertFalse(result["prompt_cache_key_changed"])
        self.assertEqual(result["first_divergence_kind"], "none")
        self.assertEqual(result["reusable_prefix_items"], 1)
        rendered = str(result)
        self.assertNotIn("resp-alpha", rendered)
        self.assertNotIn("resp-beta", rendered)

    def test_responses_breakpoint_ttl_is_settings_not_developer_text(self):
        def payload(ttl):
            return {
                "model": "model-a",
                "input": [
                    {"role": "developer", "content": [
                        {"type": "input_text", "text": "stable developer",
                         "prompt_cache_breakpoint": {
                             "mode": "explicit", "ttl": ttl}}]},
                    {"role": "user", "content": "hello"},
                ],
            }

        result = profile_payloads(payload("30m"), payload("12h"))
        self.assertFalse(result["developer_changed"])
        self.assertTrue(result["settings_changed"])
        self.assertEqual(result["first_divergence_kind"], "settings")
        self.assertEqual(result["reusable_prefix_items"], 0)

    def test_moving_history_breakpoint_on_append_is_not_a_rewrite(self):
        breakpoint = {"mode": "explicit", "ttl": "30m"}

        def block(text, marker=None):
            item = {"type": "input_text", "text": text}
            if marker is not None:
                item["prompt_cache_breakpoint"] = marker
            return item

        previous = {
            "model": "model-a",
            "input": [
                {"role": "developer", "content": [block("stable")]},
                {"role": "user", "content": [block("one", breakpoint)]},
            ],
        }
        current = {
            "model": "model-a",
            "input": [
                {"role": "developer", "content": [block("stable")]},
                {"role": "user", "content": [block("one")]},
                {"role": "assistant", "content": [block("two", breakpoint)]},
                {"role": "user", "content": [block("three")]},
            ],
        }
        result = profile_payloads(previous, current)
        self.assertFalse(result["settings_changed"])
        self.assertFalse(result["history_rewritten"])
        self.assertTrue(result["history_appended_only"])
        self.assertEqual(result["first_divergence_kind"], "none")
        self.assertEqual(result["reusable_prefix_items"], 1)
        self.assertEqual(result["current_items"], 3)

    def test_anthropic_cache_control_ttl_is_settings_not_system_text(self):
        def payload(ttl):
            block = {"type": "text", "text": "stable system"}
            if ttl is not None:
                block["cache_control"] = {"type": "ephemeral", "ttl": ttl}
            return {"model": "model-a", "system": [block],
                    "messages": [{"role": "user", "content": "hello"}]}

        result = profile_payloads(payload(None), payload("1h"))
        self.assertFalse(result["system_changed"])
        self.assertTrue(result["settings_changed"])
        self.assertEqual(result["first_divergence_kind"], "settings")


class ProviderUsageDiagnosticsTests(unittest.TestCase):
    def test_provider_diagnostics_pass_through_sanitized(self):
        previous = chat_payload(chat_messages("stable", USER_ONE))
        current = chat_payload(chat_messages("stable", USER_ONE, USER_TWO))
        diagnostics = {
            "attempt": 2,
            "status": 200,
            "kind": "completed",
            "seconds": 1.25,
            "cache_hit": True,
            "stream_reason": None,
            "nested": {"detail": "NESTED_SECRET_TEXT"},
            "items": ["LIST_SECRET_TEXT"],
            "prompt_cache_key": "DIAGNOSTIC_KEY_SECRET",
            "api_key": "API_KEY_SECRET",
            "attempts": [1, 2],
        }
        result = profile_payloads(
            previous, current, provider_diagnostics=diagnostics)
        self.assertEqual(result["provider_diagnostics"], {
            "attempt": 2,
            "status": 200,
            "kind": "completed",
            "seconds": 1.25,
            "cache_hit": True,
            "stream_reason": None,
        })
        rendered = str(result)
        for secret in ("NESTED_SECRET_TEXT", "LIST_SECRET_TEXT",
                       "DIAGNOSTIC_KEY_SECRET", "API_KEY_SECRET"):
            self.assertNotIn(secret, rendered)

    def test_provider_diagnostics_none_and_non_mapping(self):
        payload = chat_payload(chat_messages("stable", USER_ONE))
        self.assertIsNone(
            profile_payloads(payload, payload)["provider_diagnostics"])
        self.assertIsNone(profile_payloads(
            payload, payload,
            provider_diagnostics="not-a-mapping")["provider_diagnostics"])

    def test_provider_cache_hit_rate_usage_shapes(self):
        previous = chat_payload(chat_messages("stable", USER_ONE))
        current = chat_payload(chat_messages("stable", USER_ONE))
        cases = (
            ({"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 40}}, 0.4),
            ({"input_tokens": 100, "input_tokens_details": {"cached_tokens": 25}}, 0.25),
            ({"input_tokens": 30, "cache_read_input_tokens": 55,
              "cache_creation_input_tokens": 15}, 0.55),
            ({"prompt_cache_hit_tokens": 40, "prompt_cache_miss_tokens": 60}, 0.4),
            ({"promptTokenCount": 90, "cachedContentTokenCount": 45}, 0.5),
            ({"prompt_tokens": 100, "cached_tokens": 0}, 0.0),
        )
        for usage, expected in cases:
            with self.subTest(usage=usage):
                result = profile_payloads(
                    previous, current,
                    previous_usage={"prompt_tokens": 10, "cached_tokens": 10},
                    current_usage=usage)
                self.assertAlmostEqual(result["provider_cache_hit_rate"], expected)

    def test_provider_cache_hit_rate_unknown_without_cached_tokens(self):
        payload = chat_payload(chat_messages("stable", USER_ONE))
        result = profile_payloads(
            payload, payload, current_usage={"prompt_tokens": 100})
        self.assertIsNone(result["provider_cache_hit_rate"])
        self.assertFalse(result["suspected_expired"])


class ExpiredInferenceTests(unittest.TestCase):
    def _append_payloads(self):
        long_user = {"role": "user", "content": "long stable history " * 40}
        previous = chat_payload(chat_messages("stable", long_user))
        current = chat_payload(chat_messages("stable", long_user, USER_TWO))
        return previous, current

    def test_matching_prefix_with_no_hits_is_suspected_expired(self):
        previous, current = self._append_payloads()
        result = profile_payloads(
            previous, current,
            current_usage={"prompt_tokens": 1000, "cached_tokens": 0})
        self.assertTrue(result["available"])
        self.assertEqual(result["first_divergence_kind"], "none")
        self.assertGreater(result["reusable_prefix_json_bytes"], 0)
        self.assertTrue(result["suspected_expired"])
        recommendation_text = " ".join(result["recommendations"]).lower()
        self.assertIn("ttl", recommendation_text)
        self.assertIn("routing", recommendation_text)
        self.assertIn("prewarm", recommendation_text)

    def test_matching_prefix_with_expected_hits_is_not_expired(self):
        previous, current = self._append_payloads()
        baseline = profile_payloads(previous, current)
        expected_cached = int(1000 * baseline["theoretical_prefix_hit_rate"])
        result = profile_payloads(
            previous, current,
            current_usage={
                "prompt_tokens": 1000, "cached_tokens": expected_cached})
        self.assertFalse(result["suspected_expired"])

    def test_partial_hits_well_below_estimate_are_suspected(self):
        previous, current = self._append_payloads()
        baseline = profile_payloads(previous, current)
        quarter = int(250 * baseline["theoretical_prefix_hit_rate"])
        result = profile_payloads(
            previous, current,
            current_usage={"prompt_tokens": 1000, "cached_tokens": quarter})
        self.assertTrue(result["suspected_expired"])

    def test_no_expiry_inference_after_an_earlier_divergence(self):
        previous = chat_payload(chat_messages("stable v1", USER_ONE))
        current = chat_payload(chat_messages("stable v2", USER_ONE))
        result = profile_payloads(
            previous, current,
            current_usage={"prompt_tokens": 1000, "cached_tokens": 0})
        self.assertFalse(result["suspected_expired"])

    def test_no_expiry_inference_without_cached_token_report(self):
        previous, current = self._append_payloads()
        result = profile_payloads(
            previous, current, current_usage={"prompt_tokens": 1000})
        self.assertFalse(result["suspected_expired"])
        self.assertIsNone(result["provider_cache_hit_rate"])


class MalformedAndFirstRequestTests(unittest.TestCase):
    def assert_malformed(self, result):
        self.assertFalse(result["available"])
        self.assertEqual(result["reason"], "malformed_payload")
        self.assertEqual(result["first_divergence_kind"], "malformed_payload")
        self.assertIsNone(result["first_divergence_index"])
        for key in ("reusable_prefix_items", "reusable_prefix_json_bytes",
                    "previous_items", "current_items"):
            self.assertEqual(result[key], 0, key)
        for key in ("model_changed", "tools_changed", "tool_choice_changed",
                    "instructions_changed", "system_changed",
                    "developer_changed", "history_rewritten",
                    "history_appended_only", "prompt_cache_key_changed",
                    "settings_changed", "suspected_expired"):
            self.assertFalse(result[key], key)
        self.assertIsInstance(result["recommendations"], list)
        self.assertTrue(result["recommendations"])

    def test_malformed_current_body(self):
        result = profile_bodies(b'{"model": "model-a"}', b"{not json")
        self.assert_malformed(result)

    def test_malformed_previous_body(self):
        valid = json.dumps(chat_payload(chat_messages("stable", USER_ONE))).encode()
        self.assert_malformed(profile_bodies(b"not json", valid))

    def test_non_object_and_empty_bodies_are_malformed(self):
        for body in (b"[1, 2]", b"", b'"text"', b"\xff\xfe"):
            with self.subTest(body=body):
                self.assert_malformed(profile_bodies(None, body))

    def test_non_object_payload_is_malformed(self):
        valid = chat_payload(chat_messages("stable", USER_ONE))
        self.assert_malformed(profile_payloads(valid, ["not", "an", "object"]))

    def test_malformed_body_still_sanitizes_diagnostics(self):
        result = profile_bodies(
            None, b"{broken",
            provider_diagnostics={
                "status": 200, "nested": {"secret": "MALFORMED_SECRET_TEXT"}})
        self.assert_malformed(result)
        self.assertEqual(result["provider_diagnostics"], {"status": 200})
        self.assertNotIn("MALFORMED_SECRET_TEXT", str(result))

    def test_no_previous_payload_is_unavailable_but_counted(self):
        current = chat_payload(chat_messages("stable", USER_ONE, ASSISTANT_ONE))
        result = profile_payloads(
            None, current,
            current_usage={"prompt_tokens": 100, "cached_tokens": 10})
        self.assertFalse(result["available"])
        self.assertEqual(result["previous_items"], 0)
        self.assertEqual(result["current_items"], 2)
        self.assertEqual(result["reusable_prefix_items"], 0)
        self.assertEqual(result["reusable_prefix_json_bytes"], 0)
        self.assertIsNone(result["theoretical_prefix_hit_rate"])
        self.assertAlmostEqual(result["provider_cache_hit_rate"], 0.1)
        self.assertTrue(result["recommendations"])

        body_result = profile_bodies(None, json.dumps(current).encode())
        self.assertFalse(body_result["available"])
        self.assertEqual(body_result["current_items"], 2)

    def test_valid_bodies_round_trip(self):
        previous = {
            "model": "model-a",
            "instructions": "stable",
            "input": [{"role": "user", "content": "hello"}],
        }
        current = copy.deepcopy(previous)
        current["input"].append({"role": "assistant", "content": "done"})
        result = profile_bodies(
            json.dumps(previous).encode(), json.dumps(current).encode(),
            api_mode="responses")
        self.assertTrue(result["available"])
        self.assertEqual(result["reusable_prefix_items"], 1)
        self.assertTrue(result["history_appended_only"])


if __name__ == "__main__":
    unittest.main()
