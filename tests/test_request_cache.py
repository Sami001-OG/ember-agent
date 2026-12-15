"""Verify optional diagnostics at the actual HTTP serialization boundary."""

from __future__ import annotations

import json
import unittest
from dataclasses import fields

import httpx

from my_agent.config import Config
from my_agent.llm import LLM, OPENAI_COMPATIBLE, TOKENROUTER_CACHE_TESTED_MODEL


class RequestProfileTests(unittest.TestCase):
    def client(self, model, enabled=True, final_cache=False,
               base_url="https://provider.invalid/v1",
               final_cache_mode="auto", **settings):
        llm = LLM(Config(model=model, api_key="private-credential",
                         base_url=base_url, trace_request_cache=enabled,
                         tokenrouter_final_tool_cache=final_cache,
                         final_tool_cache=final_cache_mode, **settings))
        hooks = llm.client.event_hooks
        llm.client.close()
        bodies = []

        def reply(request):
            bodies.append(request.content)
            usage = {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}}
            if llm.api_mode == "anthropic":
                return httpx.Response(200, json={
                    "content": [{"type": "text", "text": "ok"}]})
            if llm.api_mode == "responses":
                return httpx.Response(200, json={
                    "id": "resp-test", "status": "completed",
                    "output": [{"type": "message", "content": [
                        {"type": "output_text", "text": "ok"}]}],
                    "usage": usage})
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}}], "usage": usage})

        llm.client = httpx.Client(transport=httpx.MockTransport(reply), event_hooks=hooks)
        self.addCleanup(llm.close)
        return llm, bodies

    def test_tools_history_and_system_are_independent(self):
        def tool(name):
            return {"type": "function", "function": {
                "name": name, "description": "Read", "parameters": {"type": "object"}}}

        for model in ("tokenrouter/offline", "anthropic/offline"):
            with self.subTest(model=model):
                llm, bodies = self.client(model)
                system = {"role": "system", "content": "stable🌱<!-- cache-boundary -->state"}
                messages = [system, {"role": "user", "content": "private prompt"}]
                tools = [tool("one"), tool("two")]
                llm.ask(messages, tools)
                self.assertEqual(llm.last_request_profile["request_bytes"], len(bodies[-1]))
                self.assertNotIn("tools_changed", llm.last_request_profile)
                llm.ask(messages + [{"role": "assistant", "content": "history"}], tools)
                profile = llm.last_request_profile
                self.assertEqual(profile["history_prefix_messages"], 1)
                self.assertFalse(profile["history_rewritten"])
                self.assertFalse(profile["system_changed"])
                self.assertFalse(profile["tools_changed"])
                llm.ask(messages, tools[::-1])
                self.assertTrue(llm.last_request_profile["tools_changed"])
                self.assertTrue(llm.last_request_profile["history_rewritten"])
                llm.ask([{**system, "content": "new system"}, messages[1]], [])
                self.assertEqual(llm.last_request_profile["tool_count"], 0)
                self.assertTrue(llm.last_request_profile["tools_changed"])
                self.assertTrue(llm.last_request_profile["system_changed"])
                self.assertNotIn("private", str(llm.last_request_profile))

    def test_disabled_by_default_path_does_not_observe(self):
        llm, _ = self.client("tokenrouter/offline", enabled=False)
        llm.ask([{"role": "user", "content": "private prompt"}])
        self.assertIsNone(llm.last_request_profile)
        self.assertIsNone(llm._cache_observer)

    def test_suffix_breakdown_is_exact_and_does_not_change_the_wire(self):
        def size(value):
            return len(httpx.Request("POST", "https://provider.invalid", json=value).content)

        first = [{"role": "system", "content": "instructions"},
                 {"role": "user", "content": "task"}]
        arguments = '{"path":"private-λ.py","content":"quoted \\"value\\"\\n"}'
        assistant = {"role": "assistant", "content": "Working 🌱", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}
            for call_id, name, args in (("unique-id", "write_file", arguments),
                                        ("check-id", "verify", "{}"))]}
        receipt = '{"path":"private-λ.py","changed":true}'
        check = '{"passed":true,"output":"private check text\\nOK"}'
        messages = first + [assistant, {"role": "tool", "tool_call_id": "unique-id", "content": receipt},
                            {"role": "tool", "tool_call_id": "check-id", "content": check},
                            {"role": "user", "content": "next"}]
        fields = ("assistant_content", "action_arguments", "tool_results", "verification_results",
                  "user_content", "other")
        for model in ("tokenrouter/offline", "anthropic/offline"):
            with self.subTest(model=model):
                llm, recorded = self.client(model)
                plain, unprofiled = self.client(model, enabled=False)
                llm.ask(first)
                self.assertNotIn("history_suffix_json_bytes", llm.last_request_profile)
                llm.ask(messages)
                plain.ask(messages)
                self.assertEqual(recorded[-1], unprofiled[-1])
                profile = llm.last_request_profile
                self.assertTrue(all(type(value) in {int, bool} for value in profile.values()))
                self.assertEqual(profile["history_suffix_json_bytes"], len(recorded[-1]) - len(recorded[-2]))
                self.assertEqual(sum(profile[f"history_suffix_{field}_json_bytes"] for field in fields),
                                 profile["history_suffix_json_bytes"])
                self.assertEqual(profile["history_suffix_tool_results_json_bytes"], size(receipt))
                self.assertEqual(profile["history_suffix_verification_results_json_bytes"], size(check))
                self.assertEqual(profile["history_suffix_assistant_content_json_bytes"], size("Working 🌱"))
                self.assertEqual(profile["history_suffix_user_content_json_bytes"], size("next"))
                argument_bytes = sum(size(json.loads(a) if llm.api_mode == "anthropic" else a)
                                     for a in (arguments, "{}"))
                self.assertEqual(profile["history_suffix_action_arguments_json_bytes"], argument_bytes)
                self.assertEqual(profile["history_previous_suffix_json_bytes"], 0)
                llm.ask(messages)
                self.assertEqual(llm.last_request_profile["history_suffix_json_bytes"], 0)
                llm.ask(first + [{"role": "user", "content": "replacement"}])
                removed = llm.last_request_profile
                self.assertTrue(removed["history_rewritten"])
                self.assertEqual(removed["history_previous_suffix_json_bytes"],
                                 profile["history_suffix_json_bytes"])
                self.assertEqual(removed["history_prefix_json_bytes"] + removed["history_suffix_json_bytes"],
                                 removed["history_json_bytes"])

    def test_followup_result_can_match_a_call_in_the_unchanged_prefix(self):
        llm, _ = self.client("tokenrouter/offline")
        prefix = [{"role": "assistant", "content": "", "tool_calls": [
            {"id": "stored-id", "type": "function", "function": {"name": "verify", "arguments": "{}"}}]}]
        llm.ask(prefix)
        llm.ask(prefix + [{"role": "tool", "tool_call_id": "stored-id", "content": "check"}])
        profile = llm.last_request_profile
        self.assertEqual(profile["history_suffix_verification_results_json_bytes"], len(b'"check"'))
        self.assertEqual(profile["history_suffix_action_arguments_json_bytes"], 0)

    def test_final_cache_defaults_on_and_can_be_disabled(self):
        field = next(item for item in fields(Config)
                     if item.name == "tokenrouter_final_tool_cache")
        self.assertIs(field.default, True)
        self.assertFalse(Config(tokenrouter_final_tool_cache=False)
                         .tokenrouter_final_tool_cache)

    def test_final_cache_always_retains_tools_on_generic_openai(self):
        llm, bodies = self.client("openai/offline", final_cache=False,
                                  final_cache_mode="always")
        messages = [{"role": "user", "content": "Say ok"}]
        tools = [{"type": "function", "function": {
            "name": "read_file", "description": "Read",
            "parameters": {"type": "object"}}}]
        llm.ask(messages, tools)
        llm.ask_final(messages, tools)
        final = json.loads(bodies[-1])
        self.assertEqual(final["tools"], tools)
        self.assertEqual(final["tool_choice"], "none")

    def test_final_cache_never_wins_over_tokenrouter_default(self):
        llm, bodies = self.client(f"tokenrouter/{TOKENROUTER_CACHE_TESTED_MODEL}",
                                  final_cache=True, final_cache_mode="never",
                                  base_url="https://api.tokenrouter.com/v1")
        llm.ask_final([{"role": "user", "content": "Say ok"}],
                      [{"type": "function", "function": {"name": "read_file"}}])
        self.assertNotIn("tools", json.loads(bodies[-1]))

    def test_anthropic_one_hour_ttl_is_opt_in_and_official_only(self):
        official = "https://api.anthropic.com/v1"
        cases = (("anthropic/offline", "", True, "1h", "1h"),
                 ("anthropic/offline", "", True, "5m", None),
                 ("anthropic/offline", "https://provider.invalid/v1", True, "1h", None),
                 ("minimax-oauth/offline", official, True, "1h", None),
                 ("anthropic/offline", "", False, "1h", None))
        messages = [{"role": "system", "content": "stable <!-- cache-boundary --> volatile"},
                    {"role": "user", "content": "Say ok"}]
        tools = [{"type": "function", "function": {
            "name": "read_file", "description": "Read", "parameters": {"type": "object"}}}]
        for model, endpoint, enabled, requested, expected in cases:
            with self.subTest(model=model, endpoint=endpoint, enabled=enabled, ttl=requested):
                llm, bodies = self.client(model, base_url=endpoint,
                                          prompt_cache=enabled, anthropic_cache_ttl=requested)
                llm.ask(messages, tools)
                body = json.loads(bodies[-1])
                if not enabled:
                    self.assertIsInstance(body["system"], str)
                    self.assertNotIn("cache_control", body["tools"][-1])
                    continue
                for block in (body["system"][0], body["tools"][-1]):
                    self.assertEqual(block["cache_control"]["type"], "ephemeral")
                    self.assertEqual(block["cache_control"].get("ttl"), expected)

    def test_automatic_final_tools_require_compatible_endpoint(self):
        standard = "https://api.tokenrouter.com/v1"
        tested = f"tokenrouter/{TOKENROUTER_CACHE_TESTED_MODEL}"
        variants = (
            (tested, True, standard, True),
            (tested, False, standard, False),
            (tested, True, "https://provider.invalid/v1", False),
            ("tokenrouter/other-model", True, standard, False),
            ("anthropic/offline", True, "https://provider.invalid/v1", False),
            ("openai/offline", False, "", True),
            ("deepseek/offline", False, "", True),
            ("deepseek/offline", False, "https://provider.invalid/v1", False),
            ("nim/offline", False, "", False),
        )
        messages = [{"role": "user", "content": "Say ok"}]
        tools = [{"type": "function", "function": {
            "name": "read_file", "description": "Read", "parameters": {"type": "object"}}}]
        for model, enabled, endpoint, retains_tools in variants:
            with self.subTest(model=model, enabled=enabled, endpoint=endpoint):
                llm, bodies = self.client(model, final_cache=enabled, base_url=endpoint)
                llm.ask(messages, tools)
                llm.ask_final(messages, tools)
                final = json.loads(bodies[-1])
                self.assertEqual("tools" in final, retains_tools)
                if retains_tools:
                    if llm.api_mode == "responses":
                        self.assertEqual(final["tools"], [{
                            "type": "function", "name": "read_file",
                            "description": "Read",
                            "parameters": {"type": "object"}}])
                    else:
                        self.assertEqual(final["tools"], tools)
                    self.assertEqual(final["tool_choice"], "none")
                    self.assertTrue(llm.last_request_profile["tool_choice_changed"])
                    self.assertFalse(llm.last_request_profile["tools_changed"])

    def test_all_transports_preserve_system_tools_and_append_only_history(self):
        tools = [{"type": "function", "function": {
            "name": "read_file", "description": "Read", "parameters": {"type": "object"}}}]
        first = [{"role": "system", "content": "rules<!-- cache-boundary -->task"},
                 {"role": "user", "content": "inspect"}]
        more = [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
        for provider in sorted(set(OPENAI_COMPATIBLE) | {"anthropic", "custom-test"}):
            with self.subTest(provider=provider):
                llm, bodies = self.client(provider + "/offline", base_url=(
                    "https://provider.invalid/v1" if provider == "custom-test" else ""))
                llm.ask(first, tools)
                llm.ask(first + more, tools)
                before, after = map(json.loads, bodies)
                self.assertEqual(before["tools"], after["tools"])
                if llm.api_mode == "responses":
                    self.assertEqual(before["input"], after["input"][:-2])
                    self.assertTrue(
                        after["prompt_cache_key"].startswith("ember-"))
                else:
                    self.assertEqual(before["messages"],
                                     after["messages"][:-2])
                    self.assertNotIn("prompt_cache_key", after)
                self.assertEqual(before.get("system"), after.get("system"))
                if llm.api_mode == "openai":
                    self.assertNotIn("cache_control", json.dumps(after))

    def test_messages_history_and_disabled_tool_choice_are_official_only(self):
        messages = [{"role": "system", "content": "rules<!-- cache-boundary -->task"},
                    {"role": "user", "content": "inspect"}]
        tools = [{"type": "function", "function": {
            "name": "read_file", "description": "Read", "parameters": {"type": "object"}}}]
        for endpoint, enabled in (("", True), ("", False), ("https://provider.invalid/v1", True)):
            llm, bodies = self.client("anthropic/offline", base_url=endpoint,
                                      prompt_cache=enabled, anthropic_cache_history=True)
            llm.ask(messages, tools)
            llm.ask_final(messages, tools)
            before, final = map(json.loads, bodies)
            if enabled and not endpoint:
                self.assertEqual(before["cache_control"], {"type": "ephemeral"})
                self.assertEqual(final["tools"], before["tools"])
                self.assertEqual(final["tool_choice"], {"type": "none"})
            else:
                self.assertNotIn("cache_control", before)
                self.assertNotIn("tools", final)

    def test_usage_aliases_preserve_unknown_zero_and_inclusive_totals(self):
        for usage, hits in (({"input_tokens": 90, "input_tokens_details": {"cached_tokens": 0}}, 0),
                            ({"promptTokenCount": 90, "cachedContentTokenCount": 25}, 25),
                            ({"prompt_cache_hit_tokens": 40, "prompt_cache_miss_tokens": 50}, 40),
                            ({"input_tokens": 30, "cache_read_input_tokens": 55,
                              "cache_creation_input_tokens": 5}, 55)):
            result = LLM._flatten_usage(usage)
            self.assertEqual(result["prompt_tokens"], 90)
            self.assertEqual(result["cached_tokens"], hits)
        self.assertNotIn("cached_tokens", LLM._flatten_usage({"prompt_tokens": 90}))

    def test_streamed_gateway_metadata_counts_cache_and_reasoning_once(self):
        llm, _ = self.client("gemini/offline", stream=True)
        events = [
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]},
            {"usageMetadata": {"promptTokenCount": 90, "cachedContentTokenCount": 55,
                               "candidatesTokenCount": 6, "thoughtsTokenCount": 4}},
        ]
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        llm.client.close()
        llm.client = httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, text=body)))
        response = llm.ask([{"role": "user", "content": "hello"}], on_delta=lambda text: None)
        self.assertEqual(response.usage["cached_tokens"], 55)
        self.assertEqual(response.usage["prompt_tokens"], 90)
        self.assertEqual(response.usage["completion_tokens"], 10)
        self.assertEqual(response.usage["reasoning_tokens"], 4)
