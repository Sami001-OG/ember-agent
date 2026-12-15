"""Responses transport integration through the real LLM HTTP boundary."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from my_agent.config import Config
from my_agent.context import ContextManager
from my_agent.graph import Agent
from my_agent.llm import TOKENROUTER_CACHE_TESTED_MODEL, LLM


def _tool(name, description="Tool"):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"}}}}}


def _responses_payload(output=None, usage=None, response_id="resp-test",
                       diagnostics=None):
    body = {
        "id": response_id, "status": "completed", "model": "test-model",
        "output": output if output is not None else [{
            "type": "message",
            "content": [{"type": "output_text", "text": "ok"}]}],
        "usage": usage if usage is not None else {
            "input_tokens": 100, "output_tokens": 5},
    }
    if diagnostics is not None:
        body["prompt_cache_diagnostics"] = diagnostics
    return body


class ResponsesLLMTests(unittest.TestCase):
    def client(self, model, responder=None, **settings):
        options = {"model": model, "api_key": "fixture"}
        options.update(settings)
        llm = LLM(Config(**options))
        hooks = llm.client.event_hooks
        llm.client.close()
        requests = []

        def reply(request):
            requests.append(request)
            if responder is not None:
                return responder(request)
            if llm.api_mode == "responses":
                return httpx.Response(200, json=_responses_payload())
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}})

        llm.client = httpx.Client(
            transport=httpx.MockTransport(reply), event_hooks=hooks)
        self.addCleanup(llm.close)
        return llm, requests

    @staticmethod
    def bodies(requests):
        return [json.loads(request.content) for request in requests]

    def test_auto_official_selects_responses_and_freezes_tools(self):
        llm, requests = self.client(
            "openai/gpt-6.1-sol", llm_transport="auto")
        self.assertEqual(llm.api_mode, "responses")
        self.assertEqual(llm.cache_capability.transport, "responses")
        system = (
            "Core rules."
            "\n\nProject instructions (AGENTS.md):\nUse formatter A."
            "\n\n<!-- cache-boundary -->"
            "\nAvailable skills\n- helper"
            "\n\n# Requirements\nvolatile tail")
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": "inspect"}]
        tools = [_tool("zeta"), _tool("alpha")]
        response = llm.ask(messages, tools)
        self.assertEqual(response.content, "ok")
        self.assertEqual(str(requests[-1].url),
                         "https://api.openai.com/v1/responses")
        body = json.loads(requests[-1].content)
        self.assertIn("input", body)
        self.assertNotIn("messages", body)
        developer = [item["content"][0]["text"] for item in body["input"]
                     if item.get("role") == "developer"]
        self.assertEqual(len(developer), 4)
        self.assertIn("Core rules.", developer[0])
        self.assertIn("Use formatter A.", developer[1])
        self.assertIn("Available skills", developer[2])
        self.assertIn("# Requirements", developer[3])
        self.assertEqual([tool["name"] for tool in body["tools"]],
                         ["alpha", "zeta"])
        for tool in body["tools"]:
            self.assertEqual(set(tool),
                             {"type", "name", "description", "parameters"})
        self.assertEqual(body["tool_choice"], "auto")

        # A later, different schema list is ignored for Responses stability.
        llm.ask(messages, [_tool("changed", "Different")])
        self.assertEqual(
            [tool["name"] for tool in json.loads(requests[-1].content)["tools"]],
            ["alpha", "zeta"])

        llm.ask_final(messages, tools)
        final = json.loads(requests[-1].content)
        self.assertEqual(final["tool_choice"], "none")
        self.assertEqual([tool["name"] for tool in final["tools"]],
                         ["alpha", "zeta"])
        self.assertEqual(final["tools"], body["tools"])

    def test_tokenrouter_auto_stays_on_chat(self):
        model = f"tokenrouter/{TOKENROUTER_CACHE_TESTED_MODEL}"
        llm, requests = self.client(model, llm_transport="auto")
        self.assertEqual(llm.api_mode, "openai")
        tools = [_tool("zeta"), _tool("alpha")]
        llm.ask([{"role": "user", "content": "hello"}], tools)
        self.assertTrue(
            str(requests[-1].url).endswith("/chat/completions"))
        body = json.loads(requests[-1].content)
        self.assertIn("messages", body)
        self.assertNotIn("input", body)
        self.assertEqual(body["tools"], tools)
        self.assertEqual(body["tool_choice"], "auto")

    def test_forced_tokenrouter_responses_cache_modes(self):
        model = f"tokenrouter/{TOKENROUTER_CACHE_TESTED_MODEL}"
        usage = {
            "input_tokens": 1000, "output_tokens": 50,
            "input_tokens_details": {
                "cached_tokens": 400, "cache_write_tokens": 100}}
        diagnostics = {"type": "miss", "comparison_reusable_tokens": 800,
                       "cache_missed_tokens": 200}
        messages = [{"role": "system", "content": "s" * 2000},
                    {"role": "user", "content": "hello"}]
        for mode, expected_options, expect_breakpoint in (
                ("implicit", {"mode": "implicit", "ttl": "30m"}, False),
                ("explicit", {"mode": "explicit", "ttl": "30m"}, True)):
            with self.subTest(mode=mode):
                llm, requests = self.client(
                    model, llm_transport="responses",
                    responses_cache_mode=mode,
                    responder=lambda request: httpx.Response(
                        200, json=_responses_payload(
                            usage=usage, diagnostics=diagnostics,
                            response_id="resp-tr")))
                self.assertEqual(llm.api_mode, "responses")
                response = llm.ask(messages, [_tool("read_file")])
                body = json.loads(requests[-1].content)
                self.assertTrue(str(requests[-1].url).endswith("/responses"))
                self.assertEqual(body["prompt_cache_options"],
                                 expected_options)
                self.assertTrue(
                    body["prompt_cache_key"].startswith("ember-"))
                has_breakpoint = "prompt_cache_breakpoint" in json.dumps(
                    body["input"])
                self.assertEqual(has_breakpoint, expect_breakpoint)
                if expect_breakpoint:
                    markers = [
                        block["prompt_cache_breakpoint"]
                        for item in body["input"]
                        if isinstance(item, dict)
                        for block in item.get("content", [])
                        if isinstance(block, dict)
                        and "prompt_cache_breakpoint" in block]
                    self.assertIn({"mode": "explicit", "ttl": "30m"}, markers)
                # Responses input_tokens already includes cached/written
                # tokens; usage must not be inflated by flattening again.
                self.assertEqual(response.usage["prompt_tokens"], 1000)
                self.assertEqual(response.usage["cached_tokens"], 400)
                self.assertEqual(response.usage["cache_write_tokens"], 100)
                self.assertEqual(response.usage["completion_tokens"], 50)
                self.assertEqual(llm.last_cache_diagnostics, diagnostics)
                self.assertEqual(llm._last_response_id, "resp-tr")

    def test_previous_response_sends_only_the_delta(self):
        replies = iter((
            _responses_payload(output=[{
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "read_file", "arguments": '{"path": "a.txt"}'}],
                response_id="resp_1"),
            _responses_payload(response_id="resp_2"),
        ))
        llm, requests = self.client(
            "openai/gpt-6.1-sol", llm_transport="auto",
            responses_previous_response=True,
            responder=lambda request: httpx.Response(
                200, json=next(replies)))
        tools = [_tool("read_file")]
        first = [{"role": "system", "content": "Stable rules."},
                 {"role": "user", "content": "inspect a.txt"}]
        response = llm.ask(first, tools)
        self.assertEqual([call.id for call in response.tool_calls], ["call_1"])
        second = first + [
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_1", "type": "function", "function": {
                    "name": "read_file",
                    "arguments": '{"path": "a.txt"}'}}]},
            {"role": "tool", "tool_call_id": "call_1",
             "content": "file body"},
            {"role": "user", "content": "continue"},
        ]
        llm.ask(second, tools)
        bodies = self.bodies(requests)
        self.assertTrue(bodies[0]["store"])
        self.assertNotIn("previous_response_id", bodies[0])
        self.assertEqual(bodies[1]["previous_response_id"], "resp_1")
        self.assertIs(bodies[1]["store"], True)
        self.assertEqual(bodies[1]["input"], [
            {"type": "function_call_output", "call_id": "call_1",
             "output": "file body"},
            {"role": "user",
             "content": [{"type": "input_text", "text": "continue"}]},
        ])

    def test_streaming_text_function_call_and_usage(self):
        events = [
            {"type": "response.created",
             "response": {"id": "resp_s", "status": "in_progress"}},
            {"type": "response.reasoning_text.delta", "delta": "think"},
            {"type": "response.output_text.delta", "delta": "Hel"},
            {"type": "response.output_text.delta", "delta": "lo"},
            {"type": "response.output_item.added", "output_index": 1,
             "item": {"type": "function_call", "id": "fc_1",
                      "call_id": "call_1", "name": "read_file",
                      "arguments": ""}},
            {"type": "response.function_call_arguments.delta",
             "output_index": 1, "item_id": "fc_1", "delta": '{"path":'},
            {"type": "response.function_call_arguments.delta",
             "output_index": 1, "item_id": "fc_1", "delta": '"a.txt"}'},
            {"type": "response.completed", "response": {
                "id": "resp_s", "status": "completed",
                "output": [
                    {"type": "message", "content": [
                        {"type": "output_text", "text": "Hello"}]},
                    {"type": "function_call", "id": "fc_1",
                     "call_id": "call_1", "name": "read_file",
                     "arguments": '{"path":"a.txt"}'}],
                "usage": {
                    "input_tokens": 1100, "output_tokens": 30,
                    "input_tokens_details": {"cached_tokens": 1000}}}},
        ]
        body_text = "".join(
            f"data: {json.dumps(event)}\n\n" for event in events)
        body_text += "data: [DONE]\n\n"
        llm, requests = self.client(
            "openai/gpt-6.1-sol", llm_transport="auto", stream=True,
            responder=lambda request: httpx.Response(200, text=body_text))
        deltas: list[str] = []
        response = llm.ask(
            [{"role": "user", "content": "hello"}], [_tool("read_file")],
            on_delta=deltas.append)
        self.assertTrue(json.loads(requests[-1].content)["stream"])
        # Streamed pieces only: the completed text is not published twice.
        self.assertEqual("".join(deltas), "Hello")
        self.assertEqual(response.content, "Hello")
        self.assertEqual(response.reasoning, "think")
        self.assertEqual(response.finish_reason, "tool_calls")
        self.assertEqual([call.id for call in response.tool_calls], ["call_1"])
        self.assertEqual(response.tool_calls[0].arguments, '{"path":"a.txt"}')
        self.assertEqual(response.usage["prompt_tokens"], 1100)
        self.assertEqual(response.usage["cached_tokens"], 1000)
        self.assertEqual(llm._last_response_id, "resp_s")

    def test_warm_cache_gated_by_config_and_sends_once(self):
        model = f"tokenrouter/{TOKENROUTER_CACHE_TESTED_MODEL}"
        messages = [{"role": "system", "content": "x" * 8000},
                    {"role": "user", "content": "hi"}]
        tools = [_tool("read_file")]
        for warming, expected_sent in ((False, False), (True, True)):
            with self.subTest(cache_warming=warming):
                llm, requests = self.client(
                    model, llm_transport="responses", cache_warming=warming)
                result = llm.warm_cache(
                    messages, tools, latency_value_usd=0.01)
                self.assertEqual(result["sent"], expected_sent)
                self.assertEqual(len(requests), 1 if expected_sent else 0)
                if expected_sent:
                    body = json.loads(requests[-1].content)
                    self.assertEqual(
                        body["prompt_cache_options"]["prewarm"], True)
                    self.assertEqual(body["max_output_tokens"], 1)
                    self.assertEqual(result["usage"]["prompt_tokens"], 100)

    def test_responses_route_enables_cache_aligned_context(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = Config(
                workdir=root, session_dir=root / ".sessions",
                context_dump_dir=root / ".dumps",
                mcp_config=root / "mcp.json", memory_file=root / "memory.json",
                goals_file=root / "goals.json",
                permissions_file=root / "permissions.json",
                model="openai/gpt-6.1-sol", api_key="fixture",
                llm_transport="auto", cache_aligned_context=True,
                fallback_models=[], checkpoints=False, tracing=False)
            agent = Agent(config)
            self.addCleanup(agent.close)
            agent.llm.client.close()
            agent.llm.client = httpx.Client(transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200, json=_responses_payload())))
            self.assertEqual(agent.llm.api_mode, "responses")
            self.assertTrue(agent._use_cache_aligned_context())

    def test_payload_retention_and_cache_off(self):
        messages = [{"role": "user", "content": "hello"}]
        llm, _ = self.client(
            "openai/gpt-4.1", llm_transport="responses",
            responses_cache_retention="in_memory")
        payload = llm._responses_payload(messages, [])
        self.assertEqual(payload["prompt_cache_retention"], "in_memory")
        # Earlier models use provider-default implicit caching; the
        # prompt_cache_options control surface is claimed only where TTL
        # options exist (5.6+ / probed gateway routes).
        self.assertNotIn("prompt_cache_options", payload)
        off, _ = self.client(
            "openai/gpt-6.1-sol", llm_transport="auto",
            responses_cache_mode="off")
        self.assertNotIn("prompt_cache_options",
                         off._responses_payload(messages, []))

    def test_cache_aware_compaction_defers_non_emergency_rewrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = Config(
                workdir=root, session_dir=root / "s",
                context_dump_dir=root / "dumps", context_window=4000,
                context_reserve=500, compression_threshold=0.5,
                hygiene_threshold=0.85, model="openai/gpt-4.1",
                cache_aware_compaction=True)
            manager = ContextManager(config)
            messages = [{"role": "system", "content": "sys"}]
            for index in range(12):
                messages.append({"role": "user",
                                 "content": f"user {index} " + "x" * 400})
                messages.append({"role": "assistant",
                                 "content": f"answer {index} " + "y" * 400})
            manager.calibrate(
                {"prompt_tokens": 2000, "cached_tokens": 1900}, messages)
            self.assertEqual(manager.last_input_tokens, 2000)
            self.assertEqual(manager.last_cached_tokens, 1900)
            fitted, report = manager.fit(
                messages, expected_future_calls=4)
            self.assertEqual(report["cache_compaction"]["action"], "defer")
            self.assertAlmostEqual(
                report["cache_compaction"]["cache_hit_rate"], 0.95)
            self.assertFalse(report["summarized"])
            self.assertEqual(fitted, messages)

    def test_reasoning_models_omit_temperature(self):
        reasoning_model, _ = self.client(
            "openai/gpt-5.6", llm_transport="auto", temperature=0.2)
        payload = reasoning_model._responses_payload(
            [{"role": "user", "content": "hi"}], [])
        self.assertNotIn("temperature", payload)
        classic, _ = self.client(
            "openai/gpt-4.1", llm_transport="responses", temperature=0.2,
            reasoning_effort="high", reasoning_effort_auto=False)
        classic_payload = classic._responses_payload(
            [{"role": "user", "content": "hi"}], [])
        self.assertEqual(classic_payload["temperature"], 0.2)
        self.assertNotIn("reasoning", classic_payload)
        gateway_model = f"tokenrouter/{TOKENROUTER_CACHE_TESTED_MODEL}"
        gateway, _ = self.client(
            gateway_model, llm_transport="responses", temperature=0)
        gateway_payload = gateway._responses_payload(
            [{"role": "user", "content": "hi"}], [])
        self.assertEqual(gateway_payload["temperature"], 0)

    def test_invalid_responses_config_is_rejected(self):
        for settings in (
                {"llm_transport": "carrier"},
                {"responses_cache_mode": "sometimes"},
                {"responses_cache_ttl": "7d"},
                {"responses_cache_retention": "forever"}):
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    Config(**settings)


if __name__ == "__main__":
    unittest.main()
