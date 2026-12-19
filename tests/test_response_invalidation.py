"""Graph-driven Responses tool schema invalidation and warm isolation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.llm import LLM, TOKENROUTER_CACHE_TESTED_MODEL


def _tool(name):
    return {"type": "function", "function": {
        "name": name, "description": "Tool",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"}}}}}


def _payload(response_id, text="ok"):
    return {
        "id": response_id, "status": "completed", "model": "test-model",
        "output": [{"type": "message", "content": [
            {"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 10, "output_tokens": 2},
    }


def _names(body):
    return [tool["name"] for tool in body.get("tools", [])]


class ResponseInvalidationTests(unittest.TestCase):
    def agent(self, responder, **settings):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        options = {
            "workdir": root, "session_dir": root / ".sessions",
            "context_dump_dir": root / ".dumps",
            "mcp_config": root / "mcp.json",
            "memory_file": root / "memory.json",
            "goals_file": root / "goals.json",
            "permissions_file": root / "permissions.json",
            "model": "openai/gpt-6.1-sol", "api_key": "fixture",
            "llm_transport": "auto", "responses_previous_response": True,
            "fallback_models": [], "checkpoints": False, "tracing": False,
            "autonomy_mode": "auto", "max_steps": 4, "auto_verify": False,
            "adaptive_planning": False, "behaviour_probes": False,
            "calibrate_effort": False, "stream": False,
            "eager_compact": False, "preload_workspace_map": False,
        }
        options.update(settings)
        agent = Agent(Config(**options))
        self.addCleanup(agent.close)
        agent.llm.client.close()
        agent.llm.client = httpx.Client(
            transport=httpx.MockTransport(responder))
        return agent

    def test_direct_ask_keeps_frozen_tool_stability(self):
        bodies = []

        def responder(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=_payload("resp_1"))

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        llm = LLM(Config(model="openai/gpt-6.1-sol", api_key="fixture"))
        self.addCleanup(llm.close)
        llm.client.close()
        llm.client = httpx.Client(transport=httpx.MockTransport(responder))
        messages = [{"role": "user", "content": "hello"}]
        llm.ask(messages, [_tool("alpha")])
        llm.ask(messages, [_tool("beta")])
        self.assertEqual(_names(bodies[0]), ["alpha"])
        self.assertEqual(_names(bodies[1]), ["alpha"])

    def test_schema_change_invalidates_previous_response_and_updates_tools(self):
        replies = iter((
            _payload("resp_1"), _payload("resp_2"),
            _payload("resp_3"), _payload("resp_4")))
        bodies = []

        def responder(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=next(replies))

        agent = self.agent(responder)
        emit = lambda *_: None
        tools_a, tools_b = [_tool("alpha")], [_tool("beta")]
        m1 = [{"role": "user", "content": "one"}]
        m2 = m1 + [{"role": "assistant", "content": "ok"},
                   {"role": "user", "content": "two"}]
        m3 = m2 + [{"role": "assistant", "content": "ok"},
                   {"role": "user", "content": "three"}]
        m4 = m3 + [{"role": "assistant", "content": "ok"},
                   {"role": "user", "content": "four"}]
        agent._ask(m1, tools_a, None, emit)
        self.assertNotIn("previous_response_id", bodies[0])
        self.assertEqual(_names(bodies[0]), ["alpha"])
        agent._ask(m2, tools_a, None, emit)
        self.assertEqual(bodies[1]["previous_response_id"], "resp_1")
        self.assertEqual(_names(bodies[1]), ["alpha"])
        self.assertEqual(bodies[1]["input"], [
            {"role": "user", "content": [
                {"type": "input_text", "text": "two"}]}])
        # The graph's tool schema changed: no stale continuation id, new tools.
        agent._ask(m3, tools_b, None, emit)
        self.assertNotIn("previous_response_id", bodies[2])
        self.assertEqual(_names(bodies[2]), ["beta"])
        self.assertGreater(len(bodies[2]["input"]), 2)
        # The new schema anchors its own continuation.
        agent._ask(m4, tools_b, None, emit)
        self.assertEqual(bodies[3]["previous_response_id"], "resp_3")
        self.assertEqual(_names(bodies[3]), ["beta"])

    def test_empty_tool_free_requests_preserve_bound_schema(self):
        replies = iter((
            _payload("resp_1"), _payload("resp_2"),
            _payload("resp_3"), _payload("resp_4")))
        bodies = []

        def responder(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=next(replies))

        agent = self.agent(responder)
        emit = lambda *_: None
        tools = [_tool("alpha")]
        m1 = [{"role": "user", "content": "one"}]
        m2 = m1 + [{"role": "assistant", "content": "ok"},
                   {"role": "user", "content": "two"}]
        m3 = m2 + [{"role": "assistant", "content": "ok"},
                   {"role": "user", "content": "three"}]
        m4 = m3 + [{"role": "assistant", "content": "ok"},
                   {"role": "user", "content": "four"}]
        agent._ask(m1, tools, None, emit)
        # A retained final request keeps the same tools and continuation.
        agent._ask(m2, [], None, emit, final_schemas=tools)
        self.assertEqual(bodies[1]["previous_response_id"], "resp_1")
        self.assertEqual(bodies[1]["tool_choice"], "none")
        self.assertEqual(_names(bodies[1]), ["alpha"])
        # A final/direct tool-free request (empty schema) must not erase the
        # bound tools, and must not chain to a different-tool response.
        agent._ask(m3, [], None, emit)
        self.assertEqual(_names(bodies[2]), [])
        self.assertNotIn("previous_response_id", bodies[2])
        self.assertEqual(
            [t["name"] for t in agent.llm._frozen_response_tools], ["alpha"])
        agent._ask(m4, tools, None, emit)
        self.assertEqual(_names(bodies[3]), ["alpha"])
        self.assertNotIn("previous_response_id", bodies[3])

    def test_fallback_llm_binds_and_invalidates_graph_schema(self):
        real_llm = LLM
        bodies = []
        replies = iter((
            _payload("resp_fb1"), _payload("resp_fb2")))

        def responder(request):
            bodies.append(json.loads(request.content))
            if len(bodies) == 1:
                return httpx.Response(400, json={"error": {"message": "bad"}})
            return httpx.Response(200, json=next(replies))

        def maker(config):
            instance = real_llm(config)
            instance.client.close()
            instance.client = httpx.Client(
                transport=httpx.MockTransport(responder))
            return instance

        with patch("my_agent.graph.LLM", side_effect=maker):
            agent = self.agent(responder, fallback_models=[
                "openai/gpt-6.2-sol"])
            emit = lambda *_: None
            tools_a, tools_b = [_tool("alpha")], [_tool("beta")]
            m1 = [{"role": "user", "content": "one"}]
            m2 = m1 + [{"role": "assistant", "content": "ok"},
                       {"role": "user", "content": "two"}]
            agent._ask(m1, tools_a, None, emit)
            self.assertEqual(bodies[0]["model"], "gpt-6.1-sol")
            self.assertEqual(bodies[1]["model"], "gpt-6.2-sol")
            self.assertEqual(_names(bodies[1]), ["alpha"])
            self.assertEqual(agent._active_model, "openai/gpt-6.2-sol")
            agent._ask(m2, tools_b, None, emit)
        self.assertEqual(bodies[2]["model"], "gpt-6.2-sol")
        self.assertEqual(_names(bodies[2]), ["beta"])
        self.assertNotIn("previous_response_id", bodies[2])
        self.assertEqual(agent.llm._last_response_id, "resp_fb2")

    def test_warm_cache_isolated_from_continuation_state(self):
        replies = iter((
            _payload("resp_1"), _payload("resp_warm"), _payload("resp_2")))
        bodies = []

        def responder(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=next(replies))

        llm = LLM(Config(
            model="openai/gpt-6.1-sol", api_key="fixture",
            responses_previous_response=True, cache_warming=True))
        self.addCleanup(llm.close)
        llm.client.close()
        llm.client = httpx.Client(transport=httpx.MockTransport(responder))
        tools = [_tool("read_file")]
        messages = [{"role": "system", "content": "r" * 8000},
                    {"role": "user", "content": "hi"}]
        llm.ask(messages, tools)
        state = json.loads(json.dumps(llm._responses_state))
        with patch("my_agent.llm.pricing.model_price", return_value=(2.0, 8.0)):
            result = llm.warm_cache(
                messages, tools, latency_value_usd=0.01)
        self.assertTrue(result["sent"])
        self.assertIs(bodies[1]["prompt_cache_options"]["prewarm"], True)
        self.assertNotIn("previous_response_id", bodies[1])
        self.assertEqual(_names(bodies[1]), ["read_file"])
        self.assertEqual(llm._last_response_id, "resp_1")
        self.assertEqual(llm._responses_state, state)
        extended = messages + [{"role": "assistant", "content": "ok"},
                               {"role": "user", "content": "continue"}]
        llm.ask(extended, tools)
        self.assertEqual(bodies[2]["previous_response_id"], "resp_1")
        self.assertEqual(bodies[2]["input"][-1]["content"][0]["text"],
                         "continue")
        self.assertEqual(llm._last_response_id, "resp_2")

    def test_warm_cache_uses_explicit_tools_without_poisoning_frozen_state(self):
        replies = iter((
            _payload("resp_warm1"), _payload("resp_direct"),
            _payload("resp_warm2")))
        bodies = []

        def responder(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=next(replies))

        llm = LLM(Config(
            model=f"tokenrouter/{TOKENROUTER_CACHE_TESTED_MODEL}",
            api_key="fixture", llm_transport="responses",
            cache_warming=True))
        self.addCleanup(llm.close)
        llm.client.close()
        llm.client = httpx.Client(transport=httpx.MockTransport(responder))
        messages = [{"role": "system", "content": "x" * 8000},
                    {"role": "user", "content": "hi"}]
        tools_a, tools_b = [_tool("alpha")], [_tool("beta")]
        # Cold warm with tools A must not freeze A for the first direct call.
        first = llm.warm_cache(messages, tools_a, latency_value_usd=0.01)
        self.assertTrue(first["sent"])
        self.assertEqual(_names(bodies[0]), ["alpha"])
        self.assertIsNone(llm._frozen_response_tools)
        self.assertIsNone(llm._last_response_id)
        llm.ask(messages, tools_b)
        self.assertEqual(_names(bodies[1]), ["beta"])
        self.assertEqual(
            [tool["name"] for tool in llm._frozen_response_tools], ["beta"])
        self.assertEqual(llm._last_response_id, "resp_direct")
        # Warm with tools A must use A even though the client froze B.
        second = llm.warm_cache(messages, tools_a, latency_value_usd=0.01)
        self.assertTrue(second["sent"])
        self.assertEqual(_names(bodies[2]), ["alpha"])
        self.assertEqual(
            [tool["name"] for tool in llm._frozen_response_tools], ["beta"])
        self.assertEqual(llm._last_response_id, "resp_direct")

    def test_malformed_or_empty_tools_do_not_poison_frozen_schema(self):
        replies = iter((
            _payload("resp_1"), _payload("resp_2"), _payload("resp_3")))
        bodies = []

        def responder(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=next(replies))

        llm = LLM(Config(model="openai/gpt-6.1-sol", api_key="fixture"))
        self.addCleanup(llm.close)
        llm.client.close()
        llm.client = httpx.Client(transport=httpx.MockTransport(responder))
        messages = [{"role": "user", "content": "hello"}]
        llm.ask(messages, [None, {"type": "function"}])
        self.assertEqual(_names(bodies[0]), [])
        self.assertIsNone(llm._frozen_response_tools)
        llm.ask(messages, [_tool("alpha")])
        self.assertEqual(_names(bodies[1]), ["alpha"])
        llm.ask(messages, [])
        self.assertEqual(_names(bodies[2]), [])
        self.assertEqual(
            [tool["name"] for tool in llm._frozen_response_tools], ["alpha"])

    def test_valid_tools_then_malformed_list_sends_no_tools(self):
        replies = iter((_payload("resp_1"), _payload("resp_2")))
        bodies = []

        def responder(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=next(replies))

        llm = LLM(Config(model="openai/gpt-6.1-sol", api_key="fixture"))
        self.addCleanup(llm.close)
        llm.client.close()
        llm.client = httpx.Client(transport=httpx.MockTransport(responder))
        messages = [{"role": "user", "content": "hello"}]
        llm.ask(messages, [_tool("alpha")])
        self.assertEqual(_names(bodies[0]), ["alpha"])
        llm.ask(messages, [None, {"type": "function"}])
        self.assertEqual(_names(bodies[1]), [])
        self.assertEqual(
            [tool["name"] for tool in llm._frozen_response_tools], ["alpha"])


if __name__ == "__main__":
    unittest.main()
