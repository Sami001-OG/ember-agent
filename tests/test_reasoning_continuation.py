"""Offline wire tests for reasoning continuation and effort encoding.

Opaque provider data (Anthropic signatures, OpenRouter reasoning_details,
Gemini thought signatures, DeepSeek reasoning_content) must be replayed only
from authenticated or in-memory state onto the exact assistant message, within
the documented scope.  No live providers are contacted.
"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx

from my_agent.config import Config
from my_agent.llm import LLM, effort_support
from my_agent.model_defaults import NIM_LIGHTNING, NIM_ULTRA
from my_agent.session import Session

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file",
    "parameters": {"type": "object",
                   "properties": {"path": {"type": "string"}},
                   "required": ["path"]}}}]
USER = {"role": "user", "content": "goal", "ui_turn": "turn-1"}


def assistant(content, calls, turn="turn-1", reasoning=None):
    message = {
        "role": "assistant", "content": content, "ui_turn": turn,
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {
                "name": name, "arguments": arguments}}
            for call_id, name, arguments in calls],
    }
    if reasoning is not None:
        message["reasoning"] = reasoning
    return message


def sse(*events):
    return b"".join(b"data: " + json.dumps(event).encode() + b"\n\n"
                    for event in events) + b"data: [DONE]\n\n"


def done_sse():
    return httpx.Response(200, content=sse(
        {"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]}))


class ContinuationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def make_llm(self, model, responses=(), **overrides):
        values = {
            "model": model, "api_key": "test-key",
            "workdir": self.root, "session_dir": self.root / ".sessions",
            "memory_file": self.root / "memory.json",
            "permissions_file": self.root / "permissions.json",
            "goals_file": self.root / "goals.json",
            "llm_max_retries": 1, "stream": False,
        }
        values.update(overrides)
        llm = LLM(Config(**values))
        self.addCleanup(llm.close)
        requests = []
        queued = iter(responses)

        def send(request):
            requests.append(json.loads(request.content))
            return next(queued)

        llm.client.close()
        llm.client = httpx.Client(transport=httpx.MockTransport(send))
        return llm, requests

    def streamed_tool_restart(self, model, body):
        """Resume after the tool completed but before delivery of its result."""
        session = Session.new(self.root)
        session.append(USER)
        source, _ = self.make_llm(model, [httpx.Response(200, content=body)],
                                  stream=True, persist_continuations=True)
        source.restore_continuations(session)
        source.ask(session.messages, TOOLS, on_delta=lambda _: None)
        session.append(assistant("", [("t1", "read_file", '{"path":"x.txt"}')]))
        source.save_continuations(session)
        source.close()
        session.append({"role": "tool", "tool_call_id": "t1", "content": "c"})
        session = Session.load(self.root, session.id)
        session.append({"role": "user", "content": "continue", "ui_turn": "turn-2"})
        final = ({"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"}
                 if model.startswith("anthropic/") else
                 {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]})
        resumed, requests = self.make_llm(model, [httpx.Response(200, json=final)],
                                          persist_continuations=True)
        resumed.restore_continuations(session)
        resumed.ask(session.messages, TOOLS)
        session.append({"role": "assistant", "content": "done", "ui_turn": "turn-2"})
        session.append({"role": "user", "content": "new goal", "ui_turn": "turn-3"})
        fresh, later = self.make_llm(model, [httpx.Response(200, json=final)],
                                     persist_continuations=True)
        fresh.restore_continuations(session)
        fresh.ask(session.messages, TOOLS)
        self.assertFalse(fresh._continuations)
        return requests[0]["messages"][1]

    # ------------------------------------------------------------- effort #
    def test_provider_controlled_auto_omits_all_transports(self) -> None:
        for model in ("openai/gpt-test", "openrouter/test-model",
                      "deepseek/deepseek-flash", f"nim/{NIM_LIGHTNING}",
                      f"nim/{NIM_ULTRA}"):
            with self.subTest(model=model):
                llm, _ = self.make_llm(
                    model, reasoning_effort_auto=True,
                    reasoning_effort_adaptive=False)
                llm.config.reasoning_effort = "high"  # stale, must be gated
                payload = llm._payload([], TOOLS, False)
                for key in ("reasoning_effort", "reasoning", "thinking",
                            "chat_template_kwargs"):
                    self.assertNotIn(key, payload)

    def test_provider_controlled_auto_omits_anthropic_and_auxiliary(self) -> None:
        body = {"content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn", "usage": {}}
        llm, requests = self.make_llm(
            "anthropic/claude-test", [httpx.Response(200, json=body)],
            reasoning_effort_auto=True, reasoning_effort_adaptive=False)
        llm.config.reasoning_effort = "high"
        self.assertEqual(llm.ask([USER], TOOLS).content, "ok")
        self.assertNotIn("output_config", requests[0])

        tokenrouter, _ = self.make_llm(
            "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free",
            reasoning_effort_auto=True, reasoning_effort_adaptive=False)
        tokenrouter.config.reasoning_effort = "high"
        with tokenrouter.auxiliary_budget(ceiling=128):
            payload = tokenrouter._payload([], [], False)
        self.assertNotIn("reasoning_effort", payload)
        self.assertEqual(payload["max_tokens"], 128)

    def test_manual_and_adaptive_effort_encodings(self) -> None:
        openai, _ = self.make_llm("openai/gpt-test", reasoning_effort="high")
        self.assertEqual(openai._payload([], [], False)["reasoning_effort"], "high")

        openrouter, _ = self.make_llm("openrouter/test-model",
                                      reasoning_effort="high")
        payload = openrouter._payload([], [], False)
        self.assertEqual(payload["reasoning"], {"effort": "high"})
        self.assertNotIn("reasoning_effort", payload)

        adaptive, _ = self.make_llm(
            "openai/gpt-test", reasoning_effort="low",
            reasoning_effort_auto=True, reasoning_effort_adaptive=True)
        self.assertEqual(adaptive._payload([], [], False)["reasoning_effort"], "low")

        deepseek, _ = self.make_llm("deepseek/deepseek-flash",
                                    reasoning_effort="none")
        payload = deepseek._payload([], [], False)
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertNotIn("reasoning_effort", payload)

    def test_explicit_empty_levels_and_unknown_provider(self) -> None:
        self.assertEqual(effort_support("zenmux-ai", "z-ai/other"), set())
        self.assertEqual(effort_support("openai", "gpt-test"),
                         {"low", "medium", "high"})
        self.assertEqual(effort_support("openai", "gpt-test", set()), set())
        llm, _ = self.make_llm("deepseek/deepseek-flash", reasoning_effort="none")
        llm.effort_levels = set()
        payload = llm._payload([], [], False)
        self.assertNotIn("thinking", payload)
        self.assertNotIn("reasoning_effort", payload)

    def test_legacy_config_without_adaptive_field(self) -> None:
        bare = LLM.__new__(LLM)
        bare.provider, bare.model_name, bare.api_mode = "openai", "gpt-test", "openai"
        bare._effort_override = None
        bare.config = SimpleNamespace(reasoning_effort="high",
                                      reasoning_effort_auto=False)
        self.assertEqual(bare._effective_effort(), "high")
        bare.config = SimpleNamespace(reasoning_effort="high",
                                      reasoning_effort_auto=True)
        self.assertEqual(bare._effective_effort(), "")
        bare.provider = "nim"
        self.assertEqual(bare._effective_effort(), "high")

    def test_nim_lightning_and_ultra_wire_encoding(self) -> None:
        cases = (
            ("low", {"enable_thinking": True, "thinking_token_budget": 512}),
            ("medium", {"enable_thinking": True, "thinking_token_budget": 2048}),
            ("high", {"enable_thinking": True}),
            ("none", {"enable_thinking": False}),
        )
        for effort, expected in cases:
            with self.subTest(effort=effort):
                llm, _ = self.make_llm(f"nim/{NIM_LIGHTNING}",
                                       reasoning_effort=effort)
                payload = llm._payload([], [], False)
                self.assertEqual(payload["chat_template_kwargs"], expected)
                self.assertNotIn("reasoning_effort", payload)
                self.assertEqual(payload["max_tokens"], 4096)

        capped, _ = self.make_llm(f"nim/{NIM_LIGHTNING}",
                                  reasoning_effort="low", max_tokens=100)
        self.assertEqual(capped._payload([], [], False)["chat_template_kwargs"],
                         {"enable_thinking": True, "thinking_token_budget": 50})

        ultra, _ = self.make_llm(f"nim/{NIM_ULTRA}", reasoning_effort="high")
        payload = ultra._payload([], [], False)
        self.assertEqual(payload["reasoning_effort"], "high")
        self.assertNotIn("chat_template_kwargs", payload)

        ultra_none, _ = self.make_llm(f"nim/{NIM_ULTRA}", reasoning_effort="none")
        payload = ultra_none._payload([], [], False)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("reasoning_effort", payload)

        other, _ = self.make_llm("nim/some-other-model", reasoning_effort="low")
        payload = other._payload([], [], False)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertNotIn("chat_template_kwargs", payload)

    # ---------------------------------------------------------- anthropic #
    def test_anthropic_signed_and_redacted_replay_before_tool_use(self) -> None:
        first = httpx.Response(200, json={
            "content": [
                {"type": "thinking", "thinking": "plan it", "signature": "sig-1"},
                {"type": "redacted_thinking", "data": "opaque-redacted"},
                {"type": "text", "text": "go"},
                {"type": "tool_use", "id": "t1", "name": "read_file",
                 "input": {"path": "x.txt"}},
            ], "stop_reason": "tool_use",
            "usage": {"input_tokens": 11, "output_tokens": 7}})
        second = httpx.Response(200, json={
            "content": [{"type": "text", "text": "done"}],
            "stop_reason": "end_turn", "usage": {}})
        llm, requests = self.make_llm("anthropic/claude-test", [first, second])
        result = llm.ask([USER], TOOLS)
        self.assertEqual(result.usage["prompt_tokens"], 11)
        self.assertFalse(hasattr(result, "_continuation"))
        history = [USER, assistant(
            "go", [("t1", "read_file", '{"path": "x.txt"}')],
            reasoning="SESSION-ONLY-REASONING"),
            {"role": "tool", "tool_call_id": "t1", "content": "contents"}]
        llm.ask(history, TOOLS)
        blocks = requests[1]["messages"][1]["content"]
        self.assertEqual(blocks[0], {"type": "thinking", "thinking": "plan it",
                                     "signature": "sig-1"})
        self.assertEqual(blocks[1], {"type": "redacted_thinking",
                                     "data": "opaque-redacted"})
        self.assertEqual(blocks[2], {"type": "text", "text": "go"})
        self.assertEqual(blocks[3]["type"], "tool_use")
        self.assertNotIn("SESSION-ONLY-REASONING", json.dumps(requests[1]))
        # Existing prompt-cache marking on the final tool is untouched.
        self.assertIn("cache_control", requests[1]["tools"][-1])

    def test_anthropic_streaming_signature_fragments(self) -> None:
        events = (
            {"type": "message_start", "message": {"usage": {"input_tokens": 3}}},
            {"type": "content_block_start", "index": 0,
             "content_block": {"type": "thinking"}},
            {"type": "content_block_delta", "index": 0,
             "delta": {"type": "thinking_delta", "thinking": "pl"}},
            {"type": "content_block_delta", "index": 0,
             "delta": {"type": "thinking_delta", "thinking": "an"}},
            {"type": "content_block_delta", "index": 0,
             "delta": {"type": "signature_delta", "signature": "si"}},
            {"type": "content_block_delta", "index": 0,
             "delta": {"type": "signature_delta", "signature": "g-9"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1,
             "content_block": {"type": "redacted_thinking", "data": "red-1"}},
            {"type": "content_block_stop", "index": 1},
            {"type": "content_block_start", "index": 2,
             "content_block": {"type": "tool_use", "id": "t1", "name": "read_file"}},
            {"type": "content_block_delta", "index": 2,
             "delta": {"type": "input_json_delta",
                       "partial_json": '{"path": "x.txt"}'}},
            {"type": "content_block_stop", "index": 2},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            {"type": "message_stop"},
        )
        # The anthropic SSE handler stops at message_stop; strip [DONE].
        body = sse(*events)[:-len(b"data: [DONE]\n\n")]
        second_events = (
            {"type": "message_start", "message": {}},
            {"type": "content_block_start", "index": 0,
             "content_block": {"type": "text", "text": "done"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            {"type": "message_stop"},
        )
        llm, requests = self.make_llm(
            "anthropic/claude-test",
            [httpx.Response(200, content=body),
             httpx.Response(200, content=sse(*second_events)[:-len(b"data: [DONE]\n\n")])],
            stream=True)
        llm.ask([USER], TOOLS, on_delta=lambda _piece: None)
        history = [USER, assistant("", [("t1", "read_file", '{"path":"x.txt"}')]),
                   {"role": "tool", "tool_call_id": "t1", "content": "c"}]
        llm.ask(history, TOOLS, on_delta=lambda _piece: None)
        blocks = requests[1]["messages"][1]["content"]
        self.assertEqual(blocks[0], {"type": "thinking", "thinking": "plan",
                                     "signature": "sig-9"})
        self.assertEqual(blocks[1], {"type": "redacted_thinking", "data": "red-1"})
        self.assertEqual(self.streamed_tool_restart("anthropic/claude-test", body)["content"],
                         blocks)

    def test_anthropic_unsigned_thinking_is_not_replayed(self) -> None:
        first = httpx.Response(200, json={
            "content": [
                {"type": "thinking", "thinking": "unsigned-plan"},
                {"type": "tool_use", "id": "t1", "name": "read_file",
                 "input": {"path": "x.txt"}},
            ], "stop_reason": "tool_use", "usage": {}})
        second = httpx.Response(200, json={
            "content": [{"type": "text", "text": "done"}],
            "stop_reason": "end_turn", "usage": {}})
        llm, requests = self.make_llm("anthropic/claude-test", [first, second])
        llm.ask([USER], TOOLS)
        history = [USER, assistant(
            "", [("t1", "read_file", '{"path": "x.txt"}')],
            reasoning="SESSION-ONLY-REASONING"),
            {"role": "tool", "tool_call_id": "t1", "content": "c"}]
        llm.ask(history, TOOLS)
        wire = json.dumps(requests[1])
        self.assertNotIn("unsigned-plan", wire)
        self.assertNotIn("SESSION-ONLY-REASONING", wire)
        self.assertNotIn("thinking", wire)

    def test_anthropic_mismatch_new_turn_auxiliary_and_fallback(self) -> None:
        def tool_response(call_id="t1"):
            return httpx.Response(200, json={
                "content": [
                    {"type": "thinking", "thinking": "plan", "signature": "sig-1"},
                    {"type": "tool_use", "id": call_id, "name": "read_file",
                     "input": {"path": "x.txt"}},
                ], "stop_reason": "tool_use", "usage": {}})

        text_response = httpx.Response(200, json={
            "content": [{"type": "text", "text": "done"}],
            "stop_reason": "end_turn", "usage": {}})
        llm, requests = self.make_llm(
            "anthropic/claude-test",
            [tool_response(), tool_response("t2"), text_response, text_response])
        llm.ask([USER], TOOLS)
        wrong = [USER, assistant("", [("other", "read_file", '{"path":"x.txt"}')]),
                 {"role": "tool", "tool_call_id": "other", "content": "c"}]
        llm.ask(wrong, TOOLS)
        self.assertNotIn("sig-1", json.dumps(requests[1]))
        right = [USER, assistant("", [("t1", "read_file", '{"path": "x.txt"}')]),
                 {"role": "tool", "tool_call_id": "t1", "content": "c"}]
        llm.ask(right, TOOLS)
        self.assertIn("sig-1", json.dumps(requests[2]))

        # A new turn prunes the old loop's records before they can replay.
        new_turn = [USER, assistant("", [("t1", "read_file", '{"path":"x.txt"}')]),
                    {"role": "user", "content": "next", "ui_turn": "turn-2"}]
        llm.ask(new_turn, TOOLS)
        self.assertNotIn("sig-1", json.dumps(requests[3]))

        # A fresh LLM (the fallback path constructs one) has no records.
        fresh, fresh_requests = self.make_llm(
            "anthropic/claude-test", [copy.deepcopy(text_response)])
        fresh.ask(right, TOOLS)
        self.assertNotIn("sig-1", json.dumps(fresh_requests[0]))

    def test_anthropic_auxiliary_call_neither_stores_nor_clears(self) -> None:
        def with_signature(signature, text=""):
            return httpx.Response(200, json={
                "content": [
                    {"type": "thinking", "thinking": "p", "signature": signature},
                    {"type": "text", "text": text},
                    {"type": "tool_use", "id": "t1", "name": "read_file",
                     "input": {"path": "x.txt"}},
                ], "stop_reason": "tool_use", "usage": {}})

        final = httpx.Response(200, json={
            "content": [{"type": "text", "text": "done"}],
            "stop_reason": "end_turn", "usage": {}})
        llm, requests = self.make_llm(
            "anthropic/claude-test", [with_signature("sig-main"), with_signature("sig-aux"), final])
        llm.ask([USER], TOOLS)
        with llm.auxiliary_budget(ceiling=128):
            llm.ask([{"role": "user", "content": "name it"}], [])
        self.assertEqual(len(llm._continuations), 1)
        history = [USER, assistant("", [("t1", "read_file", '{"path":"x.txt"}')]),
                   {"role": "tool", "tool_call_id": "t1", "content": "c"}]
        llm.ask(history, TOOLS)
        wire = json.dumps(requests[-1])
        self.assertIn("sig-main", wire)
        self.assertNotIn("sig-aux", wire)

    def test_anthropic_records_survive_until_next_turn(self) -> None:
        calls = httpx.Response(200, json={
            "content": [
                {"type": "thinking", "thinking": "p", "signature": "sig-1"},
                {"type": "tool_use", "id": "t1", "name": "read_file",
                 "input": {"path": "x.txt"}},
            ], "stop_reason": "tool_use", "usage": {}})
        done = httpx.Response(200, json={
            "content": [{"type": "text", "text": "done"}],
            "stop_reason": "end_turn", "usage": {}})
        llm, requests = self.make_llm(
            "anthropic/claude-test",
            [calls, copy.deepcopy(done), copy.deepcopy(done), copy.deepcopy(done)])
        llm.ask([USER], TOOLS)
        history = [USER, assistant("", [("t1", "read_file", '{"path":"x.txt"}')]),
                   {"role": "tool", "tool_call_id": "t1", "content": "c"}]
        llm.ask(history, TOOLS)  # tool-free answer, same turn
        self.assertIn("sig-1", json.dumps(requests[1]))
        # A same-turn follow-up ask still replays the signed block.
        llm.ask(history, TOOLS)
        self.assertIn("sig-1", json.dumps(requests[2]))
        # The next turn prunes it.
        next_turn = history + [{"role": "user", "content": "next",
                                "ui_turn": "turn-2"}]
        llm.ask(next_turn, TOOLS)
        self.assertNotIn("sig-1", json.dumps(requests[3]))
        self.assertEqual(llm._continuations, {})

    # --------------------------------------------------------- openrouter #
    def test_openrouter_reasoning_details_non_streaming(self) -> None:
        details = [
            {"type": "reasoning.text", "text": "step one", "index": 0},
            {"type": "reasoning.encrypted", "data": "opaque-blob", "index": 1},
        ]
        first = httpx.Response(200, json={"choices": [{
            "message": {"content": "", "reasoning_details": details,
                        "tool_calls": [{"id": "t1", "type": "function",
                                        "function": {"name": "read_file",
                                                     "arguments": '{"path": "x.txt"}'}}]},
            "finish_reason": "tool_calls"}]})
        second = httpx.Response(200, json={"choices": [{
            "message": {"content": "done"}, "finish_reason": "stop"}]})
        llm, requests = self.make_llm("openrouter/test-model", [first, second],
                                      reasoning_effort="high")
        result = llm.ask([USER], TOOLS)
        self.assertFalse(hasattr(result, "_continuation"))
        self.assertEqual(requests[0]["reasoning"], {"effort": "high"})
        history = [USER, assistant(
            "", [("t1", "read_file", '{"path":"x.txt"}')],
            reasoning="SESSION-ONLY-REASONING"),
            {"role": "tool", "tool_call_id": "t1", "content": "c"}]
        llm.ask(history, TOOLS)
        message = requests[1]["messages"][1]
        self.assertEqual(message["reasoning_details"], details)
        self.assertNotIn("SESSION-ONLY-REASONING", json.dumps(requests[1]))

    def test_openrouter_reasoning_details_streaming_fragments(self) -> None:
        body = sse(
            {"choices": [{"delta": {"reasoning_details": [
                {"type": "reasoning.text", "text": "a", "index": 0}]}}]},
            {"choices": [{"delta": {"reasoning_details": [
                {"type": "reasoning.encrypted", "data": "blob-", "index": 1}]}}]},
            {"choices": [{"delta": {"reasoning_details": [
                {"type": "reasoning.text", "text": "b", "index": 0},
                {"type": "reasoning.encrypted", "data": "2", "index": 1}]}}]},
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "id": "t1",
                "function": {"name": "read_file",
                             "arguments": '{"path": "x.txt"}'}}]},
               "finish_reason": "tool_calls"}]},
        )
        llm, requests = self.make_llm(
            "openrouter/test-model",
            [httpx.Response(200, content=body), done_sse()], stream=True)
        llm.ask([USER], TOOLS, on_delta=lambda _piece: None)
        history = [USER, assistant("", [("t1", "read_file", '{"path": "x.txt"}')]),
                   {"role": "tool", "tool_call_id": "t1", "content": "c"}]
        llm.ask(history, TOOLS, on_delta=lambda _piece: None)
        self.assertEqual(requests[1]["messages"][1]["reasoning_details"], [
            {"type": "reasoning.text", "text": "ab", "index": 0},
            {"type": "reasoning.encrypted", "data": "blob-2", "index": 1},
        ])
        self.assertEqual(self.streamed_tool_restart("openrouter/test-model", body)["reasoning_details"],
                         requests[1]["messages"][1]["reasoning_details"])

    # ------------------------------------------------------------ deepseek #
    def test_deepseek_reasoning_content_across_turns_and_no_tools_omits(self) -> None:
        def reply(content, reasoning, calls=None):
            message = {"content": content, "reasoning_content": reasoning}
            if calls:
                message["tool_calls"] = calls
            return httpx.Response(200, json={"choices": [{
                "message": message,
                "finish_reason": "tool_calls" if calls else "stop"}]})

        calls1 = [{"id": "t1", "type": "function", "function": {
            "name": "read_file", "arguments": '{"path": "x.txt"}'}}]
        calls2 = [{"id": "t2", "type": "function", "function": {
            "name": "read_file", "arguments": '{"path": "y.txt"}'}}]
        llm, requests = self.make_llm("deepseek/deepseek-flash", [
            reply("", "r-tool-1", calls1),
            reply("the answer", "r-final"),
            reply("", "r-tool-2", calls2),
            reply("done", "r-final-2"),
        ])
        llm.ask([USER], TOOLS)
        step2 = [USER, assistant(
            "", [("t1", "read_file", '{"path":"x.txt"}')],
            reasoning="SESSION-ONLY-REASONING"),
            {"role": "tool", "tool_call_id": "t1", "content": "c"}]
        llm.ask(step2, TOOLS)
        self.assertEqual(requests[1]["messages"][1]["reasoning_content"], "r-tool-1")
        self.assertNotIn("SESSION-ONLY-REASONING", json.dumps(requests[1]))

        turn2_user = {"role": "user", "content": "again", "ui_turn": "turn-2"}
        turn2 = [USER,
                 assistant("", [("t1", "read_file", '{"path": "x.txt"}')]),
                 {"role": "tool", "tool_call_id": "t1", "content": "c"},
                 assistant("the answer", [], turn="turn-1"),
                 turn2_user]
        llm.ask(turn2, TOOLS)
        replayed = [m.get("reasoning_content") for m in requests[2]["messages"]
                    if m["role"] == "assistant"]
        self.assertEqual(replayed, ["r-tool-1", "r-final"])

        no_tools = turn2 + [assistant("", [("t2", "read_file", '{"path":"y.txt"}')],
                                      turn="turn-2"),
                            {"role": "tool", "tool_call_id": "t2", "content": "c"}]
        llm.ask(no_tools, [])
        self.assertNotIn("reasoning_content", json.dumps(requests[3]["messages"]))

        # Same content under a different turn (another chat) must not match.
        alien = [{"role": "user", "content": "other", "ui_turn": "turn-9"},
                 assistant("the answer", [], turn="turn-9")]
        self.assertNotIn("reasoning_content",
                         json.dumps(llm._payload(alien, TOOLS, False)["messages"]))

    def test_deepseek_streaming_reasoning_content_fragments(self) -> None:
        body = sse(
            {"choices": [{"delta": {"reasoning_content": "a-"}}]},
            {"choices": [{"delta": {"reasoning_content": "b"}}]},
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "id": "t1",
                "function": {"name": "read_file",
                             "arguments": '{"path": "x.txt"}'}}]},
               "finish_reason": "tool_calls"}]},
        )
        llm, requests = self.make_llm(
            "deepseek/deepseek-flash",
            [httpx.Response(200, content=body), done_sse()], stream=True)
        llm.ask([USER], TOOLS, on_delta=lambda _piece: None)
        history = [USER, assistant("", [("t1", "read_file", '{"path":"x.txt"}')]),
                   {"role": "tool", "tool_call_id": "t1", "content": "c"}]
        llm.ask(history, TOOLS, on_delta=lambda _piece: None)
        self.assertEqual(requests[1]["messages"][1]["reasoning_content"], "a-b")

    def test_deepseek_stale_persisted_reasoning_content_is_stripped(self) -> None:
        llm, _ = self.make_llm("deepseek/deepseek-flash")
        stale = [USER, {"role": "assistant", "content": "hi",
                        "reasoning_content": "PERSISTED-ONLY",
                        "reasoning": "SESSION-ONLY-REASONING"}]
        wire = json.dumps(llm._payload(stale, TOOLS, False)["messages"])
        self.assertNotIn("PERSISTED-ONLY", wire)
        self.assertNotIn("SESSION-ONLY-REASONING", wire)

    # -------------------------------------------------------------- gemini #
    def test_gemini_thought_signature_non_streaming(self) -> None:
        call = {"id": "t1", "type": "function",
                "extra_content": {"google": {"thought_signature": "sig-gem"}},
                "function": {"name": "read_file",
                             "arguments": '{"path": "x.txt"}'}}
        first = httpx.Response(200, json={"choices": [{
            "message": {"content": "", "tool_calls": [call]},
            "finish_reason": "tool_calls"}]})
        second = httpx.Response(200, json={"choices": [{
            "message": {"content": "done"}, "finish_reason": "stop"}]})
        llm, requests = self.make_llm("gemini/gemini-test", [first, second])
        result = llm.ask([USER], TOOLS)
        self.assertFalse(hasattr(result, "_continuation"))
        history = [USER, assistant("", [("t1", "read_file", '{"path":"x.txt"}')]),
                   {"role": "tool", "tool_call_id": "t1", "content": "c"}]
        llm.ask(history, TOOLS)
        wire_call = requests[1]["messages"][1]["tool_calls"][0]
        self.assertEqual(wire_call["extra_content"],
                         {"google": {"thought_signature": "sig-gem"}})

    def test_gemini_thought_signature_streaming_fragments_and_provider_gate(self) -> None:
        def tool_delta(extra):
            return {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "id": "t1", "extra_content": extra,
                "function": {"name": "read_file",
                             "arguments": '{"path": "x.txt"}'}}]},
                "finish_reason": "tool_calls"}]}

        body = sse(
            tool_delta({"google": {"thought_signature": "si"}}),
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0,
                "extra_content": {"google": {"thought_signature": "g"}}}]}}]},
        )
        second = httpx.Response(200, json={"choices": [{
            "message": {"content": "done"}, "finish_reason": "stop"}]})
        llm, requests = self.make_llm(
            "gemini/gemini-test",
            [httpx.Response(200, content=body), done_sse()], stream=True)
        llm.ask([USER], TOOLS, on_delta=lambda _piece: None)
        history = [USER, assistant("", [("t1", "read_file", '{"path":"x.txt"}')]),
                   {"role": "tool", "tool_call_id": "t1", "content": "c"}]
        llm.ask(history, TOOLS, on_delta=lambda _piece: None)
        self.assertEqual(
            requests[1]["messages"][1]["tool_calls"][0]["extra_content"],
            {"google": {"thought_signature": "sig"}})
        self.assertEqual(self.streamed_tool_restart("gemini/gemini-test", body),
                         requests[1]["messages"][1])

        # The same opaque field from a non-Gemini provider is never replayed.
        plain, plain_requests = self.make_llm(
            "openai/gpt-test",
            [httpx.Response(200, json={"choices": [{
                "message": {"content": "", "tool_calls": [{
                    "id": "t1", "type": "function",
                    "extra_content": {"google": {"thought_signature": "sig-gem"}},
                    "function": {"name": "read_file",
                                 "arguments": '{"path": "x.txt"}'}}]},
                "finish_reason": "tool_calls"}]}),
             second])
        plain.ask([USER], TOOLS)
        plain.ask(history, TOOLS)
        self.assertNotIn("extra_content",
                         json.dumps(plain_requests[1]["messages"][1]["tool_calls"]))

    def test_universal_replay_is_never_done_for_plain_openai(self) -> None:
        first = httpx.Response(200, json={"choices": [{
            "message": {"content": "", "reasoning_content": "r1",
                        "reasoning_details": [
                            {"type": "reasoning.text", "text": "t", "index": 0}],
                        "tool_calls": [{"id": "t1", "type": "function",
                                        "function": {"name": "read_file",
                                                     "arguments": '{"path": "x.txt"}'}}]},
            "finish_reason": "tool_calls"}]})
        second = httpx.Response(200, json={"choices": [{
            "message": {"content": "done"}, "finish_reason": "stop"}]})
        llm, requests = self.make_llm("openai/gpt-test", [first, second])
        llm.ask([USER], TOOLS)
        history = [USER, assistant("", [("t1", "read_file", '{"path":"x.txt"}')]),
                   {"role": "tool", "tool_call_id": "t1", "content": "c"}]
        llm.ask(history, TOOLS)
        message = requests[1]["messages"][1]
        self.assertNotIn("reasoning_content", message)
        self.assertNotIn("reasoning_details", message)

    def test_close_clears_continuation_state(self) -> None:
        first = httpx.Response(200, json={"choices": [{
            "message": {"content": "", "reasoning_content": "r1",
                        "tool_calls": [{"id": "t1", "type": "function",
                                        "function": {"name": "read_file",
                                                     "arguments": '{"path": "x.txt"}'}}]},
            "finish_reason": "tool_calls"}]})
        llm, _ = self.make_llm("deepseek/deepseek-flash", [first])
        llm.ask([USER], TOOLS)
        self.assertEqual(len(llm._continuations), 1)
        llm.close()
        self.assertEqual(llm._continuations, {})


if __name__ == "__main__":
    unittest.main()
