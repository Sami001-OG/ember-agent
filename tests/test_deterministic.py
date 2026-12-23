"""Deterministic agent-loop tests with a scripted model (no provider needed)."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import deque
from pathlib import Path

import httpx

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.llm import ChatResponse, ToolCall
from my_agent.planner import build, should_plan
from my_agent.requirements import parse_requirements
from my_agent.session import Session
from my_agent.trajectory import analyze


class ScriptedLLM:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.responses = deque(responses)
        self.calls: list[list] = []
        self.tool_schemas: list[list | None] = []
        self.last_retries = 0
        self.retries = 0

    def ask(self, messages, tools=None, on_delta=None):
        self.calls.append(list(messages))
        self.tool_schemas.append(tools)
        if not self.responses:
            raise RuntimeError("script exhausted")
        return self.responses.popleft()

    def close(self) -> None:
        pass


def response(content: str = "", calls: list[ToolCall] | None = None,
             usage: dict | None = None, finish: str = "stop") -> ChatResponse:
    return ChatResponse(content=content, tool_calls=calls or [],
                        usage=usage or {"prompt_tokens": 10,
                                        "completion_tokens": 5},
                        finish_reason=finish)


def call(name: str, **args) -> ToolCall:
    return ToolCall(id=f"c-{name}", name=name,
                    arguments=json.dumps(args))


class DeterministicLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self, **overrides) -> Config:
        values = dict(
            workdir=self.root, session_dir=self.root / ".sessions",
            context_dump_dir=self.root / ".dumps",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            autonomy_mode="auto", max_steps=6, auto_verify=False,
            checkpoints=False, tracing=True, calibrate_effort=False,
            adaptive_planning=True, behaviour_probes=True,
            eager_compact=False,
        )
        values.update(overrides)
        return Config(**values)

    def agent_with(self, responses: list[ChatResponse], **overrides):
        agent = Agent(self.config(**overrides))
        scripted = ScriptedLLM(responses)
        agent.llm = scripted
        agent.context.llm = scripted
        return agent, scripted

    def test_segmented_answer_is_one_exact_turn(self) -> None:
        line = "A repeated sentence with enough text to exercise the entire saved answer, including spaces. 🌱\n"
        expected = line * 200
        parts = [expected[:51], expected[51:len(line)*100], line*50, line*50]
        for model_led in (True, False):
            with self.subTest(model_led=model_led):
                agent, scripted = self.agent_with([
                    response(parts[0], finish="length"),
                    response(parts[1], finish="max_tokens"),
                    response(parts[2], finish="length"), response(parts[3]),
                    response("yes"),
                ], model_led=model_led, max_answer_segments=4)
                self.addCleanup(agent.close)
                events = []
                answer = agent.run("Repeat the sentence 200 times.",
                                   emit=lambda k, d: events.append((k, d)))
                self.assertEqual(answer, expected)
                self.assertEqual(agent.outcome, "complete")
                restored = Session.load(agent.config.session_dir, agent.session.id)
                self.assertEqual(restored.ui_turns()[-1]["answer"], expected)
                self.assertEqual([m["content"] for m in restored.messages
                                  if m["role"] == "assistant"], [expected])
                self.assertEqual([d["text"] for k, d in events if k == "final"], [expected])
                self.assertEqual([d["text"] for k, d in events if k == "answer_segment"],
                                 ["".join(parts[:i]) for i in range(1, 4)])
                self.assertEqual(scripted.tool_schemas[1:], [[], [], []])
                self.assertEqual(scripted.calls[3][-2]["content"], "".join(parts[:3]))
                self.assertEqual(agent.total_usage["completion_tokens"], 20)
                agent.run("Did you finish?")
                history = [m["content"] for m in scripted.calls[-1]]
                self.assertEqual(history.count(expected), 1)
                self.assertNotIn("Continue exactly where", str(history))

    def test_segment_rejects_tools_empty_and_filtered_tails(self) -> None:
        for tail in (response(calls=[call("write_file", path="bad", content="no")]),
                     ChatResponse("discard", tool_output_truncated=True),
                     ChatResponse("", reasoning="private", finish_reason="length"),
                     response("discard", finish="content_filter")):
            with self.subTest(tail=tail):
                agent, scripted = self.agent_with([
                    response("prefix", finish="length"), tail], model_led=True)
                self.addCleanup(agent.close)
                answer = agent.run("Tell me a long story")
                self.assertEqual(agent.outcome, "incomplete")
                self.assertEqual(len(scripted.calls), 2)
                self.assertIn("prefix", answer)
                self.assertNotIn("discard", answer)
                self.assertEqual(agent.session.messages[-1]["content"], "prefix")
                self.assertFalse((self.root / "bad").exists())

    def test_answer_prefix_survives_stop_conditions(self) -> None:
        prefix = "long text\n" * 1800
        for settings, outcome in [
                ({"max_steps": 1}, "limit_reached"),
                ({"max_turn_tokens": 15}, "limit_reached"),
                ({"max_answer_segments": 1}, "incomplete"),
                ({}, "error")]:
            with self.subTest(settings=settings):
                agent, scripted = self.agent_with([response(prefix, finish="length")], **settings)
                self.addCleanup(agent.close)
                answer = agent.run("Tell me a long story")
                self.assertEqual(agent.outcome, outcome)
                self.assertIn(prefix, answer)
                self.assertEqual(agent.session.messages[-1]["content"], prefix)
                self.assertEqual(len(scripted.calls), 1 if settings else 2)

    def test_cancel_and_steer_between_segments(self) -> None:
        for cancel in (True, False):
            agent, scripted = self.agent_with([
                response("first", finish="length"), response("replacement")], model_led=True)
            self.addCleanup(agent.close)
            notes = []
            def handle(kind, data):
                if kind == "answer_segment" and data["text"]:
                    notes.append("Change the answer")
            answer = agent.run("Tell me a long story", emit=handle,
                               cancelled=lambda: cancel and bool(notes),
                               steer=lambda: [notes.pop()] if notes else [])
            if cancel:
                self.assertEqual(agent.outcome, "cancelled")
                self.assertIn("first", answer)
                self.assertEqual(len(scripted.calls), 1)
            else:
                self.assertEqual(answer, "replacement")
                self.assertNotIn("Continue exactly where", str(scripted.calls[-1]))

    def test_write_then_final_completes(self) -> None:
        agent, scripted = self.agent_with([
            response(calls=[call("write_file", path="math.py",
                                 content="def add(a, b):\n    return a + b\n")]),
            response("added add()"),
        ])
        final = agent.run("write math.py")
        self.assertEqual(final, "added add()")
        self.assertTrue((self.root / "math.py").exists())
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(len(scripted.calls), 2)

    def test_missing_requirement_triggers_another_turn(self) -> None:
        (self.root / "SPEC.md").write_text(
            "Implement add(a, b) and subtract(a, b).\n", encoding="utf-8")
        agent, scripted = self.agent_with([
            response(calls=[call("write_file", path="math.py",
                                 content="def add(a, b):\n    return a + b\n")]),
            response("done"),   # incomplete -> acceptance retry
            response(calls=[call(
                "write_file", path="math.py",
                content="def add(a, b):\n    return a + b\n\n\n"
                        "def subtract(a, b):\n    return a - b\n")]),
            response("done, both implemented"),
        ])
        final = agent.run("implement the spec")
        self.assertIn("both implemented", final)
        self.assertEqual(agent.outcome, "complete")
        self.assertGreaterEqual(len(scripted.calls), 4)

    def test_provider_default_survives_tool_loop_naming_and_followup(self) -> None:
        """Check the actual wire at the boundary between Agent and LLM."""
        (self.root / "example.txt").write_text("green", encoding="utf-8")
        agent = Agent(self.config(
            model="deepseek/deepseek-flash", api_key="mock", base_url=None,
            fallback_models=[], stream=False, model_led=True, ai_session_names=True,
            compact_report_metadata=True, reasoning_effort="auto",
        ))
        self.addCleanup(agent.close)
        requests = []
        replies = iter([
            {"content": "", "reasoning_content": "check the file", "tool_calls": [{
                "id": "read-1", "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "example.txt"}'},
            }]},
            {"content": "green", "reasoning_content": "verified the color"},
            {"content": "Check Color"},
            {"content": "green"},
        ])

        def send(request):
            requests.append(json.loads(request.content))
            message = next(replies)
            finish = "tool_calls" if "tool_calls" in message else "stop"
            return httpx.Response(200, json={"choices": [
                {"message": message, "finish_reason": finish}]})

        agent.llm.client.close()
        agent.llm.client = httpx.Client(transport=httpx.MockTransport(send))
        self.assertEqual(agent.run("Read example.txt"), "green")
        self.assertEqual(agent.run("Repeat that"), "green")
        first, tool, title, followup = requests
        self.assertEqual(first["messages"][-1]["content"], "Read example.txt")
        self.assertEqual(tool["messages"][-1]["role"], "tool")
        self.assertIn("green", tool["messages"][-1]["content"])
        self.assertEqual(tool["messages"][-2]["reasoning_content"], "check the file")
        self.assertNotIn("reasoning_content", str(title))
        self.assertEqual([m.get("reasoning_content") for m in followup["messages"]
                          if m["role"] == "assistant"], ["check the file", "verified the color"])
        for payload in requests:
            self.assertFalse({"reasoning_effort", "reasoning", "thinking"} & payload.keys())
            for message in payload["messages"]:
                self.assertNotIn("reasoning", message)
                self.assertNotIn("ui_turn", message)
        self.assertFalse(any("reasoning_content" in m for m in agent.session.messages))

    def test_restart_restores_only_the_original_provider_state_and_mode_receipts(self):
        from my_agent.session import Session

        requests = []

        def send(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "OK", "reasoning_content": "original"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 60, "completion_tokens": 10,
                          "completion_tokens_details": {"reasoning_tokens": 4}},
            })

        session_id = None
        for mode in ("auto", "adaptive"):
            config = self.config(
                model="deepseek/deepseek-flash", api_key="mock", base_url=None,
                fallback_models=[], stream=False, model_led=True, ai_session_names=False,
                reasoning_effort=mode, persist_continuations=True,
            )
            session = Session.load(config.session_dir, session_id) if session_id else None
            if session:
                # This field is editable display text; it must never supply replay data.
                session.messages[-1]["reasoning"] = "edited locally"
            agent = Agent(config, session=session)
            try:
                agent.llm.client.close()
                agent.llm.client = httpx.Client(transport=httpx.MockTransport(send))
                self.assertEqual(agent.run("hi"), "OK")
                session_id = agent.session.id
            finally:
                agent.close()

        self.assertEqual(len(requests), 2)
        self.assertNotIn("reasoning_effort", requests[0])
        self.assertEqual(requests[1]["reasoning_effort"], "low")
        self.assertEqual(requests[1]["messages"][-2]["reasoning_content"], "original")
        self.assertNotIn("edited locally", str(requests))
        self.assertNotIn("effort_mode", str(requests))
        rows = Session.load(config.session_dir, session_id).ui_turns()
        self.assertEqual([(r["effort_mode"], r["reasoning_tokens"], r["tokens"]) for r in rows],
                         [("auto", 4, 70), ("adaptive", 4, 70)])

    def test_truncated_tool_batch_retries_smaller_before_raising_budget(self) -> None:
        agent = Agent(self.config(
            model="nim/nvidia/nemotron-3-ultra-550b-a55b", api_key="mock",
            fallback_models=[], stream=True, max_tokens=4096,
            reasoning_effort="high", reasoning_effort_auto=False,
        ))
        self.addCleanup(agent.close)
        attempts: list[dict] = []

        def send(request: httpx.Request) -> httpx.Response:
            attempts.append(json.loads(request.content))
            turn_step = len(attempts)
            if turn_step <= 3:
                path = "discarded.txt" if turn_step < 3 else "note.txt"
                delta = {"tool_calls": [{
                    "index": 0, "id": f"call-{turn_step}", "type": "function",
                    "function": {"name": "write_file", "arguments": json.dumps({
                        "path": path, "content": "one small change\n",
                    })},
                }]}
                finish = "length" if turn_step < 3 else "tool_calls"
            else:
                delta = {"content": "Added the short note."}
                finish = "stop"
            chunk = {"choices": [{"delta": delta, "finish_reason": finish}]}
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

        agent.llm.client.close()
        agent.llm.client = httpx.Client(transport=httpx.MockTransport(send))
        events = []
        result = agent.run("Create note.txt with one line.",
                           emit=lambda kind, data: events.append((kind, data)))

        self.assertEqual(result, "Added the short note.")
        self.assertFalse((self.root / "discarded.txt").exists())
        self.assertEqual((self.root / "note.txt").read_text(), "one small change\n")
        self.assertEqual([r["max_tokens"] for r in attempts], [4096, 4096, 16384, 4096])
        self.assertTrue(all(r["reasoning_effort"] == "high" for r in attempts))
        self.assertEqual(agent.config.max_tokens, 4096)
        self.assertEqual(agent.llm.output_budget(), 4096)
        self.assertIn("patch only one section", attempts[1]["messages"][-1]["content"])
        self.assertIn("Make this call smaller still", attempts[2]["messages"][-1]["content"])
        self.assertEqual(sum(kind == "stream_reset" for kind, _ in events), 2)
        self.assertEqual(sum(kind == "tool_start" for kind, _ in events), 1)
        self.assertFalse(any("tool-call batch was cut off" in (row.get("content") or "")
                             for row in agent.session.messages))

    def test_truncated_stream_recovery_remains_bounded_and_incomplete(self) -> None:
        truncated = ChatResponse("", [], {}, tool_output_truncated=True)
        agent, llm = self.agent_with([truncated] * 4, max_steps=0)
        self.addCleanup(agent.close)
        events = []
        final = agent.run("Update the existing wallpaper.",
                          emit=lambda kind, data: events.append((kind, data)))
        self.assertEqual(len(llm.calls), 3)
        self.assertIn("No calls from the cut-off batches ran", final)
        self.assertFalse(any(kind == "tool_start" for kind, _ in events))
        self.assertEqual(agent.outcome, "incomplete")
        self.assertEqual(agent.last_verification, "unverified")

    def test_prose_after_a_truncated_edit_does_not_establish_completion(self) -> None:
        truncated = ChatResponse("", [], {}, tool_output_truncated=True)
        agent, _ = self.agent_with([truncated, response("All checks passed.")])
        self.addCleanup(agent.close)
        final = agent.run("Update the existing wallpaper.")
        self.assertIn("did not return a complete tool call", final)
        self.assertEqual(agent.outcome, "incomplete")
        self.assertNotIn("All checks passed", final)

    def test_max_steps_is_bounded(self) -> None:
        agent, scripted = self.agent_with(
            [response(calls=[call("terminal", command="echo hi")])
             for _ in range(3)] + [response("summary")],
            max_steps=2)
        final = agent.run("loop forever")
        self.assertIn("max steps", final.lower())
        self.assertLessEqual(len(scripted.calls), 4)

    def test_early_stop_after_verification_passes(self) -> None:
        (self.root / "tests").mkdir()
        (self.root / "tests" / "test_example_math.py").write_text(
            "import unittest, example_math\n"
            "class T(unittest.TestCase):\n"
            "    def test_add(self): self.assertEqual(example_math.add(2, 3), 5)\n",
            encoding="utf-8")
        agent, scripted = self.agent_with([
            response(calls=[call("write_file", path="example_math.py",
                                 content="def add(a, b):\n    return a + b\n")]),
            response("done and verified"),
        ], auto_verify=True)
        final = agent.run("write example_math.py")
        self.assertEqual(final, "done and verified")
        self.assertEqual(len(scripted.calls), 2)
        self.assertEqual(agent.task_state.get("verification"), "passed")
        trace = self.root / ".sessions" / f"{agent.session.id}.trace.jsonl"
        if trace.exists():
            summary = analyze(trace)
            self.assertGreaterEqual(summary["tool_calls"], 1)

    def test_interrupt_returns_and_persists_session(self) -> None:
        agent, _ = self.agent_with([response("never reached")])
        final = agent.run("do work", cancelled=lambda: True)
        self.assertIn("Interrupted", final)
        self.assertTrue((self.root / ".sessions").exists())

    def test_clarify_tool_returns_the_user_answer(self) -> None:
        agent, scripted = self.agent_with([
            response(calls=[call("clarify", question="Which name?",
                                 options=["Alice", "Bob"])]),
            response("using Alice"),
        ])
        final = agent.run("pick a name", ask_user=lambda _q, _o: "Alice")
        self.assertEqual(final, "using Alice")
        results = [str(m.get("content") or "") for m in agent.session.messages
                   if m.get("role") == "tool"]
        self.assertTrue(any('"answer": "Alice"' in row for row in results), results)

    def test_goal_judge_is_skipped_without_goal_tool_use(self) -> None:
        agent, scripted = self.agent_with([
            response(calls=[call("write_file", path="a.txt", content="a")]),
            response("done"),
        ])
        agent.goals.set("finish the task")
        agent.run("create a.txt")
        # Two model calls only: the write and the final. No judge call.
        self.assertEqual(len(scripted.calls), 2)

    def test_trace_records_model_and_tool_calls(self) -> None:
        agent, _ = self.agent_with([
            response(calls=[call("write_file", path="x.txt", content="x")]),
            response("ok"),
        ])
        agent.run("create x.txt")
        trace = self.root / ".sessions" / f"{agent.session.id}.trace.jsonl"
        self.assertTrue(trace.exists())
        summary = analyze(trace)
        self.assertEqual(summary["model_calls"], 2)
        self.assertGreaterEqual(summary["tool_calls"], 1)
        self.assertEqual(summary["outcome"], "complete")

    def test_repeated_read_only_call_is_reused(self) -> None:
        (self.root / "app.py").write_text("x = 1\n", encoding="utf-8")
        agent, scripted = self.agent_with([
            response(calls=[call("glob", pattern="*.py")]),
            response(calls=[call("glob", pattern="*.py")]),
            response("done"),
        ])
        agent.run("list python files")
        contents = [str(m.get("content") or "") for m in agent.session.messages
                    if m.get("role") == "tool"]
        self.assertTrue(any('"cached": true' in item for item in contents),
                        contents)
        self.assertEqual(len(scripted.calls), 3)

    def test_incremental_context_estimate_uses_tail(self) -> None:
        agent, _ = self.agent_with([response("ok"), response("ok")])
        messages = [{"role": "system", "content": "s"},
                    {"role": "user", "content": "hello"}]
        first = agent.context._estimate(messages)
        messages.append({"role": "assistant", "content": "world"})
        second = agent.context._estimate(messages)
        self.assertGreater(second, first)
        self.assertGreaterEqual(agent.context.incremental_hits, 1)


class PlannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_short_goal_is_not_planned(self) -> None:
        ledger = parse_requirements(self.root, "")
        self.assertFalse(should_plan(ledger, "fix the typo in README"))

    def test_enumerated_goal_is_planned(self) -> None:
        goal = ("Do all of this:\n1. create a.py\n2. create b.py\n"
                "3. wire them together\n4. add tests\n")
        plan = build(None, goal)
        self.assertTrue(should_plan(None, goal))
        self.assertGreaterEqual(len(plan.steps), 3)

    def test_spec_requirements_become_steps(self) -> None:
        (self.root / "SPEC.md").write_text(
            "- Implement alpha(x)\n- Implement beta(x)\n- Implement gamma(x)\n"
            "- Implement delta(x)\n- Implement epsilon(x)\n- Implement zeta(x)\n",
            encoding="utf-8")
        ledger = parse_requirements(self.root, "implement the SPEC")
        self.assertTrue(should_plan(ledger, "x" * 200))
        plan = build(ledger, "x" * 200)
        self.assertIn("alpha", " ".join(plan.steps))


if __name__ == "__main__":
    unittest.main()
