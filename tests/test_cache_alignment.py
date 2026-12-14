"""Guided prompt, replay and warm-compaction request regressions."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import httpx

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.sanitize import TURN_CACHE_FACTS
from my_agent.session import Session
from tests.test_deterministic import ScriptedLLM, response


class CacheAlignmentTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.config = Config(
            workdir=root, session_dir=root / ".sessions",
            context_dump_dir=root / ".dumps", mcp_config=root / "mcp.json",
            memory_file=root / "memory.json", goals_file=root / "goals.json",
            permissions_file=root / "permissions.json",
            model="openai/offline", base_url="https://provider.invalid/v1",
            autonomy_mode="auto", max_steps=4, auto_verify=False,
            checkpoints=False, tracing=False, calibrate_effort=False,
            adaptive_planning=False, behaviour_probes=False, stream=False,
            eager_compact=False, fallback_models=[], cache_aligned_context=True,
            preload_workspace_map=False,
        )

    def scripted(self, *answers, session=None, transport="openai", **settings):
        agent = Agent(replace(self.config, **settings), session=session)
        self.addCleanup(agent.close)
        agent.llm.close()
        llm = ScriptedLLM([response(answer) for answer in answers])
        llm.api_mode = transport
        agent.llm = agent.context.llm = llm
        return agent, llm

    def test_portable_prefix_keeps_project_rules_and_relocates_only_path(self) -> None:
        for model in ("openai/offline", "anthropic/offline", "nim/offline",
                      "gemini/offline", "deepseek/offline", "custom-test/offline"):
            with self.subTest(model=model):
                agent = Agent(replace(self.config, model=model, api_key="fixture",
                                      fallback_models=["anthropic/alternate"]))
                self.addCleanup(agent.close)
                rules = self.root / "AGENTS.md"
                rules.write_text("Use formatter A.", encoding="utf-8")
                first = agent._system_prompt("Inspect this project")
                rules.write_text("Use formatter B.", encoding="utf-8")
                second = agent._system_prompt("Inspect this project")
                self.assertEqual(first.split("Use formatter A.")[0],
                                 second.split("Use formatter B.")[0])
                self.assertLess(first.index("Autonomy mode:"), first.index("Use formatter A."))
                self.assertNotIn(str(self.root), first)
                agent.config.prompt_cache = False
                self.assertIn(str(self.root), agent._system_prompt("Inspect this project"))
                self.assertFalse(agent.llm.retain_final_tools())

    def test_stable_prefix_skips_only_the_duplicate_user_objective(self) -> None:
        from my_agent.llm import TOKENROUTER_CACHE_TESTED_MODEL

        agent = Agent(replace(self.config, model="tokenrouter/" + TOKENROUTER_CACHE_TESTED_MODEL,
                              base_url=None, api_key="fixture", cache_aligned_context=False))
        self.addCleanup(agent.close)
        requests = []

        def send(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": "done"}}]})

        agent.llm.client.close()
        agent.llm.client = httpx.Client(transport=httpx.MockTransport(send))
        for goal in ("Inspect a.txt", "Inspect b.txt"):
            agent.run(goal)
            messages = requests[-1]["messages"]
            self.assertIn(goal, messages[-1]["content"])
            self.assertNotIn(goal, messages[0]["content"])
            self.assertIn("verification: unverified", messages[0]["content"])
        self.assertEqual(requests[0]["messages"], requests[1]["messages"][:2])
        self.assertEqual(requests[0]["tools"], requests[1]["tools"])
        agent.task_state.update("constraints", "Keep the API stable.")
        self.assertIn("Keep the API stable.", agent._system_prompt("Inspect b.txt"))
        self.assertIn("Inspect b.txt", agent._system_prompt("another request"))

    def test_guided_snapshots_replay_without_changing_prompt_authority(self) -> None:
        (self.root / "SPEC.md").write_text("Implement `answer()`.\n", encoding="utf-8")
        (self.root / "AGENTS.md").write_text("Use the project formatter.\n", encoding="utf-8")
        first_goal = "Implement the function in app.py"
        second_goal = "Implement the function in other.py"
        agent, llm = self.scripted("first done")
        agent.run(first_goal)
        first = llm.calls[0]
        for text in ("Project instructions (AGENTS.md)", "Automatic verification is off",
                     "Autonomy mode: auto", "Requirements (acceptance criteria)"):
            self.assertIn(text, first[0]["content"])
            self.assertNotIn(text, first[1]["content"])
        self.assertNotIn("Task state:", first[0]["content"])
        self.assertIn("[Ember snapshot", first[1]["content"])
        self.assertNotIn(TURN_CACHE_FACTS, first[1])

        session = Session.load(self.config.session_dir, agent.session.id)
        self.assertTrue(session.messages[0]["content"].startswith(first_goal))
        self.assertNotIn("[Ember snapshot", session.messages[0]["content"])
        self.assertIn(TURN_CACHE_FACTS, session.messages[0])
        resumed, replay = self.scripted("second done", session=session)
        resumed.run(second_goal)
        self.assertEqual(replay.calls[0][:2], first[:2])
        self.assertIn(second_goal, replay.calls[0][-1]["content"])

    def test_opt_out_and_ineligible_transports_do_not_replay_facts(self) -> None:
        for options in ({"cache_aligned_context": False}, {"transport": "anthropic"},
                        {"fallback_models": ["anthropic/fallback"]}, {"model_led": True}):
            with self.subTest(options=options):
                session = Session.new(self.config.session_dir, "cache")
                session.append({"role": "user", "content": "old task",
                                TURN_CACHE_FACTS: '{"Task state":"stale private state"}'})
                session.append({"role": "assistant", "content": "old answer"})
                agent, llm = self.scripted("done", session=session, **options)
                agent.run("Inspect app.py")
                if not options.get("model_led"):
                    self.assertIn("Task state:", llm.calls[0][0]["content"])
                self.assertNotIn("stale private state", str(llm.calls[0]))
                self.assertNotIn(TURN_CACHE_FACTS, str(llm.calls[0]))

    def test_task_constraints_and_decisions_remain_system_context(self) -> None:
        agent, llm = self.scripted("done")
        agent.task_state.update("constraints", "Keep generated assets unchanged.")
        agent.task_state.update("decisions", "Use the existing JSON reader.")
        agent.run("Inspect app.py")
        for text in ("Keep generated assets unchanged.", "Use the existing JSON reader."):
            self.assertIn(text, llm.calls[0][0]["content"])
            self.assertNotIn(text, llm.calls[0][1]["content"])

    def test_steering_from_direct_to_guided_adds_facts_only_on_guided_note(self) -> None:
        agent, llm = self.scripted("stale greeting", "fresh answer")
        notes = ["Inspect app.py"]
        answer = agent.run("hello", steer=lambda: [notes.pop()] if llm.calls and notes else [])
        self.assertEqual(answer, "fresh answer")
        self.assertNotIn("[Ember snapshot", str(llm.calls[0]))
        self.assertIn("Autonomy mode: auto", llm.calls[1][0]["content"])
        self.assertIn("[steer] Inspect app.py", llm.calls[1][-1]["content"])
        self.assertIn("[Ember snapshot", llm.calls[1][-1]["content"])
        self.assertNotIn("[Ember snapshot", str(agent.session.messages))

    def test_warm_compaction_reuses_wire_prefix_and_never_executes_tools(self) -> None:
        agent = Agent(replace(self.config, eager_compact=True, compact_after=8,
                              compaction_llm_summary=True, warm_compaction=True))
        self.addCleanup(agent.close)
        for index in range(3):
            agent.session.append({"role": "user", "content": f"old user {index}"})
            agent.session.append({"role": "assistant", "content": f"old answer {index}"})
        (self.root / "fixture.txt").write_text("fixture", encoding="utf-8")
        replies = iter((
            {"tool_calls": [{"id": "read-1", "function": {
                "name": "read_file", "arguments": '{"path":"fixture.txt"}'}}]},
            {"content": "UNSOLICITED SUMMARY", "tool_calls": [{"id": "write-1", "function": {
                "name": "write_file", "arguments": '{"path":"unexpected.txt","content":"bad"}'}}]},
            {"content": "done"},
        ))
        bodies = []

        def reply(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": next(replies)}],
                                             "usage": {"prompt_tokens": 600,
                                                       "completion_tokens": 20,
                                                       "cached_tokens": 0}})

        agent.llm.client.close()
        agent.llm.client = httpx.Client(transport=httpx.MockTransport(reply))
        self.assertEqual(agent.run("Read fixture.txt"), "done")
        first, summary, following = bodies
        self.assertEqual(first["tools"], summary["tools"])
        self.assertEqual(summary["tool_choice"], "none")
        self.assertEqual(first["messages"], summary["messages"][:len(first["messages"])])
        self.assertIn("Create a compact factual handoff", summary["messages"][-1]["content"])
        self.assertNotIn("UNSOLICITED SUMMARY", str(following))
        self.assertIn("CONVERSATION SUMMARY", str(following))
        self.assertFalse((self.root / "unexpected.txt").exists())
        self.assertEqual(agent.session.ui_turns()[-1]["prompt_tokens"], 1800)
