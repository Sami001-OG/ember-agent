"""Dynamic budget limits, graceful stops, and session retention."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.session import Session
from my_agent.usage_ledger import record_turn
from tests.test_deterministic import ScriptedLLM, call, response


class LimitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def config(self, **overrides) -> Config:
        values = dict(
            workdir=self.root, session_dir=self.root / ".sessions",
            context_dump_dir=self.root / ".dumps",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            autonomy_mode="auto", max_steps=6, auto_verify=False,
            checkpoints=False, tracing=False, calibrate_effort=False,
            adaptive_planning=False, behaviour_probes=False,
            eager_compact=False, fallback_models=[],
        )
        values.update(overrides)
        return Config(**values)

    def agent(self, responses, **overrides):
        cfg = self.config(**overrides)
        agent = Agent(cfg, session=Session.new(cfg.session_dir, "limit"))
        self.addCleanup(agent.close)
        scripted = ScriptedLLM(responses)
        agent.llm = agent.context.llm = scripted
        return agent, scripted

    def test_turn_token_limit_stops_before_tool_execution(self) -> None:
        agent, scripted = self.agent([
            response(calls=[call("calculator", expression="1+1")],
                     usage={"prompt_tokens": 10, "completion_tokens": 10}),
        ], max_turn_tokens=5)
        final = agent.run("compute")
        self.assertEqual(agent.outcome, "limit_reached")
        self.assertIn("STOPPED AT LIMIT", final)
        self.assertIn("turn tokens", final)
        self.assertEqual(len(scripted.calls), 1)
        tool = next(m for m in agent.session.messages if m.get("role") == "tool")
        self.assertIn("Not executed", tool["content"])
        receipt = agent.session.ui_turns()[-1]
        self.assertEqual(receipt["limit"]["name"], "turn tokens")

    def test_turn_cost_limit_returns_feasible_answer(self) -> None:
        agent, _ = self.agent([
            response("partial answer", usage={"prompt_tokens": 10,
                                             "completion_tokens": 10}),
        ], max_turn_cost=0.5)
        with mock.patch("my_agent.graph.cost_breakdown",
                        return_value={"total": 1.0, "source": "estimated",
                                      "known": True, "reported": 0.0,
                                      "estimated": 1.0}):
            final = agent.run("answer")
        self.assertEqual(agent.outcome, "limit_reached")
        self.assertIn("turn cost", final)
        self.assertIn("partial answer", final)

    def test_session_cost_limit_stops_before_first_model_call(self) -> None:
        agent, scripted = self.agent([response("should not run")],
                                     max_session_cost=0.5)
        agent.session.record_ui_turn({"id": "old", "cost": 1.0})
        final = agent.run("answer")
        self.assertEqual(agent.outcome, "limit_reached")
        self.assertIn("session cost", final)
        self.assertEqual(len(scripted.calls), 0)

    def test_session_cost_survives_receipt_rollover_without_double_counting(self) -> None:
        agent, scripted = self.agent([response("should not run")], max_session_cost=0.25)
        with mock.patch.dict(os.environ, {"AGENT_STATE_DIR": str(self.root)}):
            for index in range(26):
                turn_id = str(index)
                record_turn(agent.config, agent.session.id, "fixture",
                            {"provider_cost_usd": 0.01}, 1, turn_id=turn_id)
                agent.session.record_ui_turn({"id": turn_id, "cost": 0.01})
            self.assertEqual(len(agent.session.ui_turns()), 24)
            final = agent.run("answer")
        self.assertIn("session cost", final)
        self.assertIn("$0.260000", final)
        self.assertEqual(len(scripted.calls), 0)

    def test_strict_cost_policy_stops_before_actions_on_an_unpriced_route(self) -> None:
        agent, scripted = self.agent([
            response(calls=[call("write_file", path="unexpected.txt", content="bad")]),
        ], max_turn_cost=0.01, model="nym/unpriced")
        final = agent.run("Write unexpected.txt")
        self.assertIn("cost visibility", final)
        self.assertEqual(agent.outcome, "limit_reached")
        self.assertFalse((self.root / "unexpected.txt").exists())
        self.assertEqual(len(scripted.calls), 1)

    def test_context_stop_leaves_full_history_intact_and_never_requests_a_summary(self) -> None:
        agent, scripted = self.agent([], context_overflow="stop", context_window=2200,
                                     context_reserve=1000, compaction_llm_summary=True,
                                     warm_compaction=True)
        old = [{"role": "user", "content": "old prompt " + str(index) * 900}
               for index in range(10)]
        for message in old:
            agent.session.append(message)
        final = agent.run("Inspect app.py")
        self.assertEqual(agent.outcome, "limit_reached")
        self.assertIn("context window", final)
        self.assertFalse(scripted.calls)
        self.assertEqual(Session.load(agent.config.session_dir, agent.session.id).messages[:10],
                         old)

    def test_provider_overflow_stops_before_retry_or_model_fallback(self) -> None:
        agent, scripted = self.agent([], context_overflow="stop",
                                     fallback_models=["openai/unused"], auto_compact=False)
        with mock.patch.object(scripted, "ask", side_effect=RuntimeError("context length exceeded")
                               ) as ask, mock.patch("my_agent.graph.LLM") as fallback:
            final = agent.run("Inspect app.py")
        self.assertIn("provider rejected input", final)
        self.assertEqual(agent.outcome, "limit_reached")
        ask.assert_called_once()
        fallback.assert_not_called()

    def test_tool_call_limit_marks_extra_calls_not_executed(self) -> None:
        agent, _ = self.agent([
            response(calls=[call("calculator", expression="1+1"),
                            call("calculator", expression="2+2")]),
        ], max_tool_calls=1)
        final = agent.run("compute twice")
        self.assertEqual(agent.outcome, "limit_reached")
        self.assertIn("tool calls", final)
        tools = [m for m in agent.session.messages if m.get("role") == "tool"]
        self.assertEqual(len(tools), 2)
        self.assertNotIn("Not executed", tools[0]["content"])
        self.assertIn("Not executed", tools[-1]["content"])

    def test_per_step_tool_call_limit_marks_extra_calls(self) -> None:
        agent, _ = self.agent([
            response(calls=[call("calculator", expression="1+1"),
                            call("calculator", expression="2+2")]),
        ], max_tool_calls_per_step=1)
        final = agent.run("compute twice")
        self.assertEqual(agent.outcome, "limit_reached")
        self.assertIn("tool calls per step", final)
        tools = [m for m in agent.session.messages if m.get("role") == "tool"]
        self.assertNotIn("Not executed", tools[0]["content"])
        self.assertIn("Not executed", tools[-1]["content"])

    def test_step_limit_returns_partial_progress(self) -> None:
        agent, _ = self.agent([
            response(calls=[call("calculator", expression="1+1")]),
        ], max_steps=1)
        final = agent.run("keep going")
        self.assertEqual(agent.outcome, "limit_reached")
        self.assertIn("max steps", final.lower())
        self.assertIn("Next:", final)

    def test_output_limit_keeps_partial_text(self) -> None:
        agent, _ = self.agent([
            response("cut off one", finish="length"),
            response("cut off two", finish="length"),
            response("cut off three", finish="length"),
        ])
        final = agent.run("write a long answer")
        self.assertEqual(agent.outcome, "incomplete")
        self.assertIn("STOPPED AT LIMIT", final)
        self.assertIn("cut off three", final)


class SessionRetentionTests(unittest.TestCase):
    def test_prune_removes_sidecars_and_keeps_newest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sessions = []
            for index in range(3):
                session = Session.new(root, f"session {index}")
                session.append({"role": "user", "content": f"message {index}"})
                session.record_ui_turn({"id": f"t{index}"})
                (root / f"{session.id}.trace.jsonl").write_text("{}\n",
                                                               encoding="utf-8")
                sessions.append(session)
                time.sleep(0.01)
            report = Session.prune(root, max_count=1)
            self.assertEqual(report["removed"], 2)
            self.assertEqual(report["kept"], 1)
            remaining = Session.list(root)
            self.assertEqual(len(remaining), 1)
            self.assertEqual(remaining[0]["id"], sessions[-1].id)
            for old in sessions[:-1]:
                self.assertFalse((root / f"{old.id}.json").exists())
                self.assertFalse((root / f"{old.id}.jsonl").exists())
                self.assertFalse((root / f"{old.id}.trace.jsonl").exists())
                self.assertFalse((root / f"{old.id}.ui.json").exists())

    def test_prune_rejects_negative_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                Session.prune(Path(tmp), days=-1)
            with self.assertRaises(ValueError):
                Session.prune(Path(tmp), max_count=-1)

    def test_entrypoint_retention_helper(self) -> None:
        from my_agent.main import _apply_retention

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index in range(2):
                session = Session.new(root, f"retained {index}")
                session.append({"role": "user", "content": f"message {index}"})
            cfg = Config(workdir=root, session_dir=root, session_max_count=1)
            _apply_retention(cfg)
            self.assertEqual(len(Session.list(root)), 1)

    def test_prune_days_uses_age(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = Session.new(root, "old")
            session.append({"role": "user", "content": "old"})
            old = time.time() - 3 * 86400
            for path in (root / f"{session.id}.json", root / f"{session.id}.jsonl"):
                if path.exists():
                    os.utime(path, (old, old))
            report = Session.prune(root, days=1)
            self.assertEqual(report["removed"], 1)
            self.assertEqual(Session.list(root), [])


class LimitConfigTests(unittest.TestCase):
    def test_negative_budgets_are_rejected(self) -> None:
        for key in ("max_turn_tokens", "max_turn_cost", "max_session_cost",
                    "max_tool_calls", "max_tool_calls_per_step",
                    "session_retention_days", "session_max_count"):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    Config(**{key: -1})


if __name__ == "__main__":
    unittest.main()
