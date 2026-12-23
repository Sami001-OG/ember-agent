"""P4: missing/partial usage must keep unknown cost and strict limits."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.session import Session
from my_agent.usage_ledger import (
    ledger_path, load_entries, record_turn, session_spend, summarize)
from tests.test_deterministic import ScriptedLLM, call, response


class PartialUsageLimitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.state = self.root / "state"
        self.env = mock.patch.dict(
            os.environ, {"AGENT_STATE_DIR": str(self.state)})
        self.env.start()
        self.addCleanup(self.env.stop)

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
        agent = Agent(cfg, session=Session.new(cfg.session_dir, "partial"))
        self.addCleanup(agent.close)
        scripted = ScriptedLLM(responses)
        agent.llm = agent.context.llm = scripted
        return agent, scripted, cfg

    def ledger_rows(self, cfg):
        path = ledger_path(cfg)
        return load_entries(path) if path.exists() else []

    def test_partial_usage_is_unknown_cost_and_stops_strict_policy(self) -> None:
        agent, scripted, cfg = self.agent(
            [response("ok", usage={"prompt_tokens": 1000})],
            model="openai/gpt-4.1", unknown_cost_policy="stop",
            max_turn_cost=0.01)
        final = agent.run("say ok")
        self.assertEqual(agent.outcome, "limit_reached")
        self.assertIn("STOPPED AT LIMIT", final)
        self.assertIn("cost visibility", final)
        self.assertEqual(len(scripted.calls), 1)
        receipt = agent.session.ui_turns()[-1]
        self.assertIsNone(receipt["cost"])
        self.assertEqual(receipt["cost_source"], "unknown")
        self.assertEqual(receipt["tokens"], 1000)
        self.assertEqual(receipt["limit"]["name"], "cost visibility")
        self.assertEqual(agent.total_usage, {"prompt_tokens": 1000})
        rows = self.ledger_rows(cfg)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["prompt_tokens"], 1000)
        self.assertIsNone(row["completion_tokens"])
        self.assertFalse(row["usage_complete"])
        self.assertIsNone(row["cost"])
        self.assertEqual(row["cost_source"], "unknown")
        self.assertAlmostEqual(row["estimated_cost"], 0.002)
        report = summarize(cfg)
        self.assertEqual(report["totals"]["unknown_cost_turns"], 1)
        self.assertEqual(report["totals"]["unknown_token_turns"], 1)
        self.assertAlmostEqual(report["totals"]["estimated_cost"], 0.002)
        spend, complete = session_spend(
            cfg, agent.session.id, agent.session.ui_turns())
        self.assertAlmostEqual(spend, 0.002)
        self.assertFalse(complete)

    def test_partial_usage_strict_stop_prevents_tool_execution(self) -> None:
        agent, scripted, cfg = self.agent(
            [response(calls=[call("write_file", path="blocked.txt",
                                  content="must not run")],
                      usage={"prompt_tokens": 1000}),
             response("should not be requested")],
            model="openai/gpt-4.1", unknown_cost_policy="stop",
            max_turn_cost=0.01)
        final = agent.run("write blocked.txt")
        self.assertEqual(agent.outcome, "limit_reached")
        self.assertIn("cost visibility", final)
        self.assertEqual(len(scripted.calls), 1)
        self.assertFalse((self.root / "blocked.txt").exists())
        tool = next(m for m in agent.session.messages if m.get("role") == "tool")
        self.assertIn("Not executed", tool["content"])
        self.assertIsNone(agent.session.ui_turns()[-1]["cost"])

    def test_partial_usage_strict_stop_prevents_continuation_request(self) -> None:
        agent, scripted, _ = self.agent(
            [response("cut off segment", usage={"prompt_tokens": 1000},
                      finish="length"),
             response("must not continue")],
            model="openai/gpt-4.1", unknown_cost_policy="stop",
            max_turn_cost=0.01, max_answer_segments=3)
        final = agent.run("write a long answer")
        self.assertEqual(agent.outcome, "limit_reached")
        self.assertIn("cost visibility", final)
        self.assertEqual(len(scripted.calls), 1)
        self.assertEqual(scripted.calls[0][-1]["role"], "user")

    def test_authoritative_provider_cost_survives_partial_tokens(self) -> None:
        agent, _, cfg = self.agent(
            [response("ok", usage={"prompt_tokens": 1000,
                                   "provider_cost_usd": 0.003})],
            model="openai/gpt-4.1", unknown_cost_policy="stop",
            max_turn_cost=0.01)
        final = agent.run("say ok")
        self.assertEqual(final, "ok")
        self.assertEqual(agent.outcome, "complete")
        receipt = agent.session.ui_turns()[-1]
        self.assertAlmostEqual(receipt["cost"], 0.003)
        self.assertEqual(receipt["cost_source"], "reported")
        row = self.ledger_rows(cfg)[-1]
        self.assertAlmostEqual(row["cost"], 0.003)
        self.assertEqual(row["cost_source"], "reported")
        self.assertAlmostEqual(row["reported_cost"], 0.003)
        self.assertIsNone(row["completion_tokens"])
        self.assertFalse(row["usage_complete"])

        capped, _, _ = self.agent(
            [response("ok", usage={"prompt_tokens": 1000,
                                   "provider_cost_usd": 0.02}),
             response("must not be requested")],
            model="openai/gpt-4.1", unknown_cost_policy="stop",
            max_turn_cost=0.01)
        final = capped.run("say ok")
        self.assertEqual(capped.outcome, "limit_reached")
        self.assertIn("turn cost", final)

    def test_interrupted_usage_keeps_lower_bound_but_cost_is_unknown(self) -> None:
        agent, scripted, cfg = self.agent(
            [response(calls=[call("write_file", path="blocked.txt",
                                  content="bad")],
                      usage={"prompt_tokens": 10, "completion_tokens": 5})],
            model="openai/gpt-4.1", unknown_cost_policy="stop",
            max_turn_cost=0.01)
        scripted.last_interrupted_usage = [{"prompt_tokens": 7}]
        final = agent.run("write blocked.txt")
        self.assertEqual(agent.outcome, "limit_reached")
        self.assertIn("cost visibility", final)
        self.assertEqual(len(scripted.calls), 1)
        self.assertFalse((self.root / "blocked.txt").exists())
        receipt = agent.session.ui_turns()[-1]
        self.assertEqual(receipt["tokens"], 22)
        self.assertIsNone(receipt["cost"])
        self.assertEqual(agent.total_usage["prompt_tokens"], 17)
        self.assertEqual(agent.total_usage["completion_tokens"], 5)
        row = self.ledger_rows(cfg)[-1]
        self.assertEqual(row["prompt_tokens"], 17)
        self.assertEqual(row["completion_tokens"], 5)
        self.assertIsNone(row["cost"])
        self.assertFalse(row["usage_complete"])
        self.assertAlmostEqual(row["estimated_cost"], (17 * 2 + 5 * 8) / 1_000_000)

    def test_valid_zero_measurements_stay_known(self) -> None:
        for usage, model, expected_cost in (
            ({"prompt_tokens": 1000, "completion_tokens": 0},
             "openai/gpt-4.1", 0.002),
            ({"prompt_tokens": 0, "completion_tokens": 0},
             "openai/gpt-4.1", 0.0),
            ({"prompt_tokens": 1000, "completion_tokens": 100},
             "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free", 0.0),
        ):
            with self.subTest(usage=usage, model=model):
                agent, _, cfg = self.agent(
                    [response("ok", usage=usage)],
                    model=model, unknown_cost_policy="stop",
                    max_turn_cost=0.01)
                self.assertEqual(agent.run("say ok"), "ok")
                self.assertEqual(agent.outcome, "complete")
                receipt = agent.session.ui_turns()[-1]
                self.assertIsNotNone(receipt["cost"])
                self.assertAlmostEqual(receipt["cost"], expected_cost)
                row = self.ledger_rows(cfg)[-1]
                self.assertTrue(row["usage_complete"])
                self.assertEqual(row["prompt_tokens"], usage["prompt_tokens"])
                self.assertEqual(row["completion_tokens"],
                                 usage["completion_tokens"])
                self.assertIsNotNone(row["cost"])
                self.assertAlmostEqual(row["cost"], expected_cost)

    def test_known_lower_bound_enforces_turn_cap_with_continue_policy(self) -> None:
        agent, scripted, cfg = self.agent(
            [response(calls=[call("write_file", path="blocked.txt",
                                  content="bad")],
                      usage={"prompt_tokens": 10000}),
             response("must not be requested")],
            model="openai/gpt-4.1", unknown_cost_policy="continue",
            max_turn_cost=0.01)
        final = agent.run("write blocked.txt")
        self.assertEqual(agent.outcome, "limit_reached")
        self.assertIn("turn cost", final)
        self.assertEqual(len(scripted.calls), 1)
        self.assertFalse((self.root / "blocked.txt").exists())
        receipt = agent.session.ui_turns()[-1]
        self.assertIsNone(receipt["cost"])
        self.assertEqual(receipt["limit"]["name"], "turn cost")
        row = self.ledger_rows(cfg)[-1]
        self.assertIsNone(row["cost"])
        self.assertAlmostEqual(row["estimated_cost"], 0.02)

    def test_ledger_roundtrip_keeps_missing_and_authoritative_cost(self) -> None:
        cfg = self.config()
        record_turn(cfg, "partial", "openai/gpt-4o",
                    {"prompt_tokens": 1000}, 1)
        rows = self.ledger_rows(cfg)
        row = rows[-1]
        self.assertEqual(row["prompt_tokens"], 1000)
        self.assertIsNone(row["completion_tokens"])
        self.assertIsNone(row["cost"])
        self.assertEqual(row["cost_source"], "unknown")
        self.assertFalse(row["usage_complete"])
        self.assertAlmostEqual(row["estimated_cost"], 0.0025)
        spend, complete = session_spend(cfg, "partial", [])
        self.assertAlmostEqual(spend, 0.0025)
        self.assertFalse(complete)
        report = summarize(cfg)
        self.assertEqual(report["totals"]["unknown_cost_turns"], 1)
        self.assertEqual(report["totals"]["unknown_token_turns"], 1)
        self.assertAlmostEqual(report["totals"]["estimated_cost"], 0.0025)

        record_turn(cfg, "reported", "openai/gpt-4.1",
                    {"provider_cost_usd": 0.25}, 1)
        row = self.ledger_rows(cfg)[-1]
        self.assertIsNone(row["prompt_tokens"])
        self.assertIsNone(row["completion_tokens"])
        self.assertFalse(row["usage_complete"])
        self.assertAlmostEqual(row["cost"], 0.25)
        self.assertEqual(row["cost_source"], "reported")
        spend, complete = session_spend(cfg, "reported", [])
        self.assertAlmostEqual(spend, 0.25)
        self.assertTrue(complete)

        record_turn(cfg, "zero", "openai/gpt-4o",
                    {"prompt_tokens": 10, "completion_tokens": 0}, 1)
        row = self.ledger_rows(cfg)[-1]
        self.assertEqual(row["completion_tokens"], 0)
        self.assertTrue(row["usage_complete"])
        self.assertIsNotNone(row["cost"])
        spend, complete = session_spend(cfg, "zero", [])
        self.assertAlmostEqual(spend, row["cost"])
        self.assertTrue(complete)

        # A reloaded receipt without a numeric cost is unknown even when its
        # token count is zero and outcome is nominal.
        spend, complete = session_spend(cfg, "unknown-receipt", [{
            "id": "missing-cost", "cost": None, "tokens": 0,
            "outcome": "complete"}])
        self.assertEqual(spend, 0.0)
        self.assertFalse(complete)

    def test_manual_compaction_records_integer_measured_tokens(self) -> None:
        agent, scripted, cfg = self.agent(
            [response("Short compact summary.",
                      usage={"prompt_tokens": 123,
                             "completion_tokens": 45})],
            model="openai/gpt-4.1", compaction_llm_summary=True)
        for index in range(10):
            agent.session.append({
                "role": "user" if index % 2 == 0 else "assistant",
                "content": f"message {index}",
            })
        self.assertIn("Compacted", agent.compact_now())
        self.assertEqual(len(scripted.calls), 1)
        rows = self.ledger_rows(cfg)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["prompt_tokens"], 123)
        self.assertEqual(row["completion_tokens"], 45)
        self.assertTrue(row["usage_complete"])
        self.assertIsNotNone(row["cost"])
        self.assertAlmostEqual(row["cost"], (123 * 2 + 45 * 8) / 1_000_000)
        self.assertEqual(row["note"], "manual compaction")

    def test_session_reload_blocks_strict_policy_after_partial_turn(self) -> None:
        agent, _, cfg = self.agent(
            [response("ok", usage={"prompt_tokens": 1000})],
            model="openai/gpt-4.1", unknown_cost_policy="continue",
            max_session_cost=0.01)
        self.assertEqual(agent.run("first"), "ok")
        self.assertEqual(agent.outcome, "complete")
        self.assertIsNone(self.ledger_rows(cfg)[-1]["cost"])
        session_id = agent.session.id
        agent.close()

        cfg2 = self.config(
            model="openai/gpt-4.1", unknown_cost_policy="stop",
            max_session_cost=0.01)
        reloaded = Agent(cfg2, session=Session.load(cfg2.session_dir, session_id))
        self.addCleanup(reloaded.close)
        scripted = ScriptedLLM([response("must not run")])
        reloaded.llm = reloaded.context.llm = scripted
        final = reloaded.run("second")
        self.assertEqual(reloaded.outcome, "limit_reached")
        self.assertIn("cost visibility", final)
        self.assertEqual(len(scripted.calls), 0)

    def test_reloaded_known_zero_cost_does_not_trigger_strict_policy(self) -> None:
        agent, _, cfg = self.agent(
            [response("ok", usage={"prompt_tokens": 1000,
                                   "completion_tokens": 100})],
            model="openrouter/openai/gpt-4o", unknown_cost_policy="stop",
            max_session_cost=0.01)
        # Provider-reported zero is a valid known cost, not missing pricing.
        agent.llm = agent.context.llm = ScriptedLLM([
            response("ok", usage={"prompt_tokens": 1000,
                                  "completion_tokens": 100,
                                  "provider_cost_usd": 0.0})])
        self.assertEqual(agent.run("first"), "ok")
        self.assertEqual(agent.outcome, "complete")
        row = self.ledger_rows(cfg)[-1]
        self.assertEqual(row["cost"], 0.0)
        self.assertTrue(row["usage_complete"])
        session_id = agent.session.id
        agent.close()

        cfg2 = self.config(
            model="openrouter/openai/gpt-4o", unknown_cost_policy="stop",
            max_session_cost=0.01)
        reloaded = Agent(cfg2, session=Session.load(cfg2.session_dir, session_id))
        self.addCleanup(reloaded.close)
        scripted = ScriptedLLM([response("second", usage={
            "prompt_tokens": 1000, "completion_tokens": 100,
            "provider_cost_usd": 0.0})])
        reloaded.llm = reloaded.context.llm = scripted
        self.assertEqual(reloaded.run("second"), "second")
        self.assertEqual(reloaded.outcome, "complete")
        self.assertEqual(len(scripted.calls), 1)


if __name__ == "__main__":
    unittest.main()
