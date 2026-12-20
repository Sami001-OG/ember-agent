"""Route-aware adaptive effort calibration integration tests (offline)."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from my_agent import calibration
from my_agent.config import Config
from my_agent.graph import Agent, _calibration_route
from my_agent.llm import ChatResponse, ToolCall
from my_agent.pricing import cost_breakdown
from my_agent.session import Session
from my_agent.tools.intelligence import register_all

MEDIUM_GOAL = (
    "implement a clear workflow description that explains how each component "
    "should be organized and kept easy to review by future maintainers and "
    "readers across the project"
)
HIGH_GOAL = "implement the parser and refactor callers and fix tests"


def _python_command(name: str) -> str:
    executable = (f'"{sys.executable}"' if os.name == "nt"
                  else shlex.quote(sys.executable))
    script = str(name)
    if os.name == "nt":
        script = f'"{script}"'
    else:
        script = shlex.quote(script)
    return f"{executable} {script}"


class FakeLLM:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def ask(self, messages, tools=None, on_delta=None) -> ChatResponse:
        self.calls.append(messages or [])
        if not self.responses:
            return ChatResponse("exhausted", [], {})
        return self.responses.pop(0)


class EffortRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        register_all()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self, **overrides: object) -> Config:
        values: dict[str, object] = {
            "workdir": self.root,
            "session_dir": self.root / ".sessions",
            "memory_file": self.root / "memory.json",
            "goals_file": self.root / "goals.json",
            "permissions_file": self.root / "permissions.json",
            "autonomy_mode": "auto",
            "auto_verify": False,
            "auto_compact": False,
            "preload_workspace_map": False,
            "verify_command": "",
            "toolsets": {"core"},
        }
        values.update(overrides)
        return Config(**values)  # type: ignore[arg-type]

    def agent(self, cfg: Config, responses: list[ChatResponse]) -> tuple[Agent, FakeLLM]:
        agent = Agent(cfg, session=Session.new(cfg.session_dir, "routing"))
        llm = FakeLLM(responses)
        agent.llm = llm
        return agent, llm

    def script(self, name: str, body: str) -> str:
        (self.root / name).write_text(body, encoding="utf-8")
        return _python_command(name)

    def seed_low_and_medium(self, cfg: Config) -> tuple[Path, str, str]:
        route = _calibration_route(cfg)
        scope = calibration.scope(MEDIUM_GOAL.strip())
        path = calibration.store_path(cfg)
        for _ in range(5):
            calibration.record(path, scope, "low", True, 100, 0.001,
                               route=route, verified=True,
                               cost_source="estimated")
            calibration.record(path, scope, "medium", True, 200, 0.002,
                               route=route, verified=True,
                               cost_source="estimated")
        supported = {"low", "medium", "high"}
        self.assertEqual(
            calibration.suggest_verified(path, scope, "medium", route=route,
                                         supported=supported),
            "low")
        return path, route, scope

    def test_route_is_deterministic_partitioned_and_secret_free(self) -> None:
        secret_url = (
            "https://user:super-secret-password@example.test:8443/v1"
            "?api_key=hidden-query#fragment"
        )
        cfg = self.config(
            model="openai/gpt-4o-mini", base_url=secret_url)
        cfg.api_key = "sk-secret-value"
        first = _calibration_route(cfg)
        second = _calibration_route(self.config(
            model="openai/gpt-4o-mini", base_url=secret_url))
        self.assertEqual(first, second)
        self.assertIn("https://example.test:8443/v1", first)
        for forbidden in ("super-secret", "hidden-query", "fragment",
                          "sk-secret-value", "api_key"):
            self.assertNotIn(forbidden, first)

        different_model = self.config(model="openai/gpt-4o")
        different_endpoint = self.config(
            model="openai/gpt-4o-mini",
            base_url="https://other.test/v1")
        other_root = self.root / "other-workspace"
        other_root.mkdir()
        different_workspace = self.config(
            model="openai/gpt-4o-mini", base_url=secret_url,
            workdir=other_root)
        model_led = self.config(
            model="openai/gpt-4o-mini", base_url=secret_url,
            model_led=True)
        different_agent = self.config(
            model="openai/gpt-4o-mini", base_url=secret_url,
            agent_name="reviewer")
        titled = self.config(
            model="openai/gpt-4o-mini", base_url=secret_url,
            ai_session_names=True)
        routes = {
            _calibration_route(different_model),
            _calibration_route(different_endpoint),
            _calibration_route(different_workspace),
            _calibration_route(model_led),
            _calibration_route(different_agent),
            _calibration_route(titled),
        }
        self.assertNotIn(first, routes)
        self.assertEqual(len(routes), 6)

        path = calibration.store_path(cfg)
        calibration.record(path, "code:small", "medium", True, 10, 0.001,
                           route=first, verified=True,
                           cost_source="estimated")
        raw = path.read_text(encoding="utf-8")
        self.assertNotIn(first, raw)
        self.assertNotIn(str(self.root), raw)
        self.assertIn(hashlib.sha256(first.encode("utf-8")).hexdigest(), raw)

    def test_selection_and_record_share_route_and_missing_usage_is_unverified(self) -> None:
        cfg = self.config(
            model="openai/gpt-4o-mini", reasoning_effort="adaptive")
        selected_routes: list[str] = []
        record_calls: list[dict[str, object]] = []
        real_suggest = calibration.suggest_verified
        real_record = calibration.record

        def spy_suggest(*args, **kwargs):
            selected_routes.append(kwargs["route"])
            return real_suggest(*args, **kwargs)

        def spy_record(*args, **kwargs):
            record_calls.append({"args": args, **kwargs})
            return real_record(*args, **kwargs)

        agent, _ = self.agent(cfg, [ChatResponse("answer", [], {})])
        with mock.patch.object(calibration, "suggest_verified", spy_suggest), \
                mock.patch.object(calibration, "record", spy_record):
            agent.run(MEDIUM_GOAL)

        route = _calibration_route(cfg)
        self.assertTrue(selected_routes)
        self.assertTrue(all(item == route for item in selected_routes))
        self.assertEqual(len(record_calls), 1)
        call = record_calls[0]
        self.assertEqual(call["route"], route)
        self.assertIs(call["verified"], False)
        self.assertIsNone(call["args"][5])
        self.assertEqual(call["cost_source"], "unknown")
        self.assertEqual(call["args"][2], "medium")
        self.assertIs(call["args"][3], True)

        data = calibration.load(calibration.store_path(cfg))
        slot = data[calibration.scope(MEDIUM_GOAL.strip())]["medium"]
        self.assertEqual(slot["runs"], 1)
        self.assertEqual(slot["successes"], 1)
        self.assertEqual(slot.get("verified_runs", 0), 0)
        self.assertEqual(slot["cost_unknown_runs"], 1)
        route_entry = slot["routes"][hashlib.sha256(route.encode()).hexdigest()]
        self.assertEqual(route_entry["verified_runs"], 0)
        self.assertEqual(route_entry["unverified_runs"], 1)
        self.assertEqual(route_entry["unverified_successes"], 1)

    def test_verified_complete_records_route_evidence_and_cost_source(self) -> None:
        command = self.script("pass.py", "import sys\nsys.exit(0)\n")
        cfg = self.config(
            model="openai/gpt-4o-mini", reasoning_effort="adaptive",
            verify_command=command)
        agent, _ = self.agent(cfg, [
            ChatResponse("checking", [ToolCall("v", "verify", "{}")],
                         {"prompt_tokens": 120, "completion_tokens": 30}),
            ChatResponse("green", [],
                         {"prompt_tokens": 60, "completion_tokens": 15}),
        ])
        result = agent.run(MEDIUM_GOAL)
        self.assertEqual(result, "green")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(agent.last_verification, "passed")
        data = calibration.load(calibration.store_path(cfg))
        slot = data[calibration.scope(MEDIUM_GOAL.strip())]["medium"]
        self.assertEqual(slot["runs"], 1)
        self.assertEqual(slot["successes"], 1)
        self.assertEqual(slot["verified_runs"], 1)
        self.assertEqual(slot["verified_successes"], 1)
        self.assertEqual(slot["cost_unknown_runs"] if "cost_unknown_runs" in slot else 0, 0)
        self.assertGreater(slot["cost"], 0)
        route = _calibration_route(cfg)
        entry = slot["routes"][hashlib.sha256(route.encode()).hexdigest()]
        self.assertEqual(entry["verified_runs"], 1)
        self.assertEqual(entry["verified_successes"], 1)
        self.assertEqual(entry["cost_source"], "estimated")

    def test_failed_verification_records_verified_negative(self) -> None:
        command = self.script("fail.py", "import sys\nsys.exit(1)\n")
        cfg = self.config(
            model="openai/gpt-4o-mini", reasoning_effort="adaptive",
            verify_command=command, max_repair_attempts=1)
        agent, _ = self.agent(cfg, [
            ChatResponse("checking", [ToolCall("v", "verify", "{}")],
                         {"prompt_tokens": 110, "completion_tokens": 20}),
            ChatResponse("done", [],
                         {"prompt_tokens": 50, "completion_tokens": 10}),
        ])
        result = agent.run(HIGH_GOAL)
        self.assertIn("VERIFICATION FAILED", result)
        self.assertEqual(agent.outcome, "verification_failed")
        self.assertEqual(agent.last_verification, "failed")
        data = calibration.load(calibration.store_path(cfg))
        slot = data[calibration.scope(HIGH_GOAL.strip())]["high"]
        self.assertEqual(slot["runs"], 1)
        self.assertEqual(slot["successes"], 0)
        self.assertEqual(slot["verified_runs"], 1)
        self.assertEqual(slot["verified_successes"], 0)
        route = _calibration_route(cfg)
        entry = slot["routes"][hashlib.sha256(route.encode()).hexdigest()]
        self.assertEqual(entry["verified_runs"], 1)
        self.assertEqual(entry["verified_successes"], 0)

    def test_verify_failure_escalation_records_failed_original_cost(self) -> None:
        command = self.script(
            "check.py",
            "import pathlib, sys\n"
            "sys.exit(0 if pathlib.Path('ok.flag').exists() else 1)\n")
        cfg = self.config(
            model="openai/gpt-4o-mini", reasoning_effort="adaptive",
            verify_command=command)
        path, route, scope = self.seed_low_and_medium(cfg)
        initial = calibration.load(path)
        initial_low = initial[scope]["low"]
        initial_medium = initial[scope]["medium"]
        failed_cost = cost_breakdown(
            {"prompt_tokens": 120, "completion_tokens": 30},
            "openai/gpt-4o-mini")["total"]
        self.assertIsNotNone(failed_cost)
        agent, _ = self.agent(cfg, [
            ChatResponse("checking", [ToolCall("v1", "verify", "{}")],
                         {"prompt_tokens": 120, "completion_tokens": 30}),
            ChatResponse("repair", [ToolCall("w1", "write_file", json.dumps({
                "path": "ok.flag", "content": "ok\n"}))],
                {"prompt_tokens": 80, "completion_tokens": 20}),
            ChatResponse("recheck", [ToolCall("v2", "verify", "{}")],
                         {"prompt_tokens": 90, "completion_tokens": 10}),
            ChatResponse("green", [],
                         {"prompt_tokens": 60, "completion_tokens": 15}),
        ])
        result = agent.run(MEDIUM_GOAL)
        self.assertEqual(result, "green")
        self.assertEqual(cfg.reasoning_effort, "medium")
        self.assertEqual(agent.last_verification, "passed")

        data = calibration.load(path)
        low_slot = data[scope]["low"]
        medium_slot = data[scope]["medium"]
        # The failed low attempt is a verified negative for the original effort.
        self.assertEqual(low_slot["runs"], initial_low["runs"] + 1)
        self.assertEqual(low_slot["successes"], initial_low["successes"])
        self.assertEqual(low_slot["verified_runs"], initial_low["verified_runs"] + 1)
        self.assertEqual(low_slot["verified_successes"],
                         initial_low["verified_successes"])
        self.assertAlmostEqual(
            low_slot["cost"] - initial_low["cost"], failed_cost, places=8)
        # The successful higher-effort repair is not recorded as a final win.
        self.assertEqual(medium_slot["runs"], initial_medium["runs"])
        self.assertEqual(medium_slot["successes"], initial_medium["successes"])
        self.assertEqual(medium_slot["verified_successes"],
                         initial_medium["verified_successes"])
        low_route = low_slot["routes"][hashlib.sha256(route.encode()).hexdigest()]
        medium_route = medium_slot["routes"][hashlib.sha256(route.encode()).hexdigest()]
        self.assertEqual(low_route["verified_successes"],
                         initial_low["routes"][hashlib.sha256(route.encode()).hexdigest()]["verified_successes"])
        self.assertEqual(medium_route["verified_runs"],
                         initial_medium["routes"][hashlib.sha256(route.encode()).hexdigest()]["verified_runs"])
        self.assertEqual(medium_route["cost_source"], "estimated")
        # Learned low evidence no longer qualifies as a perfect downgrade.
        self.assertEqual(
            calibration.suggest_verified(
                path, scope, "medium", route=route,
                supported={"low", "medium", "high"}),
            "medium")

    def test_verify_failure_escalation_with_unknown_cost_still_blocks_downgrade(self) -> None:
        command = self.script(
            "check.py",
            "import pathlib, sys\n"
            "sys.exit(0 if pathlib.Path('ok.flag').exists() else 1)\n")
        cfg = self.config(
            model="nim/nvidia/nemotron-3.5-lightning-30b-a3b",
            reasoning_effort="adaptive", verify_command=command)
        path, route, scope = self.seed_low_and_medium(cfg)
        agent, _ = self.agent(cfg, [
            ChatResponse("checking", [ToolCall("v1", "verify", "{}")],
                         {"prompt_tokens": 120, "completion_tokens": 30}),
            ChatResponse("repair", [ToolCall("w1", "write_file", json.dumps({
                "path": "ok.flag", "content": "ok\n"}))],
                {"prompt_tokens": 80, "completion_tokens": 20}),
            ChatResponse("recheck", [ToolCall("v2", "verify", "{}")],
                         {"prompt_tokens": 90, "completion_tokens": 10}),
            ChatResponse("green", [],
                         {"prompt_tokens": 60, "completion_tokens": 15}),
        ])
        self.assertEqual(agent.run(MEDIUM_GOAL), "green")
        self.assertEqual(cfg.reasoning_effort, "medium")
        data = calibration.load(path)
        low_slot = data[scope]["low"]
        low_route = low_slot["routes"][hashlib.sha256(route.encode()).hexdigest()]
        self.assertEqual(low_slot["cost_unknown_runs"], 1)
        self.assertEqual(low_route["cost_unknown_runs"], 1)
        self.assertEqual(
            calibration.suggest_verified(
                path, scope, "medium", route=route,
                supported={"low", "medium", "high"}),
            "medium")

    def test_steering_prevents_verified_attribution_after_escalation(self) -> None:
        command = self.script(
            "check.py",
            "import pathlib, sys\n"
            "sys.exit(0 if pathlib.Path('ok.flag').exists() else 1)\n")
        cfg = self.config(
            model="openai/gpt-4o-mini", reasoning_effort="adaptive",
            verify_command=command)
        path, route, scope = self.seed_low_and_medium(cfg)
        initial = calibration.load(path)
        initial_low = initial[scope]["low"]
        initial_medium = initial[scope]["medium"]
        notes = ["also keep the summary concise"]
        agent, _ = self.agent(cfg, [
            ChatResponse("checking", [ToolCall("v1", "verify", "{}")],
                         {"prompt_tokens": 120, "completion_tokens": 30}),
            ChatResponse("repair", [ToolCall("w1", "write_file", json.dumps({
                "path": "ok.flag", "content": "ok\n"}))],
                {"prompt_tokens": 80, "completion_tokens": 20}),
            ChatResponse("recheck", [ToolCall("v2", "verify", "{}")],
                         {"prompt_tokens": 90, "completion_tokens": 10}),
            ChatResponse("green", [],
                         {"prompt_tokens": 60, "completion_tokens": 15}),
        ])
        self.assertEqual(agent.run(
            MEDIUM_GOAL, steer=lambda: notes.pop(0) if notes else []), "green")
        data = calibration.load(path)
        low_slot = data[scope]["low"]
        medium_slot = data[scope]["medium"]
        low_key = hashlib.sha256(route.encode()).hexdigest()
        self.assertEqual(low_slot["verified_runs"], initial_low["verified_runs"])
        self.assertEqual(low_slot["routes"][low_key]["verified_runs"],
                         initial_low["routes"][low_key]["verified_runs"])
        self.assertEqual(medium_slot["routes"][low_key]["verified_runs"],
                         initial_medium["routes"][low_key]["verified_runs"])
        self.assertEqual(medium_slot["routes"][low_key]["unverified_runs"], 1)
        self.assertEqual(medium_slot["runs"], initial_medium["runs"] + 1)

    def test_fallback_is_recorded_unverified_only(self) -> None:
        command = self.script("pass.py", "import sys\nsys.exit(0)\n")
        cfg = self.config(
            model="openai/gpt-4o-mini", reasoning_effort="adaptive",
            fallback_models=["openai/gpt-4o"], verify_command=command)
        path, route, scope = self.seed_low_and_medium(cfg)
        initial = calibration.load(path)
        initial_low = initial[scope]["low"]

        class FailingPrimary:
            def ask(self, *args, **kwargs):
                raise RuntimeError("primary unavailable")

        class FallbackClient:
            def __init__(self, config):
                self.config = config
                self.responses = [
                    ChatResponse("checking", [ToolCall("v", "verify", "{}")],
                                 {"prompt_tokens": 100, "completion_tokens": 20}),
                    ChatResponse("green", [],
                                 {"prompt_tokens": 40, "completion_tokens": 10}),
                ]

            def ask(self, messages, tools=None, on_delta=None):
                return self.responses.pop(0)

        agent = Agent(cfg, session=Session.new(cfg.session_dir, "fallback"))
        agent.llm = FailingPrimary()
        with mock.patch("my_agent.graph.LLM", FallbackClient):
            result = agent.run(MEDIUM_GOAL)
        self.assertEqual(result, "green")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(agent.last_verification, "passed")
        data = calibration.load(path)
        low_slot = data[scope]["low"]
        key = hashlib.sha256(route.encode()).hexdigest()
        self.assertEqual(low_slot["verified_runs"],
                         initial_low["verified_runs"])
        self.assertEqual(
            low_slot["routes"][key]["verified_runs"],
            initial_low["routes"][key]["verified_runs"])
        self.assertEqual(low_slot["routes"][key]["unverified_runs"], 1)
        self.assertEqual(low_slot["runs"], initial_low["runs"] + 1)
        self.assertEqual(low_slot["cost_unknown_runs"],
                         initial_low.get("cost_unknown_runs", 0) + 1)
        self.assertEqual(low_slot["cost"], initial_low["cost"])

    def test_calibrate_effort_false_skips_route_building_entirely(self) -> None:
        cfg = self.config(
            model="openai/gpt-4o-mini", reasoning_effort="adaptive",
            calibrate_effort=False)
        with mock.patch(
                "my_agent.graph._calibration_route",
                side_effect=AssertionError("route must not be built")):
            self.assertEqual(Agent.choose_effort(MEDIUM_GOAL, cfg), "medium")
            agent, _ = self.agent(cfg, [ChatResponse(
                "done", [], {"prompt_tokens": 10, "completion_tokens": 5})])
            self.assertEqual(agent.run(MEDIUM_GOAL), "done")
        self.assertEqual(calibration.load(calibration.store_path(cfg)), {})

    def test_invalid_or_out_of_range_usage_tokens_are_not_attributed(self) -> None:
        self.script("pass.py", "import sys\nsys.exit(0)\n")
        command = _python_command(str(self.root / "pass.py"))
        bad_usages = (
            {"prompt_tokens": 10.0, "completion_tokens": 5},
            {"prompt_tokens": True, "completion_tokens": 5},
            {"prompt_tokens": 10, "completion_tokens": -1},
            {"prompt_tokens": 10, "completion_tokens": "5"},
            {"prompt_tokens": 2**63 - 1, "completion_tokens": 1},
            {"prompt_tokens": 2**63, "completion_tokens": 1},
        )
        for index, bad_usage in enumerate(bad_usages):
            with self.subTest(usage=bad_usage):
                case = self.root / f"invalid-{index}"
                case.mkdir()
                cfg = self.config(
                    workdir=case, session_dir=case / ".sessions",
                    model="openai/gpt-4o-mini", reasoning_effort="adaptive",
                    verify_command=command)
                agent, _ = self.agent(cfg, [
                    ChatResponse("checking", [ToolCall("v", "verify", "{}")],
                                 bad_usage),
                    ChatResponse("green", [],
                                 {"prompt_tokens": 60, "completion_tokens": 15}),
                ])
                self.assertEqual(agent.run(MEDIUM_GOAL), "green")
                data = calibration.load(calibration.store_path(cfg))
                slot = data[calibration.scope(MEDIUM_GOAL.strip())]["medium"]
                self.assertEqual(slot["runs"], 1)
                self.assertEqual(slot.get("verified_runs", 0), 0)
                self.assertEqual(slot.get("cost_unknown_runs", 0), 1)
                self.assertEqual(calibration.suggest_verified(
                    calibration.store_path(cfg),
                    calibration.scope(MEDIUM_GOAL.strip()), "medium",
                    route=_calibration_route(cfg),
                    supported={"low", "medium", "high"}), "medium")

    def test_model_led_and_guided_routes_do_not_teach_each_other(self) -> None:
        guided = self.config(
            model="openai/gpt-4o-mini", reasoning_effort="adaptive")
        self.seed_low_and_medium(guided)
        self.assertEqual(Agent.choose_effort(MEDIUM_GOAL, guided), "low")
        model_led = self.config(
            model="openai/gpt-4o-mini", reasoning_effort="adaptive",
            model_led=True)
        self.assertEqual(Agent.choose_effort(MEDIUM_GOAL, model_led), "medium")
        other_agent = self.config(
            model="openai/gpt-4o-mini", reasoning_effort="adaptive",
            agent_name="reviewer")
        self.assertEqual(
            Agent.choose_effort(MEDIUM_GOAL, other_agent), "medium")
        titled = self.config(
            model="openai/gpt-4o-mini", reasoning_effort="adaptive",
            ai_session_names=True)
        self.assertEqual(Agent.choose_effort(MEDIUM_GOAL, titled), "medium")

    def test_high_manual_and_provider_auto_stay_intact(self) -> None:
        cfg = self.config(
            model="openai/gpt-4o-mini", reasoning_effort="adaptive")
        path, _, _ = self.seed_low_and_medium(cfg)
        with mock.patch.object(
                calibration, "suggest_verified",
                side_effect=AssertionError("high must not be calibrated")):
            self.assertEqual(Agent.choose_effort(HIGH_GOAL, cfg), "high")
        self.assertTrue(path.exists())

        manual = self.config(
            model="openai/gpt-4o-mini", reasoning_effort="medium")
        self.assertEqual(Agent.choose_effort(MEDIUM_GOAL, manual), "")
        auto = self.config(model="openai/gpt-4o-mini")
        self.assertEqual(Agent.choose_effort(MEDIUM_GOAL, auto), "")

    def test_adaptive_effort_only_chooses_accepted_tokenrouter_1214_levels(self) -> None:
        cfg = self.config(
            model="tokenrouter/deepseek/deepseek-v4.1-flash-1214-free",
            reasoning_effort="adaptive", calibrate_effort=False)
        accepted = {"none", "low", "high", "max"}
        with mock.patch("my_agent.efforts.httpx.get",
                        side_effect=AssertionError("must stay offline")):
            # Medium requirement clamps up to high, not down to low.
            self.assertEqual(Agent.choose_effort(MEDIUM_GOAL, cfg), "high")
            self.assertEqual(
                Agent.choose_effort("Explain recursion in one paragraph.",
                                    cfg),
                "low")
            self.assertEqual(Agent.choose_effort("What is Python?", cfg),
                             "none")
            self.assertEqual(Agent.choose_effort(HIGH_GOAL, cfg), "high")
            for goal in (MEDIUM_GOAL, "Explain recursion in one paragraph.",
                         "What is Python?", HIGH_GOAL):
                self.assertIn(Agent.choose_effort(goal, cfg), accepted)


if __name__ == "__main__":
    unittest.main()
