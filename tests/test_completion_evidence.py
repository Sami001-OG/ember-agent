"""Completion evidence gates for goals without a requirements ledger."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from my_agent.config import Config
from my_agent.graph import Agent, _requests_project_checks
from my_agent.policy import Decision

from tests.test_deterministic import ScriptedLLM, call, response


class CompletionEvidenceTests(unittest.TestCase):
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
            mcp_config=self.root / "mcp.json",
            custom_models_file=self.root / "custom.json",
            autonomy_mode="auto", max_steps=8, auto_verify=True,
            verify_command="", checkpoints=False, tracing=False,
            calibrate_effort=False, adaptive_planning=False,
            behaviour_probes=False, eager_compact=False,
            preload_workspace_map=False, ai_session_names=False,
        )
        values.update(overrides)
        return Config(**values)

    def agent_with(self, responses, **overrides):
        agent = Agent(self.config(**overrides))
        self.addCleanup(agent.close)
        scripted = ScriptedLLM(responses)
        agent.llm = scripted
        agent.context.llm = scripted
        return agent, scripted

    def test_guided_implementation_noop_claim_is_rejected(self) -> None:
        agent, scripted = self.agent_with([
            response("Done! I created app.py and verified it."),
        ])
        events = []
        final = agent.run(
            "Create app.py that prints hello and run the tests",
            emit=lambda kind, data: events.append((kind, data)))
        self.assertEqual(agent.outcome, "incomplete")
        self.assertEqual(agent.last_verification, "unverified")
        self.assertEqual(len(scripted.calls), 1)
        self.assertFalse((self.root / "app.py").exists())
        self.assertNotIn("I created app.py and verified it", final)
        self.assertIn("checks were not run", final)
        final_event = [data for kind, data in events if kind == "final"][-1]
        self.assertFalse(final_event["ok"])

    def test_guided_file_goal_noop_is_rejected_without_check_request(self) -> None:
        agent, scripted = self.agent_with([response("Done.")])
        final = agent.run("Create app.py.")
        self.assertEqual(agent.outcome, "incomplete")
        self.assertEqual(agent.last_verification, "unverified")
        self.assertEqual(len(scripted.calls), 1)
        self.assertIn("No workspace changes were made", final)

    def test_guided_explicit_check_noop_is_rejected_absent_ledger(self) -> None:
        agent, scripted = self.agent_with([response("All checks passed.")])
        with mock.patch.object(agent, "_verify_allowed",
                               wraps=agent._verify_allowed) as allowed, \
                mock.patch("my_agent.graph.run_verify") as run_verify:
            final = agent.run("Run the project checks.")
        self.assertEqual(agent.outcome, "incomplete")
        self.assertEqual(agent.last_verification, "unverified")
        self.assertIn("checks were not run", final)
        self.assertEqual(len(scripted.calls), 1)
        allowed.assert_not_called()
        run_verify.assert_not_called()

    def test_guided_verified_noop_completes_absent_ledger(self) -> None:
        passed = SimpleNamespace(
            command="true", passed=True, status="passed", infrastructure=False,
            exit_code=0, verified_at=0.0, output="passed")
        agent, scripted = self.agent_with([
            response(calls=[call("verify")]),
            response("Already implemented; checks pass."),
        ], verify_command="true")
        with mock.patch("my_agent.tools.builtin.run_verify",
                        return_value=passed) as run_verify:
            final = agent.run("Implement the SPEC and run the project checks.")
        self.assertEqual(final, "Already implemented; checks pass.")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(agent.last_verification, "passed")
        self.assertEqual(run_verify.call_count, 1)
        self.assertEqual(len(scripted.calls), 2)

    def test_guided_denied_verify_blocks_noop_absent_ledger(self) -> None:
        agent, scripted = self.agent_with([
            response(calls=[call("verify")]),
            response("Done."),
        ], verify_command="true")
        denied = Decision(False, {}, "permission denied")
        with mock.patch.object(agent.policy, "check", return_value=denied) as check, \
                mock.patch("my_agent.graph.run_verify") as run_verify:
            final = agent.run("Run the project checks.")
        self.assertEqual(agent.outcome, "blocked")
        self.assertEqual(agent.last_verification, "blocked")
        self.assertIn("could not run", final)
        self.assertIn("Denied and not performed: verify", final)
        self.assertEqual(check.call_count, 1)
        run_verify.assert_not_called()
        self.assertEqual(len(scripted.calls), 2)

    def test_guided_blocked_verify_blocks_noop_absent_ledger(self) -> None:
        blocked = SimpleNamespace(
            command="true", passed=False, status="blocked",
            infrastructure=True, exit_code=1, verified_at=0.0,
            output="verification blocked")
        agent, scripted = self.agent_with([
            response(calls=[call("verify")]),
            response("No edits made."),
        ], verify_command="true")
        with mock.patch("my_agent.tools.builtin.run_verify",
                        return_value=blocked) as run_verify:
            final = agent.run("Implement the SPEC and run the project checks.")
        self.assertEqual(agent.outcome, "blocked")
        self.assertEqual(agent.last_verification, "blocked")
        self.assertIn("could not run", final)
        self.assertEqual(run_verify.call_count, 1)
        self.assertEqual(len(scripted.calls), 2)

    def test_guided_chat_and_read_only_goals_still_complete(self) -> None:
        for goal in (
            "Explain closures.",
            "Read-only implementation review of app.py; do not edit anything "
            "or run project checks.",
        ):
            with self.subTest(goal=goal):
                agent, scripted = self.agent_with([response("No changes needed.")])
                final = agent.run(goal)
                self.assertEqual(final, "No changes needed.")
                self.assertEqual(agent.outcome, "complete")
                self.assertEqual(len(scripted.calls), 1)

    def test_model_led_implementation_noop_claim_is_rejected(self) -> None:
        agent, scripted = self.agent_with([
            response("Done! I created app.py and verified it."),
        ], model_led=True)
        final = agent.run("Create app.py that prints hello and run the tests")
        self.assertEqual(agent.outcome, "incomplete")
        self.assertEqual(agent.last_verification, "unverified")
        self.assertEqual(len(scripted.calls), 1)
        self.assertFalse((self.root / "app.py").exists())
        self.assertNotIn("I created app.py and verified it", final)
        self.assertIn("checks were not run", final)

    def test_model_led_explicit_check_noop_is_rejected_absent_ledger(self) -> None:
        agent, scripted = self.agent_with([
            response("All checks passed."),
        ], model_led=True)
        with mock.patch("my_agent.graph.run_verify") as run_verify:
            final = agent.run("Run the project checks.")
        self.assertEqual(agent.outcome, "incomplete")
        self.assertEqual(agent.last_verification, "unverified")
        self.assertIn("checks were not run", final)
        self.assertEqual(len(scripted.calls), 1)
        run_verify.assert_not_called()

    def test_model_led_verified_noop_completes_absent_ledger(self) -> None:
        passed = SimpleNamespace(
            command="true", passed=True, status="passed", infrastructure=False,
            exit_code=0, verified_at=0.0, output="passed")
        agent, scripted = self.agent_with([
            response(calls=[call("verify")]),
            response("Already implemented; checks pass."),
        ], model_led=True, verify_command="true")
        with mock.patch("my_agent.tools.builtin.run_verify",
                        return_value=passed) as run_verify:
            final = agent.run("Implement the SPEC and run the project checks.")
        self.assertEqual(final, "Already implemented; checks pass.")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(agent.last_verification, "passed")
        self.assertEqual(run_verify.call_count, 1)
        self.assertEqual(len(scripted.calls), 2)

    def test_model_led_chat_still_completes(self) -> None:
        agent, scripted = self.agent_with([
            response("Once upon a time."),
        ], model_led=True)
        self.assertEqual(agent.run("Tell me a long story"), "Once upon a time.")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(len(scripted.calls), 1)

    def test_model_led_blocked_optional_check_does_not_reject_plain_goal(self) -> None:
        blocked = SimpleNamespace(
            command="true", passed=False, status="blocked",
            infrastructure=True, exit_code=1, verified_at=0.0,
            output="verification blocked")
        agent, scripted = self.agent_with([
            response(calls=[call("verify")]),
            response("The check timed out. Nothing changed."),
        ], model_led=True, verify_command="true")
        with mock.patch("my_agent.tools.builtin.run_verify",
                        return_value=blocked) as run_verify:
            final = agent.run("Try the configured check once.")
        self.assertEqual(final, "The check timed out. Nothing changed.")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(agent.last_verification, "blocked")
        self.assertEqual(run_verify.call_count, 1)
        self.assertEqual(len(scripted.calls), 2)

    def test_guided_dirty_explicit_check_without_detected_command_is_blocked(self) -> None:
        agent, _ = self.agent_with([
            response(calls=[call("write_file", path="hello.py",
                                 content="print('hello')\n")]),
            response("Wrote hello.py and ran the tests."),
        ], auto_verify=True, verify_command="")
        final = agent.run("Write hello.py and run the tests")
        self.assertTrue((self.root / "hello.py").is_file())
        self.assertEqual(agent.outcome, "blocked")
        self.assertEqual(agent.last_verification, "blocked")
        self.assertIn("no project check", final)

    def test_guided_dirty_file_goal_without_checks_is_blocked(self) -> None:
        agent, _ = self.agent_with([
            response(calls=[call("write_file", path="hello.py",
                                 content="print('hello')\n")]),
            response("Wrote hello.py."),
        ], auto_verify=True, verify_command="")
        final = agent.run("Write hello.py.")
        self.assertTrue((self.root / "hello.py").is_file())
        self.assertEqual(agent.outcome, "blocked")
        self.assertEqual(agent.last_verification, "blocked")
        self.assertIn("no project check", final)

    def test_guided_dirty_file_goal_without_auto_verify_still_completes(self) -> None:
        agent, _ = self.agent_with([
            response(calls=[call("write_file", path="hello.py",
                                 content="print('hello')\n")]),
            response("Wrote hello.py."),
        ], auto_verify=False, verify_command="")
        with mock.patch("my_agent.graph.run_verify") as run_verify:
            final = agent.run("Write hello.py.")
        self.assertEqual(final, "Wrote hello.py.")
        self.assertEqual(agent.outcome, "complete")
        self.assertTrue((self.root / "hello.py").is_file())
        run_verify.assert_not_called()

    def test_file_destination_overrides_self_contained_but_inline_code_stays_chat(self) -> None:
        for model_led in (False, True):
            with self.subTest(model_led=model_led, kind="file"):
                agent, scripted = self.agent_with(
                    [response("Done.")], model_led=model_led)
                with mock.patch("my_agent.graph.is_self_contained",
                                return_value=True):
                    final = agent.run("Write a script to hello.py")
                self.assertEqual(agent.outcome, "incomplete")
                self.assertNotIn("Done.", final)
                self.assertFalse((self.root / "hello.py").exists())
                self.assertEqual(len(scripted.calls), 1)
            with self.subTest(model_led=model_led, kind="inline"):
                code = "```python\nprint('hello')\n```"
                agent, scripted = self.agent_with(
                    [response(code)], model_led=model_led)
                self.assertEqual(
                    agent.run("Write a script that prints hello."), code)
                self.assertEqual(agent.outcome, "complete")
                self.assertEqual(len(scripted.calls), 1)

    def test_explanatory_file_and_check_questions_stay_chat_in_both_modes(self) -> None:
        prompts = (
            "Explain how to create app.py without touching the project",
            "How do I change the config file?",
            "Show an example of how to write ./demo.py",
            "What does git add README.md do?",
            "How do I run the tests?",
        )
        for model_led in (False, True):
            for goal in prompts:
                with self.subTest(model_led=model_led, goal=goal):
                    agent, scripted = self.agent_with(
                        [response("Here is how.")], model_led=model_led)
                    final = agent.run(goal)
                    self.assertEqual(final, "Here is how.")
                    self.assertEqual(agent.outcome, "complete")
                    self.assertEqual(agent.last_verification, "unverified")
                    self.assertEqual(len(scripted.calls), 1)

    def test_explanatory_override_keeps_imperative_work_and_check_requests(self) -> None:
        for model_led in (False, True):
            with self.subTest(model_led=model_led, kind="imperative"):
                agent, _ = self.agent_with(
                    [response("Done.")], model_led=model_led)
                final = agent.run("Explain the bug and fix app.py")
                self.assertEqual(agent.outcome, "incomplete")
                self.assertNotIn("Done.", final)
                self.assertFalse((self.root / "app.py").exists())
            with self.subTest(model_led=model_led, kind="explicit-check"):
                agent, _ = self.agent_with(
                    [response("All checks passed.")], model_led=model_led)
                final = agent.run("Run the tests.")
                self.assertEqual(agent.outcome, "incomplete")
                self.assertIn("checks were not run", final)
                self.assertFalse((self.root / "app.py").exists())

    def test_failed_checks_still_yield_verification_failed(self) -> None:
        failed = SimpleNamespace(
            command="false", passed=False, status="failed",
            infrastructure=False, exit_code=1, verified_at=0.0,
            output="assertion failed",
            as_dict=lambda: {"passed": False, "status": "failed",
                             "infrastructure": False, "output": "failed"})
        agent, _ = self.agent_with([
            response(calls=[call("write_file", path="hello.py",
                                 content="print('hello')\n")]),
            response("Done."),
            response("Still done."),
        ], auto_verify=True, verify_command="false", max_repair_attempts=1)
        with mock.patch("my_agent.graph.run_verify",
                        return_value=failed) as run_verify:
            final = agent.run("Write hello.py and run the tests")
        self.assertEqual(agent.outcome, "verification_failed")
        self.assertEqual(agent.last_verification, "failed")
        self.assertIn("VERIFICATION FAILED", final)
        self.assertGreaterEqual(run_verify.call_count, 1)

    def test_model_led_failed_verify_tool_still_yields_verification_failed(self) -> None:
        failed = SimpleNamespace(
            command="true", passed=False, status="failed",
            infrastructure=False, exit_code=1, verified_at=0.0,
            output="assertion failed",
            as_dict=lambda: {"passed": False, "status": "failed",
                             "infrastructure": False, "output": "failed"})
        agent, _ = self.agent_with([
            response(calls=[call("verify")]),
            response("Done."),
        ], model_led=True, verify_command="true")
        with mock.patch("my_agent.tools.builtin.run_verify",
                        return_value=failed):
            agent.run("Implement the SPEC and run the project checks.")
        self.assertEqual(agent.outcome, "verification_failed")
        self.assertEqual(agent.last_verification, "failed")

    def test_verify_request_detection_covers_verify_phrase(self) -> None:
        self.assertTrue(_requests_project_checks("Verify the project."))
        self.assertTrue(_requests_project_checks(
            "Create app.py that prints hello and run the tests"))
        self.assertTrue(_requests_project_checks("Run the tests."))
        self.assertTrue(_requests_project_checks(
            "Explain what a list is, then run the tests."))
        self.assertFalse(_requests_project_checks("How do I run the tests?"))
        self.assertFalse(_requests_project_checks(
            "Do not run tests or project checks."))
        self.assertFalse(_requests_project_checks("Try the configured check once."))


if __name__ == "__main__":
    unittest.main()
