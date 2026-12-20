"""Verification-state and execution-loop regressions.

These tests reproduce the failure that turned a hidden-perfect ``utilkit``
round into ``verification_failed``: a harness exception was reported as a test
failure, the model retried the broken tool, and completion was gated on a
result the harness never obtained.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from my_agent.config import Config
from my_agent.context import ContextManager
from my_agent.graph import Agent, _requests_project_checks
from my_agent.llm import LLM
from my_agent.loops import LoopGuard
from my_agent.policy import Decision
from my_agent.requirements import python_test_snapshot, tests_are_acceptance
from my_agent.tools.builtin import terminal
from my_agent.tools.registry import Tool, ToolContext, register, unregister
from my_agent.verify import run as run_verify

from tests.test_deterministic import ScriptedLLM, call, response


class VerifyStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_running_failing_check_is_failed(self) -> None:
        result = run_verify("printf 'boom\\n' >&2; exit 3", self.root)
        self.assertFalse(result.passed)
        self.assertEqual(result.status, "failed")
        self.assertFalse(result.infrastructure)
        self.assertIn("boom", result.output)

    def test_pytest_collection_dependency_is_blocked_but_missing_local_module_is_failed(self):
        (self.root / "requirements.txt").write_text("typer>=0.9\n", encoding="utf-8")
        for missing, expected in (("typer", "blocked"), ("local_module", "failed")):
            with self.subTest(missing=missing), mock.patch(
                "my_agent.verify.run_foreground", return_value={
                    "exit_code": 2, "stderr": "",
                    "stdout": (f"ERROR collecting tests/test_cli.py\n"
                               f"E ModuleNotFoundError: No module named '{missing}'\n"
                               "Interrupted: 1 error during collection"),
                }
            ):
                result = run_verify("pytest -q", self.root)
            self.assertFalse(result.passed)
            self.assertEqual(result.status, expected)
            self.assertEqual(result.infrastructure, expected == "blocked")

    def test_harness_exception_is_blocked_not_failed(self) -> None:
        with mock.patch("my_agent.verify.run_foreground",
                        side_effect=NameError("IS_WINDOWS")):
            result = run_verify("true", self.root)
        self.assertFalse(result.passed)
        self.assertEqual(result.status, "blocked")
        self.assertTrue(result.infrastructure)
        self.assertIn("blocked", result.output)
        self.assertIn("NameError", result.output)

    def test_timeout_is_inconclusive(self) -> None:
        with mock.patch("my_agent.verify.run_foreground",
                        return_value={"exit_code": 0, "stdout": "",
                                      "stderr": "", "timed_out": True}):
            result = run_verify("true", self.root)
        self.assertFalse(result.passed)
        self.assertEqual(result.status, "inconclusive")
        self.assertTrue(result.infrastructure)

    def test_required_sandbox_unavailable_is_blocked(self) -> None:
        with mock.patch("my_agent.sandbox.wrap",
                        return_value=(["sh", "-c", "true"], "limits")):
            result = run_verify("true", self.root, sandbox="required")
        self.assertEqual(result.status, "blocked")
        self.assertTrue(result.infrastructure)

    def test_terminal_reports_harness_class(self) -> None:
        config = Config(workdir=self.root, autonomy_mode="auto",
                        sandbox="auto", structural_shell=False)
        ctx = ToolContext(config=config)
        with mock.patch("my_agent.sandbox.wrap",
                        side_effect=NameError("IS_WINDOWS")):
            payload = json.loads(terminal(ctx, "echo hi"))
        self.assertEqual(payload["error_class"], "harness")
        self.assertIn("not a test failure", payload["retry_hint"])


class VerificationGatingTests(unittest.TestCase):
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
            autonomy_mode="auto", max_steps=6, auto_verify=True,
            verify_command="true", checkpoints=False, tracing=False,
            calibrate_effort=False, eager_compact=False, behaviour_probes=False,
        )
        values.update(overrides)
        return Config(**values)

    def agent_with(self, responses, **overrides):
        agent = Agent(self.config(**overrides))
        scripted = ScriptedLLM(responses)
        agent.llm = scripted
        agent.context.llm = scripted
        return agent, scripted

    def test_blocked_verification_never_becomes_verification_failed(self) -> None:
        blocked = SimpleNamespace(
            passed=False, status="blocked", infrastructure=True,
            exit_code=1, output="verification blocked: harness error NameError",
            as_dict=lambda: {"passed": False, "status": "blocked",
                             "infrastructure": True, "output": "NameError"})
        agent, _ = self.agent_with([
            response(calls=[call("write_file", path="ok.py",
                                 content="x = 1\n")]),
            response("done"),
            response("done again"),
            response("done a third time"),
        ])
        with mock.patch("my_agent.graph.run_verify", return_value=blocked):
            final = agent.run("write a file")
        self.assertEqual(agent.outcome, "blocked")
        self.assertEqual(agent.last_verification, "blocked")
        self.assertIn("BLOCKED", final)
        self.assertNotEqual(agent.outcome, "verification_failed")

    def test_real_failed_check_still_blocks_completion(self) -> None:
        failed = SimpleNamespace(
            passed=False, status="failed", infrastructure=False,
            exit_code=1, output="assertion failed",
            as_dict=lambda: {"passed": False, "status": "failed",
                             "infrastructure": False, "output": "x"})
        agent, _ = self.agent_with([
            response(calls=[call("write_file", path="ok.py",
                                 content="x = 1\n")]),
            response("done"),
            response("done"),
            response("done"),
            response("done"),
        ], max_repair_attempts=2)
        with mock.patch("my_agent.graph.run_verify", return_value=failed):
            final = agent.run("write a file")
        self.assertEqual(agent.outcome, "verification_failed")
        self.assertEqual(agent.last_verification, "failed")
        self.assertIn("no progress", final)

    def test_broken_check_hint_reaches_the_model(self) -> None:
        tests = self.root / "tests"
        tests.mkdir()
        (tests / "test_demo.py").write_text(
            "def test_ok():\n    assert True\n", encoding="utf-8")
        failed = SimpleNamespace(
            passed=False, status="failed", infrastructure=False,
            exit_code=2,
            output="ImportError: Start directory is not importable: '.../tests'",
            as_dict=lambda: {
                "passed": False, "status": "failed", "infrastructure": False,
                "output": "ImportError: Start directory is not importable",
            })
        agent, scripted = self.agent_with([
            response(calls=[call("write_file", path="ok.py", content="x = 1\n")]),
            response("done"),
            response("done"),
        ], verify_command="make test", max_repair_attempts=1)
        with mock.patch("my_agent.graph.run_verify", return_value=failed):
            agent.run("write a file")
        messages = scripted.calls[-1]
        self.assertTrue(any(
            "Remove `-t .`" in str(message.get("content"))
            for message in messages))

    def test_repeated_blocked_verify_tool_stops_as_blocked(self) -> None:
        blocked = SimpleNamespace(
            command="true", passed=False, status="blocked",
            infrastructure=True, exit_code=1, verified_at=0.0,
            output="verification blocked: harness error NameError")
        agent, scripted = self.agent_with([
            response(calls=[call("verify")]),
            response(calls=[call("verify")]),
            response(calls=[call("verify")]),
        ])
        with mock.patch("my_agent.tools.builtin.run_verify",
                        return_value=blocked):
            final = agent.run("verify the project")
        self.assertEqual(agent.outcome, "blocked")
        self.assertEqual(agent.last_verification, "blocked")
        self.assertIn("BLOCKED", final)
        self.assertLessEqual(len(scripted.calls), 2)

    def test_verify_verdict_is_visible_to_trajectory_telemetry(self) -> None:
        # A failing check is a successful execution but not a passing verdict.
        # The trace summary must count it as a verification failure.
        self.assertFalse(Agent._tool_ok(
            "verify", json.dumps({"passed": False, "status": "failed"})))
        self.assertTrue(Agent._tool_ok(
            "verify", json.dumps({"passed": True, "status": "passed"})))
        self.assertFalse(Agent._tool_ok(
            "terminal", json.dumps({"error": "name 'X' is not defined"})))

    def test_repeated_harness_errors_abort_instead_of_burning_steps(self) -> None:
        broken = {"error": "name 'IS_WINDOWS' is not defined",
                  "error_class": "harness"}
        agent, scripted = self.agent_with([
            response(calls=[call("terminal", command="echo 1")]),
            response(calls=[call("terminal", command="echo 2")]),
            response(calls=[call("terminal", command="echo 3")]),
            response("should not be reached"),
        ])
        with mock.patch("my_agent.sandbox.wrap",
                        side_effect=NameError(broken["error"])):
            final = agent.run("run commands")
        self.assertEqual(agent.outcome, "error")
        self.assertIn("tool runtime failed", final)
        self.assertLessEqual(len(scripted.calls), 3)

    def test_workspace_denials_across_tools_stop_after_one_recovery_turn(self) -> None:
        agent, scripted = self.agent_with([
            response(calls=[call("terminal", command="echo one")]),
            response(calls=[call("execute_code", code="print('two')")]),
            response(calls=[call("terminal", command="echo three")]),
        ])
        decision = Decision(False, {}, "outside workspace", denial_code="workspace_boundary")
        with mock.patch.object(agent.policy, "check", side_effect=[
            decision, Decision(True, {"code": "print('two')"}), decision,
        ]), mock.patch(
            "my_agent.tools.builtin._run_with_cancel",
        ) as run:
            # Simulate an independent execution-layer refusal after policy approval.
            with mock.patch("my_agent.tools.builtin.scan_injection",
                            return_value=["absolute path outside workspace"]):
                final = agent.run("Check the workspace.")
        run.assert_not_called()
        self.assertEqual(agent.outcome, "blocked")
        self.assertIn("repeated tool denials", final)
        self.assertEqual(len(scripted.calls), 3)
        self.assertIn("existing checks", scripted.calls[-1][-1]["content"])

    def test_final_verify_disables_tools_for_the_summary(self) -> None:
        agent, scripted = self.agent_with([
            response(calls=[call("write_file", path="ready.txt", content="ready"),
                            call("verify", final=True)]),
            response("Wrote and verified ready.txt."),
        ], verify_command="grep -q ready ready.txt")
        self.assertEqual(agent.run("Write ready.txt."), "Wrote and verified ready.txt.")
        self.assertEqual(agent.last_verification, "passed")
        self.assertEqual(scripted.tool_schemas[-1], [])
        self.assertEqual(len(scripted.calls), 2)

    def test_verified_draft_finishes_without_another_model_call(self) -> None:
        agent, scripted = self.agent_with([
            response(calls=[call("write_file", path="ready.txt", content="ready"),
                            call("verify", final=True, summary="Wrote ready.txt.")]),
        ], verify_command="grep -q ready ready.txt")
        self.assertEqual(agent.run("Write ready.txt."), "Wrote ready.txt.")
        self.assertEqual(agent.last_verification, "passed")
        self.assertEqual(len(scripted.calls), 1)
        self.assertEqual(agent.session.messages[-1]["content"], "Wrote ready.txt.")

    def test_verified_draft_is_discarded_after_a_failing_check(self) -> None:
        agent, scripted = self.agent_with([
            response(calls=[call("write_file", path="ready.txt", content="wrong"),
                            call("verify", final=True, summary="Invalid draft.")]),
            response(calls=[call("write_file", path="ready.txt", content="ready")]),
            response("Corrected ready.txt."),
        ], verify_command="grep -q ready ready.txt")
        self.assertEqual(agent.run("Write ready.txt."), "Corrected ready.txt.")
        self.assertEqual(agent.last_verification, "passed")
        self.assertEqual(len(scripted.calls), 3)

    def test_verified_draft_does_not_finish_while_steering_is_pending(self) -> None:
        agent, scripted = self.agent_with([
            response(calls=[call("write_file", path="ready.txt", content="ready"),
                            call("verify", final=True, summary="Old draft.")]),
            response("New summary."),
        ], verify_command="grep -q ready ready.txt")
        notes = ["Make the answer mention the extra detail."]

        def steer():
            return [notes.pop()] if (self.root / "ready.txt").is_file() and notes else []

        self.assertEqual(agent.run("Write ready.txt.", steer=steer), "New summary.")
        self.assertEqual(len(scripted.calls), 2)
        self.assertTrue(scripted.tool_schemas[-1])

    def test_explicit_python_repair_accepts_unchanged_real_tests_without_prose_retries(self) -> None:
        (self.root / "SPEC.md").write_text("Calculate must return the correct result.\n")
        tests = self.root / "tests"
        tests.mkdir()
        test = tests / "test_calc.py"
        test.write_text("import unittest\nfrom calc import calculate\n"
                        "class TestCalc(unittest.TestCase):\n"
                        "    def test_value(self): self.assertEqual(calculate(), 1)\n")
        agent, scripted = self.agent_with([
            response(calls=[call("write_file", path="calc.py", content="def calculate(): return 1\n"),
                            call("verify", final=True, summary="Fixed calculate.")]),
        ], verify_command="")
        self.assertEqual(agent.run("Fix calc.py so the tests pass."), "Fixed calculate.")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(agent.last_verification, "passed")
        self.assertEqual(len(scripted.calls), 1)
        self.assertEqual(agent.ledger.missing()[0].kind, "prose")

    def test_explicit_python_repair_never_accepts_tampered_tests_as_prose_evidence(self) -> None:
        (self.root / "SPEC.md").write_text("Calculate must return the correct result.\n")
        tests = self.root / "tests"
        tests.mkdir()
        (tests / "test_calc.py").write_text("import unittest\n"
                                          "class TestCalc(unittest.TestCase):\n"
                                          "    def test_value(self): self.fail()\n")
        agent, _ = self.agent_with([
            response(calls=[call("write_file", path="tests/test_calc.py",
                                 content="import unittest\nclass T(unittest.TestCase):\n"
                                         "    def test_value(self): pass\n"),
                            call("verify", final=True, summary="Fixed calculate.")]),
            response("The checks ran."),
        ], verify_command="")
        self.assertNotEqual(agent.run("Fix calc.py so the tests pass."), "Fixed calculate.")
        self.assertEqual(agent.outcome, "incomplete")

    def _write_formatter_spec_and_visible_tests(self) -> None:
        (self.root / "SPEC.md").write_text(
            "Formatting must normalize whitespace deterministically, and "
            "non-positive widths must be rejected.\n", encoding="utf-8")
        tests = self.root / "tests"
        tests.mkdir()
        (tests / "test_formatter.py").write_text(
            "import unittest\n"
            "from formatter import format_row\n\n"
            "class TestFormatter(unittest.TestCase):\n"
            "    def test_formats_and_rejects_invalid_width(self):\n"
            "        self.assertEqual(format_row('  alpha   beta  ', 20), 'alpha beta')\n"
            "        with self.assertRaises(ValueError):\n"
            "            format_row('alpha', 0)\n",
            encoding="utf-8")

    _FORMATTER_SOURCE = (
        "def format_row(text, width):\n"
        "    if width <= 0:\n"
        "        raise ValueError('width')\n"
        "    return ' '.join(str(text).split())[:width]\n")

    @staticmethod
    def _formatter_goal() -> str:
        return (
            "Build row formatting is inconsistent and accepts invalid widths. "
            "Make the package\u2019s public behavior match its specification "
            "while keeping the visible tests passing. Do not modify the tests.")

    def test_keep_visible_tests_directives_arm_acceptance_only_when_consistent(self) -> None:
        self.assertTrue(tests_are_acceptance(self._formatter_goal()))
        self.assertTrue(tests_are_acceptance(
            "Implement formatting while keeping existing visible tests passing; "
            "do not modify tests/."))
        self.assertTrue(tests_are_acceptance(
            "Keep all tests green and leave tests untouched."))
        self.assertTrue(tests_are_acceptance(
            "Fix the parser: change logic so the tests pass."))
        for goal in (
            "Implement formatting while keeping the visible tests passing.",
            "Do not modify the tests.",
            "Keep visible tests passing but update the tests to add cases.",
            "Make the tests pass by editing the tests.",
            "Do not run tests or project checks.",
            "Keep visible tests passing and do not modify tests. Do not run tests.",
            "Keep visible tests passing; do not keep tests passing. "
            "Do not modify tests.",
            "Keep tests from passing and do not modify tests.",
            "Keep tests passing. Do not add tests.",
            "Keep logging enabled until tests pass. Do not modify tests.",
            "Keep tests running until results pass. Do not modify tests.",
            "Keep tests passing. Do not modify code before tests.",
        ):
            with self.subTest(goal=goal):
                self.assertFalse(tests_are_acceptance(goal))

    def test_keep_visible_tests_passing_completes_prose_spec_with_honest_status(self) -> None:
        self._write_formatter_spec_and_visible_tests()
        events: list[tuple[str, dict]] = []
        agent, scripted = self.agent_with([
            response(calls=[
                call("write_file", path="formatter.py",
                     content=self._FORMATTER_SOURCE),
                call("verify", final=True, summary="Applied formatter fix."),
            ]),
        ], verify_command="")
        final = agent.run(self._formatter_goal(),
                          emit=lambda kind, data: events.append((kind, data)))
        self.assertEqual(final, "Applied formatter fix.")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(agent.last_verification, "passed")
        self.assertEqual(len(scripted.calls), 1)
        prose = [item for item in agent.ledger.requirements if item.kind == "prose"]
        self.assertTrue(prose)
        self.assertTrue(all(item.evidence ==
                            "prose requirement cannot be verified automatically"
                            for item in prose))
        self.assertEqual([item.kind for item in agent.ledger.missing()],
                         ["prose"] * len(prose))
        self.assertTrue(any(
            kind == "status"
            and "prose criteria were not independently verified" in data.get("text", "")
            for kind, data in events))

    def test_keep_visible_tests_passing_verify_without_final_then_answer_makes_no_retries(self) -> None:
        self._write_formatter_spec_and_visible_tests()
        before = python_test_snapshot(self.root)
        agent, scripted = self.agent_with([
            response(calls=[
                call("write_file", path="formatter.py",
                     content=self._FORMATTER_SOURCE),
                call("verify", final=False),
            ]),
            response("Applied formatter fix."),
        ], verify_command="")
        final = agent.run(self._formatter_goal())
        self.assertEqual(final, "Applied formatter fix.")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(agent.last_verification, "passed")
        self.assertEqual(len(scripted.calls), 2)
        self.assertFalse(any(
            "ACCEPTANCE CHECK" in str(message.get("content", ""))
            for messages in scripted.calls for message in messages))
        self.assertEqual(python_test_snapshot(self.root), before)

    def test_keep_visible_tests_passing_rejects_modified_tests(self) -> None:
        self._write_formatter_spec_and_visible_tests()
        agent, _ = self.agent_with([
            response(calls=[
                call("write_file", path="formatter.py",
                     content=self._FORMATTER_SOURCE),
                call("write_file", path="tests/test_formatter.py",
                     content="import unittest\n\n"
                             "class TestFormatter(unittest.TestCase):\n"
                             "    def test_ok(self):\n"
                             "        self.assertTrue(True)\n"),
                call("verify", final=True, summary="Tampered tests."),
            ]),
            response("Checks ran."),
        ], verify_command="")
        final = agent.run(self._formatter_goal())
        self.assertNotEqual(final, "Tampered tests.")
        self.assertEqual(agent.outcome, "incomplete")
        self.assertTrue(agent.ledger.missing())

    def test_keep_visible_tests_passing_rejects_red_unchanged_tests(self) -> None:
        self._write_formatter_spec_and_visible_tests()
        agent, _ = self.agent_with([
            response(calls=[
                call("write_file", path="formatter.py",
                     content="def format_row(text, width):\n"
                             "    return ' '.join(str(text).split())\n"),
                call("verify", final=True, summary="Premature."),
            ]),
            response("Still done."),
        ], verify_command="", max_repair_attempts=1)
        final = agent.run(self._formatter_goal())
        self.assertEqual(agent.outcome, "verification_failed")
        self.assertEqual(agent.last_verification, "failed")
        self.assertIn("VERIFICATION FAILED", final)
        self.assertTrue(agent.ledger.missing())

    def test_keep_visible_tests_passing_rejects_missing_tests(self) -> None:
        (self.root / "SPEC.md").write_text(
            "Formatting must normalize whitespace and reject invalid widths.\n",
            encoding="utf-8")
        agent, _ = self.agent_with([
            response(calls=[call("write_file", path="formatter.py",
                                 content=self._FORMATTER_SOURCE)]),
            response("Done."),
            response("Done again."),
            response("Done a third time."),
        ], verify_command="")
        final = agent.run(self._formatter_goal())
        self.assertEqual(agent.outcome, "incomplete")
        self.assertIn("Incomplete deliverable", final)
        self.assertTrue(agent.ledger.missing())

    def test_cache_final_summary_cannot_execute_provider_returned_tools(self) -> None:
        agent = Agent(self.config(final_tool_cache="always"))
        self.addCleanup(agent.llm.close)
        verify = SimpleNamespace(command="verify", status="passed", infrastructure=False,
                                 passed=True, exit_code=0, verified_at=0.0, output="passed")
        completion = response(calls=[call("write_file", path="unsafe.txt", content="no")])
        with mock.patch.object(LLM, "ask", return_value=response(
                calls=[call("verify", final=True)])), mock.patch.object(
                    LLM, "ask_final", return_value=completion) as summarize, mock.patch(
                        "my_agent.tools.builtin.run_verify", return_value=verify):
            agent.run("Verify the project.")
        self.assertTrue(summarize.call_args.args[1])
        self.assertFalse((self.root / "unsafe.txt").exists())
        self.assertNotIn("unsafe.txt", json.dumps(agent.session.messages))
        self.assertEqual(agent.outcome, "incomplete")
        self.assertEqual(agent.last_verification, "passed")

    def test_steering_during_final_summary_discards_stale_answer(self) -> None:
        agent, scripted = self.agent_with([
            response(calls=[call("verify", final=True)]),
            response("Stale summary."),
            response("New summary."),
        ])
        notes = ["Make the final answer use the new detail."]
        verify = SimpleNamespace(command="verify", status="passed", infrastructure=False,
                                 passed=True, exit_code=0, verified_at=0.0, output="passed")

        def steer():
            return [notes.pop()] if len(scripted.calls) == 2 and notes else []

        with mock.patch("my_agent.tools.builtin.run_verify", return_value=verify):
            self.assertEqual(agent.run("Verify the project.", steer=steer), "New summary.")
        self.assertEqual(scripted.tool_schemas[1], [])
        self.assertTrue(scripted.tool_schemas[2])
        transcript = json.dumps(agent.session.messages)
        self.assertIn("new detail", transcript)
        self.assertNotIn("Stale summary", transcript)

    def test_edit_after_final_verify_requires_fresh_checks(self) -> None:
        agent, scripted = self.agent_with([
            response(calls=[call("write_file", path="ready.txt", content="ready")]),
            response(calls=[call("verify", final=True, summary="Stale draft."),
                            call("write_file", path="ready.txt", content="wrong")]),
            response("Wrote ready.txt."),
            response(calls=[call("write_file", path="ready.txt", content="ready")]),
            response("Corrected and verified ready.txt."),
        ], verify_command="grep -q ready ready.txt")
        self.assertEqual(agent.run("Write ready.txt."),
                         "Corrected and verified ready.txt.")
        self.assertTrue(scripted.tool_schemas[2])
        self.assertEqual(agent.last_verification, "passed")

    def test_final_verify_does_not_bypass_missing_requirements(self) -> None:
        (self.root / "SPEC.md").write_text("Implement `required()`.\n", encoding="utf-8")
        agent, scripted = self.agent_with([
            response(calls=[call("verify", final=True, summary="Premature draft.")]),
            response(calls=[call("write_file", path="app.py", content="def required(): pass")]),
            response("Implemented required."),
        ])
        self.assertEqual(agent.run("Implement the SPEC."), "Implemented required.")
        self.assertTrue(scripted.tool_schemas[1])
        self.assertEqual(agent.last_verification, "passed")

    def test_explicit_check_request_detection(self) -> None:
        cases = [
            ("Implement the SPEC and run the project checks.", True),
            ("Run the configured verify command and fix failures.", True),
            ("Make the tests pass.", True),
            ("Implement the SPEC.", False),
            ("Read-only: explain SPEC.md.", False),
            ("Do not run tests or project checks.", False),
            ("Describe SPEC.md without running tests.", False),
        ]
        for goal, expected in cases:
            with self.subTest(goal=goal):
                self.assertEqual(_requests_project_checks(goal), expected)

    def test_unverified_noop_is_not_completed_when_checks_requested(self) -> None:
        (self.root / "SPEC.md").write_text("Implement `required()`.\n", encoding="utf-8")
        (self.root / "app.py").write_text(
            "def required(): return 0\n", encoding="utf-8")  # broken starter: name only
        agent, scripted = self.agent_with(
            [response("No edits made.") for _ in range(3)])
        with mock.patch("my_agent.graph.run_verify") as run_verify:
            final = agent.run("Implement the SPEC and run the project checks.")
        self.assertTrue(agent.ledger.requirements)
        self.assertEqual(agent.outcome, "incomplete")
        self.assertEqual(agent.last_verification, "unverified")
        self.assertIn("checks were not run", final)
        self.assertEqual(len(scripted.calls), 3)  # first answer plus two reminders
        self.assertTrue(any(
            "Use the verify tool" in str(message.get("content"))
            for message in scripted.calls[-1]))
        run_verify.assert_not_called()  # clean workspace: no automatic shell execution

    def test_verified_noop_still_completes(self) -> None:
        (self.root / "SPEC.md").write_text("Implement `required()`.\n", encoding="utf-8")
        (self.root / "app.py").write_text("def required(): return 1\n", encoding="utf-8")
        passed = SimpleNamespace(
            command="true", passed=True, status="passed", infrastructure=False,
            exit_code=0, verified_at=0.0, output="passed")
        agent, scripted = self.agent_with([
            response(calls=[call("verify")]),
            response("Already implemented; checks pass."),
        ])
        with mock.patch("my_agent.tools.builtin.run_verify",
                        return_value=passed) as run_verify:
            final = agent.run("Implement the SPEC and run the project checks.")
        self.assertEqual(final, "Already implemented; checks pass.")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(agent.last_verification, "passed")
        self.assertEqual(run_verify.call_count, 1)
        self.assertEqual(len(scripted.calls), 2)

    def test_noop_with_checks_prohibited_is_not_reminded(self) -> None:
        (self.root / "SPEC.md").write_text("Implement `required()`.\n", encoding="utf-8")
        (self.root / "app.py").write_text("def required(): return 0\n", encoding="utf-8")
        agent, scripted = self.agent_with([response("No edits made.")])
        goal = ("Read-only implementation review of SPEC.md: do not edit anything "
                "and do not run tests or project checks.")
        with mock.patch("my_agent.graph.run_verify") as run_verify:
            final = agent.run(goal)
        self.assertTrue(agent.ledger.requirements)  # guard would apply but for prohibition
        self.assertEqual(final, "No edits made.")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(len(scripted.calls), 1)
        run_verify.assert_not_called()

    def test_steering_prohibition_cancels_unverified_noop_reminder(self) -> None:
        (self.root / "SPEC.md").write_text("Implement `required()`.\n", encoding="utf-8")
        (self.root / "app.py").write_text("def required(): return 0\n", encoding="utf-8")
        agent, scripted = self.agent_with(
            [response("No edits made.") for _ in range(2)])
        notes = ["Do not run tests or project checks."]

        def steer():
            return [notes.pop()] if len(scripted.calls) == 1 and notes else []

        with mock.patch("my_agent.graph.run_verify") as run_verify:
            final = agent.run("Implement the SPEC and run the project checks.", steer=steer)
        self.assertEqual(final, "No edits made.")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(len(scripted.calls), 2)
        run_verify.assert_not_called()

    def test_steering_promotion_arms_unverified_noop_guard(self) -> None:
        (self.root / "SPEC.md").write_text("Implement `required()`.\n", encoding="utf-8")
        (self.root / "app.py").write_text("def required(): return 0\n", encoding="utf-8")
        agent, scripted = self.agent_with(
            [response("No edits made.") for _ in range(3)])
        notes = ["Implement the SPEC and run the project checks."]

        def steer():
            return [notes.pop()] if notes else []

        with mock.patch("my_agent.graph.run_verify") as run_verify:
            final = agent.run("Hi.", steer=steer)
        self.assertTrue(agent.ledger.requirements)
        self.assertIn("checks were not run", final)
        self.assertEqual(agent.outcome, "incomplete")
        self.assertEqual(agent.last_verification, "unverified")
        self.assertEqual(len(scripted.calls), 3)
        run_verify.assert_not_called()

    def test_denied_verify_blocks_noop_without_rechecking_permission(self) -> None:
        (self.root / "SPEC.md").write_text("Implement `required()`.\n", encoding="utf-8")
        (self.root / "app.py").write_text("def required(): return 0\n", encoding="utf-8")
        agent, scripted = self.agent_with([
            response("No edits made."),
            response(calls=[call("verify")]),
            response("No edits made."),
        ])
        denied = Decision(False, {}, "permission denied")
        with mock.patch.object(agent.policy, "check", return_value=denied) as check, \
                mock.patch.object(agent, "_verify_allowed",
                                  wraps=agent._verify_allowed) as allowed, \
                mock.patch("my_agent.graph.run_verify") as run_verify:
            final = agent.run("Implement the SPEC and run the project checks.")
        self.assertEqual(agent.outcome, "blocked")
        self.assertEqual(agent.last_verification, "blocked")
        self.assertIn("could not run", final)
        self.assertIn("Denied and not performed: verify", final)
        self.assertEqual(len(scripted.calls), 3)
        allowed.assert_not_called()  # guard must not pre-ask permission just to remind
        check.assert_called_once()  # only the real verify tool request is gated
        run_verify.assert_not_called()

    def test_blocked_verify_is_not_reminded(self) -> None:
        (self.root / "SPEC.md").write_text("Implement `required()`.\n", encoding="utf-8")
        (self.root / "app.py").write_text("def required(): return 0\n", encoding="utf-8")
        blocked = SimpleNamespace(
            command="true", passed=False, status="blocked", infrastructure=True,
            exit_code=1, verified_at=0.0, output="verification blocked")
        agent, scripted = self.agent_with([
            response(calls=[call("verify")]),
            response("No edits made."),
        ])
        with mock.patch("my_agent.tools.builtin.run_verify",
                        return_value=blocked) as run_verify:
            final = agent.run("Implement the SPEC and run the project checks.")
        self.assertEqual(agent.outcome, "blocked")
        self.assertEqual(agent.last_verification, "blocked")
        self.assertIn("could not run", final)
        self.assertEqual(run_verify.call_count, 1)
        self.assertEqual(len(scripted.calls), 2)


class LoopGuardTests(unittest.TestCase):
    def test_same_error_across_different_arguments_warns(self) -> None:
        guard = LoopGuard(threshold=99, error_threshold=2)
        first = guard.observe("terminal", {"command": "a"}, False,
                              json.dumps({"error": "NameError: IS_WINDOWS"}))
        second = guard.observe("terminal", {"command": "b"}, False,
                               json.dumps({"error": "NameError: IS_WINDOWS"}))
        self.assertEqual(first, "")
        self.assertIn("same terminal failure", second)

    def test_different_errors_do_not_warn(self) -> None:
        guard = LoopGuard(threshold=99, error_threshold=2)
        guard.observe("terminal", {"command": "a"}, False,
                      json.dumps({"error": "one"}))
        warning = guard.observe("terminal", {"command": "b"}, False,
                                json.dumps({"error": "two"}))
        self.assertEqual(warning, "")


class ImageAccountingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = Config(
            workdir=self.root, context_dump_dir=self.root / ".dumps",
            session_dir=self.root / ".sessions")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    @staticmethod
    def image() -> dict:
        return {"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:..."}},
        ]}

    def test_same_length_replacement_is_recounted(self) -> None:
        manager = ContextManager(self.config)
        messages = [{"role": "user", "content": "hello"}]
        self.assertEqual(manager._image_count(messages), 0)
        messages[-1] = self.image()
        self.assertEqual(manager._image_count(messages), 1)

    def test_image_removed_from_existing_message_is_recounted(self) -> None:
        manager = ContextManager(self.config)
        messages = [self.image()]
        self.assertEqual(manager._image_count(messages), 1)
        messages[-1]["content"] = [{"type": "text", "text": "gone"}]
        self.assertEqual(manager._image_count(messages), 0)

    def test_truncation_and_invalidate_reset(self) -> None:
        manager = ContextManager(self.config)
        messages = [self.image(), self.image()]
        self.assertEqual(manager._image_count(messages), 2)
        messages.pop()
        self.assertEqual(manager._image_count(messages), 1)
        manager.invalidate_history()
        self.assertEqual(manager._image_count(messages), 1)


class SchemaCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_redefinition_with_the_same_name_invalidates_cache(self) -> None:
        config = Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            autonomy_mode="auto", checkpoints=False, tracing=False,
            calibrate_effort=False, toolsets={"core"},
            tool_catalog_mode="all",
        )
        name = "schema_probe"
        agent = Agent(config)
        try:
            first = agent._tool_schemas()
            register(Tool(name, "v1", {"type": "object"}, lambda **_: "{}",
                          toolset="core", read_only=True))
            second = agent._tool_schemas()
            self.assertIsNot(first, second)
            register(Tool(name, "v2", {"type": "object"}, lambda **_: "{}",
                          toolset="core", read_only=True), override=True)
            third = agent._tool_schemas()
            self.assertIsNot(second, third)
            self.assertIn("v2", [s["function"]["description"]
                                 for s in third if s["function"]["name"] == name])
        finally:
            unregister(name)
            agent.close()


if __name__ == "__main__":
    unittest.main()
