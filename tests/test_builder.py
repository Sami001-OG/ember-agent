"""Offline tests for the builder-harness layer: verify, undo, fallback."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from my_agent.checkpoint import CheckpointStore
from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.llm import ChatResponse, ToolCall
from my_agent.tools.intelligence import register_intel
from my_agent.tools.registry import ToolContext, get
from my_agent.verify import check_command_hint, detect_command, run as run_verify


class FakeLLM:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.responses = list(responses)

    def ask(self, messages, tools=None, on_delta=None) -> ChatResponse:
        return self.responses.pop(0)


class BuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self, **overrides: object) -> Config:
        values: dict[str, object] = {
            "workdir": self.root,
            "session_dir": self.root / ".sessions",
            "memory_file": self.root / "memory.json",
            "autonomy_mode": "auto",
            "auto_compact": False,
            "verify_command": "",
            "toolsets": {"core", "intel"},
        }
        values.update(overrides)
        return Config(**values)  # type: ignore[arg-type]

    # ------------------------------------------------------------------ #
    def test_detect_command(self) -> None:
        self.assertEqual(detect_command(self.root), "")
        (self.root / "Makefile").write_text("all:\n\techo ok\n")
        self.assertEqual(detect_command(self.root), "")
        (self.root / "Makefile").write_text("test:\n\techo ok\n")
        self.assertEqual(detect_command(self.root), "make test")
        (self.root / "Makefile").unlink()
        (self.root / "package.json").write_text("{}")
        self.assertEqual(detect_command(self.root), "")
        (self.root / "package.json").write_text('{"scripts":{"test":"echo ok"}}')
        self.assertEqual(detect_command(self.root), "npm test")
        (self.root / "package.json").unlink()
        tests = self.root / "tests"
        tests.mkdir()
        (tests / "test_demo.py").write_text(
            "import unittest\nclass T(unittest.TestCase):\n"
            "    def test_ok(self): pass\n")
        self.assertIn("unittest discover", detect_command(self.root))
        self.assertEqual(detect_command(self.root, "custom check"), "custom check")

    def test_detect_pytest_style_without_a_pytest_import(self) -> None:
        tests = self.root / "tests"
        tests.mkdir()
        (tests / "test_demo.py").write_text(
            "def test_ok():\n    assert True\n", encoding="utf-8")
        with patch("my_agent.verify.shutil.which",
                   return_value="/usr/bin/pytest"):
            self.assertIn("pytest", detect_command(self.root))

    def test_zero_unittest_tests_is_inconclusive(self) -> None:
        import sys

        tests = self.root / "tests"
        tests.mkdir()
        result = run_verify(
            f"{sys.executable} -m unittest discover -s tests -q", self.root)
        self.assertFalse(result.passed)
        self.assertEqual(result.status, "inconclusive")
        self.assertTrue(result.infrastructure)

    def test_check_command_hint_for_unpackaged_tests(self) -> None:
        tests = self.root / "tests"
        tests.mkdir()
        (tests / "test_demo.py").write_text("def test_ok():\n    assert True\n")
        hint = check_command_hint(
            self.root, "make test",
            "ImportError: Start directory is not importable: '.../tests'")
        self.assertIn("Remove `-t .`", hint)
        self.assertIn("not an implementation failure", hint)
        self.assertEqual(
            check_command_hint(self.root, "make test", "AssertionError: 1 != 2"),
            "")

    def test_check_command_hint_for_missing_runner(self) -> None:
        hint = check_command_hint(
            self.root, "pytest -q",
            "ModuleNotFoundError: No module named 'pytest'")
        self.assertIn("do not install packages", hint)

    def test_verify_run(self) -> None:
        ok = run_verify("printf 'hello\\n'", self.root)
        self.assertTrue(ok.passed)
        self.assertEqual(ok.exit_code, 0)
        self.assertIn("hello", ok.output)
        bad = run_verify("echo broken >&2; exit 3", self.root)
        self.assertFalse(bad.passed)
        self.assertEqual(bad.exit_code, 3)
        self.assertIn("broken", bad.output)

    def test_checkpoint_capture_and_restore(self) -> None:
        target = self.root / "app.py"
        target.write_text("ORIGINAL")
        store = CheckpointStore(self.root)
        cid = store.capture([target], label="patch")
        self.assertTrue(cid)
        target.write_text("CHANGED")
        store.restore(cid)
        self.assertEqual(target.read_text(), "ORIGINAL")
        register_intel()
        ctx = ToolContext(config=self.config(), checkpoints=store)
        result = json.loads(get("undo").handler(ctx, action="list"))
        self.assertEqual(len(result["checkpoints"]), 1)

    def test_verify_loop_then_final(self) -> None:
        cfg = self.config(verify_command="printf ok")
        agent = Agent(cfg)
        agent.llm = FakeLLM([
            ChatResponse("Writing.", [ToolCall("c1", "write_file",
                json.dumps({"path": "hello.txt", "content": "hi"}))]),
            ChatResponse("Created.", []),
        ])
        states: list[str] = []
        final = agent.run("Create hello.txt.", emit=lambda k, d: states.append(k))
        self.assertEqual(final, "Created.")
        self.assertEqual((self.root / "hello.txt").read_text(), "hi")
        self.assertIn("tool_start", states)  # the verify check is shown as a tool
        edits = [c for c in agent.checkpoints.list() if c["label"] == "write_file"]
        self.assertEqual(len(edits), 1)

    def test_batched_verify_checks_formatted_files_in_order(self) -> None:
        cfg = self.config(verify_command="grep -q formatted hello.txt")
        agent = Agent(cfg)
        self.addCleanup(agent.close)
        agent.llm = FakeLLM([
            ChatResponse("", [
                ToolCall("c1", "write_file",
                         json.dumps({"path": "hello.txt", "content": "raw"})),
                ToolCall("c2", "verify", "{}"),
            ]),
            ChatResponse("Done.", []),
        ])

        def format_stub(path, config):
            Path(path).write_text("formatted", encoding="utf-8")
            return {"formatter": "stub"}

        results = []
        with patch("my_agent.graph.format_file", side_effect=format_stub):
            agent.run("Create hello.txt.", emit=lambda kind, data: results.append(data)
                      if kind == "tool_result" else None)
        self.assertEqual(agent.steps, 2)
        self.assertEqual(agent.last_verification, "passed")
        verifies = [json.loads(data["result"]) for data in results if data["id"] == "c2"]
        self.assertEqual([result["passed"] for result in verifies], [True])

    def test_auto_verify_uses_proposed_final_without_extra_model_step(self) -> None:
        agent = Agent(self.config(verify_command="grep -q ready first.txt second.txt"))
        self.addCleanup(agent.close)
        agent.llm = FakeLLM([
            ChatResponse("", [ToolCall(str(i), "write_file", json.dumps(
                {"path": path, "content": "ready"}))
                for i, path in enumerate(("first.txt", "second.txt"))]),
            ChatResponse("Both files are ready.", []),
        ])
        final = agent.run("Create first.txt and second.txt.")
        self.assertEqual(final, "Both files are ready.")
        self.assertEqual(agent.steps, 2)
        self.assertEqual(agent.last_verification, "passed")

    def test_verify_detected_after_files_created(self) -> None:
        # Agent is constructed before the tests directory exists.
        agent = Agent(self.config())
        self.assertEqual(agent.verify_command, "")
        tests = self.root / "tests"
        tests.mkdir()
        (tests / "test_demo.py").write_text(
            "import unittest\nclass T(unittest.TestCase):\n"
            "    def test_ok(self): pass\n")
        agent.llm = FakeLLM([
            ChatResponse("Writing.", [ToolCall("c1", "write_file",
                json.dumps({"path": "app.py", "content": "x = 1"}))]),
            ChatResponse("Done.", []),
        ])
        kinds: list[str] = []
        final = agent.run("Create app.py.", emit=lambda k, _d: kinds.append(k))
        self.assertEqual(final, "Done.")
        starts = [k for k in kinds if k == "tool_start"]
        self.assertEqual(len(starts), 2)  # write_file + auto-detected verify

    def test_failed_verify_drives_a_fix(self) -> None:
        cfg = self.config(verify_command="grep -q PASS hello.txt")
        agent = Agent(cfg)
        agent.llm = FakeLLM([
            ChatResponse("Writing.", [ToolCall("c1", "write_file",
                json.dumps({"path": "hello.txt", "content": "FAIL"}))]),
            ChatResponse("Done?", []),
            ChatResponse("Fixing.", [ToolCall("c2", "write_file",
                json.dumps({"path": "hello.txt", "content": "PASS"}))]),
            ChatResponse("Fixed.", []),
        ])
        texts: list[str] = []
        final = agent.run("Make hello.txt pass.",
                          emit=lambda k, d: texts.append(str(d.get("text", "")))
                          if k == "status" else None)
        self.assertEqual(final, "Fixed.")
        self.assertIn("Verification failed (1/3)", texts)
        self.assertIn("Verification passed", texts)
        self.assertEqual((self.root / "hello.txt").read_text(), "PASS")

    def test_step_rewind_restores_workspace(self) -> None:
        cfg = self.config(verify_command="", auto_compact=False)
        agent = Agent(cfg)
        agent.llm = FakeLLM([
            ChatResponse("Writing.", [ToolCall("c1", "write_file",
                json.dumps({"path": "new.txt", "content": "hello"}))]),
            ChatResponse("Done.", []),
        ])
        agent.run("Create new.txt.", emit=None)
        self.assertTrue((self.root / "new.txt").exists())
        self.assertTrue(agent.step_snapshots)
        message = agent.rewind(agent.step_snapshots[0]["step"])
        self.assertIn("Rewound to step", message)
        self.assertFalse((self.root / "new.txt").exists())

    def test_dispatch_result_uses_target_name(self) -> None:
        cfg = self.config(tool_catalog_mode="deferred")
        agent = Agent(cfg)
        agent.llm = FakeLLM([
            ChatResponse("call", [ToolCall("1", "dispatch_action", json.dumps(
                {"id": "calculator", "args": {"expression": "2+2"}}))]),
            ChatResponse("Four.", []),
        ])
        results: list[str] = []
        agent.run("Compute.", emit=lambda k, d: results.append(d.get("name", ""))
                  if k == "tool_result" else None)
        self.assertIn("calculator", results)
        self.assertNotIn("dispatch_action", results)

    def test_mutating_shell_triggers_verification(self) -> None:
        cfg = self.config(verify_command="printf ok")
        agent = Agent(cfg)
        agent.llm = FakeLLM([
            ChatResponse("mkdir", [ToolCall("1", "terminal", json.dumps(
                {"command": "mkdir -p build"}))]),
            ChatResponse("Done.", []),
        ])
        started: list[str] = []
        agent.run("Make a directory.", emit=lambda k, d: started.append(
            str(d.get("name", ""))) if k == "tool_start" else None)
        self.assertIn("verify", started)

    def test_max_steps_preserves_verification_failure(self) -> None:
        cfg = self.config(verify_command="false", max_steps=2)
        agent = Agent(cfg)
        agent.llm = FakeLLM([
            ChatResponse("write", [ToolCall("1", "write_file", json.dumps(
                {"path": "x.txt", "content": "x"}))]),
            ChatResponse("Done.", []),
        ])
        final = agent.run("Create x.", emit=None)
        self.assertIn("failed verification", final)

    def test_repeated_denials_after_verification_finish_with_an_answer(self) -> None:
        cfg = self.config(verify_command="true", deny_tools={"terminal"})
        agent = Agent(cfg)
        denied = lambda call: ChatResponse(  # noqa: E731 - compact fixture
            "probe", [ToolCall(call, "terminal", json.dumps({"command": "echo hi"}))])
        agent.llm = FakeLLM([
            ChatResponse("write", [ToolCall("1", "write_file", json.dumps(
                {"path": "x.txt", "content": "x"}))]),
            ChatResponse("verify", [ToolCall("2", "verify", json.dumps({}))]),
            denied("3"), denied("4"), denied("5"),
            ChatResponse("Done.", []),
        ])
        final = agent.run("Create x, then probe.", emit=None)
        self.assertEqual(final, "Done.")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(agent.last_verification, "passed")

    def test_repeated_denials_before_verification_run_checks_and_finish(self) -> None:
        cfg = self.config(verify_command="true", deny_tools={"terminal"})
        agent = Agent(cfg)
        denied = lambda call: ChatResponse(  # noqa: E731 - compact fixture
            "probe", [ToolCall(call, "terminal", json.dumps({"command": "echo hi"}))])
        agent.llm = FakeLLM([
            ChatResponse("write", [ToolCall("1", "write_file", json.dumps(
                {"path": "x.txt", "content": "x"}))]),
            denied("2"), denied("3"), denied("4"),
            ChatResponse("Done.", []),
        ])
        events: list[tuple[str, dict]] = []
        final = agent.run("Create x.txt, then probe.", emit=lambda k, d: events.append((k, d)))
        self.assertEqual(final, "Done.")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(agent.last_verification, "passed")
        self.assertTrue((self.root / "x.txt").is_file())
        self.assertTrue(any(kind == "tool_start" and data.get("name") == "verify"
                            for kind, data in events))

    def test_repeated_denials_with_failing_check_do_not_claim_completion(self) -> None:
        cfg = self.config(verify_command="false", deny_tools={"terminal"})
        agent = Agent(cfg)
        denied = lambda call: ChatResponse(  # noqa: E731 - compact fixture
            "probe", [ToolCall(call, "terminal", json.dumps({"command": "echo hi"}))])
        agent.llm = FakeLLM([
            ChatResponse("write", [ToolCall("1", "write_file", json.dumps(
                {"path": "x.txt", "content": "x"}))]),
            denied("2"), denied("3"), denied("4"),
        ])
        final = agent.run("Create x.txt, then probe.", emit=None)
        self.assertEqual(agent.outcome, "verification_failed")
        self.assertEqual(agent.last_verification, "failed")
        self.assertNotIn("Done.", final)

    def test_repeated_denials_without_edits_remain_blocked(self) -> None:
        cfg = self.config(verify_command="true", deny_tools={"terminal"})
        agent = Agent(cfg)
        denied = lambda call: ChatResponse(  # noqa: E731 - compact fixture
            "probe", [ToolCall(call, "terminal", json.dumps({"command": "echo hi"}))])
        agent.llm = FakeLLM([denied("1"), denied("2"), denied("3")])
        agent.run("Run a command.", emit=None)
        self.assertEqual(agent.outcome, "blocked")
        self.assertEqual(agent.last_verification, "blocked")

    def test_repeated_write_denials_leave_an_unfinished_task_blocked(self) -> None:
        cfg = self.config(verify_command="true", deny_tools={"write_file"})
        agent = Agent(cfg)
        write = lambda call: ChatResponse(  # noqa: E731 - compact fixture
            "write", [ToolCall(call, "write_file", json.dumps(
                {"path": "x.txt", "content": "x"}))])
        agent.llm = FakeLLM([write("1"), write("2"), write("3")])
        agent.run("Create x.txt.", emit=None)
        self.assertEqual(agent.outcome, "blocked")
        self.assertFalse((self.root / "x.txt").exists())

    def test_repeated_denials_with_edits_but_no_check_are_blocked(self) -> None:
        cfg = self.config(verify_command="", deny_tools={"terminal"})
        agent = Agent(cfg)
        denied = lambda call: ChatResponse(  # noqa: E731 - compact fixture
            "probe", [ToolCall(call, "terminal", json.dumps({"command": "echo hi"}))])
        agent.llm = FakeLLM([
            ChatResponse("write", [ToolCall("1", "write_file", json.dumps(
                {"path": "x.txt", "content": "x"}))]),
            denied("2"), denied("3"), denied("4"),
        ])
        agent.run("Create x.txt, then probe.", emit=None)
        self.assertEqual(agent.outcome, "blocked")
        self.assertEqual(agent.last_verification, "blocked")

    def test_repeated_denials_after_passing_check_but_unmet_requirements_are_incomplete(self) -> None:
        (self.root / "SPEC.md").write_text(
            "# SPEC\n\nImplement `required_fn()`.\n", encoding="utf-8")
        cfg = self.config(verify_command="true", deny_tools={"terminal"})
        agent = Agent(cfg)
        denied = lambda call: ChatResponse(  # noqa: E731 - compact fixture
            "probe", [ToolCall(call, "terminal", json.dumps({"command": "echo hi"}))])
        agent.llm = FakeLLM([
            ChatResponse("write", [ToolCall("1", "write_file", json.dumps(
                {"path": "other.py", "content": "x = 1\n"}))]),
            denied("2"), denied("3"), denied("4"),
        ])
        final = agent.run("Implement required_fn per SPEC.", emit=None)
        self.assertEqual(agent.outcome, "incomplete")
        self.assertIn("required_fn", final)
        self.assertNotIn("Done.", final)

    def test_safe_path_fixture_recovers_from_optional_probe_denials(self) -> None:
        from tests.advanced_tasks import (check_safe_path, seed_safe_path,
                                               solution_safe_path)

        seed_safe_path(self.root)
        with tempfile.TemporaryDirectory() as reference:
            solution_safe_path(Path(reference))
            content = (Path(reference) / "app" / "files.py").read_text(
                encoding="utf-8")
        cfg = self.config(verify_command="", deny_tools={"terminal"})
        agent = Agent(cfg)
        denied = lambda call: ChatResponse(  # noqa: E731 - compact fixture
            "probe", [ToolCall(call, "terminal", json.dumps(
                {"command": "python3 - <<'EOF'\nprint('probe')\nEOF"}))])
        agent.llm = FakeLLM([
            ChatResponse("write", [ToolCall("1", "write_file", json.dumps(
                {"path": "app/files.py", "content": content}))]),
            denied("2"), denied("3"), denied("4"),
            ChatResponse("Done.", []),
        ])
        final = agent.run("Implement read_file per SPEC and run the project checks.",
                          emit=None)
        self.assertEqual(final, "Done.")
        self.assertEqual(agent.outcome, "complete")
        self.assertEqual(agent.last_verification, "passed")
        hidden = check_safe_path(self.root)
        self.assertEqual(hidden["score"], hidden["max_score"])

    def test_cancellation_between_sequential_tools(self) -> None:
        agent = Agent(self.config(verify_command=""))
        state = {"calls": 0}

        def cancelled() -> bool:
            state["calls"] += 1
            return state["calls"] >= 2

        agent.llm = FakeLLM([ChatResponse("run", [ToolCall("1", "terminal",
            json.dumps({"command": "echo hi"}))])])
        final = agent.run("Run echo.", ask_user=lambda q, o: "a",
                          emit=None, cancelled=cancelled)
        self.assertEqual(final, "Interrupted by user.")

    def test_model_fallback_on_error(self) -> None:
        calls: list[str] = []

        class FlakyLLM:
            def __init__(self, config: Config) -> None:
                self.config = config

            def ask(self, messages, tools=None, on_delta=None) -> ChatResponse:
                calls.append(self.config.model)
                if self.config.model == "bad/model":
                    raise RuntimeError("simulated timeout")
                return ChatResponse("fallback answer", [])

        cfg = self.config(model="bad/model", fallback_models=["good/model"],
                          toolsets={"core"})
        with patch("my_agent.graph.LLM", FlakyLLM):
            agent = Agent(cfg)
            final = agent.run("hello")
        self.assertEqual(final, "fallback answer")
        self.assertEqual(calls, ["bad/model", "good/model"])


if __name__ == "__main__":
    unittest.main()
