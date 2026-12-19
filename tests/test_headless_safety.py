"""Headless safety regressions: plan/read-only enforcement and cleanup."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from my_agent.cli import app
from my_agent.config import Config
from my_agent.policy import PolicyGate
from my_agent.tools.registry import Tool, ToolContext


class _AgentStub:
    """Minimal headless Agent replacement that records lifecycle calls."""

    def __init__(self, config, session=None, memory=None, *,
                 failure: BaseException | None = None,
                 capture: list | None = None) -> None:
        self.config = config
        self.total_usage = {"prompt_tokens": 2, "completion_tokens": 1}
        self.steps = 1
        self.outcome = "complete"
        self.failure = failure
        self.closed = 0
        self.run_calls = 0
        if capture is not None:
            capture.append(self)

    def run(self, goal, ask_user=None, emit=None):
        self.run_calls += 1
        if self.failure is not None:
            raise self.failure
        return "ok"

    def close(self) -> None:
        self.closed += 1


class HeadlessSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.runner = CliRunner()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def make_config(self, **overrides) -> Config:
        values = dict(
            workdir=self.root,
            session_dir=self.root / "sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            context_dump_dir=self.root / "dumps",
            mcp_config=self.root / "mcp.json",
            custom_models_file=self.root / "custom_models.json",
            autonomy_mode="auto",
            danger_patterns=False,
            structural_shell=False,
            background_tasks=False,
            tracing=False,
        )
        values.update(overrides)
        return Config(**values)

    def invoke_run(self, cfg: Config, *args: str,
                   capture: list | None = None,
                   failure: BaseException | None = None):
        def factory(config, session=None, memory=None):
            return _AgentStub(config, session=session, memory=memory,
                              failure=failure, capture=capture)

        with mock.patch("my_agent.cli.load_config", lambda: cfg), \
                mock.patch("my_agent.models.ModelCatalog.configured",
                           lambda self, model=None: self.config), \
                mock.patch("my_agent.graph.Agent", side_effect=factory):
            return self.runner.invoke(app, ["run", *args])

    @staticmethod
    def decision(cfg: Config, name: str, *, read_only: bool, args=None):
        tool = Tool(name=name, description="", parameters={},
                    handler=lambda **kwargs: "ok", read_only=read_only)
        return PolicyGate(cfg).check(tool, args or {}, ToolContext(config=cfg))

    def clear_registry(self) -> None:
        from my_agent.tools import registry

        saved = registry.all_tools()

        def restore() -> None:
            for tool in list(registry.all_tools()):
                registry.unregister(tool.name)
            for tool in saved:
                registry.register(tool, override=True)

        self.addCleanup(restore)
        for tool in saved:
            registry.unregister(tool.name)

    def test_plan_flag_enforces_read_only_from_a_cold_registry(self) -> None:
        from my_agent.tools.registry import all_tools

        self.clear_registry()
        self.assertEqual(all_tools(), [])
        cfg = self.make_config(
            agent_name="build", autonomy_mode="auto",
            deny_tools={"write_file"}, allowed_tools={"read_file"})
        capture: list[_AgentStub] = []
        result = self.invoke_run(cfg, "--plan", "--format", "json",
                                 "plan only", capture=capture)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(len(capture), 1)
        used = capture[0].config
        self.assertTrue(used.read_only_tools)
        self.assertEqual(used.agent_name, "plan")
        self.assertIn("write_file", used.deny_tools)
        self.assertIn("terminal", used.deny_tools)
        self.assertIn("apply_patch", used.deny_tools)
        self.assertEqual(used.allowed_tools, {"read_file"})
        # The cold registry was populated so mutating tools were denied.
        self.assertNotEqual(all_tools(), [])
        write = self.decision(used, "write_file", read_only=False,
                              args={"path": "a.txt", "content": "x"})
        self.assertFalse(write.allowed)
        self.assertIn("read-only plan mode", write.reason)
        terminal = self.decision(used, "terminal", read_only=False,
                                 args={"command": "echo hi"})
        self.assertFalse(terminal.allowed)
        read = self.decision(used, "read_file", read_only=True,
                             args={"path": "a.txt"})
        self.assertTrue(read.allowed, read.reason)

    def test_plan_agent_name_enforces_read_only_without_approval_channel(self) -> None:
        cfg = self.make_config(
            agent_name="plan", autonomy_mode="hybrid",
            deny_tools={"custom_deny"}, allowed_tools={"read_file"})
        capture: list[_AgentStub] = []
        result = self.invoke_run(cfg, "--format", "json",
                                 "inspect only", capture=capture)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(len(capture), 1)
        used = capture[0].config
        self.assertTrue(used.read_only_tools)
        self.assertIn("custom_deny", used.deny_tools)
        self.assertIn("write_file", used.deny_tools)
        self.assertIn("terminal", used.deny_tools)
        self.assertEqual(used.allowed_tools, {"read_file"})
        write = self.decision(used, "write_file", read_only=False,
                              args={"path": "a.txt", "content": "x"})
        self.assertFalse(write.allowed)
        self.assertIn("read-only plan mode", write.reason)

    def test_plan_never_elevates_permissions_or_bypasses_with_skip(self) -> None:
        cfg = self.make_config(
            agent_name="build", autonomy_mode="auto",
            dangerously_skip_permissions=True,
            deny_tools={"existing_deny"}, allowed_tools={"write_file"})
        capture: list[_AgentStub] = []
        result = self.invoke_run(cfg, "--plan", "--format", "json",
                                 "must stay restricted", capture=capture)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(len(capture), 1)
        used = capture[0].config
        self.assertTrue(used.read_only_tools)
        self.assertIn("existing_deny", used.deny_tools)
        self.assertIn("write_file", used.deny_tools)
        self.assertIn("terminal", used.deny_tools)
        # The launch allowlist is preserved, never widened.
        self.assertEqual(used.allowed_tools, {"write_file"})
        write = self.decision(used, "write_file", read_only=False,
                              args={"path": "a.txt", "content": "x"})
        self.assertFalse(write.allowed)
        self.assertIn("read-only plan mode", write.reason)
        self.assertNotIn("skipped", write.reason)

    def test_headless_run_closes_agent_on_success_failure_and_interrupt(self) -> None:
        cases = (
            ("success", None, 0),
            ("failure", RuntimeError("boom"), 1),
            ("interrupt", KeyboardInterrupt(), 3),
        )
        for label, failure, expected_code in cases:
            with self.subTest(case=label):
                cfg = self.make_config(autonomy_mode="auto")
                capture: list[_AgentStub] = []
                result = self.invoke_run(
                    cfg, "--format", "json", "cleanup check",
                    capture=capture, failure=failure)
                self.assertEqual(result.exit_code, expected_code, result.output)
                self.assertEqual(len(capture), 1)
                self.assertEqual(capture[0].run_calls, 1)
                self.assertEqual(capture[0].closed, 1)
                if isinstance(failure, RuntimeError):
                    self.assertIsInstance(result.exception, RuntimeError)

    def test_rewind_reports_unsupported_cross_process_without_side_effects(self) -> None:
        from my_agent.session import Session

        session = Session.new(self.root / "sessions", "keep me")
        session.append({"role": "user", "content": "hello"})
        session.save()
        note = self.root / "note.txt"
        note.write_text("before\n", encoding="utf-8")
        with mock.patch("my_agent.graph.Agent") as agent_cls:
            result = self.runner.invoke(app, ["rewind"])
        self.assertEqual(result.exit_code, 2, result.output)
        output = result.output.lower()
        self.assertIn("unsupported", output)
        self.assertIn("ember undo", output)
        self.assertIn("/rewind", output)
        agent_cls.assert_not_called()
        self.assertEqual(note.read_text(encoding="utf-8"), "before\n")
        loaded = Session.load(self.root / "sessions", session.id)
        self.assertEqual([item["content"] for item in loaded.messages],
                         ["hello"])


if __name__ == "__main__":
    unittest.main()
