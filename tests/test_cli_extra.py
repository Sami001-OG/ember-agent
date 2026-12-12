"""Broader CLI command smoke tests (offline)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from my_agent.cli import app
from my_agent.config import Config
from my_agent.llm import ChatResponse
from my_agent.session import Session


class CLIExtraTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = Config(
            workdir=self.root, session_dir=self.root / "sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            context_dump_dir=self.root / "dumps",
            custom_models_file=self.root / "custom_models.json",
        )
        self.runner = CliRunner()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def invoke(self, *args: str):
        with mock.patch("my_agent.cli.load_config", lambda: self.cfg):
            return self.runner.invoke(app, list(args))

    def test_tool_help_and_config_commands(self) -> None:
        for args in (["tools"], ["config"], ["skills"], ["context"], ["mcp"],
                     ["timeout"], ["undo", "--list"], ["sessions"]):
            with self.subTest(args=args):
                result = self.invoke(*args)
                self.assertEqual(result.exit_code, 0, result.output)

    def test_models_command_offline(self) -> None:
        with mock.patch("my_agent.models.ModelCatalog.ensure", lambda *a, **k: None):
            result = self.invoke("models")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("provider", result.output)

    def test_memory_and_goal_round_trip(self) -> None:
        result = self.invoke("memory", "add", "favorite color is purple")
        self.assertEqual(result.exit_code, 0, result.output)
        result = self.invoke("memory", "list")
        self.assertIn("purple", result.output)

        result = self.invoke("goal", "ship the release")
        self.assertEqual(result.exit_code, 0, result.output)
        result = self.invoke("goal")
        self.assertIn("ship the release", result.output)
        result = self.invoke("goal", "--status", "complete")
        self.assertEqual(result.exit_code, 0, result.output)

    def test_export_session_and_stats(self) -> None:
        session = Session.new(self.cfg.session_dir, "export")
        session.append({"role": "user", "content": "hello"})
        result = self.invoke("export-session", session.id, "--format", "json",
                             "--redact")
        self.assertIn(result.exit_code, {0, 1})
        target = self.root / "export.jsonl"
        result = self.invoke("export-session", session.id, "--format", "jsonl",
                             "--output", str(target))
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(json.loads(target.read_text().splitlines()[0])["type"],
                         "session")
        result = self.invoke("stats", "--json")
        self.assertEqual(result.exit_code, 0, result.output)
        report = json.loads(result.output[result.output.index("{"):])
        self.assertIn("totals", report)

    def test_sessions_prune_keeps_requested_count(self) -> None:
        for index in range(3):
            session = Session.new(self.cfg.session_dir, f"old {index}")
            session.append({"role": "user", "content": f"message {index}"})
        result = self.invoke("sessions", "--prune", "--keep", "1")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(len(Session.list(self.cfg.session_dir)), 1)

    def test_turn_result_line_reports_model_time_and_rate(self) -> None:
        import io
        from rich.console import Console
        import my_agent.cli as cli

        buffer = io.StringIO()
        original = cli.console
        cli.console = Console(file=buffer, force_terminal=False, width=200)
        try:
            emit = cli._emitter({"yes": False})
            emit("turn_result", {
                "outcome": "complete", "verification": "passed",
                "model": "openai/gpt-4.1", "duration": 2.5,
                "tokens_per_second": 120.0,
            })
        finally:
            cli.console = original
        text = buffer.getvalue()
        self.assertIn("openai/gpt-4.1", text)
        self.assertIn("2.5s", text)
        self.assertIn("120.0 tok/s", text)

    def test_doctor_offline(self) -> None:
        with mock.patch("my_agent.llm.LLM.ask",
                        return_value=ChatResponse(content="OK")):
            result = self.invoke("doctor")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("sandbox", result.output.lower())

    def test_doctor_offline_flag_skips_provider_setup(self) -> None:
        with (mock.patch("my_agent.models.ModelCatalog.configured") as configured,
              mock.patch("my_agent.llm.LLM") as llm):
            result = self.invoke("doctor", "--offline")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("not checked (--offline)", result.output)
        configured.assert_not_called()
        llm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
