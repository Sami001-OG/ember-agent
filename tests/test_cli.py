"""CLI surface tests: commands must run, report JSON and never leak secrets."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

from typer.testing import CliRunner

from my_agent.cli import app
from my_agent.config import Config

SECRET = "nvapi-" + "0123456789" * 3


class CLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env = {
            "AGENT_WORKDIR": str(self.root),
            "AGENT_SESSION_DIR": str(self.root / "sessions"),
            "AGENT_STATE_DIR": str(self.root / "state"),
            "AGENT_MEMORY_FILE": str(self.root / "memory.json"),
            "AGENT_GOALS_FILE": str(self.root / "goals.json"),
            "NIM_API_KEY": SECRET,
            "TOKENROUTER_API_KEY": SECRET,
            "OPENAI_API_KEY": SECRET,
            "EMBER_AUTH_FILE": str(self.root / "auth.json"),
            "NO_COLOR": "1",
            "COLUMNS": "100",
        }
        self.runner = CliRunner()
        self.cfg = Config(
            workdir=self.root, session_dir=self.root / "sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            context_dump_dir=self.root / "dumps",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _invoke(self, *args: str, input: str | None = None):
        with mock.patch.dict(os.environ, self.env, clear=False), \
                mock.patch("my_agent.cli.load_config", lambda: self.cfg), \
                mock.patch("my_agent.config.load_config", lambda: self.cfg):
            return self.runner.invoke(app, list(args), input=input)

    def test_help_lists_primary_commands(self) -> None:
        result = self._invoke("--help")
        self.assertEqual(result.exit_code, 0, result.output)
        for command in ("run", "chat", "tools", "config", "stats", "doctor"):
            self.assertIn(command, result.output)

    def test_tools_lists_registered_tools(self) -> None:
        result = self._invoke("tools")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("read_file", result.output)
        self.assertIn("terminal", result.output)

    def test_config_is_json_and_never_prints_keys(self) -> None:
        result = self._invoke("config")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertNotIn(SECRET, result.output)
        self.assertNotIn(SECRET[:12], result.output)
        payload = json.loads(result.output[result.output.index("{"):])
        self.assertIn("model", payload)
        self.assertIsInstance(payload["provider_key_set"], bool)
        self.assertEqual(payload["workdir"], str(self.root))

    def test_stats_json_on_empty_ledger(self) -> None:
        result = self._invoke("stats", "--json")
        self.assertEqual(result.exit_code, 0, result.output)
        report = json.loads(result.output[result.output.index("{"):])
        self.assertIn("totals", report)
        self.assertIn("models", report)
        self.assertIn("variance", report)

    def test_run_stream_and_json_summaries(self) -> None:
        from types import SimpleNamespace

        def invoke(goal, ask_user=None, emit=None):
            emit("step", {"step": 1, "max": 3})
            emit("delta", {"text": "Partial answer"})
            emit("context", {"percent": 3.0, "offloaded": 0, "collapsed": 0})
            emit("status", {"text": "Finished"})
            emit("final", {"text": "Result"})
        agent = SimpleNamespace(run=invoke, steps=1, total_usage={"total_tokens": 30},
                                outcome="complete")
        with mock.patch("my_agent.graph.Agent", return_value=agent):
            result = self._invoke("run", "-a", "auto", "ordinary request")
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("Partial answer", result.output)
            self.assertIn("30 tokens", result.output)
            agent.outcome = "blocked"
            result = self._invoke("run", "-a", "auto", "--format", "json",
                                  "ordinary request")
            self.assertEqual(result.exit_code, 2, result.output)
            rows = [json.loads(line) for line in result.output.splitlines()]
            self.assertEqual(rows[-1]["type"], "summary")
            self.assertEqual(rows[-1]["outcome"], "blocked")
            agent.outcome = "cancelled"
            self.assertEqual(self._invoke(
                "run", "-a", "auto", "--format", "json", "request").exit_code, 3)

    def test_headless_run_requires_an_approval_channel_before_any_model_call(self) -> None:
        with mock.patch("my_agent.graph.Agent") as agent:
            result = self._invoke("run", "ordinary request")
            agent.assert_not_called()
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("no interactive approval channel", result.output)
        self.assertIn("--mode auto", result.output)

    def test_stats_archives_closed_segments_and_reads_them(self) -> None:
        active = Path(self.env["AGENT_STATE_DIR"]) / "usage-closed.jsonl"
        active.parent.mkdir(parents=True)
        active.write_text('{"session":"legacy","model":"old","prompt_tokens":4,"cost":0.007}\n')
        os.utime(active, (1, 1))
        dest = self.root / "archive"
        failure = self._invoke("stats", "--archive-before-days", "0")
        self.assertEqual(failure.exit_code, 2, failure.output)
        result = self._invoke("stats", "--archive-dir", str(dest), "--archive-before-days", "0")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("archived 1", result.output)
        self.assertTrue((dest / active.name).is_file())
        result = self._invoke("stats", "--json", "--archive-dir", str(dest), "--days", "0")
        rows = json.loads(result.output[result.output.index("{"):])
        self.assertEqual(rows["totals"]["legacy_cost"], 0.007)

    def test_local_management_commands(self) -> None:
        from my_agent.session import Session

        session = Session.new(self.cfg.session_dir, "cli test")
        session.append({"role": "user", "content": "hello"})
        session.save()
        from my_agent.memory import Memory
        from my_agent.usage_ledger import record_turn

        item = Memory(self.cfg.memory_file).add("temporary fact")
        record_turn(self.cfg, "s", "openai/gpt-4o",
                    {"prompt_tokens": 10, "completion_tokens": 2}, 1)
        commands = [
            ("memory", "remove", item), ("stats", "--days", "1"),
            ("skill", "--name", "code-review"),
            ("sessions",), ("memory", "add", "prefers tea"),
            ("memory", "list"), ("memory", "search", "--query", "tea"),
            ("skills",), ("skill", "--action", "list"),
            ("undo", "--list"), ("goal", "ship it"), ("goal",),
            ("goal", "--status", "pause"), ("goal", "--status", "clear"),
            ("worktree", "list"),
            ("trajectory", str(self.root / "trajectory.json")),
            ("timeout",), ("custom-model", "list"), ("export-session",),
            ("stats", "--days", "1"), ("disconnect", "nim"),
        ]
        for args in commands:
            with self.subTest(command=args):
                result = self._invoke(*args)
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertNotIn("Traceback", result.output)
        self.assertTrue((self.root / "trajectory.json").exists())

    def test_connect_and_custom_model_flows(self) -> None:
        listing = self._invoke("connect")
        self.assertEqual(listing.exit_code, 0, listing.output)
        self.assertIn("nim", listing.output)
        unknown = self._invoke("connect", "does-not-exist")
        self.assertEqual(unknown.exit_code, 2, unknown.output)

        with mock.patch("my_agent.models.probe_models",
                        return_value=["live-model"]):
            connected = self._invoke("connect", "nim", input="test-key\n")
        self.assertEqual(connected.exit_code, 0, connected.output)
        self.assertIn("connected", connected.output)
        self.assertNotIn("test-key", connected.output)

        with mock.patch("my_agent.models.probe_models",
                        return_value=["custom-model"]):
            custom = self._invoke(
                "connect", "custom",
                input="https://example.test/v1\ncustom-key\n")
        self.assertEqual(custom.exit_code, 0, custom.output)
        self.assertIn("connected", custom.output)

        from types import SimpleNamespace as NS

        with mock.patch("my_agent.models.ModelCatalog.refresh",
                        return_value={}), \
                mock.patch("my_agent.models.ModelCatalog.choices",
                           return_value=[NS(model="ollama/live")]):
            local = self._invoke("connect", "ollama")
        self.assertEqual(local.exit_code, 0, local.output)
        self.assertIn("local provider", local.output)

        added = self._invoke("custom-model", "add", "demo",
                             "https://example.test/v1")
        self.assertEqual(added.exit_code, 0, added.output)
        listed = self._invoke("custom-model", "list")
        self.assertIn("demo", listed.output)
        with mock.patch("my_agent.providers.ProviderCatalog.fetch",
                        return_value=(["one"], "")):
            fetched = self._invoke("custom-model", "fetch", "demo")
        self.assertEqual(fetched.exit_code, 0, fetched.output)
        removed = self._invoke("custom-model", "remove", "demo")
        self.assertIn("removed", removed.output)

    def test_reports_traces_and_exports(self) -> None:
        from my_agent.session import Session

        session = Session.new(self.cfg.session_dir, "export me")
        session.append({"role": "user", "content": "hello"})
        session.save()
        trace = self.cfg.session_dir / f"{session.id}.trace.jsonl"
        trace.write_text(json.dumps({
            "type": "model", "prompt_tokens": 10, "duration": 0.1}) + "\n")
        self.cfg.mcp_config = self.root / "none.json"
        self.cfg._no_mcp = True  # type: ignore[attr-defined]
        self.cfg.background_tasks = False

        stats = self._invoke("trajectory", "--stats")
        self.assertEqual(stats.exit_code, 0, stats.output)
        self.assertIn("model_calls", stats.output)
        exported = self._invoke("export-session", "--format", "md")
        self.assertEqual(exported.exit_code, 0, exported.output)
        self._invoke("export-session", "--format", "html")
        self._invoke("export-session", "--format", "json", "--raw")
        bad = self._invoke("export-session", "--format", "xml")
        self.assertNotEqual(bad.exit_code, 0)

        with mock.patch("my_agent.cli.load_config", lambda: self.cfg), \
                mock.patch("my_agent.config.load_config", lambda: self.cfg):
            mcp = self.runner.invoke(app, ["mcp"])
        self.assertEqual(mcp.exit_code, 0, mcp.output)
        self.assertIn("no MCP servers", mcp.output)
        context = self._invoke("context")
        self.assertEqual(context.exit_code, 0, context.output)
        self.assertIn("context_window_setting", context.output)

        with mock.patch("my_agent.graph.LLM.ask",
                        return_value=SimpleNamespace(content="OK")):
            doctor = self._invoke("doctor")
        self.assertEqual(doctor.exit_code, 0, doctor.output)
        self.assertIn("connectivity", doctor.output)

    def test_worktree_and_undo_cli(self) -> None:
        import subprocess

        from my_agent.checkpoint import CheckpointStore

        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.email=t@example.com",
                        "-c", "user.name=T", "commit", "--allow-empty",
                        "-q", "-m", "init"], cwd=self.root, check=True)
        created = self._invoke("worktree", "create", "lane")
        self.assertEqual(created.exit_code, 0, created.output)
        listed = self._invoke("worktree", "list")
        self.assertIn("lane", listed.output)
        removed = self._invoke("worktree", "remove", "lane")
        self.assertEqual(removed.exit_code, 0, removed.output)

        path = self.root / "note.txt"
        path.write_text("before\n")
        store = CheckpointStore(self.root)
        store.capture_workspace("edit")
        path.write_text("after\n")
        restored = self._invoke("undo")
        self.assertEqual(restored.exit_code, 0, restored.output)
        self.assertEqual(path.read_text(), "before\n")

    def test_error_and_empty_paths(self) -> None:
        self.assertIn("no sessions", self._invoke("trajectory").output)
        self.assertIn("no execution trace",
                      self._invoke("trajectory", "--stats").output)
        self.assertIn("no session", self._invoke("export-session").output)
        self.assertIn("No session", self._invoke(
            "export-session", "missing").output)
        self.assertIn("no matching memory",
                      self._invoke("memory", "remove", "missing").output)
        self.assertIn("no matches",
                      self._invoke("memory", "search", "missing").output)
        self.assertIn("no such", self._invoke("custom-model", "remove", "x").output)
        self.assertIn("usage", self._invoke("custom-model", "add").output)
        self.assertIn("no goal", self._invoke("goal").output)
        self.assertIn("not a git repository",
                      self._invoke("worktree", "create").output)
        bad_status = self._invoke("goal", "--status", "bogus")
        self.assertEqual(bad_status.exit_code, 0, bad_status.output)
        no_key = self._invoke("connect", "custom", input="ftp://bad\n")
        self.assertEqual(no_key.exit_code, 2, no_key.output)

        with mock.patch("my_agent.models.ModelCatalog.refresh",
                        return_value={"nim": "offline"}):
            refreshed = self._invoke("models", "--refresh")
        self.assertIn("offline", refreshed.output)

        with mock.patch("my_agent.skills.SkillRegistry.list", return_value=[]):
            empty_skills = self._invoke("skills")
        self.assertIn("no skills", empty_skills.output)

        with mock.patch.object(
                __import__("my_agent.mcp", fromlist=["MCPManager"]).MCPManager,
                "status", return_value=[{
                    "server": "demo", "connected": True, "enabled": True,
                    "tools": 1, "error": ""}]), \
                mock.patch.object(
                    __import__("my_agent.mcp", fromlist=["MCPManager"]).MCPManager,
                    "connect_all", return_value=None), \
                mock.patch.object(
                    __import__("my_agent.mcp", fromlist=["MCPManager"]).MCPManager,
                    "close", return_value=None):
            mcp = self._invoke("mcp")
        self.assertEqual(mcp.exit_code, 0, mcp.output)
        self.assertIn("demo", mcp.output)

        with mock.patch("my_agent.graph.LLM.ask",
                        side_effect=RuntimeError("offline")):
            failed = self._invoke("doctor")
        self.assertEqual(failed.exit_code, 0, failed.output)
        self.assertIn("failed", failed.output)

    def test_models_lists_only_bundled_models_until_connected(self) -> None:
        with mock.patch("my_agent.models.probe_models", return_value=["test-model"]):
            result = self._invoke("models")
        self.assertEqual(result.exit_code, 0, result.output)
        # The table wraps long model ids across lines; assert the
        # fragments that stay on one line (full ids are covered by
        # ModelCatalog.choices() tests in test_models).
        self.assertIn("nemotron-3.5-lightnin", result.output)
        self.assertIn("nemotron-3-ultra-550b", result.output)
        self.assertIn("opencode-zen", result.output)
        self.assertIn("deepseek-v4.1-flash-free", result.output)
        self.assertNotIn("test-model", result.output)
        result = self._invoke("connect")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("NVIDIA NIM", result.output)
        self.assertIn("not connected", result.output)

    def test_sessions_and_models_do_not_crash(self) -> None:
        for command in ("sessions", "models"):
            with self.subTest(command=command), mock.patch(
                    "my_agent.models.probe_models", return_value=["test-model"]):
                result = self._invoke(command)
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertNotIn(SECRET, result.output)

    def test_unconnected_model_is_rejected_before_running(self) -> None:
        result = self._invoke("run", "-m", "gpt", "hello")
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("not available", result.output)
        self.assertIn("connect", result.output)

    def test_doctor_does_not_infer_with_an_unconnected_model(self) -> None:
        self.cfg.model = "openai/gpt-4.1"
        with mock.patch("my_agent.llm.LLM.ask") as ask:
            result = self._invoke("doctor")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("blocked", result.output)
        self.assertIn("not available", result.output)
        ask.assert_not_called()

    def test_trajectory_stats_reads_a_trace(self) -> None:
        (self.root / "sessions").mkdir(exist_ok=True)
        trace = self.root / "sessions" / "session.trace.jsonl"
        trace.write_text(json.dumps({"type": "model", "step": 1,
                                     "duration": 0.2, "retries": 1}) + "\n",
                         encoding="utf-8")
        result = self._invoke("trajectory", str(trace), "--stats")
        self.assertEqual(result.exit_code, 0, result.output)
        report = json.loads(result.output[result.output.index("{"):])
        self.assertEqual(report["model_calls"], 1)
        self.assertEqual(report["retries"], 1)

    def test_mcp_status_without_config(self) -> None:
        result = self._invoke("mcp")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertNotIn(SECRET, result.output)


if __name__ == "__main__":
    unittest.main()
