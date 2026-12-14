"""Fail-closed behavior for host subprocesses in required isolation mode."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from my_agent.config import Config
from my_agent.formatter import format_file
from my_agent.graph import Agent
from my_agent.sandbox import Capabilities, _probe_required, describe, wrap
from my_agent.tools.builtin import terminal
from my_agent.tools.registry import ToolContext
from my_agent.verify import run as verify
from my_agent.worktrees import WorktreeError
from tests.test_deterministic import ScriptedLLM


class RequiredSandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "workspace"
        self.config = Config(
            workdir=self.root, session_dir=self.root / "sessions",
            context_dump_dir=self.root / "context", mcp_config=self.root / "mcp.json",
            memory_file=self.root / "memory.json", goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json", sandbox="required",
            model="openai/fixture", api_key="fixture", fallback_models=[],
            background_tasks=False, checkpoints=False, tracing=False, structural_shell=False,
        )
        self.addCleanup(_probe_required.cache_clear)

    def test_unavailable_isolation_blocks_terminal_and_verification(self) -> None:
        with (patch("my_agent.sandbox.detect", return_value=Capabilities("", "", "", "limits")),
              patch("my_agent.tools.builtin._run_with_cancel") as command,
              patch("my_agent.verify.run_foreground") as checker):
            self.assertIn("could not be verified",
                          json.loads(terminal(ToolContext(config=self.config), "echo check"))["error"])
            result = verify("echo check", self.root, sandbox="required")
            self.assertEqual(result.status, "blocked")
            self.assertIn("Blocked:", describe(required_workdir=self.root))
            command.assert_not_called()
            checker.assert_not_called()

    def test_a_probe_must_verify_all_required_namespaces(self) -> None:
        binary = self.root.parent / "bwrap"
        binary.write_text("fixture", encoding="utf-8")
        caps = Capabilities(str(binary), "", "", "bwrap")
        parent = {"mnt": "mnt:[1]", "pid": "pid:[2]", "net": "net:[3]"}
        real_readlink = os.readlink

        def readlink(path, *args, **kwargs):
            if str(path).startswith("/proc/self/ns/"):
                return parent[str(path).rsplit("/", 1)[-1]]
            return real_readlink(path, *args, **kwargs)

        with (patch("my_agent.sandbox.os.readlink", side_effect=readlink),
              patch("my_agent.sandbox.subprocess.run",
                    return_value=SimpleNamespace(returncode=0, stdout="mnt:[4]\npid:[5]\nnet:[3]\n")
                    ) as probe):
            # A successful exit with the host's network namespace isn't enough.
            self.assertEqual(wrap("echo check", self.root, caps, required=True), ([], "blocked"))
            _probe_required.cache_clear()
            probe.return_value.stdout = "mnt:[4]\npid:[5]\nnet:[6]\n"
            argv, mode = wrap("echo check", self.root, caps, required=True)
            self.assertEqual(mode, "bwrap")
            self.assertIn("--unshare-net", argv)
            self.assertIn("--cap-drop", argv)
            self.assertEqual(argv[-1], "echo check")
            self.assertNotIn("echo check", probe.call_args.args[0])

    def test_host_formatter_mcp_and_git_worktree_mutations_are_blocked(self) -> None:
        path = self.root / "answer.py"
        path.write_text("answer = 42\n", encoding="utf-8")
        self.config.mcp_config.write_text(
            '{"mcpServers":{"fixture":{"command":"fixture-mcp"}}}', encoding="utf-8")
        with (patch("my_agent.mcp.StdioTransport") as stdio,
              patch("my_agent.formatter.run_foreground") as formatter):
            agent = Agent(self.config)
            self.addCleanup(agent.close)
            agent.mcp.reconnect_all()
            self.assertIn("kernel isolation", agent.mcp.errors["fixture"])
            self.assertIn("disabled", format_file(path, self.config)["skipped"])
            formatter.assert_not_called()
            with self.assertRaises(WorktreeError):
                agent.worktrees.create("fixture")
            with self.assertRaises(WorktreeError):
                agent.worktrees.remove("fixture")
            stdio.assert_not_called()
            formatter.assert_not_called()

    def test_provider_auth_error_never_runs_host_refresh_command(self) -> None:
        self.config.credential_refresh_command = "echo refresh"
        agent = Agent(self.config)
        self.addCleanup(agent.close)
        agent.llm.close()
        llm = agent.llm = agent.context.llm = ScriptedLLM([])
        with (patch.object(llm, "ask", side_effect=RuntimeError("401 Unauthorized")),
              patch("my_agent.graph.subprocess.run") as run):
            with self.assertRaisesRegex(RuntimeError, "401"):
                agent._ask([], [], None, None)
            run.assert_not_called()
