"""Permission modes and the explicit skip-permissions flag."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from my_agent.config import Config, load_config
from my_agent.policy import PolicyGate
from my_agent.tools.registry import Tool, ToolContext


def tool(name: str = "write_file", risk: str = "medium") -> Tool:
    return Tool(name=name, description="", parameters={},
                handler=lambda *a, **k: "ok", risk=risk)


class SkipPermissionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self, **kwargs) -> Config:
        values = dict(workdir=self.root, session_dir=self.root / ".sessions",
                      memory_file=self.root / "memory.json",
                      permissions_file=self.root / "permissions.json",
                      context_dump_dir=self.root / ".dumps")
        values.update(kwargs)
        return Config(**values)

    def test_env_flag_sets_auto_mode(self) -> None:
        with mock.patch.dict(os.environ, {"EMBER_SKIP_PERMISSIONS": "1"}):
            cfg = load_config()
        self.assertTrue(cfg.dangerously_skip_permissions)
        self.assertEqual(cfg.autonomy_mode, "auto")

    def test_flag_outranks_explicit_mode(self) -> None:
        cfg = self.config(dangerously_skip_permissions=True)
        forced = cfg.overridden(autonomy_mode="approval")
        self.assertEqual(forced.autonomy_mode, "auto")

    def test_policy_does_not_ask_when_flag_is_set(self) -> None:
        cfg = self.config(dangerously_skip_permissions=True)
        gate = PolicyGate(cfg)
        asked: list[str] = []
        ctx = ToolContext(config=cfg, ask_user=lambda q, o: asked.append(q) or "d")
        decision = gate.check(tool(), {"path": "x.py", "content": "x"}, ctx)
        self.assertTrue(decision.allowed)
        self.assertIn("skipped", decision.reason)
        self.assertEqual(asked, [])

    def test_explicit_denies_still_apply(self) -> None:
        cfg = self.config(dangerously_skip_permissions=True,
                          deny_tools={"write_file"})
        gate = PolicyGate(cfg)
        decision = gate.check(tool(), {"path": "x.py", "content": "x"},
                              ToolContext(config=cfg, ask_user=None))
        self.assertFalse(decision.allowed)
        self.assertIn("DENY_TOOLS", decision.reason)

    def test_hardline_still_blocks(self) -> None:
        cfg = self.config(dangerously_skip_permissions=True)
        gate = PolicyGate(cfg)
        decision = gate.check(tool("terminal", "high"),
                              {"command": "rm -rf /"}, ToolContext(config=cfg))
        self.assertFalse(decision.allowed)

    def test_cli_prompt_distinguishes_question_from_permission(self) -> None:
        from my_agent.cli import _plain_ask

        with mock.patch("builtins.input", return_value="Alice"):
            self.assertEqual(_plain_ask("Which name?", ["Alice", "Bob"]), "Alice")
        with mock.patch("builtins.input", return_value=""):
            self.assertEqual(_plain_ask("Permission: Write files\nTool: write_file"),
                             "d")
        with mock.patch("builtins.input", return_value=""):
            self.assertEqual(_plain_ask("Which name?", []), "")

    def test_main_strips_the_flag_before_dispatch(self) -> None:
        from my_agent import main

        with mock.patch.object(sys, "argv", ["ember", "--dangerously-skip-permissions"]), \
                mock.patch("my_agent.tui.run_tui") as run, \
                mock.patch.dict(os.environ, {"EMBER_SKIP_PERMISSIONS": ""},
                                clear=False):
            main.main()
            self.assertEqual(os.environ.get("EMBER_SKIP_PERMISSIONS"), "1")
        run.assert_called_once()
        self.assertNotIn("--dangerously-skip-permissions", sys.argv)


if __name__ == "__main__":
    unittest.main()
