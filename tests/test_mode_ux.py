"""Mode UX regressions for effective read-only, launch denies, and normal build."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from my_agent.config import Config
from my_agent.tools.registry import ToolContext, get as get_tool
from my_agent.tui import AgentApp


class ModeUxTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self, **kwargs) -> Config:
        base = dict(
            workdir=self.root, session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            mcp_config=self.root / "mcp.json",
            custom_models_file=self.root / "custom_models.json",
            keymap_file=self.root / "keymap.json",
            log_file=str(self.root / "logs" / "ember.log"),
            autonomy_mode="auto", auto_compact=False, toolsets={"core"},
            tracing=False, calibrate_effort=False, background_tasks=False,
            subagent_timeout=10, subagent_max_depth=2,
        )
        base.update(kwargs)
        return Config(**base)

    def run_app(self, cfg: Config, scenario) -> None:
        async def wrapper() -> None:
            app = AgentApp(cfg)
            async with app.run_test(size=(48, 24)) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    def test_actual_read_only_stays_labeled_and_build_notice_is_truthful(self) -> None:
        cfg = self.config(read_only_tools=True, deny_tools={"terminal"})

        async def scenario(app, pilot):
            self.assertIn("Read-only", app.query_one("#footer").render().plain)
            app._set_landing(False)
            app._on_event("context", {"used": 1, "budget": 100000,
                                      "percent": 0.001})
            await pilot.pause()
            self.assertEqual(app._mode()[0], "read-only")
            self.assertEqual(app._footer_mode_label(), "read-only")
            self.assertIn("read-only",
                          app.query_one("#footer").render().plain)
            badge = app._sidebar_text().plain
            self.assertIn("build", badge)
            self.assertIn("(read-only)", badge)

            app._command("/plan")
            await pilot.pause()
            self.assertTrue(app.config.read_only_tools)
            app._command("/build")
            await pilot.pause()

            history = "\n".join(app._history)
            self.assertIn("build mode — read-only tools enabled", history)
            self.assertIn("terminal denied", history)
            self.assertNotIn("all tools enabled", history)
            self.assertTrue(app.config.read_only_tools)
            self.assertIn("terminal", app.config.deny_tools)
            self.assertIn("terminal", app.agent.runtime.deny_tools)
            self.assertEqual(app._mode()[0], "read-only")
            self.assertEqual(app._footer_mode_label(), "read-only")
            self.assertNotIn("auto",
                             app.query_one("#footer").render().plain.splitlines()[1])
            badge = app._sidebar_text().plain
            self.assertIn("build", badge)
            self.assertIn("(read-only)", badge)

            tool = get_tool("write_file")
            self.assertIsNotNone(tool)
            decision = app.policy.check(
                tool, {"path": "x.txt", "content": "x"},
                ToolContext(config=app.config, ask_user=None))
            self.assertFalse(decision.allowed)
            self.assertIn("read-only", decision.reason)

        self.run_app(cfg, scenario)

    def test_launch_deny_preserved_and_build_notice_does_not_claim_all_tools(self) -> None:
        cfg = self.config(deny_tools={"terminal"})

        async def scenario(app, pilot):
            self.assertIn("Auto", app.query_one("#footer").render().plain)
            app._set_landing(False)
            app._on_event("context", {"used": 1, "budget": 100000,
                                      "percent": 0.001})
            await pilot.pause()
            app._command("/plan")
            await pilot.pause()
            app._command("/build")
            await pilot.pause()

            history = "\n".join(app._history)
            self.assertIn("build mode — tools enabled", history)
            self.assertIn("terminal denied", history)
            self.assertNotIn("all tools enabled", history)
            self.assertFalse(app.config.read_only_tools)
            self.assertEqual(app.config.deny_tools, {"terminal"})
            self.assertEqual(app.agent.runtime.deny_tools, ("terminal",))
            self.assertEqual(app._mode()[0], "auto")
            self.assertEqual(app._footer_mode_label(), "auto")
            self.assertIn("auto",
                          app.query_one("#footer").render().plain.splitlines()[1])
            badge = app._sidebar_text().plain
            self.assertIn("build", badge)
            self.assertNotIn("(read-only)", badge)

            tool = get_tool("terminal")
            self.assertIsNotNone(tool)
            decision = app.policy.check(
                tool, {"command": "echo hi"},
                ToolContext(config=app.config, ask_user=None))
            self.assertFalse(decision.allowed)
            self.assertIn("DENY_TOOLS", decision.reason)

        self.run_app(cfg, scenario)

    def test_normal_build_restores_all_tools_and_auto_label(self) -> None:
        cfg = self.config()

        async def scenario(app, pilot):
            self.assertIn("Auto", app.query_one("#footer").render().plain)
            app._set_landing(False)
            app._on_event("context", {"used": 1, "budget": 100000,
                                      "percent": 0.001})
            await pilot.pause()
            app._command("/plan")
            await pilot.pause()
            app._command("/build")
            await pilot.pause()

            history = "\n".join(app._history)
            self.assertIn("build mode — all tools enabled", history)
            self.assertFalse(app.config.read_only_tools)
            self.assertEqual(set(app.config.deny_tools), set())
            self.assertEqual(app._mode()[0], "auto")
            self.assertEqual(app._footer_mode_label(), "auto")
            self.assertIn("auto",
                          app.query_one("#footer").render().plain.splitlines()[1])
            badge = app._sidebar_text().plain
            self.assertIn("build", badge)
            self.assertNotIn("(read-only)", badge)

        self.run_app(cfg, scenario)


if __name__ == "__main__":
    unittest.main()
