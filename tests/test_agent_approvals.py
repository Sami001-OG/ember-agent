"""Concurrency and shutdown behavior of inline agent approvals."""

from __future__ import annotations

import asyncio
import tempfile
import threading
import time
import unittest
from pathlib import Path

from my_agent.config import Config
from my_agent.tui import AgentApp
from my_agent.ui.approval import PermissionBar
from my_agent.ui.widgets import Composer


class AgentApprovalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self) -> Config:
        return Config(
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
            subagent_timeout=10)

    def run_app(self, scenario, size=(80, 24)) -> None:
        async def wrapper() -> None:
            app = AgentApp(self.config())
            async with app.run_test(size=size) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    async def wait_for(self, pilot, predicate, message: str) -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if predicate():
                return
            await pilot.pause(0.01)
        self.fail(message)

    def test_concurrent_approvals_serialize_and_keep_own_answers(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            bar = app.query_one("#permission", PermissionBar)
            title = bar.query_one("#permission-title")
            results: dict[str, str] = {}
            errors: list[BaseException] = []

            def ask(key: str, question: str) -> None:
                try:
                    results[key] = app._thread_ask(question, None)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            first = threading.Thread(
                target=ask,
                args=("first", "Permission: First action\nTool: terminal\n"
                                "Target: one"),
                daemon=True)
            first.start()
            await self.wait_for(
                pilot, lambda: bar.has_class("visible"), "first prompt shown")
            self.assertIn("First action", title.render().plain)
            self.assertTrue(app.query_one("#prompt", Composer).disabled)

            second = threading.Thread(
                target=ask,
                args=("second", "Permission: Second action\nTool: terminal\n"
                                 "Target: two"),
                daemon=True)
            second.start()
            # Let the second worker reach the approval lock; it must wait
            # without overwriting the pending first request.
            await pilot.pause(0.05)
            self.assertTrue(second.is_alive())
            self.assertEqual(results, {})
            self.assertIn("First action", title.render().plain)
            self.assertNotIn("Second action", title.render().plain)

            await pilot.press("d")
            await asyncio.to_thread(first.join, 2)
            self.assertFalse(first.is_alive())
            self.assertEqual(results.get("first"), "d")

            await self.wait_for(
                pilot,
                lambda: (bar.has_class("visible")
                         and "Second action" in title.render().plain),
                "second prompt shown after first resolved")
            self.assertNotIn("second", results)
            await pilot.press("a")
            await asyncio.to_thread(second.join, 2)
            self.assertFalse(second.is_alive())
            self.assertEqual(results.get("second"), "a")
            self.assertEqual(errors, [])
            self.assertFalse(bar.has_class("visible"))
            self.assertFalse(app.query_one("#prompt", Composer).disabled)

        self.run_app(scenario)

    def test_closing_denies_active_and_queued_approvals(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            bar = app.query_one("#permission", PermissionBar)
            results: dict[str, str] = {}
            errors: list[BaseException] = []
            second_started = threading.Event()

            def ask(key: str, question: str, started=None) -> None:
                if started is not None:
                    started.set()
                try:
                    results[key] = app._thread_ask(question, None)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            first = threading.Thread(
                target=ask,
                args=("first", "Permission: First action\nTool: terminal",
                      None),
                daemon=True)
            first.start()
            await self.wait_for(
                pilot, lambda: bar.has_class("visible"), "first prompt shown")
            second = threading.Thread(
                target=ask,
                args=("second", "Permission: Second action\nTool: terminal",
                      second_started),
                daemon=True)
            second.start()
            await self.wait_for(
                pilot, second_started.is_set, "second worker started")
            await pilot.pause(0.05)

            # Simulate unmount/close: pending waiters must fail closed.
            # Only clear the liveness event; Textual teardown owns _closing.
            app._alive.clear()
            try:
                await asyncio.to_thread(first.join, 2)
                await asyncio.to_thread(second.join, 2)
                self.assertFalse(first.is_alive())
                self.assertFalse(second.is_alive())
                self.assertEqual(results.get("first"), "d")
                self.assertEqual(results.get("second"), "d")
                self.assertEqual(errors, [])
                self.assertEqual(
                    app._thread_ask("Permission: late", None), "d")
            finally:
                app._alive.set()

        self.run_app(scenario)

    def test_approval_timeout_still_denies(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app.config.approval_timeout = 1
            bar = app.query_one("#permission", PermissionBar)
            results: dict[str, str] = {}
            worker = threading.Thread(
                target=lambda: results.update(
                    value=app._thread_ask("Permission: Slow action", None)),
                daemon=True)
            worker.start()
            await self.wait_for(
                pilot, lambda: bar.has_class("visible"), "prompt shown")
            await asyncio.to_thread(worker.join, 3)
            self.assertFalse(worker.is_alive())
            self.assertEqual(results.get("value"), "d")
            self.assertFalse(bar.has_class("visible"))
            self.assertIn("approval timed out — denied",
                          "\n".join(app._history))

        self.run_app(scenario)


if __name__ == "__main__":
    unittest.main()
