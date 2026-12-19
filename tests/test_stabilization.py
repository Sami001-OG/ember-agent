"""Deterministic regressions for the final stabilization pass."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path
from types import SimpleNamespace

from my_agent.tasks import TaskManager


class DNSTests(unittest.TestCase):
    def test_resolve_happens_once_and_pins_public_address(self) -> None:
        from my_agent.tools.web import pin_url, validate_url

        answers = [(2, 1, 6, "", ("93.184.216.34", 443))]
        with mock.patch("my_agent.tools.web.socket.getaddrinfo",
                        return_value=answers) as lookup:
            pinned, host = pin_url("https://example.com/page")
        self.assertEqual(host, "example.com")
        self.assertIn("93.184.216.34", pinned)
        self.assertEqual(lookup.call_count, 1)

        with mock.patch("my_agent.tools.web.socket.getaddrinfo",
                        return_value=answers) as lookup:
            self.assertEqual(validate_url("https://example.com/"),
                             "https://example.com/")
        self.assertEqual(lookup.call_count, 1)

    def test_mixed_private_answer_is_rejected(self) -> None:
        from my_agent.tools.web import pin_url

        answers = [(2, 1, 6, "", ("93.184.216.34", 443)),
                   (2, 1, 6, "", ("10.0.0.5", 443))]
        with mock.patch("my_agent.tools.web.socket.getaddrinfo",
                        return_value=answers):
            with self.assertRaises(ValueError):
                pin_url("https://example.com/")

    def test_request_path_looks_up_the_host_only_once(self) -> None:
        from my_agent.tools.web import _request_following_checked_redirects

        import httpx

        answers = [(2, 1, 6, "", ("93.184.216.34", 443))]
        transport = httpx.MockTransport(lambda request: httpx.Response(200))
        with mock.patch("my_agent.tools.web.socket.getaddrinfo",
                        return_value=answers) as lookup, httpx.Client(transport=transport) as client:
            response = _request_following_checked_redirects(client, "GET", "https://example.com/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(lookup.call_count, 1)


class SessionIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_repeated_message_survives_crash_recovery(self) -> None:
        from my_agent.session import Session

        session = Session.new(self.root, "repeat")
        session.append({"role": "user", "content": "same"})
        session.append({"role": "user", "content": "same"})
        session.append({"role": "user", "content": "tail"})
        session.save()
        # A legitimate repeat arrives after the snapshot boundary. Suffix
        # matching used to discard it as a duplicate of the snapshot.
        session.append({"role": "user", "content": "same"})

        loaded = Session.load(self.root, session.id)
        self.assertEqual([m["content"] for m in loaded.messages],
                         ["same", "same", "tail", "same"])
        self.assertEqual(Session.list(self.root)[0]["messages"], "4")

    def test_sequences_continue_after_compaction(self) -> None:
        from my_agent.session import Session

        session = Session.new(self.root, "seq")
        for index in range(25):
            session.append({"role": "user", "content": f"m{index}"})
        loaded = Session.load(self.root, session.id)
        self.assertEqual(len(loaded.messages), 25)
        self.assertEqual(loaded.log_seq, 25)
        loaded.append({"role": "user", "content": "next"})
        again = Session.load(self.root, loaded.id)
        self.assertEqual(again.messages[-1]["content"], "next")
        self.assertEqual(again.log_seq, 26)

    def test_legacy_snapshot_and_bare_log_rows_still_load(self) -> None:
        from my_agent.session import Session

        (self.root / "legacy.json").write_text(json.dumps({
            "id": "legacy", "title": "", "created": "", "updated": "",
            "todos": [], "messages": [{"role": "user", "content": "a"}],
        }), encoding="utf-8")
        (self.root / "legacy.jsonl").write_text(
            json.dumps({"role": "assistant", "content": "b"}) + "\n",
            encoding="utf-8")
        loaded = Session.load(self.root, "legacy")
        self.assertEqual([m["content"] for m in loaded.messages], ["a", "b"])
        self.assertEqual(Session.list(self.root)[0]["messages"], "2")
        # After an upgraded session compacts, old bare rows must not be
        # appended a second time.
        loaded.append({"role": "user", "content": "c"})
        loaded.save()
        loaded.append({"role": "user", "content": "d"})
        again = Session.load(self.root, "legacy")
        self.assertEqual([m["content"] for m in again.messages],
                         ["a", "b", "c", "d"])


class AsyncLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self):
        from my_agent.config import Config

        return Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            custom_models_file=self.root / "custom_models.json",
            autonomy_mode="auto", auto_compact=False, toolsets={"core"},
            tracing=False, calibrate_effort=False,
        )

    def test_unmounted_app_ignores_late_callbacks(self) -> None:
        from my_agent.tui import AgentApp

        async def scenario() -> None:
            with mock.patch.dict(os.environ, {
                    "EMBER_AUTH_FILE": str(self.root / "auth.json")}):
                app = AgentApp(self.config())
            called: list[str] = []
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                app._to_app(called.append, "alive")
                await pilot.pause()
                self.assertEqual(called, ["alive"])
            app._to_app(called.append, "late")
            spec = SimpleNamespace(name="X", id="x", env="", headers=None)
            app._provider_key_result(0, spec, "key", [], "")
            app._provider_models_result(0, spec, ["m"], "")
            self.assertEqual(called, ["alive"])

        asyncio.run(scenario())

    def test_stale_async_token_is_ignored(self) -> None:
        from my_agent.tui import AgentApp

        async def scenario() -> None:
            with mock.patch.dict(os.environ, {
                    "EMBER_AUTH_FILE": str(self.root / "auth.json")}):
                app = AgentApp(self.config())
                async with app.run_test(size=(80, 24)) as pilot:
                    await pilot.pause()
                    old = app._begin_async()
                    app._begin_async()
                    before = app.screen
                    spec = SimpleNamespace(name="X", id="x", env="",
                                           headers=None)
                    app._provider_models_result(old, spec, ["m"], "")
                    self.assertIs(app.screen, before)

        asyncio.run(scenario())


class ResourceBoundTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_tui_history_is_byte_bounded(self) -> None:
        from my_agent.tui import BoundedList

        history = BoundedList(10, max_chars=250)
        for _ in range(5):
            history.append("x" * 100)
        self.assertEqual(len(history), 2)
        self.assertEqual(history._chars, 200)
        history.clear()
        self.assertEqual(history._chars, 0)

    def test_process_log_collection_is_bounded_and_keeps_the_tail(self) -> None:
        from my_agent.tools.processes import ProcessManager

        # ProcessManager clamps the log cap to a 1 KiB minimum.
        manager = ProcessManager(self.root, max_log_bytes=1024,
                                 log_tail_bytes=256, max_buffer_bytes=512)
        entry = manager.start(
            "i=0; while [ $i -lt 2000 ]; do echo line-$i; i=$((i+1)); done")
        try:
            manager.wait(entry.id, timeout=10)
            output = manager.log(entry.id, 5000)
            self.assertIn("line-1999", output)
            self.assertNotIn("line-0\n", output)
            self.assertLessEqual(entry.log_path.stat().st_size, 1024)
            self.assertGreaterEqual(entry.rotations, 1)
        finally:
            manager.close()

    def test_trace_rotation_is_visible_and_not_silent(self) -> None:
        from my_agent.trajectory import TraceRecorder

        notices: list[str] = []
        recorder = TraceRecorder(self.root, "session", max_bytes=1024,
                                 notify=notices.append)
        for step in range(12):
            recorder.model(step, 100, {"prompt_tokens": 100}, 0.1)
        self.assertGreaterEqual(recorder.rotations, 1)
        self.assertTrue((self.root / "session.trace.jsonl.1").exists())
        self.assertIn("rotated", recorder.notice)
        self.assertTrue(notices)
        from my_agent.trajectory import analyze

        self.assertGreaterEqual(
            analyze(recorder.path)["model_calls"], 12)

    def test_task_admission_is_a_hard_limit(self) -> None:
        manager = TaskManager(lambda prompt: "ok", max_tasks=2)
        manager.tasks["a"] = SimpleNamespace(status="running")  # type: ignore[assignment]
        manager.tasks["b"] = SimpleNamespace(status="running")  # type: ignore[assignment]
        with self.assertRaises(RuntimeError):
            manager.submit("third")
        manager.tasks["a"].status = "done"
        task_id = manager.submit("reuses-finished-slot")
        self.assertTrue(task_id)
        manager.clear()


class CommandRegistryTests(unittest.TestCase):
    def test_registry_is_the_single_dispatch_source(self) -> None:
        from my_agent.ui.commands import (
            COMMAND_REGISTRY, COMMAND_HELP, HANDLERS,
        )
        from my_agent.ui.theme import COMMANDS

        names = set(COMMAND_REGISTRY.names())
        self.assertEqual(set(HANDLERS) - names, set())
        self.assertEqual(COMMAND_REGISTRY.missing_handlers(), [])
        self.assertEqual(
            set(name for usage, _ in COMMAND_HELP
                for name in [usage.split()[0]]) - names, set())
        self.assertEqual(set(COMMANDS), names)
        self.assertIs(COMMAND_REGISTRY.handler("/model"), HANDLERS["/model"])
        self.assertTrue(COMMAND_REGISTRY.argument_prompt("/skill"))
        self.assertTrue(COMMAND_REGISTRY.argument_prompt("/bg"))


class ExecutionSecurityTests(unittest.TestCase):
    def test_shell_blocks_get_a_scrubbed_environment(self) -> None:
        from my_agent.custom_commands import CustomCommand

        captured: dict[str, object] = {}

        class Result:
            stdout = "ok"
            stderr = ""

        def fake_run(*args, **kwargs):
            captured.update(kwargs)
            captured["args"] = args
            return Result()

        command = CustomCommand("/demo", "d", "!`echo hi`", "test")
        with mock.patch("my_agent.custom_commands.subprocess.run", fake_run), \
                mock.patch.dict(os.environ, {
                    "PATH": "/bin", "DEMO_SECRET_TOKEN": "do-not-leak"}):
            self.assertEqual(command.expand("", Path.cwd()), "ok")
        env = captured.get("env") or {}
        self.assertEqual(env.get("PATH"), "/bin")
        self.assertNotIn("DEMO_SECRET_TOKEN", env)
        self.assertNotIn("preexec_fn", captured)
        self.assertIn("ulimit -t 30", str(captured.get("args")))

    def test_sandbox_env_is_an_allowlist(self) -> None:
        from my_agent.security import sandbox_env

        with mock.patch.dict(os.environ, {
                "PATH": "/bin", "DEMO_SECRET_TOKEN": "x",
                "OPENAI_API_KEY": "y", "LANG": "C"}):
            env = sandbox_env()
        self.assertEqual(env.get("PATH"), "/bin")
        self.assertEqual(env.get("LANG"), "C")
        self.assertNotIn("DEMO_SECRET_TOKEN", env)
        self.assertNotIn("OPENAI_API_KEY", env)


class PricingTests(unittest.TestCase):
    def test_cached_uncached_and_output_are_priced_separately(self) -> None:
        from my_agent.pricing import cost_breakdown, estimate_cost

        usage = {"prompt_tokens": 1000, "cached_tokens": 400,
                 "completion_tokens": 100, "reasoning_tokens": 70}
        uid = "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free"
        breakdown = cost_breakdown(usage, uid)
        self.assertEqual(breakdown["cached_tokens"], 400)
        self.assertEqual(breakdown["uncached_tokens"], 600)
        self.assertEqual(breakdown["reasoning_tokens"], 70)
        self.assertAlmostEqual(estimate_cost(
            {"completion_tokens": 100, "reasoning_tokens": 70}, "openai/gpt-4o"),
            0.001, places=9)
        self.assertIsNone(estimate_cost(usage, "deepseek-v4.1-flash"))

    def test_tokenrouter_free_and_paid_variants_match_the_provider(self) -> None:
        from my_agent.pricing import cost_breakdown

        free = cost_breakdown(
            {"prompt_tokens": 1000, "cached_tokens": 400,
             "completion_tokens": 100},
            "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free")
        self.assertTrue(free["known"])
        self.assertEqual(free["total"], 0.0)
        self.assertEqual(free["source"], "estimated")

        paid = cost_breakdown(
            {"prompt_tokens": 1000, "completion_tokens": 100},
            "tokenrouter/deepseek/deepseek-v4.1-flash-1017")
        self.assertTrue(paid["known"])
        self.assertAlmostEqual(paid["total"], 0.000105, places=9)
        self.assertEqual(paid["source"], "estimated")

        cached_paid = cost_breakdown(
            {"prompt_tokens": 1000, "cached_tokens": 400,
             "completion_tokens": 100},
            "tokenrouter/deepseek/deepseek-v4.1-flash-1017")
        self.assertFalse(cached_paid["known"])
        self.assertIsNone(cached_paid["total"])
        self.assertIn("unknown", cached_paid["basis"])

        # The free TokenRouter row must not leak to DeepSeek's direct provider.
        direct = cost_breakdown(
            {"prompt_tokens": 1000, "completion_tokens": 100},
            "deepseek/deepseek-v4.1-flash-1017-free")
        self.assertEqual(direct["source"], "unknown")
        self.assertIsNone(direct["total"])

        # The 1214 free build is $0/$0 on OpenCode Zen only: neither
        # TokenRouter nor DeepSeek-direct serves that route.
        free1214 = cost_breakdown(
            {"prompt_tokens": 1000, "cached_tokens": 400,
             "completion_tokens": 100},
            "opencode-zen/deepseek-v4.1-flash-free")
        self.assertTrue(free1214["known"])
        self.assertEqual(free1214["total"], 0.0)
        self.assertEqual(free1214["source"], "estimated")
        for wrong_route in ("deepseek/deepseek-v4.1-flash-free",
                            "tokenrouter/deepseek/deepseek-v4.1-flash-1214-free"):
            wrong = cost_breakdown(
                {"prompt_tokens": 1000, "completion_tokens": 100}, wrong_route)
            self.assertEqual(wrong["source"], "unknown", wrong_route)
            self.assertIsNone(wrong["total"], wrong_route)

    def test_unknown_price_stays_explicitly_unknown(self) -> None:
        from my_agent.pricing import cost_breakdown, format_cost

        breakdown = cost_breakdown({"prompt_tokens": 10}, "mystery-model")
        self.assertFalse(breakdown["known"])
        self.assertIsNone(breakdown["total"])
        self.assertEqual(format_cost(breakdown["total"]), "unknown")
        self.assertIn("unknown", breakdown["basis"])

    def test_ledger_counts_turns_without_a_price_row(self) -> None:
        from my_agent.config import Config
        from my_agent.usage_ledger import record_turn, summarize

        root = Path(tempfile.mkdtemp())
        config = Config(
            workdir=root, session_dir=root / ".sessions",
            memory_file=root / "memory.json",
            goals_file=root / "goals.json",
            permissions_file=root / "permissions.json",
            custom_models_file=root / "custom_models.json",
            autonomy_mode="auto", auto_compact=False, toolsets={"core"},
            tracing=False, calibrate_effort=False,
        )
        record_turn(config, "s", "mystery-model",
                    {"prompt_tokens": 10, "completion_tokens": 2}, 1)
        report = summarize(config)
        self.assertEqual(report["totals"]["unknown_cost_turns"], 1)
        self.assertEqual(
            report["models"]["mystery-model"]["unknown_cost_turns"], 1)


class CommandHandlerCoverageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self):
        from my_agent.config import Config

        return Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            custom_models_file=self.root / "custom_models.json",
            autonomy_mode="auto", auto_compact=False, toolsets={"core"},
            tracing=False, calibrate_effort=False,
        )

    def test_local_command_handlers_do_not_fail(self) -> None:
        from my_agent.tui import AgentApp

        commands = [
            "/name demo", "/title demo two", "/history", "/commands",
            "/whoami", "/version", "/think hide", "/think show",
            "/verbose off", "/verbose on", "/trace on", "/trace off",
            "/fast on", "/fast off", "/elevated off", "/yolo", "/yolo",
            "/approvals list", "/busy steer", "/busy queue", "/focus on",
            "/focus off", "/statusbar off", "/statusbar on", "/footer off",
            "/footer on", "/timestamps off", "/timestamps on",
            "/subgoal add ship it", "/subgoal remove 1", "/subgoal clear",
            "/loop status", "/cron list", "/agents", "/jobs",
            "/search nothing", "/stats", "/harness", "/config", "/debug",
            "/plugins", "/toolsets", "/reload-skills", "/insights",
            "/custom-model list", "/custom-model remove nope",
            "/custom-model add", "/disconnect tokenrouter",
            "/status", "/help", "/tools", "/context", "/usage", "/images",
            "/goal ship it", "/goal", "/task list", "/task clear",
            "/task cancel nope", "/bg", "/worktree list",
            "/worktree create lane", "/worktree remove lane", "/models",
            "/mode approval", "/mode auto", "/plan", "/build",
            "/memory add prefers tabs", "/memory list",
            "/memory search tabs", "/memory remove prefers tabs", "/skills",
            "/skill", "/mcp", "/undo", "/undo 1", "/redo", "/rewind",
            "/rewind 1", "/diff", "/stash", "/queue",
            "/save json state.json", "/save jsonl out.jsonl",
            "/save md out.md", "/save html out.html",
            "/save bad", "/trajectory trace.json", "/trajectory stats",
            "/export", "/effort low", "/effort auto", "/effort bogus",
            "/effort stats", "/think low", "/think auto", "/think bogus",
            "/think", "/verbose full", "/verbose status", "/trace status",
            "/fast status", "/approvals revoke nope", "/approvals manual",
            "/approvals smart", "/approvals off", "/approvals smart",
            "/approvals bogus", "/busy interrupt", "/busy bogus",
            "/focus", "/focus off", "/statusbar", "/statusbar on",
            "/footer", "/footer on", "/timestamps", "/timestamps on",
            "/subgoal", "/subgoal remove nope", "/subgoal clear",
            "/loop", "/loop status", "/loop stop", "/heartbeat",
            "/cron list", "/theme auto", "/theme bogus", "/search",
            "/search hello", "/stats 7", "/config", "/debug", "/plugins",
            "/toolsets", "/insights",
            "/new", "/clear", "/tab", "/tab list", "/tab new", "/tab list",
            "/tab close", "/fork copy", "/resume demo",
        ]

        async def scenario() -> None:
            with mock.patch.dict(os.environ, {
                    "EMBER_AUTH_FILE": str(self.root / "auth.json")}):
                app = AgentApp(self.config())
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.session.append({"role": "user", "content": "hello"})
                for command in commands:
                    with self.subTest(command=command):
                        app._command(command)
                        await pilot.pause()
                        self.assertNotIn(f"{command} failed",
                                         "\n".join(app._history))
                self.assertTrue((self.root / "trace.json").exists())
                with self.assertRaises(ValueError):
                    app.agent.export_trajectory("../outside.json")

        asyncio.run(scenario())

    def test_cron_and_loop_branches(self) -> None:
        from my_agent.tui import AgentApp

        async def scenario() -> None:
            with mock.patch.dict(os.environ, {
                    "EMBER_AUTH_FILE": str(self.root / "auth.json")}):
                app = AgentApp(self.config())
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app._command("/cron add 1h test prompt")
                jobs = app.agent.cron.list()
                self.assertTrue(jobs)
                job_id = jobs[0]["id"]
                for command in (
                        f"/cron pause {job_id}", f"/cron resume {job_id}",
                        f"/cron tz {job_id} UTC", f"/cron remove {job_id}",
                        "/cron remove nope", "/cron pause nope",
                        "/cron tz nope UTC", "/cron run nope", "/cron bogus",
                        "/heartbeat every 1h ping", "/loop 1h test",
                        "/loop status", "/loop stop", "/heartbeat"):
                    with self.subTest(command=command):
                        app._command(command)
                        await pilot.pause()
                        self.assertNotIn(f"{command} failed",
                                         "\n".join(app._history))

        asyncio.run(scenario())


class ThemeTests(unittest.TestCase):
    def test_warm_amber_tokens_are_consistent(self) -> None:
        from my_agent.tui import AgentApp
        from my_agent.ui.theme import BORDER, SELECTION, THEME

        self.assertEqual(THEME.background, "#14100C")
        self.assertEqual(THEME.primary, "#E97136")
        self.assertEqual(THEME.foreground, "#F7F1E8")
        self.assertEqual(THEME.variables["heading"], "#FFD1AE")
        self.assertEqual(BORDER, "#2E2620")
        self.assertEqual(SELECTION, "#2A211A")
        css = AgentApp.CSS
        self.assertIn("$border", css)
        self.assertIn("$selection", css)
        self.assertNotIn("#e08a63", css)

        from my_agent.ui.palette import CommandPaletteScreen

        modal = CommandPaletteScreen.DEFAULT_CSS
        self.assertNotIn("#30283D", modal)
        self.assertNotIn("#211A2D", modal)
        self.assertIn("$panel", modal)
        self.assertIn("$primary", modal)


if __name__ == "__main__":
    unittest.main()
