"""Seventh-audit regressions. Each test names the defect it reproduces."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
import unittest.mock as mock
from pathlib import Path
from types import SimpleNamespace

from my_agent.session import Session


class SessionIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _legacy_snapshot(self, name: str, messages: list[dict],
                         log_seq: int = 0) -> Path:
        path = self.root / f"{name}.json"
        path.write_text(json.dumps({
            "id": name, "title": "", "created": "", "updated": "",
            "todos": [], "messages": messages, "log_seq": log_seq,
        }), encoding="utf-8")
        return path

    def test_concurrent_save_and_append_does_not_lose_message(self) -> None:
        """save() must serialize with append(); otherwise the log is unlinked
        after a concurrent append wrote to it but before its snapshot."""
        session = Session.new(self.root, "race")
        session.append({"role": "user", "content": "one"})
        session.append({"role": "user", "content": "two"})

        entered = threading.Event()
        release = threading.Event()
        original = Session._storage_messages

        def slow(messages):
            result = original(messages)
            if (threading.current_thread().name == "saver"
                    and len(messages) > 1 and not entered.is_set()):
                entered.set()
                release.wait(5)
            return result

        session._storage_messages = slow  # type: ignore[method-assign]
        saver = threading.Thread(target=session.save, daemon=True, name="saver")
        saver.start()
        self.assertTrue(entered.wait(5), "save did not reach the snapshot")
        appender = threading.Thread(
            target=session.append,
            args=({"role": "user", "content": "three"},), daemon=True)
        appender.start()
        time.sleep(0.05)
        release.set()
        saver.join(5)
        appender.join(5)
        loaded = Session.load(self.root, session.id)
        self.assertEqual([m["content"] for m in loaded.messages],
                         ["one", "two", "three"])

    def test_duplicate_sequence_records_keep_distinct_messages(self) -> None:
        session = Session.new(self.root, "dupes")
        session.append({"role": "user", "content": "a"})
        session.save()
        with session.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"seq": 2, "message": {
                "role": "user", "content": "b"}}) + "\n")
            stream.write(json.dumps({"seq": 2, "message": {
                "role": "user", "content": "c"}}) + "\n")
        loaded = Session.load(self.root, session.id)
        self.assertEqual([m["content"] for m in loaded.messages], ["a", "b", "c"])

    def test_sequence_zero_snapshot_keeps_repeated_message(self) -> None:
        # An interrupted/forked snapshot can have messages but no log_seq.
        self._legacy_snapshot("zero", [{"role": "user", "content": "same"}])
        (self.root / "zero.jsonl").write_text(
            json.dumps({"seq": 1, "message": {
                "role": "user", "content": "same"}}) + "\n" +
            json.dumps({"seq": 2, "message": {
                "role": "user", "content": "tail"}}) + "\n",
            encoding="utf-8")
        loaded = Session.load(self.root, "zero")
        self.assertEqual([m["content"] for m in loaded.messages],
                         ["same", "same", "tail"])
        self.assertEqual(Session.list(self.root)[0]["messages"], "3")

    def test_interrupted_compaction_ignores_covered_rows(self) -> None:
        self._legacy_snapshot("crash", [
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"}], log_seq=2)
        (self.root / "crash.jsonl").write_text(
            json.dumps({"seq": 2, "message": {
                "role": "user", "content": "b"}}) + "\n" +
            json.dumps({"seq": 3, "message": {
                "role": "user", "content": "c"}}) + "\n" +
            json.dumps({"seq": 3, "message": {
                "role": "user", "content": "c"}}) + "\n",
            encoding="utf-8")
        loaded = Session.load(self.root, "crash")
        self.assertEqual([m["content"] for m in loaded.messages],
                         ["a", "b", "c"])

    def test_legacy_migration_writes_a_sequence_base(self) -> None:
        self._legacy_snapshot("legacy", [{"role": "user", "content": "a"}])
        (self.root / "legacy.jsonl").write_text(
            json.dumps({"role": "user", "content": "b"}) + "\n",
            encoding="utf-8")
        loaded = Session.load(self.root, "legacy")
        loaded.save()
        data = json.loads((self.root / "legacy.json").read_text())
        self.assertGreaterEqual(int(data.get("log_seq") or 0), 2)
        loaded.append({"role": "user", "content": "c"})
        again = Session.load(self.root, "legacy")
        self.assertEqual([m["content"] for m in again.messages],
                         ["a", "b", "c"])

    def test_compaction_threshold_scales_with_session_size(self) -> None:
        session = Session.new(self.root, "scale")
        session.messages = [{"role": "user", "content": "x"}] * 400
        session._log_count = 9
        self.assertFalse(session._should_compact())
        session._log_count = 100
        self.assertTrue(session._should_compact())
        session.messages = [{"role": "user", "content": "x"}] * 4
        session._log_count = 20
        self.assertTrue(session._should_compact())

    def test_parallel_appends_preserve_every_message(self) -> None:
        session = Session.new(self.root, "parallel")
        session.append({"role": "system", "content": "start"})

        def worker(index: int) -> None:
            for item in range(15):
                session.append({"role": "user",
                                "content": f"{index}:{item}"})

        threads = [threading.Thread(target=worker, args=(i,), daemon=True)
                   for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        loaded = Session.load(self.root, session.id)
        self.assertEqual(len(loaded.messages), 61)
        self.assertEqual(len({m["content"] for m in loaded.messages}), 61)
        self.assertGreaterEqual(loaded.log_seq, 60)


class WebRedirectTests(unittest.TestCase):
    def setUp(self) -> None:
        self.public = [(2, 1, 6, "", ("93.184.216.34", 443))]

    def test_cross_origin_redirect_drops_credentials_but_keeps_origin(self) -> None:
        from my_agent.tools.web import _request_following_checked_redirects

        import httpx

        seen = []

        def reply(request):
            seen.append(request)
            if len(seen) == 1:
                return httpx.Response(302, headers={"location": "https://b.example/next"})
            return httpx.Response(200, content=b"final")

        with mock.patch("my_agent.tools.web.socket.getaddrinfo",
                        return_value=self.public), httpx.Client(
                            transport=httpx.MockTransport(reply)) as client:
            response = _request_following_checked_redirects(
                client, "POST", "https://a.example/start",
                headers={"Authorization": "opaque", "X-Trace": "opaque"},
                content=b"payload")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(seen[0].headers["Authorization"], "opaque")
        self.assertEqual(seen[0].extensions["sni_hostname"], "a.example")
        self.assertEqual(seen[1].method, "GET")
        self.assertFalse(seen[1].content)
        self.assertNotIn("Authorization", seen[1].headers)
        self.assertNotIn("X-Trace", seen[1].headers)
        self.assertEqual(seen[1].headers["Host"], "b.example")
        self.assertEqual(seen[1].extensions["sni_hostname"], "b.example")

    def test_search_uses_the_fixed_duckduckgo_endpoint(self) -> None:
        from my_agent.tools.registry import ToolContext
        from my_agent.tools.web import web_search

        class Response:
            status_code = 200
            text = ('<a class="result__a" href="https://x">T'
                    '<span class="result__snippet">S</span></a>')

            def raise_for_status(self):
                return None

        root = Path(tempfile.mkdtemp())
        ctx = ToolContext(config=SimpleNamespace(workdir=root, max_output=1000))
        with mock.patch("my_agent.tools.web.httpx.Client") as client:
            client.return_value.__enter__.return_value.get.return_value = Response()
            report = json.loads(web_search(ctx, "query"))
            call = client.return_value.__enter__.return_value.get.call_args
        self.assertEqual(report["results"][0]["title"], "T")
        self.assertEqual(call.args[0], "https://html.duckduckgo.com/html/")
        self.assertEqual(call.kwargs["params"], {"q": "query"})
        self.assertFalse(client.call_args.kwargs["trust_env"])


class UsageAccountingTests(unittest.TestCase):
    def test_accumulate_keeps_per_model_buckets(self) -> None:
        from my_agent.graph import Agent

        agent = object.__new__(Agent)
        agent.config = SimpleNamespace(model="a/one")
        agent._active_model = "a/one"
        agent.total_usage = {}
        agent.usage_by_model = {}
        agent._accumulate({"prompt_tokens": 10, "cached_tokens": 4,
                           "completion_tokens": 2})
        agent._active_model = "b/two"
        agent._accumulate({"prompt_tokens": 20, "cached_tokens": 0,
                           "completion_tokens": 5})
        self.assertEqual(agent.usage_by_model["a/one"]["prompt_tokens"], 10)
        self.assertEqual(agent.usage_by_model["b/two"]["prompt_tokens"], 20)
        self.assertEqual(agent.total_usage["prompt_tokens"], 30)

    def test_usage_command_never_reprices_previous_models(self) -> None:
        from my_agent.ui.commands import cmd_usage

        class App:
            def __init__(self):
                self.config = SimpleNamespace(model="openai/gpt-4o")
                self.agent = SimpleNamespace(
                    usage_by_model={
                        "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free": {
                            "prompt_tokens": 1000, "completion_tokens": 100},
                        "openai/gpt-4o": {
                            "prompt_tokens": 1000, "completion_tokens": 100},
                    },
                    total_usage={"prompt_tokens": 2000,
                                 "completion_tokens": 200})
                self.rows = []

            def _add_table(self, headers, rows, title):
                self.rows = list(rows)

        app = App()
        app.agent.usage_by_model["openai/gpt-4o"]["cached_tokens"] = 0
        cmd_usage(app, "")
        by_model = {row[0]: row for row in app.rows}
        self.assertEqual(by_model["openai/gpt-4o"][2:4], (0, 1000))
        self.assertEqual(by_model[
            "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free"][2:4], ("—", "—"))
        self.assertEqual(by_model[
            "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free"][-2],
            "$0.000000")
        self.assertEqual(by_model["openai/gpt-4o"][-2], "$0.003500")
        self.assertEqual(by_model["total"][-2], "$0.003500")


class CommandRegistryIsolationTests(unittest.TestCase):
    def _config(self, root: Path):
        from my_agent.config import Config

        return Config(
            workdir=root, session_dir=root / ".sessions",
            memory_file=root / "memory.json",
            goals_file=root / "goals.json",
            permissions_file=root / "permissions.json",
            custom_models_file=root / "custom_models.json",
            autonomy_mode="auto", auto_compact=False, toolsets={"core"},
            tracing=False, calibrate_effort=False,
            mcp_config=root / "mcp.json",
        )

    def _workspace(self, name: str, *commands: str) -> Path:
        root = Path(tempfile.mkdtemp())
        target = root / ".agent" / "commands"
        target.mkdir(parents=True)
        for command in commands:
            (target / f"{command}.md").write_text(
                f"---\ndescription: {command} command\n---\nbody\n",
                encoding="utf-8")
        return root

    def test_custom_commands_are_per_session_and_cannot_shadow_builtins(self) -> None:
        import asyncio

        from my_agent.tui import AgentApp

        first = self._workspace("first", "foo", "help")
        second = self._workspace("second", "bar")

        async def scenario(root: Path, expected: str, absent: str):
            with mock.patch.dict("os.environ", {
                    "EMBER_AUTH_FILE": str(root / "auth.json")}):
                app = AgentApp(self._config(root))
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                self.assertIsNotNone(app.commands.get(expected))
                self.assertIsNone(app.commands.get(absent))
                help_spec = app.commands.get("/help")
                self.assertIsNotNone(help_spec)
                self.assertFalse(help_spec.custom)
                self.assertIs(help_spec.handler, __import__(
                    "my_agent.ui.commands", fromlist=["HANDLERS"]).HANDLERS["/help"])
                self.assertFalse(any(spec.custom for spec in
                                     __import__("my_agent.ui.commands",
                                                fromlist=["COMMAND_REGISTRY"]).COMMAND_REGISTRY.specs()))
            return app

        asyncio.run(scenario(first, "/foo", "/bar"))
        asyncio.run(scenario(second, "/bar", "/foo"))

    def test_reload_removes_deleted_custom_command(self) -> None:
        import asyncio

        from my_agent.tui import AgentApp

        root = self._workspace("reload", "temporary")

        async def scenario():
            with mock.patch.dict("os.environ", {
                    "EMBER_AUTH_FILE": str(root / "auth.json")}):
                app = AgentApp(self._config(root))
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                self.assertIsNotNone(app.commands.get("/temporary"))
                (root / ".agent" / "commands" / "temporary.md").unlink()
                app._command("/reload")
                await pilot.pause()
                self.assertIsNone(app.commands.get("/temporary"))

        asyncio.run(scenario())


class UsageLedgerStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = SimpleNamespace(session_dir=self.root / ".sessions")
        self.config.session_dir.mkdir(parents=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_month_rollover_keeps_history_readable(self) -> None:
        from my_agent.usage_ledger import load_entries, ledger_path, record_turn

        january = time.mktime((2026, 1, 15, 12, 0, 0, 0, 0, -1))
        february = time.mktime((2026, 2, 15, 12, 0, 0, 0, 0, -1))
        record_turn(self.config, "s", "m", {"prompt_tokens": 1}, 1,
                    now=january)
        path = ledger_path(self.config)
        os.utime(path, (january, january))
        record_turn(self.config, "s", "m", {"prompt_tokens": 2}, 1,
                    now=february)
        self.assertTrue((path.parent / "usage-2026-01.jsonl").exists())
        rows = load_entries(path)
        self.assertEqual([int(row["prompt_tokens"]) for row in rows], [1, 2])

    def test_size_rollover_is_bounded_and_deduplicated(self) -> None:
        import my_agent.usage_ledger as ledger

        with mock.patch.object(ledger, "MAX_LEDGER_BYTES", 120):
            for index in range(3):
                ledger.record_turn(self.config, "s", "m",
                                   {"prompt_tokens": index + 1}, 1)
        path = ledger.ledger_path(self.config)
        files = ledger._ledger_files(path)
        self.assertGreaterEqual(len(files), 2)
        self.assertEqual(len(ledger.load_entries(path)), 3)

        row = json.loads(path.read_text().splitlines()[0])
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        self.assertEqual(len(ledger.load_entries(path)), 3)

    def test_legacy_rows_without_ids_are_not_dropped(self) -> None:
        from my_agent.usage_ledger import ledger_path, load_entries

        path = ledger_path(self.config)
        path.write_text(
            json.dumps({"ts": 1, "prompt_tokens": 1}) + "\n" +
            json.dumps({"ts": 2, "prompt_tokens": 2}) + "\n",
            encoding="utf-8")
        self.assertEqual(len(load_entries(path)), 2)


class ModelCatalogRefreshTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = SimpleNamespace(
            state_dir=self.root, session_dir=self.root / ".sessions",
            model="nim/one", fallback_models=[])

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _spec(self, name: str):
        return SimpleNamespace(id=name, base_url="https://example.test/v1",
                               kind="openai", headers=None, env="",
                               models=("suggested",), custom=False)

    def test_refresh_is_concurrent_bounded_and_reports_progress(self) -> None:
        from my_agent.models import ModelCatalog

        barrier = threading.Barrier(2, timeout=3)
        calls: list[str] = []

        def fake_probe(base, key, kind, timeout=12.0, extra_headers=None):
            calls.append(base)
            barrier.wait()
            return [f"live-{len(calls)}"]

        catalog = ModelCatalog(self.config)
        catalog.key_for = lambda spec: "k"  # type: ignore[method-assign]
        catalog.is_connected = lambda spec: True  # type: ignore[method-assign]
        events: list[tuple] = []
        with mock.patch("my_agent.models.provider_specs",
                        return_value=[self._spec("nim"), self._spec("openai")]), \
                mock.patch("my_agent.models.probe_models", fake_probe):
            errors = catalog.refresh(max_workers=2,
                                     progress=lambda *args: events.append(args))
        self.assertEqual(errors, {})
        self.assertEqual(len(events), 2)
        self.assertEqual(len(catalog._cache_models("nim")), 1)
        self.assertEqual(len(catalog._cache_models("openai")), 1)

    def test_cancelled_refresh_does_not_probe_or_cache(self) -> None:
        from my_agent.models import ModelCatalog

        catalog = ModelCatalog(self.config)
        catalog.key_for = lambda spec: "k"  # type: ignore[method-assign]
        catalog.is_connected = lambda spec: True  # type: ignore[method-assign]
        cancelled = threading.Event()
        cancelled.set()
        with mock.patch("my_agent.models.provider_specs",
                        return_value=[self._spec("nim")]), \
                mock.patch("my_agent.models.probe_models") as probe:
            errors = catalog.refresh(cancel=cancelled.is_set)
        probe.assert_not_called()
        self.assertEqual(errors, {"nim": "cancelled"})
        self.assertEqual(catalog._cache_models("nim"), [])

    def test_choices_mark_missing_or_old_catalogs_stale(self) -> None:
        from my_agent.models import ModelCatalog

        catalog = ModelCatalog(self.config)
        catalog.key_for = lambda spec: "k"  # type: ignore[method-assign]
        catalog.is_connected = lambda spec: True  # type: ignore[method-assign]
        with mock.patch("my_agent.models.provider_specs",
                        return_value=[self._spec("nim"), self._spec("openai")]):
            catalog.cache["nim"] = {"models": ["live"], "at": time.time()}
            choices = {choice.model: choice for choice in catalog.choices()}
        self.assertFalse(choices["nim/live"].stale)
        self.assertFalse(choices["nim/suggested"].stale)
        self.assertTrue(choices["openai/suggested"].stale)


class ExecutionApprovalTests(unittest.TestCase):
    def _config(self, root: Path):
        from my_agent.config import Config

        return Config(
            workdir=root, session_dir=root / ".sessions",
            memory_file=root / "memory.json",
            goals_file=root / "goals.json",
            permissions_file=root / "permissions.json",
            custom_models_file=root / "custom_models.json",
            autonomy_mode="auto", auto_compact=False, toolsets={"core"},
            tracing=False, calibrate_effort=False,
        )

    def test_auto_mode_destructive_shell_fails_closed_without_channel(self) -> None:
        from my_agent.policy import PolicyGate
        from my_agent.tools.registry import Tool, ToolContext

        root = Path(tempfile.mkdtemp())
        cfg = self._config(root)
        gate = PolicyGate(cfg)
        terminal = Tool("terminal", "", {}, lambda *args, **kwargs: "",
                        risk="high", read_only=False)
        denied = gate.check(terminal, {"command": "rm -rf build"},
                            ToolContext(config=cfg, ask_user=None))
        self.assertFalse(denied.allowed)
        self.assertIn("no interactive", denied.reason)

        prompts: list[str] = []
        allowed = gate.check(
            terminal, {"command": "rm -rf build"},
            ToolContext(config=cfg, ask_user=lambda q, o: prompts.append(q) or "a"))
        self.assertTrue(allowed.allowed)
        self.assertTrue(prompts)


class ProcessBoundsAndCleanupTests(unittest.TestCase):
    def test_stdin_round_trip_and_cleanup(self) -> None:
        from my_agent.tools.processes import ProcessManager

        root = Path(tempfile.mkdtemp())
        manager = ProcessManager(root, max_log_bytes=512,
                                 log_tail_bytes=128, max_buffer_bytes=256)
        entry = manager.start("cat")
        try:
            self.assertEqual(manager.write(entry.id, "hello\n"), "written")
            deadline = time.time() + 3
            output = ""
            while time.time() < deadline:
                output = manager.log(entry.id, 1000)
                if "hello" in output:
                    break
                time.sleep(0.02)
            self.assertIn("hello", output)
            manager.kill(entry.id)
            if entry.reader is not None:
                entry.reader.join(timeout=2)
                self.assertFalse(entry.reader.is_alive())
            self.assertLessEqual(entry.log_path.stat().st_size, 512)
            self.assertTrue(entry.log_path.exists())
        finally:
            manager.close()
        self.assertFalse(entry.log_path.exists())
        self.assertEqual(manager.list(), [])


class IntelligenceToolTests(unittest.TestCase):
    def test_todo_memory_and_clarify(self) -> None:
        from my_agent.memory import Memory
        from my_agent.tools.intelligence import (
            clarify, memory, session_search, todo,
        )
        from my_agent.todo import TodoList

        root = Path(tempfile.mkdtemp())
        ctx = SimpleNamespace(
            todos=TodoList(), memory=Memory(root / "memory.json"),
            config=SimpleNamespace(session_dir=root / ".sessions"),
            ask_user=None)
        self.assertIn("result", json.loads(todo(ctx, "set", ["a", "b"])))
        self.assertIn("result", json.loads(todo(ctx, "add", text="c")))
        self.assertIn("result", json.loads(todo(ctx, "list")))
        self.assertIn("result", json.loads(todo(ctx, "clear")))
        self.assertIn("error", json.loads(todo(ctx, "bogus")))
        saved = json.loads(memory(ctx, "add", "likes tea"))
        self.assertTrue(saved["saved"])
        self.assertIn("items", json.loads(memory(ctx, "list")))
        self.assertIn("matches", json.loads(session_search(ctx, "x")))
        self.assertIn("error", json.loads(clarify(ctx, "question?")))
        ctx.ask_user = lambda question, options: "yes"
        self.assertEqual(json.loads(clarify(ctx, "q"))["answer"], "yes")
        self.assertIn("removed", json.loads(memory(ctx, "remove",
                                                 item_id=saved["id"])))
        self.assertIn("error", json.loads(memory(ctx, "bogus")))
        self.assertIn("error", json.loads(
            todo(SimpleNamespace(todos=None), "list")))

    def test_skill_and_checkpoint_actions(self) -> None:
        from my_agent.checkpoint import CheckpointStore
        from my_agent.skills import SkillRegistry
        from my_agent.tools.intelligence import undo, use_skill

        root = Path(tempfile.mkdtemp())
        (root / "app.py").write_text("x = 1\n")
        (root / "SKILL.md").write_text(
            "---\nname: demo\ndescription: Demo\nargs: [topic]\n---\n"
            "Write about {{topic}}.\n", encoding="utf-8")
        skills = SkillRegistry([root])
        ctx = SimpleNamespace(
            skills=skills, checkpoints=CheckpointStore(root),
            config=SimpleNamespace(workdir=root))
        self.assertIn("skills", json.loads(use_skill(ctx, "list")))
        self.assertIn("created", json.loads(use_skill(
            ctx, "create", "made", "d", "body")))
        self.assertIn("skill", json.loads(use_skill(
            ctx, "invoke", "demo", {"topic": "trees"})))
        self.assertIn("error", json.loads(use_skill(ctx, "bogus")))
        self.assertIn("checkpoints", json.loads(undo(ctx, "list")))
        self.assertIn("error", json.loads(undo(ctx, "bogus")))
        self.assertIn("error", json.loads(
            undo(SimpleNamespace(checkpoints=None), "list")))


class OrchestrationToolTests(unittest.TestCase):
    def test_goal_lifecycle_and_background_cancel(self) -> None:
        from my_agent.goals import GoalStore
        from my_agent.tasks import TaskManager
        from my_agent.tools.orchestration import background, goal

        root = Path(tempfile.mkdtemp())
        release = threading.Event()
        manager = TaskManager(lambda prompt: release.wait(5) or "ok")
        ctx = SimpleNamespace(goals=GoalStore(root / "goals.json"),
                              tasks=manager,
                              task_state=SimpleNamespace(
                                  update=lambda *args, **kwargs: None))
        self.assertIn("goal", json.loads(goal(ctx, "set", "ship")))
        for action in ("pause", "resume", "block", "complete"):
            self.assertIn("goal", json.loads(goal(ctx, action)))
        task_id = json.loads(background(ctx, "submit", "work"))["id"]
        self.assertTrue(json.loads(background(ctx, "cancel", task_id=task_id))["cancelled"])
        self.assertIn("tasks", json.loads(background(ctx, "list")))
        self.assertIn("error", json.loads(background(ctx, "bogus")))
        release.set()
        manager.close()

    @unittest.skipUnless(__import__("shutil").which("git"), "git required")
    def test_worktree_lifecycle_and_trajectory_errors(self) -> None:
        import subprocess

        from my_agent.session import Session
        from my_agent.tools.orchestration import trajectory, worktree
        from my_agent.worktrees import WorktreeManager

        root = Path(tempfile.mkdtemp())
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "-c", "user.email=t@example.com",
                        "-c", "user.name=T", "commit", "--allow-empty",
                        "-q", "-m", "init"], cwd=root, check=True)
        manager = WorktreeManager(root)
        ctx = SimpleNamespace(worktrees=manager, session=Session.new(root, "t"),
                              config=SimpleNamespace(workdir=root))
        self.assertIn("worktrees", json.loads(worktree(ctx, "list")))
        self.assertIn("path", json.loads(worktree(ctx, "create", "lane")))
        self.assertIn("worktrees", json.loads(worktree(ctx, "list")))
        self.assertIn("result", json.loads(worktree(ctx, "remove", "lane")))
        self.assertIn("error", json.loads(worktree(ctx, "bogus")))
        self.assertIn("error", json.loads(trajectory(ctx, "../outside.json")))


class PolicyRuleTests(unittest.TestCase):
    def _tool(self, name="terminal", schema=None):
        from my_agent.tools.registry import Tool

        return Tool(name, "", schema or {}, lambda *a, **k: "",
                    risk="high", read_only=False)

    def test_argument_validation_and_edit_guards(self) -> None:
        from my_agent.policy import PolicyGate

        root = Path(tempfile.mkdtemp())
        cfg = SimpleNamespace(
            workdir=root, session_dir=root / ".sessions",
            permissions_file=root / "permissions.json",
            policies_json="", deny_tools=set(), structural_shell=True,
            danger_patterns=True, shell_allow=["echo *"])
        gate = PolicyGate(cfg)
        tool = self._tool(schema={
            "required": ["command"],
            "properties": {"command": {"type": "string"},
                           "timeout": {"type": "integer"}}})
        self.assertIn("missing required",
                      gate._validate_args(tool, {}))
        self.assertIn("must be string",
                      gate._validate_args(tool, {"command": 1}))
        self.assertIn("must be integer",
                      gate._validate_args(tool, {"command": "x", "timeout": "1"}))
        self.assertEqual(gate._validate_args(
            tool, {"command": "echo hi", "timeout": 1}), "")
        self.assertIn("hardline", gate._edited_problem(
            tool, {"command": "rm -rf /"}))
        self.assertIn("dangerous", gate._edited_problem(
            tool, {"command": "rm -rf build"}))
        self.assertIn("control", gate._edited_problem(
            self._tool("write_file"), {"path": ".sessions/x"}))
        self.assertEqual(gate._edited_problem(
            self._tool("read_file"), {"path": "note.txt"}), "")

    def test_rules_policies_revoke_and_labels(self) -> None:
        from my_agent.policy import PolicyGate

        root = Path(tempfile.mkdtemp())
        (root / "permissions.json").write_text(json.dumps({"rules": [
            {"action": "read", "resource": "*.env", "effect": "deny"},
            {"action": "edit", "resource": "*", "effect": "allow"}]}))
        cfg = SimpleNamespace(
            workdir=root, session_dir=root / ".sessions",
            permissions_file=root / "permissions.json",
            policies_json=json.dumps([
                {"action": "shell", "resource": "*", "effect": "deny"}]),
            deny_tools=set(), structural_shell=True, danger_patterns=True,
            shell_allow=["echo *", "ls"])
        gate = PolicyGate(cfg)
        rules = gate.list_rules()
        self.assertTrue(any(row["source"] == "policy" for row in rules))
        self.assertTrue(gate._match("*", "anything"))
        self.assertTrue(gate._match("read", "read"))
        self.assertFalse(gate._match("read", "write"))
        self.assertTrue(gate._matches_resource("*", "a/b"))
        self.assertEqual(gate.permission_label(self._tool("write_file")),
                         "Write files")
        self.assertEqual(gate.permission_label(self._tool("terminal")),
                         "Run shell command")
        self.assertEqual(gate.permission_target(
            self._tool("terminal"), {"command": "echo hi"}), "echo hi")
        self.assertTrue(gate._shell_allowed("echo hi"))
        self.assertTrue(gate._shell_allowed("ls"))
        self.assertFalse(gate._shell_allowed("echo $(id)"))
        self.assertFalse(gate._shell_allowed("rm -rf x"))
        self.assertEqual(gate.revoke("nothing"), 0)


class BuiltinEdgeTests(unittest.TestCase):
    def setUp(self) -> None:
        from my_agent.config import Config
        from my_agent.tools.registry import ToolContext

        self.root = Path(tempfile.mkdtemp())
        self.config = Config(workdir=self.root,
                             session_dir=self.root / ".sessions")
        self.ctx = ToolContext(config=self.config)

    def test_file_and_search_edges(self) -> None:
        from my_agent.tools.builtin import (
            calculator, glob, grep, list_directory, patch, read_file,
            write_file,
        )

        self.assertEqual(json.loads(calculator(self.ctx, "2+2"))["result"], 4)
        self.assertIn("error", json.loads(calculator(
            self.ctx, "__import__('os')")))
        self.assertIn("error", json.loads(read_file(self.ctx, "missing.txt")))
        self.assertIn("error", json.loads(read_file(self.ctx, ".")))
        self.assertIn("error", json.loads(write_file(
            self.ctx, "../outside.txt", "x")))
        (self.root / "a.py").write_text("print(1)\n")
        self.assertIn("a.py", json.dumps(json.loads(
            list_directory(self.ctx, "."))))
        self.assertIn("a.py", json.dumps(json.loads(
            glob(self.ctx, "*.py"))))
        self.assertIn("print", json.dumps(json.loads(
            grep(self.ctx, "print", "."))))
        self.assertIn("error", json.loads(grep(self.ctx, "[", ".")))
        self.assertIn("error", json.loads(patch(
            self.ctx, "a.py", old="missing", new="x")))
        self.assertIn("path", json.loads(patch(
            self.ctx, "a.py", new="tail\n", mode="append")))

    def test_apply_patch_add_update_delete_and_rollback(self) -> None:
        from my_agent.tools.builtin import apply_patch

        added = json.loads(apply_patch(self.ctx, """*** Begin Patch
*** Add File: note.txt
+hello
*** End Patch"""))
        self.assertEqual(added["files"], 1)
        updated = json.loads(apply_patch(self.ctx, """*** Begin Patch
*** Update File: note.txt
@@
-hello
+world
*** End Patch"""))
        self.assertEqual(updated["files"], 1)
        self.assertEqual((self.root / "note.txt").read_text(), "world\n")
        deleted = json.loads(apply_patch(self.ctx, """*** Begin Patch
*** Delete File: note.txt
*** End Patch"""))
        self.assertEqual(deleted["files"], 1)
        self.assertFalse((self.root / "note.txt").exists())
        missing = json.loads(apply_patch(self.ctx, """*** Begin Patch
*** Add File: one.txt
+x
*** Update File: absent.txt
@@
-a
+b
*** End Patch"""))
        self.assertIn("error", missing)
        self.assertTrue(missing["rolled_back"])
        self.assertFalse((self.root / "one.txt").exists())
        self.assertIn("error", json.loads(apply_patch(self.ctx, "nothing")))


if __name__ == "__main__":
    unittest.main()
