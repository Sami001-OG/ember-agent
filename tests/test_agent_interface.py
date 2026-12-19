"""Agent interface tests: definitions, primary agents, child sessions, routing."""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from my_agent.activity import ActivityHub, AgentLineage
from my_agent.agents import AgentRegistry
from my_agent.config import Config
from my_agent.session import Session
from my_agent.subagents import SubagentManager
from my_agent.tools.intelligence import delegate_task, delegate_tasks
from my_agent.tools.registry import ToolContext
from my_agent.tui import AgentApp
from my_agent.ui.widgets import ThoughtRow


class AgentInterfaceTests(unittest.TestCase):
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
            subagent_timeout=10, subagent_max_depth=2)
        base.update(kwargs)
        return Config(**base)

    # -- registry ------------------------------------------------------- #
    def test_builtin_agents_and_custom_markdown_loading(self) -> None:
        cfg = self.config()
        project_dir = self.root / ".ember" / "agents"
        project_dir.mkdir(parents=True)
        (project_dir / "reviewer.md").write_text(
            "---\n"
            "description: Reviews changes for bugs\n"
            "mode: subagent\n"
            "model: tokenrouter/deepseek/deepseek-v4.1-flash-1017-free\n"
            "toolsets: core, web\n"
            "tools_deny: write_file, patch\n"
            "workspace: readonly\n"
            "context: fork\n"
            "read_only: true\n"
            "allowed_subagents: none\n"
            "---\n"
            "Review the diff and report findings.\n", encoding="utf-8")
        (project_dir / "broken.md").write_text(
            "---\nmode: primary\n---\n", encoding="utf-8")
        registry = AgentRegistry(cfg)
        self.assertEqual(set(registry.names(mode="subagent")),
                         {"general", "explore", "reviewer"})
        self.assertEqual(set(registry.names(mode="primary")),
                         {"build", "plan"})
        reviewer = registry.get("reviewer")
        self.assertIsNotNone(reviewer)
        self.assertTrue(reviewer.read_only)
        self.assertEqual(reviewer.workspace, "readonly")
        self.assertEqual(reviewer.context, "fork")
        self.assertEqual(reviewer.allowed_subagents, ())
        self.assertTrue(reviewer.permits_subagent("anything") is False)
        self.assertIn("Review the diff", reviewer.system_prompt)
        self.assertIsNone(registry.get("broken"))
        self.assertEqual(registry.get("build").can_be_primary, True)
        self.assertFalse(registry.get("explore").can_be_primary)

    # -- real primary agent switching ---------------------------------- #
    def test_startup_plan_agent_applies_read_only_restrictions(self) -> None:
        cfg = self.config(agent_name="plan", deny_tools={"terminal"},
                          allowed_tools={"read_file"})

        async def scenario(app, pilot):
            app._set_landing(False)
            self.assertTrue(app._plan)
            self.assertEqual(app.config.agent_name, "plan")
            self.assertTrue(app.config.read_only_tools)
            self.assertIn("write_file", app.config.deny_tools)
            self.assertIn("terminal", app.config.deny_tools)
            self.assertEqual(app.config.allowed_tools, {"read_file"})
            self.assertEqual(app.agent.runtime.autonomy_mode, "plan")
            self.assertIn("read-only planning mode", app.config.agent_prompt)
            badge = app._sidebar_text().plain
            self.assertIn("plan", badge)
            self.assertIn("read-only", badge)

        async def wrapper():
            app = AgentApp(cfg)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    def test_startup_custom_agent_applies_definition_restrictions(self) -> None:
        cfg = self.config(deny_tools={"terminal"}, allowed_tools={"read_file"})
        project_dir = self.root / ".ember" / "agents"
        project_dir.mkdir(parents=True)
        (project_dir / "architect.md").write_text(
            "---\n"
            "description: System architect\n"
            "mode: primary\n"
            "toolsets: core\n"
            "tools_allow: read_file, list_directory\n"
            "tools_deny: write_file\n"
            "read_only: true\n"
            "---\n"
            "Think in systems and produce concise designs.\n", encoding="utf-8")
        cfg = replace(cfg, agent_name="architect")

        async def scenario(app, pilot):
            app._set_landing(False)
            self.assertFalse(app._plan)
            self.assertEqual(app.config.agent_name, "architect")
            self.assertEqual(app.config.agent_prompt,
                             "Think in systems and produce concise designs.")
            self.assertTrue(app.config.read_only_tools)
            self.assertEqual(app.config.toolsets, {"core"})
            self.assertIn("write_file", app.config.deny_tools)
            self.assertIn("terminal", app.config.deny_tools)
            self.assertEqual(app.config.allowed_tools, {"read_file"})
            badge = app._sidebar_text().plain
            self.assertIn("architect", badge)
            self.assertIn("System architect", badge)
            self.assertIn("read-only", badge)

        async def wrapper():
            app = AgentApp(cfg)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    def test_agent_cycling_preserves_launch_baseline(self) -> None:
        cfg = self.config(deny_tools={"terminal"}, allowed_tools={"read_file"})
        project_dir = self.root / ".ember" / "agents"
        project_dir.mkdir(parents=True)
        (project_dir / "architect.md").write_text(
            "---\n"
            "description: System architect\n"
            "mode: primary\n"
            "toolsets: core\n"
            "read_only: true\n"
            "---\n"
            "Think in systems.\n", encoding="utf-8")

        async def scenario(app, pilot):
            app._set_landing(False)
            baseline = {
                "deny": set(app._base_deny),
                "allow": set(app._base_allow),
                "read_only": bool(app._base_read_only),
                "toolsets": set(app._base_toolsets),
            }
            self.assertEqual(baseline["deny"], {"terminal"})
            self.assertEqual(baseline["allow"], {"read_file"})
            app._apply_agent("architect")
            self.assertEqual(app.config.toolsets, {"core"})
            self.assertTrue(app.config.read_only_tools)
            app._command("/plan")
            self.assertEqual(app.config.toolsets, baseline["toolsets"])
            self.assertTrue(app.config.read_only_tools)
            app._command("/build")
            self.assertEqual(app.config.agent_name, "build")
            self.assertFalse(app.config.read_only_tools)
            self.assertEqual(app.config.deny_tools, baseline["deny"])
            self.assertEqual(app.config.allowed_tools, baseline["allow"])
            self.assertEqual(app.config.toolsets, baseline["toolsets"])
            app._apply_agent("plan")
            app._apply_agent("build")
            self.assertEqual(app.config.deny_tools, baseline["deny"])
            self.assertEqual(app.config.allowed_tools, baseline["allow"])
            self.assertEqual(app.config.read_only_tools, baseline["read_only"])
            self.assertEqual(app.config.toolsets, baseline["toolsets"])
            self.assertIn("build", app._sidebar_text().plain)

        async def wrapper():
            app = AgentApp(cfg)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    def test_disjoint_agent_filters_fail_closed(self) -> None:
        cfg = self.config(allowed_tools={"read_file"})
        project_dir = self.root / ".ember" / "agents"
        project_dir.mkdir(parents=True)
        (project_dir / "web-only.md").write_text(
            "---\ndescription: Web agent\nmode: primary\ntoolsets: web\n---\nWeb.\n",
            encoding="utf-8")
        (project_dir / "core-fetch.md").write_text(
            "---\ndescription: Core with web allow\nmode: primary\n"
            "toolsets: core\ntools_allow: web_fetch\n---\nCore.\n",
            encoding="utf-8")

        async def scenario(app, pilot):
            app._set_landing(False)
            app._apply_agent("core-fetch")
            self.assertEqual(app.config.toolsets, {"core"})
            self.assertEqual(app.config.allowed_tools, {"__ember_no_tools__"})
            app._apply_agent("web-only")
            self.assertEqual(app.config.toolsets, {"web"})
            self.assertEqual(app.config.allowed_tools, {"__ember_no_tools__"})
            app._base_toolsets = {"core"}
            app._apply_agent("web-only")
            self.assertEqual(app.config.toolsets, set())
            self.assertEqual(app.config.allowed_tools, {"__ember_no_tools__"})

        async def wrapper():
            app = AgentApp(cfg)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    def test_session_switch_clears_plan_badge_and_restrictions(self) -> None:
        cfg = self.config(deny_tools={"terminal"})

        async def scenario(app, pilot):
            app._set_landing(False)
            app._command("/plan")
            self.assertTrue(app._plan)
            self.assertEqual(app.config.agent_name, "plan")
            app._command("/new")
            await pilot.pause()
            self.assertFalse(app._plan)
            self.assertEqual(app.config.agent_name, "build")
            self.assertFalse(app.config.read_only_tools)
            self.assertEqual(app.config.deny_tools, {"terminal"})
            badge = app._sidebar_text().plain
            self.assertIn("build", badge)
            self.assertNotIn("plan", badge)

        async def wrapper():
            app = AgentApp(cfg)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    def test_agent_picker_applies_real_primary_definition(self) -> None:
        cfg = self.config()
        project_dir = self.root / ".ember" / "agents"
        project_dir.mkdir(parents=True)
        (project_dir / "architect.md").write_text(
            "---\n"
            "description: System architect\n"
            "mode: primary\n"
            "toolsets: core\n"
            "read_only: true\n"
            "model: tokenrouter/deepseek/deepseek-v4.1-flash-1017-free\n"
            "---\n"
            "Think in systems and produce concise designs.\n", encoding="utf-8")

        async def scenario(app, pilot):
            app._set_landing(False)
            captured = {}
            with mock.patch.object(app, "_apply_model",
                                   side_effect=lambda value: captured.setdefault("model", value)):
                app._apply_agent("architect")
            self.assertEqual(app.config.agent_name, "architect")
            self.assertEqual(app.config.agent_prompt,
                             "Think in systems and produce concise designs.")
            self.assertTrue(app.config.read_only_tools)
            self.assertEqual(app.config.toolsets, {"core"})
            self.assertEqual(captured.get("model"),
                             "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free")
            app._apply_agent("build")
            self.assertEqual(app.config.agent_name, "build")
            self.assertFalse(app.config.read_only_tools)
            app._apply_agent("plan")
            self.assertEqual(app.config.agent_name, "plan")
            self.assertTrue(app.config.read_only_tools)
            app._apply_agent("build")
            app._command("/agent list")
            await pilot.pause()
            self.assertIn("build", "\n".join(app._history))
            app._command("/agent show architect")
            self.assertIn("architect", "\n".join(app._history))

        async def wrapper():
            app = AgentApp(cfg)
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    # -- lineage/permission/model selection ---------------------------- #
    def test_permission_routing_prefixes_child_and_returns_answer(self) -> None:
        cfg = self.config()
        hub = ActivityHub()
        asked: list[tuple[str, list | None]] = []
        seen: dict[str, object] = {}

        class Fake:
            def __init__(self, config, session=None, lineage=None, hub=None,
                         manager=None):
                self.config = config
                self.session = session
                self.lineage = lineage
                self.outcome, self.last_verification = "complete", "passed"
                self.total_usage = {}

            def run(self, goal, ask_user=None, emit=None, cancelled=None,
                    steer=None):
                seen["ask_user"] = ask_user
                seen["session_path"] = str(self.session.path)
                seen["session_parent"] = self.session.parent_id
                seen["session_agent"] = self.session.agent
                seen["toolsets"] = set(self.config.toolsets)
                seen["read_only"] = self.config.read_only_tools
                seen["prompt"] = self.config.agent_prompt
                assert ask_user is not None
                answer = ask_user(
                    "Permission: Write files\nTool: write_file\n\n{}",
                    ["a", "d"])
                seen["answer"] = answer
                return f"answer {answer}"

            def close(self):
                pass

        manager = SubagentManager(cfg, hub=hub, agent_factory=Fake)

        def parent_ask(question, options=None):
            asked.append((question, options))
            return "a"

        result = manager.run_one(
            AgentLineage.root("root"), "edit a file",
            agent_name="general", parent_ask=parent_ask)
        self.assertEqual(result["status"], "done")
        self.assertEqual(seen["answer"], "a")
        self.assertIn("Permission: Write files", asked[0][0])
        self.assertIn("subagent general", asked[0][0])
        self.assertTrue(seen["session_path"].endswith(".json"))
        self.assertIn("/subagents/", "/" + seen["session_path"])
        self.assertEqual(seen["session_parent"], "root")
        self.assertEqual(seen["session_agent"], "general")
        self.assertIn("focused delegated worker", seen["prompt"])

    def test_main_agent_can_choose_model_for_child(self) -> None:
        cfg = self.config()
        hub = ActivityHub()
        created: list[object] = []

        class Fake:
            def __init__(self, config, session=None, lineage=None, hub=None,
                         manager=None):
                self.config = config
                created.append(config)
                self.outcome, self.last_verification = "complete", "passed"
                self.total_usage = {}

            def run(self, goal, ask_user=None, emit=None, cancelled=None,
                    steer=None):
                return f"model={self.config.model}"

            def close(self):
                pass

        manager = SubagentManager(cfg, hub=hub, agent_factory=Fake)
        route = "openai/gpt-4.1"
        with mock.patch("my_agent.models.ModelCatalog.configured",
                        return_value=replace(cfg, model=route)) as resolved:
            result = manager.run_one(
                AgentLineage.root("root"), "use a different model",
                agent_name="general", model=route)
        resolved.assert_called_once()
        self.assertEqual(result["model"], route)
        self.assertEqual(created[-1].model, route)
        self.assertEqual(result["answer"], f"model={route}")

    def test_unknown_agent_and_denied_subagent_and_explore_readonly(self) -> None:
        cfg = self.config()
        hub = ActivityHub()
        nested_config = self.root / ".ember" / "agents"
        nested_config.mkdir(parents=True)
        (nested_config / "strict.md").write_text(
            "---\nmode: primary\ntoolsets: core\nallowed_subagents: none\n---\nStrict.\n",
            encoding="utf-8")
        captured: list[dict] = []

        class Fake:
            def __init__(self, config, session=None, lineage=None, hub=None,
                         manager=None):
                captured.append({
                    "read_only": config.read_only_tools,
                    "toolsets": set(config.toolsets),
                    "allowed": set(config.allowed_tools),
                    "deny": set(config.deny_tools),
                })
                self.outcome, self.last_verification = "complete", "passed"
                self.total_usage = {}

            def run(self, goal, ask_user=None, emit=None, cancelled=None,
                    steer=None):
                if cancelled:
                    for _ in range(2):
                        if cancelled():
                            self.outcome = "cancelled"
                            return "cancelled"
                return "ok"

            def close(self):
                pass

        manager = SubagentManager(cfg, hub=hub, agent_factory=Fake)
        missing = manager.run_one(AgentLineage.root("root"), "x",
                                  agent_name="does-not-exist")
        self.assertFalse(missing["ok"])
        self.assertIn("Unknown subagent agent", missing["error"])
        # Parent strict agent denies all subagents.
        strict_cfg = replace(cfg, agent_name="strict")
        strict_manager = SubagentManager(strict_cfg, hub=hub, agent_factory=Fake)
        denied = strict_manager.run_one(AgentLineage.root("root"), "x",
                                        agent_name="explore")
        self.assertFalse(denied["ok"])
        self.assertIn("denies subagent", denied["error"])
        # Explore is read-only and must not expose delegate tools.
        explore = manager.run_one(AgentLineage.root("root"), "explore repo",
                                  agent_name="explore")
        self.assertEqual(explore["status"], "done")
        self.assertTrue(captured[-1]["read_only"])
        self.assertNotIn("delegate_task", captured[-1]["allowed"])

    # -- sessions / persistence ---------------------------------------- #
    def test_child_session_persisted_hidden_and_resumable(self) -> None:
        cfg = self.config()
        hub = ActivityHub()
        prompts: list[str] = []
        created_sessions: list[Path] = []

        class Fake:
            def __init__(self, config, session=None, lineage=None, hub=None,
                         manager=None):
                self.config = config
                self.session = session
                self.outcome, self.last_verification = "complete", "passed"
                self.total_usage = {}
                created_sessions.append(session.path)
                self.session.append({"role": "user", "content": "task"})

            def run(self, goal, ask_user=None, emit=None, cancelled=None,
                    steer=None):
                prompts.append(goal)
                session = self.session
                message = {"role": "user", "content": goal}
                session.append(message)
                session.append({"role": "assistant", "content": f"done: {goal}"})
                if emit:
                    emit("tool_start", {"name": "read_file", "args": {"path": "a.py"}})
                    emit("final", {"text": f"done: {goal}"})
                return f"done: {goal}"

            def close(self):
                pass

        manager = SubagentManager(cfg, hub=hub, agent_factory=Fake)
        first = manager.run_one(AgentLineage.root("root"), "first task",
                                agent_name="general")
        self.assertEqual(first["status"], "done")
        session_id = first["session_id"]
        self.assertEqual(len(created_sessions), 1)
        self.assertTrue(created_sessions[0].is_file())
        self.assertEqual(created_sessions[0].parent.name, "subagents")
        # Main session listing excludes child sessions.
        self.assertEqual(Session.list(cfg.session_dir), [])
        main = Session.new(cfg.session_dir, "main")
        main.append({"role": "user", "content": "hi"})
        main.save()
        self.assertEqual(len(Session.list(cfg.session_dir)), 1)
        loaded = Session.load(cfg.session_dir / "subagents", session_id)
        self.assertEqual(loaded.kind, "subagent")
        self.assertEqual(loaded.agent, "general")
        self.assertEqual(loaded.parent_id, "root")
        # Continue the finished child: same session, same prompt history.
        second = manager.run_one(AgentLineage.root("root"), "second task",
                                 agent_name="general", session_id=session_id)
        self.assertEqual(second["status"], "done")
        self.assertEqual(second["session_id"], session_id)
        self.assertEqual(prompts, ["first task", "second task"])
        # Active child receives follow-up as steering rather than spawning.
        started = threading.Event()
        release = threading.Event()

        class Slow(Fake):
            def __init__(self, config, session=None, lineage=None, hub=None,
                         manager=None):
                self.config = config
                self.session = session
                self.outcome, self.last_verification = "complete", "passed"
                self.total_usage = {}

            def run(self, goal, ask_user=None, emit=None, cancelled=None,
                    steer=None):
                started.set()
                notes = []
                while not release.is_set():
                    if steer:
                        notes.extend(steer())
                    if cancelled and cancelled():
                        break
                    time.sleep(0.01)
                self.steered = notes
                return "slow done"

        slow_manager = SubagentManager(cfg, hub=hub, agent_factory=Slow)
        holder: dict = {}
        thread = threading.Thread(target=lambda: holder.update(
            slow_manager.run_one(AgentLineage.root("root"), "long task")))
        thread.start()
        self.assertTrue(started.wait(5))
        active_id = next(record.id for record in slow_manager._records.values()
                         if record.status == "running"
                         and record.goal == "long task")
        queued = slow_manager.run_one(AgentLineage.root("root"),
                                      "follow up now", session_id=active_id)
        self.assertTrue(queued.get("queued"))
        release.set()
        thread.join(timeout=5)
        # Persisted metadata reloads in a new manager instance.
        reloaded = SubagentManager(cfg, hub=ActivityHub(), agent_factory=Fake)
        record = reloaded.get(session_id)
        self.assertIsNotNone(record)
        self.assertEqual(record.status, "done")
        self.assertIn("final", [event.get("kind")
                                for event in record.events_snapshot()])

    def test_background_completion_and_result_injection(self) -> None:
        cfg = self.config()
        hub = ActivityHub()
        injected: list[str] = []
        done = threading.Event()

        class Fake:
            def __init__(self, config, session=None, lineage=None, hub=None,
                         manager=None):
                self.outcome, self.last_verification = "complete", "passed"
                self.total_usage = {}

            def run(self, goal, ask_user=None, emit=None, cancelled=None,
                    steer=None):
                if emit:
                    emit("progress", {"text": "working"})
                injected.append("done-event")
                return "background answer"

            def close(self):
                pass

        events: list[object] = []
        hub.subscribe(lambda event: (events.append(event), done.set()
                                     if event.kind == "subagent.done" else None))
        manager = SubagentManager(cfg, hub=hub, agent_factory=Fake)
        started = time.monotonic()
        result = manager.run_one(
            AgentLineage.root("root"), "background job",
            agent_name="general", background=True,
            parent_inject=lambda note: injected.append(note))
        self.assertLess(time.monotonic() - started, 0.5)
        self.assertTrue(result.get("background"))
        self.assertEqual(result["status"], "running")
        self.assertTrue(done.wait(5))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not any(
                note.startswith("[subagent result]") for note in injected):
            time.sleep(0.01)
        notes = [note for note in injected if note.startswith("[subagent result]")]
        self.assertTrue(notes)
        self.assertIn("background answer", notes[0])
        self.assertIn(result["session_id"], notes[0])
        self.assertTrue(any(getattr(event, "kind", "") == "subagent.done"
                            for event in events))

    def test_context_fork_inherits_parent_messages(self) -> None:
        cfg = self.config()
        hub = ActivityHub()
        seen: dict[str, list] = {}

        class Fake:
            def __init__(self, config, session=None, lineage=None, hub=None,
                         manager=None):
                self.session = session
                self.outcome, self.last_verification = "complete", "passed"
                self.total_usage = {}

            def run(self, goal, ask_user=None, emit=None, cancelled=None,
                    steer=None):
                seen["messages"] = list(self.session.messages)
                return "forked"

            def close(self):
                pass

        parent = Session.new(cfg.session_dir, "parent")
        parent.append({"role": "user", "content": "parent request"})
        parent.append({"role": "assistant", "content": "parent reply"})
        manager = SubagentManager(cfg, hub=hub, agent_factory=Fake)
        result = manager.run_one(AgentLineage.root("root"), "child task",
                                 agent_name="explore", context="fork",
                                 parent_session=parent)
        self.assertEqual(result["status"], "done")
        roles_contents = [(m.get("role"), m.get("content"))
                          for m in seen["messages"]]
        self.assertIn(("user", "parent request"), roles_contents)
        self.assertIn(("assistant", "parent reply"), roles_contents)

    def test_delegate_tasks_agent_model_and_workspace(self) -> None:
        cfg = self.config()
        hub = ActivityHub()
        seen: list[dict] = []

        class Fake:
            def __init__(self, config, session=None, lineage=None, hub=None,
                         manager=None):
                self.config = config
                seen.append({"model": config.model,
                             "toolsets": set(config.toolsets),
                             "read_only": config.read_only_tools})
                self.outcome, self.last_verification = "complete", "passed"
                self.total_usage = {}

            def run(self, goal, ask_user=None, emit=None, cancelled=None,
                    steer=None):
                return f"{self.config.model}:{goal}"

            def close(self):
                pass

        manager = SubagentManager(cfg, hub=hub, agent_factory=Fake)
        ctx = ToolContext(config=cfg, lineage=AgentLineage.root("root"),
                          subagents=manager, activity_hub=hub,
                          cancelled=lambda: False)
        route = "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free"
        with mock.patch("my_agent.models.ModelCatalog.configured",
                        side_effect=lambda model: replace(cfg, model=model)):
            result = json.loads(delegate_task(
                ctx, goal="use route", agent="explore", model=route))
        self.assertEqual(result["status"], "done")
        self.assertEqual(seen[-1]["model"], route)
        self.assertTrue(seen[-1]["read_only"])
        with mock.patch("my_agent.models.ModelCatalog.configured",
                        side_effect=lambda model: replace(cfg, model=model)):
            fan = json.loads(delegate_tasks(ctx, [
                {"goal": "a", "agent": "general", "model": route},
                {"goal": "b", "agent": "explore"},
            ]))
        self.assertEqual(fan["summary"]["done"], 2)
        models = {item["goal"]: item["model"] for item in fan["results"]}
        self.assertEqual(models["a"], route)

    def test_tui_agent_mention_dock_and_sidebar_badge(self) -> None:
        cfg = self.config()

        async def scenario(app, pilot):
            app._set_landing(False)
            prompt = app.query_one("#prompt")
            prompt.value = "ask @exp"
            app._on_value_changed(prompt.value)
            await pilot.pause()
            self.assertIn("@explore", app._suggestions)
            self.assertIn("subagent", app._suggestion_label("@explore").plain)
            app._handle_text("ask @exp")
            self.assertEqual(prompt.value, "ask @explore")
            manager = app.agent.subagent_manager
            record = manager._hydrate({
                "id": "live-child", "parent_id": "root", "root_id": "root",
                "depth": 1, "goal": "map auth flow", "model": cfg.model,
                "status": "running", "agent": "explore",
                "session_id": "live-child", "elapsed": 1.0,
            }, "live-child")
            record.status = "running"
            manager._records["live-child"] = record
            app._update_activity_bar()
            await pilot.pause()
            dock = app.query_one("#subagent-dock")
            self.assertTrue(dock.display)
            self.assertIn("explore", dock.render().plain)
            self.assertIn("map auth flow", dock.render().plain)
            self.assertIn("Agent", app._sidebar_text().plain)
            self.assertIn("build", app._sidebar_text().plain)
            manager._records.pop("live-child", None)
            app._update_activity_bar()
            await pilot.pause()
            self.assertFalse(dock.display)

        async def wrapper():
            app = AgentApp(cfg)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    def test_reasoning_burst_preserves_text_without_full_refresh(self) -> None:
        cfg = self.config()

        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("Inspect the parser")
            app._begin_work("Thinking")
            await pilot.pause()
            with mock.patch.object(app, "_refresh", wraps=app._refresh) as full_refresh:
                app._on_event("reasoning", {"text": "first "})
                app._on_event("reasoning", {"text": "second "})
                app._on_event("reasoning", {"text": "third"})
                full_refresh.assert_not_called()
                await pilot.pause()
                rows = list(app.query(ThoughtRow))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0].full_text, "first second third")
                self.assertEqual(full_refresh.call_count, 0)
                app._on_event("reasoning", {"text": " fourth"})
                await pilot.pause()
                self.assertEqual(rows[0].full_text, "first second third fourth")
                self.assertEqual(full_refresh.call_count, 0)
            app._done()

        async def wrapper():
            app = AgentApp(cfg)
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    def test_sticky_scroll_coalesces_and_respects_manual_scroll(self) -> None:
        cfg = self.config()

        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("\n".join(f"user line {index}" for index in range(30)))
            await pilot.pause()
            view = app._view()
            view.follow_end()
            await pilot.pause()
            with mock.patch.object(app, "_follow_view", wraps=app._follow_view) as follow_view, \
                    mock.patch.object(view, "follow_end", wraps=view.follow_end) as follow_end:
                app._on_event("reasoning", {"text": "alpha "})
                app._on_event("reasoning", {"text": "beta"})
                for _ in range(3):
                    app._scroll_if_sticky()
                self.assertEqual(follow_view.call_count, 0)
                self.assertEqual(follow_end.call_count, 0)
                await pilot.pause()
                # Burst requests coalesce instead of following once per call.
                self.assertGreaterEqual(follow_view.call_count, 1)
                self.assertLessEqual(follow_view.call_count, 2)
                self.assertEqual(follow_end.call_count, follow_view.call_count)
                self.assertTrue(view.following)
                self.assertIn("alpha beta", app.query_one(ThoughtRow).full_text)
                view.scroll_to(y=0, animate=False, immediate=True)
                await pilot.pause()
                self.assertFalse(view.following)
                follow_view.reset_mock()
                follow_end.reset_mock()
                app._on_event("reasoning", {"text": " gamma"})
                await pilot.pause()
                self.assertEqual(view.scroll_offset.y, 0)
                self.assertFalse(view.following)
                self.assertEqual(follow_view.call_count, 0)
                self.assertEqual(follow_end.call_count, 0)
                # A deferred follow_end must not override a later manual scroll.
                view.scroll_to(y=view.max_scroll_y, animate=False, immediate=True)
                await pilot.pause()
                self.assertTrue(view.following)
                view.follow_end()
                view.scroll_to(y=0, animate=False, immediate=True)
                await pilot.pause()
                self.assertEqual(view.scroll_offset.y, 0)
                self.assertFalse(view.following)
                self.assertIn("alpha beta gamma", app.query_one(ThoughtRow).full_text)
                app._tick()
                self.assertTrue(app.query_one("#jump").display)
            app._done()

        async def wrapper():
            app = AgentApp(cfg)
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    def test_unchanged_subagent_dock_skips_updates_and_manager_list(self) -> None:
        cfg = self.config()

        async def scenario(app, pilot):
            app._set_landing(False)
            manager = app.agent.subagent_manager
            record = manager._hydrate({
                "id": "live-child", "parent_id": "root", "root_id": "root",
                "depth": 1, "goal": "map auth flow", "model": cfg.model,
                "status": "running", "agent": "explore",
                "session_id": "live-child", "elapsed": 1.0,
            }, "live-child")
            record.status = "running"
            manager._records["live-child"] = record
            app._update_activity_bar()
            await pilot.pause()
            dock = app.query_one("#subagent-dock")
            self.assertTrue(dock.display)
            self.assertIn("explore: map auth flow", dock.content)
            with mock.patch.object(manager, "list", side_effect=AssertionError("manager.list")), \
                    mock.patch.object(manager, "snapshot", side_effect=AssertionError("manager.snapshot")), \
                    mock.patch.object(dock, "update", wraps=dock.update) as update:
                for _ in range(3):
                    app._update_activity_bar()
                self.assertEqual(update.call_count, 0)
            record.status = "done"
            with mock.patch.object(manager, "list", side_effect=AssertionError("manager.list")):
                app._update_activity_bar()
            self.assertFalse(dock.display)

        async def wrapper():
            app = AgentApp(cfg)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    def test_commands_agent_and_subagents_list(self) -> None:
        cfg = self.config()

        async def scenario(app, pilot):
            manager = app.agent.subagent_manager
            record = manager._hydrate({
                "id": "child-abc123", "parent_id": "root", "root_id": "root",
                "depth": 1, "goal": "quick job", "model": cfg.model,
                "status": "done", "agent": "explore", "session_id": "child-abc123",
                "elapsed": 1.2, "tokens": 5, "cost": 0.0,
            }, "child-abc123")
            manager._records["child-abc123"] = record
            app._command("/subagents list")
            await pilot.pause()
            self.assertIn("child-abc123", "\n".join(app._history))
            app._command("/subagents info child-abc123")
            await pilot.pause()
            self.assertIn("child-abc123", "\n".join(app._history))
            # Close modal opened by info.
            if app.screen is not app.default_screen:
                await pilot.press("escape")
            app._command("/subagents log child-abc123")
            self.assertIn("no log lines", "\n".join(app._history))
            app._command("/agent list")
            self.assertIn("build", "\n".join(app._history))

        async def wrapper():
            app = AgentApp(cfg)
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())


if __name__ == "__main__":
    unittest.main()
