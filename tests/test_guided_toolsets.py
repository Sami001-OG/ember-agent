"""Guided/default tool availability must match the configured toolsets.

Direct calls in guided mode, model-led calls, and deferred dispatch_action
calls all share one eligibility boundary: toolset, env availability,
allowed_tools, and MCP registration. Control tools and normal approval
behavior remain intact.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.llm import ChatResponse, ToolCall
from my_agent.tools.intelligence import register_all
from my_agent.tools.registry import Tool, register, unregister


class FakeLLM:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.responses = list(responses)
        self.tool_names: list[str] = []

    def ask(self, messages, tools=None, on_delta=None) -> ChatResponse:
        self.tool_names = [
            item["function"]["name"] for item in (tools or [])
            if isinstance(item, dict) and "function" in item
        ]
        if not self.responses:
            return ChatResponse("Done.", [], {})
        return self.responses.pop(0)


class GuidedToolsetTests(unittest.TestCase):
    ENV_NAME = "EMBER_GUIDED_TOOLSET_PROBE_ENV"

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        register_all()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self, **overrides: object) -> Config:
        values: dict[str, object] = {
            "workdir": self.root,
            "session_dir": self.root / ".sessions",
            "memory_file": self.root / "memory.json",
            "goals_file": self.root / "goals.json",
            "permissions_file": self.root / "permissions.json",
            "context_dump_dir": self.root / ".dumps",
            "mcp_config": self.root / "mcp.json",
            "custom_models_file": self.root / "custom_models.json",
            "keymap_file": self.root / "keymap.json",
            "log_file": str(self.root / "logs" / "ember.log"),
            "autonomy_mode": "auto",
            "auto_verify": False,
            "auto_compact": False,
            "verify_command": "",
            "toolsets": {"core"},
            "tool_catalog_mode": "deferred",
            "background_tasks": False,
            "tracing": False,
            "calibrate_effort": False,
        }
        values.update(overrides)
        return Config(**values)  # type: ignore[arg-type]

    def add_tool(self, name: str, toolset: str, calls: list[dict],
                 *, requires_env: tuple[str, ...] = (),
                 read_only: bool = True) -> None:
        def handler(ctx, **kwargs):
            calls.append(dict(kwargs))
            return json.dumps({"ok": True, "tool": name})

        register(Tool(
            name, f"probe {name}",
            {"type": "object", "properties": {
                "value": {"type": "integer"}, "x": {"type": "integer"},
                "ok": {"type": "integer"},
            }},
            handler, "low", toolset, read_only, requires_env))
        self.addCleanup(unregister, name)

    def agent(self, responses: list[ChatResponse], **overrides: object
              ) -> tuple[Agent, FakeLLM]:
        cfg = self.config(**overrides)
        agent = Agent(cfg)
        self.addCleanup(agent.close)
        llm = FakeLLM(responses)
        agent.llm = llm
        return agent, llm

    @staticmethod
    def run_call(agent: Agent, name: str, args: dict, *,
                 ask_user=None, goal: str = "find the needle") -> tuple[str, list[str]]:
        agent.llm = FakeLLM([
            ChatResponse("", [ToolCall("1", name, json.dumps(args))], {}),
            ChatResponse("Done.", [], {}),
        ])
        results: list[str] = []

        def emit(kind: str, data: dict) -> None:
            if kind == "tool_result":
                results.append(str(data.get("result") or ""))

        final = agent.run(goal, ask_user=ask_user, emit=emit)
        return final, results

    def test_guided_restricted_toolset_refuses_direct_call_without_handler(self) -> None:
        calls: list[dict] = []
        self.add_tool("probe_intel_tool", "intel", calls)
        agent, llm = self.agent([], toolsets={"core"})

        final, results = self.run_call(agent, "probe_intel_tool", {})

        self.assertEqual(calls, [])
        self.assertEqual(len(results), 1)
        self.assertIn("Unknown tool: probe_intel_tool", results[0])
        self.assertNotIn("probe_intel_tool", llm.tool_names)
        self.assertEqual(final, "Done.")

    def test_guided_allowed_toolset_executes_direct_call(self) -> None:
        calls: list[dict] = []
        self.add_tool("probe_core_tool", "core", calls)
        agent, _ = self.agent([], toolsets={"core"})

        _, results = self.run_call(agent, "probe_core_tool", {"value": 1})

        self.assertEqual(calls, [{"value": 1}])
        self.assertEqual(len(results), 1)
        self.assertIn('"ok": true', results[0])

    def test_model_led_matches_guided_toolset_eligibility(self) -> None:
        calls: list[dict] = []
        self.add_tool("probe_intel_tool", "intel", calls)
        self.add_tool("probe_core_tool", "core", calls)
        agent, _ = self.agent([], model_led=True, toolsets={"core"})

        _, restricted = self.run_call(agent, "probe_intel_tool", {})
        self.assertIn("Unknown tool: probe_intel_tool", restricted[0])
        self.assertEqual(calls, [])

        _, allowed = self.run_call(agent, "probe_core_tool", {})
        self.assertEqual(calls, [{}])
        self.assertIn('"ok": true', allowed[0])

    def test_dispatch_action_enforces_eligibility_in_both_modes(self) -> None:
        for model_led in (False, True):
            with self.subTest(model_led=model_led):
                calls: list[dict] = []
                name = f"probe_intel_dispatch_{int(model_led)}"
                allowed_name = f"probe_core_dispatch_{int(model_led)}"
                self.add_tool(name, "intel", calls)
                self.add_tool(allowed_name, "core", calls)
                agent, _ = self.agent([], model_led=model_led,
                                      toolsets={"core"})

                _, restricted = self.run_call(agent, "dispatch_action", {
                    "id": name, "args": {"x": 1}})
                self.assertIn(f"Unknown tool: {name}", restricted[0])
                self.assertEqual(calls, [])

                _, allowed = self.run_call(agent, "dispatch_action", {
                    "id": allowed_name, "args": {"x": 2}})
                self.assertEqual(calls, [{"x": 2}])
                self.assertIn('"ok": true', allowed[0])

    def test_availability_and_allowlist_apply_to_guided_and_dispatch(self) -> None:
        for model_led in (False, True):
            with self.subTest(model_led=model_led):
                calls: list[dict] = []
                env_tool = f"probe_env_{int(model_led)}"
                deny_tool = f"probe_denied_{int(model_led)}"
                self.add_tool(env_tool, "core", calls,
                              requires_env=(self.ENV_NAME,))
                self.add_tool(deny_tool, "core", calls)
                agent, _ = self.agent(
                    [], model_led=model_led, toolsets={"core"},
                    allowed_tools={"probe_env_0", "probe_env_1"})

                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop(self.ENV_NAME, None)
                    _, unavailable = self.run_call(agent, env_tool, {})
                    self.assertIn(f"Unknown tool: {env_tool}", unavailable[0])
                    self.assertEqual(calls, [])

                    # Direct calls and dispatch must both enforce allowed_tools.
                    _, denied_direct = self.run_call(agent, deny_tool, {})
                    self.assertIn(f"Unknown tool: {deny_tool}", denied_direct[0])
                    _, denied_dispatch = self.run_call(agent, "dispatch_action", {
                        "id": deny_tool, "args": {}})
                    self.assertIn(f"Unknown tool: {deny_tool}", denied_dispatch[0])
                    self.assertEqual(calls, [])

                    os.environ[self.ENV_NAME] = "present"
                    _, available = self.run_call(agent, env_tool, {"ok": 1})
                    self.assertEqual(calls, [{"ok": 1}])
                    self.assertIn('"ok": true', available[0])

    def test_allowed_tools_and_approvals_still_govern_allowed_tools(self) -> None:
        calls: list[dict] = []
        self.add_tool("probe_core_tool", "core", calls)
        agent, _ = self.agent([], toolsets={"core"},
                              autonomy_mode="approval",
                              allowed_tools={"probe_core_tool"})

        asked: list[str] = []
        _, denied = self.run_call(
            agent, "probe_core_tool", {},
            ask_user=lambda question, options=None: asked.append(question) or "d")
        self.assertTrue(asked)
        self.assertIn("denied", denied[0].lower())
        self.assertEqual(calls, [])

        _, approved = self.run_call(
            agent, "probe_core_tool", {},
            ask_user=lambda question, options=None: "a")
        self.assertEqual(calls, [{}])
        self.assertIn('"ok": true', approved[0])

    def test_disallowed_tool_is_refused_before_approval_prompt(self) -> None:
        calls: list[dict] = []
        self.add_tool("probe_core_tool", "core", calls)
        agent, _ = self.agent([], toolsets={"core"},
                              autonomy_mode="approval",
                              allowed_tools={"calculator"})
        asked: list[str] = []

        _, results = self.run_call(
            agent, "probe_core_tool", {},
            ask_user=lambda question, options=None: asked.append(question) or "a")

        self.assertIn("Unknown tool: probe_core_tool", results[0])
        self.assertEqual(asked, [])
        self.assertEqual(calls, [])

    def test_mcp_registration_is_required_in_guided_and_model_led_modes(self) -> None:
        for model_led in (False, True):
            with self.subTest(model_led=model_led):
                calls: list[dict] = []
                name = f"mcp__probe__echo_{int(model_led)}"
                self.add_tool(name, "mcp", calls)
                agent, _ = self.agent([], model_led=model_led,
                                      toolsets={"core", "mcp"})

                _, unregistered = self.run_call(agent, name, {})
                self.assertIn(f"Unknown tool: {name}", unregistered[0])
                self.assertEqual(calls, [])

                agent.mcp.tools[name] = {"server": "probe", "name": "echo"}
                _, registered = self.run_call(agent, name, {})
                self.assertEqual(calls, [{}])
                self.assertIn('"ok": true', registered[0])

    def test_deferred_control_tools_remain_usable(self) -> None:
        agent, _ = self.agent([], toolsets={"core"},
                              tool_catalog_mode="deferred")

        _, searched = self.run_call(agent, "tool_search", {"query": "calculator"})
        payload = json.loads(searched[0])
        self.assertIn("calculator",
                      {row["name"] for row in payload.get("results", [])})

        _, described = self.run_call(agent, "tool_describe", {"id": "calculator"})
        payload = json.loads(described[0])
        self.assertEqual(payload.get("id"), "calculator")

        _, dispatched = self.run_call(agent, "dispatch_action", {
            "id": "calculator", "args": {"expression": "6*7"}})
        self.assertEqual(json.loads(dispatched[0]).get("result"), 42)

        # Control tools stay wrappers: dispatch_action cannot invoke them.
        _, control_target = self.run_call(agent, "dispatch_action", {
            "id": "tool_search", "args": {"query": "calculator"}})
        self.assertIn("Unknown tool: tool_search", control_target[0])

    def test_non_core_deferred_toolsets_match_offered_schemas(self) -> None:
        controls = {"tool_search", "tool_describe", "dispatch_action"}
        for model_led in (False, True):
            with self.subTest(model_led=model_led, toolset="web"):
                calls: list[dict] = []
                core_calls: list[dict] = []
                self.add_tool(f"probe_web_only_{int(model_led)}", "web", calls)
                self.add_tool(f"probe_core_only_{int(model_led)}", "core",
                              core_calls)
                web_name = f"probe_web_only_{int(model_led)}"
                core_name = f"probe_core_only_{int(model_led)}"
                agent, _ = self.agent(
                    [], model_led=model_led, toolsets={"web"},
                    tool_catalog_mode="deferred")

                offered = {schema["function"]["name"]
                           for schema in agent._tool_schemas()}
                self.assertTrue(controls <= offered)
                self.assertNotIn("read_file", offered)
                self.assertNotIn(core_name, offered)
                self.assertNotIn(web_name, offered)

                _, restricted = self.run_call(agent, core_name, {})
                self.assertIn(f"Unknown tool: {core_name}", restricted[0])
                self.assertEqual(core_calls, [])

                _, searched = self.run_call(agent, "tool_search",
                                            {"query": "probe web only"})
                rows = json.loads(searched[0]).get("results", [])
                self.assertIn(web_name, {row["name"] for row in rows})

                _, described = self.run_call(agent, "tool_describe",
                                             {"id": web_name})
                self.assertEqual(json.loads(described[0]).get("id"), web_name)

                _, dispatched = self.run_call(agent, "dispatch_action", {
                    "id": web_name, "args": {"x": 3}})
                self.assertEqual(calls, [{"x": 3}])
                self.assertIn('"ok": true', dispatched[0])

            with self.subTest(model_led=model_led, toolset="intel"):
                calls = []
                core_calls = []
                self.add_tool(f"probe_intel_only_{int(model_led)}", "intel",
                              calls)
                intel_name = f"probe_intel_only_{int(model_led)}"
                self.add_tool(f"probe_intel_core_{int(model_led)}", "core",
                              core_calls)
                core_name = f"probe_intel_core_{int(model_led)}"
                agent, _ = self.agent(
                    [], model_led=model_led, toolsets={"intel"},
                    tool_catalog_mode="deferred")

                offered = {schema["function"]["name"]
                           for schema in agent._tool_schemas()}
                self.assertTrue(controls <= offered)
                self.assertTrue({"clarify", "todo"} <= offered)
                self.assertNotIn("read_file", offered)
                self.assertNotIn("web_search", offered)

                _, restricted = self.run_call(agent, core_name, {})
                self.assertIn(f"Unknown tool: {core_name}", restricted[0])
                self.assertEqual(core_calls, [])

                _, dispatched = self.run_call(agent, "dispatch_action", {
                    "id": intel_name, "args": {"ok": 4}})
                self.assertEqual(calls, [{"ok": 4}])
                self.assertIn('"ok": true', dispatched[0])

                _, searched = self.run_call(agent, "tool_search",
                                            {"query": "session search"})
                rows = json.loads(searched[0]).get("results", [])
                self.assertIn("session_search",
                              {row["name"] for row in rows})
                self.assertNotIn("web_search",
                                 {row["name"] for row in rows})

    def test_registered_alias_tools_obey_toolset_restriction(self) -> None:
        for alias, args in (
            ("subagent", {"prompt": "check"}),
            ("delegate_task", {"goal": "check"}),
        ):
            with self.subTest(alias=alias):
                agent, _ = self.agent([], toolsets={"core"})
                with mock.patch.object(agent.subagent_manager, "run_one") as run_one:
                    _, results = self.run_call(agent, alias, args)
                self.assertIn(f"Unknown tool: {alias}", results[0])
                run_one.assert_not_called()

        agent, _ = self.agent([], toolsets={"core", "intel"})
        with mock.patch.object(agent.subagent_manager, "run_one",
                               return_value={"status": "done",
                                             "answer": "checked"}) as run_one:
            _, results = self.run_call(agent, "subagent", {"prompt": "check"})
        run_one.assert_called_once()
        self.assertIn("checked", results[0])

        # Unregistered compatibility names cannot act as a bypass either.
        narrow, _ = self.agent([], toolsets={"core", "web", "intel"})
        for alias in ("webfetch", "edit"):
            with self.subTest(unregistered_alias=alias):
                _, results = self.run_call(narrow, alias, {})
                self.assertIn(f"Unknown tool: {alias}", results[0])


if __name__ == "__main__":
    unittest.main()
