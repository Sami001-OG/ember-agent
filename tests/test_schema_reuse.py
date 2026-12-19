"""Offline tests for Agent schema-cache invalidation and registry isolation."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import my_agent.agents as agents_module
from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.tools.registry import (Tool, availability_signature, get,
                                     register, revision, schemas, unregister)


class SchemaReuseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self, **overrides: object) -> Config:
        values: dict[str, object] = {
            "workdir": self.root,
            "session_dir": self.root / ".sessions",
            "memory_file": self.root / "memory.json",
            "goals_file": self.root / "goals.json",
            "permissions_file": self.root / "permissions.json",
            "mcp_config": self.root / "mcp.json",
            "custom_models_file": self.root / "custom_models.json",
            "keymap_file": self.root / "keymap.json",
            "log_file": str(self.root / "logs" / "ember.log"),
            "autonomy_mode": "auto",
            "auto_compact": False,
            "toolsets": {"core"},
            "tool_catalog_mode": "all",
            "tracing": False,
            "calibrate_effort": False,
            "background_tasks": False,
        }
        values.update(overrides)
        return Config(**values)  # type: ignore[arg-type]

    @staticmethod
    def _by_name(items: list[dict], name: str) -> dict:
        return next(item for item in items
                    if item["function"]["name"] == name)

    def test_unchanged_calls_reuse_cache_identity_and_stable_order(self) -> None:
        names = ("schema_reuse_a", "schema_reuse_z")
        try:
            for name in names:
                register(Tool(name, f"doc {name}", {"type": "object"},
                              lambda **_: "{}", toolset="core"))
            agent = Agent(self.config())
            self.addCleanup(agent.close)
            with mock.patch("my_agent.graph.schemas",
                            wraps=schemas) as called:
                first = agent._tool_schemas()
                second = agent._tool_schemas()
            self.assertIs(first, second)
            self.assertEqual(called.call_count, 1)
            tool_names = [item["function"]["name"] for item in first]
            self.assertEqual(tool_names, sorted(tool_names))
            self.assertLess(tool_names.index("schema_reuse_a"),
                            tool_names.index("schema_reuse_z"))

            register(Tool("schema_reuse_a", "replacement", {"type": "object"},
                          lambda **_: "{}", toolset="core"), override=True)
            third = agent._tool_schemas()
            self.assertIsNot(first, third)
            self.assertEqual(
                self._by_name(third, "schema_reuse_a")["function"]["description"],
                "replacement")
        finally:
            for name in names:
                unregister(name)

    def test_requires_env_availability_is_keyed_but_other_env_is_not(self) -> None:
        name = "schema_reuse_env_probe"
        env_name = "EMBER_SCHEMA_REUSE_PROBE_ENV"
        unrelated = "EMBER_SCHEMA_REUSE_UNRELATED_ENV"
        register(Tool(name, "env gated", {"type": "object"}, lambda **_: "{}",
                      toolset="core", requires_env=(env_name,)))
        self.addCleanup(unregister, name)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(env_name, None)
            os.environ.pop(unrelated, None)
            self.assertEqual(availability_signature({"core"}),
                             ((env_name, False),))
            agent = Agent(self.config())
            self.addCleanup(agent.close)
            first = agent._tool_schemas()
            names = [item["function"]["name"] for item in first]
            self.assertNotIn(name, names)
            self.assertIs(agent._tool_schemas(), first)

            os.environ[unrelated] = "changed"
            self.assertIs(agent._tool_schemas(), first)

            os.environ[env_name] = "1"
            self.assertEqual(availability_signature({"core"}),
                             ((env_name, True),))
            enabled = agent._tool_schemas()
            self.assertIsNot(first, enabled)
            self.assertIn(name, [item["function"]["name"] for item in enabled])
            self.assertIs(agent._tool_schemas(), enabled)

            os.environ.pop(env_name)
            disabled = agent._tool_schemas()
            self.assertIsNot(enabled, disabled)
            self.assertNotIn(name,
                             [item["function"]["name"] for item in disabled])

    def test_model_led_toggle_and_mcp_set_change_schema_cache(self) -> None:
        name = "mcp__schema_reuse__echo"
        register(Tool(name, "echo", {"type": "object"}, lambda **_: "{}",
                      toolset="mcp"))
        self.addCleanup(unregister, name)
        config = self.config(toolsets={"core", "mcp"})
        agent = Agent(config)
        self.addCleanup(agent.close)
        first = agent._tool_schemas()
        self.assertIn(name, [item["function"]["name"] for item in first])

        config.model_led = True
        filtered = agent._tool_schemas()
        self.assertIsNot(first, filtered)
        self.assertNotIn(name, [item["function"]["name"] for item in filtered])

        agent.mcp.tools[name] = {"server": "schema_reuse", "name": "echo"}
        visible = agent._tool_schemas()
        self.assertIsNot(filtered, visible)
        self.assertIn(name, [item["function"]["name"] for item in visible])
        self.assertIs(agent._tool_schemas(), visible)

    def test_markdown_agent_edits_refresh_without_rereading_each_step(self) -> None:
        agents_root = self.root / ".ember" / "agents"
        agents_root.mkdir(parents=True)
        definition = agents_root / "reviewer.md"
        definition.write_text(
            "---\ndescription: Reviews v1 changes\nmode: subagent\n"
            "toolsets: core\n---\nReview v1.\n", encoding="utf-8")
        dirs = lambda _cfg: [(agents_root, "project")]
        with mock.patch.object(agents_module, "agent_dirs", side_effect=dirs):
            with mock.patch.object(agents_module, "_definition_from_file",
                                   wraps=agents_module._definition_from_file) as read:
                agent = Agent(self.config(toolsets={"core", "intel"}))
                self.addCleanup(agent.close)
                first = agent._tool_schemas()
                self.assertEqual(read.call_count, 1)
                delegate = self._by_name(first, "delegate_task")["function"]
                self.assertIn("Delegate one focused subtask", delegate["description"])
                self.assertIn("Reviews v1 changes", delegate["description"])
                self.assertIn(
                    "Fan out independent subtasks",
                    self._by_name(first, "delegate_tasks")["function"]["description"])
                self.assertIn(
                    "Delegate work to a registered subagent",
                    self._by_name(first, "subagent")["function"]["description"])
                self.assertIs(agent._tool_schemas(), first)
                self.assertIs(agent._tool_schemas(), first)
                self.assertEqual(read.call_count, 1)

                definition.write_text(
                    "---\ndescription: Reviews v2 changes carefully\n"
                    "mode: subagent\ntoolsets: core\n---\nReview v2.\n",
                    encoding="utf-8")
                second = agent._tool_schemas()
                self.assertIsNot(first, second)
                self.assertEqual(read.call_count, 2)
                updated = self._by_name(second, "delegate_task")["function"]
                self.assertIn("Delegate one focused subtask",
                              updated["description"])
                self.assertIn("Reviews v2 changes carefully",
                              updated["description"])
                self.assertNotIn("Reviews v1 changes", updated["description"])
                self.assertIs(agent._tool_schemas(), second)
                self.assertEqual(read.call_count, 2)

    def test_agent_definitions_are_not_read_without_delegation_tools(self) -> None:
        agents_root = self.root / ".ember" / "agents"
        agents_root.mkdir(parents=True)
        definition = agents_root / "reviewer.md"
        definition.write_text(
            "---\ndescription: Reviews initial\nmode: subagent\n---\nBody.\n",
            encoding="utf-8")
        dirs = lambda _cfg: [(agents_root, "project")]
        with mock.patch.object(agents_module, "agent_dirs", side_effect=dirs):
            with mock.patch.object(agents_module, "_definition_from_file",
                                   wraps=agents_module._definition_from_file) as read:
                config = self.config(toolsets={"core"})
                agent = Agent(config)
                self.addCleanup(agent.close)
                first = agent._tool_schemas()
                self.assertEqual(read.call_count, 0)
                names = [item["function"]["name"] for item in first]
                self.assertNotIn("delegate_task", names)

                definition.write_text(
                    "---\ndescription: Reviews edited\nmode: subagent\n"
                    "---\nBody.\n", encoding="utf-8")
                self.assertIs(agent._tool_schemas(), first)
                self.assertEqual(read.call_count, 0)

                config.toolsets = {"core", "intel"}
                shown = agent._tool_schemas()
                self.assertIsNot(first, shown)
                self.assertEqual(read.call_count, 1)
                self.assertIn(
                    "Reviews edited",
                    self._by_name(shown, "delegate_task")["function"]["description"])

    def test_registry_schemas_are_isolated_and_revision_is_mutation_only(self) -> None:
        name = "schema_reuse_mutable"
        parameters = {"type": "object", "properties": {
            "nested": {"type": "object", "properties": {
                "value": {"type": "string"}}}}}
        register(Tool(name, "original doc", parameters, lambda **_: "{}",
                      toolset="core"))
        self.addCleanup(unregister, name)
        first = schemas({"core"})
        entry = self._by_name(first, name)["function"]
        entry["description"] = "mutated"
        entry["parameters"]["properties"]["nested"]["properties"]["value"]["type"] = "number"
        second_entry = self._by_name(schemas({"core"}), name)["function"]
        self.assertEqual(second_entry["description"], "original doc")
        self.assertEqual(
            second_entry["parameters"]["properties"]["nested"]["properties"]["value"]["type"],
            "string")
        self.assertEqual(
            parameters["properties"]["nested"]["properties"]["value"]["type"],
            "string")

        before = revision()
        register(Tool(name + "_shadow", "original", {"type": "object"},
                      lambda **_: "{}", toolset="core"))
        after_register = revision()
        self.assertGreater(after_register, before)
        self.addCleanup(unregister, name + "_shadow")
        before_shadow = revision()
        register(Tool(name + "_shadow", "shadowed", {"type": "object"},
                      lambda **_: "{}", toolset="intel"))
        self.assertEqual(revision(), before_shadow)
        self.assertEqual(get(name + "_shadow").description, "original")
        before_missing = revision()
        unregister(name + "_missing")
        self.assertEqual(revision(), before_missing)
        register(Tool(name + "_shadow", "overwritten", {"type": "object"},
                      lambda **_: "{}", toolset="core"), override=True)
        self.assertGreater(revision(), before_shadow)
        self.assertEqual(get(name + "_shadow").description, "overwritten")


if __name__ == "__main__":
    unittest.main()
