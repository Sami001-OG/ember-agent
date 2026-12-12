from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import MagicMock
from unittest.mock import patch
from pathlib import Path

from my_agent.config import Config
from my_agent.graph import Agent, TUI_PROGRESS_PROMPT
from my_agent.tui import AgentApp
from my_agent.verify import VerifyResult
from tests.test_deterministic import ScriptedLLM, call, response


class TuiHealthTests(unittest.TestCase):
    def test_context_event_carries_provider_usage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = Config(workdir=root, session_dir=root / "sessions",
                            memory_file=root / "memory.json",
                            goals_file=root / "goals.json",
                            permissions_file=root / "permissions.json",
                            mcp_config=root / "mcp.json",
                            custom_models_file=root / "custom.json",
                            autonomy_mode="auto", auto_verify=False,
                            checkpoints=False, tracing=False,
                            calibrate_effort=False, adaptive_planning=False,
                            behaviour_probes=False, preload_workspace_map=False)
            agent = Agent(config)
            try:
                agent.llm.close()
                agent.llm = ScriptedLLM([response(
                    "done", usage={"prompt_tokens": 1234, "cached_tokens": 1000,
                                   "completion_tokens": 10})])
                agent.context.llm = agent.llm
                events = []
                agent.run("finish", emit=lambda kind, data: events.append((kind, data)))
                context = [data for kind, data in events if kind == "context"]
                self.assertEqual(len(context), 1)
                self.assertEqual(context[0]["used"], 1234)
                self.assertEqual(context[0]["cached"], 1000)
                self.assertEqual(context[0]["source"], "provider")
                stats = agent.context_stats()
                self.assertEqual(stats["used"], 1234)
                self.assertEqual(stats["source"], "provider")
            finally:
                agent.close()

    def test_tui_connects_mcp_off_the_landing_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            mcp_config = root / "mcp.json"
            mcp_config.write_text(json.dumps({
                "mcpServers": {"fixture": {"url": "https://fixture.invalid/mcp"}}
            }), encoding="utf-8")
            config = Config(
                workdir=root, session_dir=root / "sessions",
                memory_file=root / "memory.json", goals_file=root / "goals.json",
                permissions_file=root / "permissions.json", mcp_config=mcp_config,
                context_dump_dir=root / "context", custom_models_file=root / "custom.json",
                checkpoints=False, tracing=False, calibrate_effort=False,
                background_tasks=False, autonomy_mode="auto",
            )
            transport = MagicMock()
            transport.request.side_effect = [
                {}, {"tools": [{"name": "demo.lookup",
                                "inputSchema": {"type": "object"}}]},
            ]
            with patch("my_agent.mcp.HTTPTransport", return_value=transport) as connect:
                agent = AgentApp(config).agent
                try:
                    connect.assert_not_called()
                    agent.llm.close()
                    scripted = ScriptedLLM([response("Hello."), response("Still here.")])
                    agent.llm = agent.context.llm = scripted
                    self.assertEqual(agent.run("hi"), "Hello.")
                    connect.assert_called_once()
                    names = [schema["function"]["name"] for schema in scripted.tool_schemas[0]]
                    connected = next(name for name in names if name.startswith("mcp__fixture"))
                    self.assertRegex(connected, r"^[A-Za-z0-9_-]{1,64}$")
                    self.assertEqual(agent.run("hi again"), "Still here.")
                    self.assertEqual(json.dumps(scripted.tool_schemas[0]),
                                     json.dumps(scripted.tool_schemas[1]))
                    connect.assert_called_once()
                finally:
                    agent.close()

    def test_tui_sends_user_request_and_tools_without_automatic_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = Config(
                workdir=root, session_dir=root / "sessions",
                memory_file=root / "memory.json", goals_file=root / "goals.json",
                permissions_file=root / "permissions.json", mcp_config=root / "mcp.json",
                context_dump_dir=root / "context", custom_models_file=root / "custom.json",
                autonomy_mode="auto", toolsets={"core"}, tool_catalog_mode="deferred",
                auto_verify=True, verify_command="python -m unittest discover -s tests",
                checkpoints=False, tracing=False, calibrate_effort=False,
                background_tasks=False, max_steps=4, step_checkpoint_fraction=0.25,
            )
            (root / "AGENTS.md").write_text("Do not inject this file.", encoding="utf-8")
            app = AgentApp(config)
            agent = app.agent
            agent.llm.close()
            html = "<!doctype html><p>Cows are social animals.</p>"
            scripted = ScriptedLLM([
                response("Hello!"),
                response(calls=[call("write_file", path="cow.html", content=html)]),
                response("Created cow.html."),
                response(calls=[call("verify", final=True)]),
                response("The check timed out. The HTML edit is unchanged."),
            ])
            agent.llm = agent.context.llm = scripted
            try:
                with patch("my_agent.graph.run_verify") as verify:
                    self.assertEqual(agent.run("hi"), "Hello!")
                    request = "Just make an HTML file with some text about cows."
                    self.assertEqual(agent.run(request), "Created cow.html.")
                    verify.assert_not_called()
                self.assertEqual((root / "cow.html").read_text(encoding="utf-8"), html)
                self.assertEqual([m["role"] for m in scripted.calls[0]], ["system", "user"])
                self.assertRegex(
                    scripted.calls[0][1]["content"],
                    r"\Ahi\n\nEmber turn timing: user prompt given at [\dT:+.-]+; "
                    r"task delivery pending\.\n"
                    r"Previous session turn: none recorded\.\Z",
                )
                self.assertEqual(scripted.calls[0][0]["content"], TUI_PROGRESS_PROMPT)
                self.assertEqual(scripted.calls[0][0], scripted.calls[2][0])
                self.assertEqual(scripted.calls[2][:2], scripted.calls[0][:2])
                self.assertEqual([m["role"] for m in scripted.calls[2]],
                                 ["system", "user", "assistant", "user", "assistant", "tool"])
                self.assertEqual(scripted.calls[1][0], scripted.calls[2][0])
                self.assertTrue(scripted.calls[1][-1]["content"].startswith(request))
                self.assertEqual(scripted.tool_schemas[0], scripted.tool_schemas[2])
                names = {schema["function"]["name"] for schema in scripted.tool_schemas[0]}
                self.assertTrue({"write_file", "web_fetch", "delegate_task", "verify"} <= names)
                self.assertEqual(config.toolsets, {"core"})
                self.assertEqual(agent.last_verification, "unverified")

                timed_out = VerifyResult(
                    config.verify_command, 124, "verification timed out", False,
                    "inconclusive", infrastructure=True)
                with (patch("my_agent.tools.builtin.run_verify",
                            return_value=timed_out) as explicit_check,
                      patch("my_agent.graph.run_verify") as automatic_check):
                    self.assertEqual(agent.run("Try the configured check once."),
                                     "The check timed out. The HTML edit is unchanged.")
                    explicit_check.assert_called_once()
                    automatic_check.assert_not_called()
                self.assertEqual(agent.outcome, "complete")
                self.assertEqual(agent.last_verification, "blocked")
                self.assertEqual(scripted.tool_schemas[-1], scripted.tool_schemas[0])
            finally:
                agent.close()
