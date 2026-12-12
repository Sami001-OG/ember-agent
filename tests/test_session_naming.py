"""AI-generated session names from the first user request."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from my_agent import llm as provider_llm
from my_agent.config import Config, load_config
from my_agent.graph import Agent
from my_agent.llm import ChatResponse
from my_agent.session import Session
from my_agent.tools.intelligence import register_all
from my_agent.trajectory import analyze


class NamingLLM(provider_llm.LLM):
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []
        self.api_mode = "openai"
        self.usage_model = "test/model"
        self.base_url = ""
        self.last_retries = 0
        self.last_interrupted_usage: list[dict] = []
        self.last_attempt_diagnostics: list[dict] = []
        self.last_request_profile = None

    def ask(self, messages, tools=None, on_delta=None) -> ChatResponse:
        self.calls.append(messages or [])
        if not self.responses:
            return ChatResponse("fallback answer", [], {})
        return self.responses.pop(0)


class SessionNamingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        register_all()

    def config(self, **overrides: object) -> Config:
        values: dict[str, object] = {
            "workdir": self.root,
            "session_dir": self.root / ".sessions",
            "context_dump_dir": self.root / ".dumps",
            "memory_file": self.root / "memory.json",
            "goals_file": self.root / "goals.json",
            "permissions_file": self.root / "permissions.json",
            "autonomy_mode": "auto",
            "auto_verify": False,
            "verify_command": "",
            "toolsets": {"core"},
            "checkpoints": False,
            "tracing": False,
            "calibrate_effort": False,
            "adaptive_planning": False,
            "behaviour_probes": False,
            "background_tasks": False,
            "fallback_models": [],
            "ai_session_names": True,
        }
        values.update(overrides)
        return Config(**values)  # type: ignore[arg-type]

    def agent(self, responses: list[ChatResponse], **overrides: object) -> tuple[Agent, NamingLLM]:
        cfg = self.config(**overrides)
        agent = Agent(cfg, session=Session.new(cfg.session_dir))
        agent.llm = agent.context.llm = NamingLLM(responses)
        agent.llm.config = cfg
        return agent, agent.llm  # type: ignore[return-value]

    def test_entrypoint_naming_is_hardcoded_on(self) -> None:
        with mock.patch.dict(os.environ, {"AI_SESSION_NAMES": "0"}):
            self.assertTrue(load_config().ai_session_names)

    def test_new_session_title_source_and_manual_rename(self) -> None:
        session = Session.new(self.root)
        session.append({"role": "user", "content": "Build a lofi island"})
        self.assertEqual(session.title_source, "auto")
        self.assertTrue(session.title.startswith("Build a lofi island"))
        self.assertFalse(session.title_attempted)
        session.rename("Island prototype")
        loaded = Session.load(self.root, session.id)
        self.assertEqual(loaded.title, "Island prototype")
        self.assertEqual(loaded.title_source, "manual")
        self.assertTrue(loaded.title_attempted)

    def test_model_names_the_session_from_the_first_prompt(self) -> None:
        agent, llm = self.agent([
            ChatResponse("answer", [], {"prompt_tokens": 5}),
            ChatResponse('"Parser Workbench."', [], {"prompt_tokens": 2}),
        ], tracing=True)
        self.assertEqual(agent.run("Build a parser", emit=None), "answer")
        self.assertEqual(agent.session.title, "Parser Workbench")
        self.assertEqual(agent.session.title_source, "ai")
        self.assertTrue(agent.session.title_attempted)
        self.assertEqual(len(llm.calls), 2)
        self.assertIn("Build a parser", llm.calls[1][-1]["content"])
        receipt = agent.session.ui_turns()[-1]
        self.assertEqual(receipt["tokens"], 7)
        trace = analyze(agent.config.session_dir / f"{agent.session.id}.trace.jsonl")
        self.assertEqual(trace["usage"]["prompt_tokens"], 7)
        self.assertEqual(trace["phases"]["session_title"]["usage"]["prompt_tokens"], 2)
        self.assertEqual(trace["phases"]["work"]["calls"], 1)
        loaded = Session.load(agent.config.session_dir, agent.session.id)
        self.assertEqual(loaded.title, "Parser Workbench")
        self.assertEqual(loaded.title_source, "ai")

    def test_ai_naming_runs_only_on_the_first_turn(self) -> None:
        agent, llm = self.agent([
            ChatResponse("answer", [], {}),
            ChatResponse("First Name", [], {}),
            ChatResponse("second", [], {}),
        ])
        agent.run("first prompt", emit=None)
        agent.run("second prompt", emit=None)
        self.assertEqual(agent.session.title, "First Name")
        self.assertEqual(len(llm.calls), 3)

    def test_failed_naming_keeps_fallback_and_does_not_retry(self) -> None:
        agent, llm = self.agent([
            ChatResponse("answer", [], {}),
            ChatResponse("", [], {}),
            ChatResponse("second", [], {}),
        ])
        agent.run("name this session", emit=None)
        self.assertTrue(agent.session.title.startswith("Name this session"))
        self.assertTrue(agent.session.title_attempted)
        agent.run("next turn", emit=None)
        self.assertEqual(len(llm.calls), 3)

    def test_manual_title_and_disabled_naming_skip_the_model_call(self) -> None:
        manual_cfg = self.config()
        manual = Agent(manual_cfg, session=Session.new(manual_cfg.session_dir,
                                                       "Manual name"))
        manual.llm = manual.context.llm = NamingLLM([ChatResponse("answer", [], {})])
        manual.run("does not matter", emit=None)
        self.assertEqual(manual.session.title, "Manual name")
        self.assertEqual(len(manual.llm.calls), 1)

        disabled, llm = self.agent([
            ChatResponse("answer", [], {}),
        ], ai_session_names=False)
        disabled.run("first prompt", emit=None)
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(disabled.session.title_source, "auto")

    def test_auxiliary_limits_do_not_leak_into_work_requests(self) -> None:
        model = "tokenrouter/" + provider_llm.TOKENROUTER_CACHE_TESTED_MODEL
        cfg = self.config(model=model, reasoning_effort="high", max_tokens=8192)
        llm = provider_llm.LLM(cfg)
        self.addCleanup(llm.close)
        with llm.auxiliary_budget(ceiling=128):
            payload = llm._payload([], [], False)
            self.assertEqual(payload["max_tokens"], 128)
            self.assertEqual(payload["reasoning_effort"], "low")
        payload = llm._payload([], [], False)
        self.assertEqual(payload["max_tokens"], 8192)
        self.assertEqual(payload["reasoning_effort"], "high")
        self.assertNotIn("prompt_cache_key", payload)
        ordinary = provider_llm.LLM(self.config(model="openai/offline"))
        self.addCleanup(ordinary.close)
        self.assertNotIn("prompt_cache_key", ordinary._payload([], [], False))

    def test_title_truncation_does_not_retry_or_replace_fallback(self) -> None:
        agent, llm = self.agent([
            ChatResponse("answer"),
            ChatResponse("Partial", finish_reason="length"),
        ])
        self.assertEqual(agent.run("Build the parser"), "answer")
        self.assertEqual(agent.session.title_source, "auto")
        self.assertTrue(agent.session.title_attempted)
        self.assertEqual(len(llm.calls), 2)

    def test_compact_naming_uses_the_first_request_without_workspace_context(self) -> None:
        agent, llm = self.agent([ChatResponse("answer"), ChatResponse("Parser Project")],
                                compact_prompt_metadata=True, preload_workspace_map=True)
        goal = "Build a parser"
        with mock.patch.object(agent, "_workspace_map", return_value="Fixture inventory"):
            agent.run(goal)
        self.assertTrue(any("Fixture inventory" in m.get("content", "")
                            for m in llm.calls[0] if m["role"] == "user"))
        self.assertIn(f"<first_request>\n{goal}\n</first_request>", llm.calls[1][-1]["content"])
        self.assertNotIn("Fixture inventory", llm.calls[1][-1]["content"])
        self.assertEqual(agent.session.title, "Parser Project")


if __name__ == "__main__":
    unittest.main()
