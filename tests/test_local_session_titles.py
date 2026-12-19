"""Opt-in local deterministic session titles from load_config through the agent."""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from my_agent.config import Config, load_config
from my_agent.graph import Agent
from my_agent.llm import ChatResponse
from my_agent.session import Session
from my_agent.tools.intelligence import register_all
from tests.test_session_naming import NamingLLM


class LocalSessionTitleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        register_all()

    def temp_paths(self) -> dict[str, Path]:
        return {
            "workdir": self.root / "work",
            "session_dir": self.root / "sessions",
            "context_dump_dir": self.root / "dumps",
            "memory_file": self.root / "memory.json",
            "goals_file": self.root / "goals.json",
            "permissions_file": self.root / "permissions.json",
            "mcp_config": self.root / "mcp.json",
            "custom_models_file": self.root / "custom_models.json",
            "hooks_dir": self.root / "hooks",
            "keymap_file": self.root / "keymap.json",
        }

    def environment(self, **extra: str) -> dict[str, str]:
        paths = self.temp_paths()
        env = {
            "AGENT_WORKDIR": str(paths["workdir"]),
            "AGENT_SESSION_DIR": str(paths["session_dir"]),
            "CONTEXT_DUMP_DIR": str(paths["context_dump_dir"]),
            "AGENT_MEMORY_FILE": str(paths["memory_file"]),
            "AGENT_GOALS_FILE": str(paths["goals_file"]),
            "AGENT_PERMISSIONS_FILE": str(paths["permissions_file"]),
            "MCP_CONFIG": str(paths["mcp_config"]),
            "CUSTOM_MODELS_FILE": str(paths["custom_models_file"]),
            "AGENT_HOOKS_DIR": str(paths["hooks_dir"]),
            "EMBER_KEYMAP_FILE": str(paths["keymap_file"]),
            "AUTO_VERIFY": "0",
            "VERIFY_COMMAND": "",
            "TOOLSETS": "core",
            "CHECKPOINTS": "0",
            "TRACING": "0",
            "CALIBRATE_EFFORT": "0",
            "ADAPTIVE_PLANNING": "0",
            "BEHAVIOUR_PROBES": "0",
            "BACKGROUND_TASKS": "0",
            "LLM_FALLBACK_MODELS": "",
            "PRELOAD_WORKSPACE_MAP": "0",
        }
        env.update(extra)
        return env

    def assert_isolated(self, cfg: Config) -> None:
        root = self.root.resolve()
        for name in self.temp_paths():
            path = getattr(cfg, name)
            self.assertTrue(path.resolve().is_relative_to(root),
                            f"{name} escaped temp root: {path}")

    def load_from_env(self, **extra: str) -> Config:
        with mock.patch.dict(os.environ, self.environment(**extra), clear=True):
            loaded = load_config()
        # Path dataclass defaults are captured at module import; replace them
        # explicitly so every session/path operation stays inside this temp dir.
        cfg = replace(loaded, **self.temp_paths())
        self.assert_isolated(cfg)
        self.assertTrue(cfg.workdir.is_dir())
        self.assertTrue(cfg.session_dir.is_dir())
        self.assertTrue(cfg.context_dump_dir.is_dir())
        return cfg

    def agent(self, cfg: Config, responses: list[ChatResponse],
              session: Session | None = None) -> tuple[Agent, NamingLLM]:
        self.assert_isolated(cfg)
        session = session or Session.new(cfg.session_dir)
        self.assertEqual(session.path.resolve().parent, cfg.session_dir.resolve())
        agent = Agent(cfg, session=session)
        self.addCleanup(agent.close)
        fake = NamingLLM(responses)
        agent.llm = agent.context.llm = fake
        agent.llm.config = cfg
        return agent, fake

    def test_default_and_legacy_switch_keep_ai_naming(self) -> None:
        for extra in ({}, {"AI_SESSION_NAMES": "0"}):
            with self.subTest(extra=extra):
                cfg = self.load_from_env(**extra)
                self.assertTrue(cfg.ai_session_names)
                agent, fake = self.agent(cfg, [
                    ChatResponse("answer", [], {"prompt_tokens": 5}),
                    ChatResponse("Parser Workbench", [], {"prompt_tokens": 2}),
                ])
                self.assertEqual(agent.run("Build a parser", emit=None), "answer")
                self.assertEqual(len(fake.calls), 2)
                self.assertEqual(agent.session.title, "Parser Workbench")
                self.assertEqual(agent.session.title_source, "ai")

    def test_local_titles_opt_in_skips_auxiliary_call_and_persists_fallback(self) -> None:
        cfg = self.load_from_env(EMBER_LOCAL_SESSION_TITLES="1",
                                 AI_SESSION_NAMES="1")
        self.assertFalse(cfg.ai_session_names)
        agent, fake = self.agent(cfg, [
            ChatResponse("answer", [], {"prompt_tokens": 5}),
            ChatResponse("second answer", [], {"prompt_tokens": 4}),
        ])
        prompt = "Build a lofi island"
        self.assertEqual(agent.run(prompt, emit=None), "answer")
        self.assertEqual(len(fake.calls), 1)
        self.assertTrue(agent.session.title.startswith(prompt))
        self.assertEqual(agent.session.title_source, "auto")
        self.assertFalse(agent.session.title_attempted)

        self.assertEqual(agent.run("second turn", emit=None), "second answer")
        self.assertEqual(len(fake.calls), 2)
        loaded = Session.load(cfg.session_dir, agent.session.id)
        self.assertEqual(loaded.title, agent.session.title)
        self.assertEqual(loaded.title_source, "auto")

    def test_local_titles_opt_in_is_explicit(self) -> None:
        for value in ("0", "true", "yes", ""):
            with self.subTest(value=value):
                cfg = self.load_from_env(EMBER_LOCAL_SESSION_TITLES=value)
                self.assertTrue(cfg.ai_session_names)
        cfg = self.load_from_env(EMBER_LOCAL_SESSION_TITLES="1")
        self.assertFalse(cfg.ai_session_names)

    def test_programmatic_config_is_unchanged_by_environment_opt_in(self) -> None:
        with mock.patch.dict(os.environ,
                             self.environment(EMBER_LOCAL_SESSION_TITLES="1"),
                             clear=True):
            default_cfg = Config(**self.temp_paths())
            self.assertFalse(default_cfg.ai_session_names)
            self.assert_isolated(default_cfg)
            cfg = Config(
                ai_session_names=True,
                **self.temp_paths(),
                autonomy_mode="auto",
                auto_verify=False,
                verify_command="",
                toolsets={"core"},
                checkpoints=False,
                tracing=False,
                calibrate_effort=False,
                adaptive_planning=False,
                behaviour_probes=False,
                background_tasks=False,
                fallback_models=[],
            )
        self.assertTrue(cfg.ai_session_names)
        self.assert_isolated(cfg)
        agent, fake = self.agent(cfg, [
            ChatResponse("answer", [], {}),
            ChatResponse("Programmatic Title", [], {}),
        ])
        self.assertEqual(agent.run("Name this session", emit=None), "answer")
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(agent.session.title, "Programmatic Title")
        self.assertEqual(agent.session.title_source, "ai")

    def test_local_titles_preserve_manual_names_and_skip_naming(self) -> None:
        cfg = self.load_from_env(EMBER_LOCAL_SESSION_TITLES="1")
        session = Session.new(cfg.session_dir, "Manual name")
        agent, fake = self.agent(cfg, [ChatResponse("answer", [], {})], session=session)
        self.assertEqual(agent.run("Build a parser", emit=None), "answer")
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(agent.session.title, "Manual name")
        self.assertEqual(agent.session.title_source, "manual")
        self.assertTrue(agent.session.title_attempted)


if __name__ == "__main__":
    unittest.main()
