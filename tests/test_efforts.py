"""Dynamic effort-level discovery from models.dev."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

from my_agent.config import Config
from my_agent.efforts import cache_path, levels_for, parse_catalog, refresh
from my_agent.llm import LLM, effort_support, sanitize_effort


def _model(levels, *, reasoning=True):
    return {
        "reasoning": reasoning,
        "reasoning_options": [{"type": "effort", "values": list(levels)}],
    }


class EffortCatalogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            permissions_file=self.root / "permissions.json",
            goals_file=self.root / "goals.json")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write(self, models):
        cache_path(self.config).write_text(json.dumps({
            "at": 1, "etag": '"x"', "models": models}), encoding="utf-8")

    def test_parse_uses_the_common_exact_set_and_canonical_id(self) -> None:
        payload = {
            "one": {"models": {"glm": {
                "id": "z-ai/glm-5.4", "canonical_model_id": "zhipuai/glm-5.4",
                **_model(["low", "high", "max"])}}},
            "two": {"models": {"glm": {
                "id": "z-ai/glm-5.4", **_model(["low", "high", "max"])}}},
            "three": {"models": {"glm": {
                "id": "z-ai/glm-5.4", **_model(["none", "minimal", "low", "medium",
                                                "high", "xhigh", "max"])}}},
            "four": {"models": {"plain": {
                "id": "plain/model", **_model(["low"], reasoning=False)}}},
        }
        parsed = parse_catalog(payload)
        self.assertEqual(parsed["z-ai/glm-5.4"], ["low", "high", "max"])
        self.assertEqual(parsed["zhipuai/glm-5.4"], ["low", "high", "max"])
        self.assertNotIn("plain/model", parsed)

    def test_missing_catalog_is_none_but_a_missing_model_is_empty(self) -> None:
        self.assertIsNone(levels_for(self.config, "openai", "gpt-5.2"))
        self._write({"openai/gpt-5.2": ["low", "high"]})
        self.assertEqual(levels_for(self.config, "other", "unknown"), set())
        self.assertEqual(sanitize_effort("high", "other", "unknown", set()), "")

    def test_cache_lookup_prefers_the_full_model_and_falls_back_to_bare_id(self) -> None:
        self._write({"z-ai/glm-5.4": ["low", "high", "max"]})
        self.assertEqual(levels_for(self.config, "zenmux-ai", "z-ai/glm-5.4"),
                         {"low", "high", "max"})
        self.assertEqual(levels_for(self.config, "anything", "glm-5.4"),
                         {"low", "high", "max"})
        self.assertEqual(levels_for(self.config, "anything", "other"), set())

    def test_304_keeps_the_last_good_catalog(self) -> None:
        self._write({"z-ai/glm-5.4": ["low", "high", "max"]})
        with mock.patch("my_agent.efforts.httpx.get",
                        return_value=httpx.Response(304)):
            refreshed = refresh(self.config)
        self.assertEqual(refreshed["models"]["z-ai/glm-5.4"],
                         ["low", "high", "max"])

    def test_provider_scoped_levels_and_free_alias_normalization(self) -> None:
        payload = {
            "openai": {"models": {"gpt": {
                "id": "gpt-5.2", **_model(
                    ["none", "low", "medium", "high", "xhigh"])}}},
            "nvidia": {"models": {"nemotron": {
                "id": "nvidia/nemotron-3-ultra-550b-a55b",
                **_model(["none", "medium", "high"])}}},
            "zenmux": {"models": {"ds": {
                "id": "deepseek/deepseek-v4.1-flash",
                **_model(["low", "high", "max"])}}},
            "openrouter": {"models": {"ds": {
                "id": "deepseek/deepseek-v4.1-flash-1017",
                **_model(["none", "low", "high", "max"])}}},
        }
        with mock.patch("my_agent.efforts.httpx.get",
                        return_value=httpx.Response(200, json=payload,
                                                    headers={"etag": '"x"'})):
            refresh(self.config)
        self.assertEqual(
            levels_for(self.config, "openai", "gpt-5.2"),
            {"none", "low", "medium", "high", "xhigh"})
        self.assertEqual(
            levels_for(self.config, "nim", "nvidia/nemotron-3-ultra-550b-a55b"),
            {"none", "medium", "high"})
        # A free, versioned gateway alias resolves to the stable family and
        # the intersection of every published set.
        self.assertEqual(
            levels_for(self.config, "tokenrouter",
                       "deepseek/deepseek-v4.1-flash-1017-free"),
            {"low", "high", "max"})

    def test_anthropic_uses_output_config_effort(self) -> None:
        self._write({"claude-opus-5-5": ["low", "medium", "high", "xhigh", "max"]})
        cfg = self.config
        cfg.model = "anthropic/claude-opus-5-5"
        cfg.api_key = "test-key"
        cfg.reasoning_effort = "xhigh"
        cfg.reasoning_effort_auto = False
        seen = {}

        def send(request):
            seen["body"] = json.loads(request.content)
            seen["version"] = request.headers.get("anthropic-version")
            return httpx.Response(200, json={
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn", "usage": {}})

        llm = LLM(cfg)
        llm.client.close()
        llm.client = httpx.Client(transport=httpx.MockTransport(send))
        try:
            self.assertEqual(llm.ask([{"role": "user", "content": "hi"}]).content, "ok")
        finally:
            llm.close()
        self.assertEqual(seen["body"]["output_config"], {"effort": "xhigh"})
        self.assertEqual(seen["version"], "2026-10-21")

    def test_effort_command_uses_fetched_levels_not_provider_defaults(self) -> None:
        from my_agent.ui.commands_extra import cmd_effort

        self._write({"z-ai/glm-5.4": ["low", "high", "max"]})
        cfg = self.config
        cfg.model = "zenmux-ai/z-ai/glm-5.4"

        class App:
            def __init__(self):
                self.config = cfg
                self.errors = []
                self.applied = []

            def _error(self, text):
                self.errors.append(text)

            def _apply_effort(self, level):
                self.applied.append(level)

        app = App()
        cmd_effort(app, "medium")
        self.assertEqual(app.applied, [])
        self.assertIn("unsupported", app.errors[-1])
        cmd_effort(app, "max")
        self.assertEqual(app.applied, ["max"])

    def test_dynamic_levels_override_provider_and_curated_fallbacks(self) -> None:
        self._write({"deepseek/deepseek-v4.1-flash-1017-free": ["low"]})
        levels = levels_for(self.config, "tokenrouter",
                            "deepseek/deepseek-v4.1-flash-1017-free")
        self.assertEqual(levels, {"low"})
        self.assertEqual(effort_support("tokenrouter",
                         "deepseek/deepseek-v4.1-flash-1017-free", levels), {"low"})
        self.assertEqual(sanitize_effort("max", "tokenrouter",
                         "deepseek/deepseek-v4.1-flash-1017-free", levels), "low")

        cfg = self.config
        cfg.model = "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free"
        cfg.reasoning_effort = "max"
        cfg.reasoning_effort_auto = False
        llm = LLM(cfg)
        try:
            self.assertEqual(llm._payload([], [], False)["reasoning_effort"], "low")
        finally:
            llm.close()


if __name__ == "__main__":
    unittest.main()
