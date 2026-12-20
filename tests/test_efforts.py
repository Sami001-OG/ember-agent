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

    def _write_full(self, data):
        cache_path(self.config).write_text(json.dumps({
            "at": 1, "etag": '"x"', **data}), encoding="utf-8")

    def _refresh(self, payload):
        with mock.patch("my_agent.efforts.httpx.get",
                        return_value=httpx.Response(
                            200, json=payload, headers={"etag": '"x"'})):
            return refresh(self.config)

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

    def test_verified_offline_levels_without_catalog(self) -> None:
        lightning = "nvidia/nemotron-3.5-lightning-30b-a3b"
        ultra = "nvidia/nemotron-3-ultra-550b-a55b"
        self.assertEqual(levels_for(self.config, "nim", lightning),
                         {"none", "low", "medium", "high"})
        self.assertEqual(levels_for(self.config, "nvidia", lightning),
                         {"none", "low", "medium", "high"})
        self.assertEqual(levels_for(self.config, "nim", ultra),
                         {"none", "medium", "high"})
        self.assertNotIn("low", levels_for(self.config, "nim", ultra))
        self.assertEqual(
            levels_for(self.config, "nim", "nemotron-3-ultra-550b-a55b"),
            {"none", "medium", "high"})
        # Unknown routes stay unknown; verified levels are route-gated.
        self.assertIsNone(levels_for(self.config, "openai", "gpt-5.2"))
        self.assertIsNone(levels_for(self.config, "openrouter", ultra))
        self.assertIsNone(
            levels_for(self.config, "tokenrouter", "deepseek-flash"))

        # Exact direct DeepSeek models: low/high/max plus disabled thinking
        # advertised as "none" (the llm layer owns that encoding).
        for model in ("deepseek-flash", "deepseek-v4-pro",
                      "deepseek/deepseek-flash", "deepseek/deepseek-v4-pro"):
            self.assertEqual(levels_for(self.config, "deepseek", model),
                             {"none", "low", "high", "max"}, model)
        deepseek_levels = levels_for(self.config, "deepseek", "deepseek-flash")
        self.assertEqual(effort_support(
            "deepseek", "deepseek-flash", deepseek_levels), deepseek_levels)
        self.assertEqual(sanitize_effort(
            "medium", "deepseek", "deepseek-flash", deepseek_levels), "high")
        ultra_levels = levels_for(self.config, "nim", ultra)
        self.assertEqual(
            sanitize_effort("low", "nim", ultra, ultra_levels), "medium")

        # Verified level tables register no additional selectable models.
        from my_agent.model_defaults import BUNDLED_MODELS

        registered = {name for names in BUNDLED_MODELS.values()
                      for name in names}
        self.assertNotIn("deepseek-flash", registered)
        self.assertNotIn("deepseek-v4-pro", registered)

        # A catalog that is silent on these models keeps the verified levels.
        self._write({"openai/gpt-5.2": ["low"]})
        self.assertEqual(levels_for(self.config, "nim", ultra),
                         {"none", "medium", "high"})
        self.assertEqual(levels_for(self.config, "deepseek", "deepseek-v4-pro"),
                         {"none", "low", "high", "max"})

        # A global-only listing cannot replace the verified route levels...
        self._write({ultra: ["high"]})
        self.assertEqual(levels_for(self.config, "nim", ultra),
                         {"none", "medium", "high"})
        # ...but a provider-scoped exact listing can.
        self._write_full({
            "providers": {"nvidia": {ultra: ["high"]}},
            "models": {ultra: ["none", "medium", "high"]}})
        self.assertEqual(levels_for(self.config, "nim", ultra), {"high"})
        # An explicit provider-scoped unsupported verdict beats verified too.
        self._write_full({
            "providers": {},
            "models": {},
            "unsupported": {"providers": {"nvidia": [ultra]},
                            "models": [ultra]}})
        self.assertEqual(levels_for(self.config, "nim", ultra), set())

    def test_toggle_only_lightning_and_deepseek_toggle_effort(self) -> None:
        lightning = "nvidia/nemotron-3.5-lightning-30b-a3b"
        payload = {
            "nvidia": {"models": {
                "lightning": {
                    "id": lightning, "reasoning": True,
                    "reasoning_options": [{"type": "toggle"}]},
                "ultra": {
                    "id": "nvidia/nemotron-3-ultra-550b-a55b",
                    "reasoning": True,
                    "reasoning_options": [
                        {"type": "toggle"},
                        {"type": "effort",
                         "values": ["medium", "high"]}]},
            }},
            "openrouter": {"models": {
                "lightning": {"id": lightning, **_model(["low", "high"])},
                "flash": {"id": "deepseek-flash",
                          **_model(["low", "high", "max"])},
            }},
            "deepseek": {"models": {
                "flash": {
                    "id": "deepseek-flash", "reasoning": True,
                    "reasoning_options": [
                        {"type": "toggle"},
                        {"type": "effort",
                         "values": ["low", "high", "max"]}]},
                "pro": {
                    "id": "deepseek-v4-pro", "reasoning": True,
                    "reasoning_options": [
                        {"type": "toggle"},
                        {"type": "effort",
                         "values": ["low", "high", "max"]}]},
            }},
        }
        self._refresh(payload)
        # Toggle-only in the refreshed catalog: verified NIM profiles apply,
        # not the cross-provider global listing from another gateway.
        self.assertEqual(levels_for(self.config, "nim", lightning),
                         {"none", "low", "medium", "high"})
        self.assertEqual(parse_catalog(payload)[lightning], ["low", "high"])
        # Toggle + effort on the verified NIM route also yields "none".
        self.assertEqual(
            levels_for(self.config, "nim",
                       "nvidia/nemotron-3-ultra-550b-a55b"),
            {"none", "medium", "high"})
        # Direct DeepSeek toggle + effort: "none" is allowed.
        self.assertEqual(levels_for(self.config, "deepseek", "deepseek-flash"),
                         {"none", "low", "high", "max"})
        self.assertEqual(levels_for(self.config, "deepseek", "deepseek-v4-pro"),
                         {"none", "low", "high", "max"})
        # A gateway listing effort without a toggle invents no "none".
        self.assertEqual(
            levels_for(self.config, "openrouter", "deepseek-flash"),
            {"low", "high", "max"})

    def test_tokenrouter_free_never_exposes_none(self) -> None:
        free = "deepseek/deepseek-v4.1-flash-1017-free"
        self.assertEqual(levels_for(self.config, "tokenrouter", free), {"low", "high", "max"})
        self._write({free: ["none", "low"]})
        self.assertEqual(levels_for(self.config, "tokenrouter", free), {"low"})
        # The strip is specific to the TokenRouter route.
        self.assertEqual(levels_for(self.config, "openrouter", free),
                         {"none", "low"})
        self._write({free: ["none"]})
        self.assertEqual(levels_for(self.config, "tokenrouter", free), set())

    def test_opencode_zen_free_1214_offline_levels(self) -> None:
        # Zen's /models lists the free 1214 build at low/high/max; the
        # verified offline table carries it before any catalog fetch.
        self.assertEqual(
            levels_for(self.config, "opencode-zen", "deepseek-v4.1-flash-free"),
            {"low", "high", "max"})
        # The verified table is route-gated, like the NIM/DeepSeek tables.
        self.assertIsNone(
            levels_for(self.config, "openrouter", "deepseek-v4.1-flash-free"))

    def test_tokenrouter_1214_free_verified_levels(self) -> None:
        qualified = "deepseek/deepseek-v4.1-flash-1214-free"
        bare = "deepseek-v4.1-flash-1214-free"
        expected = {"none", "low", "high", "max"}
        # Without any catalog, both qualified and bare route names resolve to
        # the exact accepted levels.
        self.assertEqual(levels_for(self.config, "tokenrouter", qualified),
                         expected)
        self.assertEqual(levels_for(self.config, "tokenrouter", bare),
                         expected)
        # The verified table is route-gated, like the NIM/DeepSeek tables.
        self.assertIsNone(levels_for(self.config, "openrouter", qualified))
        self.assertIsNone(levels_for(self.config, "openrouter", bare))
        # The 1017 free route keeps its "none" strip independently.
        self.assertEqual(
            levels_for(self.config, "tokenrouter",
                       "deepseek/deepseek-v4.1-flash-1017-free"),
            {"low", "high", "max"})

        levels = levels_for(self.config, "tokenrouter", qualified)
        self.assertEqual(effort_support("tokenrouter", qualified, levels),
                         expected)
        # A medium request clamps to the nearest accepted level above it,
        # never down to low.
        self.assertEqual(sanitize_effort("medium", "tokenrouter", qualified,
                                         levels), "high")
        self.assertEqual(sanitize_effort("minimal", "tokenrouter", qualified,
                                         levels), "low")
        self.assertEqual(sanitize_effort("none", "tokenrouter", qualified,
                                         levels), "none")

        cfg = self.config
        cfg.model = f"tokenrouter/{qualified}"
        cfg.api_key = "test-key"
        cfg.reasoning_effort_auto = False
        for requested, sent in (("medium", "high"), ("low", "low"),
                                ("none", "none")):
            cfg.reasoning_effort = requested
            llm = LLM(cfg)
            try:
                payload = llm._payload([], [], False)
                self.assertEqual(payload["reasoning_effort"], sent, requested)
            finally:
                llm.close()

        # A global listing cannot replace the verified route levels, while a
        # provider-scoped exact listing still outranks them -- but is
        # restricted to levels the live route accepts.
        self._write({qualified: ["low", "medium", "high"]})
        self.assertEqual(levels_for(self.config, "tokenrouter", qualified),
                         expected)
        self._write_full({
            "providers": {"tokenrouter": {
                qualified: ["none", "low", "medium", "high", "max"],
                bare: ["low", "medium", "high"]}},
            "models": {qualified: ["none", "low", "high", "max"]}})
        self.assertEqual(levels_for(self.config, "tokenrouter", qualified),
                         expected)
        self.assertEqual(levels_for(self.config, "tokenrouter", bare),
                         {"low", "high"})
        self._write_full({
            "providers": {"tokenrouter": {qualified: ["medium"]}},
            "models": {}})
        self.assertEqual(levels_for(self.config, "tokenrouter", qualified),
                         set())

    def test_exact_levels_outrank_family_and_global_matches(self) -> None:
        # A global exact entry beats a provider-scoped family entry.
        self._write_full({
            "providers": {"tokenrouter": {
                "deepseek/deepseek-v4.1-flash": ["low", "high", "max"]}},
            "models": {
                "deepseek/deepseek-v4.1-flash-1017": ["none", "low", "high"],
                "deepseek/deepseek-v4.1-flash": ["low", "high", "max"]}})
        self.assertEqual(
            levels_for(self.config, "tokenrouter",
                       "deepseek/deepseek-v4.1-flash-1017"),
            {"none", "low", "high"})
        # A provider-scoped exact entry (via its models.dev alias) beats
        # the global exact entry for the same model.
        self._write_full({
            "providers": {"zenmux": {"z-ai/glm-5.4": ["max"]}},
            "models": {"z-ai/glm-5.4": ["low", "high", "max"]}})
        self.assertEqual(levels_for(self.config, "zenmux-ai", "z-ai/glm-5.4"),
                         {"max"})
        # An exact free entry beats the un-free/family intersection...
        self._write({"deepseek/deepseek-v4.1-flash-1017-free": ["low"],
                     "deepseek/deepseek-v4.1-flash-1017":
                         ["none", "low", "high", "max"],
                     "deepseek/deepseek-v4.1-flash": ["low", "high", "max"]})
        self.assertEqual(
            levels_for(self.config, "tokenrouter",
                       "deepseek/deepseek-v4.1-flash-1017-free"),
            {"low"})
        # ...while without it the free variants resolve through the family.
        self._write({"deepseek/deepseek-v4.1-flash-1017":
                         ["none", "low", "high", "max"],
                     "deepseek/deepseek-v4.1-flash": ["low", "high", "max"]})
        self.assertEqual(
            levels_for(self.config, "tokenrouter",
                       "deepseek/deepseek-v4.1-flash-1017-free"),
            {"low", "high", "max"})
        # The shipped catalog's global un-free entry is already an
        # intersection across providers ({high}); the family entry must
        # still win so the verified free route keeps low/high/max.
        self._write({"deepseek/deepseek-v4.1-flash-1017": ["high"],
                     "deepseek/deepseek-v4.1-flash": ["low", "high", "max"]})
        self.assertEqual(
            levels_for(self.config, "tokenrouter",
                       "deepseek/deepseek-v4.1-flash-1017-free"),
            {"low", "high", "max"})

    def test_explicit_false_or_no_effort_option_is_unsupported(self) -> None:
        payload = {
            "openai": {"models": {
                "plain": {"id": "openai/plain",
                          **_model(["low"], reasoning=False)},
                "budget": {"id": "openai/budget-only", "reasoning": True,
                           "reasoning_options": [{
                               "type": "budget_tokens",
                               "values": ["low", "high", "max"]}]},
                "toggle": {"id": "openai/toggle-only", "reasoning": True,
                           "reasoning_options": [{"type": "toggle"}]},
                "noopts": {"id": "openai/no-options", "reasoning": True},
            }},
            "nvidia": {"models": {
                "blocked": {"id": "nvidia/blocked",
                            **_model(["low"], reasoning=False)},
                # No reasoning flag at all: unknown, not unsupported.
                "mystery": {"id": "nvidia/mystery-1017",
                            "reasoning_options": [{
                                "type": "effort", "values": ["low"]}]},
                "mystery-family": {"id": "nvidia/mystery",
                                   **_model(["high"])},
            }},
            "other": {"models": {
                "blocked": {"id": "nvidia/blocked",
                            **_model(["low", "high"])},
                "exact": {"id": "vendor/exact-1017",
                          **_model(["low"], reasoning=False)},
            }},
            "probe": {"models": {
                "family": {"id": "vendor/exact", **_model(["high"])},
            }},
        }
        self._refresh(payload)
        # Explicit false, a non-effort control, a bare toggle on an
        # unverified model, and no options at all: all known-no-effort.
        for model in ("openai/plain", "openai/budget-only",
                      "openai/toggle-only", "openai/no-options"):
            self.assertEqual(levels_for(self.config, "openai", model), set(),
                             model)
        plain = levels_for(self.config, "openai", "openai/plain")
        self.assertEqual(sanitize_effort("high", "openai", "openai/plain",
                                         plain), "")
        # A provider-scoped false blocks the global positive listing.
        self.assertEqual(levels_for(self.config, "nim", "nvidia/blocked"),
                         set())
        # A global explicit exact verdict blocks family fallbacks.
        self.assertEqual(levels_for(self.config, "nim", "vendor/exact-1017"),
                         set())
        # An unknown exact listing (missing reasoning flag) blocks nothing:
        # the family entry still applies.
        self.assertEqual(levels_for(self.config, "nim", "nvidia/mystery-1017"),
                         {"high"})
        parsed = parse_catalog(payload)
        self.assertNotIn("openai/plain", parsed)
        self.assertNotIn("openai/budget-only", parsed)
        self.assertNotIn("nvidia/mystery-1017", parsed)
        self.assertEqual(parsed["nvidia/blocked"], ["low", "high"])

    def test_unsupported_only_catalog_and_legacy_empty_entries(self) -> None:
        self.assertIsNone(levels_for(self.config, "openai", "openai/plain"))
        self._refresh({"openai": {"models": {
            "plain": {"id": "openai/plain", "reasoning": False}}}})
        self.assertEqual(levels_for(self.config, "openai", "openai/plain"),
                         set())
        # The catalog was fetched, so other models are known-no-match too.
        self.assertEqual(levels_for(self.config, "openai", "openai/other"),
                         set())
        # Legacy caches: an explicit empty list blocks the family entry.
        self._write({"acme/widget-1017": [], "acme/widget": ["high"]})
        self.assertEqual(levels_for(self.config, "anything",
                                    "acme/widget-1017"), set())
        self.assertEqual(levels_for(self.config, "anything", "acme/widget"),
                         {"high"})


if __name__ == "__main__":
    unittest.main()
