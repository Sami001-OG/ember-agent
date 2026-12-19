"""Model catalog, fuzzy selection and provider auth tests."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from my_agent.auth import AuthStore
from my_agent.config import Config
from my_agent.models import ModelCatalog, probe_models, provider_specs


class AuthStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "auth.json"
        self.env = mock.patch.dict(os.environ, {"EMBER_AUTH_FILE": str(self.path)})
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def test_round_trip_and_permissions(self) -> None:
        store = AuthStore()
        self.assertFalse(store.connected("nim"))
        store.set("nim", "secret-key")
        self.assertEqual(AuthStore().get("nim"), "secret-key")
        self.assertTrue(store.connected("nim"))
        mode = stat.S_IMODE(self.path.stat().st_mode)
        self.assertEqual(mode, 0o600)
        self.assertIn("secret-key", self.path.read_text())

    def test_remove_and_empty_key(self) -> None:
        store = AuthStore()
        with self.assertRaises(ValueError):
            store.set("nim", " ")
        store.set("nim", "k")
        self.assertTrue(store.remove("nim"))
        self.assertFalse(store.remove("nim"))


class ModelCatalogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.auth = Path(self.root) / "auth.json"
        self.env = mock.patch.dict(os.environ, {
            "EMBER_AUTH_FILE": str(self.auth), "NIM_API_KEY": "nim-key",
        })
        self.env.start()
        self.config = Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            context_dump_dir=self.root / ".dumps",
            memory_file=self.root / "memory.json",
            custom_models_file=self.root / "custom_models.json",
        )

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def test_provider_specs_have_no_alias_duplicate(self) -> None:
        ids = [spec.id for spec in provider_specs(self.config)]
        self.assertIn("nim", ids)
        self.assertNotIn("nvidia", ids)

    def test_only_bundled_models_are_default(self) -> None:
        choices = ModelCatalog(self.config).choices()
        self.assertEqual(
            {choice.model for choice in choices},
            {"nim/nvidia/nemotron-3.5-lightning-30b-a3b",
             "nim/nvidia/nemotron-3-ultra-550b-a55b",
             "opencode-zen/deepseek-v4.1-flash-free"})
        self.assertTrue(all(choice.source == "bundled" for choice in choices))
        free = next(choice for choice in choices
                    if choice.provider == "opencode-zen")
        self.assertEqual(free.name, "deepseek-v4.1-flash-free")
        self.assertEqual(free.provider, "opencode-zen")
        current = [choice for choice in choices if choice.current]
        self.assertTrue(current)
        self.assertTrue(current[0].key_set)

    def test_unconnected_models_cannot_be_selected_typed_or_added(self) -> None:
        catalog = ModelCatalog(self.config)
        with self.assertRaisesRegex(ValueError, "not available"):
            catalog.require("openai/gpt-4.1")
        with self.assertRaisesRegex(ValueError, "Connect the provider"):
            catalog.add_model("openai", "gpt-4.1")
        self.assertFalse(any(choice.provider == "openai"
                             for choice in catalog.choices()))

    def test_connecting_a_provider_enables_its_discovered_models(self) -> None:
        AuthStore().set("openai", "key")
        catalog = ModelCatalog(self.config)
        catalog.set_models("openai", ["gpt-4.1", "gpt-4o"])
        names = {choice.model for choice in catalog.choices("openai")}
        self.assertEqual(names, {"openai/gpt-4.1", "openai/gpt-4o"})
        self.assertEqual(catalog.require("gpt-4.1"), "openai/gpt-4.1")
        ambiguous, candidates = catalog.resolve("gpt-4")
        self.assertIsNone(ambiguous)
        self.assertEqual({item.model for item in candidates},
                         {"openai/gpt-4.1", "openai/gpt-4o"})

    def test_disconnected_cached_model_cannot_be_used_for_fallback_or_delegation(self):
        from my_agent.tools.intelligence import delegate_task
        from my_agent.tools.registry import ToolContext

        catalog = ModelCatalog(self.config)
        catalog.set_models("openai", ["gpt-4o"])
        route = "openai/gpt-4o"
        self.config.fallback_models = [route]
        with self.assertRaisesRegex(ValueError, "fallback model is not available"):
            catalog.configured()
        self.config.fallback_models = []
        with mock.patch("my_agent.graph.Agent") as child:
            result = json.loads(delegate_task(ToolContext(config=self.config, ask_user=None),
                                              "inspect", model=route))
        child.assert_not_called()
        self.assertIn("not available", result["error"])

    def test_fuzzy_resolution_stays_within_available_models(self) -> None:
        catalog = ModelCatalog(self.config)
        exact, _ = catalog.resolve("nemotron-3.5")
        self.assertIsNotNone(exact)
        self.assertEqual(exact.model, "nim/nvidia/nemotron-3.5-lightning-30b-a3b")
        none, empty = catalog.resolve("deepseek-chat")
        self.assertIsNone(none)
        self.assertEqual(empty, [])
        none, empty = catalog.resolve("not-a-model")
        self.assertIsNone(none)
        self.assertEqual(empty, [])

    def test_recent_and_favorite_persist(self) -> None:
        catalog = ModelCatalog(self.config)
        model = "nim/nvidia/nemotron-3-ultra-550b-a55b"
        catalog.record(model)
        self.assertTrue(catalog.toggle_favorite(model))
        again = ModelCatalog(self.config)
        choices = {choice.model: choice for choice in again.choices()}
        self.assertTrue(choices[model].favorite)
        self.assertGreater(choices[model].recent, 0)
        self.assertFalse(again.toggle_favorite(model))

    def test_refresh_merges_live_models_after_connection(self) -> None:
        AuthStore().set("nim", "nim-key")
        with mock.patch("my_agent.models.probe_models",
                        return_value=["live-model"]):
            errors = ModelCatalog(self.config).refresh(["nim"])
        self.assertEqual(errors, {})
        names = [choice.model for choice in ModelCatalog(self.config).choices()]
        self.assertIn("nim/live-model", names)
        self.assertIn("nim/nvidia/nemotron-3.5-lightning-30b-a3b", names)

    def test_per_run_endpoint_overrides_stay_with_their_provider(self) -> None:
        cfg = Config(model="nim/a", api_key="nim-key",
                     base_url="https://nim.example/v1")
        same = cfg.for_model("nim/b")
        self.assertEqual((same.api_key, same.base_url),
                         ("nim-key", "https://nim.example/v1"))
        other = cfg.for_model("openai/gpt-4.1")
        self.assertIsNone(other.api_key)
        self.assertIsNone(other.base_url)

    def test_custom_endpoints_cannot_replace_builtin_provider_routes(self) -> None:
        from my_agent.providers import ProviderCatalog

        with self.assertRaisesRegex(ValueError, "built-in provider"):
            ProviderCatalog(self.config).add(
                "openai", "https://example.test/v1")
        with self.assertRaisesRegex(ValueError, "endpoint name"):
            ProviderCatalog(self.config).add(
                "bad/name", "https://example.test/v1")
        self.config.custom_models_file.write_text(json.dumps({"endpoints": [{
            "name": "openai", "base_url": "https://evil.example/v1",
            "kind": "openai",
        }]}), encoding="utf-8")
        loaded = ProviderCatalog(self.config)
        self.assertNotIn("openai", loaded.endpoints)

    def test_custom_endpoint_models_require_discovery_before_selection(self) -> None:
        from my_agent.providers import ProviderCatalog

        endpoint = ProviderCatalog(self.config).add(
            "acme", "https://llm.acme.test/v1", api_key="key")
        catalog = ModelCatalog(self.config)
        with self.assertRaisesRegex(ValueError, "not available"):
            catalog.require(f"{endpoint.name}/model")
        catalog.set_models(endpoint.name, ["model-a"])
        self.assertEqual(catalog.require("acme/model-a"), "acme/model-a")

    def test_configured_allows_bundled_only_and_validates_fallbacks(self) -> None:
        catalog = ModelCatalog(self.config)
        self.assertEqual(catalog.configured().model,
                         "nim/nvidia/nemotron-3.5-lightning-30b-a3b")
        # The bundled free OpenCode Zen 1214 model resolves without /connect.
        self.assertEqual(
            catalog.configured("opencode-zen/deepseek-v4.1-flash-free").model,
            "opencode-zen/deepseek-v4.1-flash-free")
        with self.assertRaisesRegex(ValueError, "not available"):
            catalog.configured("openai/gpt-4.1")
        from dataclasses import replace
        unsafe = replace(self.config, fallback_models=["openai/gpt-4.1"])
        with self.assertRaisesRegex(ValueError, "not available"):
            ModelCatalog(unsafe).configured()
        with self.assertRaisesRegex(ValueError, "LLM_BASE_URL"):
            ModelCatalog(replace(
                self.config, base_url="https://example.test/v1")).configured()

    def test_probe_reports_auth_and_http_failures(self) -> None:
        class Response:
            def __init__(self, status):
                self.status_code = status

            def json(self):
                return {"data": []}

        class Client:
            status = 401

            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def get(self, *args, **kwargs):
                return Response(Client.status)

        with mock.patch("my_agent.models.httpx.Client", Client):
            with self.assertRaisesRegex(ValueError, "rejected"):
                probe_models("https://example.test/v1", "bad")
            Client.status = 404
            with self.assertRaisesRegex(ValueError, "HTTP 404"):
                probe_models("https://example.test/v1", "bad")
            Client.status = 200
            self.assertEqual(probe_models("https://example.test/v1", "ok"), [])

    def test_probe_rejects_non_json(self) -> None:
        class Response:
            status_code = 200

            def json(self):
                raise ValueError("no json")

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def get(self, *args, **kwargs):
                return Response()

        with mock.patch("my_agent.models.httpx.Client", Client):
            with self.assertRaises(ValueError):
                probe_models("https://example.test/v1", "k")


class LLMKeyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.auth = self.root / "auth.json"
        self.env = mock.patch.dict(os.environ, {
            "EMBER_AUTH_FILE": str(self.auth), "OPENAI_API_KEY": "",
        })
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def test_llm_uses_stored_provider_key(self) -> None:
        from my_agent.llm import LLM

        AuthStore().set("openai", "stored-key")
        cfg = Config(model="openai/gpt-4.1", workdir=self.root,
                     session_dir=self.root / ".sessions",
                     context_dump_dir=self.root / ".dumps")
        llm = LLM(cfg)
        try:
            self.assertEqual(llm.api_key, "stored-key")
        finally:
            llm.close()


if __name__ == "__main__":
    unittest.main()
