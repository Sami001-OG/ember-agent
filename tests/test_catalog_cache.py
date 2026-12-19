"""ModelCatalog disk-cache robustness and concurrency tests (offline)."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from my_agent.config import Config
from my_agent.models import ModelCatalog, ProviderSpec


class CatalogCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.state = self.root / "state"
        self.auth = self.root / "auth.json"
        self.env = mock.patch.dict(os.environ, {
            "AGENT_STATE_DIR": str(self.state),
            "EMBER_AUTH_FILE": str(self.auth),
            "EMBER_OFFLINE": "1",
        })
        self.env.start()
        self.config = Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            context_dump_dir=self.root / ".dumps",
            memory_file=self.root / "memory.json",
            custom_models_file=self.root / "custom_models.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
        )
        self.cache_path = self.state / "model_catalog.json"

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    @staticmethod
    def _spec(name: str, models: tuple[str, ...] = ()) -> ProviderSpec:
        return ProviderSpec(
            id=name, name=name, base_url="https://example.test/v1",
            env="", models=models)

    def _connected(self):
        return (
            mock.patch.object(ModelCatalog, "key_for", lambda self, spec: "k"),
            mock.patch.object(ModelCatalog, "is_connected", lambda self, spec: True),
        )

    def test_instance_writes_merge_fresh_disk_without_dropping_unrelated(self) -> None:
        first = ModelCatalog(self.config)
        second = ModelCatalog(self.config)
        first.set_models("nim", ["nim-one"])
        second.set_models("openai", ["gpt-two"])
        disk = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.assertEqual(set(disk), {"nim", "openai"})
        self.assertEqual(disk["nim"]["models"], ["nim-one"])
        self.assertEqual(disk["openai"]["models"], ["gpt-two"])
        self.assertEqual(second._cache_models("nim"), ["nim-one"])
        fresh = ModelCatalog(self.config)
        self.assertEqual(fresh._cache_models("openai"), ["gpt-two"])

    def test_cache_drops_extra_fields_and_never_persists_keys_or_urls(self) -> None:
        now = time.time()
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps({
            "nim": {
                "models": ["old"], "at": now,
                "api_key": "sk-private", "base_url": "https://private.test/v1",
            },
            "bad": "not-an-entry",
        }), encoding="utf-8")
        catalog = ModelCatalog(self.config)
        self.assertEqual(set(catalog.cache["nim"]), {"models", "at"})
        self.assertNotIn("bad", catalog.cache)
        catalog.set_models("openai", ["new"])
        text = self.cache_path.read_text(encoding="utf-8")
        self.assertNotIn("sk-private", text)
        self.assertNotIn("private.test", text)
        disk = json.loads(text)
        for entry in disk.values():
            self.assertEqual(set(entry), {"models", "at"})

    def test_concurrent_instances_do_not_lose_their_provider_updates(self) -> None:
        count = 8
        catalogs = [ModelCatalog(self.config) for _ in range(count)]
        barrier = threading.Barrier(count, timeout=5)
        failures: list[BaseException] = []

        def write(index: int) -> None:
            try:
                barrier.wait()
                catalogs[index].set_models(f"provider-{index}", [f"model-{index}"])
            except BaseException as exc:  # noqa: BLE001
                failures.append(exc)

        threads = [threading.Thread(target=write, args=(index,))
                   for index in range(count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(failures, [])
        disk = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.assertEqual(set(disk),
                         {f"provider-{index}" for index in range(count)})
        for index in range(count):
            self.assertEqual(disk[f"provider-{index}"]["models"],
                             [f"model-{index}"])

    def test_malformed_entries_and_timestamps_are_stale_but_available(self) -> None:
        future = time.time() + 3600
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps({
            "nim": {"models": ["ok"], "at": "not-a-number"},
            "openai": ["not", "a", "dict"],
            "anthropic": {"models": "not-a-list", "at": time.time()},
            "groq": {"models": [123, None, {"x": 1}, "good", " "], "at": future},
            "deepseek": {"models": ["nan"], "at": float("nan")},
            "mistral": {"models": ["inf"], "at": float("inf")},
            "together": {"models": ["old"], "at": -1},
            "vercel": {"models": ["huge"], "at": 10 ** 400},
        }), encoding="utf-8")
        specs = [
            self._spec(name, ("suggested",))
            for name in ("nim", "openai", "anthropic", "groq",
                         "deepseek", "mistral", "together", "vercel")
        ]
        key_lock, connected_lock = self._connected()
        catalog = ModelCatalog(self.config)
        with mock.patch("my_agent.models.provider_specs", return_value=specs), \
                key_lock, connected_lock:
            choices = {choice.model: choice for choice in catalog.choices()}
            self.assertEqual(catalog._cache_models("nim"), ["ok"])
            self.assertEqual(catalog._cache_models("groq"), ["good"])
            self.assertEqual(catalog._cache_models("openai"), [])
            for name in ("nim", "groq", "deepseek", "mistral", "together", "vercel"):
                self.assertTrue(catalog.is_stale(name, 3600))
            self.assertIn("nim/ok", choices)
            self.assertIn("groq/good", choices)
            self.assertIn("deepseek/nan", choices)
            self.assertIn("vercel/huge", choices)
            self.assertTrue(choices["nim/ok"].stale)
            self.assertTrue(choices["groq/good"].stale)
            self.assertTrue(choices["deepseek/nan"].stale)
            self.assertTrue(choices["vercel/huge"].stale)
            self.assertEqual(catalog.require("nim/ok"), "nim/ok")
            self.assertFalse(any(choice.model == "openai/not"
                                 for choice in choices.values()))
            with mock.patch.object(catalog, "refresh") as refresh:
                catalog.ensure("nim", 3600)
            refresh.assert_called_once_with(["nim"])

    def test_stale_instances_merge_add_model_but_set_models_replaces(self) -> None:
        spec = self._spec("nim")
        first = ModelCatalog(self.config)
        second = ModelCatalog(self.config)
        key_lock, connected_lock = self._connected()
        with mock.patch("my_agent.models.provider_specs", return_value=[spec]), \
                key_lock, connected_lock:
            first.add_model("nim", "one")
            second.add_model("nim", "two")
            first.add_model("nim", "one")
        disk = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.assertEqual(disk["nim"]["models"], ["one", "two"])
        first.set_models("nim", ["replacement"])
        disk = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.assertEqual(disk["nim"]["models"], ["replacement"])

    def test_future_timestamp_does_not_suppress_ensure_refresh(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps({
            "nim": {"models": ["future"], "at": time.time() + 7200},
        }), encoding="utf-8")
        spec = self._spec("nim", ("suggested",))
        key_lock, connected_lock = self._connected()
        catalog = ModelCatalog(self.config)
        with mock.patch("my_agent.models.provider_specs", return_value=[spec]), \
                key_lock, connected_lock:
            self.assertTrue(catalog.is_stale("nim", 3600))
            choice = next(item for item in catalog.choices()
                          if item.model == "nim/future")
            self.assertTrue(choice.stale)
        with mock.patch.object(catalog, "refresh") as refresh:
            catalog.ensure("nim", 3600)
        refresh.assert_called_once_with(["nim"])

    def test_refresh_merges_unrelated_entries_and_honors_cancellation(self) -> None:
        before = ModelCatalog(self.config)
        catalog = ModelCatalog(self.config)
        before.set_models("openai", ["gpt-kept"])
        spec = self._spec("nim")
        key_lock, connected_lock = self._connected()
        with mock.patch("my_agent.models.provider_specs", return_value=[spec]), \
                key_lock, connected_lock, \
                mock.patch("my_agent.models.probe_models",
                           return_value=["live-nim"]), \
                mock.patch("my_agent.efforts.refresh_if_stale", return_value={}):
            errors = catalog.refresh(["nim"])
        self.assertEqual(errors, {})
        disk = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.assertEqual(disk["openai"]["models"], ["gpt-kept"])
        self.assertEqual(disk["nim"]["models"], ["live-nim"])
        text = self.cache_path.read_text(encoding="utf-8")
        self.assertNotIn("example.test", text)
        self.assertNotIn('"k"', text)

        cancelled = threading.Event()

        def cancel_inside_probe(*args, **kwargs):
            cancelled.set()
            return ["must-not-cache"]

        with mock.patch("my_agent.models.provider_specs", return_value=[spec]), \
                key_lock, connected_lock, \
                mock.patch("my_agent.models.probe_models", cancel_inside_probe), \
                mock.patch("my_agent.efforts.refresh_if_stale", return_value={}):
            errors = catalog.refresh(["nim"], cancel=cancelled.is_set)
        self.assertEqual(errors, {"nim": "cancelled"})
        disk = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.assertEqual(disk["nim"]["models"], ["live-nim"])

    def test_concurrent_stale_ensure_coalesces_probes(self) -> None:
        spec = self._spec("nim")
        catalogs = [ModelCatalog(self.config) for _ in range(4)]
        started = threading.Event()
        release = threading.Event()
        calls: list[int] = []
        failures: list[BaseException] = []

        def fake_probe(*args, **kwargs):
            calls.append(1)
            started.set()
            release.wait(5)
            return ["live-nim"]

        def ensure(catalog: ModelCatalog) -> None:
            try:
                catalog.ensure("nim", 3600)
            except BaseException as exc:  # noqa: BLE001
                failures.append(exc)

        key_lock, connected_lock = self._connected()
        with mock.patch("my_agent.models.provider_specs", return_value=[spec]), \
                key_lock, connected_lock, \
                mock.patch("my_agent.models.probe_models", fake_probe), \
                mock.patch("my_agent.efforts.refresh_if_stale", return_value={}):
            leader = threading.Thread(target=ensure, args=(catalogs[0],))
            leader.start()
            self.assertTrue(started.wait(5))
            waiters = [threading.Thread(target=ensure, args=(catalog,))
                       for catalog in catalogs[1:]]
            for thread in waiters:
                thread.start()
            time.sleep(0.1)
            release.set()
            leader.join(10)
            for thread in waiters:
                thread.join(10)
        self.assertEqual(failures, [])
        self.assertEqual(len(calls), 1)
        disk = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.assertEqual(disk["nim"]["models"], ["live-nim"])
        self.assertEqual(catalogs[-1]._cache_models("nim"), ["live-nim"])


if __name__ == "__main__":
    unittest.main()
