"""Restart and isolation tests for the provider state kept outside the transcript."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from my_agent.config import Config
from my_agent.llm import LLM
from my_agent.session import Session
from tests.test_reasoning_continuation import TOOLS, sse


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.session = Session.new(self.root)
        self.sidecar = self.session.path.with_suffix(".continuations")

    def client(self, **overrides):
        options = dict(model="deepseek/deepseek-flash", api_key="local-test-key",
                       base_url="https://one.invalid/v1", workdir=self.root,
                       session_dir=self.root, persist_continuations=True,
                       stream=True, llm_max_retries=1)
        llm = LLM(Config(**{**options, **overrides}))
        self.addCleanup(llm.close)
        return llm

    def capture(self, turn="one", data="opaque", **options):
        llm = self.client(**options)
        self.session.append({"role": "user", "content": "hi", "ui_turn": turn})
        llm.restore_continuations(self.session)
        llm.client.close()
        llm.client = httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=sse(
                {"choices": [{"delta": {"reasoning_content": data}}]},
                {"choices": [{"delta": {"reasoning_content": "-end", "content": "same"},
                              "finish_reason": "stop"}]}))))
        reply = llm.ask(self.session.messages, TOOLS, lambda text: None)
        self.session.append({"role": "assistant", "content": reply.content, "ui_turn": turn,
                             "reasoning": "display text"})
        llm.save_continuations(self.session)
        return llm

    def replay(self, session=None, client=None, **options):
        session = session or Session.load(self.root, self.session.id)
        llm = client or self.client(**options)
        llm.restore_continuations(session)
        payload = llm._payload(session.messages, TOOLS, False)
        self.assertNotIn("display text", json.dumps(payload))
        return [m["reasoning_content"] for m in payload["messages"] if "reasoning_content" in m]

    def test_exact_turn_streaming_compaction_and_no_transcript_replay(self):
        self.capture().close()
        self.capture("two", "second").close()
        self.assertEqual(self.replay(), ["opaque-end", "second-end"])
        if os.name == "posix":
            self.assertEqual(self.sidecar.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("local-test-key", self.sidecar.read_text())
        self.assertNotIn("one.invalid", self.sidecar.read_text())
        for path in (self.session.path, self.session.log_path):
            if path.exists():
                self.assertNotIn("opaque", path.read_text())
        self.session.messages = self.session.messages[-2:]
        self.session.save()
        self.assertEqual(self.replay(), ["second-end"])
        self.session.messages[-1]["content"] = "edited"
        self.assertEqual(self.replay(self.session), [])
        self.session.messages[-1].update(content="same", ui_turn="different")
        self.assertEqual(self.replay(self.session), [])

    def test_wrong_endpoint_credential_provider_session_and_tab_switch(self):
        first = self.capture()
        for override in (dict(base_url="https://two.invalid/v1"), dict(api_key="other-key"),
                         dict(model="deepseek/other"), dict(model="openrouter/deepseek-flash"),
                         dict(persist_continuations=False)):
            with self.subTest(override=override):
                client = self.client(**override)
                self.assertEqual(self.replay(client=client), [])
                self.assertFalse(client._continuations)
        other = Session.new(self.root)
        other.messages = list(self.session.messages)
        other.save()
        copy = other.path.with_suffix(".continuations")
        copy.write_bytes(self.sidecar.read_bytes())
        copy.chmod(0o600)
        self.assertEqual(self.replay(other, client=first), [])
        self.assertEqual(self.replay(self.session, client=first), ["opaque-end"])

    def test_no_persistence_or_partial_write_does_not_break_memory(self):
        client = self.capture(persist_continuations=False)
        self.assertEqual(self.replay(self.session, client=client), ["opaque-end"])
        self.assertFalse(self.sidecar.exists())
        with patch("my_agent.continuation_store.atomic_write_bytes", side_effect=OSError):
            client = self.capture("two", "new")
        self.assertEqual(self.replay(self.session, client=client), ["new-end"])
        self.assertEqual(self.replay(), [])

    def test_another_client_refresh_and_clear_invalidate_cached_history(self):
        client = self.capture()
        previous = self.session
        self.session = Session.load(self.root, previous.id)
        self.capture("two", "other").close()
        previous.refresh()
        self.assertEqual(self.replay(previous, client=client), ["opaque-end", "other-end"])
        previous.clear()
        self.assertEqual(self.replay(previous, client=client), [])
        self.assertFalse(client._continuations)

    def test_corruption_permissions_and_untrusted_content(self):
        self.capture(data="local-test-key").close()
        self.assertFalse(self.sidecar.exists())
        self.capture("two").close()
        if os.name == "posix":
            self.sidecar.chmod(0o644)
            self.assertEqual(self.replay(), [])
            self.sidecar.chmod(0o600)
        self.sidecar.write_bytes(self.sidecar.read_bytes().replace(b"opaque", b"forged"))
        self.assertEqual(self.replay(), [])
        self.sidecar.write_bytes(b"\x00not valid\n")
        self.assertEqual(self.replay(), [])
        self.capture("three", "valid").close()
        with patch("my_agent.continuation_store._MAX_BYTES", 64):
            self.assertEqual(self.replay(), [])
        self.assertEqual(self.replay(), ["valid-end"])
        self.session.clear()
        self.assertFalse(self.sidecar.exists())
        self.capture("four").close()
        self.session.delete()
        self.assertFalse(self.sidecar.exists())
