"""Offline regressions for persistence, redirects, execution and usage."""

from __future__ import annotations

import errno
import gzip
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from my_agent.config import Config
from my_agent.graph import Agent
from my_agent.llm import ChatResponse, ToolCall
from my_agent.pricing import cost_breakdown
from my_agent.requirements import evaluate, parse_requirements
from my_agent.session import Session, SessionConflictError
from my_agent.tools.processes import ProcessManager, _CAN_WAIT_WITHOUT_REAPING, run_foreground
from my_agent.tools.web import _request_following_checked_redirects
from my_agent.usage_ledger import archive_segments, ledger_path, record_turn, summarize


class ReliabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_prompt_titles_are_distinct_persisted_and_do_not_replace_manual_names(self):
        first, second = Session.new(self.root), Session.new(self.root)
        self.assertNotEqual(first.display_title, second.display_title)
        prompt = {"role": "user", "content": "  build a 3D lofi island\n\nMore details"}
        for session in (first, second):
            session.append(prompt)
            session.append({"role": "user", "content": "change the colors"})
            self.assertTrue(session.title.startswith("Build a 3D lofi island · "))
            self.assertEqual(Session.load(self.root, session.id).title, session.title)
        self.assertNotEqual(first.title, second.title)
        first.rename("Island prototype")
        first.append(prompt)
        self.assertEqual(first.display_title, "Island prototype")
        self.assertEqual({row["title"] for row in Session.list(self.root)},
                         {"Island prototype", second.title})

    def test_generic_legacy_title_is_readable_without_rewriting_history(self):
        session = Session.new(self.root, "Ember session")
        session.messages = [{"role": "user", "content": "inspect the render"}]
        session.save()
        original = session.path.read_bytes()
        loaded = Session.load(self.root, session.id)
        self.assertTrue(loaded.display_title.startswith("Inspect the render · "))
        self.assertEqual(Session.list(self.root)[0]["title"], loaded.display_title)
        self.assertEqual(session.path.read_bytes(), original)

    def test_two_process_writers_preserve_repeated_messages(self) -> None:
        session = Session.new(self.root)
        session.append({"role": "user", "content": "start"})
        second_client = Session.load(self.root, session.id)
        command = [
            sys.executable, "-c",
            "from pathlib import Path; import sys; from my_agent.session import Session; "
            "s=Session.load(Path(sys.argv[1]),sys.argv[2]); "
            "[s.append({'role':'assistant','content':'same'}) for i in range(24)]",
            str(self.root), session.id,
        ]
        with subprocess.Popen(command) as first, subprocess.Popen(command) as second:
            self.assertEqual(first.wait(timeout=10), 0)
            self.assertEqual(second.wait(timeout=10), 0)
        second_client.rename("New title")
        restored = Session.load(self.root, session.id)
        self.assertEqual(len(restored.messages), 49)
        self.assertEqual(restored.title, "New title")
        self.assertEqual(Session.list(self.root)[0]["messages"], "49")
        with self.assertRaises(SessionConflictError):
            session.save()

    def test_no_concurrent_agent_turn_lease(self) -> None:
        session = Session.new(self.root)
        session.save()
        second = Session.load(self.root, session.id)
        with session.turn():
            with self.assertRaises(SessionConflictError), second.turn():
                self.fail("overlapping turn acquired the lease")
        with second.turn():
            second.rename("Next turn")

    def test_interrupted_utf8_tail_recovers_and_accepts_new_append(self) -> None:
        session = Session.new(self.root)
        session.append({"role": "user", "content": "start"})
        session.append({"role": "user", "content": "valid"})
        with session.log_path.open("ab") as file:
            file.write(b'{"seq":3,"message":{"content":"\xe2')
        session.append({"role": "user", "content": "next"})
        restored = Session.load(self.root, session.id)
        self.assertEqual([row["content"] for row in restored.messages],
                         ["start", "valid", "next"])
        self.assertEqual(Session.list(self.root)[0]["messages"], "3")

    def test_missing_implementation_cannot_satisfy_literal_probe(self) -> None:
        (self.root / "SPEC.md").write_text("normalize([1]) == [1]\n", encoding="utf-8")
        ledger = evaluate(self.root, parse_requirements(self.root, "Implement the SPEC"))
        self.assertEqual([item.target for item in ledger.missing()], ["normalize"])

    def test_finished_jobs_do_not_consume_active_capacity(self) -> None:
        manager = ProcessManager(self.root)
        self.addCleanup(manager.close)
        for _ in range(35):
            job = manager.start("true")
            self.assertEqual(manager.wait(job.id)["returncode"], 0)
        self.assertLessEqual(len(manager.list()), 32)
        self.assertTrue(job.log_path.exists())

    @unittest.skipUnless(_CAN_WAIT_WITHOUT_REAPING and Path("/proc/self/stat").exists(),
                         "requires non-reaping waits and Linux process state")
    def test_wait_cleans_up_a_silent_background_descendant(self) -> None:
        import signal

        manager = ProcessManager(self.root)
        self.addCleanup(manager.close)
        job = manager.start("sleep 30 </dev/null >/dev/null 2>&1 & printf %s $!")
        self.assertEqual(manager.wait(job.id, timeout=3)["returncode"], 0)
        pid = int(manager.log(job.id))
        stat = Path(f"/proc/{pid}/stat")

        def alive():
            try:
                return stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
            except (FileNotFoundError, ProcessLookupError):
                return False

        try:
            deadline = time.monotonic() + 2
            while alive() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertFalse(alive(), "child survived after its shell exited")
        finally:
            if alive():
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def test_foreground_cancel_reaps_the_group_leader(self) -> None:
        result = run_foreground(["sleep", "30"], self.root, 5, cancelled=lambda: True)
        self.assertTrue(result["cancelled"])

    def test_run_result_understands_failed_verification_without_calling_model(self) -> None:
        cfg = Config(workdir=self.root, session_dir=self.root / "sessions",
                     mcp_config=self.root / "mcp.json", memory_file=self.root / "memory.json",
                     checkpoints=False, tracing=False, calibrate_effort=False)
        (self.root / "SPEC.md").write_text("normalize([1]) == [1]\n", encoding="utf-8")
        with patch("my_agent.graph.LLM") as model:
            model.return_value.ask.return_value = ChatResponse("Done", [], {})
            agent = Agent(cfg)
            self.addCleanup(agent.close)
            events = []
            agent.run("Implement the SPEC", emit=lambda kind, data: events.append((kind, data)))
        self.assertEqual(events[-1][0], "turn_result")
        self.assertEqual(events[-1][1]["outcome"], "incomplete")
        self.assertEqual(events[-1][1]["verification"], "unverified")

    def test_a_change_after_manual_verification_invalidates_the_verdict(self) -> None:
        cfg = Config(workdir=self.root, session_dir=self.root / "sessions",
                     mcp_config=self.root / "mcp.json", memory_file=self.root / "memory.json",
                     checkpoints=False, tracing=False, calibrate_effort=False,
                     auto_verify=False, autonomy_mode="auto", verify_command="printf ok")
        with patch("my_agent.graph.LLM") as model:
            model.return_value.ask.side_effect = [
                ChatResponse("", [ToolCall("check", "verify", "{}")], {}),
                ChatResponse("", [ToolCall("edit", "write_file",
                    '{"path":"result.txt","content":"new content"}')], {}),
                ChatResponse("Done", [], {}),
            ]
            agent = Agent(cfg)
            self.addCleanup(agent.close)
            events = []
            agent.run("Run the check and update result.txt",
                      emit=lambda kind, data: events.append((kind, data)))
        self.assertEqual((self.root / "result.txt").read_text(), "new content")
        self.assertEqual(events[-1][1]["verification"], "unverified")

    def test_usage_model_rows_share_one_turn_and_archive_preserves_cost(self) -> None:
        config = SimpleNamespace(session_dir=self.root / "sessions")
        with patch.dict(os.environ, {"AGENT_STATE_DIR": str(self.root / "state")}):
            record_turn(config, "s", "openai/gpt-4o", {"prompt_tokens": 1000},
                        5, retries=1, turn_id="shared")
            record_turn(config, "s", "custom/model", {"completion_tokens": 100,
                        "provider_cost_usd": 0.002}, 5, retries=1, turn_id="shared")
            active = ledger_path(config)
            closed = active.with_name("usage-closed.jsonl")
            active.rename(closed)
            os.utime(closed, (time.time() - 172800,) * 2)
            before = summarize(config)
            archive = self.root / "archive"
            self.assertEqual(archive_segments(config, archive, 1), 1)
            self.assertEqual(summarize(config, archive=archive), before)
        self.assertEqual(before["totals"]["turns"], 1)
        self.assertEqual(before["totals"]["steps"], 5)
        self.assertEqual(before["totals"]["retries"], 1)
        self.assertAlmostEqual(before["totals"]["reported_cost"], 0.002)
        self.assertAlmostEqual(before["totals"]["estimated_cost"], 0.0025)
        self.assertIsNone(cost_breakdown({"prompt_tokens": 100}, "proxy/gpt-4o")["total"])


    def test_cross_filesystem_archive_copies_before_removing_source(self) -> None:
        config = SimpleNamespace(session_dir=self.root / "sessions")
        dest = self.root / "archive"
        with patch.dict(os.environ, {"AGENT_STATE_DIR": str(self.root / "state")}):
            segment = ledger_path(config).with_name("usage-older.jsonl")
            segment.write_text('{"id":"counted","prompt_tokens":5}\n')
            os.utime(segment, (1, 1))
            replace = os.replace

            def move(source, target):
                if source == segment:
                    raise OSError(errno.EXDEV, "separate filesystems")
                self.assertTrue(segment.exists())
                return replace(source, target)

            with patch("my_agent.usage_ledger.os.replace", side_effect=move):
                self.assertEqual(archive_segments(config, dest, 0), 1)
            self.assertFalse(segment.exists())
            self.assertEqual(summarize(config, archive=dest)["totals"]["prompt_tokens"], 5)


class RedirectReliabilityTests(unittest.TestCase):
    def test_ipv6_host_and_query_do_not_cross_origin(self) -> None:
        requests = []

        def respond(request):
            requests.append(request)
            if len(requests) == 1:
                return httpx.Response(302, headers={"location": "/same?keep=1"})
            if len(requests) == 2:
                return httpx.Response(302, headers={"location": "https://b.test:8443/end?drop=1"})
            return httpx.Response(200, stream=httpx.ByteStream(gzip.compress(b"ok")),
                                  headers={"content-encoding": "gzip"})

        dns_result = [(socket.AF_INET6, socket.SOCK_STREAM, 6, "",
                       ("2606:4700:4700::1111", 8443, 0, 0))]
        with patch("my_agent.tools.web.socket.getaddrinfo", return_value=dns_result) as dns:
            with httpx.Client(transport=httpx.MockTransport(respond)) as client:
                response = _request_following_checked_redirects(
                    client, "GET", "https://[2606:4700:4700::1111]:8443/start",
                    headers={"host": "ignored.test", "X-Private-Header": "value"},
                    params={"original": "one"})
        self.assertEqual(response.text, "ok")
        self.assertEqual(dns.call_count, 3)
        self.assertEqual(requests[0].headers.get_list("Host"),
                         ["[2606:4700:4700::1111]:8443"])
        self.assertEqual(requests[0].url.query, b"original=one")
        self.assertEqual(requests[1].url.query, b"keep=1")
        self.assertEqual(requests[1].headers["X-Private-Header"], "value")
        self.assertFalse(requests[2].url.query)
        self.assertNotIn("X-Private-Header", requests[2].headers)
        self.assertEqual(requests[2].headers["Host"], "b.test:8443")

    def test_cross_origin_body_preserving_redirect_is_rejected(self) -> None:
        transport = httpx.MockTransport(lambda request: httpx.Response(
            307, headers={"location": "https://elsewhere.test/resource"}))
        with patch("my_agent.tools.web.socket.getaddrinfo",
                   return_value=[(2, 1, 6, "", ("8.8.8.8", 443))]) as dns:
            with httpx.Client(transport=transport) as client, self.assertRaisesRegex(
                    ValueError, "would replay"):
                _request_following_checked_redirects(
                    client, "POST", "https://example.test/", json={"sample": 1})
        self.assertEqual(dns.call_count, 1)

    def test_response_size_bound(self) -> None:
        transport = httpx.MockTransport(lambda request: httpx.Response(
            200, content=b"12345"))
        with patch("my_agent.tools.web.socket.getaddrinfo",
                   return_value=[(2, 1, 6, "", ("8.8.8.8", 443))]):
            with patch("my_agent.tools.web.MAX_BODY_BYTES", 4):
                with httpx.Client(transport=transport) as client, self.assertRaisesRegex(
                        ValueError, "response body exceeds"):
                    _request_following_checked_redirects(client, "GET", "https://example.test/")


class PolicyReliabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_explicit_ask_rule_fails_closed_in_headless_auto(self) -> None:
        from my_agent.policy import PolicyGate, Rule
        from my_agent.tools.builtin import register_builtins
        from my_agent.tools.registry import ToolContext, get

        register_builtins()
        cfg = Config(workdir=self.root, autonomy_mode="auto", permissions_file=self.root / "policy")
        gate = PolicyGate(cfg)
        gate.rules.append(Rule("shell", "*", "ask"))
        args = {"command": "printf Hello"}
        tool = get("terminal")
        self.assertFalse(gate.check(tool, args, ToolContext(config=cfg)).allowed)

        def unavailable(*args):
            raise TimeoutError

        ctx = ToolContext(config=cfg, ask_user=unavailable)
        self.assertFalse(gate.check(tool, args, ctx).allowed)
        ctx.ask_user = lambda *_: '{"command":"printf CamelCase"}'
        self.assertEqual(gate.check(tool, args, ctx).args["command"], "printf CamelCase")
        gate.rules.append(Rule("shell", "printf CamelCase", "deny"))
        self.assertFalse(gate.check(tool, args, ctx).allowed)

    def test_required_isolation_blocks_unsandboxed_tool_runners(self) -> None:
        import json
        from my_agent.sandbox import Capabilities
        from my_agent.tools.builtin import execute_code, process, terminal, verify
        from my_agent.tools.registry import ToolContext

        cfg = Config(workdir=self.root, sandbox="required", verify_command="printf done")
        manager = ProcessManager(self.root)
        self.addCleanup(manager.close)
        ctx = ToolContext(config=cfg, processes=manager)
        no_kernel = Capabilities("", "", "", "limits")
        with patch("my_agent.sandbox.detect", return_value=no_kernel):
            self.assertIn("isolation", json.loads(terminal(ctx, "printf done"))["error"])
            self.assertIn("isolation", json.loads(process(ctx, "start", command="printf done"))["error"])
            self.assertIn("isolation", json.loads(execute_code(ctx, "print('done')"))["error"])
            self.assertFalse(json.loads(verify(ctx))["passed"])

    def test_model_override_has_distinct_unknown_price(self) -> None:
        from my_agent.llm import LLM

        direct = LLM(Config(model="openai/gpt-4o"))
        proxy = LLM(Config(model="openai/gpt-4o", base_url="https://proxy.test/v1"))
        self.addCleanup(direct.close)
        self.addCleanup(proxy.close)
        self.assertEqual(direct.usage_model, "openai/gpt-4o")
        self.assertIn("proxy.test", proxy.usage_model)
        self.assertIsNone(cost_breakdown({"completion_tokens": 20}, proxy.usage_model)["total"])

    def test_openrouter_usage_is_classified_and_aggregated_per_call(self) -> None:
        from my_agent.llm import LLM

        api = LLM(Config(model="openrouter/openai/gpt-4o"))
        self.addCleanup(api.close)
        response = ChatResponse("done", [], {"cost": 0.01, "completion_tokens": 100})
        with patch.object(api, "_openai_compatible", return_value=response):
            self.assertEqual(api.ask([], [], None).usage["provider_cost_usd"], 0.01)
        cost = cost_breakdown({
            "_cost_unknown_calls": 0, "_cost_reported_calls": 1,
            "_cost_estimated_calls": 1, "_cost_reported_usd": 0.01,
            "_cost_estimated_usd": 0.02,
        }, "openai/gpt-4o")
        self.assertEqual(cost["source"], "mixed")
        self.assertAlmostEqual(cost["total"], 0.03)
        partial = cost_breakdown({"_cost_unknown_calls": 1, "_cost_reported_usd": 0.01},
                                 "openai/gpt-4o")
        self.assertIsNone(partial["total"])
        self.assertEqual(partial["reported"], 0.01)
