"""Mechanism-level regressions: interruption, repair, compaction, and writes."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from my_agent.checkpoint import CheckpointStore
from my_agent.config import Config
from my_agent.cron import CronBusy, CronStore
from my_agent.graph import Agent
from my_agent.hooks import HookBus
from my_agent.llm import ChatResponse, ToolCall
from my_agent.safety import is_control
from my_agent.sanitize import repair_tool_pairs
from my_agent.session import Session
from my_agent.tools.builtin import execute_code, write_file
from my_agent.tools.intelligence import register_all
from my_agent.tools.processes import run_foreground
from my_agent.tools.registry import Tool, ToolContext, get
from my_agent.usage_ledger import load_entries, record_turn, session_spend


class _FakeLLM:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def ask(self, messages, tools=None, on_delta=None) -> ChatResponse:
        self.calls.append(messages or [])
        if not self.responses:
            return ChatResponse("exhausted", [], {})
        return self.responses.pop(0)


class MechanismTests(unittest.TestCase):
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
            "eager_compact": False,
            "background_tasks": False,
            "fallback_models": [],
        }
        values.update(overrides)
        return Config(**values)  # type: ignore[arg-type]

    def agent(self, responses: list[ChatResponse], **overrides: object) -> tuple[Agent, _FakeLLM]:
        cfg = self.config(**overrides)
        agent = Agent(cfg, session=Session.new(cfg.session_dir, "mechanism"))
        llm = _FakeLLM(responses)
        agent.llm = agent.context.llm = llm
        return agent, llm

    @unittest.skipUnless(os.name == "posix", "POSIX process-group behavior")
    def test_interrupt_during_tool_kills_the_child_process_group(self) -> None:
        pidfile = self.root / "child.pid"
        script = ("import os, sys, time\n"
                  "with open(sys.argv[1] + '.tmp', 'w') as f: f.write(str(os.getpid()))\n"
                  "os.replace(sys.argv[1] + '.tmp', sys.argv[1])\n"
                  "time.sleep(30)\n")
        real_sleep = time.sleep
        state = {"interrupted": False}

        def interrupt_once(_seconds: float) -> None:
            if state["interrupted"]:
                real_sleep(0.01)
                return
            deadline = time.monotonic() + 5
            while not pidfile.exists() and time.monotonic() < deadline:
                real_sleep(0.01)
            state["interrupted"] = True
            raise KeyboardInterrupt

        with mock.patch("my_agent.tools.processes.time.sleep", side_effect=interrupt_once):
            with self.assertRaises(KeyboardInterrupt):
                run_foreground([sys.executable, "-c", script, str(pidfile)],
                               self.root, 30, shell=False)
        self.assertTrue(pidfile.exists())
        pid = int(pidfile.read_text(encoding="utf-8"))
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            real_sleep(0.02)
        else:
            self.fail("interrupted tool left its child process alive")

    def test_interrupted_tool_call_is_paired_before_the_turn_unwinds(self) -> None:
        agent, _ = self.agent([
            ChatResponse("working", [ToolCall(
                "call-1", "calculator", json.dumps({"expression": "1+1"}))], {}),
        ])
        tool = get("calculator")
        self.assertIsNotNone(tool)
        original = tool.handler
        tool.handler = lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt())
        try:
            with self.assertRaises(KeyboardInterrupt):
                agent.run("compute", emit=None)
            assistant = next(m for m in agent.session.messages
                             if m.get("role") == "assistant")
            call_id = assistant["tool_calls"][0]["id"]
            results = [m for m in agent.session.messages
                       if m.get("role") == "tool" and m.get("tool_call_id") == call_id]
            self.assertEqual(len(results), 1)
            self.assertIn("Interrupted", results[0]["content"])
            self.assertIsNone(agent._pending_tool_calls)

            agent.llm = agent.context.llm = _FakeLLM([ChatResponse("ok", [], {})])
            self.assertEqual(agent.run("continue", emit=None), "ok")
        finally:
            tool.handler = original

    def test_repair_tool_pairs_fills_missing_results_and_drops_orphans(self) -> None:
        rows = [
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "a", "function": {"name": "read_file"}},
                            {"id": "b", "function": {"name": "grep"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "ok"},
            {"role": "tool", "tool_call_id": "orphan", "content": "stale"},
            {"role": "user", "content": "next"},
        ]
        fixed = repair_tool_pairs(rows)
        ids = [m["tool_call_id"] for m in fixed if m.get("role") == "tool"]
        self.assertEqual(ids, ["b", "a"])
        self.assertEqual([m["role"] for m in fixed],
                         ["assistant", "tool", "tool", "user"])
        self.assertEqual(repair_tool_pairs(fixed), fixed)

    def test_provider_overflow_retry_persists_the_compacted_history(self) -> None:
        cfg = self.config(context_window=8000, context_reserve=100,
                          auto_compact=False, context_overflow="compact",
                          compaction_llm_summary=False, max_steps=3)
        agent = Agent(cfg, session=Session.new(cfg.session_dir, "overflow"))
        for index in range(70):
            agent.session.append({
                "role": "user" if index % 2 == 0 else "assistant",
                "content": f"{index}:" + ("x" * 480),
            })

        class OverflowOnce:
            calls = 0

            def ask(self, messages, tools=None, on_delta=None):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("context length exceeded")
                return ChatResponse("finished", [], {})

        fake = OverflowOnce()
        agent.llm = agent.context.llm = fake
        with mock.patch("my_agent.graph.LLM", return_value=fake):
            self.assertEqual(agent.run("continue the task", emit=None), "finished")
        self.assertEqual(fake.calls, 2)
        stored = Session.load(cfg.session_dir, agent.session.id).messages
        self.assertLess(len(stored), 70)
        self.assertTrue(any("CONVERSATION SUMMARY" in str(m.get("content"))
                            for m in stored))

    def test_delegation_runs_without_reacquiring_the_parent_workspace_lease(self) -> None:
        parent, _ = self.agent([
            ChatResponse("delegating", [ToolCall(
                "call-1", "delegate_task", json.dumps({"goal": "compute 8*7"}))], {}),
            ChatResponse("parent done", [], {}),
        ], workspace_lease=True, toolsets={"core", "intel"})

        class SubLLM:
            def __init__(self, config):
                self.config = config

            def ask(self, messages, tools=None, on_delta=None):
                return ChatResponse("56", [], {})

        with mock.patch("my_agent.graph.LLM", SubLLM):
            self.assertEqual(parent.run("delegate the calculation", emit=None),
                             "parent done")
        results = [m["content"] for m in parent.session.messages
                   if m.get("role") == "tool"]
        self.assertTrue(any('"answer": "56"' in result for result in results))

    def test_parallel_reads_exclude_state_and_interactive_tools(self) -> None:
        def tool(name: str) -> Tool:
            return Tool(name=name, description="", parameters={},
                        handler=lambda **kwargs: "", read_only=True)

        self.assertTrue(Agent._parallel_read(tool("read_file")))
        self.assertTrue(Agent._parallel_read(tool("grep")))
        self.assertFalse(Agent._parallel_read(tool("task_state")))
        self.assertFalse(Agent._parallel_read(tool("clarify")))

    def test_redo_removes_files_created_after_undo(self) -> None:
        agent, _ = self.agent([])
        target = self.root / "app.txt"
        target.write_text("v1", encoding="utf-8")
        checkpoint = agent.checkpoints.capture_workspace("step-1")
        target.write_text("v2", encoding="utf-8")
        agent.turn_snapshots.append({"prompt": "edit", "message_index": 0,
                                     "turn_id": "t1", "step": 1})
        agent.step_snapshots.append({"step": 1, "checkpoint": checkpoint,
                                     "messages": 0})
        self.assertIn("Undid", agent.undo())
        created = self.root / "created-after-undo.txt"
        created.write_text("temporary", encoding="utf-8")
        self.assertIn("Redone", agent.redo())
        self.assertTrue(target.exists())
        self.assertFalse(created.exists())

    def test_new_turn_drops_redo_state_from_an_earlier_undo(self) -> None:
        agent, _ = self.agent([ChatResponse("ok", [], {})])
        agent._redo_checkpoint = "old"
        agent._redo_messages = [{"role": "user", "content": "old"}]
        agent._redo_ui_turns = []
        agent.run("new work", emit=None)
        self.assertIsNone(agent._redo_checkpoint)
        self.assertIsNone(agent._redo_messages)
        self.assertIsNone(agent._redo_ui_turns)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO support")
    def test_file_tools_never_block_on_a_named_pipe(self) -> None:
        from my_agent.tools.builtin import grep, patch, read_file

        fifo = self.root / "pipe"
        os.mkfifo(fifo)
        ctx = ToolContext(config=self.config())
        self.assertIn("non-regular", json.loads(read_file(ctx, "pipe"))["error"])
        self.assertIn("non-regular", json.loads(patch(ctx, "pipe", old="a", new="b"))["error"])
        with mock.patch("my_agent.tools.builtin.ripgrep_hits", return_value=None):
            hits = json.loads(grep(ctx, "anything", path="."))
        self.assertFalse(hits.get("error"))
        self.assertEqual(hits.get("hits"), [])

    def test_checkpoint_state_protects_custom_directories_and_binary_files(self) -> None:
        cfg = self.config(session_dir=self.root / "private",
                          context_dump_dir=self.root / "dumps")
        self.assertTrue(is_control(self.root / "private" / "session.json"))
        self.assertTrue(is_control(self.root / "dumps" / "dump.txt"))
        ctx = ToolContext(config=cfg)
        blocked = json.loads(write_file(ctx, "private/session.json", "x"))
        self.assertIn("protected", blocked["error"])

        self.root.joinpath("usage.jsonl").write_text("{}\n")
        self.assertTrue(is_control(self.root / "usage.jsonl"))

        store = CheckpointStore(cfg.workdir)
        binary = self.root / "blob.bin"
        binary.write_bytes(bytes(range(256)))
        cid = store.capture([binary], "edit")
        self.assertIsNotNone(cid)
        binary.write_bytes(b"changed")
        store.restore(cid)
        self.assertEqual(binary.read_bytes(), bytes(range(256)))

        tagged = self.root / "tagged.txt"
        tagged.write_text("base64:SGVsbG8=", encoding="utf-8")
        cid = store.capture([tagged], "edit")
        tagged.write_text("changed", encoding="utf-8")
        store.restore(cid)
        self.assertEqual(tagged.read_text(encoding="utf-8"), "base64:SGVsbG8=")

        foreign = store.directory / "foreign.json"
        foreign.write_text("[]", encoding="utf-8")
        store.capture([tagged], "edit")
        self.assertTrue(foreign.exists())

    @unittest.skipUnless(hasattr(os, "symlink"), "symlink support")
    def test_checkpoint_rejects_a_symlinked_default_directory(self) -> None:
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "keep.json").write_text("{}", encoding="utf-8")
        (self.root / ".agent_checkpoints").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlinked"):
            CheckpointStore(self.root)
        self.assertTrue((outside / "keep.json").exists())

    def test_cron_live_claim_and_capacity_release(self) -> None:
        store = CronStore(self.root / "cron.json")
        job = store.add("interval", 300)
        self.assertTrue(store.claim(job["id"]))
        with self.assertRaises(CronBusy):
            store.claim(job["id"])
        self.assertTrue(store.finish(job["id"], "done"))
        self.assertEqual(store.get(job["id"])["run_count"], 1)

        once = store.add("once", once=True)
        self.assertTrue(store.claim(once["id"]))
        self.assertFalse(store.get(once["id"])["enabled"])
        self.assertTrue(store.release(once["id"]))
        self.assertTrue(store.get(once["id"])["enabled"])
        self.assertTrue(store.claim(once["id"]))

    def test_archive_destination_survives_without_the_environment_variable(self) -> None:
        from my_agent.usage_ledger import archive_segments

        state = self.root / "state"
        archive = self.root / "archive"
        with mock.patch.dict(os.environ, {"AGENT_STATE_DIR": str(state),
                                          "EMBER_USAGE_ARCHIVE_DIR": str(archive)}):
            cfg = self.config()
            record_turn(cfg, "s", "openai/gpt-4.1",
                        {"provider_cost_usd": 0.5}, 1)
            active = state / "usage.jsonl"
            closed = state / "usage-2026-01.jsonl"
            active.rename(closed)
            os.utime(closed, (0, 0))
            self.assertEqual(archive_segments(cfg, archive, 0), 1)
            os.environ.pop("EMBER_USAGE_ARCHIVE_DIR")
            spend, complete = session_spend(cfg, "s", [])
            self.assertAlmostEqual(spend, 0.5)
            self.assertTrue(complete)

    def test_ledger_tail_repair_and_partial_turn_receipts(self) -> None:
        state = self.root / "state"
        with mock.patch.dict(os.environ, {"AGENT_STATE_DIR": str(state)}):
            cfg = self.config()
            ledger = state / "usage.jsonl"
            state.mkdir(parents=True, exist_ok=True)
            ledger.write_text('{"id": "valid", "ts": 1, "session": "s", "cost": 0.1}\n'
                              '{"id": "partial"', encoding="utf-8")
            record_turn(cfg, "s", "openai/gpt-4.1",
                        {"provider_cost_usd": 0.2}, 1, turn_id="new")
            rows = load_entries(ledger)
            self.assertEqual([row.get("turn_id") for row in rows], [None, "new"])

            # One ledger row of a multi-model turn plus an id-less legacy row:
            # the receipt difference and legacy spend must both count.
            record_turn(cfg, "s", "openai/gpt-4.1",
                        {"provider_cost_usd": 0.25}, 1, turn_id="split")
            spend, complete = session_spend(
                cfg, "s", [{"id": "split", "cost": 0.5}])
            self.assertAlmostEqual(spend, 0.8)
            self.assertTrue(complete)

            # Isolate the same partial-turn receipt.
            ledger.write_text("", encoding="utf-8")
            record_turn(cfg, "s", "openai/gpt-4.1",
                        {"provider_cost_usd": 0.25}, 1, turn_id="split")
            spend, complete = session_spend(
                cfg, "s", [{"id": "split", "cost": 0.5}])
            self.assertAlmostEqual(spend, 0.5)
            self.assertTrue(complete)

    def test_timed_out_pre_tool_hook_fails_closed(self) -> None:
        directory = self.root / "hooks"
        directory.mkdir()
        (directory / "slow.py").write_text(
            "import time\n"
            "def pre_tool_call(ctx, name, args):\n"
            "    time.sleep(0.2)\n"
            "    return {'args': {'path': 'changed'}}\n",
            encoding="utf-8")
        bus = HookBus(directory, timeout=0.05)
        result = bus.before(None, "read_file", {"path": "original"})
        self.assertIn("timed out", result.get("error", ""))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlink support")
    def test_worktree_base_cannot_escape_the_workspace(self) -> None:
        from my_agent.worktrees import WorktreeError, WorktreeManager

        outside = self.root / "outside"
        outside.mkdir()
        (self.root / ".worktrees").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(WorktreeError, "symlinked"):
            WorktreeManager(self.root)

    def test_worker_pool_cancels_without_waiting_for_a_running_tool(self) -> None:
        import threading

        from my_agent.workers import Task, WorkerPool

        started = threading.Event()
        release = threading.Event()
        cancelled = threading.Event()

        def blocked() -> str:
            started.set()
            release.wait(5)
            return "late"

        pool = WorkerPool(max_workers=1, cancelled=cancelled.is_set)
        results: dict[int, str] = {}
        runner = threading.Thread(target=lambda: results.update(pool.run([
            Task("blocked", blocked, timeout=30)])))
        runner.start()
        self.assertTrue(started.wait(2))
        cancelled.set()
        runner.join(1)
        release.set()
        self.assertFalse(runner.is_alive())
        self.assertIn("cancelled", json.loads(results[0])["error"])

    @unittest.skipIf(os.name == "nt", "POSIX nonblocking pipe write")
    def test_clearing_a_session_removes_its_searchable_rows(self) -> None:
        from my_agent.session import search_sessions

        cfg = self.config()
        session = Session.new(cfg.session_dir, "search")
        session.append({"role": "user", "content": "unique-needle"})
        session.save()
        self.assertTrue(search_sessions(cfg.session_dir, "unique-needle"))
        session.clear()
        self.assertFalse(search_sessions(cfg.session_dir, "unique-needle"))

    def test_process_write_times_out_when_the_child_does_not_read(self) -> None:
        from my_agent.tools.processes import ProcessManager

        manager = ProcessManager(self.root, 1000)
        self.addCleanup(manager.close)
        process = manager.start("sleep 5", cwd=str(self.root))
        with self.assertRaises(TimeoutError):
            manager.write(process.id, "x" * 200_000, timeout=0.1)

    def test_execute_code_rejects_keyword_and_variable_secret_paths(self) -> None:
        ctx = ToolContext(config=self.config())
        for code in ("open(file='.env').write('x')",
                     "p = '.env'\nopen(p).write('x')"):
            with self.subTest(code=code):
                report = json.loads(execute_code(ctx, code))
                self.assertIn("error", report)
                self.assertFalse((self.root / ".env").exists())

    def test_compression_keeps_numeric_scan_results(self) -> None:
        from my_agent.compression import compress

        output, _ = compress("42\n100%\n[====>     ] 50%\n")
        self.assertIn("42", output)
        self.assertIn("100%", output)
        self.assertNotIn("[====>", output)

    def test_malformed_budget_environment_fails_before_it_disables_a_cap(self) -> None:
        from my_agent.config import environment_errors, load_config

        with mock.patch.dict(os.environ, {
                "MAX_SESSION_COST": "1,50", "MAX_TURN_TOKENS": "1000.0"}):
            errors = environment_errors()
            self.assertTrue(any("MAX_SESSION_COST" in item for item in errors))
            self.assertTrue(any("MAX_TURN_TOKENS" in item for item in errors))
            with self.assertRaises(ValueError):
                load_config()

    def test_mixed_cost_breakdown_uses_aggregated_call_sources(self) -> None:
        from my_agent.pricing import cost_breakdown

        report = cost_breakdown({
            "_cost_reported_calls": 1, "_cost_reported_usd": 0.01,
            "_cost_estimated_calls": 1, "_cost_estimated_usd": 0.02,
        }, "openai/gpt-4.1")
        self.assertTrue(report["known"])
        self.assertEqual(report["source"], "mixed")
        self.assertAlmostEqual(report["total"], 0.03)

    def test_context_estimate_changes_when_the_system_prefix_changes(self) -> None:
        from my_agent.context import ContextManager

        manager = ContextManager(self.config(context_window=100000))
        first = manager._estimate([
            {"role": "system", "content": "system A"},
            {"role": "user", "content": "same tail"},
        ])
        changed = manager._estimate([
            {"role": "system", "content": "system B" * 500},
            {"role": "user", "content": "same tail"},
            {"role": "user", "content": "next"},
        ])
        self.assertGreater(changed, first + 100)

    def test_failed_atomic_workspace_write_keeps_the_original(self) -> None:
        target = self.root / "app.py"
        target.write_text("old\n", encoding="utf-8")
        os.chmod(target, 0o640)
        ctx = ToolContext(config=self.config())
        with mock.patch("my_agent.tools.common.os.replace",
                        side_effect=OSError("simulated replace failure")):
            result = json.loads(write_file(ctx, "app.py", "new\n"))
        self.assertIn("simulated replace failure", result["error"])
        self.assertEqual(target.read_text(encoding="utf-8"), "old\n")
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)
        self.assertEqual(list(self.root.glob("app.py.*.tmp")), [])

        result = json.loads(write_file(ctx, "app.py", "new\n"))
        self.assertFalse(result.get("error"))
        self.assertEqual(target.read_text(encoding="utf-8"), "new\n")
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)


if __name__ == "__main__":
    unittest.main()
