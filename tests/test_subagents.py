"""Lineage, fan-out/fan-in, budgets, cancellation and events for subagents."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from my_agent.activity import ActivityHub, AgentLineage
from my_agent.config import Config
from my_agent.subagents import SubagentManager
from my_agent.tools.builtin import terminal, write_file
from my_agent.tools.intelligence import delegate_task, delegate_tasks
from my_agent.tools.registry import ToolContext


class FakeAgent:
    """Agent stand-in: controllable lifetime, usage and emitted events."""

    barrier: threading.Barrier | None = None
    lock = threading.Lock()
    current = 0
    peak = 0
    created: list[dict] = []

    def __init__(self, config, session=None, lineage=None, hub=None,
                 manager=None, **kwargs):
        self.config = config
        self.session = session
        self.lineage = lineage
        self.outcome = "complete"
        self.last_verification = "passed"
        self.last_turn_cost = None
        self.total_usage: dict[str, float] = {}
        with FakeAgent.lock:
            FakeAgent.created.append({
                "config": config, "lineage": lineage, "session": session})

    def run(self, goal, ask_user=None, emit=None, cancelled=None, steer=None):
        with FakeAgent.lock:
            FakeAgent.current += 1
            FakeAgent.peak = max(FakeAgent.peak, FakeAgent.current)
        try:
            if emit:
                emit("tool_start", {"name": "read_file", "args": {}})
                emit("status", {"text": f"working on {goal}"})
                emit("tool_result", {"name": "read_file", "result": "{}"})
            if "barrier" in goal and FakeAgent.barrier is not None:
                FakeAgent.barrier.wait(timeout=10)
            if "usage-live" in goal:
                self.total_usage = {"prompt_tokens": 500, "completion_tokens": 50}
                while not (cancelled and cancelled()):
                    time.sleep(0.01)
                self.outcome = "cancelled"
                return "interrupted"
            if "sleepy" in goal or "wait-cancel" in goal:
                while not (cancelled and cancelled()):
                    time.sleep(0.01)
                self.outcome = "cancelled"
                return "interrupted"
            if "token-hog" in goal:
                while not (cancelled and cancelled()):
                    self.total_usage["prompt_tokens"] = \
                        float(self.total_usage.get("prompt_tokens", 0)) + 100
                    time.sleep(0.005)
                self.outcome = "cancelled"
                return "budget stopped"
            delay = 0.25 if "slow" in goal else 0.01
            time.sleep(delay)
            self.total_usage = {"prompt_tokens": 120, "completion_tokens": 30,
                                "cached_tokens": 40}
            return f"answer: {goal}"
        finally:
            with FakeAgent.lock:
                FakeAgent.current -= 1

    def close(self):
        pass


class SubagentManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        FakeAgent.created.clear()
        FakeAgent.current = FakeAgent.peak = 0
        FakeAgent.barrier = None
        self.config = Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            mcp_config=self.root / "mcp.json",
            custom_models_file=self.root / "custom_models.json",
            subagent_max_concurrency=2, subagent_max_depth=2,
            subagent_timeout=30)
        self.hub = ActivityHub()
        self.manager = SubagentManager(
            self.config, hub=self.hub, agent_factory=FakeAgent)
        self.root_lineage = AgentLineage.root("root")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _wait_for(self, predicate, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    def test_siblings_run_concurrently_under_bounded_semaphore(self) -> None:
        FakeAgent.barrier = threading.Barrier(2)
        results: dict[int, dict] = {}

        def run(index):
            results[index] = self.manager.run_one(
                self.root_lineage, f"barrier task {index}")

        threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
        self.assertEqual({r["status"] for r in results.values()}, {"done"})
        self.assertEqual(FakeAgent.peak, 2)
        # Both children are depth-1 siblings of the same root.
        depths = {r["depth"] for r in results.values()}
        parents = {r["parent_id"] for r in results.values()}
        self.assertEqual(depths, {1})
        self.assertEqual(parents, {"root"})

    def test_independent_roots_do_not_block_each_other(self) -> None:
        # The old process-wide counter refused the second delegation while
        # the first ran; lineage tracking must allow both roots at once.
        FakeAgent.barrier = threading.Barrier(2)
        results: list[dict] = []

        def run(root_id):
            results.append(self.manager.run_one(
                AgentLineage.root(root_id), "barrier job"))

        threads = [threading.Thread(target=run, args=(f"root-{i}",))
                   for i in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r["status"] == "done" for r in results))

    def test_semaphore_caps_peak_concurrency(self) -> None:
        def run(index):
            self.manager.run_one(self.root_lineage, f"slow job {index}")

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
        self.assertLessEqual(FakeAgent.peak, 2)
        self.assertEqual(self.manager.snapshot()["done"], 4)

    def test_depth_limit_refuses_grandchildren_beyond_max(self) -> None:
        child = self.root_lineage.child()          # depth 1
        grandchild = child.child()                  # depth 2 == max
        before = len(FakeAgent.created)
        result = self.manager.run_one(grandchild, "too deep")
        self.assertFalse(result["ok"])
        self.assertIn("depth", result["error"])
        self.assertEqual(len(FakeAgent.created), before)
        # A depth-1 parent may still delegate exactly once more.
        ok = self.manager.run_one(child, "allowed descendant")
        self.assertEqual(ok["status"], "done")
        self.assertEqual(ok["depth"], 2)
        self.assertEqual(FakeAgent.created[-1]["lineage"].parent_id,
                         child.agent_id)

    def test_cancel_one_sibling_leaves_the_other_running(self) -> None:
        results: dict[str, dict] = {}

        def run(key, goal):
            results[key] = self.manager.run_one(self.root_lineage, goal)

        slow = threading.Thread(target=run, args=("slow", "wait-cancel job"))
        fast = threading.Thread(target=run, args=("fast", "quick job"))
        slow.start()
        fast.start()
        self.assertTrue(self._wait_for(
            lambda: any(r["goal"] == "wait-cancel job" and r["status"] == "running"
                        for r in self.manager.list())))
        target = next(r for r in self.manager.list()
                      if r["goal"] == "wait-cancel job")
        self.assertTrue(self.manager.cancel(target["id"]))
        slow.join(timeout=10)
        fast.join(timeout=10)
        self.assertEqual(results["slow"]["status"], "cancelled")
        self.assertEqual(results["fast"]["status"], "done")
        snap = self.manager.snapshot()
        self.assertEqual((snap["cancelled"], snap["done"]), (1, 1))

    def test_timeout_settles_as_timeout(self) -> None:
        result = self.manager.run_one(
            self.root_lineage, "sleepy job", timeout=0.3)
        self.assertEqual(result["status"], "timeout")
        self.assertIn("timed out", result["error"])

    def test_token_budget_cancels_runaway_agent(self) -> None:
        result = self.manager.run_one(
            self.root_lineage, "token-hog job", timeout=10, token_budget=250)
        self.assertEqual(result["status"], "cancelled")
        self.assertIn("budget", result["error"])

    def test_events_stream_to_hub_and_parent_with_lineage(self) -> None:
        events = []
        unsubscribe = self.hub.subscribe(events.append)
        parent_events: list[tuple[str, dict]] = []
        result = self.manager.run_one(
            self.root_lineage, "observed job",
            parent_emit=lambda kind, data: parent_events.append((kind, data)))
        unsubscribe()
        self.assertEqual(result["status"], "done")
        kinds = [event.kind for event in events]
        self.assertIn("subagent.queued", kinds)
        self.assertIn("subagent.started", kinds)
        self.assertIn("subagent.tool_start", kinds)
        self.assertIn("subagent.done", kinds)
        child = next(e for e in events if e.kind == "subagent.started")
        self.assertEqual((child.parent_id, child.root_id, child.depth),
                         ("root", "root", 1))
        self.assertTrue(any(kind == "subagent_event"
                            for kind, _ in parent_events))
        conversation = result["conversation"]
        self.assertTrue(any("tool: read_file" in line for line in conversation))
        self.assertEqual(result["tokens"], 150)
        # Structured display events back the full subagent session view.
        record = self.manager.get(result["id"])
        display = record.events_snapshot()
        kinds = [event["kind"] for event in display]
        self.assertIn("tool_start", kinds)
        self.assertIn("tool_result", kinds)
        start = next(e for e in display if e["kind"] == "tool_start")
        self.assertEqual(start["name"], "read_file")
        self.assertIn("args", start)
        self.assertTrue(all("at" in event for event in display))

    def test_fan_out_preserves_order_and_aggregates(self) -> None:
        result = self.manager.fan_out(
            self.root_lineage,
            [{"goal": "slow first"}, {"goal": "second"}, "third"],
            concurrency=3)
        self.assertTrue(result["ok"])
        answers = [item["answer"] for item in result["results"]]
        self.assertEqual(answers, ["answer: slow first", "answer: second",
                                   "answer: third"])
        self.assertEqual(result["summary"], {"total": 3, "done": 3, "failed": 0,
                                             "cancelled": 0, "timeout": 0})
        self.assertEqual(result["usage"]["prompt_tokens"], 360)

    def test_model_selection_is_validated_before_run(self) -> None:
        before = len(FakeAgent.created)
        result = self.manager.run_one(
            self.root_lineage, "job", model="nope/model")
        self.assertFalse(result["ok"])
        self.assertIn("not available", result["error"])
        self.assertEqual(len(FakeAgent.created), before)

    def test_workspace_modes_and_toolset_hygiene(self) -> None:
        result = self.manager.run_one(
            self.root_lineage, "readonly job", toolsets=["all", "core"],
            workspace="readonly")
        self.assertEqual(result["status"], "done")
        config = FakeAgent.created[-1]["config"]
        self.assertTrue(config.read_only_tools)
        self.assertFalse(config.workspace_lease)
        self.assertFalse(config.background_tasks)
        self.assertTrue(getattr(config, "_no_mcp", False))
        self.assertNotIn("all", config.toolsets)
        self.assertNotIn("mcp", config.toolsets)
        # Worktree mode on a non-git workspace fails cleanly, no agent run.
        before = len(FakeAgent.created)
        failed = self.manager.run_one(
            self.root_lineage, "isolated job", workspace="worktree")
        self.assertFalse(failed["ok"])
        self.assertEqual(len(FakeAgent.created), before)
        bad = self.manager.run_one(
            self.root_lineage, "x", workspace="sideways")
        self.assertIn("unknown workspace", bad["error"])

    def test_foreground_shell_streams_and_cancels_individually(self) -> None:
        ctx = ToolContext(config=self.config, lineage=self.root_lineage,
                          activity_hub=self.hub, cancelled=lambda: False,
                          subagents=self.manager)
        out = json.loads(terminal(ctx, "printf shell-hello"))
        self.assertEqual(out.get("exit_code"), 0)
        records = self.hub.list_shells()
        self.assertTrue(any("shell-hello" in (r.get("stdout") or "")
                            for r in records))
        # A long foreground command can be stopped without cancelling the
        # turn-level callable it shares the tool context with.
        result_box: dict[str, str] = {}

        def run_long():
            result_box["out"] = terminal(ctx, "sleep 30", timeout=30)

        worker = threading.Thread(target=run_long)
        worker.start()
        self.assertTrue(self._wait_for(lambda: any(
            r["status"] == "running" and "sleep 30" in str(r.get("command"))
            for r in self.hub.list_shells())))
        running = next(r for r in self.hub.list_shells()
                       if r["status"] == "running")
        self.assertTrue(self.hub.cancel_shell(running["id"]))
        worker.join(timeout=15)
        self.assertFalse(worker.is_alive())
        self.assertIn("cancelled", result_box["out"])

    def test_nested_delegation_under_saturated_concurrency(self) -> None:
        # Both slots held by parents blocked on their own children: without
        # permit donation the children starve until timeout.
        class NestedFake:
            def __init__(self, config, session=None, lineage=None, hub=None,
                         manager=None):
                self.config, self.lineage, self.manager = config, lineage, manager
                self.outcome, self.last_verification = "complete", "passed"
                self.total_usage: dict[str, float] = {}

            def run(self, goal, ask_user=None, emit=None, cancelled=None, steer=None):
                if goal.startswith("parent"):
                    child = self.manager.run_one(
                        self.lineage, "child job", timeout=20,
                        parent_cancelled=cancelled)
                    self.total_usage = {"prompt_tokens": 10,
                                        "completion_tokens": 5}
                    return f"child:{child['status']}:{child['answer']}"
                time.sleep(0.05)
                self.total_usage = {"prompt_tokens": 20, "completion_tokens": 5}
                return "kid done"

            def close(self):
                pass

        nested = SubagentManager(self.config, hub=self.hub,
                                 agent_factory=NestedFake,
                                 max_concurrency=2, max_depth=3)
        started = time.monotonic()
        result = nested.fan_out(self.root_lineage, ["parent a", "parent b"],
                                concurrency=2, timeout=20)
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(result["summary"]["done"], 2)
        self.assertTrue(all("kid done" in r["answer"] for r in result["results"]))

    def test_fanout_inherits_config_budgets_and_call_timeout(self) -> None:
        self.config.subagent_token_budget = 250
        result = self.manager.fan_out(
            self.root_lineage, ["token-hog job"], timeout=30)
        item = result["results"][0]
        self.assertEqual(item["status"], "cancelled")
        self.assertEqual(item["usage"].get("prompt_tokens", 0) >= 300, True)
        self.assertEqual(self.manager.get(item["id"]).token_budget, 250)
        timed = self.manager.fan_out(
            self.root_lineage, ["sleepy job"], timeout=0.3)
        self.assertEqual(timed["results"][0]["status"], "timeout")

    def test_aggregate_budget_cancels_whole_batch(self) -> None:
        started = time.monotonic()
        result = self.manager.fan_out(
            self.root_lineage, ["token-hog one", "token-hog two"],
            concurrency=2, timeout=30, aggregate_token_budget=300)
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(result["summary"]["cancelled"], 2)

    def test_live_usage_visible_while_running(self) -> None:
        results: dict[str, dict] = {}
        thread = threading.Thread(target=lambda: results.update(
            self.manager.run_one(self.root_lineage, "usage-live job", timeout=20)))
        thread.start()
        self.assertTrue(self._wait_for(lambda: any(
            r["goal"] == "usage-live job" and r.get("usage", {}).get("prompt_tokens") == 500
            for r in self.manager.list())))
        running = next(r for r in self.manager.list()
                       if r["goal"] == "usage-live job")
        self.assertEqual(running["tokens"], 550)
        self.assertTrue(self.manager.cancel(running["id"]))
        thread.join(timeout=10)
        self.assertEqual(results["status"], "cancelled")
        self.assertEqual(self.manager.snapshot()["tokens_total"] >= 550, True)

    def test_completed_records_are_retention_bounded(self) -> None:
        manager = SubagentManager(self.config, hub=self.hub,
                                  agent_factory=FakeAgent, retention=10)
        for index in range(13):
            manager.run_one(self.root_lineage, f"quick {index}")
        self.assertLessEqual(len(manager.list()), 10)

    def test_event_sequences_survive_buffer_trim(self) -> None:
        from my_agent.subagents import SubagentRecord

        record = SubagentRecord(id="seq-test", parent_id="root", root_id="root",
                                depth=1, goal="g", model="m", toolsets=[])
        for index in range(1005):
            record.note_event({"kind": "status", "text": str(index)})
        snapshot = record.events_snapshot()
        self.assertEqual(len(snapshot), 1000)
        self.assertEqual(snapshot[0]["seq"], 6)
        self.assertEqual(snapshot[-1]["seq"], 1005)

    def test_concurrent_writers_never_tear_a_file(self) -> None:
        ctx = ToolContext(config=self.config)
        barrier = threading.Barrier(2)
        contents = ["A" * 50_000, "B" * 50_000]

        def write(index):
            barrier.wait(timeout=10)
            write_file(ctx, "shared.txt", contents[index])

        threads = [threading.Thread(target=write, args=(i,)) for i in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
        final = (self.root / "shared.txt").read_text()
        self.assertIn(final, contents)

    def test_shell_nonzero_exit_is_failed_not_done(self) -> None:
        ctx = ToolContext(config=self.config, lineage=self.root_lineage,
                          activity_hub=self.hub, cancelled=lambda: False,
                          subagents=self.manager)
        out = json.loads(terminal(ctx, "false"))
        self.assertEqual(out.get("exit_code"), 1)
        record = self.hub.list_shells()[0]
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["exit_code"], 1)

    def test_shell_registration_failure_settles_record(self) -> None:
        from unittest import mock

        ctx = ToolContext(config=self.config, lineage=self.root_lineage,
                          activity_hub=self.hub, cancelled=lambda: False,
                          subagents=self.manager)
        with mock.patch("my_agent.tools.builtin.run_foreground",
                        side_effect=OSError("cannot spawn")):
            out = json.loads(terminal(ctx, "echo hi"))
        self.assertIn("error", out)
        record = self.hub.list_shells()[0]
        self.assertEqual(record["status"], "failed")
        self.assertNotIn(record["id"], self.hub._shell_cancels)

    def test_shell_output_is_incremental_and_deduplicated(self) -> None:
        import sys as _sys

        from my_agent.tools.processes import run_foreground

        arrivals: list[tuple[float, str, str]] = []
        started = time.monotonic()
        result = run_foreground(
            [_sys.executable, "-c",
             "import time; print('first', flush=True); time.sleep(2); print('second', flush=True)"],
            self.root, 10,
            on_output=lambda stream, chunk: arrivals.append(
                (time.monotonic() - started, stream, chunk)))
        self.assertEqual(result["exit_code"], 0)
        self.assertTrue(arrivals)
        self.assertLess(arrivals[0][0], 1.5)
        self.assertIn("first", "".join(c for _, _, c in arrivals))
        # Hub-side sequence dedup: redelivery must not duplicate text.
        hub = ActivityHub()
        hub.new_shell_cancel("s1")
        hub.publish("shell.started", self.root_lineage, shell_id="s1", command="x")
        for seq, chunk in ((1, "abc"), (1, "abc"), (2, "def")):
            hub.publish("shell.output", self.root_lineage, shell_id="s1",
                        seq=seq, stdout=chunk)
        hub.publish("shell.finished", self.root_lineage, shell_id="s1", seq=9,
                    status="done", exit_code=0, stdout="abcdef")
        self.assertEqual(hub.list_shells()[0]["stdout"], "abcdef")

    def test_delegate_tools_use_lineage_from_context(self) -> None:
        ctx = ToolContext(config=self.config, lineage=self.root_lineage,
                          subagents=self.manager, activity_hub=self.hub,
                          cancelled=lambda: False)
        single = json.loads(delegate_task(ctx, "via tool"))
        self.assertEqual(single["status"], "done")
        self.assertEqual(single["depth"], 1)
        multi = json.loads(delegate_tasks(ctx, [{"goal": "a"}, {"goal": "b"}]))
        self.assertEqual(multi["summary"]["done"], 2)
        # At max depth the tool refuses instead of recursing forever.
        deep = ToolContext(
            config=self.config,
            lineage=self.root_lineage.child().child(),
            subagents=self.manager, activity_hub=self.hub,
            cancelled=lambda: False)
        refused = json.loads(delegate_task(deep, "too deep"))
        self.assertIn("depth", refused["error"])


if __name__ == "__main__":
    unittest.main()
