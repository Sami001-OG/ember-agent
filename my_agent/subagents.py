"""Lineage-tracked subagent fan-out/fan-in orchestration.

Each delegated agent gets its own lineage (parent/root/depth), its own
session/context window and its own cancel event, so independent *sibling*
delegations run concurrently under one bounded semaphore while recursion
stays capped by depth -- there is no process-wide "one delegation at a
time" counter. Results are structured dicts that aggregate cleanly for
fan-in.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from .activity import ActivityHub, AgentLineage, reset_lineage, set_lineage
from .safety import scrub

logger = logging.getLogger(__name__)

WORKSPACES = {"shared", "readonly", "worktree"}
_FORWARDED_KINDS = {"tool_start", "tool_result", "status", "progress",
                    "milestone", "error", "final", "turn_result", "step"}
AgentFactory = Callable[..., Any]


@dataclass
class SubagentRecord:
    id: str
    parent_id: str | None
    root_id: str
    depth: int
    goal: str
    model: str
    toolsets: list[str]
    workspace: str = "shared"
    workspace_path: str = ""
    status: str = "queued"  # queued|running|done|failed|cancelled|timeout
    answer: str = ""
    error: str = ""
    outcome: str = ""
    verification: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    cost: float | None = None
    started: float = field(default_factory=time.monotonic)
    finished: float = 0.0
    conversation: list[str] = field(default_factory=list)
    # Structured display events (kind/name/args/result/text) so the TUI can
    # render this agent exactly like the main agent, live or on replay.
    events: list[dict[str, Any]] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    pause_event: threading.Event = field(default_factory=threading.Event, repr=False)
    steer_queue: list[str] = field(default_factory=list, repr=False)
    token_budget: int = 0
    cost_budget: float = 0.0
    permit_held: bool = False
    _seq: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def elapsed(self) -> float:
        return (self.finished or time.monotonic()) - self.started

    @property
    def tokens(self) -> int:
        return int(float(self.usage.get("prompt_tokens") or 0)) + \
            int(float(self.usage.get("completion_tokens") or 0))

    def note_conversation(self, line: str) -> None:
        with self._lock:
            self.conversation.append(scrub(line)[:500])
            del self.conversation[:-200]

    def note_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._seq += 1
            event = {**event, "seq": self._seq}
            self.events.append(event)
            del self.events[:-1000]

    def events_snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.events)

    def steer(self, text: str) -> None:
        clean = scrub(str(text or "").strip())[:2000]
        if not clean:
            return
        with self._lock:
            self.steer_queue.append(clean)
            del self.steer_queue[:-20]

    def drain_steer(self) -> list[str]:
        with self._lock:
            notes = list(self.steer_queue)
            self.steer_queue.clear()
            return notes

    @property
    def paused(self) -> bool:
        return self.pause_event.is_set()

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            conversation = list(self.conversation)
        return {
            "id": self.id, "agent_id": self.id, "parent_id": self.parent_id,
            "root_id": self.root_id, "depth": self.depth, "goal": self.goal,
            "model": self.model, "toolsets": list(self.toolsets),
            "workspace": self.workspace, "workspace_path": self.workspace_path,
            "status": self.status, "answer": self.answer[:8000],
            "error": self.error[:1000], "outcome": self.outcome,
            "verification": self.verification,
            "usage": {k: v for k, v in self.usage.items()
                      if isinstance(v, (int, float))},
            "tokens": self.tokens, "cost": self.cost,
            "elapsed": round(self.elapsed, 3),
            "paused": self.paused,
            "conversation": conversation[-40:],
            "ok": self.status == "done",
        }


def _default_factory(config, session, lineage, hub, manager):
    from .graph import Agent  # local import: graph imports tools, not us

    return Agent(config, session=session, lineage=lineage,
                 activity_hub=hub, subagent_manager=manager)


class _PermitPool:
    """Counting permit pool with per-record holdings (donation-aware).

    A plain semaphore cannot express "this parent is only *waiting* for its
    children": with nested delegation, parents holding every slot while
    blocked on children starve those children until timeout. The pool
    tracks who holds each permit so a delegating parent can donate its
    permit for the duration of the nested call and reclaim it on return.
    """

    def __init__(self, limit: int) -> None:
        self.limit = max(1, int(limit))
        self._cond = threading.Condition()
        self._held = 0

    def acquire(self, cancelled: Callable[[], bool] | None = None) -> bool:
        with self._cond:
            while self._held >= self.limit:
                if cancelled is not None and cancelled():
                    return False
                self._cond.wait(timeout=0.05)
            self._held += 1
            return True

    def release(self) -> None:
        with self._cond:
            self._held = max(0, self._held - 1)
            self._cond.notify_all()


class SubagentManager:
    """Owns every subagent in this process: records, permits, events."""

    def __init__(self, config: Any, hub: ActivityHub | None = None,
                 agent_factory: AgentFactory | None = None, *,
                 max_concurrency: int | None = None,
                 max_depth: int | None = None,
                 retention: int | None = None) -> None:
        self.config = config
        self.hub = hub or ActivityHub()
        self._factory = agent_factory or _default_factory
        self.max_concurrency = max(1, min(16, int(
            max_concurrency if max_concurrency is not None
            else getattr(config, "subagent_max_concurrency", 3) or 3)))
        self.max_depth = max(0, min(5, int(
            max_depth if max_depth is not None
            else getattr(config, "subagent_max_depth", 2))))
        self.retention = max(10, int(
            retention if retention is not None
            else getattr(config, "activity_retention", 200) or 200))
        self._permits = _PermitPool(self.max_concurrency)
        self._lock = threading.Lock()
        self._records: dict[str, SubagentRecord] = {}

    # -- permit accounting (donation for nested delegation) ------------ #
    def _acquire_permit(self, record: SubagentRecord,
                        cancelled: Callable[[], bool] | None = None) -> bool:
        if self._permits.acquire(cancelled):
            with self._lock:
                record.permit_held = True
            return True
        return False

    def _release_permit(self, record: SubagentRecord) -> None:
        with self._lock:
            held = record.permit_held
            record.permit_held = False
        if held:
            self._permits.release()

    def _prune_records(self) -> None:
        with self._lock:
            records = list(self._records.values())
            completed = [r for r in records
                         if r.status in {"done", "failed", "cancelled", "timeout"}]
            excess = len(records) - self.retention
            if excess <= 0:
                return
            completed.sort(key=lambda r: r.started)
            for record in completed[:excess]:
                self._records.pop(record.id, None)

    @staticmethod
    def _cost_for_agent(agent: Any, fallback_model: str) -> float | None:
        """Live/final cost by actual model (usage_by_model), unknown-safe."""
        from .pricing import cost_breakdown

        by_model = getattr(agent, "usage_by_model", None) or {}
        if by_model:
            total = 0.0
            for model, values in by_model.items():
                cost = cost_breakdown(values or {}, str(model)).get("total")
                if cost is None:
                    return None
                total += float(cost)
            return total
        usage = getattr(agent, "total_usage", {}) or {}
        model = str(getattr(agent, "_active_model", "") or fallback_model)
        return cost_breakdown(usage, model).get("total")

    # -- lineage ------------------------------------------------------- #
    def can_delegate(self, lineage: AgentLineage | None) -> bool:
        return lineage is not None and lineage.depth < self.max_depth

    def child_lineage(self, parent: AgentLineage) -> AgentLineage:
        return parent.child()

    # -- single delegation --------------------------------------------- #
    def run_one(self, parent_lineage: AgentLineage, goal: str, *,
                model: str = "", toolsets: list[str] | None = None,
                timeout: float = 0, token_budget: int = 0,
                cost_budget: float = 0.0, workspace: str = "shared",
                max_steps: int = 10, parent_emit: Callable | None = None,
                parent_cancelled: Callable[[], bool] | None = None,
                aggregate_exceeded: Callable[[], bool] | None = None) -> dict[str, Any]:
        goal = str(goal or "").strip()
        if not goal:
            return {"ok": False, "error": "goal is required", "status": "failed"}
        mode = str(workspace or "shared").lower()
        if mode not in WORKSPACES:
            return {"ok": False, "error": f"unknown workspace mode: {mode!r}",
                    "status": "failed"}
        if not self.can_delegate(parent_lineage):
            return {"ok": False, "status": "failed",
                    "error": (f"delegation depth limit reached "
                              f"(depth {parent_lineage.depth} >= {self.max_depth})"),
                    "depth": parent_lineage.depth}
        lineage = self.child_lineage(parent_lineage)
        base = self.config
        if model:
            from .models import ModelCatalog

            try:
                base = ModelCatalog(base).configured(model)
            except ValueError as exc:
                return {"ok": False, "status": "failed", "error": str(exc),
                        "agent_id": lineage.agent_id}
        allowed = self._normalize_toolsets(toolsets)
        # Centralized budget inheritance: explicit value wins, then the
        # configured per-subagent budget, then the parent record's
        # remaining budget. 0 after all candidates means unlimited.
        parent_record = self.get(parent_lineage.agent_id)
        eff_tokens = int(token_budget or getattr(base, "subagent_token_budget", 0) or 0)
        eff_cost = float(cost_budget or getattr(base, "subagent_cost_budget", 0.0) or 0.0)
        if parent_record is not None:
            if parent_record.token_budget > 0:
                remaining = max(0, parent_record.token_budget - parent_record.tokens)
                eff_tokens = min(eff_tokens, remaining) if eff_tokens else remaining
                if eff_tokens == 0:
                    eff_tokens = 1  # parent budget exhausted: stop at first usage
            if parent_record.cost_budget > 0 and parent_record.cost is not None:
                remaining_cost = max(0.0, parent_record.cost_budget - float(parent_record.cost))
                eff_cost = min(eff_cost, remaining_cost) if eff_cost else remaining_cost
                if eff_cost == 0:
                    eff_cost = 1e-9
        record = SubagentRecord(
            id=lineage.agent_id, parent_id=lineage.parent_id,
            root_id=lineage.root_id, depth=lineage.depth, goal=goal[:4000],
            model=str(base.model), toolsets=sorted(allowed), workspace=mode,
            token_budget=max(0, eff_tokens), cost_budget=max(0.0, eff_cost))
        with self._lock:
            self._records[record.id] = record
        self._prune_records()
        self.hub.publish("subagent.queued", lineage, label=goal[:200],
                         goal=goal[:500], model=record.model,
                         toolsets=sorted(allowed), workspace=mode)
        agent: Any = None
        token = set_lineage(lineage)
        limit = float(timeout or getattr(base, "subagent_timeout", 0) or 0)
        deadline = time.monotonic() + limit if limit > 0 else 0.0
        # Dependency-aware scheduling: if the calling parent holds a permit
        # (it is blocked inside this nested delegation), donate it for the
        # child's duration so saturated pools cannot deadlock on
        # parent-waits-for-child cycles.
        donated_record = parent_record if (
            parent_record is not None and parent_record.permit_held) else None
        if donated_record is not None:
            self._release_permit(donated_record)
        acquired = False
        try:
            def _wait_cancelled() -> bool:
                return bool(record.cancel_event.is_set()
                            or (parent_cancelled and parent_cancelled())
                            or (deadline and time.monotonic() >= deadline))

            acquired = self._acquire_permit(record, _wait_cancelled)
            if not acquired:
                record.status = "timeout" if deadline and time.monotonic() >= deadline \
                    else "cancelled"
                record.error = "cancelled before start" if record.status == "cancelled" \
                    else f"timed out after {limit:g}s waiting to start"
                return self._settle(record, lineage, parent_emit)
            sub_config, workspace_path, error = self._sub_config(
                base, allowed, mode, record, read_only=(mode == "readonly"))
            if error:
                record.status, record.error = "failed", error
                return self._settle(record, lineage, parent_emit)
            record.workspace_path = workspace_path
            if max_steps:
                sub_config = replace(sub_config, max_steps=int(max_steps))
            from .session import Session

            session = Session.new(sub_config.session_dir, f"sub: {goal[:40]}")
            agent = self._factory(sub_config, session=session, lineage=lineage,
                                  hub=self.hub, manager=self)
            record.status = "running"
            self.hub.publish("subagent.started", lineage, label=goal[:200],
                             goal=goal[:500], model=record.model,
                             workspace=mode, workspace_path=workspace_path)
            record.note_conversation(f"goal: {goal[:300]}")

            def sync_usage() -> None:
                # Live telemetry: the panel/viewer show current consumption
                # while running, priced by the models actually used.
                if agent is None:
                    return
                record.usage = dict(getattr(agent, "total_usage", {}) or {})
                record.cost = self._cost_for_agent(agent, sub_config.model)

            def budget_exceeded() -> bool:
                if not agent:
                    return False
                sync_usage()
                if record.token_budget and record.tokens > record.token_budget:
                    return True
                if record.cost_budget and record.cost is not None \
                        and float(record.cost) > float(record.cost_budget):
                    return True
                return False

            def cancelled() -> bool:
                # Pause holds the agent at its next check point without
                # consuming a cancellation; cancel always wins.
                while record.pause_event.is_set() and not record.cancel_event.is_set():
                    if deadline and time.monotonic() >= deadline:
                        break
                    if (parent_cancelled and parent_cancelled()) or (
                            aggregate_exceeded is not None and aggregate_exceeded()):
                        break
                    time.sleep(0.05)
                return bool(record.cancel_event.is_set()
                            or (parent_cancelled and parent_cancelled())
                            or (deadline and time.monotonic() >= deadline)
                            or budget_exceeded()
                            or (aggregate_exceeded is not None and aggregate_exceeded()))

            def emit(kind: str, data: dict[str, Any]) -> None:
                sync_usage()
                record.note_event(self._display_event(kind, data or {}))
                summary = self._event_summary(kind, data or {})
                if summary:
                    record.note_conversation(summary)
                self.hub.publish(f"subagent.{kind}", lineage,
                                 label=summary[:200], **self._event_payload(kind, data or {}))
                if parent_emit is not None and kind in _FORWARDED_KINDS:
                    try:
                        parent_emit("subagent_event", {
                            "kind": kind, "agent_id": lineage.agent_id,
                            "parent_id": lineage.parent_id, "depth": lineage.depth,
                            "goal": goal[:300], "summary": scrub(summary)[:500],
                            "data": self._event_payload(kind, data or {}),
                        })
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("parent emit failed", exc_info=exc)

            answer = agent.run(goal, ask_user=None, emit=emit,
                               cancelled=cancelled,
                               steer=record.drain_steer)
            record.answer = str(answer or "")
            record.outcome = str(getattr(agent, "outcome", "") or "")
            record.verification = str(getattr(agent, "last_verification", "") or "")
            record.usage = dict(getattr(agent, "total_usage", {}) or {})
            record.cost = self._cost_for_agent(agent, sub_config.model)
            if record.cancel_event.is_set() or (parent_cancelled and parent_cancelled()):
                record.status = "cancelled"
                record.error = "cancelled"
            elif budget_exceeded() or (aggregate_exceeded is not None
                                       and aggregate_exceeded()):
                record.status = "cancelled"
                record.error = "token/cost budget exceeded"
            elif deadline and time.monotonic() >= deadline:
                record.status = "timeout"
                record.error = f"timed out after {limit:g}s"
            elif record.outcome in {"", "complete"}:
                record.status = "done"
            else:
                record.status = "failed"
                record.error = f"outcome={record.outcome}"
            record.note_conversation(
                f"finished: {record.status} ({record.outcome or 'complete'}) "
                f"tokens={record.tokens}")
            return self._settle(record, lineage, parent_emit)
        except Exception as exc:  # noqa: BLE001
            record.status = "failed"
            record.error = scrub(f"{type(exc).__name__}: {exc}")[:1000]
            self.hub.publish("subagent.error", lineage, label=record.error,
                             error=record.error)
            return self._settle(record, lineage, parent_emit)
        finally:
            if agent is not None:
                close = getattr(agent, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("subagent close failed", exc_info=exc)
            if acquired:
                self._release_permit(record)
            if donated_record is not None:
                # Reclaim the parent's donated permit before it resumes.
                self._acquire_permit(donated_record)
            reset_lineage(token)

    def _settle(self, record: SubagentRecord, lineage: AgentLineage,
                parent_emit: Callable | None) -> dict[str, Any]:
        record.finished = time.monotonic()
        result = record.as_dict()
        self.hub.publish(f"subagent.{record.status}", lineage,
                         label=f"{record.goal[:120]}: {record.status}",
                         status=record.status, outcome=record.outcome,
                         verification=record.verification,
                         tokens=record.tokens, cost=record.cost,
                         elapsed=round(record.elapsed, 3), error=record.error)
        if parent_emit is not None:
            try:
                parent_emit("subagent_event", {
                    "kind": record.status, "agent_id": record.id,
                    "parent_id": record.parent_id, "depth": record.depth,
                    "goal": record.goal[:300],
                    "summary": f"{record.status} in {record.elapsed:.1f}s · "
                               f"{record.tokens} tokens",
                    "data": {"status": record.status, "tokens": record.tokens,
                             "elapsed": round(record.elapsed, 3),
                             "outcome": record.outcome},
                })
            except Exception as exc:  # noqa: BLE001
                logger.debug("parent emit failed", exc_info=exc)
        self._prune_records()
        return result

    def _sub_config(self, base, allowed, mode, record, *, read_only=False):
        # The parent turn holds the workspace writer lease; a same-process
        # child re-acquiring it would always conflict (existing behaviour,
        # preserved). Worktree mode gives mutating children their own tree.
        workspace_path = ""
        workdir: Path | None = None
        if mode == "worktree":
            from .worktrees import WorktreeError, WorktreeManager

            manager = WorktreeManager(
                base.workdir, allow_mutations=base.sandbox != "required")
            try:
                target = manager.create(f"sub-{record.id[:8]}")
            except WorktreeError as exc:
                return base, "", scrub(str(exc))[:500]
            workdir = target
            workspace_path = str(target)
        overrides: dict[str, Any] = {
            "toolsets": set(allowed), "background_tasks": False,
            "workspace_lease": False, "_no_mcp": True,
        }
        if workdir is not None:
            overrides["workdir"] = workdir
        if read_only:
            overrides["read_only_tools"] = True
        config = base.overridden(toolsets=set(allowed), workdir=workdir) \
            if workdir is not None else replace(base, **overrides)
        config = replace(config, **{k: v for k, v in overrides.items()
                                    if k not in {"toolsets", "workdir"}})
        config._no_mcp = True  # type: ignore[attr-defined]
        return config, workspace_path, ""

    @staticmethod
    def _normalize_toolsets(toolsets: list[str] | None) -> set[str]:
        allowed = {str(item).strip().lower() for item in (toolsets or ["core", "web"]) if str(item).strip()}
        if "all" in allowed:
            allowed = {"core", "web"}
        allowed.discard("mcp")
        allowed.discard("")
        return allowed or {"core", "web"}

    @staticmethod
    def _display_event(kind: str, data: dict[str, Any]) -> dict[str, Any]:
        """Structured, redacted, bounded event for the subagent transcript view."""
        event: dict[str, Any] = {"kind": str(kind), "at": time.monotonic()}
        for key in ("id", "name", "step", "outcome", "verification", "model",
                    "duration", "tokens_per_second", "cost", "limit"):
            value = data.get(key)
            if value is not None:
                event[key] = scrub(str(value))[:500] if isinstance(value, str) else value
        text = data.get("text")
        if isinstance(text, str) and text:
            event["text"] = scrub(text)[:8000]
        args = data.get("args")
        if isinstance(args, dict):
            cleaned: dict[str, Any] = {}
            for key, value in list(args.items())[:24]:
                cleaned[str(key)] = scrub(str(value))[:1500] \
                    if isinstance(value, (str, dict, list)) else value
            event["args"] = cleaned
        result = data.get("result")
        if isinstance(result, str) and result:
            event["result"] = scrub(result)[:8000]
        return event

    @staticmethod
    def _event_payload(kind: str, data: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for key in ("name", "status", "text", "error", "step", "outcome",
                    "verification"):
            if data.get(key) is not None:
                value = data[key]
                payload[key] = scrub(str(value))[:500] if isinstance(value, str) else value
        return payload

    @staticmethod
    def _event_summary(kind: str, data: dict[str, Any]) -> str:
        if kind == "tool_start":
            return f"tool: {data.get('name', '?')}"
        if kind == "tool_result":
            return f"tool done: {data.get('name', '?')}"
        if kind in {"status", "progress", "milestone"}:
            return scrub(str(data.get("text") or ""))[:300]
        if kind == "error":
            return f"error: {scrub(str(data.get('text') or ''))[:300]}"
        if kind == "final":
            return f"final: {scrub(str(data.get('text') or ''))[:200]}"
        if kind == "turn_result":
            return f"turn: {data.get('outcome', '')} {data.get('verification', '')}".strip()
        return ""

    # -- fan-out / fan-in ---------------------------------------------- #
    def fan_out(self, parent_lineage: AgentLineage, tasks: list[Any], *,
                concurrency: int = 0, timeout: float = 0,
                token_budget: int = 0, cost_budget: float = 0.0,
                aggregate_token_budget: int = 0,
                aggregate_cost_budget: float = 0.0,
                parent_emit: Callable | None = None,
                parent_cancelled: Callable[[], bool] | None = None) -> dict[str, Any]:
        started = time.monotonic()
        normalized: list[dict[str, Any]] = []
        for item in tasks or []:
            if isinstance(item, str):
                # String tasks inherit the fan-out call's timeout/budgets
                # exactly like dict tasks (previously lost).
                normalized.append({"goal": item, "timeout": timeout,
                                   "token_budget": token_budget,
                                   "cost_budget": cost_budget})
            elif isinstance(item, dict):
                normalized.append({
                    "goal": str(item.get("goal") or item.get("task")
                                or item.get("prompt") or ""),
                    "model": str(item.get("model") or ""),
                    "toolsets": item.get("toolsets"),
                    "timeout": item.get("timeout") or timeout,
                    "token_budget": item.get("token_budget") or token_budget,
                    "cost_budget": item.get("cost_budget") or cost_budget,
                    "workspace": str(item.get("workspace") or "shared"),
                })
        if not normalized:
            return {"ok": False, "error": "no tasks supplied", "results": []}
        if len(normalized) > 32:
            return {"ok": False, "error": "fan-out limited to 32 tasks per call",
                    "results": []}
        workers = max(1, min(int(concurrency or self.max_concurrency),
                             self.max_concurrency, len(normalized)))
        self.hub.publish("subagent.fanout_started", parent_lineage,
                         label=f"{len(normalized)} tasks", count=len(normalized),
                         concurrency=workers)

        def aggregate_exceeded() -> bool:
            if not aggregate_token_budget and not aggregate_cost_budget:
                return False
            with self._lock:
                batch = [r for r in self._records.values()
                         if r.parent_id == parent_lineage.agent_id
                         and r.started >= started]
            if aggregate_token_budget and \
                    sum(r.tokens for r in batch) > int(aggregate_token_budget):
                return True
            if aggregate_cost_budget:
                known = [r.cost for r in batch if r.cost is not None]
                if len(known) == len(batch) and batch and \
                        sum(known) > float(aggregate_cost_budget):
                    return True
            return False

        def run(spec: dict[str, Any]) -> dict[str, Any]:
            return self.run_one(
                parent_lineage, spec["goal"], model=spec.get("model", ""),
                toolsets=spec.get("toolsets"), timeout=float(spec.get("timeout") or 0),
                token_budget=int(spec.get("token_budget") or 0),
                cost_budget=float(spec.get("cost_budget") or 0.0),
                workspace=str(spec.get("workspace") or "shared"),
                parent_emit=parent_emit, parent_cancelled=parent_cancelled,
                aggregate_exceeded=aggregate_exceeded if (
                    aggregate_token_budget or aggregate_cost_budget) else None)

        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="ember-subagent") as pool:
            futures = [pool.submit(run, spec) for spec in normalized]
            results = []
            for future in futures:
                try:
                    results.append(future.result())
                except Exception as exc:  # noqa: BLE001
                    results.append({"ok": False, "status": "failed",
                                    "error": scrub(f"{type(exc).__name__}: {exc}")})
        total_usage: dict[str, float] = {}
        total_cost: float | None = 0.0
        for item in results:
            for key, value in (item.get("usage") or {}).items():
                if isinstance(value, (int, float)):
                    total_usage[key] = total_usage.get(key, 0.0) + float(value)
            cost = item.get("cost")
            if cost is None:
                total_cost = None
            elif total_cost is not None:
                total_cost += float(cost)
        summary = {
            "total": len(results),
            "done": sum(1 for r in results if r.get("status") == "done"),
            "failed": sum(1 for r in results if r.get("status") == "failed"),
            "cancelled": sum(1 for r in results if r.get("status") == "cancelled"),
            "timeout": sum(1 for r in results if r.get("status") == "timeout"),
        }
        elapsed = time.monotonic() - started
        self.hub.publish("subagent.fanout_finished", parent_lineage,
                         label=(f"{summary['done']}/{summary['total']} done "
                                f"in {elapsed:.1f}s"), **summary,
                         elapsed=round(elapsed, 3))
        return {"ok": summary["failed"] == 0 and summary["cancelled"] == 0
                and summary["timeout"] == 0,
                "results": results, "summary": summary,
                "usage": total_usage, "cost": total_cost,
                "elapsed": round(elapsed, 3), "concurrency": workers}

    # -- control / inspection ------------------------------------------ #
    def cancel(self, agent_id: str) -> bool:
        with self._lock:
            record = self._records.get(agent_id)
        if record is None or record.status in {"done", "failed", "cancelled", "timeout"}:
            return False
        record.cancel_event.set()
        if record.status == "queued":
            record.status = "cancelling"
        self.hub.publish("subagent.cancelling", AgentLineage(
            record.id, record.parent_id, record.root_id, record.depth),
            label=record.goal[:200])
        return True

    def steer(self, agent_id: str, text: str) -> bool:
        with self._lock:
            record = self._records.get(agent_id)
        if record is None or record.status not in {"queued", "running", "cancelling"}:
            return False
        record.steer(text)
        self.hub.publish("subagent.steered", AgentLineage(
            record.id, record.parent_id, record.root_id, record.depth),
            label=scrub(str(text))[:200])
        return True

    def pause(self, agent_id: str, paused: bool = True) -> bool:
        with self._lock:
            record = self._records.get(agent_id)
        if record is None or record.status not in {"queued", "running", "cancelling"}:
            return False
        if paused:
            record.pause_event.set()
        else:
            record.pause_event.clear()
        self.hub.publish("subagent.paused" if paused else "subagent.resumed",
                         AgentLineage(record.id, record.parent_id,
                                      record.root_id, record.depth),
                         label=record.goal[:200])
        return True

    def stop_subtree(self, agent_id: str) -> int:
        """Cancel one agent and every descendant spawned under it."""
        with self._lock:
            records = list(self._records.values())
        ids = {agent_id}
        changed = True
        while changed:
            changed = False
            for record in records:
                if record.parent_id in ids and record.id not in ids:
                    ids.add(record.id)
                    changed = True
        cancelled = 0
        for target in ids:
            if self.cancel(target):
                cancelled += 1
        return cancelled

    def get(self, agent_id: str) -> SubagentRecord | None:
        with self._lock:
            return self._records.get(agent_id)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            records = list(self._records.values())
        return [record.as_dict() for record in
                sorted(records, key=lambda r: r.started, reverse=True)]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            records = list(self._records.values())
        active = {"queued", "running", "cancelling"}
        cost_total: float | None = 0.0
        for record in records:
            if record.cost is None:
                if record.usage:
                    cost_total = None  # unknown telemetry stays unknown
            elif cost_total is not None:
                cost_total += float(record.cost)
        return {
            "total": len(records),
            "running": sum(1 for r in records if r.status in active),
            "queued": sum(1 for r in records if r.status == "queued"),
            "done": sum(1 for r in records if r.status == "done"),
            "failed": sum(1 for r in records if r.status == "failed"),
            "cancelled": sum(1 for r in records if r.status == "cancelled"),
            "timeout": sum(1 for r in records if r.status == "timeout"),
            "tokens_total": sum(r.tokens for r in records),
            "cost_total": cost_total,
            "max_concurrency": self.max_concurrency,
            "max_depth": self.max_depth,
        }


def new_agent_id() -> str:
    return uuid.uuid4().hex[:12]
