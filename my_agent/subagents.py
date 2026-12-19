"""Lineage-tracked subagent orchestration and child-session lifecycle.

Each delegated agent runs in its own persisted child session with its own
lineage (parent/root/depth), context window, cancel/pause/steer controls and
permission routing back to the interactive parent.  Agent definitions come
from :mod:`my_agent.agents`; foreground delegation blocks like a tool call,
while ``background=True`` returns immediately and reports completion through
events/notes.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from .activity import ActivityHub, AgentLineage, reset_lineage, set_lineage
from .agents import AgentDefinition, AgentRegistry
from .safety import scrub

logger = logging.getLogger(__name__)

WORKSPACES = {"shared", "readonly", "worktree"}
CONTEXTS = {"isolated", "fork"}
_FORWARDED_KINDS = {"tool_start", "tool_result", "status", "progress",
                    "milestone", "error", "final", "turn_result", "step"}
_ACTIVE_STATUSES = {"queued", "running", "cancelling"}
_COMPLETED_STATUSES = {"done", "failed", "cancelled", "timeout"}
_DELEGATE_TOOLS = {"delegate_task", "delegate_tasks", "subagent"}
# A truthy allowlist is enforced by the graph/policy; an empty set means
# "unrestricted".  Use an impossible tool name when an allowlist intersection
# leaves no tools so restrictive results can never widen back to all tools.
_NO_TOOLS = frozenset({"__ember_no_tools__"})
AgentFactory = Callable[..., Any]


def _valid_agent_id(agent_id: Any) -> bool:
    text = str(agent_id or "")
    if not text:
        return False
    return all(("a" <= char <= "z") or ("A" <= char <= "Z")
               or ("0" <= char <= "9") or char in "_-"
               for char in text)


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
    # Agent-interface metadata.
    agent_name: str = "general"
    description: str = ""
    session_id: str = ""
    background: bool = False
    color: str = ""
    turns: list[dict[str, Any]] = field(default_factory=list)
    changed_files: list[dict[str, Any]] = field(default_factory=list)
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

    def note_event(self, event: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            event = {**event, "seq": self._seq}
            self.events.append(event)
            del self.events[:-1000]
            return event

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

    @property
    def session_storage(self) -> str:
        return self.session_id or self.id

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            conversation = list(self.conversation)
            turns = [dict(turn) for turn in self.turns[-20:]]
            changed = [dict(item) for item in self.changed_files[-100:]]
        return {
            "id": self.id, "agent_id": self.id, "session_id": self.session_storage,
            "parent_id": self.parent_id,
            "root_id": self.root_id, "depth": self.depth, "goal": self.goal,
            "agent": self.agent_name, "agent_name": self.agent_name,
            "description": self.description, "color": self.color,
            "background": self.background,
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
            "token_budget": self.token_budget,
            "cost_budget": self.cost_budget,
            "turns": turns, "changed_files": changed,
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
    """Owns every subagent in this process and its persisted child sessions."""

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
            else getattr(config, "subagent_max_depth", 1))))
        self.retention = max(10, int(
            retention if retention is not None
            else getattr(config, "activity_retention", 200) or 200))
        self._permits = _PermitPool(self.max_concurrency)
        self._lock = threading.Lock()
        self._records: dict[str, SubagentRecord] = {}
        self._inject_callbacks: dict[str, Callable[[str], None]] = {}
        session_dir = getattr(config, "session_dir", None)
        self._records_dir = (Path(session_dir) / "subagents"
                             if session_dir is not None
                             else Path.cwd() / ".sessions" / "subagents")
        self._load_persisted()

    # -- persistence --------------------------------------------------- #
    def _meta_path(self, agent_id: str) -> Path:
        if not _valid_agent_id(agent_id):
            raise ValueError(f"Invalid subagent id: {agent_id!r}")
        return self._records_dir / f"{agent_id}.meta.json"

    def _events_path(self, agent_id: str) -> Path:
        if not _valid_agent_id(agent_id):
            raise ValueError(f"Invalid subagent id: {agent_id!r}")
        return self._records_dir / f"{agent_id}.events.jsonl"

    def _persist_record(self, record: SubagentRecord) -> None:
        if not _valid_agent_id(record.id):
            logger.debug("refusing to persist invalid subagent id: %r", record.id)
            return
        data = record.as_dict()
        data.update({
            "goal": record.goal, "answer": record.answer,
            "error": record.error, "outcome": record.outcome,
            "verification": record.verification, "usage": record.usage,
            "cost": record.cost, "conversation": record.conversation[-200:],
            "turns": record.turns[-20:], "changed_files": record.changed_files,
            "session_id": record.session_storage,
        })
        try:
            self._records_dir.mkdir(parents=True, exist_ok=True)
            path = self._meta_path(record.id)
            temp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
            fd = os.open(temp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(data, stream, ensure_ascii=False, default=str)
            os.replace(temp, path)
        except OSError as exc:
            logger.debug("subagent meta persist failed: %s", exc)

    def _append_event_file(self, record: SubagentRecord, event: dict[str, Any]) -> None:
        if not _valid_agent_id(record.id):
            return
        try:
            self._records_dir.mkdir(parents=True, exist_ok=True)
            path = self._events_path(record.id)
            fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_RDWR, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False,
                                        default=str) + "\n")
        except OSError as exc:
            logger.debug("subagent event persist failed: %s", exc)

    def _load_persisted(self) -> None:
        if not self._records_dir.is_dir():
            return
        try:
            metas = sorted(self._records_dir.glob("*.meta.json"),
                           key=lambda path: path.stat().st_mtime, reverse=True)
        except OSError:
            return
        for path in metas[: self.retention]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            agent_id = str(data.get("id") or path.name[:-len(".meta.json")])
            if not _valid_agent_id(agent_id) or agent_id in self._records:
                continue
            self._records[agent_id] = self._hydrate(data, agent_id)

    def _hydrate(self, data: dict[str, Any], agent_id: str) -> SubagentRecord:
        elapsed = float(data.get("elapsed") or 0.0)
        now = time.monotonic()
        status = str(data.get("status") or "done")
        error = str(data.get("error") or "")
        if status in _ACTIVE_STATUSES:
            status = "failed"
            error = error or "interrupted when the session ended"
        record = SubagentRecord(
            id=agent_id,
            parent_id=data.get("parent_id"),
            root_id=str(data.get("root_id") or ""),
            depth=int(data.get("depth") or 0),
            goal=str(data.get("goal") or ""),
            model=str(data.get("model") or ""),
            toolsets=[str(item) for item in (data.get("toolsets") or [])],
            workspace=str(data.get("workspace") or "shared"),
            workspace_path=str(data.get("workspace_path") or ""),
            status=status, answer=str(data.get("answer") or ""),
            error=error, outcome=str(data.get("outcome") or ""),
            verification=str(data.get("verification") or ""),
            usage=dict(data.get("usage") or {}),
            cost=data.get("cost"),
            started=now - max(0.0, elapsed), finished=now,
            conversation=[str(item) for item in (data.get("conversation") or [])],
            agent_name=str(data.get("agent") or data.get("agent_name") or "general"),
            description=str(data.get("description") or ""),
            session_id=(str(data.get("session_id") or agent_id)
                        if _valid_agent_id(data.get("session_id") or agent_id)
                        else ""),
            background=bool(data.get("background")),
            color=str(data.get("color") or ""),
            turns=list(data.get("turns") or []),
            changed_files=list(data.get("changed_files") or []),
            token_budget=int(data.get("token_budget") or 0),
            cost_budget=float(data.get("cost_budget") or 0.0),
        )
        events: list[dict[str, Any]] = []
        events_path = self._events_path(agent_id)
        try:
            if events_path.is_file():
                raw = events_path.read_text(encoding="utf-8", errors="replace")
                for line in raw.splitlines()[-2000:]:
                    try:
                        item = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(item, dict):
                        events.append(item)
        except OSError:
            pass
        record.events = events[-1000:]
        record._seq = max((int(event.get("seq") or 0) for event in events),
                          default=0)
        return record

    def _load_record(self, agent_id: str) -> SubagentRecord | None:
        if not _valid_agent_id(agent_id):
            return None
        path = self._meta_path(agent_id)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            record = self._hydrate(data, agent_id)
            with self._lock:
                self._records.setdefault(agent_id, record)
            return record
        except (OSError, ValueError):
            return None

    # -- identity / lineage -------------------------------------------- #
    def can_delegate(self, lineage: AgentLineage | None) -> bool:
        return lineage is not None and lineage.depth < self.max_depth

    def child_lineage(self, parent: AgentLineage) -> AgentLineage:
        return parent.child()

    @staticmethod
    def _normalize_toolsets(toolsets: list[str] | tuple[str, ...] | None) -> set[str]:
        allowed = {str(item).strip().lower()
                   for item in (toolsets or ["core", "web"])
                   if str(item).strip()}
        if "all" in allowed:
            allowed = {"core", "web"}
        allowed.discard("mcp")
        allowed.discard("")
        return allowed or {"core", "web"}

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
        evicted: list[str] = []
        with self._lock:
            records = list(self._records.values())
            completed = [r for r in records if r.status in _COMPLETED_STATUSES]
            excess = len(records) - self.retention
            if excess > 0:
                completed.sort(key=lambda r: (r.started, r.id))
                for record in completed[:excess]:
                    if self._records.pop(record.id, None) is not None:
                        evicted.append(record.id)
        if not evicted:
            return
        try:
            from .session import Session

            for agent_id in evicted:
                Session._remove_child_storage(self._records_dir, agent_id)
        except Exception as exc:  # noqa: BLE001
            logger.debug("subagent storage prune failed: %s", exc)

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

    @staticmethod
    def _owns_child(record: SubagentRecord, parent_lineage: AgentLineage) -> bool:
        if parent_lineage is None or not record.parent_id:
            return False
        if record.parent_id != parent_lineage.agent_id:
            return False
        if (record.root_id and parent_lineage.root_id
                and record.root_id != parent_lineage.root_id):
            return False
        return True

    # -- definition helper --------------------------------------------- #
    def _resolve_definition(self, requested: str, parent_agent: str
                            ) -> tuple[AgentDefinition | None, str]:
        registry = AgentRegistry(self.config)
        definition = registry.get(requested)
        if definition is None or not definition.can_be_subagent:
            choices = ", ".join(registry.names(mode="subagent")) or "none"
            return None, (f"Unknown subagent agent: {requested}. "
                          f"Available subagents: {choices}")
        parent = registry.get(parent_agent)
        if parent is not None and not parent.permits_subagent(definition.name):
            return None, (f"Agent permission denies subagent "
                          f"'{definition.name}' for agent '{parent.name}'")
        return definition, ""

    def _ask_router(self, record: SubagentRecord,
                    parent_ask: Callable[[str, list[str] | None], str] | None):
        if parent_ask is None:
            return None
        label = f"{record.agent_name} ({record.id[:8]})"

        def ask(question: str, options: list[str] | None = None) -> str:
            text = str(question or "")
            if text.startswith("Permission:"):
                first, sep, rest = text.partition("\n")
                text = f"{first} · subagent {label}{sep}{rest}"
            else:
                text = f"[subagent {label}] {text}"
            return parent_ask(text, options)

        return ask

    # -- single delegation / continuation ------------------------------ #
    def run_one(self, parent_lineage: AgentLineage, goal: str, *,
                model: str = "", toolsets: list[str] | None = None,
                timeout: float = 0, token_budget: int = 0,
                cost_budget: float = 0.0, workspace: str = "",
                max_steps: int | None = None,
                parent_emit: Callable | None = None,
                parent_cancelled: Callable[[], bool] | None = None,
                aggregate_exceeded: Callable[[], bool] | None = None,
                agent_name: str = "", description: str = "",
                session_id: str = "", context: str = "",
                background: bool = False,
                parent_ask: Callable[[str, list[str] | None], str] | None = None,
                parent_session: Any = None,
                parent_inject: Callable[[str], None] | None = None
                ) -> dict[str, Any]:
        goal = str(goal or "").strip()
        if not goal:
            return {"ok": False, "error": "goal is required", "status": "failed"}
        existing: SubagentRecord | None = None
        if session_id:
            session_key = str(session_id)
            if not _valid_agent_id(session_key):
                return {"ok": False, "status": "failed",
                        "error": (f"Unknown subagent session: "
                                  f"{scrub(session_key)[:120]}")}
            existing = self.get(session_key) or self._load_record(session_key)
            if existing is None:
                return {"ok": False, "status": "failed",
                        "error": f"Unknown subagent session: {session_id}"}
            if not self._owns_child(existing, parent_lineage):
                return {"ok": False, "status": "failed",
                        "error": (f"Subagent session {scrub(session_key)[:100]} "
                                  "is not owned by this parent"),
                        "session_id": existing.id}
        parent_record = self.get(parent_lineage.agent_id)
        parent_agent_name = (parent_record.agent_name if parent_record is not None
                             else str(getattr(self.config, "agent_name", "build")
                                      or "build"))
        if existing is not None:
            if not self.can_delegate(parent_lineage):
                return {"ok": False, "status": "failed",
                        "error": (f"delegation depth limit reached "
                                  f"(depth {parent_lineage.depth} >= "
                                  f"{self.max_depth})"),
                        "depth": parent_lineage.depth,
                        "session_id": existing.id}
            if existing.status in _ACTIVE_STATUSES:
                current, current_problem = self._resolve_definition(
                    existing.agent_name, parent_agent_name)
                if current is None:
                    return {"ok": False, "status": "failed",
                            "error": current_problem,
                            "agent": existing.agent_name,
                            "session_id": existing.id}
                existing.steer(goal)
                self.hub.publish("subagent.steered",
                                 AgentLineage(existing.id, existing.parent_id,
                                              existing.root_id, existing.depth),
                                 label=scrub(goal)[:200])
                return {"ok": True, "status": "running",
                        "session_id": existing.id,
                        "agent": existing.agent_name,
                        "agent_name": existing.agent_name,
                        "queued": True, "answer": existing.answer,
                        "outcome": existing.outcome, "background": existing.background}
            if not agent_name:
                agent_name = existing.agent_name
        requested = str(agent_name or "general").strip().lower().lstrip("@") or "general"
        definition, problem = self._resolve_definition(requested, parent_agent_name)
        if definition is None:
            return {"ok": False, "status": "failed", "error": problem,
                    "agent": requested}
        if not self.can_delegate(parent_lineage):
            return {"ok": False, "status": "failed",
                    "error": (f"delegation depth limit reached "
                              f"(depth {parent_lineage.depth} >= {self.max_depth})"),
                    "depth": parent_lineage.depth}
        candidate_mode = str(workspace or definition.workspace or "shared").lower()
        if candidate_mode not in WORKSPACES:
            return {"ok": False, "error": f"unknown workspace mode: {candidate_mode!r}",
                    "status": "failed"}
        mode = ("readonly" if (existing is not None
                               and existing.workspace == "readonly")
                else candidate_mode)
        context_mode = str(context or definition.context or "isolated").lower()
        if context_mode not in CONTEXTS:
            return {"ok": False, "status": "failed",
                    "error": f"unknown context mode: {context_mode!r}"}
        base = self.config
        chosen_model = str(model or definition.model or "").strip()
        if chosen_model:
            from .models import ModelCatalog

            try:
                base = ModelCatalog(base).configured(chosen_model)
            except ValueError as exc:
                return {"ok": False, "status": "failed", "error": str(exc),
                        "agent_id": existing.id if existing else "",
                        "session_id": existing.id if existing else ""}
        allowed = self._normalize_toolsets(toolsets if toolsets is not None
                                          else definition.toolsets)
        # Centralized budget inheritance: explicit > agent/config > parent
        # remaining. 0 after all candidates means unlimited.
        eff_tokens = int(token_budget or getattr(base, "subagent_token_budget", 0) or 0)
        eff_cost = float(cost_budget or getattr(base, "subagent_cost_budget", 0.0) or 0.0)
        if definition.token_budget > 0:
            eff_tokens = min(eff_tokens, definition.token_budget) \
                if eff_tokens else definition.token_budget
        if definition.cost_budget > 0:
            eff_cost = min(eff_cost, definition.cost_budget) \
                if eff_cost else definition.cost_budget
        if parent_record is not None:
            if parent_record.token_budget > 0:
                remaining = max(0, parent_record.token_budget - parent_record.tokens)
                eff_tokens = min(eff_tokens, remaining) if eff_tokens else remaining
                if eff_tokens == 0:
                    eff_tokens = 1
            if parent_record.cost_budget > 0 and parent_record.cost is not None:
                remaining_cost = max(0.0, parent_record.cost_budget - float(parent_record.cost))
                eff_cost = min(eff_cost, remaining_cost) if eff_cost else remaining_cost
                if eff_cost == 0:
                    eff_cost = 1e-9
        if existing is not None:
            record = existing
            lineage = AgentLineage(record.id, record.parent_id, record.root_id,
                                   record.depth)
            record.agent_name = definition.name
            record.description = description or record.description
            record.color = definition.color or record.color
            record.goal = goal[:4000]
            record.model = str(base.model)
            record.toolsets = sorted(allowed)
            record.workspace = mode
            record.background = bool(background)
            record.token_budget = max(0, eff_tokens)
            record.cost_budget = max(0.0, eff_cost)
            record.cancel_event = threading.Event()
            record.pause_event = threading.Event()
            record.steer_queue = []
            record.status = "queued"
            record.answer = ""
            record.error = ""
            record.outcome = ""
            record.verification = ""
            record.usage = {}
            record.cost = None
            record.started = time.monotonic()
            record.finished = 0.0
        else:
            lineage = self.child_lineage(parent_lineage)
            record = SubagentRecord(
                id=lineage.agent_id, parent_id=lineage.parent_id,
                root_id=lineage.root_id, depth=lineage.depth,
                goal=goal[:4000], model=str(base.model),
                toolsets=sorted(allowed), workspace=mode,
                agent_name=definition.name,
                description=description or goal[:120],
                session_id=lineage.agent_id,
                background=bool(background), color=definition.color,
                token_budget=max(0, eff_tokens),
                cost_budget=max(0.0, eff_cost))
        with self._lock:
            self._records[record.id] = record
        self._prune_records()
        self.hub.publish("subagent.queued", lineage, label=goal[:200],
                         goal=goal[:500], model=record.model,
                         agent=definition.name,
                         toolsets=sorted(allowed), workspace=mode,
                         background=bool(background),
                         session_id=record.id)
        self._persist_record(record)
        limit = float(timeout or getattr(base, "subagent_timeout", 0) or 0)
        steps = int(max_steps) if max_steps not in (None, 0) else int(
            definition.max_steps or 10)
        kwargs = dict(
            record=record, parent_lineage=parent_lineage, base=base,
            definition=definition, goal=goal, allowed=allowed, mode=mode,
            context_mode=context_mode, limit=limit, steps=steps,
            token_budget=max(0, eff_tokens), cost_budget=max(0.0, eff_cost),
            parent_emit=parent_emit, parent_cancelled=parent_cancelled,
            aggregate_exceeded=aggregate_exceeded, parent_ask=parent_ask,
            parent_session=parent_session)
        if background:
            if parent_inject is not None:
                with self._lock:
                    self._inject_callbacks[record.id] = parent_inject
            thread = threading.Thread(
                target=self._drive, kwargs=kwargs, daemon=True,
                name=f"ember-subagent-{record.id[:8]}")
            thread.start()
            result = record.as_dict()
            result.update({"ok": True, "status": "running",
                           "agent": definition.name,
                           "session_id": record.id, "background": True})
            return result
        return self._drive(**kwargs)

    # -- execution body ------------------------------------------------- #
    def _drive(self, *, record: SubagentRecord, parent_lineage: AgentLineage,
               base: Any, definition: AgentDefinition, goal: str,
               allowed: set[str], mode: str, context_mode: str,
               limit: float, steps: int, token_budget: int,
               cost_budget: float, parent_emit: Callable | None,
               parent_cancelled: Callable[[], bool] | None,
               aggregate_exceeded: Callable[[], bool] | None,
               parent_ask: Callable | None, parent_session: Any) -> dict[str, Any]:
        lineage = AgentLineage(record.id, record.parent_id, record.root_id,
                               record.depth)
        agent: Any = None
        donated_record: AgentRecordLike | None = None
        token = set_lineage(lineage)
        deadline = time.monotonic() + limit if limit > 0 else 0.0
        try:
            parent_record = self.get(parent_lineage.agent_id)
            donated_record = parent_record if (
                not record.background and parent_record is not None
                and parent_record.permit_held) else None
            if donated_record is not None:
                self._release_permit(donated_record)
            acquired = False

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
                base, definition, allowed, mode, record,
                read_only=(base.read_only_tools or definition.read_only
                           or mode == "readonly"),
                parent_record=parent_record)
            if error:
                record.status, record.error = "failed", error
                return self._settle(record, lineage, parent_emit)
            record.workspace_path = workspace_path
            sub_config = replace(sub_config, max_steps=steps)
            from .session import Session

            sub_dir = self._records_dir
            session = None
            stored_session = (record.session_id
                              if _valid_agent_id(record.session_id) else "")
            if stored_session and (sub_dir / f"{stored_session}.json").is_file():
                try:
                    session = Session.load(sub_dir, stored_session)
                except (ValueError, OSError):
                    session = None
            if session is None:
                session = Session.new(
                    sub_dir, title=f"{definition.name}: {record.description[:40]}",
                    session_id=record.id, parent_id=record.parent_id or "",
                    root_id=record.root_id, agent=definition.name,
                    depth=record.depth, kind="subagent", status="running")
            if context_mode == "fork" and parent_session is not None:
                from .sanitize import repair_tool_pairs

                inherited = copy.deepcopy(
                    getattr(parent_session, "messages", []) or [])
                if inherited:
                    session.messages.extend(repair_tool_pairs(inherited))
                    try:
                        session.save()
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("fork context save failed", exc_info=exc)
            agent = self._factory(sub_config, session=session, lineage=lineage,
                                  hub=self.hub, manager=self)
            record.status = "running"
            record.session_id = session.id
            self.hub.publish("subagent.started", lineage, label=goal[:200],
                             goal=goal[:500], agent=definition.name,
                             model=record.model, workspace=mode,
                             workspace_path=workspace_path,
                             session_id=record.id,
                             background=record.background)
            record.note_conversation(f"goal: {goal[:300]}")
            self._persist_record(record)

            def sync_usage() -> None:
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
                display = self._display_event(kind, data or {})
                saved = record.note_event(display)
                self._append_event_file(record, saved)
                summary = self._event_summary(kind, data or {})
                if summary:
                    record.note_conversation(summary)
                if kind in {"tool_result", "final", "error", "turn_result"}:
                    self._persist_record(record)
                self.hub.publish(f"subagent.{kind}", lineage,
                                 label=summary[:200], agent=definition.name,
                                 session_id=record.id,
                                 **self._event_payload(kind, data or {}))
                if parent_emit is not None and kind in _FORWARDED_KINDS:
                    try:
                        parent_emit("subagent_event", {
                            "kind": kind, "agent_id": lineage.agent_id,
                            "parent_id": lineage.parent_id, "depth": lineage.depth,
                            "agent": definition.name,
                            "session_id": record.id,
                            "background": record.background,
                            "goal": goal[:300], "summary": scrub(summary)[:500],
                            "data": self._event_payload(kind, data or {}),
                        })
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("parent emit failed", exc_info=exc)

            answer = agent.run(goal, ask_user=self._ask_router(record, parent_ask),
                               emit=emit, cancelled=cancelled,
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
                             error=record.error, agent=definition.name,
                             session_id=record.id)
            return self._settle(record, lineage, parent_emit)
        finally:
            if agent is not None:
                close = getattr(agent, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("subagent close failed", exc_info=exc)
            if record.permit_held:
                self._release_permit(record)
            if donated_record is not None:
                self._acquire_permit(donated_record)
            reset_lineage(token)

    def _settle(self, record: SubagentRecord, lineage: AgentLineage,
                parent_emit: Callable | None) -> dict[str, Any]:
        record.finished = time.monotonic()
        # Collect per-child changed files from the activity hub.
        try:
            changes = {}
            for row in self.hub.list_changes():
                if str(row.get("agent_id")) != record.id:
                    continue
                path = str(row.get("path") or "")
                if not path:
                    continue
                entry = changes.setdefault(path, {
                    "path": path, "action": str(row.get("action") or "changed"),
                    "added": 0, "removed": 0,
                })
                entry["added"] += int(row.get("added") or 0)
                entry["removed"] += int(row.get("removed") or 0)
            record.changed_files = list(changes.values())[-100:]
        except Exception:  # noqa: BLE001
            pass
        with record._lock:
            record.turns.append({
                "goal": record.goal[:1000],
                "status": record.status,
                "outcome": record.outcome,
                "verification": record.verification,
                "answer": record.answer[:4000],
                "error": record.error[:1000],
                "tokens": record.tokens,
                "cost": record.cost,
                "elapsed": round(record.elapsed, 3),
            })
            del record.turns[:-20]
        self._persist_record(record)
        result = record.as_dict()
        self.hub.publish(f"subagent.{record.status}", lineage,
                         label=f"{record.goal[:120]}: {record.status}",
                         agent=record.agent_name, session_id=record.id,
                         status=record.status, outcome=record.outcome,
                         verification=record.verification,
                         tokens=record.tokens, cost=record.cost,
                         elapsed=round(record.elapsed, 3), error=record.error,
                         background=record.background)
        callback = None
        if record.background:
            with self._lock:
                callback = self._inject_callbacks.pop(record.id, None)
        if callable(callback):
            try:
                callback(self._result_note(record))
            except Exception as exc:  # noqa: BLE001
                logger.debug("parent inject failed", exc_info=exc)
        if parent_emit is not None:
            try:
                parent_emit("subagent_event", {
                    "kind": record.status, "agent_id": record.id,
                    "parent_id": record.parent_id, "depth": record.depth,
                    "agent": record.agent_name, "session_id": record.id,
                    "background": record.background, "goal": record.goal[:300],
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

    @staticmethod
    def _result_note(record: SubagentRecord) -> str:
        header = (f"[subagent result] agent={record.agent_name} "
                  f"session={record.id} status={record.status} "
                  f"outcome={record.outcome or 'complete'} "
                  f"verification={record.verification or 'unverified'}")
        body = record.error or record.answer or "(no answer)"
        return scrub(f"{header}\n{body[:6000]}")

    def _parent_restrictions(self, base: Any,
                             parent_record: SubagentRecord | None,
                             *, deferred: bool):
        """Effective allow/deny/read-only restrictions inherited by a child."""
        from .tools.registry import tools_for

        registry = AgentRegistry(self.config)

        def _tool_names(toolsets: Any) -> set[str]:
            names = {tool.name for tool in tools_for(toolsets)}
            if deferred:
                names |= {"tool_search", "tool_describe", "dispatch_action"}
            return names

        allowed = _tool_names(getattr(base, "toolsets", None))
        denied = set(getattr(base, "deny_tools", set()) or ())
        read_only = bool(getattr(base, "read_only_tools", False))
        base_allowed = set(getattr(base, "allowed_tools", set()) or ())
        if base_allowed:
            allowed &= base_allowed
        base_definition = registry.get(
            str(getattr(base, "agent_name", "") or ""))
        if base_definition is not None:
            allowed &= _tool_names(set(base_definition.toolsets))
            if base_definition.tools_allow:
                allowed &= set(base_definition.tools_allow)
            denied |= set(base_definition.tools_deny)
            read_only = read_only or bool(base_definition.read_only)
        allowed -= denied
        chain: list[SubagentRecord] = []
        cursor = parent_record
        seen: set[str] = set()
        while cursor is not None and cursor.id not in seen:
            seen.add(cursor.id)
            chain.append(cursor)
            cursor = self.get(cursor.parent_id) if cursor.parent_id else None
        for ancestor in reversed(chain):
            allowed &= _tool_names(set(ancestor.toolsets or []))
            ancestor_definition = registry.get(ancestor.agent_name)
            if ancestor_definition is not None:
                if ancestor_definition.tools_allow:
                    allowed &= set(ancestor_definition.tools_allow)
                denied |= set(ancestor_definition.tools_deny)
                read_only = read_only or bool(ancestor_definition.read_only)
            if str(ancestor.workspace or "") == "readonly":
                read_only = True
            allowed -= denied
        return allowed, denied, read_only

    def _sub_config(self, base: Any, definition: AgentDefinition,
                    allowed: set[str], mode: str, record: SubagentRecord,
                    *, read_only: bool = False,
                    parent_record: SubagentRecord | None = None):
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
        from .tools.registry import tools_for

        deferred = getattr(base, "tool_catalog_mode", "all") == "deferred"
        if parent_record is None and record.parent_id:
            parent_record = self.get(record.parent_id)
        parent_allowed, parent_denied, parent_read_only = \
            self._parent_restrictions(base, parent_record, deferred=deferred)
        available = {tool.name for tool in tools_for(allowed)}
        if deferred:
            available |= {"tool_search", "tool_describe", "dispatch_action"}
        denied = set(definition.tools_deny) | parent_denied
        if not definition.allowed_subagents:
            denied |= _DELEGATE_TOOLS
        if record.depth >= self.max_depth:
            denied |= _DELEGATE_TOOLS
        allowed_names = available - denied
        if definition.tools_allow:
            allowed_names &= set(definition.tools_allow)
        allowed_names &= parent_allowed
        if not allowed_names:
            allowed_names = set(_NO_TOOLS)
        effective_read_only = bool(
            read_only or parent_read_only or definition.read_only
            or mode == "readonly")
        overrides: dict[str, Any] = {
            "toolsets": set(allowed), "background_tasks": False,
            "workspace_lease": False, "_no_mcp": True,
            "agent_name": definition.name,
            "agent_prompt": definition.system_prompt,
            "allowed_tools": set(allowed_names),
        }
        if workdir is not None:
            overrides["workdir"] = workdir
        if effective_read_only:
            overrides["read_only_tools"] = True
        if definition.effort:
            try:
                from .efforts import levels_for
                from .llm import effort_support, sanitize_effort
                provider, _, model_name = str(
                    getattr(base, "model", "")).partition("/")
                supported = effort_support(
                    provider, model_name,
                    levels_for(base, provider, model_name))
                cleaned = sanitize_effort(definition.effort, provider,
                                          model_name, supported)
                if cleaned:
                    overrides["reasoning_effort"] = cleaned
                    overrides["reasoning_effort_auto"] = False
                    overrides["reasoning_effort_adaptive"] = False
            except Exception as exc:  # noqa: BLE001
                logger.debug("agent effort override failed", exc_info=exc)
        config = replace(base, **overrides)
        config.deny_tools = set(getattr(base, "deny_tools", set()) or ()) | denied
        return config, workspace_path, ""

    # -- fan-out / fan-in ---------------------------------------------- #
    def fan_out(self, parent_lineage: AgentLineage, tasks: list[Any], *,
                concurrency: int = 0, timeout: float = 0,
                token_budget: int = 0, cost_budget: float = 0.0,
                aggregate_token_budget: int = 0,
                aggregate_cost_budget: float = 0.0,
                agent_name: str = "", context: str = "",
                parent_emit: Callable | None = None,
                parent_cancelled: Callable[[], bool] | None = None,
                parent_ask: Callable | None = None,
                parent_session: Any = None,
                parent_inject: Callable | None = None) -> dict[str, Any]:
        started = time.monotonic()
        normalized: list[dict[str, Any]] = []
        for item in tasks or []:
            if isinstance(item, str):
                # String tasks inherit the fan-out call's timeout/budgets.
                normalized.append({"goal": item, "timeout": timeout,
                                   "token_budget": token_budget,
                                   "cost_budget": cost_budget})
            elif isinstance(item, dict):
                normalized.append({
                    "goal": str(item.get("goal") or item.get("task")
                                or item.get("prompt") or ""),
                    "agent": str(item.get("agent") or agent_name or ""),
                    "description": str(item.get("description") or ""),
                    "model": str(item.get("model") or ""),
                    "toolsets": item.get("toolsets"),
                    "timeout": item.get("timeout") or timeout,
                    "token_budget": item.get("token_budget") or token_budget,
                    "cost_budget": item.get("cost_budget") or cost_budget,
                    "workspace": str(item.get("workspace") or ""),
                    "context": str(item.get("context") or context or ""),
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
            workspace = str(spec.get("workspace") or "")
            return self.run_one(
                parent_lineage, spec["goal"],
                agent_name=spec.get("agent", ""),
                description=spec.get("description", ""),
                model=spec.get("model", ""),
                toolsets=spec.get("toolsets"),
                timeout=float(spec.get("timeout") or 0),
                token_budget=int(spec.get("token_budget") or 0),
                cost_budget=float(spec.get("cost_budget") or 0.0),
                workspace=workspace,
                context=spec.get("context", ""),
                parent_emit=parent_emit, parent_cancelled=parent_cancelled,
                parent_ask=parent_ask, parent_session=parent_session,
                parent_inject=parent_inject,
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
        if record is None or record.status in _COMPLETED_STATUSES:
            return False
        record.cancel_event.set()
        if record.status == "queued":
            record.status = "cancelling"
        self.hub.publish("subagent.cancelling", AgentLineage(
            record.id, record.parent_id, record.root_id, record.depth),
            label=record.goal[:200], agent=record.agent_name)
        return True

    def steer(self, agent_id: str, text: str) -> bool:
        with self._lock:
            record = self._records.get(agent_id)
        if record is None or record.status not in _ACTIVE_STATUSES:
            return False
        record.steer(text)
        self.hub.publish("subagent.steered", AgentLineage(
            record.id, record.parent_id, record.root_id, record.depth),
            label=scrub(str(text))[:200], agent=record.agent_name)
        return True

    def pause(self, agent_id: str, paused: bool = True) -> bool:
        with self._lock:
            record = self._records.get(agent_id)
        if record is None or record.status not in _ACTIVE_STATUSES:
            return False
        if paused:
            record.pause_event.set()
        else:
            record.pause_event.clear()
        self.hub.publish("subagent.paused" if paused else "subagent.resumed",
                         AgentLineage(record.id, record.parent_id,
                                      record.root_id, record.depth),
                         label=record.goal[:200], agent=record.agent_name)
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

    def get_by_session(self, session_id: str) -> SubagentRecord | None:
        record = self.get(session_id)
        return record or self._load_record(session_id)

    def active_labels(self) -> list[tuple[str, str]]:
        """Newest first, without serializing past turns, logs or usage."""
        with self._lock:
            active = [r for r in self._records.values() if r.status in _ACTIVE_STATUSES]
            active.sort(key=lambda r: r.started, reverse=True)
            return [(r.agent_name, r.goal) for r in active]

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            records = list(self._records.values())
        return [record.as_dict() for record in
                sorted(records, key=lambda r: r.started, reverse=True)]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            records = list(self._records.values())
        active = _ACTIVE_STATUSES
        cost_total: float | None = 0.0
        for record in records:
            if record.cost is None:
                if record.usage:
                    cost_total = None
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

    # -- event serialization ------------------------------------------- #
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


class AgentRecordLike:
    """Typing alias for parent records used for permit donation."""


def new_agent_id() -> str:
    return uuid.uuid4().hex[:12]
