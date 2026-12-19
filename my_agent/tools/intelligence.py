"""Agent-quality tools: planning, memory, clarification, delegation, recall."""

from __future__ import annotations

from ..session import search_sessions
from .common import json_result
from .registry import Tool, ToolContext, register


def todo(ctx: ToolContext, action: str, tasks: list[str] | None = None,
         task_id: str = "", status: str = "done", text: str = "") -> str:
    if ctx.todos is None:
        return json_result(error="Task list unavailable")
    try:
        if action == "set":
            result = ctx.todos.set(tasks or [])
        elif action == "add":
            result = ctx.todos.add(text)
        elif action == "update":
            result = ctx.todos.update(task_id, status, text or None)
        elif action == "clear":
            result = ctx.todos.clear()
        elif action == "list":
            result = ctx.todos.render()
        else:
            return json_result(error=f"Unknown action: {action}")
        return json_result(result=result)
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def memory(ctx: ToolContext, action: str, text: str = "", query: str = "",
           item_id: str = "", category: str = "fact") -> str:
    if ctx.memory is None:
        return json_result(error="Memory unavailable")
    try:
        if action == "add":
            return json_result(id=ctx.memory.add(text, category), saved=True)
        if action == "search":
            return json_result(query=query, items=ctx.memory.search(query))
        if action == "list":
            return json_result(items=ctx.memory.list())
        if action == "remove":
            return json_result(removed=ctx.memory.remove(item_id))
        return json_result(error=f"Unknown action: {action}")
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def session_search(ctx: ToolContext, query: str, limit: int = 5) -> str:
    try:
        return json_result(query=query, matches=search_sessions(
            ctx.config.session_dir, query, limit
        ))
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def clarify(ctx: ToolContext, question: str, options: list[str] | None = None) -> str:
    if ctx.ask_user is None:
        return json_result(error="No interactive channel available; decide yourself")
    try:
        answer = ctx.ask_user(question, options or [])
        return json_result(question=question, answer=answer)
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def _manager_and_lineage(ctx: ToolContext):
    """Resolve the shared manager and this caller's lineage.

    Lineage (not a process-wide counter) decides whether delegation is
    allowed: siblings at the same depth never block each other, while a
    child that would exceed the configured maximum depth is refused.
    """
    from ..activity import AgentLineage
    from ..subagents import SubagentManager

    lineage = getattr(ctx, "lineage", None) or AgentLineage.root("root")
    manager = getattr(ctx, "subagents", None)
    if manager is None:
        hub = getattr(ctx, "activity_hub", None)
        manager = SubagentManager(ctx.config, hub=hub)
    return manager, lineage


def delegate_task(ctx: ToolContext, goal: str = "", model: str = "",
                  toolsets: list[str] | None = None,
                  timeout: int = 0, token_budget: int = 0,
                  cost_budget: float = 0.0, workspace: str = "",
                  agent: str = "", agent_name: str = "",
                  description: str = "", session_id: str = "",
                  context: str = "", background: bool = False) -> str:
    """Run one focused subagent; returns a structured result.

    The subagent runs in its own persisted child session under a child
    lineage. ``agent`` selects a registered subagent agent definition (e.g.
    explore/general/custom), ``model`` lets the caller choose any available
    provider/model route, and ``session_id`` continues an existing child.
    """
    try:
        manager, lineage = _manager_and_lineage(ctx)
        config_budget_tokens = int(getattr(ctx.config, "subagent_token_budget", 0) or 0)
        config_budget_cost = float(getattr(ctx.config, "subagent_cost_budget", 0.0) or 0.0)
        result = manager.run_one(
            lineage, goal, model=model, toolsets=toolsets,
            timeout=int(timeout or 0),
            token_budget=int(token_budget or config_budget_tokens),
            cost_budget=float(cost_budget or config_budget_cost),
            workspace=workspace,
            agent_name=str(agent or agent_name or ""),
            description=description, session_id=session_id,
            context=context, background=bool(background),
            parent_emit=ctx.emit, parent_cancelled=ctx.cancelled,
            parent_ask=ctx.ask_user, parent_session=ctx.session,
            parent_inject=ctx.inject_note)
        return json_result(**result)
    except Exception as exc:  # noqa: BLE001
        return json_result(error=f"Delegation failed: {exc}")


# OpenCode names this tool `subagent`; keep an explicit alias whose schema
# and dispatch mirror delegate_task.
def subagent(ctx: ToolContext, agent: str = "", description: str = "",
             prompt: str = "", goal: str = "", model: str = "",
             session_id: str = "", background: bool = False,
             context: str = "", workspace: str = "",
             toolsets: list[str] | None = None, timeout: int = 0,
             token_budget: int = 0, cost_budget: float = 0.0) -> str:
    return delegate_task(
        ctx, goal=goal or prompt, agent=agent, agent_name=agent,
        description=description, model=model, session_id=session_id,
        background=background, context=context, workspace=workspace,
        toolsets=toolsets, timeout=timeout, token_budget=token_budget,
        cost_budget=cost_budget)


def delegate_tasks(ctx: ToolContext, tasks: list | None = None,
                   concurrency: int = 0, timeout: int = 0,
                   token_budget: int = 0, cost_budget: float = 0.0,
                   aggregate_token_budget: int = 0,
                   aggregate_cost_budget: float = 0.0,
                   agent: str = "", context: str = "") -> str:
    """Fan out independent subtasks concurrently and aggregate results.

    Each item is a goal string or an object with goal/agent/model/toolsets/
    timeout/token_budget/cost_budget/workspace/context. Results come back in
    input order with per-task status plus aggregate usage.
    """
    try:
        manager, lineage = _manager_and_lineage(ctx)
        result = manager.fan_out(
            lineage, list(tasks or []), concurrency=int(concurrency or 0),
            timeout=int(timeout or 0), token_budget=int(token_budget or 0),
            cost_budget=float(cost_budget or 0.0),
            aggregate_token_budget=int(aggregate_token_budget or 0),
            aggregate_cost_budget=float(aggregate_cost_budget or 0.0),
            agent_name=agent, context=context,
            parent_emit=ctx.emit, parent_cancelled=ctx.cancelled,
            parent_ask=ctx.ask_user, parent_session=ctx.session,
            parent_inject=ctx.inject_note)
        return json_result(**result)
    except Exception as exc:  # noqa: BLE001
        return json_result(error=f"Fan-out failed: {exc}")


def use_skill(ctx: ToolContext, action: str = "invoke", name: str = "",
              values: dict | None = None, description: str = "",
              content: str = "", args: list[str] | None = None,
              tools: list[str] | None = None) -> str:
    """List, invoke, or create parameterized skill playbooks."""
    if ctx.skills is None:
        return json_result(error="Skill registry unavailable")
    try:
        if action == "list":
            return json_result(skills=ctx.skills.list())
        if action == "create":
            path = ctx.skills.create(name, description, content, args, tools)
            return json_result(created=str(path), name=name)
        if action in {"load", "invoke"}:
            if action == "load":
                return json_result(skill=name, content=ctx.skills.load(name))
            return json_result(**ctx.skills.invoke(name, values or {}))
        return json_result(error=f"Unknown action: {action}")
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def undo(ctx: ToolContext, action: str = "restore", checkpoint_id: str = "") -> str:
    """Undo an autonomous edit, or list available checkpoints."""
    store = ctx.checkpoints
    if store is None:
        return json_result(error="Checkpoints unavailable")
    try:
        if action == "list":
            return json_result(checkpoints=store.list())
        if action == "restore":
            return json_result(restored=store.restore(checkpoint_id))
        return json_result(error=f"Unknown action: {action}")
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def register_intel() -> None:
    register(Tool(
        "todo", "Manage the task list: set, add, update, list, clear. Use it for multi-step work.",
        {"type": "object", "properties": {
            "action": {"type": "string"}, "tasks": {"type": "array", "items": {"type": "string"}},
            "task_id": {"type": "string"}, "status": {"type": "string"},
            "text": {"type": "string"}}, "required": ["action"]},
        todo, "low", "intel", False,
    ))
    register(Tool(
        "memory", "Persistent memory: add, search, list, remove facts across sessions.",
        {"type": "object", "properties": {
            "action": {"type": "string"}, "text": {"type": "string"},
            "query": {"type": "string"}, "item_id": {"type": "string"},
            "category": {"type": "string"}}, "required": ["action"]},
        memory, "low", "intel",
    ))
    register(Tool(
        "undo", "Undo the last file edit: action=restore|list, checkpoint_id=optional.",
        {"type": "object", "properties": {
            "action": {"type": "string"}, "checkpoint_id": {"type": "string"}},
         "required": ["action"]}, undo, "medium", "intel",
    ))
    register(Tool(
        "session_search", "Search previous conversations for relevant context.",
        {"type": "object", "properties": {
            "query": {"type": "string"}, "limit": {"type": "integer"}},
         "required": ["query"]}, session_search, "low", "intel", True,
    ))
    register(Tool(
        "clarify", "Ask the user a clarifying question when requirements are ambiguous.",
        {"type": "object", "properties": {
            "question": {"type": "string"}, "options": {"type": "array", "items": {"type": "string"}}},
         "required": ["question"]}, clarify, "low", "intel", True,
    ))
    register(Tool(
        "use_skill", "Skills: action=list|invoke|load|create. Invoke loads a "
        "parameterized playbook; create writes a new user skill to disk.",
        {"type": "object", "properties": {
            "action": {"type": "string"}, "name": {"type": "string"},
            "values": {"type": "object"}, "description": {"type": "string"},
            "content": {"type": "string"},
            "args": {"type": "array", "items": {"type": "string"}},
            "tools": {"type": "array", "items": {"type": "string"}}},
         "required": ["action"]}, use_skill, "low", "intel",
    ))
    delegation_props = {
        "agent": {"type": "string"},
        "description": {"type": "string"},
        "goal": {"type": "string"},
        "model": {"type": "string"},
        "toolsets": {"type": "array", "items": {"type": "string"}},
        "timeout": {"type": "integer"},
        "token_budget": {"type": "integer"},
        "cost_budget": {"type": "number"},
        "workspace": {"type": "string"},
        "context": {"type": "string"},
        "session_id": {"type": "string"},
        "background": {"type": "boolean"},
    }
    register(Tool(
        "subagent", "Delegate work to a registered subagent (agent, "
        "description, prompt). Use a specific agent type for focused tasks; "
        "choose any available provider/model with `model` if needed. "
        "Continues an existing child with session_id; background=true "
        "returns immediately. workspace: shared|readonly|worktree; "
        "context: isolated|fork.",
        {"type": "object", "properties": {
            **delegation_props,
            "prompt": {"type": "string"},
        }, "required": ["prompt"]}, subagent, "medium", "intel",
    ))
    register(Tool(
        "delegate_task", "Delegate one focused subtask to an independent "
        "subagent with its own context. Use only for independent work that "
        "benefits from isolation; handle simple requests yourself. "
        "agent selects the subagent type; model selects any available route; "
        "session_id continues a child. workspace: shared|readonly|worktree. "
        "token_budget/cost_budget=0 (config default) disables that cap.",
        {"type": "object", "properties": delegation_props,
         "required": ["goal"]}, delegate_task, "medium", "intel",
    ))
    register(Tool(
        "delegate_tasks", "Fan out independent subtasks to concurrent "
        "subagents and aggregate structured results in input order. Use "
        "when several independent subtasks can proceed in parallel; do "
        "not delegate simple or strictly sequential work.",
        {"type": "object", "properties": {
            "tasks": {"type": "array", "items": {"type": "object"}},
            "concurrency": {"type": "integer"}, "timeout": {"type": "integer"},
            "token_budget": {"type": "integer"}, "cost_budget": {"type": "number"},
            "aggregate_token_budget": {"type": "integer"},
            "aggregate_cost_budget": {"type": "number"},
            "agent": {"type": "string"}, "context": {"type": "string"}},
         "required": ["tasks"]}, delegate_tasks, "medium", "intel",
    ))


def register_all() -> None:
    from .ast_tools import register_ast_tools
    from .builtin import register_builtins
    from .deferred import register_deferred
    from .orchestration import register_orchestration
    from .web import register_web

    register_builtins()
    register_ast_tools()
    register_web()
    register_intel()
    register_orchestration()
    register_deferred()
