"""Agent-quality tools: planning, memory, clarification, delegation, recall."""

from __future__ import annotations

import threading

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


_delegation_depth = 0
_delegation_lock = threading.Lock()


def delegate_task(ctx: ToolContext, goal: str, model: str = "",
                  toolsets: list[str] | None = None) -> str:
    """Run a focused subagent with its own context; returns its final answer."""
    global _delegation_depth
    with _delegation_lock:
        if _delegation_depth >= 1:
            return json_result(error="Recursive delegation is not allowed")
        _delegation_depth += 1
    try:
        from ..graph import Agent  # local import avoids a circular dependency
        from ..session import Session

        allowed = set(toolsets or ["core", "web"])
        if "all" in allowed:
            allowed = {"core", "web"}
        allowed.discard("intel")  # no recursive delegation
        allowed.discard("mcp")
        base = ctx.config
        if model:
            from ..models import ModelCatalog
            base = ModelCatalog(base).configured(model)
        sub_config = base.overridden(
            toolsets=allowed,
            max_steps=10,
        )
        sub_config.background_tasks = False
        # The parent turn already holds the workspace writer lease. Taking it
        # again from the same process would always conflict and make
        # delegation unusable under the default lease. The parent lease still
        # excludes other clients for the subagent's whole run.
        sub_config.workspace_lease = False
        sub_config._no_mcp = True  # type: ignore[attr-defined]
        agent = Agent(sub_config, session=Session.new(sub_config.session_dir, f"sub: {goal[:40]}"))
        try:
            answer = agent.run(goal, ask_user=None, emit=None)
            outcome = getattr(agent, "outcome", "complete")
            return json_result(
                goal=goal, answer=answer, outcome=outcome,
                verification=getattr(agent, "last_verification", "unverified"),
                ok=outcome == "complete",
            )
        finally:
            close = getattr(agent, "close", None)
            if callable(close):
                close()
    except Exception as exc:  # noqa: BLE001
        return json_result(error=f"Delegation failed: {exc}")
    finally:
        with _delegation_lock:
            _delegation_depth -= 1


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
    register(Tool(
        "delegate_task", "Delegate a focused subtask to an independent subagent.",
        {"type": "object", "properties": {
            "goal": {"type": "string"}, "model": {"type": "string"},
            "toolsets": {"type": "array", "items": {"type": "string"}}},
         "required": ["goal"]}, delegate_task, "medium", "intel",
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
