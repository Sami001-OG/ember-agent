"""Orchestration tools merged from OpenClaw and Hermes."""

from __future__ import annotations

from ..tasks import TaskCapacityError
from .common import json_result, safe_path
from .registry import Tool, register


def goal(ctx, action: str = "status", objective: str = "") -> str:
    store = ctx.goals
    if store is None:
        return json_result(error="Goal store unavailable")
    try:
        if action == "set":
            if ctx.task_state is not None:
                ctx.task_state.update("verification", "")
            return json_result(goal=store.set(objective).as_dict())
        if action == "clear":
            store.clear()
            return json_result(cleared=True)
        if action == "status":
            return json_result(goal=store.goal.as_dict() if store.goal else None)
        if action in {"pause", "resume", "block", "complete"}:
            status = {"pause": "paused", "resume": "active",
                      "block": "blocked", "complete": "achieved"}[action]
            item = store.status(status)
            return json_result(goal=item.as_dict() if item else None)
        return json_result(error=f"Unknown action: {action}")
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def worktree(ctx, action: str = "list", name: str = "", force: bool = False) -> str:
    manager = ctx.worktrees
    if manager is None:
        return json_result(error="Worktrees unavailable")
    try:
        if action == "list":
            return json_result(worktrees=manager.list())
        if action == "create":
            return json_result(path=str(manager.create(name)))
        if action == "remove":
            return json_result(result=manager.remove(name, force))
        return json_result(error=f"Unknown action: {action}")
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def background(ctx, action: str = "list", prompt: str = "", task_id: str = "") -> str:
    manager = ctx.tasks
    if manager is None:
        return json_result(error="Background tasks unavailable")
    if action == "submit":
        try:
            return json_result(id=manager.submit(prompt))
        except TaskCapacityError as exc:
            return json_result(error=str(exc))
    if action == "list":
        return json_result(tasks=manager.list(), summary=manager.snapshot())
    if action == "cancel":
        return json_result(cancelled=manager.cancel(task_id))
    return json_result(error=f"Unknown action: {action}")


def trajectory(ctx, path: str = "") -> str:

    from ..trajectory import export

    try:
        target = (safe_path(ctx.config.workdir, path) if path
                  else ctx.config.workdir / "trajectory.json")
        from ..safety import is_control, is_sensitive

        if is_control(target) or is_sensitive(target):
            return json_result(error="Refusing to export over a protected path")
        count = export(ctx.session, target)
        return json_result(path=str(target), messages=count)
    except Exception as exc:  # noqa: BLE001
        return json_result(error=str(exc))


def register_orchestration() -> None:
    register(Tool(
        "goal", "Durable goal: action=set|status|pause|resume|block|complete|clear.",
        {"type": "object", "properties": {
            "action": {"type": "string"}, "objective": {"type": "string"}},
         "required": ["action"]}, goal, "low", "intel",
    ))
    register(Tool(
        "worktree", "Git worktree lanes: action=list|create|remove, name, force.",
        {"type": "object", "properties": {
            "action": {"type": "string"}, "name": {"type": "string"},
            "force": {"type": "boolean"}}, "required": ["action"]},
        worktree, "medium", "core",
    ))
    register(Tool(
        "background", "Background sessions: action=submit|list|cancel.",
        {"type": "object", "properties": {
            "action": {"type": "string"}, "prompt": {"type": "string"},
            "task_id": {"type": "string"}}, "required": ["action"]},
        background, "low", "intel",
    ))
    register(Tool(
        "trajectory", "Export the session as a ShareGPT training trajectory.",
        {"type": "object", "properties": {"path": {"type": "string"}}},
        trajectory, "low", "intel", False,
    ))
