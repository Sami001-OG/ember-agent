"""Control tools for the deferred tool catalog."""

from __future__ import annotations

from .catalog import compact_signature, sanitize_description, search_tools
from .common import json_result
from .registry import Tool, get, register, tools_for


def tool_search(ctx, query: str, limit: int = 8) -> str:
    rows = search_tools(query, tools_for(ctx.config.toolsets), limit)
    return json_result(query=query, results=rows)


def tool_describe(ctx, id: str) -> str:
    tool = get(id)
    allowed = {item.name for item in tools_for(ctx.config.toolsets)}
    if tool is None or tool.name not in allowed:
        return json_result(error=f"No enabled tool named {id}")
    parameters = tool.parameters
    if len(str(parameters)) > 12000:
        parameters = {"_omitted": "schema too large; use compact input signature"}
    return json_result(
        id=tool.name,
        description=sanitize_description(tool.description, 1000),
        input=compact_signature(tool, limit=4000),
        parameters=parameters,
        toolset=tool.toolset,
        risk=tool.risk,
    )


def dispatch_action(ctx, id: str = "", args: dict | None = None) -> str:
    # The agent loop resolves, policy-checks and executes the target tool.
    return json_result(error="dispatch_action must be handled by the agent loop")


def register_deferred() -> None:
    register(Tool(
        "tool_search",
        "Search the deferred tool catalog. Returns compact names, descriptions "
        "and input signatures. Use English keywords.",
        {"type": "object", "properties": {
            "query": {"type": "string"}, "limit": {"type": "integer"}},
         "required": ["query"]}, tool_search, "low", "core", True,
    ))
    register(Tool(
        "tool_describe",
        "Load the full input schema for a tool found through tool_search.",
        {"type": "object", "properties": {"id": {"type": "string"}},
         "required": ["id"]}, tool_describe, "low", "core", True,
    ))
    register(Tool(
        "dispatch_action",
        "Call a deferred tool by id with its arguments under 'args'.",
        {"type": "object", "properties": {
            "id": {"type": "string"}, "args": {"type": "object"}},
         "required": ["id"]}, dispatch_action, "low", "core",
    ))
