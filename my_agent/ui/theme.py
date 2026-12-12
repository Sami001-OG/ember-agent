"""Palette, theme and shared UI constants."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textual.theme import Theme

# --------------------------------------------------------------------------- #
# Palette
# --------------------------------------------------------------------------- #

ACCENT = "#B794F4"      # lavender
TEXT = "#F5F5F5"        # soft white
DIM = "#A1A1AA"         # muted gray
FAINT = "#968BA6"       # faint text, gutters
SUCCESS = "#91C99A"     # soft green
WARNING = "#D9B36C"
ERROR = "#E57373"
BLUE = "#929292"
BORDER = "#30283D"
SELECTION = "#211A2D"
SURFACE_ALT = "#07060B"
SURFACE_RAISED = "#0D0A13"
BORDER_SOFT = "#241C30"
INFO = "#8FB8D9"

THEME = Theme(
    name="ember",
    primary=ACCENT,
    secondary=BLUE,
    accent=ACCENT,
    foreground="#F7F0FA",
    background="#15121B",
    surface="#15121B",
    panel=SELECTION,
    success=SUCCESS,
    warning=WARNING,
    error=ERROR,
    dark=True,
    variables={
        "border": BORDER,
        "border2": BORDER_SOFT,
        "muted": FAINT,
        "selection": SELECTION,
        "surface2": "#201927",
        "surface3": "#26202E",
        "prompt-fill": "#241E31",
        "user-fill": "#302339",
        "prompt-accent": "#FFBE95",
        "secondary-text": "#C1B4CA",
        "heading": "#FFD1AE",
        "progress-ink": "#EAD8F6",
        "info": INFO,
        "accent2": "#8E6BB8",
    },
)

THEME_LIGHT = Theme(
    name="ember-light",
    primary="#b8542f",
    secondary="#3f6688",
    accent="#b8542f",
    foreground="#2f2a24",
    background="#f7f2ea",
    surface="#efe8dc",
    panel="#e7dfd1",
    success="#2f6b2a",
    warning="#8a5a12",
    error="#a3262e",
    dark=False,
    variables={
        "border": "#d8c9b6",
        "border2": "#cbbba5",
        "muted": "#706558",
        "selection": "#e7dfd1",
        "surface2": "#fbf8f2",
        "surface3": "#f1eadf",
        "prompt-fill": "#fffaf2",
        "user-fill": "#eee4f5",
        "prompt-accent": "#7951a4",
        "secondary-text": "#635950",
        "heading": "#963D27",
        "progress-ink": "#4D3463",
        "info": "#466b86",
        "accent2": "#8a5638",
    },
)

SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

COMMANDS = [
    "/help", "/status", "/model", "/mode", "/plan", "/build", "/tools",
    "/context", "/compact", "/new", "/clear", "/sessions", "/resume",
    "/memory", "/skills", "/skill", "/mcp", "/undo", "/rewind", "/diff",
    "/stash", "/queue", "/jobs", "/tab", "/usage", "/images", "/goal", "/bg", "/task", "/worktree",
    "/trajectory", "/export", "/exit", "/connect", "/disconnect",
]

COMMAND_HELP = [
    ("/help [query|keys]", "Search commands or show keyboard shortcuts"),
    ("/status", "Model, session, steps and token usage"),
    ("/model [query]", "Switch model (fuzzy; favorite subcommand)"),
    ("/mode [auto|hybrid|approval]", "Change the permission mode"),
    ("/plan", "Read-only planning mode"),
    ("/build", "Leave planning mode"),
    ("/tools", "List available tools"),
    ("/context", "Context-window usage"),
    ("/compact", "Summarize older messages"),
    ("/new", "Start a fresh session"),
    ("/clear", "Clear the transcript"),
    ("/sessions", "List recent sessions"),
    ("/resume [id]", "Resume a session"),
    ("/memory", "List, add, search or remove memory"),
    ("/skills", "List installed skills"),
    ("/skill name key=value", "Run a skill"),
    ("/mcp", "MCP servers and tools"),
    ("/undo [id]", "Undo the last edit (or list checkpoints)"),
    ("/rewind [step]", "Restore workspace and transcript to a step"),
    ("/diff", "Show changes since the latest step snapshot"),
    ("/stash", "Park or restore the current draft"),
    ("/queue", "Show queued prompts"),
    ("/jobs", "Worker pool activity"),
    ("/tab new|next|close|list", "Manage session tabs"),
    ("/usage", "Token and estimated cost breakdown"),
    ("/images", "List image files in the workspace"),
    ("/goal [text]", "Set or show the durable goal"),
    ("/bg <prompt>", "Run a prompt in a background session"),
    ("/task list|cancel", "Manage background tasks"),
    ("/worktree list|create|remove", "Manage git worktree lanes"),
    ("/trajectory [path]", "Export a ShareGPT trajectory"),
    ("/export", "Save the transcript as Markdown"),
    ("/exit", "Quit"),
]

TITLES = {
    "terminal": "Bash", "execute_code": "Python", "process": "Process",
    "read_file": "Read", "write_file": "Write", "patch": "Edit",
    "list_directory": "LS", "glob": "Glob", "grep": "Grep",
    "web_search": "Search", "web_fetch": "Fetch", "http_request": "HTTP",
    "delegate_task": "Task", "use_skill": "Skill", "todo": "Plan",
    "memory": "Memory", "session_search": "History", "clarify": "Ask",
    "calculator": "Calc", "current_time": "Time",
    "verify": "Verify", "undo": "Undo",
}

DETAIL_KEYS = ("path", "pattern", "query", "url", "goal", "name",
               "expression", "action", "command")


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or singular + "s")
    return f"{count} {word}"


def _one_line(value: Any, limit: int = 0) -> str:
    text = " ".join(str(value).split())
    if limit and len(text) > limit:
        return text[: limit - 1] + "…"
    return text


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except (ValueError, OSError):
        return str(path)
