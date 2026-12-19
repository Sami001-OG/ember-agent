"""Headless CLI commands for the agent."""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path
import time
from typing import Any

import typer
from rich import box
from rich.console import Console
from rich.json import JSON
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text

from .config import Config, load_config
from .memory import Memory
from .session import Session
from .turn_timing import receipt_rate

app = typer.Typer(help="Ember — same model, fewer tokens, more finished work.")
console = Console(highlight=False)

ACCENT = "#e08a63"
TEXT = "#e9e5dc"
DIM = "dim"
SUCCESS = "green"
WARNING = "yellow"
ERROR = "red"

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


# --------------------------------------------------------------------------- #
# Small presentation helpers
# --------------------------------------------------------------------------- #
def _one_line(value: Any, limit: int = 0) -> str:
    text = " ".join(str(value).split())
    if limit and len(text) > limit:
        return text[: limit - 1] + "…"
    return text


def _brand(meta: str = "") -> None:
    line = Text("✻ Ember", style=f"bold {ACCENT}")
    if meta:
        line.append("   " + meta, style=DIM)
    console.print(line)


def _notice(message: str, style: str = DIM) -> None:
    line = Text("• ", style=DIM)
    line.append(message, style=style)
    console.print(line)


def _error(message: str) -> None:
    line = Text("! ", style=f"bold {ERROR}")
    line.append(message, style=ERROR)
    console.print(line)


def _risk(risk: str) -> Text:
    color = {"low": SUCCESS, "medium": WARNING, "high": ERROR}.get(risk, DIM)
    return Text(risk, style=color)


def _table(*columns: tuple[str, dict[str, Any]], title: str = "") -> Table:
    table = Table(
        box=box.SIMPLE_HEAD,
        show_edge=False,
        pad_edge=False,
        expand=False,
        padding=(0, 1),
        header_style=f"bold {DIM}",
        border_style=DIM,
        title=title or None,
        title_justify="left",
        title_style=f"bold {TEXT}",
    )
    for header, options in columns:
        table.add_column(header, **options)
    return table


def _tool_args(name: str, args: dict[str, Any]) -> str:
    return _one_line(json.dumps(args, ensure_ascii=False), 110)


def _tool_summary(name: str, result: str) -> tuple[str, bool]:
    try:
        data = json.loads(result)
    except (json.JSONDecodeError, TypeError):
        return _one_line(result, 180), False
    if isinstance(data, dict) and data.get("error"):
        return _one_line(data["error"], 180), True
    if not isinstance(data, dict):
        return _one_line(data, 180), False
    if name in {"terminal", "execute_code"}:
        out = str(data.get("stdout") or "").strip()
        err = str(data.get("stderr") or "").strip()
        if out:
            return _one_line(out, 180), False
        if err:
            return _one_line(err, 180), True
        code = data.get("exit_code", 0)
        return f"exit {code}", code not in (0, None)
    if name == "read_file":
        return f"{data.get('total_lines', '?')} lines", False
    if name == "write_file":
        return f"wrote {data.get('bytes', '?')} bytes", False
    if name == "patch":
        return f"changed {data.get('changed', '?')} chars", False
    if name == "web_search":
        results = data.get("results") or []
        first = results[0] if results else {}
        detail = f"{len(results)} results"
        if first.get("url"):
            detail += f" · {first['url']}"
        return _one_line(detail, 180), False
    if name in {"web_fetch", "http_request"}:
        return f"HTTP {data.get('status', '?')}", False
    if name == "delegate_task":
        return _one_line(data.get("answer", ""), 180), False
    if name == "calculator":
        return f"= {data.get('result', '?')}", False
    if name == "verify":
        output = str(data.get("output") or "")
        first = next((line.strip() for line in output.splitlines()
                      if line.strip()), "")
        state = "passed" if data.get("passed") else "failed"
        return _one_line(f"{state} · {first}", 180), not bool(data.get("passed"))
    if name == "undo":
        return f"{len(data.get('restored') or [])} file(s) restored", bool(data.get("error"))
    return _one_line(json.dumps(data, ensure_ascii=False), 180), False


def _plain_ask(question: str, options: list[str] | None = None) -> str:
    permission = question.lstrip().startswith("Permission:")
    console.print()
    title = Text("Allow this action?" if permission else "Ember asks",
                 style=f"bold {WARNING}")
    console.print(title)
    console.print(Text(question, style=TEXT))
    if options:
        if permission:
            console.print(Text("  " + "  |  ".join(options), style=DIM))
        else:
            for index, option in enumerate(options[:9], 1):
                console.print(Text(f"  {index}. {option}", style=DIM))
    try:
        if permission:
            return input("choice [d]: ").strip() or "d"
        return input("answer: ").strip()
    except (EOFError, KeyboardInterrupt):
        return "d" if permission else ""


def _emitter(streamed: dict[str, bool]):
    def emit(kind: str, data: dict[str, Any]) -> None:
        if kind == "step":
            limit = f"/{data['max']}" if data.get("max") else ""
            console.print(f"[dim]· step {data['step']}{limit}[/dim]")
        elif kind == "delta":
            if data.get("provisional"):
                return
            console.print(data["text"], end="", markup=False, highlight=False)
            streamed["yes"] = True
        elif kind == "stream_reset":
            streamed["yes"] = False
        elif kind == "tool_start":
            title = TITLES.get(data["name"], data["name"])
            line = Text("  ● ", style=f"bold {ACCENT}")
            line.append(title, style=f"bold {TEXT}")
            line.append(" " + _tool_args(data["name"], data.get("args", {})), style=DIM)
            console.print(line)
        elif kind == "tool_result":
            summary, is_error = _tool_summary(data["name"], data.get("result", ""))
            line = Text("  └ ", style=DIM)
            line.append(summary, style=ERROR if is_error else DIM)
            console.print(line)
        elif kind == "context":
            _notice(
                f"context {data.get('percent', 0):.0f}% · "
                f"{data.get('offloaded', 0)} offloaded · "
                f"{data.get('collapsed', 0)} collapsed"
            )
        elif kind == "final":
            if streamed["yes"]:
                console.print("\n")
            else:
                console.print()
                console.print(Markdown(data["text"]))
        elif kind == "error":
            console.print()
            _error(data["text"])
        elif kind in {"status", "progress", "milestone"}:
            _notice(data["text"])
        elif kind == "turn_result":
            outcome = ("limit reached" if data.get("limit")
                       else str(data.get("outcome") or "unknown"))
            verification = str(data.get("verification") or "unverified")
            model = " ".join(str(data.get("model") or "unknown").split())[:120]
            duration = data.get("duration")
            rate = receipt_rate(data)
            elapsed = (f"{duration:.1f}s" if type(duration) in (int, float)
                       else "time unknown")
            speed = (f"{rate:.1f} tok/s" if rate is not None
                     else "tok/s unknown")
            cache = data.get("cache_hit_rate")
            cache_note = (f" · cache {cache:.0f}%"
                          if type(cache) in (int, float) else "")
            _notice(f"Turn: {outcome.replace('_', ' ')} · {model} · {elapsed} · "
                    f"{speed}{cache_note} · verification: {verification}")

    return emit


def _json_emitter():
    def emit(kind: str, data: dict[str, Any]) -> None:
        print(json.dumps({"type": kind, **data}, ensure_ascii=False, default=str),
              flush=True)
    return emit


def _headless_plan_mode(cfg: Config, requested: bool) -> bool:
    agent_name = str(getattr(cfg, "agent_name", "") or "").strip().lower()
    return bool(requested or agent_name == "plan")


def _apply_headless_plan_policy(cfg: Config, *, requested: bool = False) -> bool:
    """Enforce plan/read-only policy without widening launch restrictions.

    Headless runs do not apply the TUI's agent-definition layer, so either
    ``--plan`` or ``EMBER_AGENT=plan`` must enforce read-only mode here. The
    tool catalogue is registered explicitly so this works from a cold process
    and never relies on a previous Agent construction. Plan mode only adds
    restrictions: existing deny rules and allowlists are preserved.
    """
    if not _headless_plan_mode(cfg, requested):
        return False
    from .tools.intelligence import register_all
    from .tools.registry import all_tools

    register_all()
    current_name = str(getattr(cfg, "agent_name", "") or "").strip().lower()
    if requested and current_name in {"", "build"}:
        cfg.agent_name = "plan"
    cfg.read_only_tools = True
    existing_deny = set(getattr(cfg, "deny_tools", set()) or ())
    cfg.deny_tools = existing_deny | {
        tool.name for tool in all_tools() if not tool.read_only
    }
    return True


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
@app.command("run")
def run(
    goal: str = typer.Argument(..., help="What the agent should accomplish."),
    model: str | None = typer.Option(None, "--model", "-m"),
    mode: str | None = typer.Option(None, "--mode", "-a", help="auto | hybrid | approval"),
    steps: int | None = typer.Option(None, "--steps", "-s",
                                     help="Maximum model steps; 0 is unlimited"),
    resume: str | None = typer.Option(None, "--resume", "-r", help="Session id to resume"),
    toolsets: str | None = typer.Option(None, "--toolsets", help="Comma-separated toolsets"),
    plan: bool = typer.Option(False, "--plan", help="Plan mode: block edits and commands"),
    format: str = typer.Option("text", "--format", help="text | json (NDJSON events)"),
    files: list[str] = typer.Option([], "--file", help="Attach file content to the goal"),
    continue_: bool = typer.Option(False, "--continue", help="Continue the latest session"),
) -> None:
    """Run the agent non-interactively toward a goal."""
    from .graph import Agent
    from .safety import scrub
    from .tools.common import safe_path as _safe_path

    base_cfg = load_config()
    from .models import ModelCatalog

    try:
        base_cfg = ModelCatalog(base_cfg).configured(model)
    except ValueError as exc:
        _error(str(exc))
        raise typer.Exit(code=2)
    try:
        cfg = base_cfg.overridden(
            autonomy_mode=mode, max_steps=steps,
            toolsets=set(toolsets.split(",")) if toolsets else None,
        )
    except ValueError as exc:
        _error(str(exc))
        return
    plan_mode = _apply_headless_plan_policy(cfg, requested=plan)
    if format not in {"text", "json"}:
        _error("format must be text or json")
        return
    if (not plan_mode and cfg.autonomy_mode in {"hybrid", "approval"}
            and (not sys.stdin.isatty() or format.lower() == "json")):
        # JSON output cannot safely interleave an approval prompt, and a closed
        # stdin cannot answer one. Refuse before any model call instead of
        # silently denying every edit and wasting a turn.
        _error("no interactive approval channel for this run mode; pass "
               "--mode auto for headless/JSON runs, or use `ember chat` to "
               "approve actions interactively")
        raise typer.Exit(code=2)
    attached = ""
    for raw in files:
        try:
            path = _safe_path(cfg.workdir, raw)
        except ValueError as exc:
            _error(str(exc))
            return
        from .safety import is_control, is_sensitive
        if is_sensitive(path) or is_control(path):
            _error(f"refusing protected file: {raw}")
            return
        if path.exists():
            attached += (f"\n\n--- {path} ---\n"
                         + scrub(path.read_text(encoding="utf-8", errors="replace"))[:30000])
    full_goal = goal + attached
    try:
        if resume:
            session = Session.load(cfg.session_dir, resume)
        elif continue_:
            session = Session.latest(cfg.session_dir) or Session.new(cfg.session_dir)
        else:
            session = Session.new(cfg.session_dir)
    except ValueError as exc:
        _error(str(exc))
        return
    agent = Agent(cfg, session=session, memory=Memory(cfg.memory_file))

    is_json = format.lower() == "json"
    try:
        if is_json:
            emit = _json_emitter()
        else:
            _brand(f"{cfg.model.rsplit('/', 1)[-1]}   ·   {cfg.autonomy_mode}")
            console.print(Text("─" * min(console.width, 78), style="dim"))
            streamed: dict[str, bool] = {"yes": False}
            emit = _emitter(streamed)
        ask = None if is_json else _plain_ask
        try:
            agent.run(full_goal, ask_user=ask, emit=emit)
        except KeyboardInterrupt:
            # Agent.run records the interruption and releases its leases before
            # propagating SIGINT. Report it through the normal headless contract.
            outcome = "cancelled"
            if not is_json:
                _error("Interrupted by user.")
        else:
            outcome = getattr(agent, "outcome", "complete")

        usage = agent.total_usage
        tokens = usage.get("total_tokens") or (
            (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0))
        if is_json:
            emit("summary", {"session": session.id, "steps": agent.steps,
                             "tokens": tokens, "outcome": outcome})
        else:
            console.print(Text(
                f"session {session.id}  ·  {agent.steps} steps  ·  "
                f"{tokens or '—'} tokens", style=DIM))
        if outcome in {"blocked", "incomplete", "verification_failed"}:
            raise typer.Exit(code=2)
        if outcome in {"error", "timeout", "cancelled"}:
            raise typer.Exit(code=3)
    finally:
        close = getattr(agent, "close", None)
        if callable(close):
            close()


@app.command("chat")
def chat(
    model: str | None = typer.Option(None, "--model", "-m"),
    resume: str | None = typer.Option(None, "--resume", "-r"),
) -> None:
    """Launch the full-screen terminal UI."""
    from .tui import run_tui

    run_tui(model=model, resume=resume)


@app.command("tools")
def tools() -> None:
    """List available tools."""
    from .tools.intelligence import register_all
    from .tools.registry import all_tools

    register_all()
    rows = all_tools()
    table = _table(
        ("tool", {"style": f"bold {ACCENT}", "no_wrap": True}),
        ("set", {"style": DIM, "no_wrap": True}),
        ("risk", {"no_wrap": True}),
        ("description", {"style": DIM, "overflow": "fold"}),
        title=f"tools · {len(rows)} available",
    )
    for tool in rows:
        table.add_row(tool.name, tool.toolset, _risk(tool.risk),
                      Text(tool.description, style=DIM))
    console.print(table)


@app.command("config")
def config() -> None:
    """Show current configuration."""
    from .llm import LLM

    cfg = load_config()
    waits = cfg.model_timeouts()
    payload = {
        "model": cfg.model,
        "provider_key_set": bool(LLM(cfg).api_key),
        "base_url": cfg.base_url,
        "mode": cfg.autonomy_mode,
        "dangerously_skip_permissions": cfg.dangerously_skip_permissions,
        "max_steps": cfg.max_steps,
        "step_checkpoint_fraction": cfg.step_checkpoint_fraction,
        "task_timeout": cfg.task_timeout,
        "provider_timeouts": {
            "connect": waits["connect"],
            "headers": waits["header"],
            "read": waits["read"],
            "request": waits["request"],
        },
        "toolsets": sorted(cfg.toolsets),
        "auto_approve": sorted(cfg.auto_approve_tools),
        "dangerous": sorted(cfg.dangerous_tools),
        "workdir": str(cfg.workdir),
        "sessions": str(cfg.session_dir),
        "context": {
            "window": cfg.context_window or "auto",
            "reserve": cfg.context_reserve,
            "auto_compact": cfg.auto_compact,
        },
        "stream": cfg.stream,
    }
    console.print(JSON(json.dumps(payload, indent=2, ensure_ascii=False)))


@app.command("models")
def models(refresh: bool = typer.Option(False, "--refresh", "-r",
                                        help="Fetch live model lists")) -> None:
    """List selectable models by provider, with auth status."""
    from .models import ModelCatalog

    cfg = load_config()
    catalog = ModelCatalog(cfg)
    from .models import LOCAL_PROVIDERS

    if refresh:
        errors = catalog.refresh()
        for provider, error in errors.items():
            _notice(f"{provider}: {error}", WARNING)
    else:
        catalog.ensure(cfg.model.split("/", 1)[0])
    choices = catalog.choices()
    table = _table(
        ("provider", {"style": f"bold {ACCENT}", "no_wrap": True}),
        ("model", {"style": TEXT, "overflow": "fold"}),
        ("state", {"style": DIM}),
        ("source", {"style": DIM}),
        ("freshness", {"style": DIM}),
        ("auth", {"style": DIM}),
        title=f"models · {len(choices)} selectable · ember run -m <query>",
    )
    for choice in choices:
        state = "current" if choice.current else ("favorite" if choice.favorite else "")
        auth = ("ready" if choice.key_set or choice.provider in LOCAL_PROVIDERS
                else "no key · ember connect")
        table.add_row(choice.provider, choice.name, state, choice.source,
                      "stale" if choice.stale else "fresh", auth)
    console.print(table)
    _notice("Connect a provider with ember connect to discover more models", DIM)


@app.command("connect")
def connect_cmd(provider: str = typer.Argument("", help="Provider id, e.g. nim")) -> None:
    """Connect a provider API key (stored 0600, never printed)."""
    import getpass
    import sys

    from .auth import AuthStore
    from .models import LOCAL_PROVIDERS, probe_models, provider_specs

    cfg = load_config()
    specs = provider_specs(cfg)
    auth = AuthStore()
    if not provider:
        table = _table(("provider", {"style": f"bold {ACCENT}"}),
                       ("name", {"style": TEXT}),
                       ("status", {"style": DIM}),
                       ("env", {"style": DIM}),
                       title="connect a provider")
        table.add_row("custom", "Custom provider (base URL + key)",
                      "add", "—")
        for spec in specs:
            connected = auth.connected(spec.id) or bool(
                spec.env and os.getenv(spec.env))
            table.add_row(spec.id, spec.name,
                          "connected" if connected else "not connected",
                          spec.env or "—")
        console.print(table)
        _notice("ember connect <provider>")
        return
    if provider.lower() == "custom":
        from .auth import AuthStore as _Auth
        from .models import derive_provider_name
        from .providers import ProviderCatalog

        try:
            base = input("Base URL (OpenAI-compatible or Anthropic): ").strip()
            key = (getpass.getpass("API key (hidden, Enter to skip): ")
                   if sys.stdin.isatty() else sys.stdin.readline()).strip()
        except (EOFError, KeyboardInterrupt):
            _error("cancelled")
            raise typer.Exit(code=1)
        if not base.startswith(("http://", "https://")):
            _error("base URL must start with http:// or https://")
            raise typer.Exit(code=2)
        from .providers import reserved_name

        name = derive_provider_name(base)
        if reserved_name(name):
            name = f"custom-{name}"
        try:
            ProviderCatalog(cfg).add(name, base, "", kind="openai")
        except ValueError as exc:
            _error(str(exc))
            raise typer.Exit(code=2)
        if key:
            _Auth().set(name, key)
        try:
            found = probe_models(base, key)
        except Exception as exc:  # noqa: BLE001
            _notice(f"{name}: saved; model list unavailable ({exc})", WARNING)
            found = []
        _notice(f"connected {name}", SUCCESS)
        if found:
            from .models import ModelCatalog as _Models

            _Models(cfg).set_models(name, found)
            _notice("models: " + ", ".join(found[:10]))
            _notice(f"try: ember chat -m {name}/{found[0]}")
        return
    spec = next((item for item in specs
                 if item.id == provider or item.name.lower() == provider.lower()),
                None)
    if spec is None:
        _error(f"unknown provider: {provider}")
        raise typer.Exit(code=2)
    if spec.custom:
        _notice("custom endpoints are managed with ember custom-model", WARNING)
        return
    if spec.id in LOCAL_PROVIDERS:
        from .models import ModelCatalog
        catalog = ModelCatalog(cfg)
        errors = catalog.refresh([spec.id], connect=True)
        if errors:
            _error(f"{spec.name}: {errors.get(spec.id, 'not reachable')}")
            raise typer.Exit(code=1)
        models = [choice.model for choice in catalog.choices(spec.id)]
        _notice(f"{spec.name} · local provider · {len(models)} models", SUCCESS)
        return
    try:
        key = (getpass.getpass(f"{spec.name} API key: ")
               if sys.stdin.isatty() else sys.stdin.readline()).strip()
    except (EOFError, KeyboardInterrupt):
        _error("cancelled")
        raise typer.Exit(code=1)
    if not key:
        _error("empty API key")
        raise typer.Exit(code=1)
    models: list[str] = []
    try:
        models = probe_models(spec.base_url, key, spec.kind,
                              extra_headers=spec.headers)
    except ValueError as exc:
        if "rejected" in str(exc).lower():
            _error(f"{spec.name}: {exc}")
            raise typer.Exit(code=1)
        _notice(f"{spec.name}: saved; model list unavailable ({exc})", WARNING)
    except Exception as exc:  # noqa: BLE001
        _notice(f"{spec.name}: saved; could not verify ({type(exc).__name__})", WARNING)
    auth.set(spec.id, key)
    if models:
        from .models import ModelCatalog as _Models

        _Models(cfg).set_models(spec.id, models)
    _notice(f"connected {spec.name}" + (f" · {len(models)} models" if models else ""),
            SUCCESS)
    if models:
        _notice(f"try: ember chat -m {spec.id}/{models[0]}")


@app.command("disconnect")
def disconnect_cmd(provider: str = typer.Argument(..., help="Provider id")) -> None:
    """Forget a stored provider API key."""
    from .auth import AuthStore

    if AuthStore().remove(provider):
        _notice(f"disconnected {provider}", SUCCESS)
    else:
        _notice(f"no stored key for {provider}", WARNING)


@app.command("sessions")
def sessions(
    prune: bool = typer.Option(False, "--prune", help="Delete old/extra sessions"),
    days: int = typer.Option(0, "--days", help="Keep sessions newer than N days"),
    keep: int = typer.Option(0, "--keep", help="Keep only the newest N sessions"),
) -> None:
    """List saved sessions, or prune them explicitly."""
    cfg = load_config()
    if prune:
        if days < 0 or keep < 0:
            _error("--days and --keep must be nonnegative")
            return
        days = days or cfg.session_retention_days
        keep = keep or cfg.session_max_count
        if not days and not keep:
            _error("prune needs --days, --keep, SESSION_RETENTION_DAYS or SESSION_MAX_COUNT")
            return
        report = Session.prune(cfg.session_dir, days=days, max_count=keep)
        _notice(f"pruned {report['removed']} session(s); {report['kept']} kept", SUCCESS)
    rows = Session.list(cfg.session_dir)
    if not rows:
        _notice("no sessions yet — start one with ember")
        return
    table = _table(
        ("session", {"style": f"bold {ACCENT}", "no_wrap": True}),
        ("msgs", {"justify": "right", "style": DIM}),
        ("updated", {"style": DIM, "no_wrap": True}),
        ("title", {"style": TEXT, "overflow": "fold"}),
        title=f"sessions · {len(rows)}",
    )
    for row in rows:
        updated = row.get("updated", "")[:16].replace("T", " ")
        table.add_row(row["id"], row["messages"], updated,
                      _one_line(row["title"], 64) or "untitled")
    console.print(table)


@app.command("memory")
def memory(
    action: str = typer.Argument("list", help="list | add | search | remove"),
    text: str = typer.Argument("", help="Fact to add or item id to remove"),
    query: str = typer.Option("", "--query", "-q", help="Search query"),
) -> None:
    """Inspect or change durable memory items."""
    cfg = load_config()
    store = Memory(cfg.memory_file)
    if action == "add":
        if not text.strip():
            _error("usage: ember memory add \"a fact to remember\"")
            return
        item_id = store.add(text.strip())
        _notice(f"remembered · {item_id}", SUCCESS)
        return
    if action == "remove":
        removed = store.remove((text or query).strip())
        _notice("removed" if removed else "no matching memory",
                SUCCESS if removed else WARNING)
        return
    if action == "search":
        items = store.search(query or text)
    else:
        items = store.list()
    if not items:
        _notice("memory is empty" if action == "list" else "no matches")
        return
    table = _table(
        ("id", {"style": f"bold {ACCENT}", "no_wrap": True}),
        ("category", {"style": DIM, "no_wrap": True}),
        ("fact", {"style": TEXT, "overflow": "fold"}),
        title="memory",
    )
    for item in items:
        table.add_row(item["id"], item["category"], item["text"])
    console.print(table)


@app.command("skills")
def skills() -> None:
    """List available skill playbooks."""
    from .skills import registry_for

    rows = registry_for(load_config()).list()
    if not rows:
        _notice("no skills found — add SKILL.md files under skills/")
        return
    table = _table(
        ("skill", {"style": f"bold {ACCENT}", "no_wrap": True}),
        ("args", {"style": DIM, "no_wrap": True}),
        ("description", {"style": TEXT, "overflow": "fold"}),
        title=f"skills · {len(rows)}",
    )
    for row in rows:
        table.add_row(row["name"], ", ".join(row.get("args") or []) or "—",
                      _one_line(row.get("description", ""), 80))
    console.print(table)


@app.command("skill")
def skill(
    action: str = typer.Option("invoke", "--action", "-a"),
    name: str = typer.Option("", "--name", "-n"),
    values: str = typer.Option("", "--values", "-v"),
) -> None:
    """Invoke/list skills. values are comma-separated key=value pairs."""
    from .skills import registry_for

    if action == "list":
        skills()
        return
    registry = registry_for(load_config())
    parsed = dict(item.split("=", 1) for item in values.split(",") if "=" in item)
    try:
        result = registry.invoke(name, parsed)
    except ValueError as exc:
        _error(str(exc))
        return
    _brand(f"skill · {name}")
    console.print(Markdown(str(result["content"])))
    if result.get("suggested_tools"):
        console.print(Text(
            "suggested tools: " + ", ".join(result["suggested_tools"]), style=DIM))


@app.command("context")
def context_cmd() -> None:
    """Show context-window usage and compaction settings."""
    from .graph import Agent

    cfg = load_config()
    agent = Agent(cfg)
    console.print(JSON(json.dumps({
        **agent.context_stats(),
        "context_window_setting": cfg.context_window,
        "reserve": cfg.context_reserve,
        "max_tool_result": cfg.context_max_tool_result,
        "auto_compact": cfg.auto_compact,
        "dump_dir": str(cfg.context_dump_dir),
        "calibration": round(agent.context.calibration, 3),
    }, indent=2, ensure_ascii=False)))


@app.command("mcp")
def mcp_cmd() -> None:
    """Show MCP server connection status and discovered tools."""
    from .mcp import MCPManager

    cfg = load_config()
    manager = MCPManager(cfg.mcp_config, cfg.workdir, cfg.max_output)
    manager.connect_all()
    rows = manager.status()
    if not rows:
        _notice(f"no MCP servers configured · {cfg.mcp_config}")
    else:
        table = _table(
            ("server", {"style": f"bold {ACCENT}", "no_wrap": True}),
            ("state", {}),
            ("tools", {"justify": "right"}),
            ("error", {"style": DIM, "overflow": "fold"}),
            title="mcp servers",
        )
        for row in rows:
            state = ("connected" if row["connected"]
                     else "enabled" if row["enabled"] else "disabled")
            color = SUCCESS if row["connected"] else WARNING if row["enabled"] else DIM
            table.add_row(row["server"], Text(state, style=color),
                          str(row["tools"]), row.get("error", ""))
        console.print(table)
    tools = sorted(manager.tools)
    if tools:
        for tool in tools:
            line = Text("  • ", style=ACCENT)
            line.append(tool, style=TEXT)
            console.print(line)
    for name, error in manager.errors.items():
        _error(f"{name}: {error}")
    manager.close()


@app.command("undo")
def undo_cmd(
    checkpoint_id: str = typer.Argument("", help="Checkpoint id; latest if omitted."),
    list_all: bool = typer.Option(False, "--list", "-l", help="List checkpoints."),
) -> None:
    """Restore files from an automatic pre-edit checkpoint."""
    from .checkpoint import CheckpointStore

    cfg = load_config()
    store = CheckpointStore(cfg.workdir)
    if list_all:
        rows = store.list()
        if not rows:
            _notice("no file checkpoints yet")
            return
        table = _table(
            ("checkpoint", {"style": f"bold {ACCENT}", "no_wrap": True}),
            ("tool", {"style": DIM}),
            ("files", {"justify": "right"}),
            ("created", {"style": DIM}),
            title="checkpoints",
        )
        for row in rows:
            table.add_row(row["id"], row["label"], str(row["files"]), row["created"])
        console.print(table)
        return
    try:
        from contextlib import nullcontext

        from .session import WorkspaceConflictError, workspace_turn

        lease = (workspace_turn(cfg.workdir, cfg.session_dir,
                                wait=cfg.workspace_lease_wait)
                 if cfg.workspace_lease else nullcontext())
        with lease:
            restored = store.restore(checkpoint_id)
        _notice(f"restored {len(restored)} file(s) from "
                f"{checkpoint_id or 'the latest checkpoint'}", SUCCESS)
    except (ValueError, WorkspaceConflictError) as exc:
        _error(str(exc))


@app.command("rewind")
def rewind_cmd(
    step: int = typer.Argument(0, help="Step to rewind to; latest snapshot if 0."),
) -> None:
    """Restore workspace and transcript to a recorded step boundary."""
    _error("rewind is unsupported from the headless CLI: step snapshots live "
           "only inside the running TUI session, so cross-process rewind is "
           "not available.")
    _notice("Use `ember undo` to restore workspace files from the latest "
            "checkpoint, or run `/rewind` inside `ember chat` to restore the "
            "workspace and transcript together.", WARNING)
    raise typer.Exit(code=2)


@app.command("goal")
def goal_cmd(
    objective: str = typer.Argument("", help="Goal text; empty shows status."),
    status: str = typer.Option("", "--status", "-s",
                               help="pause | resume | block | complete | clear"),
) -> None:
    """Set or inspect the durable goal."""
    from .config import load_config
    from .goals import GoalStore

    store = GoalStore(load_config().goals_file)
    if status:
        if status == "clear":
            store.clear()
            _notice("goal cleared", SUCCESS)
            return
        try:
            item = store.status(status)
        except ValueError as exc:
            _error(str(exc))
            return
        _notice(f"goal [{item.status}]: {item.objective}" if item else "no goal", SUCCESS)
    elif objective:
        item = store.set(objective)
        _notice(f"goal set: {item.objective}", SUCCESS)
    else:
        item = store.goal
        _notice(f"goal [{item.status}]: {item.objective}" if item else "no goal")


@app.command("worktree")
def worktree_cmd(
    action: str = typer.Argument("list", help="list | create | remove"),
    name: str = typer.Argument(""),
    force: bool = typer.Option(False, "--force", "-f"),
) -> None:
    """Manage git worktree lanes."""
    from .config import load_config
    from .worktrees import WorktreeManager, WorktreeError

    manager = WorktreeManager(load_config().workdir)
    try:
        if action == "create":
            _notice(f"worktree → {manager.create(name)}", SUCCESS)
        elif action == "remove":
            _notice(manager.remove(name, force), SUCCESS)
        else:
            rows = manager.list()
            if not rows:
                _notice("no worktrees")
                return
            table = _table(
                ("worktree", {"style": TEXT, "overflow": "fold"}),
                ("branch", {"style": ACCENT}),
                ("state", {"style": DIM}),
                title="worktrees",
            )
            for row in rows:
                table.add_row(row["path"], row["branch"], row["state"])
            console.print(table)
    except WorktreeError as exc:
        _error(str(exc))


@app.command("trajectory")
def trajectory_cmd(
    path: str = typer.Argument("", help="Output path (default: trajectory.json)"),
    raw: bool = typer.Option(False, "--raw", help="Skip redaction"),
    stats: bool = typer.Option(False, "--stats", help="Analyse the latest trace"),
) -> None:
    """Export the most recent session, or analyse its execution trace."""
    from .config import load_config
    from .session import Session
    from .trajectory import analyze, export

    cfg = load_config()
    session = Session.latest(cfg.session_dir)
    if stats:
        target = Path(path) if path else (
            cfg.session_dir / f"{session.id}.trace.jsonl" if session else None)
        if target is None or not target.exists():
            _error("no execution trace found")
            return
        console.print_json(json.dumps(analyze(target), ensure_ascii=False))
        return
    if not session:
        _error("no sessions to export")
        return
    target = Path(path) if path else cfg.workdir / "trajectory.json"
    count = export(session, target, redact=not raw)
    _notice(f"exported {count} messages → {target}", SUCCESS)


@app.command("timeout")
def timeout_cmd() -> None:
    """Show the dynamic command timeout policy and learned history."""
    from .config import load_config
    from .timeouts import TimeoutPolicy

    snap = TimeoutPolicy(load_config()).snapshot()
    table = _table(
        ("pattern", {"style": ACCENT, "overflow": "fold"}),
        ("value", {"style": DIM}),
        title=f"command timeouts · base {snap['base']}s "
              f"[{snap['min']}s–{snap['max']}s] · adaptive={snap['adaptive']}",
    )
    for rule in snap["rules"]:
        table.add_row(rule["pattern"], f"{rule['seconds']}s")
    for key, entry in snap["learned"].items():
        samples = entry.get("samples") or []
        table.add_row(key, f"peak {max(samples or [0]):.1f}s · "
                           f"{entry.get('timeouts', 0)} timeouts")
    console.print(table)


@app.command("custom-model")
def custom_model_cmd(
    action: str = typer.Argument("list", help="add | list | remove | fetch"),
    name: str = typer.Argument(""),
    base_url: str = typer.Argument(""),
    key_env: str = typer.Argument(""),
    kind: str = typer.Option("openai", "--api", help="openai | anthropic"),
) -> None:
    """Manage custom OpenAI/Anthropic-compatible model endpoints."""
    from .providers import ProviderCatalog

    catalog = ProviderCatalog(load_config())
    if action == "add":
        if not name or not base_url:
            _error("usage: custom-model add <name> <base_url> [key_env] --api openai|anthropic")
            return
        try:
            endpoint = catalog.add(name, base_url, key_env, kind=kind)
        except ValueError as exc:
            _error(str(exc))
            return
        _notice(f"endpoint {endpoint.name} ({endpoint.kind}) saved", SUCCESS)
    elif action == "remove":
        _notice("endpoint removed" if catalog.remove(name) else "no such endpoint", SUCCESS)
    elif action == "fetch":
        found, error = catalog.fetch(name, force=True)
        if error:
            _error(error[:200])
        else:
            _notice(f"{name}: {len(found)} usable models", SUCCESS)
            for model in found:
                console.print(Text(f"  • {model}", style=TEXT))
    else:
        rows = catalog.rows()
        if not rows:
            _notice("no custom endpoints configured")
            return
        table = _table(
            ("name", {"style": ACCENT}),
            ("base url", {"style": TEXT, "overflow": "fold"}),
            ("api", {"style": DIM}),
            ("key", {"style": DIM}),
            ("models", {"style": DIM, "overflow": "fold"}),
            title="custom model endpoints",
        )
        for row in rows:
            table.add_row(*row)
        console.print(table)


@app.command("stats")
def stats_cmd(
    days: int = typer.Option(7, "--days", "-d"),
    json_output: bool = typer.Option(False, "--json"),
    archive_dir: Path | None = typer.Option(None, "--archive-dir"),
    archive_before: int | None = typer.Option(None, "--archive-before-days", min=0),
) -> None:
    """Aggregate usage, or move closed ledger segments to an archive."""
    from .usage_ledger import archive_segments, summarize

    cfg = load_config()
    if archive_before is not None:
        if archive_dir is None and os.getenv("EMBER_USAGE_ARCHIVE_DIR"):
            archive_dir = Path(os.environ["EMBER_USAGE_ARCHIVE_DIR"])
        if archive_dir is None:
            raise typer.BadParameter("Set --archive-dir or EMBER_USAGE_ARCHIVE_DIR")
        archived = archive_segments(cfg, archive_dir, archive_before)
        if not json_output:
            _notice(f"archived {archived} ledger segment(s) to {archive_dir}")
    report = summarize(cfg, days, archive_dir)
    if json_output:
        console.print_json(json.dumps(report, ensure_ascii=False))
        return
    totals = report["totals"]
    table = _table(
        ("metric", {"style": ACCENT, "no_wrap": True}),
        ("value", {"style": TEXT}),
        title=f"usage · last {days} days",
    )
    for key, value in totals.items():
        if "cost" in key and key != "unknown_cost_turns":
            formatted = f"${value:.6f}"
        else:
            formatted = str(int(value))
        table.add_row(key, formatted)
    console.print(table)
    models = report["models"]
    if models:
        model_table = _table(
            ("model", {"style": TEXT, "overflow": "fold"}),
            ("turns", {"justify": "right"}),
            ("tokens", {"justify": "right"}),
            ("cost", {"style": DIM}),
            title="usage by model",
        )
        for model, row in sorted(models.items()):
            model_table.add_row(
                model, str(int(row["turns"])),
                str(int(row["prompt_tokens"] + row["completion_tokens"])),
                ("partial " if row["unknown_cost_turns"] else "") + f"${row['cost']:.6f}",
            )
        console.print(model_table)
    variance = report.get("variance") or {}
    models_variance = variance.get("models") or {}
    if models_variance:
        table = _table(("model", {"style": TEXT, "overflow": "fold"}),
                       ("metric", {}), ("mean", {"justify": "right"}),
                       ("stdev", {"justify": "right"}),
                       ("cv", {"justify": "right"}),
                       title="model variance")
        for model, fields in models_variance.items():
            for field in ("prompt_tokens", "completion_tokens", "cost"):
                row = fields.get(field) or {}
                if not row.get("n"):
                    continue
                table.add_row(model, field, f"{row['mean']:.4f}",
                              f"{row['stdev']:.4f}", f"{row['cv']:.2f}")
        console.print(table)
    for alert in (variance.get("alerts") or [])[:5]:
        _notice(f"variance alert: {alert['model']} {alert['field']}="
                f"{alert['value']} ({alert['sigma']}σ)", WARNING)


@app.command("export-session")
def export_session_cmd(
    session_id: str = typer.Argument("", help="Session id; latest if omitted."),
    format: str = typer.Option("json", "--format", "-f",
                               help="json | jsonl | md | html"),
    output: str = typer.Option("", "--output", "-o",
                               help="Target file; defaults to the workspace."),
    redact: bool = typer.Option(True, "--redact/--raw"),
) -> None:
    """Export a session as JSON, JSONL, Markdown or standalone HTML."""
    from .exporters import EXPORTERS

    cfg = load_config()
    try:
        session = (Session.load(cfg.session_dir, session_id) if session_id
                   else Session.latest(cfg.session_dir))
    except ValueError as exc:
        _error(str(exc))
        return
    if session is None:
        _error("no session to export")
        return
    fmt = format.lower()
    if fmt not in EXPORTERS:
        _error("format must be json, jsonl, md or html")
        raise typer.Exit(code=2)
    target = (Path(output).expanduser() if output
              else cfg.workdir / f"session_{session.id}.{fmt}")
    if not target.is_absolute():
        target = cfg.workdir / target
    count = EXPORTERS[fmt](session, target, redact)
    _notice(f"exported {count} entries → {target}", SUCCESS)


@app.command("doctor")
def doctor(offline: bool = typer.Option(False, "--offline",
                                        help="Check locally without a provider request.")) -> None:
    """Check the environment and provider connectivity."""
    import sys

    from .llm import LLM
    from .tools.intelligence import register_all
    from .tools.registry import all_tools

    register_all()
    cfg = load_config()
    from .models import ModelCatalog

    configured_error = ""
    llm = None
    if not offline:
        try:
            cfg = ModelCatalog(cfg).configured()
        except ValueError as exc:
            configured_error = str(exc)
        if not configured_error:
            llm = LLM(cfg)

    table = Table(
        box=box.ROUNDED,
        show_header=False,
        pad_edge=True,
        padding=(0, 1),
        border_style=DIM,
        title="✻ Ember · doctor",
        title_justify="left",
        title_style=f"bold {ACCENT}",
    )
    table.add_column("check", style=DIM, no_wrap=True)
    table.add_column("status", style=TEXT, overflow="fold")

    table.add_row("python", f"{platform.python_version()} · {sys.platform}")
    table.add_row("workspace", str(cfg.workdir))
    table.add_row("provider", f"{cfg.model.partition('/')[0]} · {cfg.model}")
    if offline:
        table.add_row("api key", Text("not checked", style=DIM))
        table.add_row("connectivity", Text("not checked (--offline)", style=DIM))
    elif configured_error:
        table.add_row("api key", Text("not checked", style=DIM))
        table.add_row("connectivity", Text(
            f"blocked · {_one_line(configured_error, 120)}", style=WARNING))
    else:
        table.add_row("api key", Text("set" if llm.api_key else "missing",
                                      style=SUCCESS if llm.api_key else ERROR))
        started = time.monotonic()
        try:
            response = llm.ask(
                [{"role": "user", "content": "Reply with exactly: OK"}], [])
            elapsed = int((time.monotonic() - started) * 1000)
            table.add_row("connectivity", Text(
                f"connected · {response.content.strip()[:40]} · {elapsed} ms",
                style=SUCCESS))
        except Exception as exc:  # noqa: BLE001
            elapsed = int((time.monotonic() - started) * 1000)
            table.add_row("connectivity", Text(
                f"failed · {type(exc).__name__}: {_one_line(exc, 90)} · {elapsed} ms",
                style=ERROR))
        finally:
            llm.close()
    table.add_row("tools", Text(str(len(all_tools())), style=TEXT))
    from .sandbox import describe as describe_sandbox
    table.add_row("sandbox", Text(describe_sandbox(required_workdir=(
        cfg.workdir if cfg.sandbox == "required" else None)), style=TEXT))
    console.print(table)
    if configured_error:
        _notice(configured_error, WARNING)
    elif llm is not None and not llm.api_key:
        _notice("add LLM_API_KEY (or NIM_API_KEY) to .env to use the agent", WARNING)
