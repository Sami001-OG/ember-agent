"""Cross-harness slash commands merged from OpenCode/OpenClaw/Hermes references."""


from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import getpass
import re
from pathlib import Path

from .. import __version__
from ..custom_commands import load_custom_commands
from ..exporters import export_html, export_json, export_jsonl, export_markdown
from ..session import Session
from ..tasks import TaskCapacityError
from .theme import DIM, SUCCESS, WARNING, _one_line


EXTRA_HELP = [
    ("/effort [auto|adaptive|level|usage|stats]", "Choose reasoning effort or compare token use"),
    ("/format [path]", "Run the project formatter on a file"),
    ("/mini", "Toggle compact mini mode (Ctrl+M)"),
    ("/search [text]", "Find text in the transcript (Ctrl+F cycles)"),
    ("/theme [dark|light|auto]", "Switch interface theme"),
    ("/stats [days]", "Aggregate usage and cost from the ledger"),
    ("/harness", "Show registered agent runtimes"),
    ("/models [refresh]", "List usable models from current and custom providers"),
    ("/custom-model", "Add/list/remove/fetch OpenAI or Anthropic endpoints"),
    ("/connect [provider]", "Connect a provider API key (validated, stored 0600)"),
    ("/disconnect <provider>", "Forget a stored provider key"),
    ("/redo", "Re-apply the state restored by /undo"),
    ("/name [title]", "Rename the current session (alias /title)"),
    ("/fork [title]", "Fork the current conversation"),
    ("/history", "Show recent messages"),
    ("/retry", "Resend the last user prompt"),
    ("/commands", "Show the full command catalog"),
    ("/whoami", "Show user and workspace identity"),
    ("/version", "Show harness version"),
    ("/timeout", "Show command timeout policy and learned history"),
    ("/session", "Alias for /sessions"),
    ("/title [name]", "Rename the current session"),
    ("/save [json|jsonl|md|html] [file] [redact]", "Export the session"),
    ("/think [show|hide|on|off]", "Thinking visibility (effort: /effort)"),
    ("/verbose [on|off|full]", "Tool-display verbosity"),
    ("/trace [on|off]", "Toggle debug trace"),
    ("/fast [on|off|status]", "Toggle fast mode"),
    ("/elevated [on|off]", "Alias for /yolo toggle"),
    ("/yolo", "Toggle auto-approval mode"),
    ("/approvals [list|revoke|manual|smart|off]", "Inspect grants / set approval mode"),
    ("/busy [queue|steer|interrupt]", "Behavior for prompts sent while busy"),
    ("/focus [on|off]", "Hide tool/thought detail for the turn"),
    ("/statusbar [on|off]", "Toggle the running indicator and waiting notices"),
    ("/footer [on|off]", "Toggle the model and usage footer"),
    ("/timestamps [on|off]", "Toggle message timestamps"),
    ("/subgoal [text|remove N|clear]", "Add criteria to the active goal"),
    ("/heartbeat every <time> <prompt>", "Recurring prompt for this session"),
    ("/loop [time] <prompt>", "Recurring loop; /loop status|stop"),
    ("/cron [add <time> <prompt>|remove <id>|list]", "Durable recurring prompts"),
    ("/learn [source]", "Learn a reusable skill in the background"),
    ("/review [instructions]", "Background reviewer subagent"),
    ("/refine [focus]", "Background self-improvement review"),
    ("/moa <prompt>", "Mixture-of-agents prompt"),
    ("/agents", "Show active agents and tasks"),
    ("/subagents", "Alias for /agents"),
    ("/activity [agents|shell|tasks|logs]", "Open the activity panel tab"),
    ("/logs", "Open the diagnostics log viewer"),
    ("/btw <question>", "Side question without changing the transcript"),
    ("/steer <text>", "Inject guidance into the active turn"),
    ("/followup <text>", "Queue a follow-up prompt"),
    ("/config", "Show current configuration"),
    ("/debug", "Runtime snapshot and context stats"),
    ("/plugins", "Hooks and MCP tools"),
    ("/toolsets", "Enabled toolsets"),
    ("/reload-skills", "Re-scan skills"),
    ("/reload-mcp", "Reconnect MCP servers"),
    ("/reload", "Reload skills and MCP"),
    ("/init [notes]", "Generate AGENTS.md in the background"),
    ("/insights", "Usage summary"),
    ("/quit", "Exit (alias /exit)"),
]


def _seconds(text: str) -> int:
    match = re.fullmatch(r"(\d+)\s*(s|m|h|d)?", text.strip().lower())
    if not match:
        return 0
    factor = {"s": 1, "m": 60, "h": 3600, "d": 86400}.get(match.group(2) or "s", 1)
    return max(1, int(match.group(1)) * factor)


# --------------------------------------------------------------------------- #
# Session and history
# --------------------------------------------------------------------------- #
def cmd_name(app, value):
    if app._busy:
        app._notice("wait for the current turn to finish", WARNING)
        return
    if not value:
        app._notice(f"session title: {app.session.display_title}", DIM)
        return
    app.session.rename(value)
    app._notice(f"title → {value}", SUCCESS)
    app._refresh()


def cmd_fork(app, value):
    if app._busy:
        app._notice("wait for the current turn to finish", WARNING)
        return
    source = app.session
    new = Session.new(app.config.session_dir, value)
    new.messages = list(source.messages)
    new.set_ui_turns(source.ui_turns())
    if not value:
        new.title = f"Fork of {source.display_title.split(' · ', 1)[0][:48]} · {new.id[-6:]}"
    new.save()
    app.sessions.append(new)
    app.session_index = len(app.sessions) - 1
    app._activate_session(new)
    app._notice(f"forked → {new.id}", SUCCESS)


def cmd_history(app, value):
    rows = []
    for index, message in enumerate(app.session.messages[-30:]):
        role = str(message.get("role", "?"))
        content = _one_line(message.get("content") or "", 90)
        rows.append((str(index + 1), role, content))
    app._add_table(["#", "role", "message"], rows, "history")


def cmd_retry(app, value):
    if app._busy:
        app._notice("wait for the current turn to finish", WARNING)
        return
    goals = [str(m.get("content") or "") for m in app.session.messages
             if m.get("role") == "user" and m.get("ui_turn")]
    if not goals:
        goals = [str(m.get("content") or "") for m in app.session.messages
                 if m.get("role") == "user"
                 and not str(m.get("content") or "").startswith(
                     ("CONVERSATION SUMMARY:", "[steer]", "VERIFICATION",
                      "ACCEPTANCE CHECK", "STEP BUDGET"))]
    if not goals:
        app._error("no previous user prompt to retry")
        return
    app._submit(goals[-1])


def cmd_commands(app, value):
    from .commands import COMMAND_REGISTRY
    registry = getattr(app, "commands", COMMAND_REGISTRY)
    app._add_table(["command", "description"], registry.help_rows(), "commands")


def cmd_whoami(app, value):
    app._add_table(["field", "value"], [
        ("user", getpass.getuser()),
        ("workspace", str(app.config.workdir)),
        ("mode", app.config.autonomy_mode),
        ("model", app.config.model),
        ("session", app.session.id),
    ], "identity")


def cmd_version(app, value):
    app._notice(f"Ember {__version__} · same model. fewer tokens. more finished work.",
                SUCCESS)


def cmd_quit(app, value):
    app.exit()


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def cmd_save(app, value):
    parts = value.split()
    fmt = parts[0].lower() if parts else "md"
    aliases = {"markdown": "md", "snapshot": "json"}
    fmt = aliases.get(fmt, fmt)
    if fmt not in {"json", "jsonl", "md", "html"}:
        app._error("usage: /save <json|jsonl|md|html> [filename] [redact]")
        return
    do_redact = "raw" not in parts[1:]
    name = next((p for p in parts[1:] if p not in {"redact", "raw"}), None)
    target = Path(name) if name else app.config.workdir / f"session_{app.session.id}.{fmt}"
    if not target.is_absolute():
        target = app.config.workdir / target
    exporter = {"json": export_json, "jsonl": export_jsonl, "md": export_markdown,
                "html": export_html}[fmt]
    count = exporter(app.session, target, do_redact)
    app._notice(f"saved {count} entries → {target}", SUCCESS)


# --------------------------------------------------------------------------- #
# Control directives
# --------------------------------------------------------------------------- #
def cmd_think(app, value):
    """Thinking visibility only; reasoning effort lives under /effort."""
    level = str(value or "").strip().lower()
    if level in {"hide", "off"}:
        app._show_thinking = False
    elif level in {"show", "on"}:
        app._show_thinking = True
    elif level:
        app._error("usage: /think [show|hide|on|off]; "
                   "use /effort for reasoning effort")
        return
    for row in app.query(".thought-row"):
        row.display = app._show_thinking
    shown = getattr(app, "_show_thinking", True)
    app._notice(f"thinking {'shown' if shown else 'hidden'}", SUCCESS)


def _effort_usage(app):
    """Compare complete provider counts; never average in a missing measurement."""
    groups = {}
    for receipt in app.session.ui_turns()[-24:]:
        mode, model = receipt.get("effort_mode"), receipt.get("model")
        if not (isinstance(mode, str) and mode and isinstance(model, str) and model):
            continue
        groups.setdefault((model, mode), []).append(receipt.get("reasoning_tokens"))
    if not groups:
        app._notice("No effort records yet. Run a turn, then use /effort usage.", DIM)
        return
    rows = []
    for (model, mode), counts in sorted(groups.items()):
        known = [n for n in counts if type(n) is int and 0 <= n <= 2**63 - 1]
        rows.append((model, mode, f"{len(known)}/{len(counts)}",
                     f"{sum(known):,}" if known else "—",
                     f"{sum(known) / len(known):,.1f}" if known else "—"))
    app._add_table(["model", "mode", "reported", "tokens", "avg/turn"], rows,
                   "reasoning tokens · recent turns")
    app._notice("Compare similar tasks. — means unreported. Use /effort to choose "
                "adaptive or a lower level where supported.", DIM)


def cmd_effort(app, value):
    level = str(value or "").strip().lower()
    if not level:
        app._show_effort()
        return
    if level == "usage":
        _effort_usage(app)
        return
    if level in {"stats", "calibration"}:
        try:
            from ..calibration import report as calibration_report
            rows = calibration_report(app.config).get("rows") or []
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            rows = []
        if rows:
            app._add_table(
                ["class", "effort", "runs", "success", "tokens", "cost"],
                [(row["class"], row["effort"], row["runs"],
                  f"{row['success_rate']:.0%}", row["mean_tokens"],
                  f"${row['mean_cost']:.6f}") for row in rows],
                "effort calibration")
        else:
            app._notice("no effort calibration data yet", DIM)
        return
    from ..efforts import levels_for
    from ..llm import effort_support

    provider, _, model_name = str(app.config.model).partition("/")
    supported = effort_support(
        provider, model_name, levels_for(app.config, provider, model_name))
    # Adaptive classification needs levels to pick from, so it is only
    # offered when the model advertises any; provider auto always works.
    choices = ["auto"] + (["adaptive"] if supported else []) + sorted(supported)
    offered = level == "auto" or (level == "adaptive" and supported) \
        or level in supported
    if not offered:
        app._error(f"effort '{level}' unsupported by {provider}/{model_name}; "
                   "use " + " | ".join(choices))
        return
    app._apply_effort(level)

def cmd_verbose(app, value):
    level = value.lower() or "status"
    if level in {"on", "off", "full"}:
        app.verbosity = level
        app._verbose_output = level == "full"
        app._notice(f"verbosity → {level}", SUCCESS)
    else:
        app._notice(f"verbosity is {getattr(app, 'verbosity', 'medium')}", DIM)


def cmd_trace(app, value):
    level = value.lower() or "status"
    if level in {"on", "off"}:
        app.trace = level == "on"
        app._notice(f"trace {'on' if app.trace else 'off'}", SUCCESS)
    else:
        app._notice(f"trace is {'on' if getattr(app, 'trace', False) else 'off'}", DIM)


def cmd_fast(app, value):
    level = value.lower() or "status"
    if level in {"on", "off"}:
        was_fast = getattr(app, "fast", False)
        if level == "on" and not was_fast:
            app._base_max_tokens = app.config.max_tokens
            budget = app.config.max_tokens
            app.config.max_tokens = min(2048, budget) if budget is not None else 2048
        elif level == "off" and was_fast and hasattr(app, "_base_max_tokens"):
            app.config.max_tokens = app._base_max_tokens
        app.fast = level == "on"
        app._notice(f"fast mode {'on' if app.fast else 'off'}", SUCCESS)
    else:
        app._notice(f"fast mode is {'on' if getattr(app, 'fast', False) else 'off'}", DIM)


def cmd_elevated(app, value):
    mode = "auto" if value.lower() in {"on", "full"} else (
        "hybrid" if value.lower() == "off" else
        "approval" if app.config.autonomy_mode == "auto" else "auto")
    app.config.autonomy_mode = mode
    if app.policy.config is not app.config:
        app.policy.config.autonomy_mode = mode
    app._notice(f"elevated → {mode}", SUCCESS)
    app._refresh()


def cmd_yolo(app, value):
    cmd_elevated(app, "")


def cmd_approvals(app, value):
    parts = value.strip().split(None, 1)
    action = parts[0].lower() if parts else ""
    gate = getattr(app.agent, "policy", None)
    if action in {"list", "ls", ""} and not (action == "" and value.strip()):
        rows = [(row["source"], row["action"], row["resource"][:60], row["effect"])
                for row in gate.list_rules()] if gate else []
        app._add_table(["source", "action", "resource", "effect"], rows, "approvals")
        if not rows:
            app._notice("no approval rules or grants")
        return
    if action in {"revoke", "rm"} and len(parts) > 1:
        count = gate.revoke(parts[1].strip()) if gate else 0
        app._notice(f"revoked {count} grant(s)" if count else "no matching grant",
                    SUCCESS if count else DIM)
        return
    if action in {"manual", "smart", "off"}:
        app.config.danger_patterns = action != "off"
        app._notice(f"dangerous-command approval → {action}", SUCCESS)
        return
    app._notice("approvals: list | revoke <selector> | manual | smart | off", DIM)


def cmd_busy(app, value):
    level = value.lower()
    if level in {"queue", "steer", "interrupt"}:
        app.busy_mode = level
        app._notice(f"busy behavior → {level}", SUCCESS)
    else:
        app._notice(f"busy behavior is {getattr(app, 'busy_mode', 'queue')}", DIM)


def cmd_focus(app, value):
    enabled = (value.lower() != "off" if value
               else not getattr(app, "_focus_mode", False))
    app._focus_mode = enabled
    for widget in list(app.query(".tool")) + list(app.query(".thought-row")):
        widget.display = not enabled
    app._notice(f"focus view {'on' if enabled else 'off'}", SUCCESS)


def cmd_statusbar(app, value):
    app._show_wait_status = value.lower() != "off" if value else not app._show_wait_status
    app._update_run_indicator()
    app._update_wait()


def cmd_footer(app, value):
    visible = value.lower() != "off" if value else app.has_class("hide-footer")
    app.set_class(not visible, "hide-footer")


def cmd_timestamps(app, value):
    app.timestamps = value.lower() != "off" if value else not getattr(app, "timestamps", False)
    app._notice(f"timestamps {'on' if app.timestamps else 'off'}", SUCCESS)


# --------------------------------------------------------------------------- #
# Goals and tasks
# --------------------------------------------------------------------------- #
def cmd_subgoal(app, value):
    store = app.agent.goals
    if not value or value == "list":
        goal = store.goal
        rows = [(str(i + 1), text) for i, text in enumerate(
            (goal.subgoals if goal else None) or [])]
        app._add_table(["#", "criterion"], rows, "subgoals")
        return
    if value.startswith("remove "):
        try:
            index = int(value.split(None, 1)[1]) - 1
        except ValueError:
            app._error("usage: /subgoal remove <N>")
            return
        store.remove_subgoal(index)
        app._notice("subgoal removed", SUCCESS)
    elif value == "clear":
        store.clear_subgoals()
        app._notice("subgoals cleared", SUCCESS)
    else:
        store.add_subgoal(value)
        app._notice("subgoal added", SUCCESS)


def cmd_loop(app, value):
    manager = app.agent.tasks
    if manager is None:
        app._error("background tasks are disabled")
        return
    parts = value.split(None, 1)
    if not parts or parts[0] in {"status", "list"}:
        rows = [(item["id"], str(item["every"]), _one_line(item["prompt"], 70))
                for item in manager.scheduled()]
        app._add_table(["id", "every (s)", "prompt"], rows, "loops")
        return
    if parts[0] == "stop":
        if len(parts) > 1 and manager.cancel_schedule(parts[1]):
            app._notice("loop stopped", SUCCESS)
        else:
            for item in list(manager.scheduled()):
                manager.cancel_schedule(item["id"])
            app._notice("all loops stopped", SUCCESS)
        return
    seconds = _seconds(parts[0]) if parts[0] not in {"every"} else 0
    prompt = parts[1] if seconds and len(parts) > 1 else value
    if not prompt:
        app._error("usage: /loop [interval] <prompt>")
        return
    task_id = manager.schedule_in(prompt, seconds or 60, every=seconds or 60)
    app._notice(f"loop {task_id} scheduled every {seconds or 60}s", SUCCESS)


def cmd_heartbeat(app, value):
    parts = value.split()
    if len(parts) >= 3 and parts[0] == "every":
        seconds = _seconds(parts[1])
        prompt = " ".join(parts[2:])
        if seconds and app.agent.tasks:
            task_id = app.agent.tasks.schedule_in(prompt, seconds, every=seconds)
            app._notice(f"heartbeat {task_id} every {seconds}s", SUCCESS)
            return
    app._error("usage: /heartbeat every <interval> <prompt>")


def cmd_cron(app, value):
    import shlex

    store = app.agent.cron
    try:
        parts = shlex.split(value)
    except ValueError:
        parts = value.split()
    action = parts[0].lower() if parts else "list"
    if action in {"list", "status"}:
        rows = [(job["id"],
                 str((job.get("schedule") or {}).get("type", "interval")),
                 str(job.get("last_status") or "—"),
                 _one_line(job["prompt"], 60)) for job in store.list()]
        app._add_table(["id", "type", "last", "prompt"], rows, "cron")
        if not rows:
            app._notice("no cron jobs")
        return
    if action in {"remove", "rm"} and len(parts) > 1:
        app._notice("cron job removed" if store.remove(parts[1]) else "no such job",
                    SUCCESS)
        return
    if action in {"pause", "resume"} and len(parts) > 1:
        job = store.get(parts[1])
        if not job:
            app._error("no such job")
            return
        if not store.set_enabled(job["id"], action == "resume"):
            app._error("no such job")
            return
        if app.agent.tasks:
            app.agent.tasks.cancel_schedule(f"job:{job['id']}")
            if action == "resume":
                delta = store.next_delay(job)
                if delta:
                    app.agent.tasks.schedule_job(job["id"], job["prompt"], delta)
        app._notice(f"job {job['id']} {action}d", SUCCESS)
        return
    if action == "tz" and len(parts) > 2:
        if not store.set_timezone(parts[1], parts[2]):
            app._error("no such job")
            return
        if app.agent.tasks:
            app.agent.tasks.cancel_schedule(f"job:{parts[1]}")
            updated = store.get(parts[1])
            if updated and updated.get("enabled"):
                delta = store.next_delay(updated)
                if delta:
                    app.agent.tasks.schedule_job(updated["id"], updated["prompt"], delta)
        app._notice(f"job {parts[1]} timezone → {parts[2]}", SUCCESS)
        return
    if action == "run" and len(parts) > 1:
        job = store.get(parts[1])
        if not job or not app.agent.tasks:
            app._error("no such job")
            return
        from ..cron import CronBusy
        try:
            claimed = store.claim_manual(job["id"])
        except CronBusy as exc:
            app._error(str(exc))
            return
        if claimed is None:
            app._error("job is disabled")
            return
        owners = (store.owner, f"{store.owner}:manual")
        try:
            app.agent.tasks.submit(
                claimed[0]["prompt"],
                on_done=lambda status, error, _id=job["id"], _s=store, _owners=owners:
                _s.finish(_id, status, error, owners=_owners))
        except TaskCapacityError as exc:
            store.release(job["id"], owners=owners)
            app._error(str(exc))
            return
        app._notice(f"job {parts[1]} accepted", SUCCESS)
        return
    if action in {"add", "create"} and len(parts) > 2:
        spec, prompt = parts[1], " ".join(parts[2:])
        once = spec.lower() in {"once", "one-shot"}
        cron_expr = spec if len(spec.split()) == 5 else ""
        seconds = 0 if cron_expr or once else _seconds(spec)
        if not cron_expr and not seconds:
            app._error("usage: /cron add '<interval|5-field cron>' <prompt>")
            return
        job = store.add(prompt, seconds=seconds, cron=cron_expr, once=once)
        delta = store.next_delay(job)
        if delta and app.agent.tasks:
            app.agent.tasks.schedule_job(job["id"], job["prompt"], delta)
        app._notice(f"cron {job['id']} · {cron_expr or f'{seconds}s'}", SUCCESS)
        return
    app._error("usage: /cron [add|list|remove|pause|resume|run]")


def _background_goal(app, prompt: str, label: str) -> None:
    if app.agent.tasks is None:
        app._error("background tasks are disabled")
        return
    try:
        task_id = app.agent.tasks.submit(prompt)
    except TaskCapacityError as exc:
        app._error(str(exc))
        return
    app._notice(f"{label} task {task_id} accepted", SUCCESS)


def cmd_learn(app, value):
    _background_goal(app, f"Learn a reusable skill from: {value or 'the current conversation'}. "
                     "Write a SKILL.md under skills/ when appropriate.", "learn")


def cmd_review(app, value):
    _background_goal(app, f"Independently review the recent work. {value} "
                     "Report findings with file references.", "review")


def cmd_refine(app, value):
    _background_goal(app, f"Review the conversation for reusable memories and skills. {value}",
                     "refine")


def cmd_moa(app, value):
    if not value:
        app._error("usage: /moa <prompt>")
        return
    models = [app.config.model] + list(app.config.fallback_models)
    _background_goal(app, f"Run this prompt through these models in sequence: "
                     f"{', '.join(models)}. Prompt: {value}", "moa")


def cmd_agents(app, value):
    app.action_agent_picker()


def cmd_activity(app, value):
    tab = (value or "agents").strip().lower()
    if tab not in {"agents", "shell", "tasks", "logs"}:
        app._error("usage: /activity [agents|shell|tasks|logs]")
        return
    app.action_activity_tab(tab)


def cmd_logs(app, value):
    from ..diagnostics import current_log_path, log_path_for

    path = current_log_path() or log_path_for(app.config)
    app.action_activity_tab("logs")
    app._notice(f"diagnostics log: {path}", DIM)


def cmd_jobs(app, value):
    stats = app.agent.worker_pool.snapshot()
    if app.agent.tasks is not None:
        stats.update({f"task_{key}": value for key, value
                      in app.agent.tasks.snapshot().items()})
    app._add_table(["field", "value"],
                   [(key.replace("_", " "), str(value)) for key, value in stats.items()
                    if key != "recent"], "agents")


def cmd_btw(app, value):
    if not value:
        app._error("usage: /btw <question>")
        return
    import threading

    def ask() -> None:
        try:
            messages = [{"role": "system", "content": "Answer briefly from the conversation."}]
            messages.extend(dict(m) for m in app.session.messages[-20:])
            messages.append({"role": "user", "content": value})
            response = app.agent.llm.ask(messages, [], None)
            app.call_from_thread(app._notice, f"btw: {response.content.strip()[:600]}", SUCCESS)
        except Exception as exc:  # noqa: BLE001
            app.call_from_thread(app._error, f"btw failed: {type(exc).__name__}: {exc}")

    threading.Thread(target=ask, daemon=True).start()
    app._notice("btw running in the background…", DIM)


def cmd_steer(app, value):
    if not value:
        app._error("usage: /steer <text>")
        return
    app._steer_inbox.append(value)
    app._notice("steering note queued for the next model step", SUCCESS)


def cmd_followup(app, value):
    if not value:
        app._error("usage: /followup <text>")
        return
    app._queue.append(value)
    app._notice(f"follow-up queued ({len(app._queue)})", SUCCESS)


# --------------------------------------------------------------------------- #
# Config and reload
# --------------------------------------------------------------------------- #
def cmd_format(app, value):
    from ..formatter import format_file

    path = value.strip()
    if not path:
        app._error("usage: /format <path>")
        return
    report = format_file(path, app.config)
    if report.get("enabled") is False:
        app._notice("formatter disabled", DIM)
    elif report.get("skipped"):
        app._notice(f"format skipped: {report['skipped']}", DIM)
    elif report.get("formatter"):
        ok = bool(report.get("ok"))
        change = "changed" if report.get("changed") else "unchanged"
        app._notice(f"{report['formatter']} · {change}", SUCCESS if ok else WARNING)
    else:
        app._notice("no formatter available", DIM)


def cmd_mini(app, value):
    app.action_toggle_mini()


def cmd_search(app, value):
    if value:
        app._run_search(value)
    else:
        app.action_search()


def cmd_theme(app, value):
    mode = value.lower() if value else "auto"
    if mode not in {"dark", "light", "auto"}:
        app._error("theme must be dark, light or auto")
        return
    app._theme_mode = mode
    app.theme = app._resolve_theme()
    app._refresh()
    app._notice(f"theme → {mode} ({app.theme})", SUCCESS)


def cmd_stats(app, value):
    from ..usage_ledger import summarize

    try:
        days = int(value) if value else 7
    except ValueError:
        days = 7
    report = summarize(app.config, days)
    rows = [(key, f"{val:.2f}" if isinstance(val, float) else str(int(val)))
            for key, val in report["totals"].items()]
    app._add_table(["metric", "value"], rows, f"usage · {days} days")


def cmd_harness(app, value):
    from ..runtime import HARNESSES

    rows = [(item["id"], item["description"]) for item in HARNESSES.list()]
    rows.append((app.agent.runtime.id, "active snapshot"))
    app._add_table(["runtime", "description"], rows, "harnesses")


def cmd_config(app, value):
    cfg = app.config
    waits = cfg.model_timeouts()
    total = f"{waits['request']:g}s" if waits["request"] else "off"
    app._add_table(["field", "value"], [
        ("model", cfg.model), ("mode", cfg.autonomy_mode),
        ("reasoning effort", cfg.effort_mode),
        ("toolsets", ", ".join(sorted(cfg.toolsets))),
        ("catalog", cfg.tool_catalog_mode),
        ("max steps", str(cfg.max_steps) if cfg.max_steps else "unlimited"),
        ("turn timeout", f"{cfg.task_timeout}s" if cfg.task_timeout > 0 else "off"),
        ("provider waits", f"connect {waits['connect']:g}s · "
         f"headers {waits['header']:g}s · read {waits['read']:g}s · total {total}"),
        ("shell timeout", str(cfg.shell_timeout)),
        ("workdir", str(cfg.workdir)),
    ], "configuration")


def cmd_debug(app, value):
    snap = app.agent.runtime.as_dict()
    stats = app.agent.context_stats()
    app._add_table(["field", "value"],
                   [(key, str(val)) for key, val in snap.items()] +
                   [("context used", str(stats.get("used"))),
                    ("context anchor", str(bool(app.agent.context.anchor)))], "debug")


def cmd_plugins(app, value):
    mcp = sorted(app.agent.mcp.tools)
    app._add_table(["field", "value"], [
        ("hooks", ", ".join(app.agent.hooks.loaded) or "none"),
        ("pre hooks", str(sum(len(items) for name, items
                               in app.agent.hooks.handlers.items()
                               if name.startswith("pre_")))),
        ("post hooks", str(sum(len(items) for name, items
                                in app.agent.hooks.handlers.items()
                                if name.startswith("post_")))),
        ("mcp tools", str(len(mcp))),
    ], "plugins")
    if mcp:
        app._notice(", ".join(mcp[:12]), DIM)


def cmd_toolsets(app, value):
    from ..tools.registry import all_tools
    enabled = app.config.toolsets
    rows = [(name, str(sum(1 for tool in all_tools()
                           if tool.toolset == name
                           and (name in enabled or "all" in enabled))))
            for name in sorted({tool.toolset for tool in all_tools()})]
    app._add_table(["toolset", "enabled tools"], rows, "toolsets")


def cmd_reload_skills(app, value):
    from ..skills import registry_for

    app.agent.skills = registry_for(app.config)
    app._notice("skills reloaded", SUCCESS)


def cmd_reload_mcp(app, value):
    if app._busy:
        app._notice("wait for the current turn to finish", WARNING)
        return
    app.agent.mcp.reconnect_all()
    app._notice(f"MCP reconnected · {len(app.agent.mcp.tools)} tools", SUCCESS)


def cmd_reload(app, value):
    cmd_reload_skills(app, "")
    cmd_reload_mcp(app, "")
    from .commands import COMMAND_REGISTRY

    app.custom_commands = load_custom_commands(app.config)
    app.commands = COMMAND_REGISTRY.with_custom(app.custom_commands)
    app._notice("config surfaces reloaded", SUCCESS)


def cmd_init(app, value):
    _background_goal(app, f"Inspect the repository and create or update AGENTS.md "
                     f"with concise project instructions. {value}", "init")


def cmd_insights(app, value):
    usage = app.agent.total_usage
    app._add_table(["field", "value"],
                   [(key, str(val)) for key, val in sorted(usage.items())] or
                   [("usage", "no data yet")], "insights")


HANDLERS = {
    "/name": cmd_name, "/title": cmd_name, "/fork": cmd_fork,
    "/history": cmd_history, "/retry": cmd_retry, "/commands": cmd_commands,
    "/whoami": cmd_whoami, "/version": cmd_version, "/quit": cmd_quit,
    "/save": cmd_save,
    "/think": cmd_think, "/effort": cmd_effort, "/verbose": cmd_verbose,
    "/trace": cmd_trace, "/fast": cmd_fast, "/elevated": cmd_elevated,
    "/yolo": cmd_yolo, "/approvals": cmd_approvals, "/busy": cmd_busy,
    "/focus": cmd_focus, "/statusbar": cmd_statusbar, "/footer": cmd_footer,
    "/timestamps": cmd_timestamps,
    "/subgoal": cmd_subgoal, "/loop": cmd_loop, "/heartbeat": cmd_heartbeat,
    "/cron": cmd_cron, "/learn": cmd_learn, "/review": cmd_review,
    "/refine": cmd_refine, "/moa": cmd_moa, "/agents": cmd_agents,
    "/subagents": cmd_agents, "/activity": cmd_activity,
    "/logs": cmd_logs, "/jobs": cmd_jobs, "/btw": cmd_btw,
    "/steer": cmd_steer, "/followup": cmd_followup,
    "/format": cmd_format,
    "/mini": cmd_mini,
    "/search": cmd_search,
    "/theme": cmd_theme,
    "/stats": cmd_stats,
    "/harness": cmd_harness,
    "/config": cmd_config, "/debug": cmd_debug, "/plugins": cmd_plugins,
    "/toolsets": cmd_toolsets, "/reload-skills": cmd_reload_skills,
    "/reload-mcp": cmd_reload_mcp, "/reload": cmd_reload,
    "/init": cmd_init, "/insights": cmd_insights,
}
