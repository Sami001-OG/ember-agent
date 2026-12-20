"""Cross-harness slash commands merged from OpenCode/OpenClaw/Hermes references."""


from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import getpass
import os
import re
import time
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
    ("/agents", "Show the live subagent roster"),
    ("/subagents [list|info <id>|log <id>]", "Inspect child agent sessions"),
    ("/agent [name|list|show <name>]", "Switch or inspect primary agents"),
    ("/activity [agents|shell|tasks|changes|logs]", "Open the activity panel tab"),
    ("/logs", "Open the diagnostics log viewer"),
    ("/timeline [edit|fork <n>]", "Browse user turns; edit a prompt or fork from a turn"),
    ("/keymap [list|reset|set <action> <key>]", "View or remap keyboard shortcuts"),
    ("/editor", "Edit the prompt in $VISUAL/$EDITOR (Ctrl+E)"),
    ("/vim [on|off]", "Toggle basic Vim normal/insert editing in the composer"),
    ("/copy [last|code]", "Copy the last reply or its last code block to clipboard"),
    ("/statusline [items|all|reset]", "Choose footer status items: tokens, percent, cost, mode, branch, elapsed"),
    ("/attach <path>", "Attach a workspace file reference (@path) to the prompt"),
    ("/theme [name|list]", "Browse themes with live preview or set one"),
    ("/animations [on|off]", "Toggle reduced motion (flame animation)"),
    ("/a11y [on|off]", "Accessibility mode: high contrast, no animations"),
    ("/terminal-setup", "Show terminal key and Alt-key setup hints"),
    ("/feedback [path]", "Create a redacted diagnostics ZIP for bug reports"),
    ("/share [path]", "Export a redacted HTML transcript to share locally"),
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
            table_rows = []
            for row in rows:
                runs = row["runs"]
                verified = int(row.get("verified_runs") or 0)
                cost = row.get("mean_cost")
                tokens = row.get("mean_tokens")
                table_rows.append((
                    row["class"], row["effort"], f"{verified}/{runs}",
                    f"{row['success_rate']:.0%}",
                    "—" if tokens is None else tokens,
                    "—" if cost is None else f"${float(cost):.6f}"))
            app._add_table(
                ["class", "effort", "verified/all", "success", "tokens", "cost"],
                table_rows, "effort calibration")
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
    """Diff-aware review: include current changes and submit as a turn."""
    gather = getattr(app, "_git_diff_sections", None)
    sections = {}
    if callable(gather):
        try:
            sections = gather()
        except Exception as exc:  # noqa: BLE001
            logger.debug("review diff gather failed", exc_info=exc)
    if not sections:
        try:
            sections = app._diff_sections()
        except Exception:  # noqa: BLE001
            sections = {}
    parts = [
        "Independently review the recent changes for correctness bugs, "
        "security issues, regressions, and missed edge cases. Report concise "
        "findings with file references; do not modify files unless asked.",
    ]
    if value:
        parts.append(f"Focus: {value}")
    if sections:
        budget = 24000
        parts.append("Current diff:")
        for path in sorted(sections):
            diff = str(sections[path])
            if budget <= 0:
                parts.append("... diff truncated ...")
                break
            chunk = diff[:budget]
            budget -= len(chunk)
            parts.append(f"--- {path} ---\n{chunk}")
    prompt = "\n\n".join(parts)
    if app._busy:
        app._queue.append(prompt)
        app._notice(f"review queued ({len(app._queue)})", DIM)
        return
    app._submit(prompt)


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
    """Show the live subagent roster in the activity dock."""
    app.action_activity_tab("agents")


def cmd_agent(app, value):
    text = str(value or "").strip()
    registry = getattr(app, "agent_registry", None)
    if not text:
        app.action_agent_picker()
        return
    parts = text.split()
    action = parts[0].lower()
    if action == "list" and registry is not None:
        registry.refresh_if_changed()
        rows = [(item.name, item.mode, item.model or "inherit",
                 item.description or "") for item in registry.primary()]
        app._add_table(["agent", "mode", "model", "description"], rows,
                       "primary agents")
        return
    if action in {"show", "info"} and len(parts) > 1 and registry is not None:
        registry.refresh_if_changed()
        definition = registry.get(parts[1])
        if definition is None:
            app._error(f"unknown agent: {parts[1]}")
            return
        data = definition.as_dict()
        app._add_table(["field", "value"],
                       [(key, ", ".join(val) if isinstance(val, list) else str(val))
                        for key, val in data.items() if key != "system_prompt"],
                       f"agent · {definition.name}")
        if definition.system_prompt:
            app._notice(definition.system_prompt[:800], DIM)
        return
    if action in {"use", "switch"} and len(parts) > 1:
        app._apply_agent(parts[1])
        return
    app._apply_agent(parts[0])


def cmd_subagents(app, value):
    """Inspect child agent sessions: list, info <id>, log <id> [limit]."""
    text = str(value or "").strip()
    manager = getattr(app.agent, "subagent_manager", None)
    if not text:
        app.action_activity_tab("agents")
        return
    if manager is None:
        app._error("subagent manager unavailable")
        return
    parts = text.split()
    action = parts[0].lower()
    records = manager.list()
    if action in {"list", "ls"}:
        rows = []
        for item in records[:40]:
            token_cost = f"{item.get('tokens', 0)}"
            if item.get("cost") is not None:
                token_cost += f" · ${float(item['cost']):.4f}"
            rows.append((str(item.get("session_id") or item.get("id"))[:12],
                         str(item.get("agent") or "general"),
                         str(item.get("status")),
                         f"{float(item.get('elapsed') or 0):.1f}s",
                         token_cost,
                         _one_line(item.get("goal"), 44)))
        app._add_table(["session", "agent", "status", "elapsed", "tokens",
                        "goal"], rows, "subagents")
        return
    if len(parts) < 2:
        app._error("usage: /subagents list|info <id>|log <id> [limit]")
        return
    needle = parts[1]
    match = next((item for item in records
                  if str(item.get("id")) == needle
                  or str(item.get("session_id")) == needle
                  or str(item.get("id", "")).startswith(needle)), None)
    if match is None:
        app._error(f"no subagent session matches {needle}")
        return
    record = manager.get(str(match.get("id"))) or manager._load_record(str(match.get("id")))
    if action in {"info", "show"}:
        data = match
        rows = [(key, str(value)) for key, value in data.items()
                if key not in {"conversation", "turns", "changed_files"}
                and not isinstance(value, (list, dict))
                and value not in {None, ""}]
        if data.get("changed_files"):
            rows.append(("changed_files", ", ".join(
                str(item.get("path")) for item in data["changed_files"][:12])))
        app._add_table(["field", "value"], rows, f"subagent · {needle}")
        app.action_open_subagent(str(match.get("id")))
        return
    if action == "log":
        limit = 30
        if len(parts) > 2 and parts[2].isdigit():
            limit = max(1, min(200, int(parts[2])))
        lines = []
        if record is not None:
            lines = list(record.conversation[-limit:])
        for line in lines:
            app._notice("  " + _one_line(line, 180), DIM)
        if not lines:
            app._notice("no log lines for this subagent", DIM)
        return
    app._error("usage: /subagents list|info <id>|log <id> [limit]")


def cmd_activity(app, value):
    tab = (value or "agents").strip().lower()
    if tab not in {"agents", "shell", "tasks", "changes", "logs"}:
        app._error("usage: /activity [agents|shell|tasks|changes|logs]")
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

    from ..llm import LLM
    from ..sanitize import repair_tool_pairs

    def ask() -> None:
        llm = None
        try:
            history = [dict(message) for message in app.session.messages[-20:]
                       if isinstance(message, dict)
                       and message.get("role") in {"user", "assistant", "tool"}]
            # Repair dangling assistant tool calls before sending a slice
            # of the transcript; raw slices can start mid-tool-batch and
            # providers reject orphan tool rows.
            history = repair_tool_pairs(history)
            messages = [
                {"role": "system",
                 "content": "Answer briefly from the conversation."},
                *history,
                {"role": "user", "content": value},
            ]
            # Own client instance: /btw can run while a turn is streaming
            # and must not race the primary LLM's request state.
            llm = LLM(app.config)
            response = llm.ask(messages, [], None)
            app._to_app(app._notice,
                        f"btw: {response.content.strip()[:600]}", SUCCESS)
        except Exception as exc:  # noqa: BLE001
            app._to_app(app._error,
                        f"btw failed: {type(exc).__name__}: {exc}")
        finally:
            if llm is not None:
                try:
                    llm.close()
                except Exception:  # noqa: BLE001
                    pass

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
    mode = value.strip().lower()
    if not mode:
        app.action_theme_picker()
        return
    if mode in {"list", "gallery", "choose", "picker"}:
        app.action_theme_picker()
        return
    if mode in {"dark", "light", "auto", "ember", "ember-light", "contrast",
                "high-contrast", "ember-contrast"}:
        app._theme_mode = mode
        app.theme = app._resolve_theme()
        app._refresh()
        app._notice(f"theme → {mode} ({app.theme})", SUCCESS)
        return
    app._error("theme must be dark, light, auto, ember, ember-light, "
               "contrast, or no argument to browse themes")


def cmd_timeline(app, value):
    text = str(value or "").strip()
    if not text:
        app.action_timeline()
        return
    parts = text.split()
    action = parts[0].lower()
    if action in {"edit", "fork"} and len(parts) > 1:
        try:
            position = int(parts[1]) - 1
        except ValueError:
            app._error("usage: /timeline [edit|fork <n>]")
            return
        entries = app._timeline_entries()
        if not 0 <= position < len(entries):
            app._error("no user turn with that number")
            return
        app._handle_timeline(f"{action}:{entries[position][0]}")
        return
    app.action_timeline()


def cmd_keymap(app, value):
    text = str(value or "").strip()
    if not text or text == "list":
        rows = []
        for key, binding in getattr(app, "_bindings", []):
            if binding.action:
                original = binding.key
                rows.append((binding.action, original, binding.description or ""))
        app._add_table(["action", "key", "description"],
                       [(a, k, d) for a, k, d in rows], "keymap")
        app._notice("use /keymap set <action> <key> · /keymap reset",
                    DIM)
        return
    parts = text.split(None, 2)
    if parts[0] == "reset":
        app.reset_keymap()
        app._notice("keymap reset to defaults", SUCCESS)
        return
    if parts[0] == "set" and len(parts) >= 3:
        action, key = parts[1], parts[2]
        if app.set_keymap(action, key):
            app._notice(f"keymap: {action} → {key}", SUCCESS)
        else:
            app._error("unknown action; use /keymap list")
        return
    app._error("usage: /keymap [list|reset|set <action> <key>]")


def cmd_editor(app, value):
    app.action_open_editor()


def cmd_vim(app, value):
    level = str(value or "").strip().lower()
    if level in {"on", "true", "1", "enable"}:
        app._vim_mode = True
        app._vim_normal = True
    elif level in {"off", "false", "0", "disable"}:
        app._vim_mode = False
        app._vim_normal = False
    elif level:
        app._error("usage: /vim [on|off]")
        return
    if app._vim_mode:
        app._notice("vim mode on — insert/normal (Esc for normal)", SUCCESS)
    else:
        app._notice("vim mode off", SUCCESS)


def cmd_copy(app, value):
    what = str(value or "last").strip().lower()
    if what not in {"last", "code", "block"}:
        app._error("usage: /copy [last|code]")
        return
    app.copy_last_reply(what)


def cmd_statusline(app, value):
    text = str(value or "").strip().lower()
    allowed = ["tokens", "percent", "cost", "mode", "branch", "elapsed",
               "sandbox"]
    if not text or text in {"list", "status"}:
        app._add_table(
            ["item", "enabled"],
            [(item, "yes" if item in app._statusline_items else "no")
             for item in allowed], "statusline")
        app._notice("usage: /statusline <items|all|reset> "
                    "(comma-separated)", DIM)
        return
    if text == "reset":
        app._statusline_items = list(allowed)
    elif text == "all":
        app._statusline_items = list(allowed)
    else:
        wanted = [item.strip() for item in text.split(",") if item.strip()]
        unknown = [item for item in wanted if item not in allowed]
        if unknown:
            app._error("unknown statusline item(s): " + ", ".join(unknown))
            return
        app._statusline_items = wanted
    app._refresh()
    app._notice("statusline → " + ",".join(app._statusline_items), SUCCESS)


def cmd_attach(app, value):
    from ..tools.common import safe_path

    raw = str(value or "").strip()
    if not raw:
        app._error("usage: /attach <path>")
        return
    try:
        target = safe_path(app.config.workdir, raw)
    except ValueError as exc:
        app._error(str(exc))
        return
    if not target.is_file():
        app._error(f"file not found: {raw}")
        return
    relative = str(target.relative_to(app.config.workdir)).replace("\\", "/")
    if " " in relative:
        app._error("attached paths cannot contain spaces; move or rename the file")
        return
    if "@" + relative not in app._attachments:
        app._attachments.append("@" + relative)
    composer = app.query_one("#prompt")
    current = composer.value
    addition = "@" + relative
    composer.value = (current + (" " if current and not current.endswith(" ") else "")
                      + addition)
    lines = composer.value.split("\n")
    composer.cursor_location = (len(lines) - 1, len(lines[-1]))
    app._notice(f"attached {relative}", SUCCESS)


def cmd_share(app, value):
    raw = str(value or "").strip()
    if raw:
        target = Path(raw).expanduser()
        if not target.is_absolute():
            target = app.config.workdir / target
    else:
        target = (app.config.session_dir / "shared" /
                  f"ember-{app.session.id}.html")
    try:
        count = export_html(app.session, target, True)
    except Exception as exc:  # noqa: BLE001
        app._error(f"could not export shareable transcript: {exc}")
        return
    app._notice(f"shareable transcript → {target} ({count} entries, redacted)",
                SUCCESS)


def cmd_feedback(app, value):
    from ..diagnostics import create_diagnostic_bundle

    raw = str(value or "").strip()
    target = (Path(raw) if raw else
              app.config.session_dir / "feedback" /
              f"ember-diagnostics-{time.strftime('%Y%m%d-%H%M%S')}.zip")
    try:
        path = create_diagnostic_bundle(app.config, target)
    except Exception as exc:  # noqa: BLE001
        app._error(f"could not create diagnostics bundle: {exc}")
        return
    app._notice(f"diagnostics bundle → {path} (redacted)", SUCCESS)


def cmd_animations(app, value):
    level = str(value or "").strip().lower()
    if level in {"off", "on"}:
        enabled = level == "on"
        app.config.reduced_motion = not enabled
    else:
        enabled = not getattr(app.config, "reduced_motion", False)
        app.config.reduced_motion = not enabled
    try:
        app.animation_level = "full" if enabled else "none"
    except Exception as exc:  # noqa: BLE001
        logger.debug("animation toggle failed", exc_info=exc)
    save = getattr(app, "_save_tab_meta", None)
    if callable(save):
        save()
    app._notice(f"animations {'on' if enabled else 'off'}", SUCCESS)


def cmd_accessibility(app, value):
    level = str(value or "").strip().lower()
    if level in {"on", "off"}:
        enabled = level == "on"
    else:
        enabled = not (getattr(app.config, "screen_reader", False)
                       and getattr(app.config, "reduced_motion", False))
    app.config.screen_reader = enabled
    app.config.reduced_motion = enabled
    try:
        app.animation_level = "none" if enabled else "full"
    except Exception:  # noqa: BLE001
        pass
    if enabled:
        app._theme_mode = "contrast"
        app.theme = "ember-contrast"
    else:
        app._theme_mode = "auto"
        app.theme = app._resolve_theme()
    app.set_class(enabled, "screen-reader")
    save = getattr(app, "_save_tab_meta", None)
    if callable(save):
        save()
    app._refresh()
    app._notice(f"accessibility mode {'on' if enabled else 'off'}", SUCCESS)


def cmd_terminal_setup(app, value):
    import shutil as _shutil
    import sys as _sys

    rows = [
        ("terminal", os.getenv("TERM", "unknown")),
        ("termux", "yes" if _shutil.which("termux-setup-storage") else "no"),
        ("tmux", "yes" if os.getenv("TMUX") else "no"),
        ("darwin option=meta", "set 'Use Option as Meta Key' in Terminal "
                               "settings for Alt shortcuts" if _sys.platform == "darwin"
         else "not applicable"),
        ("tmux alt keys", "add `setw -g xterm-keys on` so Alt+1..5 arrive"
         if os.getenv("TMUX") else "not inside tmux"),
    ]
    app._add_table(["field", "value"], rows, "terminal setup")
    app._notice("Ctrl+J works in every terminal; Alt+... needs terminal support",
                DIM)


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
    "/subagents": cmd_subagents, "/agent": cmd_agent, "/activity": cmd_activity,
    "/logs": cmd_logs, "/jobs": cmd_jobs, "/btw": cmd_btw,
    "/timeline": cmd_timeline, "/keymap": cmd_keymap, "/editor": cmd_editor,
    "/vim": cmd_vim, "/copy": cmd_copy, "/statusline": cmd_statusline,
    "/attach": cmd_attach, "/feedback": cmd_feedback, "/share": cmd_share,
    "/animations": cmd_animations, "/a11y": cmd_accessibility,
    "/terminal-setup": cmd_terminal_setup,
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
