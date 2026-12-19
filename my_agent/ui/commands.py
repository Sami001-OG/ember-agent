"""Slash-command handlers extracted from AgentApp."""


from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import threading
import time


from ..pricing import cost_breakdown, format_cost
from ..auth import AuthStore
from ..models import ModelCatalog, provider_specs
from ..session import Session
from ..skills import registry_for
from ..tasks import TaskCapacityError
from ..tools.registry import tools_for
from .commands_extra import EXTRA_HELP, HANDLERS as EXTRA_HANDLERS
from ..ui.widgets import Composer
from textual.screen import ModalScreen

from .palette import PickerScreen
from .registry import CommandRegistry
from .theme import COMMAND_HELP, COMMANDS, DIM, SUCCESS, TEXT, WARNING, _one_line, _relative

# Commands whose bare invocation is not useful: selecting them opens an input
# immediately instead of dispatching an empty argument. This is the single
# source for the TUI's behavior and for tests.
ARG_PROMPTS = {
    "/skill": "Skill name [key=value ...]",
    "/name": "Session title",
    "/title": "Session title",
    "/disconnect": "Provider id",
    "/steer": "Guidance for the active turn",
    "/followup": "Follow-up prompt",
    "/btw": "Side question",
    "/moa": "Mixture-of-agents prompt",
    "/subgoal": "Acceptance criterion",
    "/bg": "Background prompt",
}

def cmd_help(app, value):
    query = value.strip().lower().lstrip("/")
    if query == "keys":
        rows = (app.shortcut_rows()
                if hasattr(app, "shortcut_rows") else
                [("Ctrl+J", "New line")] + list(
                    (binding.key.title(), binding.description)
                    for binding in app.BINDINGS if binding.description))
        app._add_table(["key", "action"], rows, "keyboard shortcuts")
        return
    registry = getattr(app, "commands", COMMAND_REGISTRY)
    rows = [(usage, text) for usage, text in registry.help_rows()
            if query in f"{usage} {text}".lower()]
    if not rows:
        app._notice("No matches · /help lists commands · /help keys shows shortcuts", DIM)
        return
    app._add_table(["command", "description"], rows, "commands")

def cmd_status(app, value):
        mode, _ = app._mode()
        usage = app.agent.total_usage
        tokens = usage.get("total_tokens") or (
            (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0))
        app._add_table(
            ["field", "value"],
            [
                ("model", app.config.model),
                ("mode", mode),
                ("session", app.session.id),
                ("messages", len(app.session.messages)),
                ("steps", app.agent.steps),
                ("tokens", tokens or "—"),
                ("context", (f"{app._ctx_percent:.1f}%"
                             if app._ctx_percent is not None and app._ctx_percent < 10
                             else f"{app._ctx_percent:.0f}%"
                             if app._ctx_percent is not None else "—")),
                ("workspace", str(app.config.workdir)),
            ],
            "status",
        )

def cmd_model(app, value):
        if app._busy:
            app._notice("wait for the current turn to finish", WARNING)
            return
        query = str(value or "").strip()
        if not query:
            app.action_model_picker()
            return
        parts = query.split(maxsplit=1)
        if parts[0].lower() in {"favorite", "favourite", "fav", "star"}:
            catalog = ModelCatalog(app.config)
            target = parts[1].strip() if len(parts) > 1 else app.config.model
            choice, candidates = catalog.resolve(target)
            if choice is None:
                app._error("choose an exact model to favorite")
                return
            enabled = catalog.toggle_favorite(choice.model)
            app._notice(f"{'favorited' if enabled else 'unfavorited'} {choice.model}",
                        SUCCESS)
            return
        if query.lower() in {"refresh", "reload"}:
            catalog = ModelCatalog(app.config)
            errors = catalog.refresh()
            if errors:
                app._notice(f"model lists refreshed · {len(errors)} provider(s) failed",
                            WARNING)
            else:
                app._notice("model lists refreshed", SUCCESS)
            app.action_model_picker()
            return
        app._apply_model(query)

def cmd_models(app, value):
        catalog = ModelCatalog(app.config)
        if str(value or "").strip().lower() in {"refresh", "reload"}:
            app._notice("refreshing model catalogs…", DIM)
            token = app._begin_async()

            def progress(provider: str, done: int, total: int,
                         error: str) -> None:
                def update() -> None:
                    if app._async_stale(token):
                        return
                    text = f"models {done}/{total} · {provider}"
                    if error:
                        text += f" · {error}"
                    app._notice(text, WARNING if error else DIM)
                app._to_app(update)

            def work() -> None:
                try:
                    errors = catalog.refresh(
                        progress=progress,
                        cancel=lambda: app._async_stale(token))
                except Exception as exc:  # noqa: BLE001
                    errors = {"catalog": f"{type(exc).__name__}: {exc}"}

                def done() -> None:
                    if app._async_stale(token):
                        return
                    for provider, error in errors.items():
                        app._notice(f"{provider}: {error}", WARNING)
                    app._command("/models")
                app._to_app(done)

            threading.Thread(target=work, daemon=True,
                             name="model-refresh").start()
            return
        choices = catalog.choices()
        specs = {spec.id: spec for spec in provider_specs(app.config)}
        rows = []
        for choice in choices:
            spec = specs.get(choice.provider)
            ready = choice.key_set or bool(spec and catalog.is_connected(spec))
            rows.append((
                choice.provider,
                choice.name,
                "current" if choice.current else "",
                "favorite" if choice.favorite else "",
                choice.source,
                "stale" if choice.stale else "fresh",
                "ready" if ready else "connect · /connect",
            ))
        app._add_table(
            ["provider", "model", "state", "mark", "source", "freshness", "auth"],
            rows, "models")
        app._notice("Only bundled models (Nemotron and the free OpenCode Zen "
                    "DeepSeek 1214) are available until /connect "
                    "or /custom-model adds a provider.", DIM)

def cmd_connect(app, value):
        query = str(value or "").strip().lower()
        specs = provider_specs(app.config)
        auth = AuthStore()
        if query:
            spec = next((item for item in specs
                         if item.id.lower() == query
                         or item.name.lower() == query), None)
            if spec is None:
                app._error(f"unknown provider: {value} · /connect lists providers")
                return
            app._connect_provider(spec.id)
            return
        oauth = {
            "google-vertex": "Google Vertex AI",
            "amazon-bedrock": "AWS Bedrock",
            "openai-codex": "OpenAI Codex",
            "nous-portal": "Nous Portal",
        }
        items = [("__custom__", "Custom provider  ·  base URL + API key")]
        items += [(f"__oauth__:{key}", f"{name}  ·  OAuth/cloud login (not API key)")
                  for key, name in oauth.items()]
        import os

        for spec in specs:
            connected = auth.connected(spec.id) or bool(
                spec.env and os.getenv(spec.env))
            detail = ("connected" if connected else "not connected")
            if spec.env:
                detail += f" · {spec.env}"
            items.append((spec.id, f"{spec.name}  ·  {detail}"))
        def chosen(name: str) -> None:
            if not name:
                return
            if name == "__custom__":
                app._connect_custom()
            elif name.startswith("__oauth__:"):
                provider = name.split(":", 1)[1]
                app._notice(
                    f"{provider}: use the provider's own login/CLI or a custom "
                    "endpoint with a bearer token; API-key connect is unavailable",
                    WARNING)
            else:
                app._connect_provider(name)

        app.push_screen(PickerScreen("connect provider", items), chosen)

def cmd_disconnect(app, value):
        from ..model_defaults import DEFAULT_MODEL

        provider = str(value or "").strip()
        if not provider:
            app._notice("usage: /disconnect <provider>", DIM)
            return
        spec = next((item for item in provider_specs(app.config)
                     if item.id == provider or item.name.lower() == provider.lower()),
                    None)
        target = spec.id if spec else provider
        if app._busy:
            app._notice("wait for the current turn to finish", WARNING)
            return
        if AuthStore().remove(target):
            app.config.fallback_models = [route for route in app.config.fallback_models
                                          if route.partition("/")[0] != target]
            app.agent.fallback_models = list(app.config.fallback_models)
            if target in {app._provider_id(), app.agent._active_model.partition("/")[0]}:
                # Replace the live client as well as dropping its persisted credentials.
                selected = app.config.model if target != app._provider_id() else DEFAULT_MODEL
                app._apply_model(selected)
            app._notice(f"disconnected {target}", SUCCESS)
        else:
            app._notice(f"no stored key for {target}", WARNING)

def cmd_custom_model(app, value):
        parts = value.split()
        action = parts[0].lower() if parts else "list"
        catalog = app.agent.providers
        if action == "add" and len(parts) < 3:
            from ..ui.custom_model_wizard import CustomModelWizard

            def finish(data: dict) -> None:
                if not data:
                    return
                try:
                    endpoint = catalog.add(
                        data["name"], data["base_url"],
                        api_key=data.get("api_key", ""), kind=data.get("kind", "openai"))
                except ValueError as exc:
                    app._error(str(exc))
                    return
                models, error = catalog.fetch(endpoint.name, force=True)
                if error:
                    app._error(f"{endpoint.name}: {error[:160]}")
                    return
                app._notice(f"{endpoint.name}: {len(models)} usable models fetched", SUCCESS)
                if models:
                    app._add_table(["model"], [(model,) for model in models[:40]], "models")
                app._notice("API key kept in memory; set an env var to persist it", DIM)

            app.push_screen(CustomModelWizard(), finish)
            return
        if action == "add" and len(parts) >= 3:
            choices = {"openai", "anthropic"}
            key_env = parts[3] if len(parts) > 3 and parts[3] not in choices else ""
            kind = (parts[4] if len(parts) > 4 else
                    parts[3] if len(parts) > 3 and parts[3] in choices else "openai")
            try:
                endpoint = catalog.add(parts[1], parts[2], key_env, kind=kind)
            except ValueError as exc:
                app._error(str(exc))
                return
            models, error = catalog.fetch(endpoint.name, force=True)
            if error:
                app._error(f"{endpoint.name}: {error[:160]}")
            else:
                app._notice(f"{endpoint.name}: {len(models)} usable models fetched", SUCCESS)
                app._add_table(["model"], [(model,) for model in models[:40]], "models")
        elif action == "remove" and len(parts) > 1:
            app._notice("endpoint removed" if catalog.remove(parts[1]) else "no such endpoint",
                        SUCCESS)
        elif action == "fetch":
            name = parts[1] if len(parts) > 1 else ""
            for endpoint_name in ([name] if name else list(catalog.endpoints)):
                models, error = catalog.fetch(endpoint_name, force=True)
                app._notice(f"{endpoint_name}: {len(models)} models" if not error
                            else f"{endpoint_name}: {error[:120]}",
                            SUCCESS if not error else WARNING)
        else:
            app._add_table(["name", "base url", "api", "key", "models"],
                           catalog.rows(), "custom endpoints")
            if not catalog.endpoints:
                app._notice("no custom endpoints — /custom-model add <name> <url> [key_env] [openai|anthropic]")

def cmd_mode(app, value):
        if value in {"auto", "hybrid", "approval"}:
            app.config.autonomy_mode = value
            app.policy.config.autonomy_mode = value
            if not getattr(app, "_plan", False):
                app.agent.runtime.autonomy_mode = value
            app._notice(f"mode → {value}", TEXT)
            app._refresh()
        elif value:
            app._error("mode must be auto, hybrid or approval")
        else:
            app._notice(f"mode is {app.config.autonomy_mode}", TEXT)

def cmd_plan(app, value):
        if app._busy:
            app._notice("wait for the current turn to finish", WARNING)
            return
        from ..tools.registry import all_tools
        registry = getattr(app, "agent_registry", None)
        definition = registry.get("plan") if registry is not None else None
        apply_definition = getattr(app, "_apply_agent_definition", None)
        app._plan = True
        app._agent_role = "plan"
        if definition is not None and callable(apply_definition):
            apply_definition(definition)
        else:
            app.config.agent_name = "plan"
            app.config.agent_prompt = definition.system_prompt if definition else ""
            app.config.read_only_tools = True
            app.config.deny_tools = app._base_deny | {
                tool.name for tool in all_tools() if not tool.read_only
            }
        app.agent.runtime.autonomy_mode = "plan"
        app.agent.runtime.deny_tools = tuple(sorted(app.config.deny_tools))
        app.agent.runtime.toolsets = tuple(sorted(app.config.toolsets))
        app._notice("plan mode — read-only tools enabled", WARNING)
        app._refresh()

def _denied_tool_label(app) -> str:
        denied = sorted(
            str(name) for name in (getattr(app.config, "deny_tools", ()) or ())
            if str(name) and str(name) != "__ember_no_tools__"
        )
        if len(denied) <= 3:
            return ", ".join(denied)
        return ", ".join(denied[:3]) + f" +{len(denied) - 3}"

def cmd_build(app, value):
        if app._busy:
            app._notice("wait for the current turn to finish", WARNING)
            return
        registry = getattr(app, "agent_registry", None)
        definition = registry.get("build") if registry is not None else None
        apply_definition = getattr(app, "_apply_agent_definition", None)
        app._plan = False
        app._agent_role = "build"
        if definition is not None and callable(apply_definition):
            apply_definition(definition)
        else:
            app.config.agent_name = "build"
            app.config.agent_prompt = definition.system_prompt if definition else ""
            app.config.read_only_tools = bool(
                getattr(app, "_base_read_only", False))
            app.config.deny_tools = set(getattr(app, "_base_deny", ()) or ())
            app.config.allowed_tools = set(getattr(app, "_base_allow", ()) or ())
        app.agent.runtime.autonomy_mode = app.config.autonomy_mode
        app.agent.runtime.deny_tools = tuple(sorted(app.config.deny_tools))
        app.agent.runtime.toolsets = tuple(sorted(app.config.toolsets))
        denied = _denied_tool_label(app)
        if getattr(app.config, "read_only_tools", False):
            notice = "build mode — read-only tools enabled"
            if denied:
                notice += f" · {denied} denied"
            app._notice(notice, WARNING)
        elif denied:
            app._notice(f"build mode — tools enabled · {denied} denied", SUCCESS)
        else:
            app._notice("build mode — all tools enabled", SUCCESS)
        app._refresh()

def cmd_tools(app, value):
        tools = tools_for(app.config.toolsets)
        app._add_table(
            ["tool", "risk", "description"],
            [(tool.name, tool.risk, _one_line(tool.description, 80))
             for tool in tools],
            "tools",
        )

def cmd_context(app, value):
        try:
            stats = app.agent.context_stats()
        except Exception as exc:  # noqa: BLE001
            app._error(str(exc))
            return
        app._ctx_percent = stats.get("percent")
        app._add_table(
            ["field", "value"],
            [
                ("window", f"{stats.get('window', 0):,} tokens"),
                ("budget", f"{stats.get('budget', 0):,} tokens"),
                ("used", f"{stats.get('used', 0):,} tokens"),
                ("remaining", f"{stats.get('remaining', 0):,} tokens"),
                ("percent", f"{stats.get('percent', 0)}%"),
                ("messages", stats.get("messages", 0)),
                ("tool results", stats.get("tool_results", 0)),
                ("auto compact", "on" if app.config.auto_compact else "of"),
            ],
            "context",
        )
        app._refresh()

def cmd_compact(app, value):
        if app._busy:
            app._notice("wait for the current turn to finish", WARNING)
            return
        app._begin_work("Compacting")
        threading.Thread(target=app._compact_worker, daemon=True).start()

def cmd_new(app, value):
        if app._busy:
            app._notice("wait for the current turn to finish", WARNING)
            return
        session = Session.new(app.config.session_dir, value)
        app.agent.steps = 0
        app.agent.total_usage = {}
        app.agent.usage_by_model = {}
        app.agent.context.last_report = {}
        app.policy.always_allowed.clear()
        app._activate_session(session)
        app._notice(session.display_title, SUCCESS)
        app._refresh()

def cmd_clear(app, value):
        if app._busy:
            app._notice("wait for the current turn to finish", WARNING)
            return
        app._view().remove_children()
        app._history.clear()
        app.session.clear()
        app._turn_results.pop(app.session.id, None)
        app._turn_checks.clear()
        app._queue.clear()
        app._steer_inbox.clear()
        app._search_term = ""
        app._search_matches.clear()
        app._search_index = 0
        app.agent.context.anchor = None
        app.agent.task_state.clear()
        app.agent.todos.clear()
        app.agent.goals.clear()
        app._apply_context(app.agent.context_stats(inspect_workspace=False))
        app._set_landing(True)

def cmd_sessions(app, value):
        app.action_session_dialog()

def cmd_resume(app, value):
        if app._busy:
            app._notice("Press Esc to stop the active turn before switching sessions.",
                        WARNING)
            return
        if not value:
            app.action_session_picker()
            return
        sessions = Session.list(app.config.session_dir)
        matches = [row["id"] for row in sessions if row["id"].startswith(value)]
        if not matches:
            app._error(f"no session matching {value}")
            return
        if value not in matches and len(matches) > 1:
            app._error("ambiguous session ID — use /sessions or enter the full ID")
            return
        app._resume_session(value if value in matches else matches[0])

def cmd_memory(app, value):
        if value.startswith("add "):
            note = value[4:].strip()
            if note:
                app.memory.add(note)
                app._notice(f"remembered: {note}", SUCCESS)
            else:
                app._error("usage: /memory add <fact>")
        elif value.startswith("search "):
            items = app.memory.search(value[7:])
            app._add_table(
                ["id", "category", "text"],
                [(item["id"], item["category"], item["text"]) for item in items],
                "memory",
            )
            if not items:
                app._notice("no matching memories")
        elif value.startswith("remove "):
            removed = app.memory.remove(value[7:].strip())
            app._notice("removed" if removed else "no such memory",
                         SUCCESS if removed else WARNING)
        else:
            items = app.memory.list()
            app._add_table(
                ["id", "category", "text"],
                [(item["id"], item["category"], item["text"]) for item in items],
                "memory",
            )
            if not items:
                app._notice("memory is empty — /memory add <fact>")

def cmd_skills(app, value):
        rows = registry_for(app.config).list()
        app._add_table(
            ["skill", "args", "description"],
            [(row["name"], ", ".join(row.get("args") or []) or "—",
              _one_line(row.get("description", ""), 80)) for row in rows],
            "skills",
        )
        if not rows:
            app._notice("no skills installed — create skills/<name>/SKILL.md")

def cmd_skill(app, value):
        if not value:
            app._error("usage: /skill <name> [key=value ...]")
            return
        name, _, rest = value.partition(" ")
        values = dict(piece.split("=", 1) for piece in rest.split() if "=" in piece)
        try:
            content = str(app.agent.skills.invoke(name, values)["content"])
        except ValueError as exc:
            app._error(str(exc))
            return
        if app._busy:
            app._notice("wait for the current turn to finish", WARNING)
            return
        goal = (f"Use this skill playbook ({name}) while handling the task.\n\n"
                f"{content}\n\nApply it to the current request.")
        app._add_user(f"/skill {name} {rest}".strip())
        app.session.append({"role": "user", "content": goal})
        app._begin_work("Thinking")
        import threading
        threading.Thread(target=app._worker, args=(goal,), daemon=True).start()

def cmd_mcp(app, value):
        servers = app.agent.mcp.status()
        tools = sorted(app.agent.mcp.tools)
        rows = []
        for server in servers:
            state = ("connected" if server["connected"]
                     else "enabled" if server["enabled"] else "disabled")
            rows.append((server["server"], state, str(server["tools"]),
                         _one_line(server.get("error", ""), 40)))
        app._add_table(["server", "state", "tools", "error"], rows, "mcp servers")
        if tools:
            app._add_table(["mcp tool", ""], [(tool, "") for tool in tools], "mcp tools")
        for name, error in app.agent.mcp.errors.items():
            app._error(f"{name}: {error}")
        if not servers:
            app._notice("no MCP servers configured — see mcp.json")

def cmd_undo(app, value):
        if app._busy:
            app._notice("wait for the current turn to finish", WARNING)
            return
        store = app.agent.checkpoints
        if value == "list":
            rows = [(row["id"], row["label"], row["files"], row["created"])
                    for row in store.list()]
            app._add_table(["checkpoint", "tool", "files", "created"], rows,
                            "checkpoints")
            if not rows:
                app._notice("no file checkpoints yet")
        elif value:
            try:
                restored = store.restore(value)
                app._notice(f"restored {len(restored)} file(s) from {value}", SUCCESS)
                app._refresh()
            except ValueError as exc:
                app._error(str(exc))
        else:
            import re
            message = app.agent.undo()
            app._notice(message, SUCCESS)
            app._refresh_transcript()
            match = re.search(r"Prompt: (.*)", message)
            if match:
                app.query_one("#prompt", Composer).value = match.group(1)

def cmd_redo(app, value):
        if app._busy:
            app._notice("wait for the current turn to finish", WARNING)
            return
        app._notice(app.agent.redo(), SUCCESS)
        app._refresh_transcript()

def cmd_rewind(app, value):
        if app._busy:
            app._notice("wait for the current turn to finish", WARNING)
            return
        try:
            step = int(value) if value else None
        except ValueError:
            app._error("usage: /rewind [step]")
            return
        app._notice(app.agent.rewind(step), SUCCESS)
        app._refresh_transcript()

def cmd_diff(app, value):
        if isinstance(app.screen, ModalScreen):
            return
        viewer = getattr(app, "action_diff_viewer", None)
        if callable(viewer) and not value:
            viewer()
            return
        from ..ui.diff_view import DiffScreen

        sections = app._diff_sections() if not value else {}
        if sections:
            app.push_screen(DiffScreen(sections, "step diff"))
            return
        if not value:
            app._add_diff()
            return
        from ..gitdiff import run as git_diff

        parts = value.split()
        output, ok = git_diff(app.config.workdir, parts[0], tuple(parts[1:]))
        for line in output.splitlines()[:160]:
            app._notice(line, DIM)
        if not ok:
            app._error("git diff failed")

def cmd_stash(app, value):
        if value == "list":
            app._add_table(["#", "draft"],
                            [(str(i + 1), _one_line(item, 70))
                             for i, item in enumerate(app._stash)], "stashed drafts")
            if not app._stash:
                app._notice("no stashed drafts")
        elif app._stash:
            draft = app._stash.pop()
            app.query_one("#prompt", Composer).value = draft
            app._notice("restored stashed draft", SUCCESS)
        else:
            app._notice("no stashed drafts")

def cmd_queue(app, value):
        text = str(value or "").strip()
        if text == "clear":
            app._queue.clear()
            app._notice("queue cleared", SUCCESS)
            return
        if text.startswith("delete "):
            try:
                index = int(text.split(None, 1)[1]) - 1
                if 0 <= index < len(app._queue):
                    dropped = app._queue.pop(index)
                    app._notice(
                        f"removed queued prompt: {_one_line(dropped, 60)}", DIM)
                else:
                    app._error("no queued prompt with that number")
            except ValueError:
                app._error("usage: /queue delete <n>")
            return
        if text.startswith("edit "):
            try:
                index = int(text.split(None, 1)[1]) - 1
                if 0 <= index < len(app._queue):
                    prompt = app._queue.pop(index)
                    composer = app.query_one("#prompt", Composer)
                    composer.value = prompt
                    composer.focus()
                    app._notice("queued prompt moved to the composer", SUCCESS)
                else:
                    app._error("no queued prompt with that number")
            except ValueError:
                app._error("usage: /queue edit <n>")
            return
        if not text and getattr(app, "_queue", None):
            # Interactive queue panel: Enter edits, D deletes, Esc closes.
            app.show_queue_screen()
            return
        app._add_table(["#", "prompt"],
                        [(str(i + 1), _one_line(item, 70))
                         for i, item in enumerate(app._queue)], "queued prompts")
        if not app._queue:
            app._notice("queue is empty")

def cmd_jobs(app, value):
        stats = app.agent.worker_pool.snapshot()
        if app.agent.tasks is not None:
            stats.update({f"task_{key}": value
                          for key, value in app.agent.tasks.snapshot().items()})
        app._add_table(
            ["field", "value"],
            [(key.replace("_", " "), str(value)) for key, value in stats.items()
             if key != "recent"], "workers",
        )

def cmd_tab(app, value):
        parts = str(value or "").split()
        action = parts[0].lower() if parts else "list"
        if app._busy and action in {"new", "close", "next", "n", "prev", "p",
                                    "reopen", "archive"}:
            app._notice("wait for the current turn to finish", WARNING)
            return
        if action == "new":
            new_session = Session.new(app.config.session_dir)
            app.sessions.append(new_session)
            app.session_index = len(app.sessions) - 1
            app._activate_session(new_session)
        elif action in {"next", "n"}:
            app.action_tab_next()
        elif action in {"prev", "p", "previous"}:
            if len(app.sessions) < 2:
                return
            app.session_index = (app.session_index - 1) % len(app.sessions)
            app._activate_session(app.sessions[app.session_index])
        elif action in {"close", "c"}:
            if len(app.sessions) <= 1:
                app._notice("cannot close the last session", WARNING)
            else:
                closed = app.sessions.pop(app.session_index)
                try:
                    closed.save()
                except Exception as exc:  # noqa: BLE001
                    app._notice(f"could not save closed tab: {exc}", WARNING)
                app._closed_tabs.append(closed.id)
                del app._closed_tabs[:-20]
                app.session_index = min(app.session_index, len(app.sessions) - 1)
                app._activate_session(app.sessions[app.session_index])
                app._notice(f"closed {closed.id} · /tab reopen restores it", DIM)
        elif action == "reopen":
            if not app._closed_tabs:
                app._notice("no recently closed tabs", DIM)
                return
            session_id = app._closed_tabs.pop()
            try:
                session = Session.load(app.config.session_dir, session_id)
            except (ValueError, OSError) as exc:
                app._error(f"could not reopen {session_id}: {exc}")
                return
            if session.id in app._archived_sessions:
                app._archived_sessions.discard(session.id)
                app._save_tab_meta()
            app._activate_session(session)
            app._notice(f"reopened {session.display_title}", SUCCESS)
        elif action == "pin":
            current = app.session.id
            if current in app._pinned_sessions:
                app._pinned_sessions.discard(current)
                app._notice(f"unpinned {current}", DIM)
            else:
                app._pinned_sessions.add(current)
                app._notice(f"pinned {current}", SUCCESS)
            app._save_tab_meta()
        elif action == "archive":
            archived = app.session.id
            app._archived_sessions.add(archived)
            app._save_tab_meta()
            if len(app.sessions) > 1:
                app.sessions.pop(app.session_index)
                app.session_index = min(app.session_index,
                                        len(app.sessions) - 1)
                app._activate_session(app.sessions[app.session_index])
            else:
                new_session = Session.new(app.config.session_dir)
                app.sessions = [new_session]
                app.session_index = 0
                app._activate_session(new_session)
            app._notice(f"archived {archived} (hidden from session lists)",
                        SUCCESS)
        elif action == "unarchive" and len(parts) > 1:
            target = parts[1]
            if target in app._archived_sessions:
                app._archived_sessions.discard(target)
                app._save_tab_meta()
                app._notice(f"unarchived {target}", SUCCESS)
            else:
                app._notice(f"{target} is not archived", DIM)
        else:
            rows = [
                ((("*" if i == app.session_index else " ")
                  + ("!" if session.id in app._unread_sessions else " ")
                  + ("★" if session.id in app._pinned_sessions else " ")
                  + str(i + 1)),
                 session.id, str(len(session.messages)))
                for i, session in enumerate(app.sessions)
            ]
            app._add_table(["#", "session", "messages"], rows, "tabs")
            if app._closed_tabs:
                app._notice(
                    f"{len(app._closed_tabs)} closed tab(s) — /tab reopen",
                    DIM)

def cmd_usage(app, value):
        by_model = dict(getattr(app.agent, "usage_by_model", {}) or {})
        if not by_model:
            by_model = {app.config.model: dict(app.agent.total_usage)}
        rows = []
        bases: set[str] = set()
        total = 0.0
        unknown = False
        for model in sorted(by_model):
            usage = by_model[model]
            provider = model.split("/", 1)[0] if "/" in model else ""
            breakdown = cost_breakdown(usage, model, provider)
            bases.add(breakdown["basis"])
            if breakdown["total"] is None:
                unknown = True
            else:
                total += breakdown["total"]
            known_cache = ("cached_tokens" in usage and not usage.get("_cache_unknown_calls"))
            rows.append((
                model,
                breakdown["prompt_tokens"],
                breakdown["cached_tokens"] if known_cache else "—",
                breakdown["uncached_tokens"] if known_cache else "—",
                breakdown["completion_tokens"],
                format_cost(breakdown["total"]), breakdown["source"],
            ))
        rows.append(("total", "", "", "", "",
                     format_cost(None if unknown else total), ""))
        rows.extend(("basis", basis, "", "", "", "", "")
                    for basis in sorted(bases))
        app._add_table(
            ["model", "prompt", "cached", "uncached", "output", "cost", "basis"],
            rows, "usage")

def cmd_images(app, value):
        suffixes = {".png", ".jpg", ".jpeg", ".gi", ".webp"}
        rows = []
        for path in sorted(app.config.workdir.rglob("*")):
            if path.suffix.lower() in suffixes and ".agent_checkpoints" not in path.parts:
                rows.append((_relative(path, app.config.workdir),
                             f"{path.stat().st_size / 1024:.0f} KiB"))
        app._add_table(["image", "size"], rows[:40], "images")
        if not rows:
            app._notice("no images in the workspace")

def cmd_goal(app, value):
        store = app.agent.goals
        if not value:
            state = store.goal
            app._notice(
                f"goal [{state.status}]: {state.objective}" if state
                else "no active goal — /goal <objective>", DIM)
        else:
            state = store.set(value)
            app._notice(f"goal set: {state.objective}", SUCCESS)
            app._refresh()

def cmd_bg(app, value):
        if not value:
            app._error("usage: /bg <prompt>")
        elif app.agent.tasks is None:
            app._error("background tasks are disabled")
        else:
            origin = app.session.id

            def done(_status: str, _error: str) -> None:
                app._to_app(app._mark_session_unread, origin)

            try:
                task_id = app.agent.tasks.submit(value, on_done=done)
            except TaskCapacityError as exc:
                app._error(str(exc))
                return
            app._notice(f"background task {task_id} accepted", SUCCESS)

def cmd_task(app, value):
        manager = app.agent.tasks
        if manager is None:
            app._error("background tasks are disabled")
        elif value.startswith("cancel "):
            ok = manager.cancel(value[7:].strip())
            app._notice("cancellation requested" if ok else "no active task with that ID",
                         SUCCESS if ok else WARNING)
        elif value == "clear":
            count = manager.clear()
            app._notice(f"cleared {count} task(s)", SUCCESS)
        else:
            rows = [(task["id"], task["status"], task["prompt"][:50])
                    for task in manager.list()]
            app._add_table(["task", "status", "prompt"], rows, "tasks")
            if not rows:
                app._notice("no background tasks")

def cmd_worktree(app, value):
        action, _, name = value.partition(" ")
        try:
            if action == "create":
                path = app.agent.worktrees.create(name.strip())
                app._notice(f"worktree → {path}", SUCCESS)
            elif action == "remove":
                app._notice(app.agent.worktrees.remove(
                    name.strip(), "--force" in value), SUCCESS)
            else:
                rows = [(row["path"], row["branch"], row["state"])
                        for row in app.agent.worktrees.list()]
                app._add_table(["path", "branch", "state"], rows, "worktrees")
                if not rows:
                    app._notice("no worktrees (workspace may not be a git repo)")
        except Exception as exc:  # noqa: BLE001
            app._error(str(exc))

def cmd_trajectory(app, value):
        if value.strip() == "stats":
            from ..trajectory import analyze
            path = app.config.session_dir / f"{app.session.id}.trace.jsonl"
            if not path.exists():
                app._error("no execution trace for this session")
                return
            report = analyze(path)
            app._add_table(
                ["metric", "value"],
                [(key, str(value)) for key, value in report.items()
                 if key not in {"tools", "files", "path"}],
                "trajectory")
            return
        app._notice(app.agent.export_trajectory(value), SUCCESS)

def cmd_export(app, value):
        path = app.config.workdir / f"transcript_{app.session.id}.md"
        header = [
            "# my_agent transcript",
            "",
            f"- session: `{app.session.id}`",
            f"- model: `{app.config.model}`",
            f"- exported: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "---",
            "",
        ]
        from ..safety import scrub

        safe_lines = [scrub(line) for line in header + app._history]
        path.write_text("\n".join(safe_lines) + "\n", encoding="utf-8")
        app._notice(f"exported → {path}", SUCCESS)

def cmd_exit(app, value):
        try:
            app.agent.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            pass
        app.exit()

def cmd_unknown(app, value, cmd=""):
        app._error(f"unknown command {cmd} — /help")

def cmd_timeout(app, value):
        snap = app.agent.timeouts.snapshot()
        rows = [("base", str(snap["base"])), ("min", str(snap["min"])),
                ("max", str(snap["max"])), ("adaptive", str(snap["adaptive"]))]
        rows.extend((rule["pattern"], str(rule["seconds"]))
                    for rule in snap["rules"])
        for key, entry in snap["learned"].items():
            samples = entry.get("samples") or []
            rows.append((key, f"{max(samples or [0]):.1f}s peak · "
                              f"{entry.get('timeouts', 0)} timeouts"))
        app._add_table(["pattern / command", "seconds / stats"], rows, "timeouts")

HANDLERS = {
    "/help": cmd_help,
    "/status": cmd_status,
    "/model": cmd_model,
    "/models": cmd_models,
    "/connect": cmd_connect,
    "/disconnect": cmd_disconnect,
    "/custom-model": cmd_custom_model,
    "/mode": cmd_mode,
    "/plan": cmd_plan,
    "/build": cmd_build,
    "/tools": cmd_tools,
    "/context": cmd_context,
    "/compact": cmd_compact,
    "/new": cmd_new,
    "/clear": cmd_clear,
    "/sessions": cmd_sessions, "/session": cmd_sessions,
    "/resume": cmd_resume,
    "/memory": cmd_memory,
    "/skills": cmd_skills,
    "/skill": cmd_skill,
    "/mcp": cmd_mcp,
    "/undo": cmd_undo,
    "/redo": cmd_redo,
    "/rewind": cmd_rewind,
    "/diff": cmd_diff,
    "/stash": cmd_stash,
    "/queue": cmd_queue,
    "/jobs": cmd_jobs,
    "/tab": cmd_tab,
    "/usage": cmd_usage,
    "/images": cmd_images,
    "/goal": cmd_goal,
    "/bg": cmd_bg,
    "/task": cmd_task,
    "/worktree": cmd_worktree,
    "/trajectory": cmd_trajectory,
    "/timeout": cmd_timeout,
    "/export": cmd_export,
    "/exit": cmd_exit,
}

HANDLERS.update(EXTRA_HANDLERS)
COMMAND_HELP.extend(
    entry for entry in EXTRA_HELP if entry not in COMMAND_HELP)


def build_registry() -> CommandRegistry:
    registry = CommandRegistry()
    for usage, description in COMMAND_HELP:
        name = usage.split()[0]
        registry.add(usage, description, HANDLERS.get(name),
                     ARG_PROMPTS.get(name, ""))
    return registry


COMMAND_REGISTRY = build_registry()
# Keep the theme-level views in sync for older widgets that import them.
COMMANDS[:] = COMMAND_REGISTRY.names()


def register_custom_command(name: str, description: str = "") -> None:
    """Add a project/user Markdown command to discovery and the palette."""
    if COMMAND_REGISTRY.get(name) is not None:
        return
    usage = name
    text = description or "Custom command"
    COMMAND_REGISTRY.add(usage, text, None, custom=True)
    if name not in COMMANDS:
        COMMANDS.append(name)
    if (usage, text) not in COMMAND_HELP:
        COMMAND_HELP.append((usage, text))
