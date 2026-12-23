"""Agent event handlers extracted from AgentApp."""

from __future__ import annotations

import json

from .theme import TITLES
from .widgets import activity_category

def event_delta(app, data):
        if data.get("provisional") and not data.get("answer_preview"):
            return
        piece = data.get("text", "")
        if not piece:
            return
        app._append_live_delta(piece)
        return

def event_answer_segment(app, data):
        app._set_answer_segment(
            data.get("text", ""),
            data.get("tokens_per_second"),
        )

def event_step(app, data):
        app.agent.steps = data.get("step", app.agent.steps)
        app._reset_reasoning()
        app._model_activity_text = app._last_update_text = "Waiting for model output"

def event_model_activity(app, data):
        text = str(data.get("text") or "")
        app._model_activity_text = app._last_update_text = text
        if text.startswith("Retrying model"):
            app._update_wait()

def event_reasoning(app, data):
        if getattr(app, "_focus_mode", False):
            return
        text = str(data.get("text") or "")
        if text:
            app._stream_reasoning(text)

def event_thought(app, data):
        if getattr(app, "_focus_mode", False):
            return

        text = str(data.get("text") or "")
        if not text.strip():
            return
        if app._finish_reasoning(text):
            return
        if app._live_text.strip():
            app._clear_live()
        app._add_thought(text)

def event_progress(app, data):
        if getattr(app, "_focus_mode", False):
            return

        text = str(data.get("text", "") or "").strip()
        if not text:
            return
        if app._live_text.strip():
            app._clear_live()
        app._add_progress(text)
        app._last_update_text = text

def event_milestone(app, data):
        text = str(data.get("text") or "").strip()
        if text:
            app._add_progress(text)
            app._last_update_text = text

def event_tool_start(app, data):
        app._last_update_text = f"Running {TITLES.get(data['name'], data['name'])}"
        if getattr(app, "_focus_mode", False):
            return

        # A tool call has its own card; drop any pre-tool streamed content so
        # raw shell/code does not linger above it.
        if app._live_text.strip():
            app._clear_live()
        card, head, gutter, output, row, toggle = app._tool_card(
            data["name"], data.get("args", {}))
        info = {
            "name": data["name"], "args": data.get("args", {}),
            "card": card, "head": head, "gutter": gutter,
            "output": output, "row": row, "toggle": toggle,
        }
        app._tools[data["id"]] = info
        app._add_activity(card, activity_category(data["name"]))
        info["group"] = app._activity

def event_tool_result(app, data):
        result = None
        if data.get("name") == "verify":
            try:
                result = json.loads(data.get("result") or "{}")
                if isinstance(result, dict):
                    app._turn_checks.append(result)
            except (TypeError, json.JSONDecodeError):
                pass
        info = app._tools.pop(data["id"], None)
        name = data.get("name", "tool")
        app._last_update_text = f"{TITLES.get(name, name)} finished"
        if info is not None:
            app._update_tool(info, data.get("result", ""))
            app._history.append(
                f"● {TITLES.get(info['name'], info['name'])}"
                f"({app._tool_detail(info['name'], info['args'])})"
            )
        elif name == "verify" and isinstance(result, dict) and result:
            # Some final checks report only a result; give those the same
            # expandable evidence as checks that emitted a start event.
            if not getattr(app, "_focus_mode", False):
                args = {"command": result.get("command", "")}
                card, *_ = app._tool_card(name, args)
                app._add_activity(card, "verify")
                app._update_tool({"name": name, "args": args, "card": card,
                                  "group": app._activity},
                                 data.get("result", ""))
        elif name != "verify":
            app._notice(f"{data.get('name', 'tool')} finished")

def event_context(app, data):
        parts = [f"context {data.get('percent', 0):.0f}%"]
        if data.get("offloaded"):
            parts.append(f"{data['offloaded']} offloaded")
        if data.get("collapsed"):
            parts.append(f"{data['collapsed']} collapsed")
        if data.get("summarized"):
            parts.append("summarized")
        if data.get("trimmed"):
            parts.append(f"{data['trimmed']} trimmed")
        app._ctx_percent = data.get("percent")
        app._ctx_used = data.get("used")
        app._ctx_budget = data.get("budget")
        app._ctx_source = str(data.get("source") or "provider")
        if len(parts) > 1:
            app._notice("  ·  ".join(parts))

def event_final(app, data):
        app._add_answer(data.get("text", ""))

def event_status(app, data):
        text = data.get("text", "")
        app._last_update_text = str(text)
        if data.get("answer_continuation"):
            app._model_activity_text = str(text)
            return
        if text != "Verification passed" and not str(text).startswith("Verifying: "):
            app._notice(text)

def event_error(app, data):
        app._clear_live()
        app._error(data.get("text", ""))

def event_subagent(app, data):
        # Hierarchical subagent lifecycle: counters/panel only, never raw
        # child events in the parent transcript.
        app._on_subagent_event(data)

HANDLERS = {
    "delta": event_delta,
    "answer_segment": event_answer_segment,
    "stream_reset": lambda app, data: app._stream_reset(),
    "step": event_step,
    "model_activity": event_model_activity,
    "thought": event_thought,
    "reasoning": event_reasoning,
    "progress": event_progress,
    "action_preview": event_progress,
    "milestone": event_milestone,
    "tool_start": event_tool_start,
    "tool_result": event_tool_result,
    "context": event_context,
    "final": event_final,
    "turn_result": lambda app, data: app._turn_result(data),
    "status": event_status,
    "error": event_error,
    "subagent_event": event_subagent,
}
