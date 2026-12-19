"""Full-screen subagent session view, modeled on OpenCode child sessions.

A subagent is a child *session*: entering it shows the same transcript
chrome as the main agent (user goal, thoughts, tool cards, progress,
answer, verdict line), live. Navigation mirrors OpenCode:
``↑`` parent session, ``←``/``→`` previous/next sibling, ``↓`` first
child, ``Ctrl+D``/``Del`` interrupt this subagent, ``Esc`` back -- without
stopping it.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from rich.text import Text
from textual import events
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Static

from .palette import InputScreen
from .theme import DIM, _one_line
from .widgets import AnswerBlock, ProgressRow, ThoughtRow, ToolCard, UserMessage

logger = logging.getLogger(__name__)


class SubagentScreen(ModalScreen[None]):
    """Live transcript of one subagent, rendered like the main agent's."""

    BINDINGS = [
        Binding("escape", "close_view", "Back", show=False, priority=True),
        Binding("q", "close_view", "Back", show=False),
        Binding("up", "parent_view", "Parent session", show=False, priority=True),
        Binding("down", "first_child", "First child session", show=False, priority=True),
        Binding("left", "previous_sibling", "Previous subagent", show=False, priority=True),
        Binding("right", "next_sibling", "Next subagent", show=False, priority=True),
        Binding("ctrl+d", "cancel_agent", "Interrupt subagent", show=False, priority=True),
        Binding("delete", "cancel_agent", "Interrupt subagent", show=False, priority=True),
        Binding("x", "cancel_agent", "Interrupt subagent", show=False, priority=True),
        Binding("shift+x", "stop_subtree", "Stop subtree", show=False, priority=True),
        Binding("e", "steer_agent", "Steer subagent", show=False, priority=True),
        Binding("p", "toggle_pause", "Pause/resume subagent", show=False, priority=True),
        Binding("pageup", "page_up", "Scroll up", show=False, priority=True),
        Binding("pagedown", "page_down", "Scroll down", show=False, priority=True),
    ]

    DEFAULT_CSS = """
    SubagentScreen { align: center middle; background: $background 88%; }
    #subagent-shell {
        width: 94%;
        max-width: 120;
        height: 94%;
        max-height: 100%;
        padding: 1 2;
        background: $background;
        border: round $primary 45%;
    }
    #subagent-head { height: auto; margin-bottom: 1; }
    #subagent-transcript {
        height: 1fr;
        width: 1fr;
        padding: 1 0;
        align-horizontal: center;
        scrollbar-size-vertical: 1;
    }
    #subagent-transcript > * { width: 1fr; }
    #subagent-foot { height: 1; color: $muted; text-align: right; }
    SubagentScreen.compact #subagent-shell { padding: 0 1; }
    """

    def __init__(self, agent_id: str) -> None:
        super().__init__()
        self.agent_id = agent_id
        self._rendered = 0
        self._last_seq = 0
        self._tools: dict[str, dict[str, Any]] = {}
        self._live: Static | None = None
        self._live_row: AnswerBlock | None = None
        self._live_text = ""
        self._reasoning_row: ThoughtRow | None = None
        self._reasoning_text = ""
        self._head_text = ""
        self._loaded = False

    # -- plumbing ------------------------------------------------------ #
    def _manager(self):
        return getattr(self.app.agent, "subagent_manager", None)

    def _record(self):
        manager = self._manager()
        return manager.get(self.agent_id) if manager is not None else None

    def compose(self):
        yield Vertical(
            Static("", id="subagent-head", markup=False),
            VerticalScroll(id="subagent-transcript"),
            Static("↑ parent · ←/→ siblings · ↓ child · E steer · P pause · "
                   "X subtree stop · Ctrl+D/Del/x interrupt · Esc back",
                   id="subagent-foot", markup=False),
            id="subagent-shell",
        )

    def on_mount(self) -> None:
        self._reset_transcript()
        self.set_interval(0.2, self._refresh_view)
        self._refresh_view()

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.height < 18 or event.size.width < 60, "compact")

    def on_click(self, event: events.Click) -> None:
        widget = event.widget
        if widget is not None and "toggle" in getattr(widget, "classes", set()):
            target: Any = widget
            while target is not None and "tool" not in getattr(target, "classes", set()):
                target = target.parent
            if target is not None and hasattr(target, "toggle_expanded"):
                target.toggle_expanded()
                event.stop()

    # -- navigation ---------------------------------------------------- #
    def _siblings(self) -> list:
        record = self._record()
        manager = self._manager()
        if record is None or manager is None:
            return []
        rows = [row for row in manager.list()
                if row.get("parent_id") == record.parent_id]
        return list(reversed(rows))

    def _switch(self, agent_id: str) -> None:
        self.agent_id = agent_id
        self._reset_transcript()
        self._refresh_view()

    def action_close_view(self) -> None:
        self.app.pop_screen()

    def action_parent_view(self) -> None:
        record = self._record()
        manager = self._manager()
        parent_id = record.parent_id if record else None
        if parent_id and manager is not None and manager.get(str(parent_id)) is not None:
            self._switch(str(parent_id))
        else:
            # Parent is the main agent: Esc/↑ returns to the main session.
            self.action_close_view()

    def action_first_child(self) -> None:
        manager = self._manager()
        if manager is None:
            return
        children = [row for row in reversed(manager.list())
                    if row.get("parent_id") == self.agent_id]
        if children:
            self._switch(str(children[0]["id"]))

    def _cycle_sibling(self, delta: int) -> None:
        rows = self._siblings()
        if len(rows) < 2:
            return
        ids = [str(row["id"]) for row in rows]
        index = ids.index(self.agent_id) if self.agent_id in ids else 0
        self._switch(ids[(index + delta) % len(ids)])

    def action_next_sibling(self) -> None:
        self._cycle_sibling(1)

    def action_previous_sibling(self) -> None:
        self._cycle_sibling(-1)

    def action_cancel_agent(self) -> None:
        manager = self._manager()
        if manager is not None and manager.cancel(self.agent_id):
            self._refresh_view()
            self.app._notice(f"subagent {self.agent_id[:8]} stopping", DIM)

    def action_steer_agent(self) -> None:
        manager = self._manager()
        record = self._record()
        if manager is None or record is None:
            return
        target = self.agent_id
        if record.status in {"done", "failed", "cancelled", "timeout"}:
            def continue_run(value: str) -> None:
                if not value:
                    return
                from ..activity import AgentLineage

                lineage = AgentLineage(
                    str(record.parent_id or "root"), None,
                    record.root_id, max(0, record.depth - 1))
                manager.run_one(
                    lineage, value, agent_name=record.agent_name,
                    session_id=record.id, background=True,
                    parent_emit=lambda kind, data: self.app._to_app(
                        self.app._on_event, kind, data),
                    parent_ask=self.app._thread_ask,
                    parent_session=getattr(self.app, "session", None))
                self._refresh_view()

            self.app.push_screen(
                InputScreen("Continue subagent",
                            "follow-up prompt (runs in background)"),
                continue_run)
            return

        def apply(value: str) -> None:
            if value and manager.steer(target, value):
                self._refresh_view()
                self.app._notice("guidance queued for the next tool boundary",
                                 DIM)

        self.app.push_screen(
            InputScreen("Steer subagent", "guidance for the next tool boundary"),
            apply)

    def action_toggle_pause(self) -> None:
        record = self._record()
        manager = self._manager()
        if record is None or manager is None:
            return
        paused = not record.paused
        if manager.pause(self.agent_id, paused):
            self._refresh_view()

    def action_stop_subtree(self) -> None:
        manager = self._manager()
        if manager is None:
            return
        count = manager.stop_subtree(self.agent_id)
        if count:
            self._refresh_view()
            self.app._notice(f"stopping {count} agent(s) in this subtree",
                             DIM)

    def action_page_up(self) -> None:
        self.query_one("#subagent-transcript", VerticalScroll).scroll_page_up(animate=False)

    def action_page_down(self) -> None:
        self.query_one("#subagent-transcript", VerticalScroll).scroll_page_down(animate=False)

    # -- rendering ----------------------------------------------------- #
    def _transcript(self) -> VerticalScroll:
        return self.query_one("#subagent-transcript", VerticalScroll)

    def _reset_transcript(self) -> None:
        self._rendered = 0
        self._last_seq = 0
        self._tools = {}
        self._live = None
        self._live_row = None
        self._live_text = ""
        self._reasoning_row = None
        self._reasoning_text = ""
        record = self._record()
        try:
            view = self._transcript()
        except Exception:  # noqa: BLE001
            return
        for child in list(view.children):
            child.remove()
        goal = (record.goal if record else "subagent")
        view.mount(UserMessage(goal))

    def _mount(self, widget) -> None:
        self._transcript().mount(widget)

    def _clear_live(self, remove_row: bool = True) -> None:
        if remove_row and self._live_row is not None:
            self._live_row.remove()
        self._live = None
        self._live_row = None
        self._live_text = ""

    def _finish_reasoning_row(self) -> None:
        self._reasoning_row = None
        self._reasoning_text = ""

    def _refresh_view(self) -> None:
        try:
            record = self._record()
            head_widget = self.query_one("#subagent-head", Static)
            view = self._transcript()
        except Exception:  # noqa: BLE001
            return
        if record is None:
            text = f"subagent {self.agent_id} · no longer available"
            if text != self._head_text:
                self._head_text = text
                head_widget.update(text)
            return
        data = record.as_dict()
        lineage = "main › " + (" › ".join(
            str(part)[:8] for part in (data.get("root_id"), data.get("parent_id"))
            if part and str(part) != str(data.get("id"))))
        cost = data.get("cost")
        manager = self._manager()
        children = [row for row in manager.list()
                    if row.get("parent_id") == self.agent_id] if manager else []
        status = data.get("status") or ""
        if data.get("paused"):
            status += " (paused)"
        head = "\n".join([
            f"subagent · {data.get('agent') or 'general'} · "
            f"{_one_line(data.get('goal'), 100)}",
            f"{status} · {data.get('model')} · session "
            f"{data.get('session_id') or data.get('id')} · lineage {lineage} · "
            f"{float(data.get('elapsed') or 0):.1f}s · {data.get('tokens', 0)} tokens · "
            f"cost {cost if cost is not None else 'unknown'}"
            + (" · background" if data.get("background") else "")
            + (f" · children {len(children)}" if children else "")
            + (f" · {data.get('outcome')}" if data.get("outcome") else "")
            + (f" · checks {data.get('verification')}" if data.get("verification") else ""),
        ])
        if head != self._head_text:
            self._head_text = head
            head_widget.update(head)
        events = record.events_snapshot()
        # Sequence-based cursor: the retained buffer is capped (old events
        # drop off), so buffer length stops growing while events keep
        # arriving. Track the last rendered seq instead; if the buffer
        # trimmed past unseen events, rebuild from what survives.
        if events and self._last_seq and \
                int(events[0].get("seq") or 0) > self._last_seq + 1:
            self._reset_transcript()
        fresh = [event for event in events
                 if int(event.get("seq") or 0) > self._last_seq]
        if not fresh:
            return
        was_bottom = view.scroll_y >= view.max_scroll_y - 1
        for event in fresh:
            try:
                self._render_event(event)
            except Exception as exc:  # noqa: BLE001
                logger.debug("subagent view render failed", exc_info=exc)
            self._last_seq = max(self._last_seq, int(event.get("seq") or 0))
        self._rendered = len(events)
        if was_bottom:
            self.call_after_refresh(lambda: view.scroll_end(animate=False))

    def _render_event(self, event: dict[str, Any]) -> None:
        kind = str(event.get("kind") or "")
        text = str(event.get("text") or "")
        app = self.app
        if kind == "delta":
            if text:
                self._live_text = (self._live_text + text)[-16000:]
                if self._live is None:
                    self._live = Static("", classes="stream", markup=False)
                    self._live_row = AnswerBlock(self._live)
                    self._mount(self._live_row)
                self._live.update(Text(self._live_text))
            return
        if kind == "reasoning":
            if text:
                self._reasoning_text = (self._reasoning_text + text)[-20000:]
                if self._reasoning_row is None:
                    self._reasoning_row = ThoughtRow(self._reasoning_text)
                    self._mount(self._reasoning_row)
                else:
                    self._reasoning_row.set_text(self._reasoning_text)
            return
        if kind == "thought":
            if self._reasoning_row is not None:
                self._reasoning_row.set_text(text or self._reasoning_text)
                self._finish_reasoning_row()
                return
            if text.strip():
                self._mount(ThoughtRow(text))
            return
        if kind in {"progress", "action_preview", "milestone"}:
            snippet = _one_line(text, 280)
            if snippet:
                self._clear_live()
                self._finish_reasoning_row()
                self._mount(ProgressRow(snippet))
            return
        if kind == "tool_start":
            self._clear_live()
            self._finish_reasoning_row()
            name = str(event.get("name") or "tool")
            args = event.get("args") if isinstance(event.get("args"), dict) else {}
            card = ToolCard(name, app._tool_head(name, args, "running"))
            self._mount(card)
            self._tools[str(event.get("id") or name)] = {
                "card": card, "name": name, "args": args,
                "at": float(event.get("at") or time.monotonic())}
            return
        if kind == "tool_result":
            info = self._tools.pop(str(event.get("id") or event.get("name")), None)
            name = str(event.get("name") or (info or {}).get("name") or "tool")
            args = (info or {}).get("args") or {}
            result = str(event.get("result") or "")
            card = (info or {}).get("card")
            if card is None:
                card = ToolCard(name, app._tool_head(name, args, "running"))
                self._mount(card)
            lines, is_error = app._result_lines(name, result)
            if not is_error:
                lines = list(lines) + app._edit_preview(name, args)
            elapsed = max(0.0, float(event.get("at") or time.monotonic())
                          - float((info or {}).get("at") or time.monotonic()))
            card.finish(app._tool_head(name, args,
                                       "error" if is_error else "ok", elapsed),
                        lines, is_error, elapsed)
            return
        if kind == "status":
            if text:
                self._mount(Static(f"• {text}", classes="system", markup=False))
            return
        if kind == "stream_reset":
            self._clear_live()
            if self._reasoning_row is not None:
                self._reasoning_row.remove()
            self._finish_reasoning_row()
            return
        if kind == "final":
            self._clear_live(remove_row=False)
            if self._live_row is not None:
                self._live_row.remove()
            self._live = None
            self._live_row = None
            self._live_text = ""
            if text.strip():
                self._mount(AnswerBlock(text))
            return
        if kind == "turn_result":
            title, color = app._verdict({
                "outcome": event.get("outcome"),
                "verification": event.get("verification"),
                "model": event.get("model"),
                "limit": event.get("limit")})
            duration = event.get("duration")
            elapsed = f"{float(duration):.1f}s" if isinstance(duration, (int, float)) else "time unknown"
            model = " ".join(str(event.get("model") or "unknown").split())[:120]
            line = Text()
            line.append("• ", style=color if title else DIM)
            line.append(title, style=f"bold {color}")
            line.append(f"  ·  {model}  ·  {elapsed}")
            self._mount(Static(line, classes="system", markup=False))
            return
        if kind == "error":
            if text:
                content = Text()
                content.append("! ", style="bold")
                content.append(text)
                self._mount(Static(content, classes="error", markup=False))
            return
