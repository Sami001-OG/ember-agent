"""Reusable transcript widgets for the TUI."""


from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from rich.cells import cell_len
from rich.text import Text
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.binding import Binding
from textual.widgets import Static, TextArea

from .theme import ACCENT, DIM, ERROR, FAINT, SUCCESS, _one_line
from .markdown_view import LazyMarkdown



class UserMessage(Horizontal):
    """Literal prompt text with a small, non-selectable role cue."""

    def __init__(self, prompt: str) -> None:
        super().__init__(
            Static("›", classes="user-chevron", markup=False),
            Static(prompt, classes="user-text", markup=False),
            classes="user",
        )


class ThoughtRow(Horizontal):
    can_focus = True
    BINDINGS = [
        Binding("enter", "toggle", "Toggle", show=False),
        Binding("space", "toggle", "Toggle", show=False),
    ]

    def __init__(self, thought: str) -> None:
        self.full_text = thought
        self.expanded = False
        self.toggle = Static("+", classes="toggle toggle-thought", markup=False)
        self.text = Static(_one_line(thought, 100), classes="thought-text", markup=False)
        self.text.full_text = thought
        self.text.expanded = False
        super().__init__(
            self.toggle,
            Static("✻", classes="thought-prefix", markup=False),
            self.text,
            classes="thought-row",
        )

    def set_text(self, thought: str) -> None:
        self.full_text = thought
        self.text.full_text = thought
        self.text.update(thought if self.expanded else _one_line(thought, 100))

    def toggle_expanded(self) -> bool:
        self.expanded = not self.expanded
        self.text.expanded = self.expanded
        self.text.update(self.full_text if self.expanded else _one_line(self.full_text, 100))
        self.toggle.update("−" if self.expanded else "+")
        return self.expanded

    def action_toggle(self) -> None:
        self.toggle_expanded()


class ProgressRow(Horizontal):
    """A short, always-visible progress note chosen by the model.

    Detailed reasoning and tool output remain collapsible. This row is the
    model speaking to the user in the middle of a turn, not a raw thought.
    """

    def __init__(self, text: str) -> None:
        super().__init__(
            Static("✦", classes="progress-spark", markup=False),
            Static(text, classes="progress-text", markup=False),
            classes="progress-row",
        )


class WaitRow(Horizontal):
    """A quiet heartbeat shown only while the model has been silent."""

    def __init__(self) -> None:
        self.text = Static("", classes="wait-text", markup=False)
        super().__init__(self.text, classes="wait-row")

    def update_elapsed(self, seconds: int, last: str = "", *, model_wait: bool = False) -> None:
        if last.startswith(("Retrying model", "Stopping")):
            label = _one_line(last, 70) + " · Esc to stop"
        elif model_wait:
            label = f"No new model output · {seconds}s · Esc to stop"
            if last.startswith("Receiving "):
                label += f" · last: {_one_line(last, 60)}"
        else:
            label = f"still working · {seconds}s"
            if last:
                label += f" · {_one_line(last, 70)}"
            label += " · Esc to stop"
        self.text.update(label)


class AnswerBlock(Vertical):
    """Keep live prose and settled Markdown at the same reading origin."""

    def __init__(self, answer: str | Static) -> None:
        super().__init__(
            LazyMarkdown(answer, classes="answer") if isinstance(answer, str) else answer,
            classes="answer-row",
        )

    def settle(self, answer: str, preview: Static,
               after_layout: Callable[[], None]) -> None:
        """Render Markdown off-screen, then swap it into the existing row."""
        async def swap() -> None:
            if not self.is_attached:
                return
            markdown = LazyMarkdown(answer, classes="answer")
            markdown.display = False
            await self.mount(markdown)
            # Markdown renders its constructor source on mount. Only parse
            # again if that mount did not complete for some reason.
            if markdown.source != answer:
                await markdown.update(answer)
            if self.is_attached:
                with self.app.batch_update():
                    preview.display = False
                    markdown.display = True
                    preview.remove()
                after_layout()

        self.call_after_refresh(swap)


CATEGORY_LABELS = {
    "thought": ("thought", "thoughts"),
    "command": ("command", "commands"),
    "edit": ("edit", "edits"),
    "read": ("read", "reads"),
    "web": ("web call", "web calls"),
    "task": ("task", "tasks"),
    "verify": ("check", "checks"),
    "other": ("action", "actions"),
}

_TOOL_CATEGORIES = {
    "terminal": "command", "process": "command",
    "write_file": "edit", "patch": "edit", "edit": "edit",
    "apply_patch": "edit",
    "read_file": "read", "list_directory": "read", "glob": "read",
    "grep": "read", "ast_diagnostics": "read", "ast_references": "read",
    "ast_symbols": "read", "project_context": "read",
    "session_search": "read",
    "web_search": "web", "web_fetch": "web", "webfetch": "web",
    "http_request": "web",
    "subagent": "task", "delegate_task": "task", "task": "task",
    "verify": "verify",
}


def activity_category(tool_name: str) -> str:
    return _TOOL_CATEGORIES.get(tool_name, "other")


class ActivityGroup(Vertical):
    """One collapsible run of thoughts and tool calls for a turn."""

    can_focus = True
    BINDINGS = [
        Binding("enter", "toggle", "Toggle", show=False),
        Binding("space", "toggle", "Toggle", show=False),
    ]

    def __init__(self) -> None:
        self.expanded = False
        self.counts: Counter[str] = Counter()
        self.errors = 0
        self.pending: list[tuple[object, str]] = []
        self.toggle = Static("▸", classes="activity-toggle", markup=False)
        self.summary = Static("", classes="activity-summary", markup=False)
        self.body = Vertical(classes="activity-body")
        super().__init__(
            Horizontal(self.toggle, self.summary, classes="activity-head"),
            self.body,
            classes="activity",
        )

    def add(self, widget, category: str) -> None:
        self.counts[category] += 1
        if self.body.is_mounted:
            self.body.mount(widget)
        else:
            # The group is still being attached to the transcript.
            self.pending.append((widget, category))
        self._refresh_summary()
        self._scroll()

    def mark_error(self) -> None:
        self.errors += 1
        self.add_class("has-errors")
        self._refresh_summary()

    def on_mount(self) -> None:
        for widget, _category in self.pending:
            self.body.mount(widget)
        self.pending.clear()
        self._refresh_summary()

    def _refresh_summary(self) -> None:
        text = Text(no_wrap=True, overflow="ellipsis")
        if self.errors:
            text.append(f"{self.errors} failed", style="bold")
        for category, (singular, plural) in CATEGORY_LABELS.items():
            count = self.counts.get(category, 0)
            if count:
                if text:
                    text.append(" · ")
                text.append(str(count), style="bold")
                text.append(f" {singular if count == 1 else plural}")
        self.summary.update(text)
        self.summary.tooltip = text.plain or None

    def _scroll(self) -> None:
        try:
            self.app._scroll_if_sticky()
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            pass

    def set_expanded(self, expanded: bool) -> None:
        self.expanded = bool(expanded)
        self.set_class(self.expanded, "expanded")
        self.toggle.update("▾" if self.expanded else "▸")
        # One activity toggle reveals the complete section: thoughts, tool
        # headers, and the tool outputs nested inside each card.
        for card in self.body.query(ToolCard):
            card.set_class(self.expanded, "expanded")
            card.tool_toggle.update("−" if self.expanded else "+")

    def toggle_expanded(self) -> bool:
        if not self.expanded:
            self.app._hold_transcript_position()
        self.set_expanded(not self.expanded)
        return self.expanded

    def action_toggle(self) -> None:
        self.toggle_expanded()


def format_tool_output(lines: list[str] | Text, is_error: bool = False) -> Text:
    """Render diff/shell lines with semantic colors instead of one flat block."""
    if isinstance(lines, Text):
        return lines
    text = Text()
    for index, line in enumerate(lines):
        value = str(line)
        if value.startswith(("+++", "---")):
            style = FAINT
        elif value.startswith("+"):
            style = SUCCESS
        elif value.startswith("-"):
            style = ERROR
        elif value.startswith("@@"):
            style = ACCENT
        elif value.lower().startswith(("exit ", "failed", "error")):
            style = ERROR if is_error or "0" not in value else DIM
        else:
            style = None
        if index:
            text.append("\n")
        text.append(value, style=style)
    return text


class ToolCard(Vertical):
    """One tool call with status, duration, and collapsible evidence."""

    can_focus = True
    BINDINGS = [
        Binding("enter", "toggle", "Toggle", show=False),
        Binding("space", "toggle", "Toggle", show=False),
    ]

    def __init__(self, name: str, head: Text) -> None:
        self.tool_name = name
        self.started = time.monotonic()
        self.duration = 0.0
        self.tool_toggle = Static("+", classes="toggle toggle-tool", markup=False)
        self.tool_head = Static(head, classes="tool-head", markup=False)
        self.tool_state = Static("running", classes="tool-state", markup=False)
        self.tool_gutter = Static("", classes="tool-gutter", markup=False)
        self.tool_output = Static("", classes="tool-output", markup=False)
        self.tool_row = Horizontal(self.tool_gutter, self.tool_output,
                                   classes="tool-output-row")
        super().__init__(
            Horizontal(self.tool_toggle, self.tool_head, self.tool_state,
                       classes="tool-head-row"),
            self.tool_row,
            classes="tool running",
        )

    def finish(self, head: Text, lines: list[str] | Text, is_error: bool,
               elapsed: float) -> None:
        self.duration = elapsed
        self.tool_head.update(head)
        self.tool_gutter.update("╰")
        self.tool_output.update(format_tool_output(lines, is_error))
        state = "failed" if is_error else ""
        self.tool_state.update(state)
        self.remove_class("running")
        self.add_class("error" if is_error else "ok")
        if is_error:
            self.add_class("expanded")
            self.tool_toggle.update("−")

    def toggle_expanded(self) -> bool:
        expanded = not self.has_class("expanded")
        self.set_class(expanded, "expanded")
        self.tool_toggle.update("−" if expanded else "+")
        return expanded

    def action_toggle(self) -> None:
        self.toggle_expanded()


ACTIVITY_TABS = ("agents", "shell", "tasks", "changes", "logs")
ACTIVITY_TAB_LABELS = {"agents": "Agents", "shell": "Shell",
                       "tasks": "Tasks", "changes": "Changes", "logs": "Logs"}


class ActivityTab(Static):
    """One focusable tab in the permanent bottom activity bar."""

    can_focus = True

    def __init__(self, tab: str, label: str) -> None:
        self.tab = tab
        super().__init__(label, id=f"activity-tab-{tab}",
                         classes="activity-tab", markup=False)


class ActivityBar(Horizontal):
    """Permanent bottom bar beneath the model/effort/context footer."""

    can_focus = True
    BINDINGS = [
        Binding("left", "activity_prev", "Previous tab", show=False),
        Binding("right", "activity_next", "Next tab", show=False),
        Binding("enter", "activity_toggle", "Toggle panel", show=False),
        Binding("space", "activity_toggle", "Toggle panel", show=False),
    ]

    def __init__(self) -> None:
        self.tabs: dict[str, ActivityTab] = {}
        self._counts: dict[str, int] = {
            tab: 0 for tab in ACTIVITY_TABS
        }
        self._active = "agents"
        self._is_open = False
        children = []
        for tab in ACTIVITY_TABS:
            widget = ActivityTab(tab, ACTIVITY_TAB_LABELS[tab])
            self.tabs[tab] = widget
            children.append(widget)
        super().__init__(*children, id="activity-bar")

    def on_resize(self, _event: Any) -> None:
        self._refresh_labels()

    def focus(self, *args: Any, **kwargs: Any):
        # Focusing the bar reveals it first: at idle the bar is hidden, and
        # Textual refuses focus on a display:none widget, which used to make
        # keyboard navigation unreachable until some activity appeared.
        app = self.app
        pin = getattr(app, "_pin_activity_bar", None)
        if callable(pin):
            pin()
        return super().focus(*args, **kwargs)

    def on_blur(self, event: Any) -> None:
        app = self.app
        unpin = getattr(app, "_unpin_activity_bar", None)
        if callable(unpin):
            unpin()

    def set_counts(self, counts: dict[str, int], active: str, is_open: bool) -> None:
        self._counts = {
            tab: int(counts.get(tab, 0)) for tab in ACTIVITY_TABS
        }
        self._active = active
        self._is_open = is_open
        for tab, widget in self.tabs.items():
            widget.set_class(tab == active, "active")
            widget.set_class(bool(is_open and tab == active), "open")
        self._refresh_labels()

    def _refresh_labels(self) -> None:
        """Keep every tab and count visible on narrow terminals."""
        labels = {
            tab: ACTIVITY_TAB_LABELS[tab] for tab in ACTIVITY_TABS
        }
        counts = self._counts
        texts = {
            tab: f"{labels[tab]} {counts.get(tab, 0)}"
            for tab in ACTIVITY_TABS
        }
        width = self.content_size.width or self.size.width
        total = sum(cell_len(text) for text in texts.values())
        spaced = True
        if width and total > width:
            spaced = False
            texts = {
                tab: f"{labels[tab]}{counts.get(tab, 0)}"
                for tab in ACTIVITY_TABS
            }
            total = sum(cell_len(text) for text in texts.values())
        # Shorten labels gradually, keeping the active tab readable longest.
        for minimum in (3, 2, 1):
            if not width or total <= width:
                break
            while total > width:
                candidates = [
                    tab for tab in ACTIVITY_TABS
                    if len(labels[tab]) > minimum
                ]
                if not candidates:
                    break
                idle = [tab for tab in candidates if tab != self._active]
                pool = idle or candidates
                longest = max(len(labels[tab]) for tab in pool)
                tab = next(
                    item for item in pool if len(labels[item]) == longest)
                labels[tab] = labels[tab][:-1]
                texts[tab] = (
                    f"{labels[tab]} {counts.get(tab, 0)}" if spaced
                    else f"{labels[tab]}{counts.get(tab, 0)}"
                )
                total = sum(cell_len(text) for text in texts.values())
        if not spaced and width and width - total >= len(ACTIVITY_TABS) - 1:
            # Spare room goes back into a gap between adjacent tabs.
            for tab in ACTIVITY_TABS[:-1]:
                texts[tab] += " "
        for tab, widget in self.tabs.items():
            text = texts[tab]
            if widget.render().plain != text:
                widget.update(text)
            widget.tooltip = f"{ACTIVITY_TAB_LABELS[tab]} {counts.get(tab, 0)}"

    def action_activity_prev(self) -> None:
        self.app.action_activity_cycle(-1)

    def action_activity_next(self) -> None:
        self.app.action_activity_cycle(1)

    def action_activity_toggle(self) -> None:
        self.app.action_activity_tab(getattr(self.app, "_activity_tab", "agents"))


class ActivityRow(Static):
    """One selectable row inside the activity inspection panel."""

    can_focus = True
    BINDINGS = [
        Binding("enter", "activity_select", "Select", show=False),
        Binding("space", "activity_select", "Select", show=False),
    ]

    def __init__(self, label: str, row_id: str, index: int) -> None:
        self.row_index = index
        super().__init__(label, id=row_id, classes="activity-row", markup=False)

    def action_activity_select(self) -> None:
        self.app.action_activity_activate(self.row_index)


class ActivityPanel(Vertical):
    """Collapsible inspection panel opened from the activity bar."""

    HINT_FULL = "↑↓ select · Enter opens subagent · Del cancels · Esc closes"
    HINT_COMPACT = "↑↓ select · Enter open · Del cancel · Esc close"
    HINT_TINY = "↑↓ · Enter · Del · Esc"

    can_focus = True
    BINDINGS = [
        Binding("escape", "activity_close", "Close panel", show=False, priority=True),
        Binding("enter", "activity_open", "Open selected", show=False, priority=True),
        Binding("delete", "activity_cancel", "Cancel selected", show=False, priority=True),
        Binding("up", "activity_move(-1)", "Previous item", show=False, priority=True),
        Binding("down", "activity_move(1)", "Next item", show=False, priority=True),
    ]

    def __init__(self) -> None:
        self.title = Static("", id="activity-title", markup=False)
        # Fixed pool: rows are updated in place, never remounted (mounting
        # replacements races Textual's async child removal).
        self.row_widgets = [ActivityRow("", f"activity-row-{index}", index)
                            for index in range(8)]
        for row in self.row_widgets:
            row.display = False
        self.rows = Vertical(*self.row_widgets, id="activity-rows")
        self.detail = Static("", id="activity-detail", markup=False)
        # Details get their own scrollable viewport: full text is retained,
        # the panel height stays bounded, and the mouse wheel scrolls it
        # independently of the row list.
        self.detail_box = VerticalScroll(self.detail, id="activity-detail-box")
        self._hint_text = self.HINT_FULL
        self.hint = Static(self.HINT_FULL, id="activity-hint", markup=False)
        self.hint.styles.height = "auto"
        self.hint.styles.text_wrap = "wrap"
        super().__init__(self.title, self.rows, self.detail_box, self.hint,
                         id="activity-panel")

    def on_mount(self) -> None:
        self._refresh_hint()

    def on_resize(self, _event: Any) -> None:
        self._refresh_hint()

    def _refresh_hint(self) -> None:
        width = self.content_size.width or self.size.width
        text = self.HINT_FULL
        if width and cell_len(text) > width:
            text = self.HINT_COMPACT
        if width and width < 18:
            text = self.HINT_TINY
        if text != self._hint_text:
            self._hint_text = text
            self.hint.update(text)
        self.hint.tooltip = self.HINT_FULL

    def action_activity_close(self) -> None:
        self.app.action_activity_close()

    def action_activity_cancel(self) -> None:
        self.app.action_cancel_activity()

    def action_activity_move(self, delta: int) -> None:
        self.app.action_activity_move(delta)

    def action_activity_open(self) -> None:
        self.app.action_activity_open_selected()


class Composer(TextArea):
    """Multiline prompt: Enter sends, Ctrl+J inserts a newline."""

    BINDINGS = [
        Binding("enter", "submit_prompt", "Send", show=False, priority=True),
        Binding("ctrl+j", "insert_newline", "Newline", show=False),
        Binding("shift+enter", "insert_newline", "Newline", show=False),
        Binding("alt+enter", "insert_newline", "Newline", show=False),
    ]

    async def _on_key(self, event) -> None:
        app = self.app
        if (event.key in {"question_mark", "?"}
                or getattr(event, "character", None) == "?") \
                and not self.text.strip() \
                and not isinstance(app.screen, ModalScreen):
            handler = getattr(app, "action_shortcuts", None)
            if callable(handler):
                handler()
                event.stop()
                return
        if (getattr(app, "_vim_mode", False)
                and getattr(app, "_vim_normal", False)
                and getattr(app, "_approval_event", None) is None
                and self._vim_key(event)):
            event.stop()
            try:
                event.prevent_default()
            except Exception:  # noqa: BLE001
                pass
            return
        await super()._on_key(event)

    def _vim_key(self, event) -> bool:
        app = self.app
        key = event.key
        lines = self.text.split("\n") if self.text else [""]
        row, col = self.cursor_location
        row = max(0, min(row, len(lines) - 1))
        line = lines[row]
        col = max(0, min(col, len(line)))
        if key == "i":
            app._vim_normal = False
            return True
        if key == "a":
            app._vim_normal = False
            self.cursor_location = (row, min(len(line), col + 1))
            return True
        if key == "o":
            self.text = self.text + ("\n" if self.text else "") + "\n"
            new_lines = self.text.split("\n")
            self.cursor_location = (len(new_lines) - 1, 0)
            app._vim_normal = False
            return True
        if key in {"h", "left"}:
            self.cursor_location = (row, max(0, col - 1))
            return True
        if key in {"l", "right"}:
            self.cursor_location = (row, min(len(line), col + 1))
            return True
        if key in {"j", "down"}:
            new_row = min(len(lines) - 1, row + 1)
            self.cursor_location = (new_row, min(col, len(lines[new_row])))
            return True
        if key in {"k", "up"}:
            new_row = max(0, row - 1)
            self.cursor_location = (new_row, min(col, len(lines[new_row])))
            return True
        if key in {"0", "home"}:
            self.cursor_location = (row, 0)
            return True
        if key in {"$", "end"}:
            self.cursor_location = (row, len(line))
            return True
        if key in {"w", "b"}:
            import re as _re
            positions = [m.start() for m in _re.finditer(r"\w+", line)]
            if key == "w":
                target = next((p for p in positions if p > col), len(line))
            else:
                target = next((p for p in reversed(positions) if p < col), 0)
            self.cursor_location = (row, target)
            return True
        if key in {"x", "delete"}:
            if line:
                new_line = line[:col] + line[col + 1:]
                lines[row] = new_line
                self.text = "\n".join(lines)
                self.cursor_location = (row, min(col, len(new_line)))
            return True
        if key == "G":
            last = len(lines) - 1
            self.cursor_location = (last, min(col, len(lines[last])))
            return True
        # Consume printable keys in normal mode so they never insert text;
        # leave control shortcuts (ctrl+p, ctrl+r, ...) to the app.
        if "+" in key or key in {"enter", "tab", "shift+tab", "escape",
                                  "pageup", "pagedown"}:
            return False
        return len(key) == 1 or key == "space"

    def action_submit_prompt(self) -> None:
        app = self.app
        handler = getattr(app, "_handle_text", None)
        if handler is None:
            return
        text = self.text.strip()
        self.text = ""
        handler(text)

    def action_insert_newline(self) -> None:
        self.insert("\n")

    @property
    def value(self) -> str:
        return self.text

    @value.setter
    def value(self, new: str) -> None:
        self.text = str(new or "")
        lines = self.text.split("\n")
        self.cursor_location = (len(lines) - 1, len(lines[-1]))

    @property
    def cursor_position(self) -> int:
        return self.cursor_location[1]

    @cursor_position.setter
    def cursor_position(self, index: int) -> None:
        self.cursor_location = (0, max(0, int(index)))
