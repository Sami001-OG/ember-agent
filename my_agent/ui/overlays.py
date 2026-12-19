"""Modal overlays: shortcuts, timeline, queue, diff viewer and themes."""

from __future__ import annotations

from rich.text import Text
from textual import events
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Static

from .theme import _one_line


class ShortcutsScreen(ModalScreen[None]):
    """Searchable keyboard shortcut reference (? or /help keys)."""

    BINDINGS = [
        Binding("escape", "close", "Close", priority=True),
        Binding("q", "close", "Close"),
    ]

    KEY_COLUMN = 16
    NARROW_WIDTH = 48

    DEFAULT_CSS = """
    ShortcutsScreen { align: center middle; background: $background 80%; }
    #shortcuts-shell {
        width: 86; max-width: 94%; height: 86%; max-height: 34;
        background: $surface; border: round $primary 45%; padding: 1 2;
    }
    #shortcuts-title { height: 1; color: $primary; text-style: bold; }
    #shortcuts-body {
        height: 1fr; margin-top: 1; scrollbar-size-vertical: 1;
        overflow-x: hidden;
    }
    .shortcut-row { width: 100%; height: auto; color: $foreground; }
    #shortcuts-hint {
        height: 1; color: $text-muted; text-align: right;
        text-wrap: nowrap; text-overflow: clip;
    }
    ShortcutsScreen.compact #shortcuts-shell { padding: 0 2; }
    ShortcutsScreen.compact #shortcuts-body { margin-top: 0; }
    """

    def __init__(self, rows: list[tuple[str, str]]) -> None:
        super().__init__()
        self.rows = list(rows)

    def compose(self):
        with Vertical(id="shortcuts-shell"):
            yield Static("◆  Keyboard shortcuts", id="shortcuts-title",
                         markup=False)
            yield VerticalScroll(id="shortcuts-body")
            yield Static("PgUp/PgDn scroll · Esc close", id="shortcuts-hint",
                         markup=False)

    def on_mount(self) -> None:
        body = self.query_one("#shortcuts-body", VerticalScroll)
        for _key, _action in self.rows:
            body.mount(Static("", markup=False, classes="shortcut-row"))
        self.call_after_refresh(self._render_rows)

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.height < 20, "compact")
        self.call_after_refresh(self._render_rows)

    def _render_rows(self) -> None:
        if not self.is_mounted:
            return
        body = self.query_one("#shortcuts-body", VerticalScroll)
        hint = self.query_one("#shortcuts-hint", Static)
        width = body.content_size.width or body.size.width
        if width <= 0:
            shell = min(86, int(self.app.size.width * 0.94))
            width = max(12, shell - 6)
        narrow = width < self.NARROW_WIDTH
        rows = list(body.children)
        for row, (key, action) in zip(rows, self.rows):
            if narrow:
                text = Text(no_wrap=False, overflow="fold")
                text.append(key, style="bold")
                text.append("\n")
                text.append(action)
            else:
                text = Text(no_wrap=True, overflow="ellipsis")
                text.append(f"{key:<{self.KEY_COLUMN}}", style="bold")
                text.append(action)
            row.update(text, layout=True)
        for label in ("PgUp/PgDn scroll · Esc close",
                      "PgUp/PgDn · Esc close", "Esc close", "Esc"):
            if width >= len(label):
                hint.update(Text(label, no_wrap=True), layout=False)
                break

    def action_close(self) -> None:
        self.dismiss(None)


class TimelineScreen(ModalScreen[str]):
    """Jump to or fork from a previous user turn."""

    BINDINGS = [
        Binding("escape", "cancel", "Close", priority=True),
        Binding("up", "move(-1)", "Previous", show=False, priority=True),
        Binding("down", "move(1)", "Next", show=False, priority=True),
        Binding("enter", "edit", "Edit prompt", show=False, priority=True),
        Binding("e", "edit", "Edit prompt", show=False),
        Binding("f", "fork", "Fork here", show=False),
    ]

    DEFAULT_CSS = """
    TimelineScreen { align: center middle; background: $background 80%; }
    #timeline-shell {
        width: 84; max-width: 94%; height: 78%; max-height: 26;
        background: $surface; border: round $primary 45%; padding: 1 2;
    }
    #timeline-title { height: 1; color: $primary; text-style: bold; }
    #timeline-list { height: 1fr; margin: 1 0; scrollbar-size-vertical: 1; }
    .timeline-row {
        height: auto; padding: 0 1; color: $foreground;
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    .timeline-row.selected {
        background: $panel; color: $primary;
        border-left: solid $primary; padding-left: 0; text-style: bold;
    }
    #timeline-hint { height: 1; color: $text-muted; text-align: right; }
    """

    def __init__(self, rows: list[tuple[int, str]]) -> None:
        super().__init__()
        self.entries = list(rows)
        self.selected = max(0, len(self.entries) - 1)

    def compose(self):
        with Vertical(id="timeline-shell"):
            yield Static("◆  Timeline — user turns", id="timeline-title",
                         markup=False)
            yield VerticalScroll(id="timeline-list")
            yield Static("↑↓ select · Enter edit prompt · F fork from here · Esc close",
                         id="timeline-hint", markup=False)

    def on_mount(self) -> None:
        self._render_rows()

    def _render_rows(self) -> None:
        view = self.query_one("#timeline-list", VerticalScroll)
        view.remove_children()
        if not self.entries:
            view.mount(Static("No user turns in this session.", markup=False))
            return
        for position, (index, prompt) in enumerate(self.entries):
            label = Text(no_wrap=True, overflow="ellipsis")
            label.append(f"{position + 1:>3}. ", style="bold")
            label.append(_one_line(prompt, 96))
            row = Static(label, markup=False, classes="timeline-row")
            if position == self.selected:
                row.add_class("selected")
            view.mount(row)
        self.call_after_refresh(
            view.scroll_to_widget, view.children[self.selected], animate=False)

    def on_click(self, event: events.Click) -> None:
        row = event.widget
        if row is not None and row.has_class("timeline-row"):
            children = list(self.query_one("#timeline-list").children)
            if row in children:
                self.selected = children.index(row)
                self._render_rows()

    def action_move(self, delta: int) -> None:
        if self.entries:
            self.selected = (self.selected + delta) % len(self.entries)
            self._render_rows()

    def action_edit(self) -> None:
        if self.entries:
            self.dismiss(f"edit:{self.entries[self.selected][0]}")

    def action_fork(self) -> None:
        if self.entries:
            self.dismiss(f"fork:{self.entries[self.selected][0]}")

    def action_cancel(self) -> None:
        self.dismiss("")


class QueueScreen(ModalScreen[str]):
    """Inspect queued prompts: edit or delete one without waiting."""

    BINDINGS = [
        Binding("escape", "cancel", "Close", priority=True),
        Binding("up", "move(-1)", "Previous", show=False, priority=True),
        Binding("down", "move(1)", "Next", show=False, priority=True),
        Binding("enter", "edit", "Edit", show=False, priority=True),
        Binding("e", "edit", "Edit", show=False),
        Binding("d", "delete", "Delete", show=False),
    ]

    DEFAULT_CSS = """
    QueueScreen { align: center middle; background: $background 80%; }
    #queue-shell {
        width: 78; max-width: 94%; height: auto; max-height: 22;
        background: $surface; border: round $primary 45%; padding: 1 2;
    }
    #queue-title { height: 1; color: $primary; text-style: bold; }
    #queue-list { height: 1fr; margin: 1 0; scrollbar-size-vertical: 1; }
    .queue-row {
        height: auto; padding: 0 1; color: $foreground;
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    .queue-row.selected {
        background: $panel; color: $primary;
        border-left: solid $primary; padding-left: 0; text-style: bold;
    }
    #queue-hint { height: 1; color: $text-muted; text-align: right; }
    """

    def __init__(self, items: list[str]) -> None:
        super().__init__()
        self.items = list(items)
        self.selected = 0

    def compose(self):
        with Vertical(id="queue-shell"):
            yield Static("◆  Queued prompts", id="queue-title", markup=False)
            yield VerticalScroll(id="queue-list")
            yield Static("↑↓ select · Enter edit · D delete · Esc close",
                         id="queue-hint", markup=False)

    def on_mount(self) -> None:
        self._render_rows()

    def _render_rows(self) -> None:
        view = self.query_one("#queue-list", VerticalScroll)
        view.remove_children()
        for position, prompt in enumerate(self.items):
            label = Text(no_wrap=True, overflow="ellipsis")
            label.append(f"{position + 1}. ", style="bold")
            label.append(_one_line(prompt, 90))
            row = Static(label, markup=False, classes="queue-row")
            if position == self.selected:
                row.add_class("selected")
            view.mount(row)
        if self.items:
            self.call_after_refresh(
                view.scroll_to_widget, view.children[self.selected],
                animate=False)

    def action_move(self, delta: int) -> None:
        if self.items:
            self.selected = (self.selected + delta) % len(self.items)
            self._render_rows()

    def action_edit(self) -> None:
        if self.items:
            self.dismiss(f"edit:{self.selected}")

    def action_delete(self) -> None:
        if self.items:
            self.dismiss(f"delete:{self.selected}")

    def action_cancel(self) -> None:
        self.dismiss("")
