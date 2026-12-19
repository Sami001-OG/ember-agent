"""Filterable command palette (OpenCode Ctrl+P / Hermes palette)."""

from __future__ import annotations

from collections.abc import Callable

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from .theme import COMMAND_HELP


def _picker_label(label: str, detail: str, secondary: str) -> Text:
    row = Text(no_wrap=True, overflow="ellipsis")
    name, space, arguments = label.partition(" ") if label.startswith("/") else (label, "", "")
    row.append(name)
    if arguments:
        row.append(space + arguments, style=f"not bold {secondary}")
    if detail:
        row.append(f"  ·  {detail}", style=f"not bold {secondary}")
    return row


class SelectionListView(VerticalScroll):
    """Keep the highlighted row in view as the list gains or loses space."""

    def on_resize(self, event: events.Resize) -> None:
        for row in self.query(".selected"):
            self.scroll_to_widget(row, animate=False, immediate=True)


class _ListScreen(ModalScreen[str]):
    """Reserve space for the selection and keyboard guide, even on mobile."""

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.height < 20, "compact")
        self._update_hint(event.size.width)

    def _update_hint(self, width: int) -> None:
        raise NotImplementedError

    def _fit_list(self, shell: str, count: int, *, searchable: bool) -> None:
        # Budget for borders, title, hint, and (when present) a search field.
        # Use the unfiltered count so the dialog stays still while typing.
        compact = self.has_class("compact")
        chrome = 4 if compact else 8
        if searchable:
            chrome += 1 if compact else 2
        self.query_one(shell).styles.max_height = chrome + min(16, max(2, count))

    @property
    def _secondary(self) -> str:
        theme = self.app.current_theme
        return theme.variables.get("secondary-text", theme.foreground)


class CommandPaletteScreen(_ListScreen):
    DEFAULT_CSS = """
    CommandPaletteScreen { align: center middle; background: $background 70%; }
    #palette {
        width: 74;
        max-width: 94%;
        height: 82%;
        max-height: 26;
        background: $surface;
        border: round $primary 45%;
        padding: 1 2;
    }
    #palette-title { height: 1; color: $primary; text-style: bold; }
    #palette-filter {
        height: 1;
        margin: 1 0;
        border-bottom: solid $panel;
    }
    #palette-list { height: 1fr; margin: 1 0; scrollbar-size-vertical: 1; }
    CommandPaletteScreen.compact #palette { padding: 0 1; }
    CommandPaletteScreen.compact #palette-filter, CommandPaletteScreen.compact #palette-list {
        margin: 0;
    }
    .palette-row {
        height: 1; padding: 0 1; color: $foreground;
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    .palette-row.selected {
        background: $panel;
        color: $primary;
        border-left: solid $primary;
        padding-left: 0;
        text-style: bold;
    }
    #palette-hint { height: 1; color: $text-muted; text-align: right; }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Close"),
        Binding("up", "move(-1)", "Up", show=False, priority=True),
        Binding("down", "move(1)", "Down", show=False, priority=True),
        Binding("enter", "choose", "Run", show=False, priority=True),
    ]

    def __init__(self, extra: list[tuple[str, str]] | None = None,
                 actions: list[tuple[str, str]] | None = None) -> None:
        super().__init__()
        self.extra = extra or []
        self.actions = actions or []
        self.rows: list[tuple[str, str]] = []
        self.selected = 0

    _CATEGORY_HINTS = (
        ("session", ("new", "clear", "sessions", "resume", "tab", "fork",
                     "rename", "name", "title", "save", "export", "timeline")),
        ("model", ("model", "models", "effort", "think", "fast", "mode",
                   "plan", "build", "agent", "agents", "connect",
                   "disconnect", "custom-model", "theme", "statusline",
                   "footer", "mini", "vim", "keymap", "editor")),
        ("work", ("diff", "undo", "redo", "rewind", "stash", "queue", "goal",
                  "task", "bg", "worktree", "trajectory", "review", "format",
                  "init", "context", "compact", "usage", "stats", "insights")),
        ("tools", ("tools", "skills", "skill", "mcp", "plugins", "toolsets",
                   "reload", "harness", "memory", "images", "attach", "jobs",
                   "activities", "activity", "logs", "search", "copy",
                   "feedback", "debug", "config", "timeout")),
    )

    @classmethod
    def _category(cls, value: str) -> str:
        name = value.split(" ", 1)[0].lstrip("/").lower()
        for category, names in cls._CATEGORY_HINTS:
            if name in names:
                return category
        return "other" if not value.startswith("action:") else "action"

    @staticmethod
    def _display(value: str) -> str:
        if value.startswith("action:"):
            return "action · " + value.split(":", 1)[1].replace("_", " ")
        return value

    def compose(self):
        with Vertical(id="palette"):
            yield Static("◆  Command palette", id="palette-title", markup=False)
            yield Input(placeholder="Search commands…", id="palette-filter", compact=True)
            yield SelectionListView(id="palette-list")
            yield Static(id="palette-hint")

    def on_mount(self) -> None:
        self._filter("")
        self.query_one("#palette-filter", Input).focus()

    def _filter(self, query: str) -> None:
        needle = query.strip().lstrip("/").lower()
        entries = ([(cmd, desc) for cmd, desc in list(COMMAND_HELP) + self.extra]
                   + [("action:" + method, desc)
                      for method, desc in self.actions])
        if needle:
            def searchable(entry):
                value, desc = entry
                return f"{self._display(value)} {desc} {self._category(value)}".lower()
            matched = [(value, desc) for value, desc in entries
                       if needle in searchable((value, desc))]
            if not matched:
                # Fuzzy fallback only when no direct substring matches, so
                # precise filtering (e.g. custom /demo) stays predictable.
                matched = [(value, desc) for value, desc in entries
                           if _fuzzy(needle, searchable((value, desc)))]
            def rank(entry):
                value = entry[0]
                shown = self._display(value).lower()
                name = shown.split(" ", 1)[0].lstrip("/")
                return (not name.startswith(needle),
                        name != needle,
                        needle not in name,
                        needle not in shown,
                        len(shown))
            matched.sort(key=rank)
            self.rows = matched
        else:
            self.rows = entries
        self.selected = max(0, min(self.selected, max(0, len(self.rows) - 1)))
        view = self.query_one("#palette-list", VerticalScroll)
        view.remove_children()
        if not self.rows:
            view.mount(Static("No matches. Try a shorter search.", markup=False))
        secondary = self._secondary
        for index, (cmd, desc) in enumerate(self.rows):
            display = self._display(cmd)
            category = self._category(cmd)
            row = Static(_picker_label(display, f"{category} · {desc}", secondary),
                         classes="palette-row", markup=False)
            if index == self.selected:
                row.add_class("selected")
            view.mount(row)
        if self.selected < len(view.children):
            view.scroll_to_widget(view.children[self.selected], animate=False)
        self._update_hint(self.app.size.width)

    def _update_hint(self, width: int) -> None:
        hint = "↑↓ select · Enter run · Esc close" if self.rows else "Esc close"
        if width < 52:
            hint = "↑↓ · Enter · Esc" if self.rows else "Esc close"
        self.query_one("#palette-hint", Static).update(f"{len(self.rows)}  ·  {hint}")

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        self.selected = 0
        self._filter(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.action_choose()

    def action_move(self, delta: int) -> None:
        if not self.rows:
            return
        self.selected = (self.selected + delta) % len(self.rows)
        self._filter(self.query_one("#palette-filter", Input).value)

    def action_choose(self) -> None:
        if self.rows:
            self.dismiss(self.rows[self.selected][0].split()[0])

    def action_cancel(self) -> None:
        self.dismiss("")


def _fuzzy(query: str, text: str) -> bool:
    query = query.strip().lower()
    if not query:
        return True
    text = text.lower()
    if query in text:
        return True
    position = 0
    for char in query:
        position = text.find(char, position)
        if position < 0:
            return False
        position += 1
    return True


class PickerScreen(_ListScreen):
    """Generic fuzzy picker used for models, agents and sessions."""

    DEFAULT_CSS = """
    PickerScreen { align: center middle; background: $background 70%; }
    #picker {
        width: 82; max-width: 95%; height: 82%; max-height: 26;
        background: $surface; border: round $primary 45%; padding: 1 2;
    }
    #picker-title { height: 1; color: $primary; text-style: bold; }
    #picker-filter { height: 1; margin: 1 0; border-bottom: solid $panel; }
    #picker-list { height: 1fr; margin: 1 0; scrollbar-size-vertical: 1; }
    PickerScreen.compact #picker { padding: 0 1; }
    PickerScreen.compact #picker-filter, PickerScreen.compact #picker-list { margin: 0; }
    .picker-row {
        height: 1; padding: 0 1; color: $foreground;
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    .picker-row.selected {
        background: $panel;
        color: $primary;
        border-left: solid $primary;
        padding-left: 0;
        text-style: bold;
    }
    #picker-hint { height: 1; color: $text-muted; text-align: right; }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Close"),
        Binding("up", "move(-1)", "Up", show=False, priority=True),
        Binding("down", "move(1)", "Down", show=False, priority=True),
        Binding("enter", "choose", "Select", show=False, priority=True),
    ]

    def __init__(self, title: str = "select",
                 items: list[tuple[str, str]] | None = None,
                 initial_query: str = "",
                 label_for: Callable[[str], str] | None = None,
                 *, empty_text: str = "No options available",
                 on_highlight: Callable[[str], None] | None = None) -> None:
        super().__init__()
        self.title_text = title
        self.items: list[tuple[str, str]] = list(items or [])
        self.rows: list[tuple[str, str]] = []
        self.selected = 0
        self.initial_query = initial_query
        self.label_for = label_for
        self.empty_text = empty_text
        self.on_highlight = on_highlight

    def compose(self):
        with Vertical(id="picker"):
            title = self.title_text[:1].upper() + self.title_text[1:]
            yield Static(Text(f"◆  {title}", style="bold"),
                         id="picker-title", markup=False)
            yield Input(placeholder="Type to filter…", id="picker-filter", compact=True)
            yield SelectionListView(id="picker-list")
            yield Static(id="picker-hint")

    def on_mount(self) -> None:
        self._fit_width()
        field = self.query_one("#picker-filter", Input)
        field.value = self.initial_query
        self._filter(self.initial_query)
        field.focus()

    def set_items(self, items: list[tuple[str, str]]) -> None:
        self.items = items
        self._fit_width()
        self._filter(self.query_one("#picker-filter", Input).value)

    def _fit_width(self) -> None:
        # Include the row padding, divider, scrollbar and dialog frame.
        width = max(54, cell_len(self.title_text) + 9, cell_len(self.empty_text) + 6)
        for key, detail in self.items:
            label = self.label_for(key) if self.label_for else key
            width = max(width, cell_len(label) + (5 + cell_len(detail) if detail else 0) + 9)
            if width >= 82:
                break
        self.query_one("#picker").styles.width = min(82, width)

    def _filter(self, query: str) -> None:
        self.rows = [(item_id, detail) for item_id, detail in self.items
                     if _fuzzy(query, f"{item_id} {detail}")
                     or (self.label_for is not None
                         and _fuzzy(query, f"{self.label_for(item_id)} {detail}"))]
        self.selected = max(0, min(self.selected, max(0, len(self.rows) - 1)))
        view = self.query_one("#picker-list", VerticalScroll)
        view.remove_children()
        widgets = []
        secondary = self._secondary
        for index, (item_id, detail) in enumerate(self.rows):
            label = self.label_for(item_id) if self.label_for else item_id
            row = Static(_picker_label(label, detail, secondary), classes="picker-row", markup=False)
            if index == self.selected:
                row.add_class("selected")
            widgets.append(row)
        if not widgets:
            widgets.append(Static("No matches" if self.items else self.empty_text,
                                  markup=False))
        view.mount_all(widgets)
        if self.rows:
            self.call_after_refresh(view.scroll_to_widget, widgets[self.selected],
                                    animate=False)
        self._update_hint(self.app.size.width)

    def _update_hint(self, width: int) -> None:
        self._fit_list("#picker", len(self.items), searchable=True)
        hint = ("↑↓ · Enter · Esc" if width < 58
                else "↑↓ select · Enter choose · Esc close")
        self.query_one("#picker-hint", Static).update(f"{len(self.rows)}  ·  {hint}")

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        self.selected = 0
        self._filter(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.action_choose()

    def action_move(self, delta: int) -> None:
        if not self.rows:
            return
        view = self.query_one("#picker-list", VerticalScroll)
        previous = self.selected
        self.selected = (previous + delta) % len(self.rows)
        if self.selected >= len(view.children) or previous >= len(view.children):
            return
        view.children[previous].remove_class("selected")
        row = view.children[self.selected]
        row.add_class("selected")
        view.scroll_to_widget(row, animate=False)
        if self.on_highlight is not None and self.rows:
            try:
                self.on_highlight(self.rows[self.selected][0])
            except Exception:  # noqa: BLE001
                pass

    def action_choose(self) -> None:
        if self.rows:
            self.dismiss(self.rows[self.selected][0])

    def on_click(self, event: events.Click) -> None:
        row = event.widget
        if row is not None and row.has_class("picker-row"):
            index = list(self.query_one("#picker-list").children).index(row)
            if index < len(self.rows):
                self.selected = index
                self.action_choose()
                event.stop()

    def action_cancel(self) -> None:
        self.dismiss("")


class InputScreen(ModalScreen[str]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]
    """Single-field prompt used by transcript search."""

    DEFAULT_CSS = """
    InputScreen { align: center middle; background: $background 70%; }
    #input-shell {
        width: 64; max-width: 92%; height: auto;
        background: $surface; border: round $primary 45%; padding: 1 2;
    }
    #modal-input { height: 1; }
    """

    def __init__(self, prompt: str = "Search", placeholder: str = "",
                 password: bool = False) -> None:
        super().__init__()
        self.prompt_text = prompt
        self.placeholder = placeholder
        self.password = password

    def compose(self):
        with Vertical(id="input-shell"):
            yield Static(self.prompt_text, markup=False)
            yield Input(placeholder=self.placeholder, id="modal-input",
                        password=self.password, compact=True)

    def on_mount(self) -> None:
        self.query_one("#modal-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.dismiss(event.value.strip())

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()

    def action_cancel(self) -> None:
        self.dismiss("")


class SessionDialogScreen(_ListScreen):
    """Manage sessions: open, new, rename or delete."""

    DEFAULT_CSS = """
    SessionDialogScreen { align: center middle; background: $background 70%; }
    #session-shell {
        width: 90; max-width: 96%; height: 84%; max-height: 22;
        background: $surface; border: round $primary 45%; padding: 1 2;
    }
    #session-list { height: 1fr; margin: 1 0; scrollbar-size-vertical: 1; }
    SessionDialogScreen.compact #session-shell { padding: 0 1; }
    SessionDialogScreen.compact #session-list { margin: 0; }
    #session-title { height: 1; color: $primary; text-style: bold; }
    .session-row {
        height: 1; padding: 0 1; color: $foreground;
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    .session-row.selected {
        background: $panel;
        color: $primary;
        border-left: solid $primary;
        padding-left: 0;
        text-style: bold;
    }
    #session-hint { height: 1; color: $text-muted; text-align: right; }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Close"),
        Binding("up", "move(-1)", "Up", show=False, priority=True),
        Binding("down", "move(1)", "Down", show=False, priority=True),
        Binding("enter", "open", "Open", show=False, priority=True),
        Binding("n", "new_session", "New", show=False),
        Binding("r", "rename", "Rename", show=False),
        Binding("d", "delete", "Delete", show=False),
    ]

    def __init__(self, rows: list[tuple[str, str, str]],
                 current: str = "", *, empty_text: str = "No saved sessions") -> None:
        super().__init__()
        self.entries = rows
        self.current = current
        self.selected = 0
        self.empty_text = empty_text

    def compose(self):
        with Vertical(id="session-shell"):
            yield Static("◆  Sessions", id="session-title", markup=False)
            yield SelectionListView(id="session-list")
            yield Static(id="session-hint", markup=False)

    def on_mount(self) -> None:
        self.selected = next((i for i, row in enumerate(self.entries)
                              if row[0] == self.current), 0)
        self._render_rows()

    def _update_hint(self, width: int) -> None:
        self._fit_list("#session-shell", len(self.entries), searchable=False)
        self.query_one("#session-hint", Static).update(
            "Enter · N · R · D" if width < 50 else "Enter open · N new · R rename · D delete")

    def _render_rows(self) -> None:
        if self.entries:
            self.selected %= len(self.entries)
        view = self.query_one("#session-list", VerticalScroll)
        view.remove_children()
        widgets = []
        secondary = self._secondary
        for index, (sid, title, messages) in enumerate(self.entries):
            marker = "• " if sid == self.current else "  "
            label = _picker_label(marker + (title or sid), f"{sid} · {messages}", secondary)
            row = Static(label, classes="session-row", markup=False)
            if index == self.selected:
                row.add_class("selected")
            widgets.append(row)
        if not widgets:
            widgets.append(Static(self.empty_text, markup=False))
        view.mount_all(widgets)
        if self.entries:
            self.call_after_refresh(view.scroll_to_widget, widgets[self.selected],
                                    animate=False)

    def _current_id(self) -> str:
        return self.entries[self.selected][0] if self.entries else ""

    def action_move(self, delta: int) -> None:
        if self.entries:
            previous = self.selected
            self.selected = (self.selected + delta) % len(self.entries)
            view = self.query_one("#session-list", VerticalScroll)
            view.children[previous].remove_class("selected")
            row = view.children[self.selected]
            row.add_class("selected")
            view.scroll_to_widget(row, animate=False)

    def action_open(self) -> None:
        if self._current_id():
            self.dismiss(f"open:{self._current_id()}")

    def on_click(self, event: events.Click) -> None:
        row = event.widget
        if row is not None and row.has_class("session-row"):
            self.selected = list(self.query_one("#session-list").children).index(row)
            self.action_open()
            event.stop()

    def action_new_session(self) -> None:
        self.dismiss("new:")

    def action_rename(self) -> None:
        if self._current_id():
            self.dismiss(f"rename:{self._current_id()}")

    def action_delete(self) -> None:
        if self._current_id():
            self.dismiss(f"delete:{self._current_id()}")

    def action_cancel(self) -> None:
        self.dismiss("")
