"""Inline reasoning-effort selector shown inside the main screen."""

from __future__ import annotations

from textual.containers import Horizontal, Vertical
from textual.widgets import Static


class EffortBar(Vertical):
    """A focusable tab strip for the effort levels the provider accepts."""

    can_focus = True

    ALL_LEVELS = ("auto", "none", "minimal", "low", "medium", "high",
                  "xhigh", "max")

    def __init__(self) -> None:
        super().__init__(id="effort")
        self.levels: list[str] = []
        self.selected = 0
        self.current = "auto"
        self._note = ""
        self._built = False

    def compose(self):
        yield Static("Reasoning effort", id="effort-title", markup=False)
        yield Horizontal(id="effort-tabs")
        yield Static("←/→ · Enter apply · Esc",
                     id="effort-hint", markup=False)

    def set_levels(self, levels: list[str], current: str,
                   note: str = "") -> None:
        self._note = note
        levels = list(dict.fromkeys(levels)) or ["auto"]
        if not self._built:
            view = self.query_one("#effort-tabs", Horizontal)
            for level in self.ALL_LEVELS:
                view.mount(Static(level, id=f"effort-tab-{level}",
                                  classes="effort-tab", markup=False))
            self._built = True
        for level in self.ALL_LEVELS:
            tab = self.query_one(f"#effort-tab-{level}", Static)
            tab.display = level in levels
        self.levels = levels
        self.current = current if current in levels else levels[0]
        self.selected = levels.index(self.current)
        for level in self.ALL_LEVELS:
            tab = self.query_one(f"#effort-tab-{level}", Static)
            tab.set_class(level == self.current, "selected")
        title = f"Effort  ·  current: {self.current}"
        if self._note:
            title += f"  ·  {self._note}"
        self.query_one("#effort-title", Static).update(title)

    def move(self, delta: int) -> None:
        if not self.levels:
            return
        self.selected = (self.selected + delta) % len(self.levels)
        for index, level in enumerate(self.levels):
            tab = self.query_one(f"#effort-tab-{level}", Static)
            tab.set_class(index == self.selected, "selected")

    @property
    def selected_value(self) -> str:
        return self.levels[self.selected] if self.levels else "auto"

    def show_bar(self) -> None:
        self.add_class("visible")

    def hide_bar(self) -> None:
        self.remove_class("visible")

    def on_key(self, event) -> None:
        app = self.app
        handler = getattr(app, "_effort_key", None)
        if handler is not None:
            handler(event)
