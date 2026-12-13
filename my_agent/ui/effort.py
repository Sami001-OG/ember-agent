"""Inline reasoning-effort selector shown inside the main screen."""

from __future__ import annotations

from textual import events
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

# Below this width the horizontal tab strip cannot fit the mode tabs plus
# the supported levels, so the tabs reflow into a vertical list instead of
# clipping off-screen (see the ``narrow`` rules in tui.py).
NARROW_WIDTH = 60


class EffortBar(Vertical):
    """A focusable tab strip for the effort levels the provider accepts."""

    can_focus = True

    ALL_LEVELS = ("auto", "adaptive", "none", "minimal", "low", "medium",
                  "high", "xhigh", "max")

    def __init__(self) -> None:
        super().__init__(id="effort")
        self.levels: list[str] = []
        self.selected = 0
        self.current = "auto"
        self._note = ""
        self._built = False
        self._narrow = False

    def compose(self):
        yield Static("Reasoning effort", id="effort-title", markup=False)
        yield Horizontal(id="effort-tabs")
        yield Static("←/→ · Enter apply · Esc",
                     id="effort-hint", markup=False)

    def _title_text(self) -> str:
        title = f"Effort  ·  current: {self.current}"
        if self._note and not self._narrow:
            title += f"  ·  {self._note}"
        return title

    def _update_narrow(self, width: int) -> None:
        narrow = 0 < int(width or 0) < NARROW_WIDTH
        if narrow == self._narrow and self._built:
            return
        self._narrow = narrow
        self.set_class(narrow, "narrow")
        if self._built:
            self.query_one("#effort-title", Static).update(self._title_text())
            hint = ("↑↓ · Enter · Esc" if narrow
                    else "←/→ · Enter apply · Esc")
            self.query_one("#effort-hint", Static).update(hint)

    def on_resize(self, event: events.Resize) -> None:
        self._update_narrow(event.size.width)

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
        try:
            width = self.app.size.width
        except Exception:  # noqa: BLE001 - invoked before the app is ready
            width = 0
        # Force the title/hint refresh for the (possibly changed) width.
        self._narrow = not (0 < int(width or 0) < NARROW_WIDTH)
        self._update_narrow(width)
        for level in self.ALL_LEVELS:
            tab = self.query_one(f"#effort-tab-{level}", Static)
            tab.display = level in levels
        self.levels = levels
        self.current = current if current in levels else levels[0]
        self.selected = levels.index(self.current)
        for level in self.ALL_LEVELS:
            tab = self.query_one(f"#effort-tab-{level}", Static)
            tab.set_class(level == self.current, "selected")
        self.query_one("#effort-title", Static).update(self._title_text())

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
