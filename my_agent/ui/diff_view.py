"""Modal diff viewer for the TUI."""

from __future__ import annotations

from rich.text import Text
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from .theme import ACCENT, DIM, ERROR, FAINT, SUCCESS


class DiffScreen(ModalScreen):
    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("q", "close", "Close"),
        Binding("left", "file(-1)", "Previous file", show=False),
        Binding("right", "file(1)", "Next file", show=False),
        Binding("s", "cycle_source", "Source", show=False),
        Binding("n", "toggle_noise", "Noise filter", show=False),
        Binding("pageup", "scroll(-1)", "Page up", show=False),
        Binding("pagedown", "scroll(1)", "Page down", show=False),
    ]

    DEFAULT_CSS = """
    DiffScreen { align: center middle; background: $background 75%; }
    #diff-shell {
        width: 92%; height: 85%;
        background: $surface; border: round $primary 45%; padding: 1 2;
    }
    #diff-title { height: 1; color: $primary; text-style: bold; }
    #diff-body { height: 1fr; }
    #diff-list { width: 29; height: 1fr; }
    #diff-list Button { width: 100%; text-align: left; }
    #diff-pane { width: 1fr; height: 1fr; padding: 0 1; }
    #diff-text { height: auto; color: $text-muted; }
    """

    _NOISY = (".lock", "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
              ".min.js", ".min.css", ".map", ".pyc")

    def __init__(self, sections: dict[str, str], title: str = "changes",
                 sources: dict[str, dict[str, str]] | None = None) -> None:
        super().__init__()
        self.sources: dict[str, dict[str, str]] = (
            {name: dict(files or {}) for name, files in (sources or {}).items()}
            if sources else {title: dict(sections or {})})
        if not self.sources:
            self.sources = {title: dict(sections or {})}
        self.title_text = title
        self.source_names = list(self.sources)
        self.source_index = 0
        self.noise_filter = False
        self.sections = self.sources[self.source_names[0]]
        self.current = ""
        self.paths: dict[str, str] = {}
        self._render_key: tuple | None = None
        self._max_files = max((len(files) for files in self.sources.values()),
                              default=0)
        self._buttons: dict[str, Button] = {}
        self._select_first()

    # -- internal state ------------------------------------------------ #
    def _visible(self) -> dict[str, str]:
        if not self.noise_filter:
            return self.sections
        return {path: diff for path, diff in self.sections.items()
                if not path.lower().endswith(self._NOISY)}

    def _select_first(self) -> None:
        visible = self._visible()
        if self.current not in visible:
            self.current = next(iter(visible), "")
        self.paths = {f"file-{index}": path
                      for index, path in enumerate(visible)}

    def _title(self) -> str:
        source = self.source_names[self.source_index]
        visible = self._visible()
        position = list(visible).index(self.current) + 1 if self.current in visible else 0
        suffix = " · filtered" if self.noise_filter else ""
        extra = f" · {source}" if len(self.source_names) > 1 else ""
        return f"  ── {self.title_text}{extra} · file {position}/{len(visible)}{suffix} ──"

    def compose(self):
        with Vertical(id="diff-shell"):
            yield Static(self._title(), id="diff-title", markup=False)
            with Horizontal(id="diff-body"):
                with VerticalScroll(id="diff-list"):
                    for index in range(max(1, self._max_files)):
                        button_id = f"file-{index}"
                        path = self.paths.get(button_id, "")
                        button = Button(path or "(diff)", id=button_id)
                        button.display = button_id in self.paths
                        yield button
                    yield Button("Close", id="close-diff", variant="error")
                with VerticalScroll(id="diff-pane"):
                    yield Static(self._text(), id="diff-text", markup=False)

    def on_mount(self) -> None:
        for index in range(max(1, self._max_files)):
            button_id = f"file-{index}"
            try:
                self._buttons[button_id] = self.query_one(f"#{button_id}", Button)
            except Exception:  # noqa: BLE001
                pass

    def _text(self) -> Text:
        body = self.sections.get(self.current, "")
        text = Text()
        if self.current:
            text.append(self.current, style=f"bold {ACCENT}")
            text.append("\n\n")
        for line in body.splitlines():
            if line.startswith(("+++", "---")):
                style = FAINT
            elif line.startswith("+"):
                style = SUCCESS
            elif line.startswith("-"):
                style = ERROR
            elif line.startswith("@@"):
                style = ACCENT
            elif line.startswith(("diff ", "index ")):
                style = DIM
            else:
                style = DIM
            text.append(line, style=style)
            text.append("\n")
        if not body:
            text.append("No changes.", style=FAINT)
        return text

    def _refresh_view(self) -> None:
        try:
            self.query_one("#diff-title", Static).update(self._title())
            self.query_one("#diff-text", Static).update(self._text())
        except Exception:  # noqa: BLE001
            return
        key = (self.source_index, self.noise_filter, tuple(self.paths.values()))
        if key == self._render_key:
            return
        self._render_key = key
        for index in range(max(1, self._max_files)):
            button_id = f"file-{index}"
            button = self._buttons.get(button_id)
            if button is None:
                continue
            path = self.paths.get(button_id)
            button.display = path is not None
            if path is not None:
                button.label = path or "(diff)"

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if button_id == "close-diff":
            self.action_close()
        elif button_id in self.paths:
            self.current = self.paths[button_id]
            self._refresh_view()

    def action_file(self, delta: int) -> None:
        visible = list(self._visible())
        if not visible:
            return
        index = visible.index(self.current) if self.current in visible else 0
        self.current = visible[(index + delta) % len(visible)]
        self._select_first()
        self._refresh_view()

    def action_cycle_source(self) -> None:
        if len(self.source_names) > 1:
            self.source_index = (self.source_index + 1) % len(self.source_names)
            self.sections = self.sources[self.source_names[self.source_index]]
            self.current = ""
            self._select_first()
            self._refresh_view()

    def action_toggle_noise(self) -> None:
        self.noise_filter = not self.noise_filter
        self._select_first()
        self._refresh_view()

    def action_scroll(self, delta: int) -> None:
        try:
            pane = self.query_one("#diff-pane", VerticalScroll)
        except Exception:  # noqa: BLE001
            return
        if delta < 0:
            pane.scroll_page_up(animate=False)
        else:
            pane.scroll_page_down(animate=False)

    def action_close(self) -> None:
        self.dismiss(None)
