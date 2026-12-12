"""Modal diff viewer for the TUI."""

from __future__ import annotations

from rich.text import Text
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from .theme import ACCENT, DIM, ERROR, FAINT, SUCCESS



class DiffScreen(ModalScreen):
    BINDINGS = [Binding("escape", "close", "Close")]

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

    def __init__(self, sections: dict[str, str], title: str = "changes") -> None:
        super().__init__()
        self.sections = sections or {}
        self.title_text = title
        self.current = next(iter(self.sections), "")
        self.paths: dict[str, str] = {
            f"file-{index}": path for index, path in enumerate(self.sections)
        }

    def compose(self):
        with Vertical(id="diff-shell"):
            yield Static(f"  ── {self.title_text} ──", id="diff-title", markup=False)
            with Horizontal(id="diff-body"):
                with VerticalScroll(id="diff-list"):
                    for button_id, path in self.paths.items():
                        yield Button(path or "(diff)", id=button_id)
                    yield Button("Close", id="close-diff", variant="error")
                with VerticalScroll(id="diff-pane"):
                    yield Static(self._text(), id="diff-text", markup=False)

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

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if button_id == "close-diff":
            self.action_close()
        elif button_id in self.paths:
            self.current = self.paths[button_id]
            self.query_one("#diff-text", Static).update(self._text())

    def action_close(self) -> None:
        self.dismiss(None)
