"""Readable verification evidence modal for the TUI."""

from __future__ import annotations

from rich.text import Text
from textual import events
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Static


class VerificationScreen(ModalScreen[None]):
    """A calm, scrollable summary of the last turn's acceptance evidence."""

    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("q", "close", "Close"),
    ]

    DEFAULT_CSS = """
    VerificationScreen { align: center middle; background: $background 78%; }
    #verification-shell {
        width: 88;
        max-width: 96%;
        height: auto;
        padding: 1 2;
        background: $surface;
        border: round $primary 45%;
    }
    #verification-title { height: 1; text-style: bold; color: $primary; }
    #verification-body { height: auto; margin-top: 1; scrollbar-size-vertical: 1; }
    VerificationScreen.compact #verification-shell { padding: 0 1; }
    #verification-hint { height: 1; color: $secondary-text; text-align: right; }
    """

    def __init__(self, result: dict) -> None:
        super().__init__()
        self.result = result or {}

    def on_resize(self, event: events.Resize) -> None:
        compact = event.size.height < 20
        self.set_class(compact, "compact")
        chrome = 5 if compact else 7
        self.query_one("#verification-body").styles.max_height = max(
            1, min(28, event.size.height - chrome - 2))

    def _verdict(self) -> tuple[str, str]:
        theme = self.app.current_theme
        outcome = self.result.get("outcome")
        if outcome in {"error", "verification_failed"}:
            return "FAILED", theme.error
        if outcome in {"blocked", "incomplete", "timeout", "cancelled"}:
            return str(outcome or "incomplete").upper(), theme.warning
        if self.result.get("verification") == "passed":
            return "VERIFIED", theme.success
        return "UNVERIFIED", theme.warning

    def _body(self) -> Text:
        text = Text()
        theme = self.app.current_theme
        detail = theme.variables["secondary-text"]
        muted = theme.variables["muted"]
        verdict, color = self._verdict()
        text.append(verdict, style=f"bold {color}")
        outcome = str(self.result.get("outcome") or "unknown")
        if outcome.upper() != verdict:
            text.append(f"  ·  {outcome}", style=detail)
        if self.result.get("duration") is not None:
            text.append(f"  ·  {float(self.result['duration']):.1f}s", style=detail)
        if self.result.get("tokens") is not None:
            text.append(f"  ·  {int(self.result['tokens']):,} tokens", style=detail)
        if self.result.get("cost") is not None:
            text.append(f"  ·  ${float(self.result['cost']):.6f}", style=detail)
        text.append("\n\n")

        requirements = self.result.get("requirements") or []
        text.append("Acceptance criteria", style=f"bold {theme.primary}")
        text.append("\n")
        if requirements:
            for item in requirements:
                name = str(item.get("name") or "requirement")
                evidence = str(item.get("evidence") or "recorded")
                satisfied = evidence not in {"missing", "unverified"} and not \
                    evidence.startswith(("missing", "unverified", "prose requirement"))
                text.append("  ✓ " if satisfied else "  ✕ ",
                            style=theme.success if satisfied else theme.warning)
                text.append(name, style=theme.foreground)
                text.append(f"  ·  {evidence}", style=detail)
                text.append("\n")
        else:
            text.append("  No pinned requirements recorded\n", style=muted)

        checks = self.result.get("checks") or []
        text.append("\nChecks", style=f"bold {theme.primary}")
        text.append("\n")
        if not checks:
            text.append("  No project verification checks recorded\n", style=muted)
        for check in checks:
            passed = bool(check.get("passed"))
            command = str(check.get("command") or "project check")
            text.append("  ✓ " if passed else "  ✕ ",
                        style=theme.success if passed else theme.error)
            text.append(command, style=f"bold {theme.foreground}")
            text.append(f"  ·  exit {check.get('exit_code', '?')}",
                        style=muted if passed else theme.error)
            text.append("\n")
            output = str(check.get("output") or "").strip()
            if output:
                for line in output.splitlines()[:12]:
                    text.append("    " + line[:180] + "\n", style=detail)
                if len(output.splitlines()) > 12:
                    text.append(
                        f"    … {len(output.splitlines()) - 12} more lines\n",
                        style=muted)
        return text

    def compose(self):
        with Vertical(id="verification-shell"):
            yield Static("◆  Verification evidence", id="verification-title", markup=False)
            with VerticalScroll(id="verification-body"):
                yield Static(self._body(), markup=False)
            yield Static("Esc / Q close", id="verification-hint",
                         markup=False)

    def action_close(self) -> None:
        self.dismiss(None)
