"""Readable verification evidence modal for the TUI."""

from __future__ import annotations

from rich.text import Text
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Static

from .theme import ACCENT, DIM, ERROR, FAINT, SUCCESS, TEXT, WARNING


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
        max-height: 86%;
        padding: 1 2;
        background: $surface;
        border: round $primary 45%;
    }
    #verification-title { height: 1; text-style: bold; color: $primary; }
    #verification-summary { height: auto; color: $foreground; }
    #verification-body { height: auto; max-height: 28; margin-top: 1; }
    #verification-hint { height: 1; color: $text-muted; text-align: right; }
    """

    def __init__(self, result: dict) -> None:
        super().__init__()
        self.result = result or {}

    def _verdict(self) -> tuple[str, str]:
        outcome = self.result.get("outcome")
        if outcome in {"error", "verification_failed"}:
            return "FAILED", ERROR
        if outcome in {"blocked", "incomplete", "timeout", "cancelled"}:
            return str(outcome or "incomplete").upper(), WARNING
        if self.result.get("verification") == "passed":
            return "VERIFIED", SUCCESS
        return "UNVERIFIED", WARNING

    def _body(self) -> Text:
        text = Text()
        verdict, color = self._verdict()
        text.append("  ", style=FAINT)
        text.append(verdict, style=f"bold {color}")
        text.append("  ·  ", style=FAINT)
        text.append(str(self.result.get("outcome") or "unknown"), style=DIM)
        if self.result.get("duration") is not None:
            text.append(f"  ·  {float(self.result['duration']):.1f}s", style=FAINT)
        if self.result.get("tokens") is not None:
            text.append(f"  ·  {int(self.result['tokens']):,} tokens", style=FAINT)
        if self.result.get("cost") is not None:
            text.append(f"  ·  ${float(self.result['cost']):.6f}", style=FAINT)
        text.append("\n\n")

        requirements = self.result.get("requirements") or []
        text.append("ACCEPTANCE", style=f"bold {ACCENT}")
        text.append("\n")
        if requirements:
            for item in requirements:
                name = str(item.get("name") or "requirement")
                evidence = str(item.get("evidence") or "recorded")
                satisfied = evidence not in {"missing", "unverified"} and not \
                    evidence.startswith(("missing", "unverified", "prose requirement"))
                text.append("  ✓ " if satisfied else "  ✕ ",
                            style=SUCCESS if satisfied else WARNING)
                text.append(name, style=TEXT)
                text.append(f"  ·  {evidence}", style=DIM)
                text.append("\n")
        else:
            text.append("  no pinned requirements recorded\n", style=FAINT)

        checks = self.result.get("checks") or []
        text.append("\nCHECKS", style=f"bold {ACCENT}")
        text.append("\n")
        if not checks:
            text.append("  no project verification checks recorded\n", style=FAINT)
        for check in checks:
            passed = bool(check.get("passed"))
            command = str(check.get("command") or "project check")
            text.append("  ✓ " if passed else "  ✕ ",
                        style=SUCCESS if passed else ERROR)
            text.append(command, style=TEXT)
            text.append(f"  ·  exit {check.get('exit_code', '?')}",
                        style=FAINT)
            text.append("\n")
            output = str(check.get("output") or "").strip()
            if output:
                for line in output.splitlines()[:12]:
                    text.append("    " + line[:180] + "\n", style=DIM)
                if len(output.splitlines()) > 12:
                    text.append(
                        f"    … {len(output.splitlines()) - 12} more lines\n",
                        style=FAINT)
        return text

    def compose(self):
        verdict, color = self._verdict()
        with Vertical(id="verification-shell"):
            yield Static(Text("◆  VERIFICATION EVIDENCE", style=f"bold {ACCENT}"),
                         id="verification-title", markup=False)
            yield Static(Text(verdict, style=f"bold {color}") + Text(
                "  ·  last turn", style=FAINT), id="verification-summary",
                markup=False)
            with VerticalScroll(id="verification-body"):
                yield Static(self._body(), markup=False)
            yield Static("esc / q close  ·  f7 quick checks", id="verification-hint",
                         markup=False)

    def action_close(self) -> None:
        self.dismiss(None)
