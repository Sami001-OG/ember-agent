"""Sequential dialog for adding a custom model endpoint."""

from __future__ import annotations

from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Static


class CustomModelWizard(ModalScreen[dict]):
    """Collect endpoint details one field at a time, then pick the API shape."""

    DEFAULT_CSS = """
    CustomModelWizard {
        align: center middle;
        background: $background 70%;
    }
    #wizard {
        width: 72;
        max-width: 94%;
        height: auto;
        background: $surface;
        border: round $primary 45%;
        padding: 1 2;
    }
    #wizard-prompt { height: auto; color: $primary; text-style: bold; }
    #wizard-hint { height: 1; color: $text-muted; margin-bottom: 1; }
    #wizard-input { height: 1; margin-bottom: 1; }
    #wizard-types { height: 3; display: none; align-horizontal: center; }
    #wizard-types Button { min-width: 16; margin: 0 1; }
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, derive_name: bool = False) -> None:
        super().__init__()
        self.derive_name = derive_name
        self.fields = (("base_url", "api_key") if derive_name
                       else ("name", "base_url", "api_key"))
        self.step = 0
        self.values: dict[str, str] = {
            "name": "", "base_url": "", "api_key": "", "kind": "openai",
        }
        total = len(self.fields) + (0 if derive_name else 1)
        labels = {
            "name": "Endpoint name",
            "base_url": "Base URL (OpenAI-compatible or Anthropic)",
            "api_key": "API key (hidden; Enter to skip)",
        }
        self.prompts = [f"{index}/{total}  {labels[field]}"
                        for index, field in enumerate(self.fields, 1)]

    def compose(self):
        with Vertical(id="wizard"):
            yield Static(self.prompts[0], id="wizard-prompt", markup=False)
            yield Static("Enter to continue · Esc to cancel", id="wizard-hint")
            yield Input(placeholder="Base URL", id="wizard-input", compact=True)
            with Horizontal(id="wizard-types"):
                yield Button("OpenAI-compatible", id="kind-openai", variant="primary")
                yield Button("Anthropic Messages", id="kind-anthropic")

    def on_mount(self) -> None:
        self.query_one("#wizard-input", Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        value = event.value.strip()
        key = self.fields[self.step]
        if key == "name":
            if not value:
                return
            self.values["name"] = value
        elif key == "base_url":
            if not value.startswith(("http://", "https://")):
                return
            self.values["base_url"] = value
            if self.derive_name and not self.values["name"]:
                from ..models import derive_provider_name
                self.values["name"] = derive_provider_name(value)
        elif key == "api_key":
            self.values["api_key"] = value
            if self.derive_name:
                self.values["kind"] = (
                    "anthropic" if "anthropic" in self.values["base_url"].lower()
                    else "openai")
                self.dismiss(self.values)
                return
            self._show_types()
            return
        self.step += 1
        field = self.query_one("#wizard-input", Input)
        field.value = ""
        next_key = self.fields[self.step]
        self.query_one("#wizard-prompt", Static).update(
            self.prompts[self.step])
        field.password = next_key == "api_key"
        field.placeholder = "API key" if next_key == "api_key" else "Base URL"
        field.focus()

    def _show_types(self) -> None:
        total = len(self.fields) + 1
        self.query_one("#wizard-prompt", Static).update(f"{total}/{total}  API type")
        self.query_one("#wizard-input", Input).display = False
        self.query_one("#wizard-types", Horizontal).display = True
        self.query_one("#kind-openai", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.values["kind"] = ("anthropic" if event.button.id == "kind-anthropic"
                               else "openai")
        self.dismiss(self.values)

    def action_cancel(self) -> None:
        self.dismiss({})
