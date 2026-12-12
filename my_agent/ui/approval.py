"""Inline permission bar and slash-command completion."""

from __future__ import annotations

from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.suggester import Suggester
from textual.widgets import Button, Input, Static, TextArea

from ..policy import INLINE_REVIEW_CHARS
from .theme import COMMANDS


class CommandSuggester(Suggester):
    """Inline ghost completion for slash commands."""

    def __init__(self) -> None:
        super().__init__(use_cache=False)

    async def get_suggestion(self, value: str) -> str | None:
        if not value.startswith("/") or " " in value:
            return None
        registry = getattr(self.app, "commands", None)
        names = registry.names() if registry is not None else COMMANDS
        for command in names:
            if command.startswith(value) and command != value:
                return command
        return None


def parse_permission(question: str) -> dict[str, str]:
    """Split the policy prompt into labelled fields for the inline bar."""
    lines = str(question or "").splitlines()
    title = "Permission required"
    meta = ""
    target = ""
    if lines and lines[0].startswith("Permission:"):
        title = lines.pop(0).split(":", 1)[1].strip() or title
    if lines and lines[0].startswith("Tool:"):
        meta = lines.pop(0).split(":", 1)[1].strip()
    if lines and lines[0].startswith("Target:"):
        target = lines.pop(0).split(":", 1)[1].strip()
    body = "\n".join(lines).strip()
    detail = body
    if body.startswith("Diff preview:"):
        rest = body.split(":", 1)[1].lstrip("\n")
        detail = rest.split("\n\n", 1)[0].strip()
        if not detail:
            detail = rest.strip()
    return {"title": title, "meta": meta, "target": target, "detail": detail}


class AnswerInput(Input):
    """Answer field that also navigates listed choices with the keyboard."""

    BINDINGS = [
        Binding("up", "previous_option", "Previous", show=False, priority=True),
        Binding("down", "next_option", "Next", show=False, priority=True),
        Binding("tab", "next_option", "Next", show=False, priority=True),
        Binding("shift+tab", "previous_option", "Previous", show=False,
                priority=True),
    ]

    def _bar(self):
        return self.parent if isinstance(self.parent, PermissionBar) else None

    def action_next_option(self) -> None:
        bar = self._bar()
        if bar is not None and bar.has_class("question"):
            bar.move_option(1)

    def action_previous_option(self) -> None:
        bar = self._bar()
        if bar is not None and bar.has_class("question"):
            bar.move_option(-1)

    async def action_submit(self) -> None:
        bar = self._bar()
        if (bar is not None and bar.has_class("question")
                and not self.value.strip() and bar.selected_option >= 0):
            app = self.app
            resolve = getattr(app, "_resolve_permission", None)
            if resolve is not None:
                resolve(bar.options[bar.selected_option])
                return
        await super().action_submit()


class ApprovalReviewScreen(ModalScreen[None]):
    """Inspect the entire request in pages without executing anything."""

    PAGE_SIZE = 8000
    BINDINGS = [
        Binding("escape", "close_review", "Back", priority=True),
        Binding("ctrl+left", "page(-1)", "Previous page", priority=True),
        Binding("ctrl+right", "page(1)", "Next page", priority=True),
    ]
    DEFAULT_CSS = """
    ApprovalReviewScreen { align: center middle; background: $background 75%; }
    #approval-review { width: 96%; max-width: 110; height: 94%;
                       padding: 0 1; border: round $primary; background: $surface; }
    #approval-review-title { height: 1; color: $primary; text-style: bold; }
    #approval-review-body { height: 1fr; border: none; }
    #approval-review-nav { height: 1; align-horizontal: center; }
    #approval-review-nav Button { height: 1; min-width: 5; margin: 0 1; border: none; }
    """

    def __init__(self, request: str) -> None:
        super().__init__()
        self.request = request
        self.page = 0
        self.page_count = max(1, (len(request) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)

    def _title(self) -> str:
        return f"Review arguments · {self.page + 1}/{self.page_count}"

    def _page(self) -> str:
        start = self.page * self.PAGE_SIZE
        return self.request[start:start + self.PAGE_SIZE]

    def compose(self):
        with Vertical(id="approval-review"):
            yield Static(self._title(), id="approval-review-title", markup=False)
            yield TextArea(self._page(), read_only=True, soft_wrap=True, id="approval-review-body")
            with Horizontal(id="approval-review-nav"):
                yield Button("← Prev", id="approval-review-prev")
                yield Button("Next →", id="approval-review-next")
                yield Button("Back", id="approval-review-back")

    def on_mount(self) -> None:
        self.query_one("#approval-review-body", TextArea).focus()
        self._update_nav()

    def _update_nav(self) -> None:
        self.query_one("#approval-review-prev", Button).disabled = self.page == 0
        self.query_one("#approval-review-next", Button).disabled = self.page + 1 == self.page_count

    def action_page(self, direction: int) -> None:
        page = min(max(self.page + direction, 0), self.page_count - 1)
        if page == self.page:
            return
        self.page = page
        self.query_one("#approval-review-title", Static).update(self._title())
        body = self.query_one("#approval-review-body", TextArea)
        body.load_text(self._page())
        body.focus()
        self._update_nav()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "approval-review-back":
            self.action_close_review()
        elif button == "approval-review-prev":
            self.action_page(-1)
        elif button == "approval-review-next":
            self.action_page(1)

    def action_close_review(self) -> None:
        self.dismiss(None)


class PermissionBar(Vertical):
    """Approval inside the transcript, with the tool and target spelled out."""

    can_focus = True

    def __init__(self) -> None:
        super().__init__(id="permission")
        self.question = ""
        self.detail_text = ""
        self.options: list[str] = []
        self.selected_option = -1
        self.needs_review = False

    def compose(self):
        yield Static("Permission required", id="permission-title", markup=False)
        yield Static("", id="permission-meta", markup=False)
        yield Static("", id="permission-target", markup=False)
        yield Static("", id="permission-detail", markup=False)
        yield Vertical(id="permission-options")
        with Horizontal(id="permission-actions"):
            yield Static("a Allow", id="permission-allow",
                         classes="permission-action", markup=False)
            yield Static("y Always", id="permission-always",
                         classes="permission-action", markup=False)
            yield Static("d Deny", id="permission-deny",
                         classes="permission-action", markup=False)
        yield AnswerInput(placeholder="Type your answer",
                          id="permission-json", compact=True)
        yield Static("a allow · y always · d deny · e edit",
                     id="permission-hint", markup=False)

    def set_request(self, question: str, limit: int = 900) -> None:
        parsed = parse_permission(question)
        self.question = question
        self.needs_review = len(question) > INLINE_REVIEW_CHARS
        self.options = []
        self.selected_option = -1
        self.detail_text = parsed["detail"][:limit]
        self.query_one("#permission-title", Static).update(
            f"Permission · {parsed['title']}")
        meta = parsed["meta"] or "review the request below"
        self.query_one("#permission-meta", Static).update(meta)
        target = parsed["target"]
        target_widget = self.query_one("#permission-target", Static)
        target_widget.display = bool(target)
        if target:
            target_widget.update(f"Target  {target}")
        detail = self.detail_text or "(no additional detail)"
        self.query_one("#permission-detail", Static).update(detail)
        self.query_one("#permission-options", Vertical).remove_children()
        self.query_one("#permission-json", Input).value = ""
        self.remove_class("editing")
        self.remove_class("question")
        self.query_one("#permission-json", Input).placeholder = "Edited JSON arguments"
        hint = ("v Review before approving · e edit" if self.needs_review else
                "v Review arguments · e edit")
        self.query_one("#permission-hint", Static).update(hint)

    def mark_review_opened(self) -> None:
        self.needs_review = False
        self.query_one("#permission-hint", Static).update("v Review arguments · e edit")

    def set_question(self, question: str,
                     options: list[str] | None = None) -> None:
        """A clarifying question, not a permission request."""
        self.question = question
        self.needs_review = False
        self.options = list(options or [])[:9]
        self.selected_option = -1
        self.detail_text = question[:900]
        self.add_class("question")
        self.remove_class("editing")
        self.query_one("#permission-title", Static).update("Ember asks")
        self.query_one("#permission-meta", Static).update("")
        self.query_one("#permission-target", Static).display = False
        detail = self.detail_text or "(empty question)"
        self.query_one("#permission-detail", Static).update(detail)
        option_view = self.query_one("#permission-options", Vertical)
        option_view.remove_children()
        for index, option in enumerate(self.options):
            option_view.mount(Static(f"  {index + 1}. {option}",
                                     id=f"permission-option-{index}",
                                     classes="permission-option", markup=False))
        field = self.query_one("#permission-json", Input)
        field.placeholder = "Type your answer"
        field.value = ""
        hint = "Enter send · Esc skip"
        if self.options:
            hint = "↑/↓ select · Enter choose · Esc skip"
        self.query_one("#permission-hint", Static).update(hint)

    def show_bar(self) -> None:
        self.add_class("visible")

    def hide_bar(self) -> None:
        self.remove_class("visible")
        self.remove_class("editing")
        self.remove_class("question")
        self.question = ""
        self.needs_review = False

    def start_edit(self) -> None:
        self.add_class("editing")
        field = self.query_one("#permission-json", Input)
        field.value = ""
        field.focus()

    def move_option(self, delta: int) -> None:
        if not self.options:
            return
        if self.selected_option < 0:
            self.selected_option = 0 if delta > 0 else len(self.options) - 1
        else:
            self.selected_option = (self.selected_option + delta) % len(self.options)
        for index in range(len(self.options)):
            option = self.query_one(f"#permission-option-{index}", Static)
            option.set_class(index == self.selected_option, "selected")

    def stop_edit(self) -> None:
        self.remove_class("editing")
        self.focus()

    def on_key(self, event) -> None:
        app = self.app
        handler = getattr(app, "_permission_key", None)
        if handler is not None:
            handler(event)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        app = self.app
        resolve = getattr(app, "_resolve_permission", None)
        if resolve is not None:
            value = event.value.strip()
            resolve(value if self.has_class("question") else (value or "d"))
