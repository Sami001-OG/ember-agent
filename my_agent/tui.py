"""Ember's terminal UI: a compact status line, transcript, and composer."""


from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import difflib
import json
import os
import re
import threading
import time
from pathlib import Path
from dataclasses import dataclass, replace
from typing import Any, Callable

from rich import box
from rich.cells import cell_len, set_cell_size
from rich.table import Table
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import Button, Input, Markdown, Static
from textual.widgets._markdown import MarkdownFence as _BaseMarkdownFence

from .activity import AgentLineage
from .agents import AgentRegistry
from .config import ANSWER_CONTINUATION_CHAR_LIMIT, Config, load_config
from .context import ContextManager
from .graph import Agent, _progress_note
from .efforts import levels_for
from .llm import LLM, effort_support, sanitize_effort
from .auth import AuthStore
from .memory import Memory
from .models import ModelCatalog, model_label, probe_models, provider_label, provider_specs
from .policy import PolicyGate
from .pricing import cost_breakdown
from .safety import is_control, is_sensitive, scrub
from .session import Session
from .turn_presentation import completion_claim
from .turn_timing import finite_rate, receipt_rate

# --------------------------------------------------------------------------- #
# Shared UI components
# --------------------------------------------------------------------------- #

from .ui.approval import ApprovalReviewScreen, PermissionBar
from .ui.effort import EffortBar
from .ui.branding import FIRE_FRAMES, LANDING_WIDTH, landing_hero, run_flame
from .custom_commands import load_custom_commands
from .ui.commands import COMMAND_REGISTRY, HANDLERS
from .ui.events import HANDLERS as EVENT_HANDLERS
from .ui.widgets import (ActivityBar, ActivityGroup, ActivityPanel,
                         AnswerBlock, Composer, ProgressRow,
                         ThoughtRow, ToolCard, UserMessage, WaitRow,
                         activity_category)
from .ui.streaming import FRAME_INTERVAL, PREVIEW_LIMIT, LiveAnswer
from .ui.markdown_view import LazyMarkdown, LivePreview
from .ui.palette import (CommandPaletteScreen, InputScreen, PickerScreen,
                         SelectionListView, SessionDialogScreen)
from .ui.subagent_view import SubagentScreen
from .ui.overlays import QueueScreen, ShortcutsScreen, TimelineScreen
from .ui.theme import (
    ACCENT, DETAIL_KEYS, DIM, ERROR, FAINT, SUCCESS,
    THEME, THEME_HIGH_CONTRAST, THEME_LIGHT, THEMES, TITLES, WARNING,
    _one_line, _plural,
)

# --------------------------------------------------------------------------- #
# Main application
# --------------------------------------------------------------------------- #


class MarkdownFence(_BaseMarkdownFence):
    """Fenced code with visible overflow and keyboard horizontal scrolling."""

    can_focus = True
    BINDINGS = [
        Binding("left", "scroll_left", "Scroll code left", show=False),
        Binding("right", "scroll_right", "Scroll code right", show=False),
        Binding("home", "scroll_home", "Start of code line", show=False),
        Binding("end", "scroll_end", "End of code line", show=False),
    ]

    def action_scroll_left(self) -> None:
        self.scroll_left(animate=False, immediate=True)

    def action_scroll_right(self) -> None:
        self.scroll_right(animate=False, immediate=True)

    def action_scroll_home(self) -> None:
        self.scroll_to(x=0, animate=False, immediate=True)

    def action_scroll_end(self) -> None:
        self.scroll_to(x=self.max_scroll_x, animate=False, immediate=True)


Markdown.BLOCKS["fence"] = MarkdownFence
Markdown.BLOCKS["code_block"] = MarkdownFence


@dataclass(frozen=True)
class WorkspaceGrid:
    """One cell budget for the banner, transcript, composer and footer."""

    left: int
    width: int
    right: int
    inset: int

    @classmethod
    def measure(cls, columns: int, *, landing: bool, sidebar: bool) -> WorkspaceGrid:
        available = max(1, columns - (31 if sidebar else 0))
        margin = 1 if available < 60 else 2
        # A 64-cell welcome panel at 80 columns grows more slowly than the
        # window. Keep prose to at most 82 cells on ultrawide displays.
        limit = min(LANDING_WIDTH, 64 + max(0, available - 80) // 4) if landing else 88
        width = max(1, min(available - 2 * margin, limit))
        left = (available - width) // 2
        return cls(left, width, available - width - left, 2 if available < 60 else 3)

    @property
    def text_width(self) -> int:
        return max(1, self.width - 2 * self.inset)


def _fit_label(text: str, cells: int) -> str:
    """Truncate by terminal cells, including wide and combining glyphs."""
    if cell_len(text) <= cells:
        return text
    return set_cell_size(text, max(0, cells - 1)).rstrip() + "…"


class BoundedList(list):
    """A list that keeps the newest items within count and byte budgets."""

    def __init__(self, limit: int, items=None, max_chars: int = 0) -> None:
        super().__init__()
        self.limit = max(1, int(limit))
        self.max_chars = max(0, int(max_chars))
        self._chars = 0
        for item in items or []:
            self.append(item)

    def _size(self, item) -> int:
        return len(item) if isinstance(item, str) else len(str(item))

    def append(self, item) -> None:
        super().append(item)
        self._chars += self._size(item)
        while len(self) > self.limit:
            self._chars -= self._size(self.pop(0))
        while self.max_chars and self._chars > self.max_chars and len(self) > 1:
            self._chars -= self._size(self.pop(0))

    def clear(self) -> None:
        super().clear()
        self._chars = 0


class MessagesView(VerticalScroll):
    """Transcript viewport that follows output only while the user is at the end.

    Content growth changes ``max_scroll_y`` without changing ``scroll_y``. If we
    asked "is the viewport at the bottom?" after every streamed delta, a reader
    who was following the output would suddenly look like they had scrolled
    away. Keep a flag that changes only when ``scroll_y`` itself changes.
    """

    def __init__(self, *args, **kwargs) -> None:
        self.following = True
        self.new_entries = 0
        self._follow_generation = 0
        super().__init__(*args, **kwargs)

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if new_value != old_value:
            # Any scroll position change invalidates a pending follow_end.
            self._follow_generation += 1
            try:
                sync = getattr(self.app, "_sync_virtual_markdown", None)
                if callable(sync):
                    sync()
            except Exception as exc:  # noqa: BLE001
                logger.debug("virtual markdown scroll sync failed", exc_info=exc)
        self.following = new_value >= self.max_scroll_y

    def follow_end(self) -> None:
        self.following = True
        self.new_entries = 0
        self._follow_generation += 1
        generation = self._follow_generation

        def scroll_when_current() -> None:
            # A manual scroll between follow_end() and this refresh must win.
            if self.following and generation == self._follow_generation:
                self.scroll_end(animate=False, immediate=True)

        self.call_after_refresh(scroll_when_current)


class AgentApp(App[None]):
    WAIT_NOTICE_SECONDS = 15

    CSS = """
    Screen {
        layout: vertical;
        background: $background;
        color: $foreground;
    }

    /* ------------------------------------------------------ safety banner */
    #banner-band { width: 1fr; height: auto; align-horizontal: center; }
    #plan-banner {
        height: auto;
        width: 1fr;
        padding: 0 3;
        background: $selection;
        color: $warning;
        display: none;
    }

    /* -------------------------------------------------------- transcript */
    #workspace, #workspace-main { height: 1fr; }
    #workspace-main { width: 1fr; align-horizontal: center; }
    #messages {
        width: 1fr;
        height: 1fr;
        padding: 1 0;
        align-horizontal: center;
        scrollbar-visibility: hidden;
        scrollbar-size-vertical: 0;
    }
    #messages > * { width: 1fr; }
    #messages > .user, #messages > .table { margin: 1 0; }
    AgentApp.short #messages { padding: 0; }

    .user {
        height: auto;
        padding: 1;
        background: $user-fill;
    }
    AgentApp.short .user { padding: 0 1; }
    .user-chevron { width: 2; height: 1; color: $prompt-accent; text-style: bold; }
    .user-text {
        width: 1fr;
        height: auto;
        color: $foreground;
    }

    .toggle {
        width: 2;
        height: auto;
        color: $secondary-text;
        text-align: center;
        text-style: bold;
    }
    .toggle:hover { color: $primary; }
    .thought-row {
        height: auto;
        margin: 0;
        padding: 0 1;
        background: transparent;
    }
    .thought-row > .thought-prefix {
        width: 2;
        height: auto;
        color: $accent2;
    }
    .thought-row > .thought-text {
        width: 1fr;
        height: auto;
        color: $muted;
        text-style: none;
    }
    .progress-row {
        height: auto;
        margin-top: 1;
        padding: 0 1;
    }
    .progress-row > .progress-spark {
        width: 2;
        height: 1;
        color: $primary;
    }
    .progress-row > .progress-text {
        width: 1fr;
        height: auto;
        color: $progress-ink;
    }
    .wait-row {
        height: auto;
        padding: 0 3;
    }
    .wait-row > .wait-text {
        width: 1fr;
        height: auto;
        color: $secondary-text;
    }
    .tool {
        height: auto;
        margin: 0;
        padding: 0 1;
        background: transparent;
    }
    .tool-head-row { height: 1; }
    .tool-head {
        width: 1fr;
        height: 1;
        color: $secondary-text;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    .tool-state { width: auto; height: 1; margin-left: 1; color: $muted; }
    .tool.running .tool-state { color: $primary; }
    .tool.ok .tool-state { color: $success; }
    .tool.error .tool-state { color: $error; text-style: bold; }
    .tool-output-row { display: none; height: auto; margin-left: 1; }
    .tool.expanded .tool-output-row { display: block; }
    .tool-output-row > .tool-gutter {
        width: 2;
        height: auto;
        color: $text-muted;
    }
    .tool-output-row > .tool-output {
        width: 1fr;
        height: auto;
        color: $secondary-text;
        padding: 0 1;
    }
    .system { height: auto; padding: 0 1; color: $secondary-text; }
    #messages > .error { height: auto; padding: 0 1; color: $error; }
    .table {
        height: auto;
        padding: 0 1;
        color: $foreground;
        background: $surface2;
        border: round $border2;
    }
    .answer-row {
        height: auto;
        margin: 1 0;
        padding: 0 3;
    }
    AgentApp.short .answer-row { margin: 1 0 0 0; }
    .answer-row > Markdown {
        width: 1fr;
        height: auto;
        padding: 0;
        margin: 0;
        background: transparent;
    }
    .answer MarkdownHeader {
        content-align: left middle;
        color: $foreground;
        background: transparent;
        text-style: bold;
        margin: 1 0 0 0;
    }
    .answer MarkdownH1 { color: $heading; }
    .answer MarkdownH2 { color: $primary; }
    .answer MarkdownH3 { color: $progress-ink; width: 1fr; }
    .answer MarkdownH4, .answer MarkdownH5, .answer MarkdownH6 {
        color: $secondary-text;
        text-style: bold italic;
    }
    .answer MarkdownBullet { color: $primary; text-style: bold; }
    .answer MarkdownBlockQuote {
        border-left: tall $primary;
        background: $surface2;
        color: $secondary-text;
        margin: 0 0 1 0;
        padding: 0 1;
    }
    .answer MarkdownFence {
        background: $surface3;
        color: $foreground;
        margin: 0 0 1 0;
        overflow-x: auto;
        overflow-y: hidden;
        scrollbar-size-horizontal: 1;
    }
    .answer MarkdownFence:focus { outline: $primary; }
    .answer MarkdownFence > Label { padding: 0 1; }
    AgentApp.narrow .answer MarkdownFence > Label { padding: 0; }
    .answer MarkdownBlock > .code_inline {
        background: $surface3;
        color: $foreground;
        text-style: bold;
    }
    .answer-row > .stream {
        width: 1fr;
        height: auto;
        color: $foreground;
    }

    /* --------------------------------------------------------- suggestions */
    #jump {
        height: 1;
        padding: 0 1;
        width: 1fr;
        display: none;
        color: $warning;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        text-align: right;
        text-style: bold;
    }
    .search-hit { background: $selection; outline: $warning; }
    #suggestions {
        display: none;
        height: auto;
        max-height: 8;
        margin: 0 2;
        padding: 0 1;
        background: $surface3;
        scrollbar-size-vertical: 1;
    }
    AgentApp.short #suggestions { max-height: 3; }
    #suggestions.visible { display: block; }
    #suggestions .suggestion-row {
        height: 1;
        padding: 0 1;
        color: $foreground;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    #suggestions .suggestion-row.selected {
        background: $selection;
        color: $prompt-accent;
        text-style: bold;
    }

    /* ----------------------------------------------------------- composer */
    #run-indicator {
        display: none;
        height: auto;
        width: 1fr;
        padding: 0 3;
        color: $secondary-text;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    #subagent-dock {
        display: none;
        height: 1;
        width: 1fr;
        padding: 0 3;
        color: $secondary-text;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    AgentApp.narrow #subagent-dock { padding: 0 2; }
    #composer {
        height: auto;
        width: 1fr;
        padding: 1 3;
        background: $prompt-fill;
    }
    #composer:focus-within { background: $surface3; }
    AgentApp.short #composer { padding: 0 3; }
    AgentApp.short #prompt { max-height: 3; }
    #prompt {
        width: 1fr;
        height: auto;
        max-height: 5;
        border: none;
        background: transparent;
        padding: 0;
    }
    #prompt:focus {
        border: none;
        background: transparent;
        background-tint: transparent;
    }
    #prompt .text-area--placeholder { color: $secondary-text; }
    #prompt .text-area--cursor-line { background: transparent; }

    /* ----------------------------------------------------------- landing */
    #input-dock {
        height: auto;
        width: 1fr;
        align-horizontal: center;
        padding: 0 0 1 0;
    }
    #input-area { height: auto; width: 1fr; align-horizontal: center; }
    #footer {
        width: 1fr;
        height: auto;
        padding: 0 3;
        color: $secondary-text;
    }
    AgentApp.hide-footer #footer { display: none; }
    #input-area #suggestions { width: 1fr; margin: 0; }
    #hero-band {
        display: none;
        width: 1fr;
        height: auto;
        margin-bottom: 1;
        align-horizontal: center;
    }
    #landing-hero {
        width: auto;
        height: auto;
        max-width: 100%;
    }
    #landing-tagline, #landing-workspace {
        display: none;
        width: 1fr;
        height: 1;
        color: $secondary-text;
        text-align: center;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    #landing-workspace { margin-bottom: 1; }
    #landing-actions {
        display: none;
        width: 1fr;
        height: 1;
        align-horizontal: center;
        margin-top: 1;
    }
    #landing-actions Button {
        color: $foreground;
        text-style: bold;
        background: $surface2;
        width: 1fr;
        min-width: 1;
        height: 1;
        border: none;
        padding: 0;
        margin: 0 1;
    }
    #landing-actions Button:hover, #landing-actions Button:focus {
        background: $selection;
        color: $primary;
    }
    #landing-detail {
        display: none;
        width: 1fr;
        height: auto;
        padding: 0 3;
        color: $secondary-text;
        text-align: center;
    }
    AgentApp.landing #landing-tagline,
    AgentApp.landing #landing-workspace { display: block; }
    AgentApp.landing.short #landing-tagline,
    AgentApp.landing.short #landing-workspace,
    AgentApp.landing.suggesting #landing-tagline,
    AgentApp.landing.suggesting #landing-workspace { display: none; }
    AgentApp.landing #suggestions { max-height: 4; }
    AgentApp.landing.short #suggestions { max-height: 3; }
    AgentApp.landing #landing-actions,
    AgentApp.landing #landing-detail.has-notice { display: block; }
    AgentApp.landing.suggesting #landing-actions,
    AgentApp.landing.tiny #landing-actions,
    AgentApp.landing.slim #landing-actions,
    AgentApp.landing.tiny #landing-detail { display: none; }
    AgentApp.landing.tiny #landing-detail.message {
        display: block;
        height: 1;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    AgentApp.tiny.suggesting #hero-band, AgentApp.landing.minimal #hero-band {
        display: none;
    }
    AgentApp.landing #messages,
    AgentApp.landing #jump {
        display: none;
    }
    AgentApp.landing #input-dock { height: 1fr; align-vertical: middle; padding: 0; }
    AgentApp.landing #composer { border-left: tall $prompt-accent; padding: 1 3 1 2; }
    AgentApp.landing.short #composer { padding: 0 3 0 2; }
    AgentApp.landing #composer:focus-within { border-left: tall $primary; }
    AgentApp.landing #footer { text-align: center; }
    AgentApp.landing #hero-band { display: block; }
    AgentApp.landing.tall #hero-band { margin-bottom: 2; }
    AgentApp.landing.tall #landing-workspace { margin-bottom: 2; }
    AgentApp.landing.tall #landing-actions { margin-top: 2; }
    AgentApp.landing.tall #landing-detail { margin-top: 1; }
    AgentApp.landing.tall #footer { margin-top: 1; }

    /* The marker and the space after it consume two cells on small screens. */
    AgentApp.narrow #composer { padding: 1 2; }
    AgentApp.narrow.short #composer { padding: 0 2; }
    AgentApp.landing.narrow #composer { padding: 1 2 1 1; }
    AgentApp.landing.narrow.short #composer { padding: 0 2 0 1; }
    AgentApp.narrow #footer, AgentApp.narrow #landing-detail,
    AgentApp.narrow #plan-banner, AgentApp.narrow #run-indicator,
    AgentApp.narrow .answer-row, AgentApp.narrow .wait-row { padding: 0 2; }
    AgentApp.narrow .user { padding: 1 2 1 0; }
    AgentApp.narrow.short .user, AgentApp.narrow .progress-row { padding: 0 2 0 0; }
    AgentApp.narrow .system, AgentApp.narrow #messages > .error { padding: 0 2 0 0; }
    .palette-row.selected, .picker-row.selected, .session-row.selected { color: $prompt-accent; }
    #palette-hint, #picker-hint, #session-hint { color: $secondary-text; }

    /* ----------------------------------------------------------- activity */
    .activity {
        height: auto;
        padding: 0 1;
        background: transparent;
    }
    .activity-head { height: 1; }
    .activity-toggle {
        width: 2;
        height: 1;
        color: $secondary-text;
        text-style: bold;
    }
    .activity-summary {
        width: 1fr;
        height: 1;
        color: $secondary-text;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    .activity.has-errors .activity-toggle,
    .activity.has-errors .activity-summary { color: $error; }
    .activity-head:hover .activity-summary { color: $foreground; text-style: underline; }
    .activity-body {
        display: none;
        margin-left: 2;
        margin-top: 1;
        height: auto;
    }
    .activity.expanded .activity-body { display: block; }
    .activity-body > * { margin-bottom: 0; }
    .activity:focus, .tool:focus, .thought-row:focus { background: transparent; }
    .tool:focus, .thought-row:focus { outline: $primary; }
    .activity:focus .activity-summary { color: $foreground; text-style: underline; }
    .activity:focus .activity-toggle { color: $foreground; text-style: bold underline; }
    .thought-row:focus .thought-text { color: $foreground; }

    /* ------------------------------------------------------------- effort */
    #effort {
        display: none;
        height: auto;
        width: 1fr;
        padding: 0 1;
        border: round $border2;
        background: $surface3;
    }
    #effort.visible { display: block; }
    #effort-title { height: 1; text-style: bold; color: $primary; }
    #effort-tabs { height: 1; }
    .effort-tab {
        width: auto;
        height: 1;
        margin-right: 1;
        padding: 0 1;
        color: $muted;
    }
    .effort-tab.selected {
        background: $primary;
        color: $background;
        text-style: bold;
    }
    .effort-tab:hover { color: $foreground; }
    #effort-hint { height: 1; color: $muted; }
    /* Narrow screens: reflow the tab strip vertically so every level
       stays reachable instead of clipping past the right edge. */
    #effort.narrow #effort-tabs { layout: vertical; height: auto; }
    #effort.narrow .effort-tab { width: 1fr; margin-right: 0; }

    /* --------------------------------------------------------- permission */
    #permission {
        display: none;
        height: auto;
        width: 1fr;
        max-height: 14;
        padding: 0 1;
        border: round $warning;
        background: $surface3;
    }
    #permission.visible { display: block; }
    #permission.question { border: round $primary; }
    #permission.question #permission-actions { display: none; }
    #permission.question #permission-meta,
    #permission.question #permission-target { display: none; }
    #permission.question #permission-json { display: block; }
    #permission-options { display: none; height: auto; }
    #permission.question #permission-options { display: block; }
    .permission-option { height: 1; color: $muted; }
    .permission-option:hover, .permission-option.selected {
        color: $foreground;
        text-style: bold;
    }
    #permission-title { height: 1; color: $warning; text-style: bold; }
    #permission-meta, #permission-target { height: 1; color: $muted; }
    #permission-detail {
        height: auto;
        max-height: 6;
        margin: 0 0 1 0;
        padding: 0 1;
        overflow-y: auto;
        background: $selection;
    }
    #permission-actions { height: 1; }
    .permission-action { width: auto; margin-right: 2; color: $muted; }
    .permission-action:hover { color: $foreground; }
    #permission-json { display: none; height: 1; }
    #permission.editing #permission-json { display: block; }
    #permission-hint { height: 1; color: $muted; }
    AgentApp.short #permission-detail { max-height: 3; }

    /* ------------------------------------------------------------- sidebar */
    #sidebar {
        display: none;
        width: 31;
        height: 1fr;
        padding: 1 2;
        background: $surface2;
        color: $secondary-text;
    }
    AgentApp.roomy #sidebar { display: block; }
    AgentApp.short #sidebar { display: none; }
    AgentApp.landing #sidebar { display: none; }
    AgentApp.sidebar-off #sidebar { display: none; }

    /* ------------------------------------------------------ activity bar */
    #activity-panel {
        display: none;
        height: auto;
        max-height: 14;
        width: 1fr;
        padding: 0 1;
        border: round $border2;
        background: $surface3;
    }
    AgentApp.activity-open #activity-panel { display: block; }
    AgentApp.short #activity-panel { max-height: 8; }
    #activity-title { height: 1; color: $foreground; text-style: bold; }
    #activity-rows { height: auto; }
    .activity-row {
        height: 1;
        color: $secondary-text;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    .activity-row:hover { color: $foreground; }
    .activity-row.selected {
        background: $selection;
        color: $prompt-accent;
        text-style: bold;
    }
    #activity-detail-box {
        height: auto;
        max-height: 6;
        scrollbar-size-vertical: 1;
    }
    #activity-detail {
        height: auto;
        color: $foreground;
    }
    #activity-hint { height: 1; color: $muted; }
    #activity-bar {
        height: 1;
        width: 1fr;
        padding: 0 1;
        background: $surface2;
    }
    .activity-tab {
        width: auto;
        min-width: 9;
        height: 1;
        margin-right: 1;
        padding: 0 1;
        color: $muted;
        text-wrap: nowrap;
    }
    .activity-tab:hover { color: $foreground; }
    .activity-tab:focus { color: $foreground; text-style: bold underline; }
    .activity-tab.active { color: $foreground; text-style: bold; }
    .activity-tab.open { background: $selection; color: $prompt-accent; }
    AgentApp.narrow .activity-tab { min-width: 5; margin-right: 0; padding: 0; }

    """

    BINDINGS = [
        Binding("escape", "interrupt", "Stop"),
        Binding("pageup", "page_up", "Scroll up", show=False, priority=True),
        Binding("pagedown", "page_down", "Scroll down", show=False, priority=True),
        Binding("ctrl+end", "jump_latest", "Jump to latest", show=False, priority=True),
        Binding("ctrl+o", "toggle_tools", "Tool output", show=False),
        Binding("ctrl+s", "stash", "Stash prompt", show=False),
        Binding("ctrl+tab", "tab_next", "Next session", show=False),
        Binding("ctrl+p", "palette", "Commands", show=False, priority=True),
        Binding("ctrl+l", "model_picker", "Model", show=False),
        Binding("ctrl+g", "agent_picker", "Agent", show=False),
        Binding("shift+tab", "cycle_agent", "Next agent", show=False),
        Binding("f7", "turn_checks", "Last turn checks", show=False),
        Binding("f8", "verification_modal", "Verification evidence", show=False),
        Binding("ctrl+b", "toggle_sidebar", "Sidebar", show=False),
        Binding("alt+up", "prompt_history(-1)", "Previous prompt", show=False),
        Binding("alt+down", "prompt_history(1)", "Next prompt", show=False),
        Binding("ctrl+r", "history_or_sessions", "History / sessions", show=False, priority=True),
        Binding("ctrl+e", "open_editor", "Edit prompt in $EDITOR", show=False),
        Binding("ctrl+f", "search_next", "Find", show=False),
        Binding("ctrl+m", "toggle_mini", "Mini mode", show=False),
        Binding("f6", "toggle_mini", "Mini mode", show=False),
        Binding("ctrl+t", "toggle_thinking", "Thinking", show=False),
        Binding("alt+1", "activity_tab('agents')", "Agents panel", show=False),
        Binding("alt+2", "activity_tab('shell')", "Shell panel", show=False),
        Binding("alt+3", "activity_tab('tasks')", "Tasks panel", show=False),
        Binding("alt+4", "activity_tab('changes')", "Changes panel", show=False),
        Binding("alt+5", "activity_tab('logs')", "Logs panel", show=False),
        Binding("f9", "toggle_activity", "Activity panel", show=False),
        Binding("ctrl+c", "quit", "Quit", priority=True),
    ]

    def __init__(self, config: Config, session: Session | None = None) -> None:
        super().__init__()
        config = replace(config, model_led=True, toolsets={"all"},
                         tool_catalog_mode="all", compaction_llm_summary=False)
        self.register_theme(THEME)
        self.register_theme(THEME_LIGHT)
        self.register_theme(THEME_HIGH_CONTRAST)
        self._theme_mode = os.getenv("EMBER_THEME", "auto").lower()
        self.theme = self._resolve_theme()
        self.config = config
        # Capture the launch-time policy before a primary agent narrows it.
        # Switching back to Build must restore these values, not the previous
        # agent's restrictions.
        self._base_deny = set(config.deny_tools)
        self._base_allow = set(config.allowed_tools)
        self._base_read_only = bool(config.read_only_tools)
        self._base_toolsets = set(config.toolsets)
        self.agent_registry = AgentRegistry(config)
        default_agent = self.agent_registry.default_primary()
        self._plan = default_agent.name == "plan"
        self._apply_agent_definition(default_agent, startup=True)
        self._agent_model_before: str | None = None
        # A launch-time endpoint/key belongs only to its original provider.
        self._launch_route = (config.model.partition("/")[0], config.api_key, config.base_url)
        self.session = session or Session.new(config.session_dir)
        self.memory = Memory(config.memory_file)
        self.policy = PolicyGate(config)
        self.agent = Agent(config, session=self.session, memory=self.memory,
                           policy=self.policy)
        if self._plan:
            self.agent.runtime.autonomy_mode = "plan"
        self.agent.runtime.deny_tools = tuple(sorted(self.config.deny_tools))
        self.agent.runtime.toolsets = tuple(sorted(self.config.toolsets))
        self.cancelled = threading.Event()
        self._approval_event: threading.Event | None = None
        self._approval_lock = threading.Lock()
        self._approval_value = "d"
        self._approval_deadline = 0.0
        self._approval_warn_timer = None
        self._quit_armed_at: float | None = None
        self._busy = False
        self._tools: dict[str, dict[str, Any]] = {}
        self._live: Static | None = None
        self._live_row: AnswerBlock | None = None
        self._live_text = ""
        self._live_stream = LiveAnswer(limit=ANSWER_CONTINUATION_CHAR_LIMIT)
        self._live_timer = None
        self._live_refresh_pending = False
        self._live_render_cost = 0.0
        self._live_next_frame_at = 0.0
        self._follow_pending = False
        self._activity: ActivityGroup | None = None
        self._reasoning_row: ThoughtRow | None = None
        self._reasoning_text = ""
        self._reasoning_streamed = False
        self._reasoning_timer = None
        self._reasoning_flush_pending = False
        self._history: list[str] = BoundedList(1000, max_chars=2_000_000)
        self._prompt_history: list[str] = BoundedList(200, max_chars=100_000)
        self._prompt_index = 0
        self._history_draft = ""
        self._history_cursor = (0, 0)
        self._turn_results: dict[str, dict] = {}
        self._turn_checks: list[dict] = []
        self._show_turn_metrics = os.getenv("EMBER_TURN_METRICS", "").lower() in {"1", "true", "yes"}
        self.custom_commands = load_custom_commands(config)
        self.commands = COMMAND_REGISTRY.with_custom(self.custom_commands)
        self._suggestions: list[str] = []
        self._suggestion_rows: list[Static] = []
        self._suggestion_index = 0
        self._suggestion_kind = "command"
        self._file_cache: tuple[str, float, list[str]] = ("", 0.0, [])
        self._suppress_mention_value: str | None = None
        self._last_prompt_draft = ""
        self._last_prompt_cursor = (0, 0)
        self._show_thinking = True
        self._queue: list[str] = BoundedList(64)
        self._steer_inbox: list[str] = BoundedList(64)
        self._search_term = ""
        self._search_matches: list[Widget] = []
        self._search_index = 0
        self._mini = False
        self._landing = not self.session.messages
        self._landing_notice: tuple[str, str] | None = None
        self._hero_size = (0, 0)
        self._hero_frame = -1
        self._stash: list[str] = BoundedList(20)
        self.sessions: list[Session] = [self.session]
        self.session_index = 0
        self._ctx_percent: float | None = None
        self._ctx_used: int | None = None
        self._ctx_budget: int | None = None
        self._ctx_source = "estimate"
        self._last_size = (-1, -1)
        self._jump_count = 0
        self._alive = threading.Event()
        self._alive.set()
        self._closing = False
        self._async_generation = 0
        self._sidebar_visible = False
        self._last_sidebar_refresh = 0.0
        self._wait_row: WaitRow | None = None
        self._show_wait_status = True
        self._run_indicator_frame: tuple[str, int, bool, bool] | None = None
        self._wait_second = -1
        self._last_visible = time.monotonic()
        self._last_update_text = ""
        self._model_activity_text = ""
        self._activity_tab = "agents"
        self._activity_open = False
        self._activity_selected = ""
        self._activity_user_selected = False
        self._activity_bar_pinned = False
        self._in_replay = False
        self._activity_window = 0
        self._activity_changes_seen = 0
        self._activity_items: list[dict[str, Any]] = []
        self._activity_signature: tuple | None = None
        self._activity_log_count = 0
        self._activity_log_baseline: tuple[int, int] | None = None
        self._activity_log_at = 0.0
        self._activity_detail_text = ""
        self.busy_mode = "queue"
        self._vim_mode = False
        self._vim_normal = False
        self._last_escape_at = 0.0
        self._statusline_items = [
            item.strip().lower()
            for item in str(getattr(
                config, "statusline", "tokens,percent,cost,mode,branch,sandbox")
                or "tokens,percent,cost,mode,branch,sandbox").split(",")
            if item.strip()
        ]
        self._branch_cache: tuple[float, str] = (0.0, "")
        self._footer_connected: bool | None = None
        self._last_elapsed_second = -1
        self._turn_started: float | None = None
        self._attachments: list[str] = []
        self._closed_tabs: list[str] = []
        self._pinned_sessions: set[str] = set()
        self._archived_sessions: set[str] = set()
        self._unread_sessions: set[str] = set()
        self._load_tab_meta()
        self._keymap_overrides: dict[str, str] = {}
        self._load_keymap()
        self._apply_reduced_motion()
        self.ALLOW_SELECT = bool(getattr(config, "mouse_selection", True))
        if getattr(config, "screen_reader", False):
            try:
                self.animation_level = "none"
            except Exception:  # noqa: BLE001
                pass
            self._theme_mode = "contrast"
            self.theme = "ember-contrast"
            self.set_class(True, "screen-reader")

    def _begin_async(self) -> int:
        """Mint a token for a background task; newer work invalidates older."""
        self._async_generation += 1
        return self._async_generation

    def _async_stale(self, token: int) -> bool:
        return self._closing or token != self._async_generation

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #
    def compose(self) -> ComposeResult:
        with Horizontal(id="workspace"):
            with Vertical(id="workspace-main"):
                with Vertical(id="banner-band"):
                    yield Static("", id="plan-banner", markup=False)
                yield MessagesView(id="messages")
                yield Static("↓ jump to latest · Ctrl+End", id="jump", markup=False)
                yield EffortBar()
                yield PermissionBar()
                with Vertical(id="input-dock"):
                    with Vertical(id="input-area"):
                        with Vertical(id="hero-band"):
                            hero = Static("", id="landing-hero", markup=False)
                            hero.tooltip = "Ember"
                            yield hero
                        yield Static("", id="landing-tagline", markup=False)
                        yield Static("", id="landing-workspace", markup=False)
                        yield SelectionListView(id="suggestions")
                        yield Static("", id="run-indicator", markup=False)
                        yield Static("", id="subagent-dock", markup=False)
                        with Vertical(id="composer"):
                            yield Composer(placeholder="Ask anything…", id="prompt")
                        yield Static("", id="footer", markup=False)
                        with Horizontal(id="landing-actions"):
                            yield Button("Commands", id="landing-commands", action="app.palette",
                                         compact=True, tooltip="Command palette · Ctrl+P")
                            yield Button("Models", id="landing-models", action="app.model_picker",
                                         compact=True, tooltip="Choose a model · Ctrl+L")
                            yield Button("Sessions", id="landing-sessions", action="app.session_picker",
                                         compact=True, tooltip="Resume a session · Ctrl+R")
                        yield Static("", id="landing-detail", markup=False)
                        yield ActivityPanel()
                        yield ActivityBar()
            yield Static("", id="sidebar", markup=False)

    def _apply_context(self, stats: dict) -> float | None:
        percent = stats.get("percent")
        self._ctx_percent = percent
        self._ctx_used = stats.get("used")
        self._ctx_budget = stats.get("budget")
        self._ctx_source = str(stats.get("source") or "estimate")
        return percent

    def _initial_context(self) -> float | None:
        try:
            return self._apply_context(self.agent.context_stats(inspect_workspace=False))
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            return None

    def _resolve_theme(self) -> str:
        mode = getattr(self, "_theme_mode", "auto")
        if mode in {"dark", "ember"}:
            return "ember"
        if mode in {"light", "ember-light"}:
            return "ember-light"
        if mode in {"contrast", "high-contrast", "ember-contrast"}:
            return "ember-contrast"
        colorfgbg = os.getenv("COLORFGBG", "")
        if colorfgbg:
            try:
                background = int(colorfgbg.rsplit(";", 1)[-1])
                if background in {7, 15, 16, 231, 255}:
                    return "ember-light"
            except ValueError:
                pass
        return "ember"

    # ------------------------------------------------------------------ #
    # Keymap / motion / statusline configuration
    # ------------------------------------------------------------------ #
    def _load_keymap(self) -> None:
        if not hasattr(self, "_base_keymap"):
            self._base_keymap = {
                key: list(bindings)
                for key, bindings in self._bindings.key_to_bindings.items()
            }
        overrides: dict[str, str] = {}
        path = getattr(self.config, "keymap_file", None)
        if path is not None:
            try:
                import json as _json
                data = _json.loads(Path(path).expanduser().read_text(
                    encoding="utf-8"))
                if isinstance(data, dict):
                    overrides = {str(k): str(v) for k, v in data.items()
                                 if isinstance(k, str) and isinstance(v, str)}
            except (OSError, ValueError, TypeError):
                overrides = {}
        self._keymap_overrides = overrides
        self._apply_keymap()

    def _apply_keymap(self) -> None:
        base = getattr(self, "_base_keymap", None)
        if base is None:
            return
        from copy import copy as _copy

        self._bindings.key_to_bindings = {
            key: [_copy(binding) for binding in bindings]
            for key, bindings in base.items()
        }
        for action, key in self._keymap_overrides.items():
            removed: list[Any] = []
            for existing_key, bindings in list(
                    self._bindings.key_to_bindings.items()):
                keep = []
                for binding in bindings:
                    if binding.action == action:
                        removed.append(binding)
                    else:
                        keep.append(binding)
                if keep:
                    self._bindings.key_to_bindings[existing_key] = keep
                else:
                    self._bindings.key_to_bindings.pop(existing_key, None)
            if not removed or key.lower() in {"none", "off", ""}:
                continue
            source = removed[0]
            self._bindings._add_binding(Binding(
                key, source.action, source.description, show=False,
                priority=source.priority))

    def save_keymap(self) -> Path:
        import json as _json

        path = Path(getattr(self.config, "keymap_file",
                            Path.home() / ".config/ember/keymap.json")).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_json.dumps(self._keymap_overrides, indent=2,
                                    sort_keys=True), encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass
        return path

    def set_keymap(self, action: str, key: str) -> bool:
        actions = {binding.action for _, binding in self._bindings
                   if binding.action}
        target = str(action or "").strip()
        if target not in actions:
            return False
        self._keymap_overrides[target] = str(key or "").strip()
        self._apply_keymap()
        self.save_keymap()
        return True

    def reset_keymap(self) -> None:
        self._keymap_overrides = {}
        self._apply_keymap()
        try:
            path = Path(getattr(self.config, "keymap_file",
                                Path.home() / ".config/ember/keymap.json")).expanduser()
            if path.exists():
                path.unlink()
        except OSError:
            pass

    def _apply_reduced_motion(self) -> None:
        if not getattr(self.config, "reduced_motion", False):
            return
        try:
            self.animation_level = "none"
        except Exception as exc:  # noqa: BLE001
            logger.debug("reduced motion unavailable", exc_info=exc)

    def on_mount(self) -> None:
        self.title = "Ember"
        self._ctx_percent = self._initial_context()
        if self.session.messages:
            self._apply_layout()
            self._replay_session()
        else:
            self._set_landing(True)
        self.query_one("#prompt", Composer).focus()
        self.set_interval(0.15, self._tick)

    # ------------------------------------------------------------------ #
    # Static decoration
    # ------------------------------------------------------------------ #
    def _short_model(self) -> str:
        return _fit_label(model_label(self.config.model), 34)

    @property
    def _grid(self) -> WorkspaceGrid:
        sidebar = self._sidebar_visible and self.has_class("roomy") and not self._landing
        return WorkspaceGrid.measure(self.size.width, landing=self._landing, sidebar=sidebar)

    def _effective_read_only(self) -> bool:
        return bool(getattr(self, "_plan", False)
                    or getattr(self.config, "read_only_tools", False))

    def _mode(self) -> tuple[str, str]:
        theme = self.current_theme
        if self._plan:
            return "plan", theme.warning
        if self._effective_read_only():
            return "read-only", theme.warning
        mode = self.config.autonomy_mode
        color = {"auto": theme.success, "hybrid": theme.primary,
                 "approval": theme.warning}.get(mode, theme.foreground)
        return mode, color

    def _context_label(self) -> str:
        used = self._ctx_used
        if used is None:
            return "—"
        if used < 1000:
            return _plural(used, "token")
        if used < 1_000_000:
            return f"{used / 1000:.1f}k tokens"
        return f"{used / 1_000_000:.2f}M tokens"

    def _context_percent_label(self) -> str:
        if self._ctx_percent is None:
            return "—"
        return f"{self._ctx_percent:.2f}%"

    def _session_cost(self) -> float | None:
        """Cumulative estimated cost for the current session."""
        usage_by_model = getattr(self.agent, "usage_by_model", {}) or {}
        if usage_by_model:
            total = 0.0
            for model, values in usage_by_model.items():
                breakdown = cost_breakdown(values or {}, model)
                if breakdown.get("total") is None:
                    return None
                total += float(breakdown["total"])
            return total
        breakdown = cost_breakdown(
            getattr(self.agent, "total_usage", {}) or {}, self.config.model)
        return breakdown.get("total")

    def _cost_label(self) -> str:
        cost = self._session_cost()
        return "$—" if cost is None else f"${cost:.4f}"

    def _effort_label(self) -> str:
        return self.config.effort_mode

    def _footer_mode_label(self) -> str:
        if self._plan:
            return "plan"
        if self._effective_read_only():
            return "read-only"
        if getattr(self.config, "dangerously_skip_permissions", False):
            return "yolo"
        return self.config.autonomy_mode

    def _live_elapsed_label(self) -> str:
        if not self._busy or self._turn_started is None:
            return ""
        elapsed = max(0.0, time.monotonic() - self._turn_started)
        label = f"{int(elapsed)}s"
        if self._show_turn_metrics:
            rate = finite_rate(getattr(self.agent, "output_tokens_per_second", None))
            if rate is not None:
                label += f" · {rate:.1f} tok/s"
        return label

    def _branch_label(self) -> str:
        now = time.monotonic()
        cached_at, value = getattr(self, "_branch_cache", (0.0, ""))
        if now - cached_at < 5.0:
            return value
        import subprocess

        branch = ""
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=self.config.workdir, capture_output=True, text=True,
                timeout=2)
            if proc.returncode == 0:
                branch = proc.stdout.strip()[:40]
        except Exception:  # noqa: BLE001
            branch = ""
        self._branch_cache = (now, branch)
        return branch

    def _sidebar_text(self) -> Text:
        text = Text(no_wrap=False)
        theme = self.current_theme

        def section(label: str, *rows: tuple[str, str | None]) -> None:
            if text:
                text.append("\n\n")
            text.append(label, style=f"bold {theme.primary}")
            for value, style in rows:
                text.append("\n")
                text.append(value, style=style)
        mode, _ = self._mode()
        provider = self.config.model.partition("/")[0]
        registry = getattr(self, "agent_registry", None)
        agent_name = ("plan" if getattr(self, "_plan", False)
                      else str(getattr(self.config, "agent_name", "build") or "build"))
        active_agent = (registry.agents.get(agent_name)
                        if registry is not None else None)
        agent_line = agent_name
        if active_agent is not None and active_agent.description:
            agent_line += f" · {active_agent.description}"
        if self._effective_read_only():
            agent_line += " (read-only)"
        section("Agent", (agent_line[:72], None))
        section("Model", (provider_label(provider), theme.foreground),
                (f"Effort: {self._effort_label()}", None))
        section("Permissions", (mode, None))
        if self._ctx_budget is not None:
            source = "provider usage" if self._ctx_source == "provider" else "estimated"
            section("Context", (f"Budget: {self._ctx_budget:,} tokens", None), (source, None))
        goal = self.agent.goals.goal
        if goal:
            section("Goal", (_one_line(goal.objective, 64), None))
        return text

    def _provider_connected(self, provider: str) -> bool:
        if self.config.api_key and provider == self._provider_id():
            return True
        spec = next((item for item in provider_specs(self.config)
                     if item.id == provider), None)
        if spec is None:
            return bool(AuthStore().get(provider))
        if spec.custom:
            endpoint = self.agent.providers.endpoints.get(provider)
            return bool(endpoint and endpoint.key())
        if spec.id in {"ollama", "vllm", "lmstudio", "llamacpp", "sglang"}:
            return True
        return bool(AuthStore().get(spec.id) or
                    (spec.env and os.getenv(spec.env)))

    def _provider_id(self) -> str:
        provider, separator, _ = str(self.config.model).partition("/")
        return provider if separator else "openai"

    def _footer_text(self, connected: bool | None = None) -> Text:
        model, effort = self._short_model(), self._effort_label()
        if connected is None:
            connected = self._provider_connected(self._provider_id())
        if not connected:
            model = f"○ {model}"
        width = self._grid.text_width
        sep = " · "
        theme = self.current_theme
        model_style = f"bold {theme.foreground if connected else theme.warning}"
        secondary = theme.variables["secondary-text"]
        muted = theme.variables["muted"]
        if self._landing:
            mode, color = self._mode()
            # Mode stays visible even when a long model name has to be shortened.
            mode_text = mode.capitalize()
            if cell_len(model + sep + effort + sep + mode_text + " mode") <= width:
                mode_text += " mode"
            show_effort = cell_len(model + sep + effort + sep + mode_text) <= width
            separator = (sep + effort if show_effort else "") + sep
            available = max(1, width - cell_len(separator + mode_text))
            return Text.assemble(
                (_fit_label(model, available), model_style), (separator, secondary),
                (mode_text, f"bold {color}"),
            )
        tokens, percent, cost = (
            self._context_label(), self._context_percent_label(), self._cost_label())
        mode_label = self._footer_mode_label()
        sandbox_label = ""
        sandbox_mode = str(getattr(self.config, "sandbox", "auto") or "auto")
        if sandbox_mode != "auto":
            sandbox_label = f"sbx:{sandbox_mode}"
        wanted = [item for item in getattr(self, "_statusline_items", [])
                  if item]
        elapsed_label = self._live_elapsed_label() if self._busy else ""
        available_items = [
            ("tokens", tokens), ("percent", percent), ("cost", cost),
            ("mode", mode_label),
            ("branch", self._branch_label() if "branch" in wanted else ""),
            ("sandbox", sandbox_label),
        ]
        if self._busy:
            available_items.append(("elapsed", elapsed_label))
        selected = [(key, value) for key, value in available_items
                    if key in wanted and value != ""]
        if (self._show_turn_metrics and self._busy
                and all(key != "elapsed" for key, _ in selected)):
            selected.append(("elapsed", elapsed_label))
        if not selected:
            selected = [("tokens", tokens)]
        usage = sep.join(value for _, value in selected)
        # Reserve the same number of rows throughout a turn at a given width.
        split = width < 68
        model_width = max(1, width - cell_len(sep + effort + ("" if split else sep + usage)))
        model = _fit_label(model, model_width)
        if split and cell_len(usage) > width:
            if any(key == "tokens" for key, _ in selected):
                selected = [
                    ("tokens", tokens.split()[0]) if key == "tokens" else (key, value)
                    for key, value in selected
                ]
                usage = sep.join(value for _, value in selected)
            while cell_len(usage) > width and len(selected) > 3:
                selected.pop()
                usage = sep.join(value for _, value in selected)
            if cell_len(usage) > width:
                usage = " ".join(value for _, value in selected)
            if cell_len(usage) > width:
                usage = sep.join(value for _, value in selected[:3])
        return Text.assemble(
            (model, model_style), (sep, muted), (effort, secondary),
            ("\n" if split else sep, muted), (usage, secondary),
        )

    def _placeholder(self) -> str:
        if self._busy:
            queued = f" · {len(self._queue)} queued" if self._queue else ""
            return "Queue a follow-up…" + queued
        if self._landing:
            width = self._grid.text_width
            for label in ("Ask about this project or describe a change…",
                          "Ask or describe a change…", "Ask anything…"):
                if cell_len(label) <= width:
                    return label
            return "Ask…"
        return "Ask anything…"

    def _verdict(self, result: dict) -> tuple[str, str]:
        outcome = result.get("outcome")
        theme = self.current_theme
        if result.get("limit"):
            return "Limit reached", theme.warning
        if result.get("show_verdict") is False:
            return "Chat turn", theme.secondary
        if outcome in {"error", "verification_failed"}:
            return ("Verification failed" if outcome == "verification_failed" else "Failed",
                    theme.error)
        if outcome == "blocked" and result.get("verification") == "blocked":
            return "Verification blocked", theme.warning
        if outcome == "limit_reached":
            return "Limit reached", theme.warning
        if outcome in {"blocked", "incomplete", "timeout"}:
            return outcome.capitalize(), theme.warning
        if outcome == "cancelled":
            return "Cancelled", theme.warning
        if result.get("verification") == "passed":
            # Passing checks are evidence about what was exercised, not a
            # guarantee that every behavior in a free-form request works.
            return "Checks passed", theme.success
        if result.get("verification") == "blocked":
            return "Check blocked", theme.warning
        if self.config.model_led and outcome == "complete":
            # No automatic check ran, so "unverified" is not a failure state.
            return "Done", theme.success
        return "Unverified", theme.secondary

    def _turn_result(self, data: dict) -> None:
        if self._live_row is not None or self._live_text:
            self._clear_live()
        if data.get("_replay"):
            checks = list(data.get("checks") or [])
        else:
            checks = list(data.get("checks") or self._turn_checks)
        replay = bool(data.get("_replay"))
        self._turn_results[self.session.id] = {
            **{key: value for key, value in data.items() if key != "_replay"},
            "checks": checks,
            "replay": replay,
        }
        title, color = self._verdict(data)
        model = " ".join(str(data.get("model") or "unknown").split())[:120]
        duration = data.get("duration")
        rate = receipt_rate(data)
        elapsed = (f"{duration:.1f}s" if type(duration) in (int, float)
                   else "time unknown")
        speed = (f"{rate:.1f} tok/s" if rate is not None
                 else "tok/s unknown")
        text = f"{title}  ·  {model}  ·  {elapsed}  ·  {speed}"
        if self._show_turn_metrics:
            tokens = data.get("tokens")
            if type(tokens) in (int, float):
                text += f"  ·  {int(tokens):,} tokens"
            cache_rate = data.get("cache_hit_rate")
            if type(cache_rate) in (int, float):
                text += f"  ·  cache {cache_rate:.0f}%"
            if data.get("cost") is not None:
                text += f"  ·  ${data['cost']:.6f} {data.get('cost_source', 'estimated')}"
        self._notice(text, color, title=title)

    def action_toggle_sidebar(self) -> None:
        self._sidebar_visible = not self._sidebar_visible
        self._last_size = (-1, -1)
        self._apply_layout()
        if self._sidebar_visible and not self.has_class("roomy"):
            self._notice("Sidebar needs 110 columns and 20 rows outside mini mode.")

    def action_verification_modal(self) -> None:
        result = self._turn_results.get(self.session.id)
        if not result:
            self._notice("No turn results in this session.", DIM)
            return
        from .ui.verification import VerificationScreen

        self.push_screen(VerificationScreen(result))

    def action_turn_checks(self) -> None:
        result = self._turn_results.get(self.session.id)
        if not result:
            self._notice("No turn results in this session.", DIM)
            return
        title, color = self._verdict(result)
        self._notice(title, color)
        for entry in result.get("requirements", []):
            self._notice(f"{entry['name']} · {entry['evidence']}", color)
        for check in result.get("checks", []):
            command = check.get("command") or "Project check"
            label = "passed" if check.get("passed") else "failed"
            output = str(check.get("output") or "")[:1500]
            self._notice(f"{command} · {label}\n{output}", color)

    def _refresh_sidebar(self) -> None:
        sidebar = self.query_one("#sidebar", Static)
        if sidebar.display:
            text = self._sidebar_text()
            if sidebar.content != text:
                sidebar.update(text)
            self._last_sidebar_refresh = time.monotonic()

    def _refresh(self) -> None:
        try:
            self._update_run_indicator()
            self._refresh_sidebar()
            banner = self.query_one("#plan-banner", Static)
            banner.display = self._plan or self.config.dangerously_skip_permissions
            warnings = []
            if self._plan:
                warnings.append("Read-only plan · /build")
            if self.config.dangerously_skip_permissions:
                warnings.append("Permission prompts disabled")
            message = " · ".join(warnings)
            if banner.content != message:
                banner.update(message)
            grid = self._grid
            height = self.size.height
            if warnings:
                height -= banner.get_content_height(self.size, self.size, grid.text_width)
            self.set_class(height < 7, "minimal")
            if self._landing and self._landing_notice:
                # Reserve extra wrapped notice lines before choosing the hero
                # and padding. The base layout already allows a one-line hint.
                lines = Text(self._landing_notice[0]).wrap(self.console, grid.text_width)
                height -= max(0, len(lines) - 1)
            self.set_class(height < 18, "short")
            self.set_class(height < 12, "tiny")
            self.set_class(height >= 32, "tall")
            prompt = self.query_one("#prompt", Composer)
            provider = self._provider_id()
            connected = self._provider_connected(provider)
            self._footer_connected = connected
            needs_setup = not connected and not self.config.fallback_models
            if self._landing and not self._busy and needs_setup and self.has_class("tiny"):
                prompt.placeholder = "/connect to get started" if grid.text_width >= 23 else "/connect"
            else:
                prompt.placeholder = self._placeholder()
            if self._landing:
                theme = self.current_theme
                width = grid.width
                self._hero_size = width, height
                self._update_landing_hero(layout=True)
                tagline = (Text.assemble(
                    ("Explore the code. ", theme.foreground),
                    ("Make the change.", f"bold {theme.variables['heading']}"),
                ) if width >= 34 else Text("Your coding workspace.", style=f"bold {theme.foreground}"))
                self.query_one("#landing-tagline", Static).update(tagline)
                workspace = Text()
                workspace.append("Workspace  ", style=theme.variables["secondary-text"])
                workspace.append(
                    _fit_label(self.config.workdir.name or str(self.config.workdir),
                               width - cell_len(workspace.plain)),
                    style=f"bold {theme.primary}")
                self.query_one("#landing-workspace", Static).update(workspace)
                for suffix, label, short, key in (
                    ("commands", "Commands", "Menu", "Ctrl+P"),
                    ("models", "Models", "Model", "Ctrl+L"),
                    ("sessions", "Sessions", "Resume", "Ctrl+R"),
                ):
                    button = self.query_one(f"#landing-{suffix}", Button)
                    # Three equal buttons, two one-cell gaps and two outer margins.
                    if (width - 4) // 3 >= 18:
                        button.label = Text.assemble(
                            label, (f"  {key}", f"not bold {theme.variables['secondary-text']}"))
                    else:
                        button.label = label if width >= 34 else short
                detail = Text()
                if self._landing_notice is not None:
                    message, style = self._landing_notice
                    detail.append(message, style=style)
                elif needs_setup:
                    setup = "Type /connect to choose a provider"
                    if cell_len(setup) > grid.text_width:
                        setup = "/connect to get started" if grid.text_width >= 23 else "/connect"
                    detail.append(setup, style=theme.warning)
                elif "config" in self.agent.mcp.errors:
                    detail.append("MCP configuration invalid · /mcp",
                                  style=theme.warning)
                elif grid.text_width >= 44 and height >= 24:
                    for key, action in (("Enter", "send"), ("Ctrl+J", "newline"),
                                        ("/help", "keys")):
                        if detail:
                            detail.append("  ·  ", style=theme.variables["muted"])
                        detail.append(key, style=f"bold {theme.primary}")
                        detail.append(f" {action}")
                    tips = ("? shortcuts", "@file attach", "!cmd shell",
                            "/timeline edits", "Ctrl+P palette")
                    if detail:
                        detail.append("  ·  ", style=theme.variables["muted"])
                    detail.append("tip: " + tips[int(time.monotonic() // 15) % len(tips)],
                                  style=theme.variables["muted"])
                notice = self.query_one("#landing-detail", Static)
                notice.update(detail)
                notice.set_class(bool(detail), "has-notice")
                notice.set_class(bool(self._landing_notice), "message")
                notice.tooltip = detail if self._landing_notice else None
            footer = self.query_one("#footer", Static)
            footer_text = self._footer_text(connected)
            if footer.content != footer_text:
                footer.update(footer_text)
            if not self._busy:
                self._last_elapsed_second = -1
            state = "configured" if connected else "not configured"
            footer.tooltip = Text(f"{self.config.model}\nProvider {state}")
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            pass

    def _apply_layout(self) -> None:
        width, height = self.size
        if (width, height) == self._last_size:
            return
        self._last_size = (width, height)
        self.set_class(width < 31, "slim")
        narrow = width < 60
        if narrow != self.has_class("narrow"):
            self.set_class(narrow, "narrow")
            for command, row in zip(self._suggestions, self._suggestion_rows):
                row.update(self._suggestion_label(command))
        self.set_class(width >= 110 and height >= 20 and not self._mini, "roomy")
        self.set_class(not self._sidebar_visible, "sidebar-off")
        grid = self._grid
        self.query_one("#workspace-main").styles.padding = (0, grid.right, 0, grid.left)
        self._refresh()

    def _restore_prompt_focus(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        try:
            prompt = self.query_one("#prompt", Composer)
        except Exception as exc:  # noqa: BLE001
            logger.debug("prompt focus unavailable", exc_info=exc)
            return
        if prompt.is_mounted and prompt.display and not prompt.disabled:
            prompt.focus()

    def _set_landing(self, show: bool) -> None:
        if show:
            self._landing_notice = None
        self._landing = show
        if show:
            self.add_class("landing")
        else:
            self.remove_class("landing")
        self._last_size = (-1, -1)
        self._apply_layout()
        if show:
            self.call_after_refresh(self._restore_prompt_focus)

    def on_resize(self, _event: events.Resize) -> None:
        # Apply after Textual has updated App.size for this event.
        self.call_later(self._apply_layout)
        self.call_later(self._sync_virtual_markdown)

    def _sync_virtual_markdown(self) -> None:
        """Refresh the visible window of lazily rendered long answers."""
        try:
            markdown_views = list(self.query(LazyMarkdown))
        except Exception as exc:  # noqa: BLE001
            logger.debug("virtual markdown query failed", exc_info=exc)
            return
        for view in markdown_views:
            try:
                view.schedule_sync()
            except Exception as exc:  # noqa: BLE001
                logger.debug("virtual markdown schedule failed", exc_info=exc)

    def on_click(self, event: events.Click) -> None:
        widget = event.widget
        identifier = getattr(widget, "id", "") or ""
        if "suggestion-row" in getattr(widget, "classes", set()):
            if widget in self._suggestion_rows:
                self._accept_suggestion(self._suggestion_rows.index(widget))
            event.stop()
            return
        if identifier.startswith("activity-tab-"):
            self.action_activity_tab(identifier[len("activity-tab-"):])
            event.stop()
            return
        if identifier.startswith("activity-row-"):
            row_index = getattr(widget, "row_index", None)
            if row_index is None:
                suffix = identifier[len("activity-row-"):]
                row_index = int(suffix) if suffix.isdigit() else 0
            current = self._activity_items[int(row_index)] \
                if 0 <= int(row_index) < len(self._activity_items) else None
            already_selected = bool(
                current and current.get("id") == self._activity_selected
                and self._activity_user_selected
                and current.get("kind") == "agent")
            self.action_activity_select(int(row_index))
            if already_selected:
                # Second click on an agent row enters its session view,
                # mirroring OpenCode's clickable subagent task cards.
                self.action_open_subagent(str(current["id"]))
            try:
                widget.focus()
            except Exception:  # noqa: BLE001
                pass
            event.stop()
            return
        if identifier.startswith("effort-tab-"):
            self._apply_effort(identifier[len("effort-tab-"):])
            event.stop()
            return
        if identifier.startswith("permission-option-"):
            index = identifier.rsplit("-", 1)[-1]
            bar = self.query_one("#permission", PermissionBar)
            if index.isdigit() and int(index) < len(bar.options):
                self._resolve_permission(bar.options[int(index)])
            event.stop()
            return
        if identifier.startswith("permission-"):
            if identifier == "permission-hint" and self._show_permission_review():
                event.stop()
                return
            action = {"permission-allow": "a", "permission-always": "y",
                      "permission-deny": "d"}.get(identifier)
            if action:
                self._resolve_permission(action)
                event.stop()
                return
        if isinstance(self.screen, ModalScreen):
            return
        if widget is not None and widget.id == "jump":
            self._view().follow_end()
            return
        if widget is not None and widget.id == "subagent-dock":
            self.action_activity_tab("agents")
            event.stop()
            return
        if widget is not None and (
                "activity-head" in widget.classes
                or (widget.parent is not None
                    and "activity-head" in widget.parent.classes)):
            target: Any = widget
            while target is not None and not isinstance(target, ActivityGroup):
                target = target.parent
            if isinstance(target, ActivityGroup):
                target.toggle_expanded()
            event.stop()
            return
        if widget is not None and "toggle" in widget.classes:
            target = widget
            while target is not None and not (
                    "tool" in target.classes or "thought-row" in target.classes):
                target = target.parent
            if target is not None:
                if "toggle-tool" in widget.classes and hasattr(target, "toggle_expanded"):
                    target.toggle_expanded()
                elif "toggle-thought" in widget.classes and hasattr(target, "toggle_expanded"):
                    target.toggle_expanded()
            event.stop()
            return
        # Clicking the transcript should return focus to the composer.
        try:
            prompt = self.query_one("#prompt", Composer)
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            return
        if prompt.has_focus:
            return
        if widget is not None and (
                widget is self._view() or self._view() in widget.ancestors):
            prompt.focus()

    def _tick(self) -> None:
        self._apply_layout()
        try:
            self._update_activity_bar()
        except Exception as exc:  # noqa: BLE001
            logger.debug("activity bar update failed", exc_info=exc)
        try:
            if (self._landing and self.screen is self.default_screen
                    and not self.has_class("minimal")
                    and not (self.has_class("tiny") and self.has_class("suggesting"))):
                self._update_landing_hero()
            self._update_run_indicator()
            self._update_jump(self._view())
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            pass
        if not self._busy:
            self._clear_wait()
            self._last_elapsed_second = -1
            return
        try:
            now = time.monotonic()
            self._update_wait()
            if now - self._last_sidebar_refresh >= 0.5:
                self._refresh_sidebar()
            if self._turn_started is not None:
                second = int(max(0.0, now - self._turn_started))
                if second != self._last_elapsed_second:
                    self._last_elapsed_second = second
                    if (not self._landing and self._footer_connected is not None
                            and (self._show_turn_metrics or
                                 "elapsed" in self._statusline_items)):
                        footer = self.query_one("#footer", Static)
                        footer_text = self._footer_text(self._footer_connected)
                        if footer.content != footer_text:
                            footer.update(footer_text)
        except NoMatches:
            # The transcript may be covered by a modal or unmounting.
            pass

    def _flame_frame(self) -> int:
        if self.animation_level == "none":
            return 0
        return int(time.monotonic() * 6) % len(FIRE_FRAMES)

    def _update_landing_hero(self, *, layout: bool = False) -> None:
        frame = self._flame_frame()
        if not layout and frame == self._hero_frame:
            return
        width, height = self._hero_size
        theme = self.current_theme
        hero = landing_hero(foreground=theme.foreground, dark=theme.dark,
                            width=width, height=height, frame=frame)
        # Only size changes need to move the surrounding controls.
        self.query_one("#landing-hero", Static).update(hero, layout=layout)
        self._hero_frame = frame

    def _update_run_indicator(self) -> None:
        state = None
        if self._busy and self._show_wait_status:
            frame = 0
            if self.cancelled.is_set():
                label = "Stopping…"
            elif self._approval_event is not None:
                label = "Awaiting input"
            else:
                now = time.monotonic()
                label = self._model_activity_text or "Agent running"
                if (self._model_activity_text and not label.startswith("Retrying model")
                        and now - self._last_visible >= self.WAIT_NOTICE_SECONDS):
                    label = "Waiting on model stream"
                frame = self._flame_frame()
            compact = self._mini or self.size.height < 22
            state = label, frame, self.current_theme.dark, compact
        if state == self._run_indicator_frame:
            return
        widget = self.query_one("#run-indicator", Static)
        if state is not None:
            label, frame, dark, compact = state
            # Animation frames have identical geometry within each size mode.
            previous = self._run_indicator_frame
            widget.update(run_flame(frame, dark=dark, label=label, compact=compact),
                          layout=previous is None or previous[3] != compact)
        widget.display = state is not None
        self._run_indicator_frame = state

    # ------------------------------------------------------------------ #
    # Activity bar / inspection panel
    # ------------------------------------------------------------------ #
    def _activity_manager(self):
        return getattr(self.agent, "subagent_manager", None)

    def _activity_hub(self):
        return getattr(self.agent, "activity_hub", None)

    def _shell_items(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        seen: set[str] = set()
        processes = getattr(self.agent, "processes", None)
        if processes is not None:
            try:
                for entry in processes.list():
                    seen.add(str(entry["id"]))
                    running = bool(entry.get("running"))
                    try:
                        tail = scrub(processes.log(str(entry["id"]), 3000))
                    except Exception:  # noqa: BLE001
                        tail = ""
                    detail = "\n".join([
                        f"command: {entry.get('command', '')}",
                        f"status: {'running' if running else 'done'} · "
                        f"exit {entry.get('returncode')} · "
                        f"{float(entry.get('elapsed') or 0):.1f}s · "
                        f"pid {entry.get('pid')}",
                        tail[-2000:] if tail else "(no output yet)",
                    ])
                    items.append({
                        "id": str(entry["id"]), "kind": "shell",
                        "cancellable": running,
                        "label": (f"{'●' if running else '○'} "
                                  f"{_one_line(entry.get('command'), 64)} · "
                                  f"exit {entry.get('returncode')} · "
                                  f"{float(entry.get('elapsed') or 0):.1f}s"),
                        "detail": detail,
                    })
            except Exception as exc:  # noqa: BLE001
                logger.debug("shell listing failed", exc_info=exc)
        hub = self._activity_hub()
        if hub is not None:
            for record in hub.list_shells():
                if record["id"] in seen:
                    continue
                running = record["status"] == "running"
                detail = "\n".join([
                    f"command: {record.get('command', '')}",
                    f"status: {record['status']} · exit {record.get('exit_code')} · "
                    f"{float(record.get('elapsed') or 0):.1f}s",
                    (str(record.get("stdout") or "")[-1500:] or "(no stdout)"),
                    (str(record.get("stderr") or "")[-1000:] or "(no stderr)"),
                ])
                items.append({
                    "id": record["id"], "kind": "shell", "cancellable": running,
                    "label": (f"{'●' if running else '○'} "
                              f"{_one_line(record.get('command'), 64)} · "
                              f"{record['status']} · "
                              f"{float(record.get('elapsed') or 0):.1f}s"),
                    "detail": detail,
                })
        return items

    def _activity_items_for(self, tab: str) -> list[dict[str, Any]]:
        if tab == "agents":
            manager = self._activity_manager()
            rows = manager.list() if manager is not None else []
            items = []
            for row in rows:
                lineage = f"depth {row.get('depth', 0)}"
                raw_conversation = row.get("conversation") or []
                if isinstance(raw_conversation, str):
                    conversation_lines = raw_conversation.splitlines()[-12:]
                else:
                    conversation_lines = [f"  {line}" for line in raw_conversation[-12:]]
                detail = "\n".join([
                    f"goal: {row.get('goal', '')}",
                    f"agent: {row.get('agent') or 'general'} · "
                    f"session {row.get('session_id') or row.get('id')} · "
                    f"model: {row.get('model', '')} · {lineage} · "
                    f"parent {row.get('parent_id') or '—'}",
                    f"status: {row.get('status')} · outcome "
                    f"{row.get('outcome') or '—'} · verification "
                    f"{row.get('verification') or '—'} · "
                    f"{float(row.get('elapsed') or 0):.1f}s · "
                    f"{row.get('tokens', 0)} tokens · "
                    f"cost {row.get('cost') if row.get('cost') is not None else 'unknown'}",
                    f"tools: {', '.join(row.get('toolsets') or []) or '—'} · "
                    f"workspace: {row.get('workspace')} "
                    f"{row.get('workspace_path') or ''}".strip(),
                    f"error: {row.get('error') or '—'}",
                    f"answer: {str(row.get('answer') or '')[-800:]}",
                    "conversation:",
                    *conversation_lines,
                ])
                indent = "  " * max(0, min(4, int(row.get("depth") or 0)))
                items.append({
                    "id": str(row["id"]), "kind": "agent",
                    "cancellable": row.get("status") in {"queued", "running", "cancelling"},
                    "label": (f"{indent}{'●' if row.get('status') in {'queued', 'running'} else '○'} "
                              f"{row.get('agent') or 'general'} · "
                              f"{_one_line(row.get('goal'), 44)} · {row.get('status')} · "
                              f"{float(row.get('elapsed') or 0):.1f}s · "
                              f"{row.get('tokens', 0)} tok"),
                    "detail": detail + (
                        "\nchanged: " + ", ".join(
                            str(item.get("path")) for item in
                            (row.get("changed_files") or [])[:8])
                        if row.get("changed_files") else ""),
                })
            return items
        if tab == "shell":
            return self._shell_items()
        if tab == "tasks":
            manager = getattr(self.agent, "tasks", None)
            rows = manager.list() if manager is not None else []
            return [{
                "id": str(row["id"]), "kind": "task",
                "cancellable": row.get("status") in {"queued", "running", "cancelling"},
                "label": (f"{'●' if row.get('status') == 'running' else '○'} "
                          f"{_one_line(row.get('prompt'), 56)} · {row.get('status')} · "
                          f"{float(row.get('elapsed') or 0):.1f}s"),
                "detail": "\n".join([
                    f"prompt: {row.get('prompt', '')}",
                    f"status: {row.get('status')} · {float(row.get('elapsed') or 0):.1f}s",
                    f"error: {row.get('error') or '—'}",
                    f"result: {str(row.get('result') or '')[-800:]}",
                ]),
            } for row in rows]
        if tab == "changes":
            hub = self._activity_hub()
            rows = list(reversed(hub.list_changes())) if hub is not None else []
            self._activity_changes_seen = len(rows)
            items = []
            for row in rows:
                items.append({
                    "id": f"{row.get('path')}:{row.get('at')}", "kind": "change",
                    "cancellable": False,
                    "label": (f"{_one_line(str(row.get('path') or '').replace(chr(92), '/').rsplit('/', 1)[-1], 40)} "
                              f"+{row.get('added', 0)} −{row.get('removed', 0)} · "
                              f"{row.get('action', 'changed')}"),
                    "detail": "\n".join([
                        f"path: {row.get('path', '')}",
                        f"action: {row.get('action', '')} · "
                        f"+{row.get('added', 0)} −{row.get('removed', 0)}",
                    ]),
                })
            return items or [{"id": "", "kind": "change", "cancellable": False,
                              "label": "no file changes recorded yet",
                              "detail": "Edits made by tools in this session appear here."}]
        # logs
        from .diagnostics import current_log_path, log_cursor, log_path_for, read_recent_logs

        path = current_log_path() or log_path_for(self.config)
        lines = read_recent_logs(path, limit=80)
        # Viewing the logs marks them seen: the Logs counter (and therefore
        # bar visibility) only counts lines written after this point. The
        # cursor is (inode, offset), so rotation cannot strand the count.
        self._activity_log_baseline = log_cursor(path)
        self._activity_log_count = 0
        if not lines:
            return [{"id": "", "kind": "log", "cancellable": False,
                     "label": f"no log lines yet · {path}",
                     "detail": f"Diagnostics file: {path}"}]
        return [{
            "id": f"line-{index}", "kind": "log", "cancellable": False,
            "label": _one_line(line, 110), "detail": line,
        } for index, line in enumerate(lines)]

    def _activity_counts(self, active_count: int | None = None) -> dict[str, int]:
        counts = {"agents": 0, "shell": 0, "tasks": 0, "changes": 0,
                  "logs": self._activity_log_count}
        if active_count is None:
            manager = self._activity_manager()
            active_count = len(manager.active_labels()) if manager is not None else 0
        counts["agents"] = active_count
        shell_running: set[str] = set()
        processes = getattr(self.agent, "processes", None)
        if processes is not None:
            try:
                shell_running.update(str(p["id"]) for p in processes.list()
                                     if p.get("running"))
            except Exception:  # noqa: BLE001
                pass
        hub = self._activity_hub()
        if hub is not None:
            running_ids, changes = hub.bar_summary()
            shell_running.update(running_ids)
            counts["changes"] = max(
                0, changes - int(getattr(self, "_activity_changes_seen", 0)))
        counts["shell"] = len(shell_running)
        tasks = getattr(self.agent, "tasks", None)
        if tasks is not None:
            try:
                counts["tasks"] = sum(
                    1 for row in tasks.list()
                    if row.get("status") in {"queued", "running", "cancelling"})
            except Exception:  # noqa: BLE001
                pass
        now = time.monotonic()
        if now - self._activity_log_at >= 1.0:
            self._activity_log_at = now
            try:
                from .diagnostics import count_new_log_lines, current_log_path, log_cursor, log_path_for

                path = current_log_path() or log_path_for(self.config)
                if self._activity_log_baseline is None:
                    # History from previous sessions does not make Logs
                    # "active"; only lines written during this session do.
                    self._activity_log_baseline = log_cursor(path)
                    self._activity_log_count = 0
                else:
                    # Baseline stays fixed until the Logs tab is viewed;
                    # the returned cursor is intentionally not adopted here.
                    self._activity_log_count, _cursor = count_new_log_lines(
                        path, self._activity_log_baseline)
                counts["logs"] = self._activity_log_count
            except Exception:  # noqa: BLE001
                pass
        return counts

    def _update_activity_bar(self) -> None:
        try:
            bar = self.query_one("#activity-bar", ActivityBar)
        except Exception:  # noqa: BLE001
            return
        manager = self._activity_manager()
        running = manager.active_labels() if manager is not None else []
        counts = self._activity_counts(len(running))
        bar.set_counts(counts, self._activity_tab, self._activity_open)
        # The bar exists only while something is active: a running agent,
        # shell or background task, unseen log lines, or the panel itself
        # being open. At idle it takes no screen space at all.
        enabled = getattr(self.config, "activity_bar", True)
        bar.display = bool(enabled and (
            self._activity_open or getattr(self, "_activity_bar_pinned", False)
            or any(counts.values())))
        self._update_subagent_dock(running)
        if self._activity_open:
            self._refresh_activity_panel()

    def _update_subagent_dock(self, running: list[tuple[str, str]]) -> None:
        try:
            dock = self.query_one("#subagent-dock", Static)
        except Exception:  # noqa: BLE001
            return
        if not running or self._landing:
            dock.display = False
            return
        parts = [f"{name or 'subagent'}: {_one_line(goal, 30)}"
                 for name, goal in running[:3]]
        suffix = f" · +{len(running) - 3}" if len(running) > 3 else ""
        text = (
            f"◈ {len(running)} active subagent"
            f"{'s' if len(running) != 1 else ''} · "
            + " · ".join(parts) + suffix + " · F9 details")
        if dock.content != text:
            dock.update(text, layout=False)
        dock.display = True

    def _pin_activity_bar(self) -> None:
        """Reveal the bar because it is about to receive keyboard focus."""
        if not getattr(self, "_activity_bar_pinned", False):
            self._activity_bar_pinned = True
            self._update_activity_bar()

    def _unpin_activity_bar(self) -> None:
        if getattr(self, "_activity_bar_pinned", False):
            self._activity_bar_pinned = False
            self._update_activity_bar()

    def action_activity_tab(self, tab: str = "agents") -> None:
        tab = tab if tab in {"agents", "shell", "tasks", "changes", "logs"} else "agents"
        if self._activity_open and self._activity_tab == tab:
            self.action_activity_close()
            return
        self._activity_tab = tab
        self._activity_open = True
        self._activity_selected = ""
        self._activity_user_selected = False
        self._activity_window = 0
        self._activity_signature = None
        self.set_class(True, "activity-open")
        self._update_activity_bar()

    def action_toggle_activity(self) -> None:
        if self._activity_open:
            self.action_activity_close()
        else:
            self.action_activity_tab(self._activity_tab)

    def action_activity_close(self) -> None:
        self._activity_open = False
        self.set_class(False, "activity-open")
        self._update_activity_bar()

    def action_activity_cycle(self, delta: int) -> None:
        tabs = ["agents", "shell", "tasks", "changes", "logs"]
        index = tabs.index(self._activity_tab) if self._activity_tab in tabs else 0
        self.action_activity_tab(tabs[(index + int(delta)) % len(tabs)])

    def action_activity_move(self, delta: int) -> None:
        if not self._activity_items:
            return
        ids = [item["id"] for item in self._activity_items]
        index = ids.index(self._activity_selected) if self._activity_selected in ids else 0
        index = max(0, min(len(ids) - 1, index + int(delta)))
        self._activity_selected = ids[index]
        self._activity_signature = None
        self._refresh_activity_panel()

    def action_activity_select(self, index: int) -> None:
        if 0 <= int(index) < len(self._activity_items):
            self._activity_selected = self._activity_items[int(index)]["id"]
            self._activity_user_selected = True
            self._activity_signature = None
            self._refresh_activity_panel()

    def action_activity_activate(self, index: int) -> None:
        """Enter on a row: select it, and open agents in their session view."""
        self.action_activity_select(index)
        item = self._selected_activity_item()
        if item is not None and item.get("kind") == "agent" and item.get("id"):
            self.action_open_subagent(str(item["id"]))

    def action_activity_open_selected(self) -> None:
        item = self._selected_activity_item()
        if item is not None and item.get("kind") == "agent" and item.get("id"):
            self.action_open_subagent(str(item["id"]))

    def action_open_subagent(self, agent_id: str) -> None:
        """Enter a subagent's full session view (main-agent transcript)."""
        manager = self._activity_manager()
        if manager is None or manager.get(agent_id) is None:
            self._notice("subagent not found", DIM)
            return
        if isinstance(self.screen, SubagentScreen):
            self.screen._switch(agent_id)
            return
        self.push_screen(SubagentScreen(agent_id))

    def _selected_activity_item(self) -> dict[str, Any] | None:
        for item in self._activity_items:
            if item["id"] == self._activity_selected:
                return item
        return self._activity_items[0] if self._activity_items else None

    def action_cancel_activity(self) -> None:
        item = self._selected_activity_item()
        if item is None:
            return
        if not item.get("cancellable"):
            self._notice("nothing cancellable selected", DIM)
            return
        target = item["id"]
        if item["kind"] == "agent":
            manager = self._activity_manager()
            done = bool(manager and manager.cancel(target))
            self._notice(f"agent {target} cancelling" if done else
                         "agent already finished", WARNING if done else DIM)
        elif item["kind"] == "shell":
            processes = getattr(self.agent, "processes", None)
            hub = self._activity_hub()
            done = False
            if processes is not None and processes.get(target) is not None:
                processes.kill(target)
                done = True
            elif hub is not None and hub.cancel_shell(target):
                done = True
            self._notice(f"shell {target} stopped" if done else
                         "shell already finished", WARNING if done else DIM)
        elif item["kind"] == "task":
            tasks = getattr(self.agent, "tasks", None)
            done = bool(tasks and tasks.cancel(target))
            self._notice(f"task {target} cancelling" if done else
                         "task already finished", WARNING if done else DIM)
        self._activity_signature = None
        self._update_activity_bar()

    def _refresh_activity_panel(self) -> None:
        try:
            panel = self.query_one("#activity-panel", ActivityPanel)
            self.query_one("#activity-rows")  # validate panel is mounted
            detail_widget = self.query_one("#activity-detail", Static)
            title_widget = self.query_one("#activity-title", Static)
        except Exception:  # noqa: BLE001
            return
        items = self._activity_items_for(self._activity_tab)
        self._activity_items = items
        if self._activity_selected not in {item["id"] for item in items}:
            self._activity_selected = items[0]["id"] if items else ""
        # Windowed rendering: the fixed widget pool shows the slice around
        # the selection, so lists longer than the pool stay navigable and
        # the selected row is always visible.
        selected_index = next(
            (i for i, item in enumerate(items)
             if item["id"] == self._activity_selected), 0)
        window = int(getattr(self, "_activity_window", 0) or 0)
        page = 8
        if selected_index < window:
            window = selected_index
        elif selected_index >= window + page:
            window = selected_index - page + 1
        window = max(0, min(window, max(0, len(items) - page)))
        self._activity_window = window
        visible = items[window:window + page]
        signature = (self._activity_tab, self._activity_selected, window,
                     tuple((item["id"], item["label"]) for item in visible))
        selected = self._selected_activity_item()
        title = f"{self._activity_tab.capitalize()} · {len(items)}"
        if title_widget.render().plain != title:
            title_widget.update(title)
        if signature != self._activity_signature:
            self._activity_signature = signature
            pool = getattr(panel, "row_widgets", [])
            for index, row in enumerate(pool):
                if index < len(visible):
                    item = visible[index]
                    row.row_index = window + index
                    if row.render().plain != item["label"]:
                        row.update(item["label"])
                    row.set_class(item["id"] == self._activity_selected, "selected")
                    row.display = True
                else:
                    row.display = False
        detail = (str(selected.get("detail") or "") if selected else "")
        if detail != self._activity_detail_text:
            self._activity_detail_text = detail
            detail_widget.update(detail or "nothing here yet")
        panel.tooltip = "↑↓ select · Enter opens subagent · Del cancels · Esc closes"

    def _on_subagent_event(self, data: dict[str, Any]) -> None:
        summary = str(data.get("summary") or "")
        parent_id = str(data.get("parent_id") or "")
        own_parent = str(getattr(getattr(self.agent, "lineage", None),
                                 "agent_id", "") or self.session.id)
        foreign = bool(parent_id and parent_id != own_parent)
        if summary and not foreign:
            self._last_update_text = summary
        kind = str(data.get("kind") or "")
        if data.get("background") and kind in {"done", "failed", "cancelled", "timeout"}:
            agent = str(data.get("agent") or "subagent")
            session = str(data.get("session_id") or data.get("agent_id") or "")
            style = SUCCESS if kind == "done" else WARNING if kind in {"cancelled", "timeout"} else ERROR
            if foreign:
                # A child from another session may only mark that session
                # unread; it must not wake or notify the active one.
                self._mark_session_unread(parent_id)
            else:
                self._notice(f"subagent {agent} {kind} · {summary}"
                             + (f" · /subagents log {session[:8]}" if session else ""),
                             style)
                if (getattr(self.config, "wake_on_subagent", False)
                        and kind == "done" and not self._busy):
                    self._submit(f"[subagent result] {agent} finished: {summary}")
        self._activity_signature = None
        self._update_activity_bar()

    # ------------------------------------------------------------------ #
    # Transcript primitives
    # ------------------------------------------------------------------ #
    def _view(self) -> MessagesView:
        return self.query_one("#messages", MessagesView)

    def _update_jump(self, view: MessagesView) -> None:
        jump = self.query_one("#jump", Static)
        if view.following:
            view.new_entries = 0
        if view.new_entries != self._jump_count:
            self._jump_count = view.new_entries
            count = "999+" if self._jump_count > 999 else str(self._jump_count)
            jump.update(f"↓ {count} new · latest · Ctrl+End" if self._jump_count
                        else "↓ jump to latest · Ctrl+End")
        jump.display = not self._landing and not view.following

    def _add(self, widget: Widget, focus_top: bool = False) -> None:
        if self._landing:
            self._set_landing(False)
        view = self._view()
        stick = view.following
        if not stick:
            view.new_entries = min(1000, view.new_entries + 1)
        view.mount(widget)
        if focus_top:
            def scroll() -> None:
                view.scroll_to_widget(widget, top=True, animate=False)
            # Wait until the widget has a virtual region.
            self.set_timer(0.05, scroll, name=f"scroll-{time.monotonic()}")
        elif stick:
            self._scroll_if_sticky()

    def _add_activity(self, widget: Widget, category: str) -> None:
        if self._activity is None:
            self._activity = ActivityGroup()
            self._add(self._activity)
        self._activity.add(widget, category)

    def _end_activity_group(self) -> None:
        """Close the current activity group without clearing active reasoning.

        Answer previews can begin while the current step's reasoning row is
        still waiting for its final thought event. The preview must start a
        new transcript section, but the reasoning pointer still belongs to
        that thought row so the final event updates it instead of duplicating
        it. True turn/step boundaries keep using ``_end_activity``.
        """
        self._activity = None

    def _end_activity(self) -> None:
        self._end_activity_group()
        self._reset_reasoning()

    def _stream_reasoning(self, text: str) -> None:
        """Put provider thinking in the normal, collapsible thought row."""
        if not text:
            return
        self._reasoning_streamed = True
        self._reasoning_text = (self._reasoning_text + text)[-20_000:]
        if not self._show_thinking:
            return
        if self._reasoning_row is None:
            self._reasoning_row = ThoughtRow(self._reasoning_text)
            self._add_activity(self._reasoning_row, "thought")
        if not self._reasoning_flush_pending:
            # Flush on the next refresh cycle, not a timed delay: a timer
            # raced pilot/test pauses on loaded platforms (Windows CI saw
            # only the first chunk). call_after_refresh coalesces bursts
            # the same way without the nondeterministic lag.
            self._reasoning_flush_pending = True
            self.call_after_refresh(self._flush_reasoning)

    def _flush_reasoning(self) -> None:
        self._reasoning_flush_pending = False
        self._reasoning_timer = None
        if self._reasoning_row is not None:
            self._reasoning_row.set_text(self._reasoning_text)
            self._scroll_if_sticky()

    def _reset_reasoning(self) -> None:
        self._reasoning_row = None
        self._reasoning_text = ""
        self._reasoning_streamed = False
        if self._reasoning_timer is not None:
            try:
                self._reasoning_timer.stop()
            except Exception as exc:  # noqa: BLE001
                logger.debug("swallowed exception", exc_info=exc)
            self._reasoning_timer = None
            self._reasoning_flush_pending = False

    def _finish_reasoning(self, text: str) -> bool:
        if self._reasoning_timer is not None:
            try:
                self._reasoning_timer.stop()
            except Exception as exc:  # noqa: BLE001
                logger.debug("swallowed exception", exc_info=exc)
            self._reasoning_timer = None
            self._reasoning_flush_pending = False
        if self._reasoning_row is not None or self._reasoning_streamed:
            final = text.strip() or self._reasoning_text
            if self._reasoning_row is not None:
                self._reasoning_row.set_text(final)
            self._history.append(f"({_one_line(final, 700)})")
            self._reasoning_row = None
            self._reasoning_text = ""
            self._reasoning_streamed = False
            return True
        return False

    def _scroll_if_sticky(self) -> None:
        if not self._follow_pending and self._view().following:
            self._follow_pending = True
            self.call_after_refresh(self._follow_view)

    def _follow_view(self) -> None:
        self._follow_pending = False
        view = self._view()
        if view.following:
            view.follow_end()

    def _hold_transcript_position(self) -> None:
        # Opening evidence is an explicit request to read this position,
        # not to jump past the expanded material on the next streamed delta.
        view = self._view()
        if not view.following:
            return
        view.following = False

        def sync() -> None:
            if not view.is_mounted:
                return
            view.following = view.scroll_y >= view.max_scroll_y
            self._update_jump(view)

        try:
            screen = view.screen
            signal = getattr(screen, "screen_layout_refresh_signal", None)
        except Exception:  # noqa: BLE001
            screen = None
            signal = None
        if signal is None:
            self.call_after_refresh(sync)
            return

        def after_layout(_screen: Any = None) -> None:
            try:
                signal.unsubscribe(view)
            except Exception:  # noqa: BLE001
                pass
            sync()

        try:
            signal.subscribe(view, after_layout)
        except Exception:  # noqa: BLE001
            self.call_after_refresh(sync)

    def _clear_wait(self) -> None:
        if self._wait_row is None:
            return
        try:
            self._wait_row.remove()
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
        self._wait_row = None
        self._wait_second = -1

    def _update_wait(self) -> None:
        if not self._busy or self._landing or not self._show_wait_status:
            self._clear_wait()
            return
        silence = time.monotonic() - self._last_visible
        urgent = self._last_update_text.startswith(("Retrying model", "Stopping"))
        if silence < self.WAIT_NOTICE_SECONDS and not urgent:
            self._clear_wait()
            return
        seconds = int(silence)
        if self._wait_row is None:
            # The execution group stays alive across heartbeat episodes:
            # one unified, expandable component per execution stretch
            # instead of a new fragment after every long model wait.
            self._wait_row = WaitRow()
            self._add(self._wait_row)
            self._wait_second = -1
        if seconds != self._wait_second:
            self._wait_second = seconds
            last = self._last_update_text
            if last.startswith("Verifying: "):
                last = f"Esc stops check · {last.removeprefix('Verifying: ')}"
            self._wait_row.update_elapsed(seconds, last, model_wait=bool(self._model_activity_text))
            self._scroll_if_sticky()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if isinstance(self.screen, ModalScreen) and action in {
                "page_up", "page_down", "jump_latest"}:
            return False
        return True

    def action_page_up(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        self._view().scroll_page_up(animate=False)

    def action_page_down(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        self._view().scroll_page_down(animate=False)

    def action_jump_latest(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        view = self._view()
        view.follow_end()
        self._update_jump(view)

    def _show_welcome(self) -> None:
        self._notice("Start with a prompt or type /help.")

    def _add_user(self, prompt: str) -> None:
        self._end_activity()
        self._add(UserMessage(prompt))
        self._history.append(f"> {prompt}")
        self._history.append("")

    def _add_thought(self, thought: str) -> None:
        snippet = _one_line(thought, 700)
        if not snippet:
            return
        row = ThoughtRow(thought)
        row.display = self._show_thinking
        self._add_activity(row, "thought")
        self._history.append(f"({snippet})")

    def _add_progress(self, text: str) -> None:
        """Show a model-chosen progress note outside the activity toggle.

        Progress is conversation-level narration, so it stays visible at
        transcript level -- but while a turn is running it must not split
        the unified execution group into a fragment per milestone.
        """
        snippet = _one_line(text, 280)
        if not snippet:
            return
        if not (self._busy or getattr(self, "_in_replay", False)):
            self._end_activity()
        self._add(ProgressRow(snippet))
        self._history.append(f"✻ {snippet}")

    def _notice(self, text: str, style: str = DIM, *, title: str = "") -> None:
        theme = self.current_theme
        style = {DIM: theme.variables["secondary-text"], FAINT: theme.variables["muted"],
                 SUCCESS: theme.success, WARNING: theme.warning, ERROR: theme.error,
                 ACCENT: theme.primary}.get(style, style)
        if getattr(self, "_landing", False):
            self._landing_notice = (_one_line(text, 150), style)
            self._history.append(f"· {text}")
            self._refresh()
            return
        # Plain notices during a running turn (status, context, steering)
        # are part of the same execution stretch: keep the unified group
        # alive. Replay counts as running for grouping (deterministic
        # live/replay parity). Titled notices are verdicts (boundaries).
        if title or not (self._busy or getattr(self, "_in_replay", False)):
            self._end_activity()
        content = Text()
        if getattr(self, "timestamps", False):
            content.append(time.strftime("[%H:%M] "), style=theme.variables["muted"])
        content.append("• ", style=style if title else theme.variables["muted"])
        if title:
            content.append(title, style=f"bold {style}")
            content.append(text[len(title):])
        else:
            content.append(text, style=style)
        self._add(Static(content, classes="system", markup=False))
        self._history.append(f"· {text}")

    def _error(self, text: str) -> None:
        self._end_activity()
        content = Text()
        content.append("! ", style="bold")
        content.append(text)
        self._add(Static(content, classes="error", markup=False))
        self._history.append(f"! {text}")

    def _add_answer(self, answer: str) -> None:
        self._flush_live()
        if not answer.strip():
            self._clear_live()
            return
        self._end_activity()
        if self._live_row is not None and self._live is not None:
            row, preview = self._live_row, self._live
            self._clear_live(remove_row=False)
            row.settle(answer, preview, self._scroll_if_sticky)
        else:
            self._clear_live()
            self._add(AnswerBlock(answer))
        self._history.append(answer)
        self._history.append("")

    def _diff_sections(self) -> dict[str, str]:
        """Per-file diffs since the latest step snapshot, for the modal viewer."""
        snapshots = self.agent.step_snapshots
        if not snapshots:
            return {}
        sections: dict[str, str] = {}
        for snapshot in snapshots:
            cid = snapshot.get("checkpoint")
            if not cid:
                continue
            path = self.agent.checkpoints.directory / f"{cid}.json"
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for relative, old in (record.get("files") or {}).items():
                target = (self.config.workdir / relative).resolve()
                if is_sensitive(target) or is_control(target):
                    continue
                current = (target.read_text(encoding="utf-8", errors="replace")
                           if target.exists() else None)
                if current == old:
                    continue
                lines = list(difflib.unified_diff(
                    (old or "").splitlines(), (current or "").splitlines(),
                    fromfile=f"a/{relative}", tofile=f"b/{relative}", lineterm=""))
                sections[relative] = "\n".join(scrub(line) for line in lines[:80])
        if sections:
            return sections
        path = self.agent.checkpoints.directory / f"{snapshots[-1]['checkpoint']}.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        for relative, old in (record.get("files") or {}).items():
            target = (self.config.workdir / relative).resolve()
            if is_sensitive(target) or is_control(target):
                continue
            current = (target.read_text(encoding="utf-8", errors="replace")
                       if target.exists() else None)
            if current == old:
                continue
            lines = list(difflib.unified_diff(
                (old or "").splitlines(), (current or "").splitlines(),
                fromfile=f"a/{relative}", tofile=f"b/{relative}", lineterm=""))
            sections[relative] = "\n".join(scrub(line) for line in lines[:80])
        return sections

    def _git_diff_sections(self) -> dict[str, str]:
        from .gitdiff import run as git_diff

        output, ok = git_diff(self.config.workdir, "all")
        if not ok or not output or output == "(no changes)":
            return {}
        sections: dict[str, str] = {}
        current = ""
        buffer: list[str] = []

        def flush() -> None:
            if current and buffer:
                sections[current] = "\n".join(
                    scrub(line) for line in buffer[:200])

        for line in output.splitlines():
            if line.startswith("diff --git "):
                flush()
                buffer = [line]
                parts = line.split(" b/", 1)
                current = parts[1] if len(parts) > 1 else line[11:]
            elif current:
                buffer.append(line)
        flush()
        return sections

    def action_diff_viewer(self) -> None:
        from .ui.diff_view import DiffScreen

        step = self._diff_sections()
        git = self._git_diff_sections()
        sources: dict[str, dict[str, str]] = {}
        if step:
            sources["step"] = step
        if git:
            sources["git"] = git
        if not sources:
            self._notice("no changes to review", DIM)
            return
        self.push_screen(DiffScreen({}, "diff", sources=sources))

    def _add_diff(self) -> None:
        snaps = self.agent.step_snapshots
        if not snaps:
            self._notice("no step snapshots yet")
            return
        cid = snaps[-1]["checkpoint"]
        path = self.agent.checkpoints.directory / f"{cid}.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._error("could not read the latest snapshot")
            return
        rows: list[str] = []
        for relative, old in (record.get("files") or {}).items():
            target = (self.config.workdir / relative).resolve()
            if is_sensitive(target) or is_control(target):
                continue
            current = target.read_text(encoding="utf-8", errors="replace") if target.exists() else None
            if current == old:
                continue
            diff = difflib.unified_diff(
                (old or "").splitlines(), (current or "").splitlines(),
                fromfile=f"a/{relative}", tofile=f"b/{relative}", lineterm="",
            )
            rows.extend(scrub(line) for line in list(diff)[:60])
        if not rows:
            self._notice("no changes since the latest step snapshot", SUCCESS)
            return
        for line in rows[:120]:
            self._notice(line, WARNING if line.startswith("+") and not line.startswith("+++")
                         else ERROR if line.startswith("-") and not line.startswith("---")
                         else DIM)
        self._history.append("\n".join(rows))

    def _add_table(self, headers: list[str], rows: list[tuple[Any, ...]],
                   history_title: str = "") -> None:
        self._end_activity()
        table = Table(
            box=box.SIMPLE_HEAD,
            show_edge=False,
            pad_edge=False,
            expand=False,
            padding=(0, 1),
            header_style=f"bold {self.current_theme.primary}",
            border_style=self.current_theme.variables["muted"],
        )
        for index, header in enumerate(headers):
            table.add_column(
                header,
                style="bold" if index == 0 else "",
                no_wrap=index == 0 and not self.has_class("narrow"),
                overflow="fold",
            )
        for row in rows:
            table.add_row(*(Text(str(cell)) for cell in row))
        # Command output is read from the top; keep its header in view even
        # when the table is taller than the transcript viewport.
        self._add(Static(table, classes="table", markup=False), focus_top=True)
        if history_title:
            self._history.append(history_title)
            for row in rows:
                self._history.append("  " + "  ".join(str(cell) for cell in row))

    # ------------------------------------------------------------------ #
    # Streaming
    # ------------------------------------------------------------------ #
    def _smooth_stream_enabled(self) -> bool:
        if not getattr(self.config, "smooth_stream", True):
            return False
        if getattr(self.config, "reduced_motion", False):
            return False
        return getattr(self, "animation_level", "") != "none"

    def _schedule_live_refresh(self) -> None:
        if not self._live_refresh_pending:
            self._live_refresh_pending = True
            self.call_after_refresh(self._render_live)

    def _ensure_live_timer(self) -> None:
        if self._live_timer is not None or not self._live_stream.animating:
            return
        if not self._smooth_stream_enabled():
            return
        try:
            self._live_timer = self.set_interval(
                FRAME_INTERVAL, self._live_frame, name="live-stream")
        except Exception as exc:  # noqa: BLE001
            logger.debug("live frame timer unavailable", exc_info=exc)
            self._live_timer = None
            self._live_stream.flush()
            self._schedule_live_refresh()

    def _stop_live_timer(self) -> None:
        timer = self._live_timer
        self._live_timer = None
        if timer is not None:
            try:
                timer.stop()
            except Exception as exc:  # noqa: BLE001
                logger.debug("swallowed exception", exc_info=exc)

    def _live_frame(self) -> None:
        if not self._live_stream.animating:
            self._stop_live_timer()
            return
        now = time.monotonic()
        # Coalesce animation frames against the measured render cost.  If a
        # terminal/theme makes one update expensive, reveal fewer frames per
        # second instead of queueing multi-hundred-ms stalls.  The pacing math
        # uses elapsed time, so characters/sec stay constant.
        if now < self._live_next_frame_at:
            return
        smooth = self._smooth_stream_enabled()
        changed = self._live_stream.advance(now, smooth=smooth)
        if changed:
            self._schedule_live_refresh()
        if not self._live_stream.animating:
            self._stop_live_timer()

    def _flush_live(self) -> None:
        self._stop_live_timer()
        changed = self._live_stream.flush()
        self._live_text = self._live_stream.target_text()
        if changed and self._live is not None:
            self._render_live()

    def _append_live_delta(self, piece: str) -> None:
        if not piece:
            return
        old_text = self._live_stream.target_text()
        smooth = self._smooth_stream_enabled()
        self._live_stream.append_tail(
            piece, now=time.monotonic(), smooth=smooth)
        self._live_text = self._live_stream.target_text()
        if self._live_text == old_text:
            return
        self._last_update_text = "writing answer"
        self._schedule_live_refresh()
        if self._live_stream.animating:
            self._ensure_live_timer()
        else:
            self._stop_live_timer()

    def _set_answer_segment(self, text: str, tps: Any = None) -> None:
        text = str(text or "")
        if not text:
            # Steering clears any accepted prefix; an empty segment is
            # authoritative, including when the row was only provisional.
            self._clear_live()
            return
        old_text = self._live_stream.target_text()
        smooth = self._smooth_stream_enabled()
        self._live_stream.accept_segment(
            text, now=time.monotonic(), tps=tps, smooth=smooth)
        self._live_text = self._live_stream.target_text()
        if self._live_text == old_text and not self._live_stream.animating:
            return
        self._last_update_text = "writing answer"
        self._schedule_live_refresh()
        if self._live_stream.animating:
            self._ensure_live_timer()
        else:
            self._stop_live_timer()

    def _render_live(self) -> None:
        started = time.perf_counter()
        self._live_refresh_pending = False
        self._live_text = self._live_stream.target_text()
        prefix = self._live_text.lstrip()[:3]
        if not prefix or prefix.startswith(("```", "{")) or "```".startswith(prefix):
            return
        if self._live is None:
            self._start_live()
        if self._live is not None:
            if not self._smooth_stream_enabled():
                self._live_stream.flush()
            visible = self._live_stream.visible_text()
            if len(visible) > PREVIEW_LIMIT:
                # Bound the transient preview text as before. Don't roll the
                # text under someone reading above.
                if not self._view().following and self._live.content:
                    return
                visible = "…\n" + visible[-PREVIEW_LIMIT:]
            try:
                view = self._view()
                width = view.content_size.width or view.size.width or 40
            except Exception:
                width = 40
            if isinstance(self._live, LivePreview):
                self._live.update_preview(
                    visible, self.current_theme.primary, width=width)
            else:
                text = Text(visible)
                text.append("▍", style=self.current_theme.primary)
                self._live.update(text)
            self._scroll_if_sticky()
        if self._live_timer is not None:
            # Measure after the paint/layout refresh, then adapt smooth frame
            # pacing to the observed cost.
            self.call_after_refresh(self._measure_live_frame, started)

    def _measure_live_frame(self, started: float) -> None:
        elapsed = time.perf_counter() - started
        self._live_render_cost = (
            elapsed if self._live_render_cost <= 0
            else 0.7 * self._live_render_cost + 0.3 * elapsed
        )
        # Keep at least a frame interval between rendered animation frames and
        # scale back gracefully when rendering itself costs more than a frame.
        self._live_next_frame_at = time.monotonic() + max(
            FRAME_INTERVAL, self._live_render_cost * 1.5)

    def _clear_live(self, *, remove_row: bool = True) -> None:
        self._stop_live_timer()
        if remove_row and self._live_row is not None:
            self._live_row.remove()
        self._live = None
        self._live_row = None
        self._live_text = ""
        self._live_stream.clear()

    def _stream_reset(self) -> None:
        """Roll back provisional text; keep accepted prefix, reset reasoning."""
        smooth = self._smooth_stream_enabled()
        old_text = self._live_stream.target_text()
        old_visible = self._live_stream.visible_text()
        self._live_stream.rollback_tail()
        if not smooth:
            self._live_stream.flush()
        self._live_text = self._live_stream.target_text()
        if not self._live_text:
            self._clear_live()
        else:
            if self._live_stream.visible_text() != old_visible or self._live_text != old_text:
                self._schedule_live_refresh()
            if self._live_stream.animating:
                self._ensure_live_timer()
            else:
                self._stop_live_timer()
        self._reset_reasoning()

    def _start_live(self) -> None:
        if self._live_row is not None:
            return
        # A preview starts the answer section below the current activity
        # group, but it is not a turn/step boundary: keep any active
        # streamed-reasoning row pointer so its final thought updates in place.
        self._end_activity_group()
        self._live = LivePreview("", classes="stream", markup=False)
        self._live_row = AnswerBlock(self._live)
        self._add(self._live_row)

    # ------------------------------------------------------------------ #
    # Tool rendering
    # ------------------------------------------------------------------ #
    def _tool_detail(self, name: str, args: dict[str, Any]) -> str:
        if name in {"terminal", "execute_code", "process"}:
            return _one_line(args.get("command") or args.get("action")
                             or args.get("code", ""), 68)
        for key in DETAIL_KEYS:
            if args.get(key):
                return _one_line(args[key], 68)
        return _one_line(json.dumps(args, ensure_ascii=False), 68)

    def _tool_head(self, name: str, args: dict[str, Any], state: str,
                   duration: float | None = None) -> Text:
        title = TITLES.get(name, name)
        detail = self._tool_detail(name, args)
        theme = self.current_theme
        color = {"running": theme.primary, "ok": theme.success, "error": theme.error}[state]
        icon = {"running": "◌", "ok": "✓", "error": "✕"}[state]
        text = Text()
        text.append(f"{icon} ", style=f"bold {color}")
        text.append(title, style=f"bold {theme.foreground}")
        if detail and detail != "{}":
            text.append(f"  {detail}")
        if duration is not None:
            text.append(f"  ·  {duration:.1f}s", style=theme.variables["muted"])
        return text

    def _result_lines(self, name: str, result: str) -> tuple[list[str], bool]:
        try:
            data: Any = json.loads(result)
        except (json.JSONDecodeError, TypeError):
            limit = 2200 if getattr(self, "_verbose_output", False) else 220
            return [_one_line(result, limit)], False

        if isinstance(data, dict) and data.get("error"):
            return [_one_line(data["error"], 220)], True
        if not isinstance(data, dict):
            return [_one_line(data, 220)], False

        if name in {"terminal", "execute_code"}:
            out = str(data.get("stdout") or "").strip()
            err = str(data.get("stderr") or "").strip()
            if out:
                lines = [_one_line(line, 220) for line in out.splitlines() if line.strip()]
                summary = lines[:3] + ([f"… {len(lines) - 3} more lines"]
                                       if len(lines) > 3 else [])
                code = data.get("exit_code")
                if isinstance(code, int):
                    summary.append(f"exit {code}")
                return summary, False
            if err:
                return [_one_line(line, 220) for line in err.splitlines()[:2]], True
            code = data.get("exit_code", 0)
            return ([f"exit {code}"], code not in (0, None))
        if name == "read_file":
            total = data.get("total_lines")
            return [_plural(total, "line") if isinstance(total, int)
                    else f"{total} lines"], False
        if name == "write_file":
            if isinstance(data.get("added"), int) and isinstance(data.get("removed"), int):
                return [f"+{data['added']} −{data['removed']}"], False
            return [f"wrote {data.get('bytes', '?')} bytes"], False
        if name == "patch":
            if isinstance(data.get("added"), int) and isinstance(data.get("removed"), int):
                return [f"+{data['added']} −{data['removed']}"], False
            return [f"changed {data.get('changed', '?')} chars"], False
        if name == "apply_patch" and isinstance(data.get("applied"), list):
            lines = []
            for item in data["applied"][:4]:
                if not isinstance(item, dict):
                    continue
                label = str(item.get("path") or "file").replace("\\", "/").rsplit("/", 1)[-1]
                if isinstance(item.get("added"), int):
                    lines.append(f"{label} +{item['added']} −{item.get('removed', 0)}")
                else:
                    lines.append(f"{label} {item.get('action', 'changed')}")
            return lines or [_plural(len(data["applied"]), "file")], False
        if name == "delegate_tasks":
            summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
            done = int(summary.get("done") or 0)
            total = int(summary.get("total") or len(data.get("results") or []))
            failed = int(summary.get("failed") or 0) + int(summary.get("cancelled") or 0) \
                + int(summary.get("timeout") or 0)
            line = f"Delegated {total} tasks · {done} done"
            if failed:
                line += f" · {failed} not completed"
            lines = [line]
            for item in (data.get("results") or [])[:3]:
                if isinstance(item, dict):
                    lines.append(_one_line(item.get("answer") or item.get("error")
                                           or item.get("status"), 160))
            return lines, failed > 0
        if name == "web_search":
            results = data.get("results") or []
            lines = [_plural(len(results), "result")]
            for item in results[:2]:
                title = _one_line(item.get("title", ""), 70)
                url = _one_line(item.get("url", ""), 70)
                if title:
                    lines.append(title)
                if url:
                    lines.append(url)
            return lines[:3], False
        if name == "web_fetch":
            title = data.get("title") or data.get("url") or ""
            lines = [f"HTTP {data.get('status', '?')}"]
            if title:
                lines.append(_one_line(title, 120))
            return lines, False
        if name == "http_request":
            return [f"HTTP {data.get('status', '?')}"], False
        if name in {"glob", "list_directory"}:
            items = data.get("matches") or data.get("entries") or []
            label = "file" if name == "glob" else "entry"
            plural = "entries" if label == "entry" else None
            lines = [_plural(len(items), label, plural)]
            for item in items[:2]:
                lines.append(_one_line(item, 100))
            return lines, False
        if name == "grep":
            hits = data.get("hits") or []
            lines = [_plural(len(hits), "match", "matches")]
            lines.extend(_one_line(hit, 140) for hit in hits[:2])
            return lines, False
        if name == "calculator":
            return [f"= {data.get('result', '?')}"], False
        if name in {"delegate_task", "subagent"}:
            agent = data.get("agent") or data.get("agent_name") or "general"
            status = str(data.get("status") or "done")
            session = data.get("session_id") or data.get("id") or ""
            model = data.get("model") or ""
            lines = [f"{agent} · {status}"
                     + (f" · model {model}" if model else "")
                     + (f" · session {str(session)[:12]}" if session else "")]
            changed = data.get("changed_files") or []
            if isinstance(changed, list) and changed:
                parts = [f"{str(item.get('path', '')).rsplit('/', 1)[-1]} "
                         f"+{item.get('added', 0)} −{item.get('removed', 0)}"
                         for item in changed[:4] if isinstance(item, dict)]
                if parts:
                    lines.append("changed: " + ", ".join(parts))
            if data.get("background") and status == "running":
                lines.append("running in the background — /subagents list")
            elif data.get("error"):
                lines.append(_one_line(data["error"], 220))
            elif data.get("answer"):
                lines.append(_one_line(data.get("answer"), 220))
            failed = status in {"failed", "timeout", "cancelled"} or bool(data.get("error"))
            return lines, failed
        if name == "todo":
            result = data.get("result")
            if isinstance(result, list):
                return [_plural(len(result), "item")], False
            return [_one_line(result or data, 160)], False
        if name == "memory":
            if data.get("saved"):
                return ["saved to memory"], False
            items = data.get("items")
            if isinstance(items, list):
                return [_plural(len(items), "memory", "memories")], False
            return [_one_line(data, 160)], False
        if name == "use_skill":
            return [f"loaded {data.get('skill', 'skill')}"], False
        if name == "verify":
            output = str(data.get("output") or "")
            first = next((line.strip() for line in output.splitlines()
                          if line.strip()), "")
            state = "passed" if data.get("passed") else "failed"
            lines = [f"{state} (exit {data.get('exit_code', '?')})"]
            if first:
                lines.append(_one_line(first, 160))
            return lines, not bool(data.get("passed"))
        if name == "undo":
            return [f"{len(data.get('restored') or [])} file(s) restored"], bool(data.get("error"))
        if name == "session_search":
            return [_plural(len(data.get('matches') or []), "match", "matches")], False
        if data.get("content") and data.get("server"):
            return [_one_line(data["content"], 220)], bool(data.get("is_error"))

        flat = _one_line(json.dumps(data, ensure_ascii=False), 220)
        return [flat], False

    @staticmethod
    def _bounded_lines(lines: list[str], limit: int = 24) -> list[str]:
        if len(lines) <= limit:
            return lines
        return lines[:limit] + [f"… {len(lines) - limit} more lines"]

    def _edit_preview(self, name: str, args: dict[str, Any]) -> list[str]:
        """Show the code an edit writes, not only its byte count."""
        if name == "write_file":
            content = str(args.get("content") or "")
            if not content:
                return []
            lines = content.splitlines()
            return self._bounded_lines(["content:"] + [f"+{line}" for line in lines])
        if name == "apply_patch":
            patch = str(args.get("patch_text") or "")
            return self._bounded_lines(patch.splitlines()) if patch else []
        if name == "patch":
            mode = str(args.get("mode") or "replace")
            old = str(args.get("old") or "")
            new = str(args.get("new") or "")
            if not old and not new:
                return []
            if mode in {"append", "prepend"}:
                return self._bounded_lines([f"{mode}:"] +
                                           [f"+{line}" for line in new.splitlines()])
            diff = list(difflib.unified_diff(
                old.splitlines(), new.splitlines(),
                fromfile="before", tofile="after", lineterm="", n=2))
            return self._bounded_lines(diff)
        return []

    def _tool_card(self, name: str, args: dict[str, Any]) -> tuple[Any, ...]:
        card = ToolCard(name, self._tool_head(name, args, "running"))
        return (card, card.tool_head, card.tool_gutter, card.tool_output,
                card.tool_row, card.tool_toggle)

    def _update_tool(self, info: dict[str, Any], result: str) -> None:
        lines, is_error = self._result_lines(info["name"], result)
        if not is_error:
            lines = list(lines) + self._edit_preview(info["name"], info["args"])
        elapsed = time.monotonic() - info["card"].started
        info["card"].finish(
            self._tool_head(info["name"], info["args"],
                            "error" if is_error else "ok", elapsed),
            lines, is_error, elapsed)
        group = info.get("group")
        if is_error:
            info["card"].set_class(True, "expanded")
            if isinstance(group, ActivityGroup):
                group.mark_error()
                # A failure must be readable without hunting: expand the
                # enclosing group so the error and its evidence are visible.
                if not group.expanded:
                    group.set_expanded(True)
                info["card"].set_class(True, "expanded")
                info["card"].tool_toggle.update("−")
        elif isinstance(group, ActivityGroup) and group.expanded:
            info["card"].set_class(True, "expanded")
            info["card"].tool_toggle.update("−")
        self._scroll_if_sticky()

    # ------------------------------------------------------------------ #
    # Events from the agent
    # ------------------------------------------------------------------ #
    def _on_event(self, kind: str, data: dict[str, Any]) -> None:
        if (kind == "delta" and data.get("provisional")
                and not data.get("answer_preview")):
            return
        if kind in {"tool_start", "progress", "final", "error"}:
            self._model_activity_text = ""
        self._last_visible = time.monotonic()
        self._clear_wait()
        if getattr(self, "trace", False) and kind in {"step", "tool_start",
                                                       "tool_result", "status"}:
            self._notice(f"[trace] {kind}", DIM)
        handler = EVENT_HANDLERS.get(kind)
        if handler is not None:
            handler(self, data)
        if kind == "model_activity":
            self._update_run_indicator()
        elif kind not in {"delta", "answer_segment", "reasoning"}:
            # Streaming rows already coalesce their own updates per frame.
            self._refresh()

    # ------------------------------------------------------------------ #
    # Worker plumbing
    # ------------------------------------------------------------------ #
    def _to_app(self, callback: Callable[..., None], *args: Any) -> None:
        if not getattr(self, "_alive", None) or not self._alive.is_set():
            return
        if threading.get_ident() == getattr(self, "_thread_id", None):
            if not self._closing:
                callback(*args)
            return
        try:
            self.call_from_thread(callback, *args)
        except (RuntimeError, AttributeError):
            # The app unmounted between the check and the call.
            return

    def _notify_event(self, event: str) -> None:
        """Attention signal: terminal bell plus optional user command."""
        try:
            self.bell()
        except Exception as exc:  # noqa: BLE001
            logger.debug("bell failed", exc_info=exc)
        command = str(getattr(self.config, "notify_command", "")
                      or os.getenv("EMBER_NOTIFY_COMMAND", "")).strip()
        if not command:
            return

        def run() -> None:
            import subprocess
            try:
                from .security import sandbox_env
                subprocess.run(command.replace("{event}", event), shell=True,
                               timeout=5, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, env=sandbox_env())
            except Exception as exc:  # noqa: BLE001
                logger.debug("notify command failed", exc_info=exc)

        threading.Thread(target=run, daemon=True).start()

    def _thread_ask(self, question: str, _options: list[str] | None) -> str:
        if threading.get_ident() == getattr(self, "_thread_id", None):
            return "d"
        if self._closing or not self._alive.is_set():
            return "d"
        # One shared permission bar: serialize concurrent workers so a second
        # request cannot overwrite the pending event/value of the first.
        with self._approval_lock:
            if self._closing or not self._alive.is_set():
                return "d"
            done = threading.Event()
            self._approval_event = done
            self._approval_value = "d"
            timeout = max(1, int(getattr(self.config, "approval_timeout", 300)
                                 or 300))
            deadline = time.monotonic() + timeout
            self._approval_deadline = deadline
            displayed = question if question.lstrip().startswith("Permission:") else question[:6000]
            self._to_app(self._present_permission, displayed,
                          list(_options or []))
            finished = False
            while not self._closing and self._alive.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if done.wait(timeout=min(remaining, 0.25)):
                    finished = True
                    break
            value = self._approval_value
            self._to_app(self._clear_permission)
            if self._closing or not self._alive.is_set():
                return "d"
            if not finished:
                self._to_app(self._notice, "approval timed out — denied",
                             WARNING)
                return "d"
            return value

    def _present_permission(self, question: str,
                            options: list[str] | None = None) -> None:
        bar = self.query_one("#permission", PermissionBar)
        if question.lstrip().startswith("Permission:"):
            bar.set_request(question)
            bar.focus()
        else:
            bar.set_question(question, options)
            bar.query_one("#permission-json", Input).focus()
        bar.show_bar()
        self.query_one("#prompt", Composer).disabled = True
        self._notify_event("approval")
        self._schedule_approval_warning()
        self._refresh()

    def _schedule_approval_warning(self) -> None:
        self._cancel_approval_warning()
        timeout = max(1, int(getattr(self.config, "approval_timeout", 300) or 300))
        delay = max(1.0, timeout - 30.0)
        if delay < timeout:
            self._approval_warn_timer = self.set_timer(
                delay, self._warn_approval_expiring)

    def _cancel_approval_warning(self) -> None:
        timer = getattr(self, "_approval_warn_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception as exc:  # noqa: BLE001
                logger.debug("approval timer stop failed", exc_info=exc)
        self._approval_warn_timer = None

    def _warn_approval_expiring(self) -> None:
        self._approval_warn_timer = None
        if self._approval_event is None:
            return
        self._notify_event("approval-expiring")
        self._notice("approval request expires in 30s — press a/y/d",
                     WARNING)

    def _resolve_permission(self, value: str) -> None:
        event = self._approval_event
        if event is None:
            return
        bar = self.query_one("#permission", PermissionBar)
        if (bar.needs_review and value.strip().lower() in
                {"a", "approve", "yes", "y", "always", "a (always)"}):
            self._show_permission_review()
            return
        self._approval_value = value or "d"
        self._approval_event = None
        self._cancel_approval_warning()
        bar.hide_bar()
        prompt = self.query_one("#prompt", Composer)
        prompt.disabled = False
        prompt.focus()
        self._refresh()
        event.set()

    def _show_permission_review(self) -> bool:
        event = self._approval_event
        if event is None or isinstance(self.screen, ModalScreen):
            return False
        bar = self.query_one("#permission", PermissionBar)
        if bar.has_class("question") or not bar.question:
            return False

        def reviewed(_: None) -> None:
            if self._approval_event is event:
                bar.mark_review_opened()
                bar.focus()

        self.push_screen(ApprovalReviewScreen(bar.question), reviewed)
        return True

    def _clear_permission(self) -> None:
        self._approval_event = None
        self._cancel_approval_warning()
        if isinstance(self.screen, ApprovalReviewScreen):
            self.screen.dismiss(None)
        try:
            self.query_one("#permission", PermissionBar).hide_bar()
            prompt = self.query_one("#prompt", Composer)
            prompt.disabled = False
            if not self._busy:
                prompt.focus()
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            pass
        self._refresh()

    def _show_effort(self) -> None:
        provider, _, model_name = str(self.config.model).partition("/")
        supported = effort_support(
            provider, model_name, levels_for(self.config, provider, model_name))
        order = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
        # Adaptive is exposed only when the model advertises levels to
        # classify among; provider auto is always available.
        levels = ["auto"] + (["adaptive"] if supported else []) \
            + [level for level in order if level in supported]
        if (getattr(self.config, "reasoning_effort_adaptive", False)
                and getattr(self.config, "reasoning_effort_auto", True)):
            current = "adaptive" if supported else "auto"
        elif getattr(self.config, "reasoning_effort_auto", True):
            current = "auto"
        else:
            current = self.config.reasoning_effort or "auto"
        note = ""
        if current == "adaptive":
            try:
                from . import calibration
                objective = str(self.agent.task_state.get("objective") or "")
                if objective:
                    scope = calibration.scope(objective)
                    rows = [row for row in calibration.report(self.config)["rows"]
                            if row["class"] == scope and row.get("runs")]
                    if rows:
                        runs = sum(int(row.get("verified_runs") or 0)
                                   for row in rows)
                        note = f"{runs} verified run{'s' if runs != 1 else ''}"
            except Exception as exc:  # noqa: BLE001
                logger.debug("effort calibration unavailable", exc_info=exc)
                note = ""
        bar = self.query_one("#effort", EffortBar)
        bar.set_levels(levels, current, note)
        bar.show_bar()
        bar.focus()
        self._refresh()

    def _close_effort(self) -> None:
        self.query_one("#effort", EffortBar).hide_bar()
        self.query_one("#prompt", Composer).focus()
        self._refresh()

    def _apply_effort(self, value: str) -> None:
        value = str(value or "").strip().lower()
        provider, _, model_name = str(self.config.model).partition("/")
        fetched = levels_for(self.config, provider, model_name)
        supported = effort_support(provider, model_name, fetched)
        if value == "auto":
            self.config.reasoning_effort = ""
            self.config.reasoning_effort_auto = True
            self.config.reasoning_effort_adaptive = False
        elif value == "adaptive":
            if not supported:
                self._error(f"effort 'adaptive' unsupported by "
                            f"{provider}/{model_name}; use auto")
                return
            self.config.reasoning_effort = ""
            self.config.reasoning_effort_auto = True
            self.config.reasoning_effort_adaptive = True
        elif value in supported:
            self.config.reasoning_effort = sanitize_effort(
                value, provider, model_name, fetched)
            self.config.reasoning_effort_auto = False
            self.config.reasoning_effort_adaptive = False
        else:
            choices = ["auto"] + (["adaptive"] if supported else []) \
                + sorted(supported)
            self._error(f"effort '{value}' unsupported by "
                        f"{provider}/{model_name}; use " + " | ".join(choices))
            return
        self._close_effort()
        mode = self._effort_label()
        self._notice(f"reasoning effort → {mode}", SUCCESS)

    def _effort_key(self, event: events.Key) -> None:
        bar = self.query_one("#effort", EffortBar)
        if not bar.has_class("visible"):
            return
        if event.key in {"left", "up"}:
            bar.move(-1)
        elif event.key in {"right", "down", "tab"}:
            bar.move(1)
        elif event.key == "enter":
            self._apply_effort(bar.selected_value)
        elif event.key == "escape":
            self._close_effort()
        event.stop()

    def _permission_key(self, event: events.Key) -> None:
        if self._approval_event is None or isinstance(self.screen, ModalScreen):
            return
        bar = self.query_one("#permission", PermissionBar)
        if bar.has_class("question"):
            if event.key == "escape":
                self._resolve_permission("")
                event.stop()
            return
        if bar.has_class("editing"):
            if event.key == "escape":
                bar.stop_edit()
                event.stop()
            return
        if event.key in {"a", "enter"}:
            self._resolve_permission("a")
        elif event.key == "y":
            self._resolve_permission("y")
        elif event.key in {"d", "escape"}:
            self._resolve_permission("d")
        elif event.key == "e":
            bar.start_edit()
        elif event.key == "v":
            self._show_permission_review()
        event.stop()

    def _begin_work(self, label: str) -> None:
        self._busy = True
        self._turn_started = time.monotonic()
        # Clear any previous turn's rate before the worker starts Agent.run.
        self.agent.output_tokens_per_second = None
        self._reset_reasoning()
        self._turn_checks.clear()
        self.cancelled.clear()
        self._last_visible = time.monotonic()
        self._last_update_text = label
        self._model_activity_text = ""
        self._refresh()

    def _worker(self, goal: str) -> None:
        try:
            self.agent.run(
                goal,
                ask_user=self._thread_ask,
                emit=lambda kind, data: self._to_app(self._on_event, kind, data),
                cancelled=self.cancelled.is_set,
                steer=self._drain_steer,
            )
        except Exception as exc:  # noqa: BLE001
            self._to_app(self._error, scrub(f"{type(exc).__name__}: {exc}"))
            self._to_app(self._turn_result, {"outcome": "error", "verification": "unverified"})
        finally:
            self._to_app(self._done)

    def _done(self) -> None:
        was_busy = self._busy
        self._busy = False
        self._turn_started = None
        self._steer_inbox.clear()
        if self._approval_event is not None:
            self._resolve_permission("d")
        self._clear_permission()
        self._clear_live()
        self._clear_wait()
        try:
            self._apply_context(self.agent.context_stats(inspect_workspace=False))
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            pass
        self._refresh()
        if self.focused is None:
            self.query_one("#prompt", Composer).focus()
        if was_busy:
            self._notify_event("turn-complete")
        if self._queue:
            self._submit(self._queue.pop(0))

    def _tab_meta_path(self) -> Path:
        return Path(self.config.session_dir) / "tabs.json"

    def _load_tab_meta(self) -> None:
        try:
            data = json.loads(self._tab_meta_path().read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        self._pinned_sessions = {str(item) for item in data.get("pinned", [])
                                 if item}
        self._archived_sessions = {str(item) for item in data.get("archived", [])
                                   if item}
        config = getattr(self, "config", None)
        if config is not None:
            reduced_env = any(
                (os.getenv(name) or "").strip()
                for name in ("EMBER_REDUCED_MOTION", "EMBER_ANIMATIONS"))
            if isinstance(data.get("reduced_motion"), bool) and not reduced_env:
                config.reduced_motion = data["reduced_motion"]
            if (isinstance(data.get("screen_reader"), bool)
                    and not (os.getenv("EMBER_SCREEN_READER") or "").strip()):
                config.screen_reader = data["screen_reader"]

    def _save_tab_meta(self) -> None:
        try:
            path = self._tab_meta_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "pinned": sorted(self._pinned_sessions),
                "archived": sorted(self._archived_sessions),
                "reduced_motion": bool(
                    getattr(self.config, "reduced_motion", False)),
                "screen_reader": bool(
                    getattr(self.config, "screen_reader", False)),
            }, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.debug("tab meta save failed", exc_info=exc)

    def _visible_session_rows(self) -> list[dict[str, Any]]:
        rows = Session.list(self.config.session_dir)
        return [row for row in rows
                if str(row.get("id")) not in self._archived_sessions]

    def _mark_session_unread(self, session_id: str) -> None:
        if session_id != self.session.id:
            self._unread_sessions.add(str(session_id))

    def _activate_session(self, session: Session) -> None:
        existing = next((i for i, item in enumerate(self.sessions)
                         if item.id == session.id), None)
        if existing is None:
            self.sessions.append(session)
            existing = len(self.sessions) - 1
        self.sessions[existing] = session
        self.session_index = existing
        from .task_state import TaskState
        from .todo import TodoList

        self.session = session
        self._unread_sessions.discard(session.id)
        self.agent.session = session
        # The root agent identity is the session id, so a switched session
        # cannot inherit or wake with another session's child lineage.
        self.agent.lineage = AgentLineage.root(session.id)
        self.agent.task_state = TaskState(
            self.config.session_dir / "task_state.sqlite", session.id)
        self.agent.total_usage = {}
        self.agent.usage_by_model = {}
        self.agent.last_prompt_tokens = None
        self.agent.last_cached_tokens = None
        self.agent.todos = TodoList()
        if getattr(session, "todos", None):
            self.agent.todos.load(session.todos)
        self.agent.steps = 0
        self.agent.context.invalidate_history()
        self.agent.context.last_report = {}
        self.policy.always_allowed.clear()
        self.agent.step_snapshots.clear()
        self.agent.turn_snapshots.clear()
        self.agent._redo_checkpoint = None
        self._turn_checks.clear()
        self._queue.clear()
        self._steer_inbox.clear()
        self._prompt_history.clear()
        self._prompt_index = 0
        self._stash.clear()
        self._search_term = ""
        self._search_matches.clear()
        self._search_index = 0
        self._hide_suggestions()
        self._tools.clear()
        self._clear_live(remove_row=False)
        self._end_activity()
        if self._approval_event is not None:
            self._resolve_permission("d")
        if self._plan:
            self._plan = False
            registry = getattr(self, "agent_registry", None)
            definition = registry.get("build") if registry is not None else None
            if definition is not None:
                self._apply_agent_definition(definition)
            else:
                self.config.read_only_tools = False
                self.config.deny_tools = set(self._base_deny)
            self.agent.runtime.autonomy_mode = self.config.autonomy_mode
            self.agent.runtime.deny_tools = tuple(sorted(self.config.deny_tools))
            self.agent.runtime.toolsets = tuple(sorted(self.config.toolsets))
        self._agent_role = ""
        self._ctx_percent = self._initial_context()
        view = self._view()
        view.remove_children()
        view.follow_end()
        self._history.clear()
        self._landing_notice = None
        self._set_landing(not session.messages)
        if session.messages:
            self._replay_session()
            self._notice(f"session {session.id} · {len(session.messages)} messages", DIM)
        self._refresh()

    # ------------------------------------------------------------------ #
    # Input handling
    # ------------------------------------------------------------------ #
    def on_input_submitted(self, event: Input.Submitted) -> None:
        self._handle_text(event.value)

    def _handle_text(self, text: str) -> None:
        if (self._suggestions
                and getattr(self, "_suggestion_kind", "command") == "file"):
            self._accept_suggestion(self._suggestion_index, source_text=text)
            return
        if self._suggestions and text.startswith("/") and " " not in text:
            self._accept_suggestion(self._suggestion_index)
            return
        text = text.strip()
        if not text:
            return
        if text.startswith("/"):
            self._command(text)
            return
        if text.startswith("!"):
            if self._landing:
                self._set_landing(False)
            self._local_shell(text[1:].strip())
            return
        if self._busy:
            mode = getattr(self, "busy_mode", "queue")
            if mode == "steer":
                self._steer_inbox.append(text)
                self._notice("steering note queued for the active turn", SUCCESS)
            elif mode == "interrupt":
                self.cancelled.set()
                self._notice("interrupting — new prompt will run next", WARNING)
                self._queue.append(text)
            else:
                self._queue.append(text)
                self._notice(f"queued ({len(self._queue)}) — will run after this turn", DIM)
            self._refresh()
            return
        if self._landing:
            self._set_landing(False)
        self._submit(text)

    def _submit(self, text: str) -> None:
        self._prompt_history.append(text)
        self._prompt_index = len(self._prompt_history)
        self._history_draft = ""
        self._history_cursor = (0, 0)
        self._add_user(text)
        self._begin_work("Thinking")
        threading.Thread(target=self._worker, args=(text,), daemon=True).start()

    def _drain_steer(self) -> list[str]:
        notes = list(self._steer_inbox)
        self._steer_inbox.clear()
        return notes

    def _local_shell(self, command: str) -> None:
        if not command:
            self._notice("usage: !<command>", DIM)
            return
        if self._plan or self.config.read_only_tools:
            self._error("local shell denied: read-only plan mode (/build to leave)")
            return
        from .dangerous import detect as detect_dangerous
        from .safety import hardline
        from .security import analyze
        from .tools.registry import ToolContext, get as get_tool

        blocked = hardline(command)
        if blocked:
            self._error(f"local shell denied: {', '.join(blocked)}")
            return
        problems = analyze(command, self.config.workdir)
        if problems:
            self._error("local shell denied: structural policy: "
                        + "; ".join(problems))
            return
        if detect_dangerous(command):
            self._notice("dangerous local command — denied", WARNING)
            return
        terminal_tool = get_tool("terminal")
        if terminal_tool is not None:
            decision = self.policy.check(
                terminal_tool, {"command": command},
                ToolContext(config=self.config, ask_user=None))
            if not decision.allowed:
                self._error(f"local shell denied: {decision.reason}")
                return
        self.run_worker(lambda: self._run_local_shell(command), thread=True)

    def _run_local_shell(self, command: str) -> None:
        try:
            from .tools.builtin import terminal
            from .tools.registry import ToolContext
            result = json.loads(terminal(
                ToolContext(
                    config=self.config, cancelled=lambda: self._closing,
                    lineage=getattr(self.agent, "lineage", None),
                    activity_hub=getattr(self.agent, "activity_hub", None)),
                command))
            if result.get("error"):
                self._to_app(self._error, str(result["error"]))
                return
            output = (str(result.get("stdout") or "") + str(result.get("stderr") or "")).strip()
            self._to_app(self._notice, f"! {command}  [exit {result.get('exit_code')}]",
                         DIM)
            if output:
                for line in output.splitlines()[:40]:
                    self._to_app(self._notice, line, DIM)
        except Exception as exc:  # noqa: BLE001
            self._to_app(self._error,
                         f"local shell failed: {type(exc).__name__}: {exc}")

    def shortcut_rows(self) -> list[tuple[str, str]]:
        rows: list[tuple[str, str]] = [
            ("Enter", "Send prompt"),
            ("Ctrl+J / Shift+Enter / Alt+Enter", "Insert newline"),
            ("Tab / Shift+Tab", "Cycle autocomplete suggestion"),
            ("Esc", "Stop turn, close panel or clear suggestions"),
            ("Esc Esc", "Timeline: edit or fork a previous turn"),
            ("?", "Show keyboard shortcuts"),
        ]
        rows.extend((binding.key.title(), binding.description)
                    for binding in self.BINDINGS if binding.description)
        rows.extend([
            ("Ctrl+R", "Prompt history search (Sessions when history is empty)"),
            ("Ctrl+E", "Edit prompt in $EDITOR"),
            ("Activity bar", "←/→ cycle tabs · Enter/Space toggle tab"),
            ("Activity panel", "↑/↓ select · Enter open agent · Del cancel · Esc close"),
            ("Agents view", "↑ parent · ←/→ siblings · ↓ first child · "
                            "Ctrl+D/Del interrupt · E steer · P pause · X stop subtree"),
            ("Palette / pickers", "↑/↓ select · Enter choose · Esc close"),
            ("Session dialog", "N new · R rename · D delete · Enter open"),
            ("Permission bar", "A allow · Y always · D/Del deny · E edit · V review"),
            ("Clarify question", "↑/↓ select · Enter choose · 1-9 option · Esc skip"),
        ])
        return rows

    def _open_shortcuts(self, event: events.Key | None = None) -> None:
        if isinstance(self.screen, ModalScreen):
            if event is not None:
                event.stop()
            return
        try:
            prompt = self.query_one("#prompt", Composer)
        except Exception as exc:  # noqa: BLE001
            logger.debug("prompt unavailable for shortcuts", exc_info=exc)
            prompt = None
        draft = None
        if prompt is not None and not prompt.value.strip():
            draft = (prompt.value, prompt.cursor_location)

        def closed(_result: object = None) -> None:
            self.call_after_refresh(self._restore_prompt_focus)

        self.push_screen(ShortcutsScreen(self.shortcut_rows()), closed)
        if event is not None:
            event.prevent_default()
            event.stop()
        if draft is not None:
            # TextArea's base key handler still receives the same key event
            # after Composer's shortcut check; undo that one leaked character.
            def restore_draft() -> None:
                try:
                    if prompt.is_mounted and prompt.value != draft[0]:
                        prompt.value = draft[0]
                        prompt.cursor_location = draft[1]
                except Exception as exc:  # noqa: BLE001
                    logger.debug("shortcut draft restore failed", exc_info=exc)

            self.call_later(restore_draft)

    def action_shortcuts(self) -> None:
        self._open_shortcuts()

    def _theme_choices(self) -> list[tuple[str, str]]:
        return [(name, description)
                for name, (theme, description) in THEMES.items()
                if theme is not None]

    def _preview_theme(self, name: str) -> None:
        if name in THEMES:
            self.theme = name
            self._theme_mode = name
            self._refresh()

    def action_theme_picker(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        current = self.theme if self.theme in THEMES else "ember"
        items = self._theme_choices()

        def finished(name: str) -> None:
            if name:
                self._apply_theme_choice(name)
            else:
                # Escape restores the theme that was active before browsing.
                self._preview_theme(current)

        self.push_screen(
            PickerScreen("Themes — live preview", items,
                         on_highlight=self._preview_theme),
            finished)

    def _apply_theme_choice(self, name: str) -> None:
        if not name:
            return
        self._preview_theme(name)
        self._notice(f"theme → {name}", SUCCESS)

    def action_open_editor(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        import shlex
        import subprocess
        import tempfile

        editor = os.getenv("VISUAL") or os.getenv("EDITOR") or "vi"
        try:
            prompt = self.query_one("#prompt", Composer)
        except Exception:  # noqa: BLE001
            return
        draft = prompt.value
        fd, name = tempfile.mkstemp(prefix="ember-prompt-", suffix=".md")
        os.close(fd)
        path = Path(name)
        try:
            path.write_text(draft, encoding="utf-8")
            try:
                with self.suspend():
                    subprocess.run([*shlex.split(editor), str(path)],
                                   check=False)
            except Exception as exc:  # noqa: BLE001
                self._error(f"editor failed: {type(exc).__name__}: {exc}")
                return
            edited = path.read_text(encoding="utf-8")
            if edited != draft:
                prompt.value = edited
                lines = edited.split("\n")
                prompt.cursor_location = (len(lines) - 1, len(lines[-1]))
                self._notice("prompt updated from editor", SUCCESS)
        except OSError as exc:
            self._error(f"editor failed: {exc}")
        finally:
            try:
                path.unlink()
            except OSError:
                pass

    def copy_to_clipboard(self, text: str, label: str = "text") -> bool:
        from .clipboard import copy_text

        method = copy_text(text)
        if method:
            self._notice(f"copied {label} to clipboard ({method})", SUCCESS)
            return True
        self._notice(f"could not copy {label} to clipboard", WARNING)
        return False

    def copy_last_reply(self, what: str = "last") -> bool:
        content = ""
        for message in reversed(self.session.messages):
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            candidate = str(message.get("content") or "")
            if candidate.strip():
                content = candidate
                break
        if not content:
            self._notice("no saved assistant reply to copy", DIM)
            return False
        if what.lower() in {"code", "block"}:
            import re as _re
            blocks = _re.findall(r"```[^\n]*\n(.*?)```", content, _re.S)
            if not blocks:
                self._notice("reply has no fenced code block", DIM)
                return False
            content = blocks[-1].rstrip("\n")
            return self.copy_to_clipboard(content, "code block")
        return self.copy_to_clipboard(content, "last reply")

    def action_palette(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        extras = [(name, command.description or "custom command")
                  for name, command in self.custom_commands.items()]
        actions = [
            ("action_toggle_activity", "Toggle the bottom activity panel"),
            ("action_theme_picker", "Browse themes with live preview"),
            ("action_timeline", "Edit a previous prompt or fork from a turn"),
            ("action_open_editor", "Edit the current prompt in $EDITOR"),
            ("action_shortcuts", "Show the keyboard shortcut reference"),
            ("action_history_search", "Search prompt history"),
            ("action_toggle_sidebar", "Toggle the sidebar"),
            ("action_session_picker", "Open a saved session"),
            ("action_model_picker", "Choose a model"),
            ("action_toggle_thinking", "Show or hide thinking rows"),
            ("action_toggle_mini", "Toggle mini mode"),
            ("show_queue_screen", "Inspect queued prompts"),
            ("action_diff_viewer", "Open the interactive diff viewer"),
            ("action_verification_modal", "Show the last turn's verification evidence"),
        ]
        def finished(command: str) -> None:
            self._run_selected_command(command)
            self.call_after_refresh(self._restore_prompt_focus)

        self.push_screen(CommandPaletteScreen(extras, actions=actions),
                         finished)

    def action_toggle_thinking(self) -> None:
        self._show_thinking = not self._show_thinking
        for row in self.query(".thought-row"):
            row.display = self._show_thinking
        self._notice(f"thinking {'shown' if self._show_thinking else 'hidden'}", DIM)

    @staticmethod
    def _widget_text(widget: Widget) -> str:
        content = getattr(widget, "content", None)
        markdown = getattr(widget, "_markdown", None)
        parts = []
        if isinstance(markdown, str):
            parts.append(markdown)
        if content is not None:
            parts.append(str(content))
        for child in getattr(widget, "children", []):
            parts.append(AgentApp._widget_text(child))
        return "\n".join(part for part in parts if part)

    def action_search(self) -> None:
        self.push_screen(InputScreen("Search transcript", "text to find"),
                         lambda query: self._run_search(query) if query else None)

    def _run_search(self, query: str) -> None:
        needle = query.strip().lower()
        if not needle:
            return
        self._clear_search_highlight()
        self._search_term = needle
        self._search_matches = [
            widget for widget in self._descendants(self._view())
            if not widget.children
            and needle in self._widget_text(widget).lower()]
        self._search_index = 0
        self._notice(f"search: {len(self._search_matches)} match(es) for {query}", DIM)
        if self._search_matches:
            self._goto_match(0)

    @staticmethod
    def _descendants(widget: Widget):
        for child in widget.children:
            yield child
            yield from AgentApp._descendants(child)

    def _clear_search_highlight(self) -> None:
        for widget in self._search_matches:
            widget.remove_class("search-hit")

    def _goto_match(self, index: int) -> None:
        if not self._search_matches:
            return
        self._clear_search_highlight()
        self._search_index = index % len(self._search_matches)
        widget = self._search_matches[self._search_index]
        parent = widget.parent
        while parent is not None:
            if isinstance(parent, ActivityGroup):
                parent.set_expanded(True)
                break
            parent = parent.parent
        widget.add_class("search-hit")
        self._view().scroll_to_widget(widget, top=True, animate=False)
        self._notice(f"match {self._search_index + 1}/{len(self._search_matches)}", DIM)

    def action_search_next(self) -> None:
        if self._search_term and self._search_matches:
            self._goto_match(self._search_index + 1)
        else:
            self.action_search()

    def action_toggle_mini(self) -> None:
        self._mini = not self._mini
        if self._mini:
            self.add_class("mini")
        else:
            self.remove_class("mini")
        self._last_size = (-1, -1)
        self._apply_layout()
        self._notice(f"mini mode {'on' if self._mini else 'off'}", SUCCESS)

    def action_session_dialog(self) -> None:
        rows = [(row["id"], row["title"], row["messages"])
                for row in self._visible_session_rows()]

        def finished(choice: str) -> None:
            self._handle_session_dialog(choice)
            self.call_after_refresh(self._restore_prompt_focus)

        self.push_screen(SessionDialogScreen(rows, self.session.id,
                                            empty_text=self._no_sessions()),
                         finished)

    def _no_sessions(self) -> str:
        return f"No saved sessions in {self.config.session_dir}"

    def _handle_session_dialog(self, choice: str) -> None:
        if not choice:
            return
        action, _, value = choice.partition(":")
        if action in {"open", "rename", "delete"} and self._busy:
            self._notice("Press Esc to stop the active turn before switching sessions.",
                         WARNING)
            return
        if action == "open":
            self._resume_session(value)
            return
        if action == "new":
            self._command("/new")
            return
        if action == "rename":
            def apply(title: str) -> None:
                if not title:
                    return
                try:
                    session = Session.load(self.config.session_dir, value)
                except ValueError as exc:
                    self._error(str(exc))
                    return
                session.rename(title)
                for index, existing in enumerate(self.sessions):
                    if existing.id == session.id:
                        self.sessions[index] = session
                if session.id == self.session.id:
                    self.session = session
                    self.agent.session = session
                    self._refresh()
                self._notice(f"renamed {session.id}", SUCCESS)

            self.push_screen(InputScreen("Rename session", "new title"), apply)
            return
        if action == "delete":
            try:
                session = Session.load(self.config.session_dir, value)
            except ValueError as exc:
                self._error(str(exc))
                return
            index = next((i for i, item in enumerate(self.sessions)
                          if item.id == session.id), None)
            session.delete()
            if index is not None:
                self.sessions.pop(index)
                if index < self.session_index:
                    self.session_index -= 1
            self.session_index = min(self.session_index,
                                     max(0, len(self.sessions) - 1))
            if session.id == self.session.id:
                remaining = self._visible_session_rows()
                if remaining:
                    try:
                        self._resume_session(remaining[0]["id"])
                    except ValueError:
                        self._command("/new")
                else:
                    self._command("/new")
            else:
                self._notice(f"deleted {session.id}", SUCCESS)
            self._refresh()

    def action_model_picker(self, query: str = "") -> None:
        if self._busy:
            self._notice("wait for the current turn to finish", WARNING)
            return
        catalog = ModelCatalog(self.config)
        choices = catalog.choices()
        if not choices:
            choices = []
        items = [(choice.model, choice.detail) for choice in choices]
        if not items:
            items = [(self.config.model, "bundled default")]
        picker = PickerScreen("model  ·  /connect to add providers", items,
                              initial_query=query, label_for=model_label)

        def finished(value: str) -> None:
            if value:
                self._apply_model(value)
            self.call_after_refresh(self._restore_prompt_focus)

        self.push_screen(picker, finished)
        if not self.config.model_auto_fetch:
            return
        ttl = self.config.model_cache_ttl
        stale = [spec.id for spec in provider_specs(self.config)
                 if catalog.is_connected(spec) and catalog.is_stale(spec.id, ttl)]
        if not stale:
            def refresh_efforts() -> None:
                try:
                    from .efforts import refresh_if_stale as refresh_catalog

                    refresh_catalog(self.config)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("effort catalog refresh failed", exc_info=exc)

            self.call_after_refresh(
                lambda: self.run_worker(refresh_efforts, thread=True))
            return
        def refresh() -> None:
            def cancelled() -> bool:
                return self._closing or not picker.is_mounted
            catalog.refresh(stale, cancel=cancelled)
            def apply() -> None:
                if not cancelled():
                    choices = catalog.choices()
                    picker.set_items([(item.model, item.detail) for item in choices]
                                     or [(self.config.model, "bundled default")])
            self._to_app(apply)
        self.call_after_refresh(lambda: self.run_worker(refresh, thread=True))

    def _apply_model(self, value: str) -> None:
        if self._busy:
            self._notice("wait for the current turn to finish", WARNING)
            return
        catalog = ModelCatalog(self.config)
        try:
            resolved = catalog.require(value)
        except ValueError as exc:
            if str(exc).startswith("ambiguous"):
                self.action_model_picker(value)
            else:
                self._error(str(exc))
            return
        provider, _, model_name = resolved.partition("/")
        launch_provider, launch_key, launch_url = self._launch_route
        self.config.api_key = launch_key if provider == launch_provider else None
        self.config.base_url = launch_url if provider == launch_provider else None
        self.config.model = resolved
        self.agent._active_model = resolved
        self.agent.runtime.model = resolved
        if hasattr(self.agent.llm, "close"):
            self.agent.llm.close()
        self.agent.llm = LLM(self.config)
        self.agent.context = ContextManager(self.config, self.agent.llm)
        self.agent.last_prompt_tokens = None
        self.agent.last_cached_tokens = None
        self._ctx_percent = None
        self._ctx_used = None
        self._ctx_budget = None
        catalog.record(resolved)
        suffix = ""
        fetched = levels_for(self.config, provider, model_name)
        supported = effort_support(provider, model_name, fetched)
        if (getattr(self.config, "reasoning_effort_adaptive", False)
                and getattr(self.config, "reasoning_effort_auto", True)):
            if not supported:
                # No levels to classify among on the new model: fall back
                # to provider-managed auto rather than advertising adaptive.
                self.config.reasoning_effort = ""
                self.config.reasoning_effort_adaptive = False
                suffix += "  ·  effort → auto"
            elif self.config.reasoning_effort:
                # The level selected for the old model may not exist here;
                # the next adaptive turn reclassifies, so only keep a
                # still-supported selection.
                current = sanitize_effort(
                    str(self.config.reasoning_effort or ""),
                    provider, model_name, fetched)
                if current != self.config.reasoning_effort:
                    suffix += f"  ·  effort → {current or 'adaptive'}"
                self.config.reasoning_effort = current
        elif not getattr(self.config, "reasoning_effort_auto", True):
            current = sanitize_effort(
                str(self.config.reasoning_effort or ""), provider, model_name,
                fetched)
            if current != self.config.reasoning_effort:
                suffix += f"  ·  effort → {current or 'auto'}"
                self.config.reasoning_effort = current
        # Provider auto (auto on, adaptive off) carries no level to migrate.
        spec = next((item for item in provider_specs(self.config)
                     if item.id == provider), None)
        if spec is not None and not self._provider_connected(provider):
            suffix += "  ·  no key: /connect"
        self._notice(f"model → {model_label(resolved)} · {provider_label(provider)}{suffix}",
                     SUCCESS)
        self._refresh()

    def _connect_provider(self, provider: str) -> None:
        from .models import LOCAL_PROVIDERS

        spec = next((item for item in provider_specs(self.config)
                     if item.id == provider), None)
        if spec is None:
            self._error(f"unknown provider: {provider}")
            return
        if spec.custom:
            self._notice("custom endpoints are managed with /custom-model", DIM)
            return
        auth = AuthStore()
        existing = auth.get(spec.id) or (os.getenv(spec.env) if spec.env else "")
        if spec.id in LOCAL_PROVIDERS and not existing:
            self._use_existing_key(spec)
            return
        prompt = f"{spec.name} API key"
        if spec.env:
            prompt += f"\nEnvironment variable: {spec.env}"
        if existing:
            prompt += "\nEnter to keep the existing key"
        def finish(value: str) -> None:
            if value:
                self._save_provider_key(spec, value)
            elif existing:
                self._use_existing_key(spec)

        self.push_screen(
            InputScreen(prompt, "Paste API key (hidden)", password=True), finish)

    def _use_existing_key(self, spec) -> None:
        from .models import LOCAL_PROVIDERS

        AuthStore().enroll_without_key(spec.id, local=spec.id in LOCAL_PROVIDERS)
        self._notice(f"{spec.name} · discovering models", DIM)
        self._choose_provider_models(spec)

    def _connect_custom(self) -> None:
        from .ui.custom_model_wizard import CustomModelWizard

        def finish(data: dict) -> None:
            if not data:
                return
            from .providers import reserved_name

            catalog = self.agent.providers
            existing = set(catalog.endpoints)
            name = data.get("name") or "custom"
            if reserved_name(name):
                name = f"custom-{name}"
            base = name
            index = 2
            while name in existing or reserved_name(name):
                name = f"{base}-{index}"
                index += 1
            try:
                catalog.add(name, data["base_url"], "", kind=data.get("kind", "openai"))
            except ValueError as exc:
                self._error(str(exc))
                return
            key = str(data.get("api_key") or "").strip()
            if key:
                AuthStore().set(name, key)
            self._choose_provider_models(
                next(item for item in provider_specs(self.config)
                     if item.id == name))

        self.push_screen(CustomModelWizard(derive_name=True), finish)

    def _save_provider_key(self, spec, value: str) -> None:
        value = value.strip()
        if not value:
            return
        self._notice(f"checking {spec.name}…", DIM)
        token = self._begin_async()

        def work() -> None:
            models: list[str] = []
            error = ""
            try:
                models = probe_models(spec.base_url, value, spec.kind,
                                      extra_headers=spec.headers)
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
            self._to_app(self._provider_key_result, token, spec, value,
                         models, error)

        threading.Thread(target=work, daemon=True,
                         name=f"connect-{spec.id}").start()

    def _provider_key_result(self, token: int, spec, value: str,
                             models: list[str], error: str) -> None:
        if self._async_stale(token):
            return
        if error and "rejected" in error.lower():
            self._error(f"{spec.name}: {error}")
            return
        if error:
            self._notice(f"{spec.name}: saved, model list unavailable ({error})",
                         WARNING)
        AuthStore().set(spec.id, value)
        catalog = ModelCatalog(self.config)
        catalog.set_models(spec.id, models)
        self._notice(f"connected {spec.name}" + (f" · {len(models)} models" if models else ""),
                     SUCCESS)
        current_provider = self.config.model.split("/", 1)[0]
        if current_provider == spec.id:
            self._apply_model(self.config.model)
        if models:
            self.action_model_picker(spec.id)
        else:
            self._choose_provider_models(spec)

    def _choose_provider_models(self, spec) -> None:
        token = self._begin_async()

        def work() -> None:
            catalog = ModelCatalog(self.config)
            errors = catalog.refresh([spec.id])
            self._to_app(self._provider_models_result, token, spec,
                         [choice.model for choice in catalog.choices(spec.id)],
                         errors.get(spec.id, ""))

        threading.Thread(target=work, daemon=True,
                         name=f"models-{spec.id}").start()

    def _provider_models_result(self, token: int, spec, models: list[str],
                                error: str) -> None:
        if self._async_stale(token):
            return
        if models:
            self.action_model_picker(spec.id)
            return
        self.push_screen(
            InputScreen(f"{spec.name} · {error or 'no models discovered'}\n"
                        "Enter a model id", "e.g. model-name"),
            lambda model: self._add_manual_model(spec.id, model) if model else None)

    def _add_manual_model(self, provider: str, model: str) -> None:
        model = model.strip()
        if not model:
            return
        model = f"{provider}/{model.removeprefix(provider + '/')}"
        try:
            ModelCatalog(self.config).add_model(provider, model.split("/", 1)[1])
        except ValueError as exc:
            self._error(str(exc))
            return
        self._notice(f"model added: {model}", SUCCESS)
        self._apply_model(model)

    def action_agent_picker(self) -> None:
        if self._busy:
            self._notice("wait for the current turn to finish", WARNING)
            return
        self.agent_registry.refresh_if_changed()
        items = []
        for definition in self.agent_registry.primary():
            model = definition.model or "inherit"
            items.append((definition.name,
                          f"{definition.description or 'agent'} · model {model}"
                          + (" · read-only" if definition.read_only else "")))
        self.push_screen(PickerScreen("agent", items),
                         lambda value: self._apply_agent(value) if value else None)

    def action_cycle_agent(self) -> None:
        if self._busy or isinstance(self.screen, ModalScreen):
            return
        self.agent_registry.refresh_if_changed()
        names = self.agent_registry.names(mode="primary")
        if len(names) < 2:
            self._notice("no other primary agents are configured", DIM)
            return
        current = self.config.agent_name or "build"
        index = names.index(current) if current in names else -1
        self._apply_agent(names[(index + 1) % len(names)])

    def _agent_allowlist(self, definition, toolsets: set[str]) -> set[str]:
        """Effective allow-list for an agent's toolsets, never fail-open."""
        from .tools.registry import tools_for

        if not toolsets:
            return {"__ember_no_tools__"}
        base = set(self._base_allow)
        allow = set(definition.tools_allow)
        deny = set(definition.tools_deny)
        if not allow and not deny:
            if not base or "all" in toolsets:
                return base
            available = {tool.name for tool in tools_for(toolsets)}
            effective = base & available
            return effective or {"__ember_no_tools__"}
        available = {tool.name for tool in tools_for(toolsets)}
        effective = (available & allow) if allow else set(available)
        if base:
            effective &= base
        effective -= deny
        return effective or {"__ember_no_tools__"}

    def _apply_agent_definition(self, definition, *, startup: bool = False) -> None:
        """Apply a primary definition relative to the launch-time policy.

        Build and Plan are the shipped defaults, so they keep the TUI's
        baseline toolsets. Custom definitions narrow them. Deny/allow/read-only
        are always rebuilt from the baseline, which keeps repeated agent
        switches from accumulating another agent's restrictions.
        """
        from .tools.registry import all_tools

        if not all_tools():
            from .tools.intelligence import register_all
            register_all()
        plan_mode = definition.name == "plan"
        baseline_toolsets = set(self._base_toolsets)
        if definition.source == "builtin" and definition.name in {"build", "plan"}:
            toolsets = baseline_toolsets
        else:
            toolsets = set(definition.toolsets)
            if baseline_toolsets and "all" not in baseline_toolsets:
                toolsets &= baseline_toolsets
        read_only = (bool(self._base_read_only) or bool(definition.read_only)
                     or plan_mode)
        deny = set(self._base_deny) | set(definition.tools_deny)
        if plan_mode or definition.read_only:
            deny |= {tool.name for tool in all_tools() if not tool.read_only}
        self.config.agent_name = definition.name
        if definition.system_prompt:
            self.config.agent_prompt = definition.system_prompt
        elif not startup:
            self.config.agent_prompt = ""
        self.config.read_only_tools = read_only
        self.config.toolsets = toolsets
        self.config.deny_tools = deny
        self.config.allowed_tools = self._agent_allowlist(definition, toolsets)

    def _apply_agent(self, value: str) -> None:
        if self._busy:
            self._notice("wait for the current turn to finish", WARNING)
            return
        self.agent_registry.refresh_if_changed()
        definition = self.agent_registry.get(value)
        if definition is None or not definition.can_be_primary:
            self._error(f"unknown primary agent: {value}")
            return
        self._apply_agent_definition(definition)
        self._plan = definition.name == "plan"
        self._agent_role = definition.name
        runtime = getattr(self.agent, "runtime", None)
        if runtime is not None:
            runtime.autonomy_mode = "plan" if self._plan else self.config.autonomy_mode
            runtime.deny_tools = tuple(sorted(self.config.deny_tools))
            runtime.toolsets = tuple(sorted(self.config.toolsets))
        if definition.model:
            if self._agent_model_before is None:
                self._agent_model_before = self.config.model
            if definition.model != self.config.model:
                self._apply_model(definition.model)
        elif self._agent_model_before is not None:
            previous, self._agent_model_before = self._agent_model_before, None
            if previous != self.config.model:
                self._apply_model(previous)
        if definition.effort:
            self._apply_effort(definition.effort)
        self._tool_version = getattr(self, "_tool_version", 0) + 1
        self.agent._schema_key = None
        self._notice(f"agent → {definition.name}", SUCCESS)
        self._refresh()

    # ------------------------------------------------------------------ #
    # Queue panel
    # ------------------------------------------------------------------ #
    def show_queue_screen(self) -> None:
        if not self._queue:
            self._notice("queue is empty", DIM)
            return
        self.push_screen(QueueScreen(list(self._queue)),
                         self._handle_queue_choice)

    def _handle_queue_choice(self, choice: str) -> None:
        if not choice:
            return
        action, _, raw = choice.partition(":")
        try:
            index = int(raw)
        except ValueError:
            return
        if not 0 <= index < len(self._queue):
            return
        if action == "edit":
            prompt = self._queue.pop(index)
            composer = self.query_one("#prompt", Composer)
            composer.value = prompt
            composer.focus()
            self._notice("queued prompt moved to the composer", SUCCESS)
        elif action == "delete":
            dropped = self._queue.pop(index)
            self._notice(
                f"removed queued prompt: {_one_line(dropped, 60)}", DIM)
        self._refresh()

    # ------------------------------------------------------------------ #
    # Timeline / edit / fork
    # ------------------------------------------------------------------ #
    def _timeline_entries(self) -> list[tuple[int, str]]:
        entries: list[tuple[int, str]] = []
        for index, message in enumerate(self.session.messages):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = str(message.get("content") or "")
            if not content.strip() or content.startswith((
                    "CONVERSATION SUMMARY:", "[steer]", "VERIFICATION",
                    "ACCEPTANCE CHECK", "STEP BUDGET")):
                continue
            entries.append((index, content))
        return entries[-100:]

    def action_timeline(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        entries = self._timeline_entries()
        if not entries:
            self._notice("no user turns to browse yet", DIM)
            return
        self.push_screen(TimelineScreen(entries), self._handle_timeline)

    def _handle_timeline(self, choice: str) -> None:
        if not choice:
            return
        action, _, raw = choice.partition(":")
        entries = self._timeline_entries()
        try:
            index = int(raw)
        except ValueError:
            return
        position = next((i for i, (message_index, _prompt) in enumerate(entries)
                         if message_index == index), None)
        if position is None:
            self._notice("that turn is no longer in the session", WARNING)
            return
        message_index, prompt = entries[position]
        if action == "edit":
            composer = self.query_one("#prompt", Composer)
            composer.value = prompt
            composer.focus()
            self._notice(
                f"loaded turn {position + 1} into the composer for editing",
                SUCCESS)
            return
        if action == "fork":
            if self._busy:
                self._notice("wait for the current turn to finish", WARNING)
                return
            self._fork_session_at(message_index, position + 1)

    def _fork_session_at(self, message_index: int, turn_number: int) -> None:
        source = self.session
        new = Session.new(self.config.session_dir,
                          title=f"Fork of {source.display_title.split(' · ', 1)[0][:44]} · turn {turn_number}")
        keep = source.messages[:message_index]
        new.messages = [dict(message) for message in keep if isinstance(message, dict)]
        turn_ids = {str(message.get("ui_turn")) for message in new.messages
                    if message.get("ui_turn")}
        try:
            new.set_ui_turns([receipt for receipt in source.ui_turns()
                              if str(receipt.get("id")) in turn_ids])
        except Exception as exc:  # noqa: BLE001
            logger.debug("fork receipt copy failed", exc_info=exc)
        new.save()
        self.sessions.append(new)
        self.session_index = len(self.sessions) - 1
        self._activate_session(new)
        self._notice(
            f"forked from before turn {turn_number} → {new.id}", SUCCESS)

    def action_history_or_sessions(self) -> None:
        """Ctrl+R searches prompt history; falls back to sessions picker."""
        if self._prompt_history:
            self.action_history_search()
        else:
            self.action_session_picker()

    def action_history_search(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        if not self._prompt_history:
            self._notice("prompt history is empty", DIM)
            return
        items = [(str(prompt), "") for prompt in reversed(list(self._prompt_history))]

        def apply(value: str) -> None:
            if not value:
                return
            composer = self.query_one("#prompt", Composer)
            composer.value = value
            composer.cursor_location = (len(value.split("\n")) - 1,
                                        len(value.split("\n")[-1]))
            composer.focus()

        self.push_screen(PickerScreen("Prompt history", items),
                         apply)

    def action_session_picker(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        rows = self._visible_session_rows()
        titles = {row["id"]: row["title"] for row in rows}
        items = [(row["id"], f"{row['messages']} msgs"
                  + (" · pinned" if row["id"] in self._pinned_sessions else "")
                  + (" · unread" if row["id"] in self._unread_sessions else ""))
                 for row in rows]
        def finished(value: str) -> None:
            if value:
                self._resume_session(value)
            self.call_after_refresh(self._restore_prompt_focus)

        self.push_screen(PickerScreen("Sessions", items, label_for=titles.__getitem__,
                                      empty_text=self._no_sessions()),
                         finished)

    def _resume_session(self, value: str) -> None:
        if self._busy:
            self._notice("Press Esc to stop the active turn before switching sessions.",
                         WARNING)
            return
        try:
            session = Session.load(self.config.session_dir, value)
        except (ValueError, OSError) as exc:
            self._error(scrub(str(exc)))
            return
        if session.id in self._archived_sessions:
            self._archived_sessions.discard(session.id)
            self._save_tab_meta()
        self._activate_session(session)
        self._notice(f"resumed {session.display_title}", SUCCESS)

    def action_toggle_tools(self) -> None:
        groups = list(self.query(ActivityGroup))
        if groups:
            expand = any(not group.expanded for group in groups)
            if expand:
                self._hold_transcript_position()
            for group in groups:
                group.set_expanded(expand)
            return
        cards = self.query(".tool")
        expand = any(not card.has_class("expanded") for card in cards)
        for card in cards:
            card.set_class(expand, "expanded")
            for toggle in card.query(".toggle-tool"):
                toggle.update("−" if expand else "+")

    def action_stash(self) -> None:
        prompt = self.query_one("#prompt", Composer)
        if prompt.value.strip():
            self._stash.append(prompt.value)
            prompt.value = ""
            self._notice(f"stashed draft ({len(self._stash)})", DIM)
        elif self._stash:
            prompt.value = self._stash.pop()
            prompt.cursor_position = len(prompt.value)
            self._notice("restored stashed draft", DIM)

    def action_tab_next(self) -> None:
        if self._busy:
            self._notice("wait for the current turn to finish", WARNING)
            return
        if len(self.sessions) < 2:
            return
        self.session_index = (self.session_index + 1) % len(self.sessions)
        self._activate_session(self.sessions[self.session_index])

    def _suggestion_view(self) -> VerticalScroll | None:
        try:
            return self.query_one("#suggestions", VerticalScroll)
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            return None

    def _hide_suggestions(self) -> None:
        self.remove_class("suggesting")
        for row in self._suggestion_rows:
            row.remove_class("selected")
        self._suggestions = []
        self._suggestion_rows = []
        self._suggestion_index = 0
        self._suggestion_kind = "command"
        view = self._suggestion_view()
        if view is not None:
            view.remove_class("visible")

    @staticmethod
    def _text_offset(text: str, location: tuple[int, int]) -> int:
        lines = text.split("\n")
        row = max(0, min(int(location[0]), len(lines) - 1))
        column = max(0, min(int(location[1]), len(lines[row])))
        return sum(len(line) + 1 for line in lines[:row]) + column

    @staticmethod
    def _text_location(text: str, offset: int) -> tuple[int, int]:
        offset = max(0, min(int(offset), len(text)))
        before = text[:offset]
        return before.count("\n"), len(before.rsplit("\n", 1)[-1])

    def _complete_mention(self, chosen: str, *,
                          source_text: str | None = None) -> bool:
        """Replace the active @mention while preserving the rest of the draft."""
        if not chosen:
            return False
        try:
            prompt = self.query_one("#prompt", Composer)
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            return False
        pattern = r"(?:^|\s)@([^\s@]*)$"
        value = str(prompt.value or "")
        cursor = prompt.cursor_location
        if not re.search(pattern, value):
            source = str(source_text or "")
            draft = str(getattr(self, "_last_prompt_draft", "") or "")
            if (draft and re.search(pattern, draft)
                    and (not source or draft.strip() == source.strip())):
                value = draft
                cursor = getattr(self, "_last_prompt_cursor", (0, 0))
            elif re.search(pattern, source):
                value = source
                cursor = self._text_location(source, len(source))
            elif draft and re.search(pattern, draft):
                value = draft
                cursor = getattr(self, "_last_prompt_cursor", (0, 0))
            else:
                return False
        match = re.search(pattern, value)
        if not match:
            return False
        start = match.start(1) - 1
        end = match.end(1)
        cursor_offset = self._text_offset(value, cursor)
        replaced = value[:start] + chosen + value[end:]
        if cursor_offset <= start:
            new_offset = cursor_offset
        elif cursor_offset <= end:
            new_offset = start + len(chosen)
        else:
            new_offset = cursor_offset + len(chosen) - (end - start)
        new_cursor = self._text_location(replaced, new_offset)
        self._suppress_mention_value = replaced
        self._hide_suggestions()
        prompt.value = replaced
        prompt.cursor_location = new_cursor
        self._last_prompt_draft = replaced
        self._last_prompt_cursor = new_cursor
        prompt.focus()
        return True

    def _accept_suggestion(self, index: int | None = None, *,
                           source_text: str | None = None) -> bool:
        """Accept the highlighted suggestion from Enter or a mouse click."""
        if not self._suggestions:
            return False
        if index is None:
            index = self._suggestion_index
        if not 0 <= index < len(self._suggestions):
            return False
        chosen = self._suggestions[index]
        if getattr(self, "_suggestion_kind", "command") == "file":
            return self._complete_mention(chosen, source_text=source_text)
        self._execute_slash(chosen)
        return True

    def _suggestion_label(self, command: str) -> Text:
        label = Text(command, no_wrap=True, overflow="ellipsis")
        if getattr(self, "_suggestion_kind", "command") == "file":
            detail = "attach workspace file"
            name = command.lstrip("@")
            registry = getattr(self, "agent_registry", None)
            definition = registry.get(name) if registry is not None else None
            if definition is not None and definition.can_be_subagent:
                detail = f"subagent · {definition.description or 'delegate'}"
            if not self.has_class("narrow"):
                label.append("  ·  " + detail,
                             style=f"not bold {self.current_theme.variables['secondary-text']}")
            return label
        spec = self.commands.get(command)
        if not self.has_class("narrow") and spec and spec.description:
            gap = " " * max(2, 17 - cell_len(command))
            label.append(gap + spec.description,
                         style=f"not bold {self.current_theme.variables['secondary-text']}")
        return label

    _FILE_CACHE_TTL = 5.0

    def _workspace_files(self) -> list[str]:
        now = time.monotonic()
        try:
            workdir = Path(self.config.workdir).resolve()
        except (OSError, TypeError, ValueError):
            workdir = Path(self.config.workdir)
        key = str(workdir)
        cached_key: str | None = None
        cached_at: float = 0.0
        cached_files: list[str] = []
        raw_cache = getattr(self, "_file_cache", None)
        if isinstance(raw_cache, tuple):
            if len(raw_cache) == 3:
                cached_key, cached_at, cached_files = raw_cache
            elif len(raw_cache) == 2:
                # Accept the legacy (timestamp, files) cache shape.
                cached_key, cached_at, cached_files = key, raw_cache[0], raw_cache[1]
        try:
            age = now - float(cached_at)
        except (TypeError, ValueError):
            age = self._FILE_CACHE_TTL
        if (cached_key == key and 0.0 <= age < self._FILE_CACHE_TTL
                and isinstance(cached_files, list)):
            return list(cached_files)
        from .gitignore import iter_files

        found: list[str] = []
        try:
            for path in iter_files(workdir):
                if len(found) >= 5000:
                    break
                try:
                    relative = str(path.relative_to(workdir)).replace(os.sep, "/")
                except ValueError:
                    continue
                if " " in relative or is_sensitive(path) or is_control(path):
                    continue
                found.append(relative)
        except Exception as exc:  # noqa: BLE001
            logger.debug("file suggestions unavailable", exc_info=exc)
            # Do not cache a failed scan; the next lookup should retry.
            return []
        self._file_cache = (key, now, found)
        return found

    def _agent_suggestions(self, query: str) -> list[str]:
        registry = getattr(self, "agent_registry", None)
        if registry is None:
            return []
        try:
            registry.refresh_if_changed()
        except Exception:  # noqa: BLE001
            pass
        needle = str(query or "").lower()
        names = []
        for definition in registry.subagents():
            if needle and not definition.name.startswith(needle) \
                    and needle not in definition.name:
                continue
            names.append(definition.name)
        names.sort(key=lambda name: (not name.startswith(needle), len(name)))
        return ["@" + name for name in names[:6]]

    def _file_suggestions(self, query: str) -> list[str]:
        needle = str(query or "").lower()
        agents = self._agent_suggestions(query)
        matches = []
        for path in self._workspace_files():
            lowered = path.lower()
            if needle and needle not in lowered:
                continue
            score = (not lowered.startswith(needle), lowered.count("/"),
                     len(path))
            matches.append((score, path))
        matches.sort(key=lambda item: item[0])
        files = ["@" + path for _, path in matches[:12]]
        return list(dict.fromkeys(agents + files))[:12]

    def _render_suggestions(self) -> None:
        view = self._suggestion_view()
        if view is None:
            return
        labels = [self._suggestion_label(command) for command in self._suggestions]
        children = view.children
        # Reuse rows from the previous render while they are still attached
        # and not queued for pruning.  _hide_suggestions clears the row refs
        # but leaves the hidden widgets mounted, so adopt those before making
        # new rows.
        rows = [
            row for row in self._suggestion_rows
            if row.parent is view and not getattr(row, "_pruning", False)
        ]
        if not rows:
            rows = [
                child for child in children
                if isinstance(child, Static)
                and "suggestion-row" in getattr(child, "classes", set())
                and not getattr(child, "_pruning", False)
            ]
        if len(rows) > len(labels):
            for row in rows[len(labels):]:
                row.remove()
            del rows[len(labels):]
        for row, label in zip(rows, labels):
            if row.content != label:
                row.update(label, layout=False)
        new_rows: list[Static] = []
        for label in labels[len(rows):]:
            row = Static(label, classes="suggestion-row", markup=False)
            rows.append(row)
            new_rows.append(row)
        selected = (
            self._suggestion_index
            if 0 <= self._suggestion_index < len(rows) else 0
        )
        for index, row in enumerate(rows):
            row.set_class(index == selected, "selected")
        if new_rows:
            view.mount_all(new_rows)
        self._suggestion_rows = rows
        view.add_class("visible")
        self.add_class("suggesting")
        view.scroll_home(animate=False)

    def _move_suggestion(self, offset: int) -> None:
        rows = self._suggestion_rows
        view = self._suggestion_view()
        if not rows or view is None:
            return
        rows[self._suggestion_index].remove_class("selected")
        self._suggestion_index = (self._suggestion_index + offset) % len(rows)
        row = rows[self._suggestion_index]
        row.add_class("selected")
        view.scroll_to_widget(row, animate=False)

    def _execute_slash(self, command: str) -> None:
        """Run a highlighted command immediately, without a second Enter."""
        if not command:
            return
        prompt = self.query_one("#prompt", Composer)
        prompt.value = ""
        self._hide_suggestions()
        self._run_selected_command(command)

    def _run_selected_command(self, command: str) -> None:
        """Share argument prompts without clearing drafts on palette selection."""
        if not command:
            return
        if command.startswith("action:"):
            method = getattr(self, command.split(":", 1)[1], None)
            if callable(method):
                try:
                    method()
                except Exception as exc:  # noqa: BLE001
                    self._error(f"action failed: {type(exc).__name__}: {exc}")
            return
        if command == "/resume":
            self.action_session_dialog()
            return
        argument_prompt = self.commands.argument_prompt(command)
        if argument_prompt:
            def finish(value: str) -> None:
                if value.strip():
                    self._command(f"{command} {value.strip()}")
            self.push_screen(
                InputScreen(argument_prompt, "required",),
                finish)
            return
        self._command(command)

    def on_text_area_changed(self, event) -> None:
        area = event.text_area
        try:
            if getattr(area, "id", "") == "prompt":
                self._last_prompt_draft = str(area.text)
                self._last_prompt_cursor = area.cursor_location
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
        self._on_value_changed(str(area.text))

    def on_input_changed(self, event: Input.Changed) -> None:
        self._on_value_changed(event.value)

    def _on_value_changed(self, value: str) -> None:
        value = str(value or "")
        suppressed = getattr(self, "_suppress_mention_value", None)
        if suppressed is not None:
            if value == suppressed:
                self._hide_suggestions()
                return
            self._suppress_mention_value = None
        if value.startswith("/") and not any(char.isspace() for char in value):
            self._suggestion_kind = "command"
            self._suggestions = [
                name for name in self.commands.names() if name.startswith(value.lower())
            ]
            self._suggestion_index = 0
            if self._suggestions:
                self._render_suggestions()
                return
        match = re.search(r"(?:^|\s)@([^\s@]*)$", value)
        if match:
            files = self._file_suggestions(match.group(1))
            if files:
                self._suggestion_kind = "file"
                self._suggestions = files
                self._suggestion_index = 0
                self._render_suggestions()
                return
        self._hide_suggestions()

    def on_key(self, event: events.Key) -> None:
        # Active modal screens own keyboard input; never let pending
        # permission shortcuts fire through a palette or review overlay.
        if isinstance(self.screen, ModalScreen):
            return
        if self._approval_event is not None:
            self._permission_key(event)
            return
        try:
            if self.query_one("#effort", EffortBar).has_class("visible"):
                self._effort_key(event)
                return
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            pass
        if (event.key in {"question_mark", "?"}
                or getattr(event, "character", None) == "?") and not isinstance(
                self.screen, ModalScreen):
            try:
                prompt = self.query_one("#prompt", Composer)
                if self.focused is prompt and not prompt.value.strip():
                    self._open_shortcuts(event)
                    return
            except Exception as exc:  # noqa: BLE001
                logger.debug("shortcut overlay failed", exc_info=exc)
        if self._suggestions:
            if event.key in {"down", "tab"}:
                self._move_suggestion(1)
                event.stop()
                return
            if event.key in {"up", "shift+tab"}:
                self._move_suggestion(-1)
                event.stop()
                return
            if event.key == "escape":
                self._hide_suggestions()
                event.stop()
                return
        # Escape is owned solely by the App-level `interrupt` binding
        # (action_interrupt): it closes the activity panel first, and only
        # a later Escape press cancels the turn. Handling Escape in on_key
        # as well would double-fire (on_key runs, then the binding runs)
        # and cancel the turn on the same press that closed the panel.
        if event.key not in {"up", "down"}:
            return
        try:
            prompt = self.query_one("#prompt", Composer)
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            return
        if self.focused is not prompt or not self._prompt_history:
            return
        if "\n" in prompt.value:
            return
        self.action_prompt_history(-1 if event.key == "up" else 1)
        event.stop()

    def action_prompt_history(self, direction: int) -> None:
        prompt = self.query_one("#prompt", Composer)
        if self.focused is not prompt or self._approval_event is not None or not self._prompt_history:
            return
        end = len(self._prompt_history)
        if direction < 0 and self._prompt_index == end:
            self._history_draft = prompt.value
            self._history_cursor = prompt.cursor_location
        self._prompt_index = max(0, min(end, self._prompt_index + direction))
        if self._prompt_index == end:
            prompt.value = self._history_draft
            prompt.cursor_location = self._history_cursor
        else:
            prompt.value = self._prompt_history[self._prompt_index]

    def on_unmount(self) -> None:
        self._closing = True
        self._alive.clear()
        self.cancelled.set()
        if self._approval_event is not None:
            self._approval_value = "d"
            self._approval_event.set()
        try:
            self.agent.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            pass

    def action_quit(self) -> None:
        """Double-press quit guard; first press interrupts a running turn."""
        now = time.monotonic()
        if self._busy and not self.cancelled.is_set():
            self.cancelled.set()
            self._last_update_text = "Stopping after the current operation…"
            self._wait_second = -1
            self._quit_armed_at = now
            self._notice("interrupting — press Ctrl+C again to exit", WARNING)
            self._update_run_indicator()
            self._update_wait()
            self._refresh()
            return
        armed = self._quit_armed_at
        if armed is not None and now - armed <= 3.0:
            self._quit_armed_at = None
            if self._queue:
                self._notice(f"{len(self._queue)} queued prompt(s) discarded",
                             WARNING)
            self.exit()
            return
        self._quit_armed_at = now
        if self._queue:
            self._notice(
                f"{len(self._queue)} queued prompt(s) will be discarded — "
                "press Ctrl+C again to exit", WARNING)
        elif self._busy:
            self._notice("turn stopping — press Ctrl+C again to exit", WARNING)
        else:
            self._notice("press Ctrl+C again to exit", DIM)

        def disarm() -> None:
            if self._quit_armed_at == now:
                self._quit_armed_at = None

        self.set_timer(3.0, disarm)

    def action_interrupt(self) -> bool:
        # Priority bindings run before modal bindings. Let the modal own Escape.
        if isinstance(self.screen, ModalScreen):
            return False
        if getattr(self, "_vim_mode", False) and not self._vim_normal:
            try:
                prompt = self.query_one("#prompt", Composer)
            except Exception:  # noqa: BLE001
                prompt = None
            if prompt is not None and self.focused is prompt and not self._busy:
                self._vim_normal = True
                row, col = prompt.cursor_location
                if col > 0:
                    prompt.cursor_location = (row, col - 1)
                return True
        try:
            bar = self.query_one("#effort", EffortBar)
            if bar.has_class("visible"):
                self._close_effort()
                return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("swallowed exception", exc_info=exc)
            pass
        if self._approval_event is not None:
            bar = self.query_one("#permission", PermissionBar)
            if bar.has_class("editing"):
                bar.stop_edit()
            elif bar.has_class("question"):
                self._resolve_permission("")
            else:
                self._resolve_permission("d")
            return True
        if self._suggestions:
            self._hide_suggestions()
            return True
        if self._activity_open:
            self.action_activity_close()
            return True
        if not self._busy:
            try:
                prompt = self.query_one("#prompt", Composer)
            except Exception:  # noqa: BLE001
                prompt = None
            if (prompt is not None and self.focused is prompt
                    and not prompt.value.strip()):
                now = time.monotonic()
                if now - getattr(self, "_last_escape_at", 0.0) <= 0.6:
                    self._last_escape_at = 0.0
                    self.action_timeline()
                else:
                    self._last_escape_at = now
            return True
        self.cancelled.set()
        self._last_update_text = "Stopping after the current operation…"
        self._wait_second = -1
        self._update_run_indicator()
        self._update_wait()
        self._refresh()
        return True

    # ------------------------------------------------------------------ #
    # Slash commands
    # ------------------------------------------------------------------ #
    def _command(self, line: str) -> None:
        parts = line.split(maxsplit=1)
        if not parts:
            return
        cmd = parts[0].lower()
        value = parts[1].strip() if len(parts) > 1 else ""
        handler = self.commands.handler(cmd) or HANDLERS.get(cmd)
        if handler is None:
            custom = self.custom_commands.get(cmd)
            if custom is None:
                from difflib import get_close_matches
                matches = get_close_matches(cmd, self.commands.names(), n=1, cutoff=0.65)
                hint = f"did you mean {matches[0]}?" if matches else "Ctrl+P to search"
                self._error(f"unknown command {cmd} — {hint} · /help")
                return
            if self._busy:
                self._notice("wait for the current turn to finish", WARNING)
                return
            from .tools.registry import ToolContext, get

            terminal = get("terminal")
            if terminal is None:
                self._error("terminal tool unavailable")
                return
            blocks = custom.shell_blocks(value)
            if blocks and self.config.sandbox == "required":
                self._error("Custom shell blocks have no kernel isolation")
                return
            for command in blocks:
                decision = self.policy.check(
                    terminal, {"command": command},
                    ToolContext(config=self.config, ask_user=None))
                if not decision.allowed:
                    self._error(f"custom command shell blocked: {decision.reason}")
                    return

            def check_shell(command: str) -> tuple[bool, str]:
                return command.strip() in blocks, "command did not pass policy review"

            expanded = custom.expand(value, self.config.workdir,
                                     self.config.max_output, check=check_shell)
            self._submit(expanded)
            return
        try:
            handler(self, value)
        except Exception as exc:  # noqa: BLE001
            self._error(f"{cmd} failed: {type(exc).__name__}: {exc}")

    def _compact_worker(self) -> None:
        try:
            message = self.agent.compact_now()
            self._to_app(self._notice, message, SUCCESS)
            self._to_app(self._refresh_transcript)
        except Exception as exc:  # noqa: BLE001
            self._to_app(self._error, str(exc))
        finally:
            self._to_app(self._done)

    # ------------------------------------------------------------------ #
    # Session replay
    # ------------------------------------------------------------------ #
    def _refresh_transcript(self) -> None:
        """Redraw the visible transcript after history is replaced."""
        self._end_activity()
        view = self._view()
        view.remove_children()
        view.follow_end()
        self._history.clear()
        self._turn_checks.clear()
        self._set_landing(not self.session.messages)
        if self.session.messages:
            self._replay_session()
        self._refresh()

    def _replay_session(self) -> None:
        # Grouping during replay must match live rendering: progress and
        # plain notices keep the execution group alive exactly as they do
        # while busy, instead of fragmenting on every replayed milestone.
        _previous_replay = getattr(self, "_in_replay", False)
        self._in_replay = True
        messages = self.session.messages[-40:]
        if len(self.session.messages) > len(messages):
            self._notice(f"showing the last {len(messages)} messages", FAINT)
        calls: dict[str, dict[str, Any]] = {}
        receipts = {str(row.get("id")): row for row in self.session.ui_turns()}
        displayed: set[str] = set()
        active = ""
        milestones: list[dict[str, str]] = []

        def show_milestones(anchor: str | None = None, *, when: str = "after") -> None:
            outstanding = []
            for item in milestones:
                # Do not replay a "Next" note at the end if its tool was trimmed.
                matches = "before" not in item if anchor is None else item.get(when) == anchor
                if matches:
                    self._add_progress(str(item.get("text") or ""))
                else:
                    outstanding.append(item)
            milestones[:] = outstanding

        def finish_replay() -> None:
            if not active or active not in receipts or active in displayed:
                return
            show_milestones()
            receipt = receipts[active]
            self._add_answer(str(receipt.get("answer") or ""))
            self._turn_result({**receipt, "_replay": True})
            displayed.add(active)

        def start_replay(turn: str, prompt: str | None = None) -> None:
            nonlocal active
            finish_replay()
            active = turn
            if prompt is not None:
                self._add_user(prompt)
            milestones[:] = [item for item in receipts.get(turn, {}).get("milestones", [])
                             if isinstance(item, dict)]
            show_milestones("")

        for index in range(len(self.session.messages) - len(messages) - 1, -1, -1):
            earlier = self.session.messages[index].get("ui_turn")
            if isinstance(earlier, str) and earlier:
                start_replay(earlier)
                break
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = str(message.get("content") or "")
            if role == "user":
                turn = message.get("ui_turn")
                if isinstance(turn, str) and turn:
                    start_replay(turn, content)
                elif content.startswith("CONVERSATION SUMMARY:"):
                    self._notice("conversation summary", FAINT)
                elif not active:
                    self._add_user(content)
            elif role == "assistant":
                turn = message.get("ui_turn")
                if isinstance(turn, str) and turn and turn != active:
                    start_replay(turn)
                tool_calls = message.get("tool_calls") or []
                if tool_calls and (note := _progress_note(content)):
                    self._add_progress(note)
                elif not tool_calls and not active and not completion_claim(content):
                    self._add_answer(content)
                for call in tool_calls if isinstance(tool_calls, list) else ():
                    if not isinstance(call, dict):
                        continue
                    function = call.get("function", {})
                    if not isinstance(function, dict):
                        continue
                    name = function.get("name", "tool")
                    try:
                        args = json.loads(function.get("arguments") or "{}")
                    except (ValueError, TypeError):
                        args = {}
                    if not isinstance(args, dict):
                        args = {}
                    show_milestones(str(call.get("id") or ""), when="before")
                    card, head, gutter, output, row, toggle = self._tool_card(name, args)
                    self._add_activity(card, activity_category(name))
                    calls[call.get("id", "")] = {
                        "name": name, "args": args, "card": card, "head": head,
                        "gutter": gutter, "output": output, "row": row,
                        "toggle": toggle, "group": self._activity,
                    }
            elif role == "tool":
                info = calls.pop(message.get("tool_call_id", ""), None)
                if info is not None:
                    self._update_tool(info, content)
                show_milestones(str(message.get("tool_call_id") or ""))
        finish_replay()
        for info in calls.values():
            self._update_tool(info, '{"error":"No result recorded for this tool call."}')
        if not receipts and not active and messages:
            legacy = self.session.latest_trace_finish()
            if legacy:
                self._turn_result({**legacy, "show_verdict": True})
        if not self.session.messages:
            self._show_welcome()
        self._in_replay = _previous_replay


def run_tui(model: str | None = None, resume: str | None = None) -> None:
    try:
        from .models import ModelCatalog

        cfg = ModelCatalog(load_config()).configured(model)
        session = Session.load(cfg.session_dir, resume) if resume else None
    except ValueError as exc:
        from rich.console import Console
        Console(stderr=True).print(f"[red]ember: {exc}[/red]")
        return
    # Background-thread prints/writes are diverted to the diagnostics log;
    # this (renderer) thread keeps the real terminal streams.
    from .diagnostics import StdioGuard

    guard = StdioGuard(app_thread_id=threading.get_ident()).install()
    try:
        AgentApp(cfg, session=session).run()
    finally:
        guard.restore()
