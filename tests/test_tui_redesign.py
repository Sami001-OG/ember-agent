"""Visual-regression and interaction tests for the redesigned TUI."""

from __future__ import annotations

import asyncio
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rich.cells import cell_len
from rich.color import Color
from rich.console import Console
from rich.style import Style

from my_agent.config import Config
from my_agent.session import Session
from my_agent.tui import AgentApp
from my_agent.ui.branding import (
    COMPACT_HERO_WIDTH, FIRE_FRAMES, LANDING_HERO_WIDTH, LANDING_WIDTH, landing_hero,
)
from my_agent.ui.palette import CommandPaletteScreen, PickerScreen
from my_agent.ui.verification import VerificationScreen
from my_agent.ui.widgets import (
    ActivityGroup, Composer, ProgressRow, ThoughtRow, ToolCard, WaitRow,
)


def screen_text(app) -> str:
    """Actual composed terminal text (what the user sees), not widget .render()."""
    render = app.screen._compositor.render_update(
        full=True, screen_stack=app._background_screens, simplify=True)
    console = Console(
        width=app.size[0], height=app.size[1], file=io.StringIO(),
        force_terminal=True, color_system="truecolor", record=True,
        legacy_windows=False, safe_box=False,
    )
    console.print(render)
    return console.export_text()


class RedesignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self) -> Config:
        return Config(
            workdir=self.root, session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            mcp_config=self.root / "mcp.json",
            custom_models_file=self.root / "custom_models.json",
            autonomy_mode="auto", auto_compact=False, toolsets={"core"},
            tracing=False, calibrate_effort=False, background_tasks=False,
        )

    def run_app(self, scenario, size=(160, 50)) -> None:
        async def wrapper() -> None:
            app = AgentApp(self.config())
            async with app.run_test(size=size) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        asyncio.run(wrapper())

    def test_footer_shows_model_and_keeps_exact_route_available(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("context", {"used": 1, "budget": 100000, "percent": 0.001})
            await pilot.pause()
            footer = app.query_one("#footer")
            parts = footer.render().plain.split(" · ")
            self.assertEqual(parts[0].removeprefix("○ "), app._short_model())
            self.assertEqual(parts[1], "auto")
            self.assertEqual(parts[2], "1 token")
            self.assertTrue(parts[3].endswith("%"))
            self.assertTrue(parts[4].startswith("$"))
            self.assertIn(app.config.model, footer.tooltip.plain)
            self.assertIn("Provider", footer.tooltip.plain)
            self.assertFalse(app.query("#topbar"))
            self.assertFalse(app.query("#tabs"))

        self.run_app(scenario)

    def test_context_uses_provider_usage_and_absolute_tokens(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app.action_toggle_sidebar()
            app._on_event("context", {
                "used": 12345, "budget": 100000, "percent": 12.3,
                "source": "provider",
            })
            await pilot.pause()
            footer = app.query_one("#footer").render().plain
            self.assertIn("12.3k tokens · 12.30%", footer)
            self.assertEqual(app._ctx_source, "provider")
            self.assertEqual(app._ctx_used, 12345)

        self.run_app(scenario)

    def test_narrow_footer_wraps_without_hiding_safety_banner(self) -> None:
        async def scenario(app, pilot):
            app.config.model = (
                "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free")
            app.config.reasoning_effort = "high"
            app.config.reasoning_effort_auto = False
            app.config.dangerously_skip_permissions = True
            app._set_landing(False)
            app._on_event("turn_result", {
                "outcome": "incomplete", "verification": "not_run",
            })
            await pilot.pause()
            footer = app.query_one("#footer")
            banner = app.query_one("#plan-banner")
            self.assertIn(app.config.model, footer.tooltip.plain)
            lines = footer.render().plain.splitlines()
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].endswith(" · high"))
            self.assertIn("% · $", lines[1])
            self.assertEqual(footer.region.height, 2)
            self.assertTrue(banner.display)
            self.assertEqual(banner.render().plain, "Permission prompts disabled")
            self.assertEqual(app._turn_results[app.session.id]["outcome"], "incomplete")

        self.run_app(scenario, size=(34, 16))

    def test_telemetry_shows_cumulative_session_cost(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app.action_toggle_sidebar()
            app.config.model = "openai/gpt-4.1"
            app.agent.total_usage = {
                "prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
            app.agent.usage_by_model = {}
            app._refresh()
            await pilot.pause()
            self.assertIn("$10.0000", app.query_one("#footer").render().plain)

        self.run_app(scenario)

    def test_landing_copy_and_shortcuts_stay_functional(self) -> None:
        async def scenario(app, pilot):
            self.assertTrue(app._landing)
            self.assertTrue(app.query_one("#footer").display)
            for selector in ("#landing-hint", "#welcome-panels"):
                self.assertEqual(len(app.query(selector)), 0)
            self.assertTrue(app.query_one("#landing-hero").display)
            tagline = app.query_one("#landing-tagline")
            self.assertTrue(tagline.display)
            self.assertEqual(tagline.render().plain, "Explore the code. Make the change.")
            self.assertIn(self.root.name, app.query_one("#landing-workspace").render().plain)
            self.assertEqual(app.query_one("#prompt").placeholder,
                             "Ask about this project or describe a change…")
            self.assertIn("Auto", app.query_one("#footer").render().plain)
            self.assertNotIn("tokens", app.query_one("#footer").render().plain)

            await pilot.press("ctrl+r")
            await pilot.pause()
            self.assertIsInstance(app.screen, PickerScreen)
            app.screen.dismiss(None)
            await pilot.pause()

            await pilot.press("ctrl+p")
            await pilot.pause()
            self.assertIsInstance(app.screen, CommandPaletteScreen)
            app.screen.dismiss(None)
            await pilot.pause()

            app.config.model_auto_fetch = False
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "A draft worth preserving"
            for selector, screen in (
                ("#landing-commands", CommandPaletteScreen),
                ("#landing-models", PickerScreen),
                ("#landing-sessions", PickerScreen),
            ):
                await pilot.click(selector)
                await pilot.pause()
                self.assertIsInstance(app.screen, screen)
                app.screen.dismiss(None)
                await pilot.pause()
                self.assertEqual(prompt.value, "A draft worth preserving")

        self.run_app(scenario, size=(80, 24))

    def test_sidebar_appears_only_on_roomy_terminals_and_toggles(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            await pilot.pause()
            self.assertFalse(app.query_one("#sidebar").display)
            self.assertTrue(app.has_class("roomy"))
            await pilot.press("ctrl+b")
            await pilot.pause()
            self.assertTrue(app.query_one("#sidebar").display)
            await pilot.resize_terminal(110, 24)
            await pilot.pause()
            composer = app.query_one("#composer").region
            panel = app.query_one("#sidebar").region
            self.assertEqual(composer.x, panel.x - composer.right)
            self.assertEqual(app.query_one("#prompt").region.x,
                             app.query_one("#footer").content_region.x)
            await pilot.press("ctrl+b")
            await pilot.pause()
            self.assertFalse(app.query_one("#sidebar").display)

        self.run_app(scenario)

    def test_landing_lockup_and_composer_stay_centered_on_resize(self) -> None:
        async def scenario(app, pilot):
            for width, height, hero_size in ((240, 70, (LANDING_HERO_WIDTH, 6)),
                                             (80, 24, (LANDING_HERO_WIDTH, 6)),
                                             (80, 20, (COMPACT_HERO_WIDTH, 3)),
                                             (48, 18, (COMPACT_HERO_WIDTH, 3)),
                                             (34, 24, (COMPACT_HERO_WIDTH, 3)),
                                             (34, 14, (15, 3)),
                                             (34, 11, (7, 1))):
                await pilot.resize_terminal(width, height)
                await pilot.pause()
                hero = app.query_one("#landing-hero").region
                box = app.query_one("#composer").region
                self.assertFalse(app.query_one("#sidebar").display)
                self.assertTrue(app.query_one("#footer").display)
                self.assertTrue(app.query_one("#prompt").has_focus)
                self.assertLessEqual(box.width, LANDING_WIDTH)
                self.assertEqual((hero.width, hero.height), hero_size)
                self.assertEqual(box.y - hero.bottom,
                                 1 if height < 18 else 6 if height >= 32 else 4)
                area = app.query_one("#input-area").region
                self.assertLessEqual(abs(area.y - (height - area.bottom)), 1)
                tagline = app.query_one("#landing-tagline")
                self.assertEqual(tagline.display, height >= 18)
                if width == 34 and height >= 18:
                    self.assertEqual(tagline.render().plain, "Your coding workspace.")
                    self.assertEqual(str(app.query_one("#landing-commands").label), "Menu")
                self.assertLessEqual(abs(hero.center[0] - box.center[0]), 1)
                self.assertLessEqual(abs(box.center[0] - width // 2), 1)
                self.assertLess(box.bottom, height)

        self.run_app(scenario)

    def test_flame_moves_but_wordmark_stays_fixed_for_the_entire_loop(self) -> None:
        for dark in (True, False):
            for width, height, mark_width in ((80, 24, 15), (34, 18, 7), (34, 14, 7)):
                frames = [landing_hero(foreground="#888888", dark=dark, width=width,
                                       height=height, frame=i).plain.splitlines()
                          for i in range(len(FIRE_FRAMES) + 1)]
                self.assertEqual(frames[0], frames[-1])
                self.assertGreater(len({tuple(rows) for rows in frames}), 2)
                letters = [row[mark_width:] for row in frames[0]]
                for rows in frames:
                    self.assertEqual([row[mark_width:] for row in rows], letters)
                    self.assertEqual({cell_len(row) for row in rows}, {cell_len(frames[0][0])})

    def test_landing_flame_tick_preserves_draft_and_pauses_behind_modal(self) -> None:
        async def scenario(app, pilot):
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "Draft"
            await pilot.pause()
            hero = app.query_one("#landing-hero")
            positions = (hero.region, prompt.region)
            with mock.patch.object(app, "_flame_frame", return_value=0) as frame:
                app._tick()
                initial = hero.render().plain
                frame.return_value = 8
                app._tick()
                await pilot.pause()
                self.assertNotEqual(initial, hero.render().plain)
                self.assertEqual((hero.region, prompt.region), positions)
                self.assertEqual(prompt.value, "Draft")
                self.assertTrue(prompt.has_focus)
                await pilot.press("ctrl+p")
                await pilot.pause()
                frame.return_value = 12
                app._tick()
                self.assertEqual(app._hero_frame, 8)
                await pilot.press("escape")
                await pilot.pause()
            app.animation_level = "none"
            app._tick()
            self.assertEqual(hero.render().plain, initial)

        self.run_app(scenario, size=(80, 24))

    def test_landing_labels_fit_their_cells_at_size_boundaries(self) -> None:
        async def scenario(app, pilot):
            app.config.workdir = self.root / ("工作区" * 18)
            app.config.model = "custom/" + "生成モデル" * 10
            widths = []
            for width in (30, 31, 34, 38, 48, 59, 60, 62, 80, 100, 144, 200):
                await pilot.resize_terminal(width, 24)
                await pilot.pause()
                area = app.query_one("#input-area").region
                widths.append(area.width)
                self.assertLessEqual(abs(area.x - (width - area.right)), 1)
                prompt = app.query_one("#prompt")
                self.assertLessEqual(cell_len(prompt.placeholder), prompt.region.width)
                for selector in ("#footer", "#landing-workspace", "#landing-detail"):
                    widget = app.query_one(selector)
                    self.assertLessEqual(cell_len(widget.render().plain), widget.content_region.width)
                    self.assertLessEqual(widget.region.height, 1)
                actions = app.query_one("#landing-actions")
                if actions.display:
                    for button in actions.query("Button"):
                        self.assertIn(button.region, actions.region)
                        self.assertLessEqual(cell_len(button.label.plain) + 2, button.region.width)
            self.assertLess(widths[-4], widths[-3])
            self.assertEqual(widths[-1], widths[-2])

        self.run_app(scenario, size=(80, 24))

    def test_wrapped_landing_notice_and_banner_leave_room_for_a_draft(self) -> None:
        async def scenario(app, pilot):
            app._plan = True
            app.config.dangerously_skip_permissions = True
            app._notice("Connection failed. " + "Check the provider configuration. " * 3)
            prompt = app.query_one("#prompt", Composer)
            draft = "one\ntwo\nthree\nfour\nfive\nsix"
            prompt.value = draft
            for width, height in ((24, 10), (34, 14), (38, 18), (60, 23), (80, 24)):
                await pilot.resize_terminal(width, height)
                await pilot.pause()
                area = app.query_one("#input-area").region
                self.assertLessEqual(app.query_one("#plan-banner").region.bottom, area.y)
                self.assertLessEqual(area.bottom, height)
                self.assertIn(prompt.region, area)
                self.assertEqual(prompt.value, draft)
                self.assertTrue(prompt.has_focus)

        self.run_app(scenario)

    def test_landing_suggestions_leave_room_for_the_prompt(self) -> None:
        async def scenario(app, pilot):
            for width, height in ((80, 24), (34, 18), (34, 11)):
                await pilot.resize_terminal(width, height)
                await pilot.pause()
                prompt = app.query_one("#prompt", Composer)
                prompt.value = ""
                await pilot.press("/")
                suggestions = app.query_one("#suggestions")
                self.assertFalse(app.query_one("#landing-tagline").display)
                self.assertFalse(app.query_one("#landing-actions").display)
                self.assertTrue(suggestions.display)
                self.assertGreater(suggestions.region.height, 0)
                self.assertLessEqual(suggestions.region.bottom, prompt.region.y)
                self.assertLessEqual(prompt.region.bottom, height)
                self.assertTrue(prompt.has_focus)
                await pilot.press("escape")
                self.assertFalse(suggestions.display)

        self.run_app(scenario)

    def test_model_led_completion_is_done_not_unverified(self) -> None:
        async def scenario(app, pilot):
            self.assertTrue(app.config.model_led)
            self.assertEqual(
                app._verdict({"outcome": "complete", "verification": "unverified"})[0],
                "Done")
            self.assertEqual(
                app._verdict({"outcome": "complete", "verification": "passed"})[0],
                "Checks passed")
            self.assertEqual(
                app._verdict({"outcome": "verification_failed",
                              "verification": "failed"})[0],
                "Verification failed")
            self.assertEqual(
                app._verdict({"outcome": "complete",
                              "verification": "blocked"})[0],
                "Check blocked")

        self.run_app(scenario)

    def test_footer_shows_usage_only_and_can_be_hidden(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            await pilot.pause()
            footer = app.query_one("#footer")
            composer = app.query_one("#composer")
            self.assertTrue(footer.display)
            self.assertEqual(composer.region.bottom, footer.region.y)
            self.assertNotIn("Enter send", footer.render().plain)
            self.assertNotIn("Ctrl+P", footer.render().plain)
            app._command("/footer off")
            await pilot.pause()
            self.assertFalse(footer.display)
            app._command("/footer on")
            await pilot.pause()
            self.assertTrue(footer.display)
            self.assertTrue(app.query_one("#prompt").has_focus)

        self.run_app(scenario, size=(80, 24))

    def test_transcript_roles_and_tool_status_are_visible(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            prompt = "Fix the parser\nKeep [brackets] and > literal."
            app._add_user(prompt)
            app._add_thought("I should read the failing test first.")
            app._on_event("tool_start", {
                "id": "t1", "name": "read_file", "args": {"path": "parser.py"}})
            app._on_event("tool_result", {
                "id": "t1", "name": "read_file",
                "result": '{"total_lines": 42}'})
            app._on_event("final", {"text": "**Patched.** The parser now passes."})
            await pilot.pause()
            await pilot.pause()
            user = app.query_one(".user")
            message = user.query_one(".user-text")
            chevron = user.query_one(".user-chevron")
            self.assertEqual(list(user.children), [chevron, message])
            self.assertEqual(chevron.render().plain, "›")
            self.assertEqual(chevron.styles.color.hex,
                             app.current_theme.variables["prompt-accent"].upper())
            self.assertEqual(message.render().plain, prompt)
            self.assertEqual(user.styles.border_left[0], "")
            self.assertNotEqual(user.styles.background, app.screen.styles.background)
            answer = app.query_one(".answer")
            self.assertFalse(app.query(".answer-head"))
            group = app.query_one(ActivityGroup)
            self.assertEqual(group.region.height, 1)
            self.assertGreater(group.region.y, user.region.bottom)
            self.assertGreater(answer.region.y, group.region.bottom)
            self.assertEqual(message.region.x, answer.region.x)
            card = app.query_one(ToolCard)
            self.assertEqual(card.query_one(".tool-state").render().plain, "")
            self.assertTrue(card.has_class("ok"))
            head = card.tool_head.render().plain
            self.assertIn("·", head)
            self.assertIn("s", head)

        self.run_app(scenario)

    def test_slash_menu_adapts_in_place_without_losing_selection(self) -> None:
        async def scenario(app, pilot):
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "/"
            await pilot.pause()
            await pilot.press("up")
            selected = app.query_one(".suggestion-row.selected")
            command = app._suggestions[app._suggestion_index]
            description = app.commands.get(command).description
            self.assertIn(description, selected.render().plain)
            for size in ((34, 14), (48, 18), (80, 24)):
                await pilot.resize_terminal(*size)
                await pilot.pause()
                self.assertIs(selected, app.query_one(".suggestion-row.selected"))
                self.assertIn(selected.region, app.query_one("#suggestions").region)
                self.assertTrue(prompt.has_focus)
                if size[0] < 60:
                    self.assertEqual(selected.render().plain, command)
                else:
                    self.assertIn(description, selected.render().plain)

        self.run_app(scenario, size=(100, 30))

    def test_suggestions_reuse_rows_during_rapid_narrowing_and_expanding(self) -> None:
        async def scenario(app, pilot):
            prompt = app.query_one("#prompt", Composer)
            view = app.query_one("#suggestions")
            prompt.value = "/"
            await pilot.pause()
            initial = tuple(view.query(".suggestion-row"))
            self.assertGreater(len(initial), 2)
            self.assertEqual(len(initial), len(app._suggestions))

            prompt.value = "/he"
            await pilot.pause()
            narrowed = tuple(view.query(".suggestion-row"))
            self.assertEqual(len(narrowed), len(app._suggestions))
            self.assertLess(len(narrowed), len(initial))
            self.assertIs(narrowed[0], initial[0])
            self.assertEqual(
                [row.render().plain for row in narrowed],
                [app._suggestion_label(command).plain
                 for command in app._suggestions],
            )
            self.assertIs(view.query_one(".suggestion-row.selected"), narrowed[0])

            # Narrow and expand before queued removals settle.
            app._on_value_changed("/")
            app._on_value_changed("/he")
            app._on_value_changed("/")
            await pilot.pause()
            expanded = tuple(view.query(".suggestion-row"))
            self.assertEqual(len(expanded), len(initial))
            self.assertEqual(len({id(row) for row in expanded}), len(expanded))
            self.assertIs(expanded[0], narrowed[0])
            self.assertEqual(
                [row.render().plain for row in expanded],
                [app._suggestion_label(command).plain
                 for command in app._suggestions],
            )
            selected = view.query(".suggestion-row.selected")
            self.assertEqual(len(selected), 1)
            self.assertIs(selected.first(), expanded[0])

            # Escape clears row refs but leaves the rows mounted and hidden.
            await pilot.press("escape")
            await pilot.pause()
            self.assertFalse(app._suggestion_rows)
            self.assertTrue(view.children)
            app._on_value_changed("/")
            await pilot.pause()
            reopened = tuple(view.query(".suggestion-row"))
            self.assertEqual(len(reopened), len(initial))
            self.assertEqual(len({id(row) for row in reopened}), len(reopened))
            self.assertEqual(
                [row.render().plain for row in reopened],
                [app._suggestion_label(command).plain
                 for command in app._suggestions],
            )
            self.assertEqual(
                len(view.query(".suggestion-row.selected")), 1)

        self.run_app(scenario)

    def test_palette_keeps_selection_and_key_guide_visible(self) -> None:
        async def scenario(app, pilot):
            await pilot.press("ctrl+p")
            await pilot.pause()
            screen = app.screen
            view = screen.query_one("#palette-list")
            hint = screen.query_one("#palette-hint")
            self.assertGreaterEqual(view.region.height, 4)
            self.assertIn("Esc", hint.render().plain)
            self.assertLessEqual(hint.region.bottom, screen.query_one("#palette").content_region.bottom)
            first = screen.query_one(".palette-row.selected")
            self.assertEqual(first.content_region.x, view.children[1].content_region.x)
            await pilot.press("up")
            await pilot.pause()
            selected = screen.query_one(".palette-row.selected")
            self.assertIn(selected.region, view.region)
            await pilot.resize_terminal(100, 30)
            await pilot.pause()
            self.assertIn("Enter run", hint.render().plain)
            self.assertIn(selected.region, view.region)
            await pilot.resize_terminal(34, 14)
            await pilot.pause()
            self.assertIn(selected.region, view.region)

        self.run_app(scenario, size=(34, 14))

    def test_inline_code_uses_the_neutral_palette(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_answer("Use `retry()` before changing the loop.")
            await pilot.pause()
            await pilot.pause()
            paragraph = app.query_one(".answer MarkdownParagraph")
            inline = paragraph.get_component_rich_style("code_inline")
            self.assertTrue(inline.bold)
            self.assertEqual(
                inline.bgcolor.triplet,
                Color.parse(app.current_theme.variables["surface3"]).triplet)
            self.assertEqual(
                inline.color.triplet,
                Color.parse(app.current_theme.foreground).triplet)

        self.run_app(scenario, size=(80, 24))

    def test_answer_hierarchy_and_public_progress_have_distinct_ink(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("progress", {"text": "I'll check the existing renderer."})
            app._add_answer("# A clear headline\n\n## A section\n\n### Detail\n\n> A quote")
            await pilot.pause()
            heading = app.query_one(".answer MarkdownH1")
            section = app.query_one(".answer MarkdownH2")
            self.assertEqual(heading.styles.color.hex,
                             app.current_theme.variables["heading"].upper())
            # Textual renders theme primaries one red-step darker; assert the
            # exact rendered token so the amber hierarchy stays pinned.
            self.assertEqual(section.styles.color.hex, "#E87136")
            progress = app.query_one(".progress-text")
            spark = app.query_one(".progress-spark")
            self.assertEqual(spark.render().plain, "✦")
            self.assertEqual(progress.styles.color.hex,
                             app.current_theme.variables["progress-ink"].upper())
            self.assertEqual(progress.region.x, heading.region.x)
            app._command("/theme light")
            await pilot.pause()
            theme = app.current_theme
            self.assertFalse(theme.dark)
            detail = app.query_one(".answer MarkdownH3")
            quote = app.query_one(".answer MarkdownBlockQuote")
            self.assertEqual(detail.styles.color.hex, theme.variables["progress-ink"].upper())
            self.assertEqual(quote.styles.color.hex, theme.variables["secondary-text"].upper())
            self.assertEqual(quote.region.x, detail.region.x)

        self.run_app(scenario, size=(80, 24))

    def test_streamed_reasoning_stays_in_one_thought_row(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("Inspect the wallpaper")
            app._on_event("reasoning", {"text": "I should inspect "})
            app._on_event("reasoning", {"text": "the SVG."})
            await pilot.pause(0.12)
            group = app.query_one(ActivityGroup)
            self.assertEqual(group.summary.render().plain, "1 thought")
            rows = list(app.query(ThoughtRow))
            self.assertEqual(len(rows), 1)
            self.assertIn("I should inspect the SVG.", rows[0].full_text)
            app._on_event("thought", {
                "text": "I should inspect the SVG and then patch one section."})
            await pilot.pause(0.12)
            rows = list(app.query(ThoughtRow))
            self.assertEqual(len(rows), 1)
            self.assertIn("and then patch", rows[0].full_text)
            self.assertEqual(group.summary.render().plain, "1 thought")

        self.run_app(scenario)

    def test_streamed_reasoning_with_preview_and_final_stays_one_thought(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("Inspect the parser")
            app._begin_work("Thinking")
            app._on_event("reasoning", {"text": "Inspect the parser "})
            app._on_event("reasoning", {"text": "carefully."})
            await pilot.pause(0.1)
            app._on_event("delta", {
                "text": "Draft preview answer.",
                "provisional": True, "answer_preview": True})
            await pilot.pause(0.1)
            group = app.query_one(ActivityGroup)
            answer_row = app.query_one(".answer-row")
            self.assertGreater(answer_row.region.y, group.region.bottom)
            self.assertEqual(len(list(app.query(ThoughtRow))), 1)

            final_thought = "Inspect the parser carefully before patching."
            app._on_event("thought", {"text": final_thought})
            app._on_event("final", {"text": "Patched the parser."})
            async with asyncio.timeout(5):
                while app.query(".stream"):
                    await pilot.pause()
            await pilot.pause(0.05)
            groups = list(app.query(ActivityGroup))
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].summary.render().plain, "1 thought")
            rows = list(app.query(ThoughtRow))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].full_text, final_thought)
            self.assertEqual(
                [item for item in app._history if item.startswith("(")],
                [f"({final_thought})"])
            self.assertEqual(app._history.count("Patched the parser."), 1)
            groups[0].set_expanded(True)
            await pilot.pause()
            rendered = screen_text(app)
            self.assertEqual(rendered.count(final_thought), 1)
            self.assertEqual(rendered.count("1 thought"), 1)
            self.assertEqual(rendered.count("Patched the parser."), 1)

        self.run_app(scenario)

    def test_streamed_reasoning_with_answer_segment_stays_one_thought(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("Explain the result")
            app._begin_work("Thinking")
            app._on_event("reasoning", {"text": "Think through "})
            app._on_event("reasoning", {"text": "the details."})
            await pilot.pause(0.1)
            app._on_event("answer_segment", {
                "text": "Partial accepted answer ", "tokens_per_second": 50})
            await pilot.pause(0.1)
            final_thought = "Think through the details."
            app._on_event("thought", {"text": final_thought})
            await pilot.pause(0.1)
            groups = list(app.query(ActivityGroup))
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].summary.render().plain, "1 thought")
            rows = list(app.query(ThoughtRow))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].full_text, final_thought)
            self.assertEqual(
                [item for item in app._history if item.startswith("(")],
                [f"({final_thought})"])
            answer_row = app.query_one(".answer-row")
            self.assertGreater(answer_row.region.y, groups[0].region.bottom)

        self.run_app(scenario)

    def test_preview_progress_thought_then_tool_share_one_new_group(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("Fix the parser")
            app._begin_work("Thinking")
            app._on_event("delta", {
                "text": "Checking the parser first.",
                "provisional": True, "answer_preview": True})
            await pilot.pause(0.1)
            app._on_event("progress", {"text": "I'll inspect parser.py."})
            await pilot.pause(0.05)
            app._on_event("thought", {"text": "Read parser.py before patching."})
            app._on_event("tool_start", {
                "id": "t1", "name": "read_file", "args": {"path": "parser.py"}})
            app._on_event("tool_result", {
                "id": "t1", "name": "read_file",
                "result": '{"total_lines": 42}'})
            await pilot.pause(0.1)
            groups = list(app.query(ActivityGroup))
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].summary.render().plain,
                             "1 thought · 1 read")
            rows = list(app.query(ThoughtRow))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].full_text, "Read parser.py before patching.")
            self.assertEqual(groups[0].query_one(ThoughtRow), rows[0])
            cards = list(app.query(ToolCard))
            self.assertEqual(len(cards), 1)
            self.assertEqual(groups[0].query_one(ToolCard), cards[0])
            self.assertEqual(len(list(app.query(ProgressRow))), 1)
            self.assertEqual(app._history.count("✻ I'll inspect parser.py."), 1)
            self.assertEqual(
                app._history.count("(Read parser.py before patching.)"), 1)
            self.assertEqual(
                sum(1 for item in app._history if item.startswith("● ")), 1)
            app._busy = False

        self.run_app(scenario)

    def test_non_streaming_thought_baseline_has_one_row_and_history(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("Baseline turn")
            app._on_event("thought", {"text": "Baseline distinct thought."})
            app._on_event("final", {"text": "Baseline final answer."})
            async with asyncio.timeout(5):
                while app.query(".stream"):
                    await pilot.pause()
            await pilot.pause(0.05)
            groups = list(app.query(ActivityGroup))
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].summary.render().plain, "1 thought")
            rows = list(app.query(ThoughtRow))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].full_text, "Baseline distinct thought.")
            self.assertEqual(
                [item for item in app._history if item.startswith("(")],
                ["(Baseline distinct thought.)"])
            self.assertEqual(app._history.count("Baseline final answer."), 1)
            groups[0].set_expanded(True)
            await pilot.pause()
            rendered = screen_text(app)
            self.assertEqual(rendered.count("Baseline distinct thought."), 1)
            self.assertEqual(rendered.count("Baseline final answer."), 1)

        self.run_app(scenario)

    def test_hidden_streamed_reasoning_has_no_phantom_thought(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._command("/think hide")
            await pilot.pause()
            self.assertFalse(app._show_thinking)
            app._add_user("Inspect quietly")
            app._begin_work("Thinking")
            app._on_event("reasoning", {"text": "Private hidden reasoning."})
            await pilot.pause(0.1)
            app._on_event("delta", {
                "text": "Visible preview answer.",
                "provisional": True, "answer_preview": True})
            await pilot.pause(0.1)
            self.assertEqual(len(list(app.query(ThoughtRow))), 0)
            app._on_event("thought", {
                "text": "Private hidden reasoning final."})
            app._on_event("final", {"text": "Final answer."})
            async with asyncio.timeout(5):
                while app.query(".stream"):
                    await pilot.pause()
            await pilot.pause(0.05)
            self.assertEqual(len(list(app.query(ThoughtRow))), 0)
            self.assertEqual(len(list(app.query(ActivityGroup))), 0)
            self.assertEqual(
                [item for item in app._history if item.startswith("(")],
                ["(Private hidden reasoning final.)"])
            self.assertEqual(app._history.count("Final answer."), 1)
            rendered = screen_text(app)
            self.assertNotIn("Private hidden reasoning", rendered)
            self.assertNotIn("1 thought", rendered)
            self.assertIn("Final answer.", rendered)

        self.run_app(scenario)

    def test_preview_after_reasoning_places_answer_below_old_group_and_tool_new_group(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("Inspect the project")
            app._begin_work("Thinking")
            app._on_event("reasoning", {"text": "Initial reasoning."})
            await pilot.pause(0.1)
            old_group = app.query_one(ActivityGroup)
            app._on_event("delta", {
                "text": "Draft answer preview.",
                "provisional": True, "answer_preview": True})
            await pilot.pause(0.1)
            answer_row = app.query_one(".answer-row")
            self.assertGreater(answer_row.region.y, old_group.region.bottom)
            self.assertEqual(len(list(app.query(ActivityGroup))), 1)
            app._on_event("thought", {"text": "Initial reasoning final."})
            await pilot.pause(0.1)
            rows = list(app.query(ThoughtRow))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].full_text, "Initial reasoning final.")
            app._on_event("tool_start", {
                "id": "t1", "name": "read_file", "args": {"path": "tui.py"}})
            app._on_event("tool_result", {
                "id": "t1", "name": "read_file",
                "result": '{"total_lines": 10}'})
            await pilot.pause(0.1)
            groups = list(app.query(ActivityGroup))
            self.assertEqual(len(groups), 2)
            self.assertIs(groups[0], old_group)
            self.assertEqual(list(groups[0].query(ToolCard)), [])
            self.assertEqual(len(list(groups[1].query(ToolCard))), 1)
            self.assertIs(app._activity, groups[1])
            self.assertGreaterEqual(groups[1].region.y, old_group.region.bottom)
            self.assertFalse(app.query(".stream"))
            app._busy = False

        self.run_app(scenario)

    def test_distinct_thoughts_stay_separate_across_true_boundaries(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("First turn")
            app._on_event("reasoning", {"text": "First thought."})
            app._on_event("thought", {"text": "First thought."})
            await pilot.pause(0.1)
            app._add_user("Second turn")
            app._on_event("reasoning", {"text": "Second thought."})
            app._on_event("thought", {"text": "Second thought."})
            await pilot.pause(0.1)
            rows = list(app.query(ThoughtRow))
            self.assertEqual([row.full_text for row in rows],
                             ["First thought.", "Second thought."])
            self.assertEqual(len(list(app.query(ActivityGroup))), 2)
            self.assertEqual(app._history.count("(First thought.)"), 1)
            self.assertEqual(app._history.count("(Second thought.)"), 1)

            app._end_activity()
            app._on_event("reasoning", {"text": "Third thought."})
            app._on_event("thought", {"text": "Third thought."})
            await pilot.pause(0.1)
            app._end_activity()
            app._on_event("reasoning", {"text": "Fourth thought."})
            app._on_event("thought", {"text": "Fourth thought."})
            await pilot.pause(0.1)
            rows = list(app.query(ThoughtRow))
            self.assertEqual(
                [row.full_text for row in rows],
                ["First thought.", "Second thought.",
                 "Third thought.", "Fourth thought."])
            self.assertEqual(len(list(app.query(ActivityGroup))), 4)
            for text in ("First thought.", "Second thought.",
                         "Third thought.", "Fourth thought."):
                self.assertEqual(app._history.count(f"({text})"), 1)

        self.run_app(scenario)

    def test_reset_and_resume_without_final_thought_leave_no_phantom(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("First attempt")
            app._begin_work("Thinking")
            app._on_event("reasoning", {"text": "Unfinished reasoning."})
            app._on_event("delta", {
                "text": "Draft preview.",
                "provisional": True, "answer_preview": True})
            await pilot.pause(0.1)
            self.assertEqual(len(list(app.query(ThoughtRow))), 1)
            app._on_event("stream_reset", {})
            await pilot.pause(0.1)
            self.assertNotIn("(Unfinished reasoning.)", app._history)
            app._on_event("reasoning", {"text": "Fresh reasoning."})
            app._on_event("thought", {"text": "Fresh reasoning final."})
            await pilot.pause(0.1)
            rows = list(app.query(ThoughtRow))
            self.assertEqual(
                [row.full_text for row in rows],
                ["Unfinished reasoning.", "Fresh reasoning final."])
            self.assertEqual(app._history.count("(Fresh reasoning final.)"), 1)
            self.assertNotIn("(Unfinished reasoning.)", app._history)

            # Switching/resuming a session while a reasoning pointer is active
            # must not leave the new transcript missing its final thought.
            app._on_event("reasoning", {"text": "Stale pointer text."})
            await pilot.pause(0.1)
            other = Session.new(app.config.session_dir, title="saved")
            other.append({"role": "user", "content": "Saved prompt",
                          "ui_turn": "turn-saved"})
            other.append({"role": "assistant", "content": "Saved answer",
                          "ui_turn": "turn-saved"})
            other.record_ui_turn({
                "id": "turn-saved", "answer": "Saved answer",
                "outcome": "complete", "verification": "unverified",
                "show_verdict": False,
            })
            other.finish([])
            app._activate_session(other)
            await pilot.pause(0.1)
            self.assertIsNone(app._reasoning_row)
            self.assertFalse(app._reasoning_streamed)
            app._on_event("reasoning", {"text": "New session reasoning."})
            app._on_event("thought", {"text": "New session reasoning final."})
            await pilot.pause(0.1)
            rows = list(app.query(ThoughtRow))
            self.assertEqual([row.full_text for row in rows],
                             ["New session reasoning final."])
            self.assertEqual(
                app._history.count("(New session reasoning final.)"), 1)
            self.assertNotIn("Stale pointer text.", "\n".join(app._history))
            app._busy = False

        self.run_app(scenario)

    def test_edit_section_shows_the_code_change(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("tool_start", {
                "id": "write", "name": "write_file",
                "args": {"path": "wallpaper.svg",
                         "content": "<svg>\n  <rect width='10' />\n</svg>"},
            })
            app._on_event("tool_result", {
                "id": "write", "name": "write_file",
                "result": '{"path":"wallpaper.svg","bytes":32,"changed":true}',
            })
            app._on_event("tool_start", {
                "id": "patch", "name": "patch",
                "args": {"path": "wallpaper.svg",
                         "old": "<rect width='10' />",
                         "new": "<rect width='20' />"},
            })
            app._on_event("tool_result", {
                "id": "patch", "name": "patch",
                "result": '{"path":"wallpaper.svg","changed":4}',
            })
            await pilot.pause()
            group = app.query_one(ActivityGroup)
            self.assertEqual(group.summary.render().plain, "2 edits")
            self.assertFalse(group.expanded)
            group.set_expanded(True)
            await pilot.pause()
            cards = list(app.query(ToolCard))
            self.assertEqual(len(cards), 2)
            written = cards[0].tool_output.render().plain
            patched = cards[1].tool_output.render().plain
            self.assertIn("content:", written)
            self.assertIn("<svg>", written)
            self.assertIn("-<rect width='10' />", patched)
            self.assertIn("+<rect width='20' />", patched)

        self.run_app(scenario)

    def test_activity_rows_use_indentation_without_filled_backgrounds(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("Fix the parser")
            app._add_thought("The test imports the project package.")
            app._on_event("tool_start", {
                "id": "t1", "name": "read_file", "args": {"path": "parser.py"}})
            app._on_event("tool_result", {
                "id": "t1", "name": "read_file",
                "result": '{"total_lines": 42}'})
            await pilot.pause()
            group = app.query_one(ActivityGroup)
            group.set_expanded(True)
            await pilot.pause()
            thought = app.query_one(ThoughtRow)
            card = app.query_one(ToolCard)
            for widget in (group, thought, card):
                self.assertIn("a=0", str(widget.styles.background))
            self.assertEqual(group.body.styles.border_left[0], "")
            self.assertGreaterEqual(group.summary.region.x, group.body.region.x)
            text_style = thought.text.styles.text_style
            self.assertFalse(getattr(text_style, "italic", False))
            self.assertFalse(getattr(text_style, "bold", False))

        self.run_app(scenario)

    def test_keyboard_can_identify_and_toggle_collapsed_activity(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_thought("Read the project tests.")
            await pilot.pause()
            group = app.query_one(ActivityGroup)
            thought = app.query_one(ThoughtRow)
            prompt = app.query_one("#prompt", Composer)
            self.assertTrue(prompt.has_focus)
            self.assertFalse(group.expanded)
            self.assertNotIn(thought, app.screen.focus_chain)
            for _ in app.screen.focus_chain:
                await pilot.press("shift+tab")
                if group.has_focus:
                    break
            self.assertTrue(group.has_focus)
            self.assertTrue(group.summary.styles.text_style.underline)
            await pilot.press("enter")
            self.assertTrue(group.expanded)
            await pilot.press("tab")
            self.assertTrue(thought.has_focus)
            self.assertFalse(group.summary.styles.text_style.underline)
            await pilot.press("space")
            self.assertTrue(thought.expanded)
            await pilot.press("shift+tab", "space")
            self.assertFalse(group.expanded)
            self.assertTrue(group.has_focus)
            self.assertNotIn(thought, app.screen.focus_chain)

        self.run_app(scenario, size=(34, 16))

    def test_expanding_evidence_does_not_scroll_past_the_focused_group(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("Inspect the parser.")
            for index in range(20):
                app._add_thought(f"Inspection detail {index}")
            app._on_event("final", {"text": "The parser accepts empty input."})
            await pilot.pause()
            view = app._view()
            self.assertTrue(view.following)
            group = app.query_one(ActivityGroup)
            group.focus()
            await pilot.pause()
            position = group.region.y
            await pilot.press("enter")
            await pilot.pause()
            await pilot.pause()
            self.assertTrue(group.expanded)
            self.assertTrue(group.has_focus)
            self.assertEqual(group.region.y, position)
            self.assertFalse(view.following)
            self.assertLess(view.scroll_y, view.max_scroll_y)
            self.assertTrue(app.query_one("#jump").display)

        self.run_app(scenario, size=(48, 18))

    def test_expanding_evidence_ignores_early_refresh_before_layout(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("Inspect the parser.")
            for index in range(20):
                app._add_thought(f"Inspection detail {index}")
            app._on_event("final", {"text": "The parser accepts empty input."})
            await pilot.pause()
            view = app._view()
            self.assertTrue(view.following)
            group = app.query_one(ActivityGroup)
            group.focus()
            await pilot.pause()
            position = group.region.y

            def early_refresh(callback, *args, **kwargs):
                # Model a refresh callback running before the expansion's
                # CSS layout updates max_scroll_y (as seen on Windows CI).
                callback(*args, **kwargs)
                return True

            with mock.patch.object(app, "call_after_refresh",
                                   side_effect=early_refresh):
                await pilot.press("enter")
            await pilot.pause()
            await pilot.pause()
            self.assertTrue(group.expanded)
            self.assertTrue(group.has_focus)
            self.assertEqual(group.region.y, position)
            self.assertFalse(view.following)
            self.assertLess(view.scroll_y, view.max_scroll_y)
            self.assertTrue(app.query_one("#jump").display)

        self.run_app(scenario, size=(48, 18))

    def test_narrow_activity_shows_failure_before_routine_counts(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_user("Check the parser.")
            app._add_thought("Check the parser.")
            app._on_event("tool_start", {
                "id": "v", "name": "verify", "args": {"command": "unit tests"}})
            app._on_event("tool_result", {
                "id": "v", "name": "verify", "result": '{"passed":false}'})
            app._on_event("final", {"text": "The check did not pass."})
            await pilot.pause()
            await pilot.pause()
            group = app.query_one(ActivityGroup)
            self.assertTrue(group.expanded)
            self.assertTrue(group.has_class("has-errors"))
            self.assertTrue(group.summary.render().plain.startswith("1 failed · "))
            self.assertGreaterEqual(group.summary.region.width, len("1 failed"))
            self.assertGreater(app.query_one(".answer").region.y,
                               group.region.bottom)

        self.run_app(scenario, size=(34, 14))

    def test_streaming_preserves_answer_row_and_diff_colors(self) -> None:
        from my_agent.ui.diff_view import DiffScreen

        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("delta", {"text": "Partial answer"})
            await pilot.pause()
            stream = app.query_one(".stream")
            self.assertEqual(stream.render().plain, "Partial answer▍")
            row = stream.parent
            app._on_event("final", {"text": "Partial answer complete."})
            # Markdown mounts asynchronously after the next refresh. Frame
            # counts vary with the terminal driver and CI load.
            async with asyncio.timeout(5):
                while app.query(".stream"):
                    await pilot.pause()
            markdown = app.query_one("Markdown")
            self.assertIs(markdown.parent, row)
            self.assertEqual(markdown.source, "Partial answer complete.")
            self.assertEqual(len(app.query(".answer-row")), 1)
            self.assertTrue(app.query_one("#prompt").has_focus)

            diff = DiffScreen({"a.py": "@@ -1 +1 @@\n-old line\n+new line"})
            text = diff._text()
            self.assertIn("-old line", text.plain)
            self.assertIn("+new line", text.plain)
            styles = " ".join(str(span.style) for span in text.spans)
            self.assertIn("#E57373", styles.upper())
            self.assertIn("#91C99A", styles.upper())

        self.run_app(scenario)

    def test_verification_modal_exposes_evidence(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("tool_result", {
                "name": "verify", "id": "v1",
                "result": '{"passed":true,"command":"unit tests","output":"3 passed"}'})
            app._on_event("turn_result", {
                "outcome": "complete", "verification": "passed",
                "duration": 0.5, "tokens": 25, "cost": 0.0,
                "requirements": [{"name": "retry", "evidence": "probe passed"}],
            })
            await pilot.press("f8")
            await pilot.pause()
            self.assertIsInstance(app.screen, VerificationScreen)
            text = app.screen._body().plain
            self.assertIn("VERIFIED", text)
            self.assertIn("retry", text)
            self.assertIn("unit tests", text)
            self.assertIn("3 passed", text)
            app.screen.dismiss(None)
            await pilot.pause()

        self.run_app(scenario)

    def test_scrolling_and_cancellation(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            # Populate more rows than the enlarged viewport can display.
            for index in range(app.size.height * 2):
                app._notice(f"line {index}")
            await pilot.pause()
            view = app._view()
            view.scroll_end(animate=False)
            await pilot.pause()
            bottom = view.scroll_offset.y
            self.assertGreater(bottom, 0)
            app.action_page_up()
            await pilot.pause()
            self.assertLess(view.scroll_offset.y, bottom)
            app.action_page_down()
            await pilot.pause()
            self.assertGreater(view.scroll_offset.y, 0)

            app._busy = True
            app.cancelled.clear()
            self.assertTrue(app.action_interrupt())
            self.assertTrue(app.cancelled.is_set())
            await pilot.pause()
            self.assertIn("Stopping", app.query_one(WaitRow).text.render().plain)
            app._busy = False

        self.run_app(scenario)

    def test_adaptive_sizes_preserve_draft_and_transcript_space(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            prompt = app.query_one("#prompt", Composer)
            prompt.value = "preserve this draft"
            app._add_user("Check the layout")
            app._on_event("delta", {"text": "Streaming answer"})
            for width, height in ((34, 14), (40, 20), (48, 18), (60, 24),
                                  (80, 24), (100, 30), (120, 40),
                                  (160, 50), (200, 60), (240, 70)):
                await pilot.resize_terminal(width, height)
                await pilot.pause()
                self.assertEqual(prompt.value, "preserve this draft")
                self.assertTrue(prompt.has_focus)
                self.assertLessEqual(prompt.region.bottom, height)
                self.assertGreater(prompt.region.width, 0)
                self.assertGreater(app.query_one("#messages").region.height, height // 2)
                self.assertFalse(app.query("#topbar"))
                self.assertFalse(app.query_one("#sidebar").display)
                answer = app.query_one(".answer-row").region
                composer = app.query_one("#composer").region
                self.assertLessEqual(answer.width, 88)
                self.assertEqual(answer.width, composer.width)
                self.assertEqual(answer.x, composer.x)
                for selector in (".user-text", ".answer-row", "#footer"):
                    self.assertEqual(app.query_one(selector).content_region.x, prompt.region.x)
            app._on_event("final", {"text": "Streaming answer complete."})

        self.run_app(scenario, size=(80, 24))

    def test_light_theme_keeps_header_and_landing_usable(self) -> None:
        async def scenario(app, pilot):
            app.theme = "ember-light"
            app._last_size = (-1, -1)
            app._apply_layout()
            await pilot.pause()
            self.assertTrue(app.query_one("#landing-hero").display)
            self.assertGreater(app.query_one("#landing-hero").region.height, 0)
            styles = [Style.parse(str(span.style))
                      for span in app.query_one("#landing-hero").render().spans]
            colors = {color.triplet for style in styles
                      for color in (style.color, style.bgcolor) if color is not None}
            self.assertIn(Color.parse("#AD3218").triplet, colors)
            self.assertNotIn(Color.parse("#E9532C").triplet, colors)
            app._set_landing(False)
            app._add_user("A light-theme prompt")
            await pilot.pause()
            user = app.query_one(".user")
            self.assertEqual(user.query_one(".user-chevron").styles.color.hex, "#A44622")
            self.assertNotEqual(user.styles.background, app.screen.styles.background)

        self.run_app(scenario, size=(80, 24))


if __name__ == "__main__":
    unittest.main()
