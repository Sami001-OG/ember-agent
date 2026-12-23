"""Performance guards for long Markdown settlement/replay and live preview."""

from __future__ import annotations

import asyncio
import io
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rich.console import Console

from my_agent.config import Config
from my_agent.session import Session
from my_agent.tui import AgentApp
from my_agent.ui import markdown_view
from my_agent.ui.markdown_view import (
    LIVE_MAX_VIEWPORT_CHARS,
    LazyMarkdown,
    split_markdown_chunks,
)


def mixed_markdown(n: int) -> str:
    parts = []
    index = 0
    size = 0
    while size < n:
        index += 1
        piece = (
            f"## Section {index}\n\n"
            f"Paragraph {index} discusses closures, caching, and Unicode 🌱 café. "
            "The quick brown fox jumps over the lazy dog. "
            "This sentence is intentionally repeated to model a realistic long answer.\n\n"
            f"- item {index}.1 with `inline_code_{index}`\n"
            f"- item {index}.2 with a [link](https://example.invalid/{index})\n\n"
            f"```python\nvalue_{index} = {index}\nprint(value_{index})\n```\n\n"
        )
        parts.append(piece)
        size += len(piece)
    return "".join(parts)[:n]


def prose(n: int) -> str:
    paragraph = (
        "A closure keeps its enclosing scope, so the inner function can read the "
        "variable. This paragraph is ordinary prose with punctuation, numbers "
        "12345, and Unicode café. "
    )
    return (paragraph * (n // len(paragraph) + 1))[:n]


def long_labelled_answer() -> str:
    parts = ["## START-VISIBLE-MARKER\n\nOpening paragraph text.\n\n"]
    for index in range(1, 61):
        marker = ""
        if index == 30:
            marker = "MIDDLE-VISIBLE-MARKER "
        if index == 60:
            marker = "END-VISIBLE-MARKER "
        parts.append(
            f"## Section {index}\n\n{marker}Paragraph {index} explains "
            "closures, caching, Unicode café, and a long realistic answer. "
            "The quick brown fox jumps over the lazy dog.\n\n"
            f"- item {index}.1 with `inline_code_{index}`\n"
            f"- item {index}.2 with a [link](https://example.invalid/{index})\n\n"
            f"```python\nvalue_{index} = {index}\nprint(value_{index})\n```\n\n")
    return "".join(parts)


def leaf_text(widget) -> str:
    """Plain rendered text of currently materialized child widgets."""
    pieces: list[str] = []
    for child in widget.children:
        render = getattr(child, "render", None)
        if callable(render):
            try:
                value = render()
            except Exception:  # noqa: BLE001
                value = None
            plain = getattr(value, "plain", None)
            if isinstance(plain, str) and plain:
                pieces.append(plain)
        pieces.append(leaf_text(child))
    return "\n".join(piece for piece in pieces if piece)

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


class LongMarkdownPerformanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self, **overrides) -> Config:
        values = dict(
            workdir=self.root,
            session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            custom_models_file=self.root / "custom_models.json",
            keymap_file=self.root / "keymap.json",
            log_file=str(self.root / "logs" / "ember.log"),
            autonomy_mode="auto",
            auto_compact=False,
            toolsets={"core"},
            tracing=False,
            calibrate_effort=False,
            smooth_stream=False,
        )
        values.update(overrides)
        return Config(**values)

    def run_app(self, scenario, *, config: Config | None = None,
                size: tuple[int, int] = (40, 20)) -> None:
        config = config or self.config()

        async def wrapper() -> None:
            app = AgentApp(config)
            async with app.run_test(size=size) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        with mock.patch.dict(os.environ, {
                "EMBER_AUTH_FILE": str(self.root / "auth.json")}):
            asyncio.run(wrapper())

    async def wait_for_source(self, app, pilot, text: str,
                              timeout: float = 30.0) -> LazyMarkdown:
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            markdowns = app.query("Markdown")
            if markdowns:
                markdown = markdowns[-1]
                if (isinstance(markdown, LazyMarkdown)
                        and markdown.source == text and markdown.display):
                    return markdown
            await pilot.pause(0.01)
        self.fail("long Markdown answer did not settle")

    async def wait_materialized(self, markdown: LazyMarkdown, index: int,
                                pilot, timeout: float = 15.0) -> None:
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            if markdown._chunks[index].materialized:
                return
            await pilot.pause(0.01)
        self.fail(f"Markdown chunk {index} did not materialize")

    async def wait_visible_chunks(self, app, markdown: LazyMarkdown, pilot,
                                  timeout: float = 15.0) -> list[int]:
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            view = app._view()
            top = view.region.y
            bottom = view.region.y + view.region.height
            visible = [
                index for index, chunk in enumerate(markdown._chunks)
                if chunk.container.region.bottom > top
                and chunk.container.region.y < bottom
            ]
            if visible and all(markdown._chunks[i].materialized
                               for i in visible):
                return visible
            await pilot.pause(0.01)
        self.fail("visible Markdown chunks did not materialize")

    async def wait_screen(self, app, pilot, needle: str,
                          timeout: float = 15.0) -> str:
        deadline = asyncio.get_running_loop().time() + timeout
        text = ""
        while asyncio.get_running_loop().time() < deadline:
            text = screen_text(app)
            if needle in text:
                return text
            await pilot.pause(0.01)
        self.fail(f"{needle!r} not visible on terminal; got {text!r}")

    def test_split_chunks_are_bounded(self) -> None:
        text = mixed_markdown(20_000)
        chunks = split_markdown_chunks(text)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk for chunk in chunks))
        self.assertTrue(all(len(chunk) <= 1_600 for chunk in chunks))

    def test_oversized_list_split_keeps_leading_prose(self) -> None:
        lines = ["Leading prose must survive the split.\n"]
        lines.extend(f"- item {index} with some detail\n" for index in range(30))
        pieces = markdown_view._split_span(lines, 120)
        self.assertGreater(len(pieces), 1)
        self.assertIn("Leading prose must survive the split.",
                      "".join(pieces))
        self.assertIn("item 29", "".join(pieces))

    def test_long_answer_virtualizes_and_scrolls_to_all_content(self) -> None:
        text = ("## START-MARKER\n\n" + mixed_markdown(20_000)
                + "\n\nEND-MARKER\n")

        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_answer(text)
            markdown = await self.wait_for_source(app, pilot, text)
            self.assertGreater(len(markdown._chunks), 1)
            await self.wait_materialized(markdown, len(markdown._chunks) - 1,
                                         pilot)
            # Only the viewport chunks + their immediate neighbours stay
            # materialized; the widget tree remains bounded.
            self.assertLess(len(markdown.query("*")), 200)
            self.assertEqual(markdown.source, text)
            self.assertEqual(app._history[-2], text)
            self.assertIn("END-MARKER", leaf_text(markdown))

            view = app._view()
            view.scroll_home(animate=False)
            await self.wait_materialized(markdown, 0, pilot)
            deadline = asyncio.get_running_loop().time() + 15
            while asyncio.get_running_loop().time() < deadline:
                if not markdown._chunks[-1].materialized:
                    break
                await pilot.pause(0.01)
            self.assertIn("START-MARKER", leaf_text(markdown))
            self.assertLess(len(markdown.query("*")), 200)

            view.scroll_end(animate=False, immediate=True)
            await self.wait_materialized(markdown, len(markdown._chunks) - 1,
                                         pilot)
            self.assertIn("END-MARKER", leaf_text(markdown))
            self.assertEqual(markdown.source, text)

        self.run_app(scenario, size=(32, 18))

    def test_100k_replay_settles_with_bounded_widgets(self) -> None:
        text = mixed_markdown(100_000)

        async def scenario(app, pilot):
            app._set_landing(False)
            session = Session.new(app.config.session_dir, title="long")
            session.append({"role": "user", "content": "Write a long answer."})
            session.append({"role": "assistant", "content": text,
                            "ui_turn": "turn-1"})
            session.record_ui_turn({
                "id": "turn-1", "answer": text, "outcome": "complete",
                "verification": "unverified", "show_verdict": False,
            })
            session.finish([])
            app._resume_session(session.id)
            markdown = await self.wait_for_source(app, pilot, text)
            await self.wait_materialized(markdown, len(markdown._chunks) - 1,
                                         pilot)
            self.assertEqual(markdown.source, text)
            self.assertLess(len(markdown.query("*")), 250)
            self.assertLess(len(markdown._chunks), 100)

        self.run_app(scenario, size=(40, 20))

    def test_live_preview_layout_is_bounded_but_final_text_is_exact(self) -> None:
        text = prose(20_000)

        async def scenario(app, pilot):
            app._set_landing(False)
            for start in range(0, len(text), 250):
                app._on_event("delta", {
                    "text": text[start:start + 250],
                    "provisional": True,
                    "answer_preview": True,
                })
            await pilot.pause()
            preview = app._live
            self.assertIsNotNone(preview)
            # Compatibility .render().plain still exposes the old 16k window,
            # while the actual laid-out tail stays small.
            rendered = preview.render().plain
            self.assertTrue(rendered.startswith("…\n"))
            self.assertEqual(len(rendered), 16_003)
            self.assertLessEqual(
                len(preview._display_plain),
                LIVE_MAX_VIEWPORT_CHARS + 8,
            )
            self.assertTrue(preview._display_plain)
            self.assertIn(text[-200:], preview._full_plain)

            app._on_event("final", {"text": text})
            deadline = asyncio.get_running_loop().time() + 15
            while asyncio.get_running_loop().time() < deadline:
                if not app.query(".stream") and app.query("Markdown"):
                    markdown = app.query("Markdown")[-1]
                    if markdown.source == text:
                        break
                await pilot.pause(0.01)
            markdown = app.query("Markdown")[-1]
            self.assertEqual(markdown.source, text)
            self.assertIsNone(app._live)
            self.assertIsNone(app._live_timer)
            self.assertTrue(any(item == text for item in app._history))

        self.run_app(scenario, size=(32, 18))


    def test_actual_terminal_contents_scroll_middle_end_and_resize(self) -> None:
        text = long_labelled_answer()

        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_answer(text)
            markdown = await self.wait_for_source(app, pilot, text)
            view = app._view()

            view.scroll_home(animate=False)
            await self.wait_visible_chunks(app, markdown, pilot)
            rendered_top = await self.wait_screen(
                app, pilot, "START-VISIBLE-MARKER")
            self.assertIn("Section 1", rendered_top)

            view.scroll_to(y=view.max_scroll_y / 2, animate=False, immediate=True)
            await self.wait_visible_chunks(app, markdown, pilot)
            deadline = asyncio.get_running_loop().time() + 15
            rendered_mid = ""
            while asyncio.get_running_loop().time() < deadline:
                rendered_mid = screen_text(app)
                numbers = [int(value) for value in re.findall(
                    r"Section (\d+)", rendered_mid)]
                if ("Paragraph" in rendered_mid
                        and any(20 <= number <= 40 for number in numbers)):
                    break
                await pilot.pause(0.01)
            self.assertIn("Paragraph", rendered_mid)
            numbers = [int(value) for value in re.findall(
                r"Section (\d+)", rendered_mid)]
            self.assertTrue(any(20 <= number <= 40 for number in numbers),
                            rendered_mid)

            view.scroll_end(animate=False, immediate=True)
            await self.wait_visible_chunks(app, markdown, pilot)
            rendered_end = await self.wait_screen(
                app, pilot, "END-VISIBLE-MARKER")
            self.assertIn("Paragraph 60", rendered_end)

            await pilot.resize_terminal(80, 48)
            await pilot.pause(0.1)
            view.scroll_end(animate=False, immediate=True)
            await self.wait_visible_chunks(app, markdown, pilot)
            rendered_resized = await self.wait_screen(
                app, pilot, "END-VISIBLE-MARKER")
            self.assertIn("Paragraph 60", rendered_resized)
            self.assertGreater(markdown._chunk_width, 40)
            self.assertEqual(markdown.source, text)

        self.run_app(scenario, size=(40, 20))

    def test_scroll_layout_refresh_materializes_middle_chunks(self) -> None:
        text = long_labelled_answer()

        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_answer(text)
            markdown = await self.wait_for_source(app, pilot, text)
            view = app._view()

            view.scroll_home(animate=False)
            await self.wait_visible_chunks(app, markdown, pilot)
            await self.wait_screen(app, pilot, "START-VISIBLE-MARKER")

            # The scroll callback can run before the viewport layout applies
            # the new scroll offset, so its first pass may inspect stale chunk
            # regions. A later layout refresh must still materialize the
            # visible chunks without another scroll or resize event.
            deadline = asyncio.get_running_loop().time() + 15
            while asyncio.get_running_loop().time() < deadline:
                await pilot.pause()
                if (markdown._sync_task is None
                        and not markdown._sync_scheduled
                        and not any(chunk.busy
                                    for chunk in markdown._chunks)):
                    break
            with mock.patch.object(AgentApp, "_sync_virtual_markdown",
                                   lambda _self: None):
                view.scroll_to(y=view.max_scroll_y / 2, animate=False,
                               immediate=True)
                deadline = asyncio.get_running_loop().time() + 15
                rendered = ""
                while asyncio.get_running_loop().time() < deadline:
                    rendered = screen_text(app)
                    numbers = [int(value) for value in re.findall(
                        r"Section (\d+)", rendered)]
                    if ("Paragraph" in rendered
                            and any(20 <= number <= 40
                                    for number in numbers)):
                        break
                    await pilot.pause(0.01)
            self.assertIn("Paragraph", rendered)
            numbers = [int(value) for value in re.findall(
                r"Section (\d+)", rendered)]
            self.assertTrue(any(20 <= number <= 40 for number in numbers),
                            rendered)
            self.assertEqual(markdown.source, text)

        self.run_app(scenario, size=(40, 20))

    def test_tall_viewport_materializes_all_visible_chunks_and_offscreen_none(self) -> None:
        first_text = ("## FIRST-OFFSCREEN-START\n\n"
                      + prose(12_000) + "\n\nFIRST-OFFSCREEN-END\n")
        second_text = ("## SECOND-VISIBLE-START\n\n"
                       + prose(12_000) + "\n\nSECOND-VISIBLE-END\n")

        async def scenario(app, pilot):
            app._set_landing(False)
            app._add_answer(first_text)
            await pilot.pause(0.1)
            app._add_answer(second_text)
            markdowns = []
            deadline = asyncio.get_running_loop().time() + 20
            while asyncio.get_running_loop().time() < deadline:
                markdowns = list(app.query(LazyMarkdown))
                if (len(markdowns) == 2
                        and markdowns[0].source == first_text
                        and markdowns[1].source == second_text):
                    break
                await pilot.pause(0.01)
            self.assertEqual(len(markdowns), 2)
            first, second = markdowns
            view = app._view()
            await pilot.pause(0.1)
            view.scroll_end(animate=False, immediate=True)
            await pilot.pause(0.05)
            visible = await self.wait_visible_chunks(app, second, pilot)
            for index in visible:
                self.assertTrue(second._chunks[index].materialized)
            view.scroll_end(animate=False, immediate=True)
            rendered = await self.wait_screen(
                app, pilot, "SECOND-VISIBLE-END")
            self.assertNotIn("FIRST-OFFSCREEN-START", rendered)
            # Off-screen older answer must not keep materialized chunks.
            deadline = asyncio.get_running_loop().time() + 15
            while asyncio.get_running_loop().time() < deadline:
                if not any(chunk.materialized or chunk.started
                           for chunk in first._chunks):
                    break
                await pilot.pause(0.01)
            self.assertFalse(any(chunk.materialized or chunk.started
                                 for chunk in first._chunks))

            # Tall terminal: every chunk overlapping the viewport renders,
            # even when more than the old hard cap of four are visible.
            await pilot.resize_terminal(120, 100)
            await pilot.pause(0.1)
            view.scroll_to(y=max(0, view.max_scroll_y - second.region.height / 2),
                           animate=False, immediate=True)
            visible = await self.wait_visible_chunks(app, second, pilot)
            top = view.region.y
            bottom = view.region.y + view.region.height
            overlapping = [
                index for index, chunk in enumerate(second._chunks)
                if chunk.container.region.bottom > top
                and chunk.container.region.y < bottom
            ]
            self.assertGreater(len(overlapping), 4)
            for index in overlapping:
                self.assertTrue(second._chunks[index].materialized)
            rendered = screen_text(app)
            self.assertIn("paragraph", rendered.lower())
            self.assertIn("ordinary prose", rendered)
            self.assertLessEqual(len(visible), len(overlapping) + 1)

        self.run_app(scenario, size=(40, 20))

    def test_parser_failure_chunk_uses_plain_fallback_without_retry_spin(self) -> None:
        text = ("## FAIL-FALLBACK-START\n\n" + mixed_markdown(6_000)
                + "\n\nFAIL-FALLBACK-END\n")

        async def scenario(app, pilot):
            app._set_landing(False)
            calls = {"count": 0}

            def fail_parse(*_args, **_kwargs):
                calls["count"] += 1
                raise RuntimeError("injected markdown parser failure")

            with mock.patch.object(markdown_view, "_parse_source",
                                   side_effect=fail_parse):
                app._add_answer(text)
                markdown = await self.wait_for_source(app, pilot, text)
                rendered = await self.wait_screen(
                    app, pilot, "FAIL-FALLBACK-END")
                self.assertIn("FAIL-FALLBACK-END", rendered)
                self.assertEqual(markdown.source, text)
                self.assertTrue(any(chunk.failed and chunk.materialized
                                    for chunk in markdown._chunks))
                await pilot.pause(0.2)
                settled_calls = calls["count"]
                await pilot.pause(0.3)
                self.assertEqual(calls["count"], settled_calls)
                self.assertFalse(any(chunk.busy or chunk.started
                                     for chunk in markdown._chunks))

        self.run_app(scenario, size=(40, 20))

    def test_update_failure_uses_bounded_plain_fallback(self) -> None:
        text = ("## UPDATE-FAILURE-START-MARKER\n\n"
                + mixed_markdown(8_000)
                + "\n\nUPDATE-FAILURE-END-MARKER\n")

        async def scenario(app, pilot):
            app._set_landing(False)
            calls = {"count": 0}

            def fail_split(*_args, **_kwargs):
                calls["count"] += 1
                raise RuntimeError("injected chunk split failure")

            with mock.patch.object(markdown_view, "split_markdown_chunks",
                                   side_effect=fail_split):
                app._add_answer(text)
                markdown = await self.wait_for_source(app, pilot, text)
                rendered = await self.wait_screen(
                    app, pilot, "UPDATE-FAILURE-END-MARKER")
                self.assertIn("UPDATE-FAILURE-END-MARKER", rendered)
                self.assertEqual(markdown.source, text)
                self.assertFalse(markdown._virtual_mode)
                self.assertEqual(len(markdown.children), 1)
                fallback = markdown.children[0]
                fallback_text = getattr(fallback, "content", "")
                fallback_text = getattr(fallback_text, "plain",
                                        str(fallback_text))
                self.assertIn("UPDATE-FAILURE-START-MARKER", fallback_text)
                self.assertLessEqual(len(fallback_text), 1_300)
                await pilot.pause(0.2)
                self.assertEqual(calls["count"], 1)
                self.assertFalse(any(chunk.busy for chunk in markdown._chunks))

        self.run_app(scenario, size=(40, 20))

    def test_live_preview_actual_terminal_shows_tail_not_compatibility_plain(self) -> None:
        middle_marker = "MIDDLE-ONLY-IN-COMPATIBILITY-PLAIN"
        newest_marker = "NEWEST-VISIBLE-LIVE-MARKER"
        text = ("OLD-START " + prose(12_000) + " " + middle_marker + " "
                + prose(8_000) + " " + newest_marker)

        async def scenario(app, pilot):
            app._set_landing(False)
            for start in range(0, len(text), 250):
                app._on_event("delta", {
                    "text": text[start:start + 250],
                    "provisional": True,
                    "answer_preview": True,
                })
            await pilot.pause()
            preview = app._live
            self.assertIsNotNone(preview)
            compatibility = preview.render().plain
            self.assertIn(middle_marker, compatibility)
            self.assertIn(middle_marker, preview._full_plain)
            self.assertLessEqual(len(preview._display_plain),
                                 LIVE_MAX_VIEWPORT_CHARS + 8)
            rendered = await self.wait_screen(app, pilot, newest_marker)
            self.assertIn(newest_marker, rendered)
            # The actual terminal renders the bounded newest tail, not the
            # 16k compatibility `.render().plain` string.
            self.assertNotIn(middle_marker, rendered)

        self.run_app(scenario, size=(40, 20))



if __name__ == "__main__":
    unittest.main()
