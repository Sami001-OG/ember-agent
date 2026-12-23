"""TUI tests for segmented accepted answers and smooth live pacing."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

from my_agent.config import Config
from my_agent.llm import ChatResponse
from my_agent.tui import AgentApp
from my_agent.ui.streaming import LiveAnswer, PREVIEW_LIMIT
from tests.test_tui_integration import widget_text


class LiveAnswerTests(unittest.TestCase):
    def test_cumulative_segment_replaces_tail_without_duplicating(self) -> None:
        live = LiveAnswer()
        self.assertTrue(live.accept_segment("First ", smooth=False))
        self.assertTrue(live.append_tail("draft", smooth=False))
        self.assertEqual(live.preview(), "First draft")
        self.assertTrue(live.accept_segment("First draft continued", smooth=False))
        self.assertEqual(live.preview(), "First draft continued")
        self.assertEqual(live.tail, "")
        self.assertEqual(live.visible_text(), "First draft continued")
        self.assertFalse(live.animating)

    def test_rollback_keeps_accepted_prefix_and_preview_cap(self) -> None:
        live = LiveAnswer(limit=32)
        live.accept_segment("A" * 20, smooth=False)
        live.append_tail("B" * 40, smooth=False)
        self.assertEqual(live.preview(), "A" * 20 + "B" * 12)
        self.assertEqual(len(live.preview()), 32)
        self.assertTrue(live.rollback_tail())
        self.assertEqual(live.preview(), "A" * 20)
        self.assertEqual(live.visible_text(), "A" * 20)
        self.assertEqual(live.tail, "")

    def test_empty_segment_clears_stale_prefix(self) -> None:
        live = LiveAnswer()
        live.accept_segment("stale prefix", smooth=False)
        live.append_tail("tail", smooth=False)
        live.accept_segment("", smooth=False)
        self.assertEqual(live.accepted, "")
        self.assertEqual(live.tail, "")
        self.assertEqual(live.preview(), "")
        self.assertEqual(live.visible_text(), "")

    def test_tps_hint_applies_when_all_segment_text_already_streamed(self) -> None:
        live = LiveAnswer()
        live.append_tail("hello", now=1, smooth=True)
        before = live.rate
        live.accept_segment("hello", now=1.1, tps=120, smooth=True)
        self.assertGreater(live.rate, before)
        self.assertEqual(live.visible_text(), "hello")

    def test_preview_cap_keeps_first_16000_chars(self) -> None:
        live = LiveAnswer()
        text = "a" * (PREVIEW_LIMIT - 10) + "b" * 100
        live.accept_segment(text, smooth=False)
        preview = live.preview()
        self.assertEqual(len(preview), 16000)
        self.assertTrue(preview.startswith("a" * 100))
        self.assertTrue(preview.endswith("b" * 10))
        live.append_tail("c" * 1000, smooth=False)
        self.assertEqual(live.preview(), preview)

    def test_smooth_reveal_is_frame_paced_and_flushes_immediately(self) -> None:
        live = LiveAnswer()
        text = "x" * 600
        live.accept_segment(text, now=100.0, tps=100, smooth=True)
        self.assertTrue(live.animating)
        first = len(live.visible_text())
        self.assertGreater(first, 0)
        self.assertLess(first, len(text))

        self.assertTrue(live.advance(now=100.1, smooth=True))
        second = len(live.visible_text())
        self.assertGreater(second, first)
        self.assertLess(second, len(text))

        # Large time step catches up to the target but stays capped.
        live.advance(now=110.0, smooth=True)
        self.assertEqual(live.visible_text(), text)
        self.assertFalse(live.animating)
        self.assertFalse(live.flush())

        live.accept_segment("y" * 600, now=200.0, tps=100, smooth=True)
        self.assertTrue(live.animating)
        self.assertTrue(live.flush())
        self.assertEqual(live.visible_text(), "y" * 600)
        self.assertFalse(live.animating)

    def test_smooth_disabled_is_immediate_and_huge_burst_is_bounded(self) -> None:
        live = LiveAnswer()
        live.accept_segment("z" * 600, now=1.0, smooth=False)
        self.assertFalse(live.animating)
        self.assertEqual(len(live.visible_text()), 600)

        burst = LiveAnswer()
        burst.accept_segment("q" * 16000, now=1.0, smooth=True)
        self.assertTrue(burst.animating)
        self.assertLess(len(burst.visible_text()), 16000)
        # The burst rate is bounded so the full preview reveals within a
        # couple of seconds instead of crawling.
        burst.advance(now=3.0, smooth=True)
        self.assertEqual(len(burst.visible_text()), 16000)


class SegmentedTuiTests(unittest.TestCase):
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
            autonomy_mode="auto",
            auto_compact=False,
            toolsets={"core"},
            tracing=False,
            calibrate_effort=False,
        )
        values.update(overrides)
        return Config(**values)

    def run_app(self, scenario, *, config: Config | None = None,
                size: tuple[int, int] = (80, 24)) -> None:
        config = config or self.config(smooth_stream=False)

        async def wrapper() -> None:
            app = AgentApp(config)
            async with app.run_test(size=size) as pilot:
                await pilot.pause()
                await scenario(app, pilot)

        with mock.patch.dict(os.environ, {
                "EMBER_AUTH_FILE": str(self.root / "auth.json")}):
            asyncio.run(wrapper())

    def test_worker_joins_200_lines_across_a_retry_in_one_row(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            line = "Repeat this sentence exactly, including its punctuation and the final line break.\n"
            parts = iter((line * 100, line * 100))

            def ask(messages, tools, on_delta):
                piece = next(parts)
                continuing = messages[-2]["role"] == "assistant"
                if continuing:
                    on_delta("rejected draft")
                    on_delta.reset()
                on_delta(piece)
                return ChatResponse(piece, finish_reason="stop" if continuing else "length")

            app._begin_work("Writing")
            with mock.patch.object(app.agent.llm, "ask", side_effect=ask):
                await asyncio.to_thread(app._worker, "Repeat the sentence 200 times.")
            async with asyncio.timeout(10):
                while app.query(".stream") or not app.query("Markdown"):
                    await pilot.pause()
            self.assertEqual(app.agent.outcome, "complete")
            self.assertEqual(len(app.query(".answer-row")), 1)
            self.assertEqual(app.query_one("Markdown").source, line * 200)
            self.assertEqual(app.agent.session.ui_turns()[-1]["answer"], line * 200)
            self.assertIsNone(app._live_timer)

        self.run_app(scenario, config=self.config(smooth_stream=True, model_led=True))

    def test_answer_segment_keeps_one_stable_cumulative_row(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("answer_segment", {
                "text": "First part ", "tokens_per_second": 50})
            await pilot.pause()
            row = app._live_row
            self.assertIsNotNone(row)
            self.assertEqual(app._live.render().plain, "First part ▍")
            self.assertEqual(len(app.query(".answer-row")), 1)

            app._on_event("answer_segment", {
                "text": "First part second", "tokens_per_second": 50})
            await pilot.pause()
            self.assertIs(app._live_row, row)
            self.assertEqual(app._live.render().plain, "First part second▍")
            self.assertEqual(len(app.query(".answer-row")), 1)
            self.assertNotIn("First part First part", widget_text(app.query_one("#messages")))

        self.run_app(scenario)

    def test_only_answer_preview_provisional_deltas_are_visible(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("delta", {"text": "private draft", "provisional": True})
            await pilot.pause()
            self.assertIsNone(app._live)
            self.assertNotIn("private draft", widget_text(app.query_one("#messages")))

            app._on_event("delta", {
                "text": "visible preview", "provisional": True,
                "answer_preview": True})
            await pilot.pause()
            self.assertIsNotNone(app._live)
            self.assertEqual(app._live.render().plain, "visible preview▍")
            self.assertIn("visible preview", widget_text(app.query_one("#messages")))

            # Once an accepted prefix exists, an unmarked provisional delta is
            # still ignored rather than appended to the provisional tail.
            app._on_event("delta", {"text": "hidden tail", "provisional": True})
            await pilot.pause()
            self.assertEqual(app._live.render().plain, "visible preview▍")

        self.run_app(scenario)

    def test_stream_reset_rolls_back_only_provisional_tail(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("answer_segment", {"text": "Accepted "})
            app._on_event("delta", {"text": "provisional tail"})
            await pilot.pause()
            row = app._live_row
            self.assertEqual(app._live.render().plain,
                             "Accepted provisional tail▍")

            app._on_event("stream_reset", {})
            await pilot.pause()
            self.assertIs(app._live_row, row)
            self.assertEqual(len(app.query(".answer-row")), 1)
            self.assertEqual(app._live.render().plain, "Accepted ▍")
            self.assertEqual(app._live_stream.accepted, "Accepted ")
            self.assertEqual(app._live_stream.tail, "")

            app._on_event("answer_segment", {"text": ""})
            await pilot.pause()
            self.assertIsNone(app._live)
            self.assertIsNone(app._live_row)
            self.assertEqual(app._live_stream.accepted, "")
            self.assertFalse(app.query(".stream"))

        self.run_app(scenario)

    def test_preview_cap_and_final_clear_prefix(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("answer_segment", {"text": "A" * 16500})
            await pilot.pause()
            row = app._live_row
            app._on_event("delta", {"text": "Final answer."})
            await pilot.pause()
            self.assertIs(app._live_row, row)
            self.assertTrue(app._live.render().plain.endswith("Final answer.▍"))
            self.assertEqual(len(app._live.render().plain.removeprefix("…\n")[:-1]), 16000)
            full = "A" * 16500 + "Final answer."
            self.assertEqual(app._live_stream.target_text(), full)
            app._on_event("final", {"text": full})
            async with asyncio.timeout(5):
                while app.query(".stream"):
                    await pilot.pause()
            self.assertEqual(app._live_stream.accepted, "")
            self.assertEqual(app._live_stream.tail, "")
            self.assertEqual(app._live_text, "")
            self.assertEqual(app.query_one("Markdown").source, full)
            self.assertEqual(len(app.query(".answer-row")), 1)

        self.run_app(scenario)

    def test_turn_result_and_resume_clear_stale_prefix(self) -> None:
        async def scenario(app, pilot):
            app._set_landing(False)
            app._on_event("answer_segment", {"text": "Stale prefix"})
            await pilot.pause()
            self.assertIsNotNone(app._live)
            app._on_event("turn_result", {
                "outcome": "complete", "verification": "passed",
                "show_verdict": False})
            await pilot.pause()
            self.assertIsNone(app._live)
            self.assertEqual(app._live_stream.accepted, "")
            self.assertFalse(app.query(".stream"))

        self.run_app(scenario)

    def test_reduced_motion_and_smooth_disabled_reveal_immediately(self) -> None:
        from dataclasses import replace
        for index, overrides in enumerate((
                {"smooth_stream": False},
                {"smooth_stream": True, "reduced_motion": True})):
            with self.subTest(overrides=overrides):
                root = self.root / f"immediate-{index}"
                config = replace(
                    self.config(**overrides),
                    workdir=self.root,
                    session_dir=root / ".sessions",
                    memory_file=root / "memory.json",
                    goals_file=root / "goals.json",
                    permissions_file=root / "permissions.json",
                    custom_models_file=root / "custom.json",
                )

                async def scenario(app, pilot):
                    app._set_landing(False)
                    text = "immediate " * 80
                    app._on_event("answer_segment", {"text": text})
                    await pilot.pause()
                    self.assertEqual(app._live_stream.visible_text(), text)
                    self.assertFalse(app._live_stream.animating)

                self.run_app(scenario, config=config)

    def test_smooth_reveal_paces_frames_and_final_flushes(self) -> None:
        config = self.config(smooth_stream=True)
        async def scenario(app, pilot):
            app._set_landing(False)
            text = "smooth " * 100
            app._on_event("answer_segment", {
                "text": text, "tokens_per_second": 100})
            initial = len(app._live_stream.visible_text())
            self.assertGreater(initial, 0)
            self.assertLess(initial, len(text))
            async with asyncio.timeout(5):
                while len(app._live_stream.visible_text()) == initial:
                    await pilot.pause(0.03)
            later = len(app._live_stream.visible_text())
            self.assertGreater(later, initial)
            self.assertLess(later, len(text))

            # Final settles the complete answer without waiting for the timer.
            app._on_event("final", {"text": text})
            async with asyncio.timeout(5):
                while app.query(".stream"):
                    await pilot.pause()
            self.assertEqual(app._live_stream.accepted, "")
            self.assertFalse(app._live_stream.animating)
            markdown = app.query_one("Markdown")
            self.assertEqual(markdown.source, text)

        self.run_app(scenario, config=config)


if __name__ == "__main__":
    unittest.main()
