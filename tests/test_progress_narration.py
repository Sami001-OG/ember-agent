"""The model decides when to share a short progress note with the user."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from my_agent.config import Config
from my_agent.graph import Agent, SYSTEM_PROMPT, _progress_note
from my_agent.llm import ChatResponse, ToolCall


class FakeLLM:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.responses = list(responses)

    def ask(self, messages, tools=None, on_delta=None) -> ChatResponse:
        response = self.responses.pop(0)
        if on_delta and response.content:
            on_delta(response.content)
        return response

    def close(self) -> None:
        pass


class ProgressNarrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self) -> Config:
        return Config(
            workdir=self.root,
            session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            goals_file=self.root / "goals.json",
            permissions_file=self.root / "permissions.json",
            custom_models_file=self.root / "custom_models.json",
            mcp_config=self.root / "mcp.json",
            autonomy_mode="auto",
            auto_verify=False,
            auto_compact=False,
            checkpoints=False,
            tracing=False,
            calibrate_effort=False,
            background_tasks=False,
        )

    def test_prompt_allows_model_chosen_progress_notes(self) -> None:
        prompt = " ".join(SYSTEM_PROMPT.split())
        self.assertNotIn("Keep intermediate tool calls free of prose", prompt)
        self.assertIn("what you learned and what you will do next", prompt)
        self.assertIn("Skip narration for routine reads and obvious steps", prompt)

    def test_progress_note_is_first_line_without_markup(self) -> None:
        note = _progress_note(
            "**Next:** I'll inspect `pyproject.toml`.\n\n"
            "This second paragraph should not become a second note.")
        self.assertEqual(note, "Next: I'll inspect pyproject.toml.")

    def test_model_progress_note_is_emitted_separately_from_thoughts(self) -> None:
        (self.root / "x.py").write_text("x = 1\n", encoding="utf-8")
        agent = Agent(self.config())
        agent.llm = FakeLLM([
            ChatResponse(
                content="I found the project layout. Next I'll read x.py.",
                tool_calls=[ToolCall(
                    "c1", "read_file", json.dumps({"path": "x.py"}))],
                reasoning="The user wants me to understand x.py.",
                usage={"prompt_tokens": 10, "completion_tokens": 5},
                finish_reason="tool_calls",
            ),
            ChatResponse(
                content="Done.",
                usage={"prompt_tokens": 10, "completion_tokens": 5},
            ),
        ])
        events: list[tuple[str, dict]] = []
        final = agent.run("Read x.py", emit=lambda kind, data: events.append(
            (kind, data)))

        self.assertEqual(final, "Done.")
        progress = [data["text"] for kind, data in events if kind == "progress"]
        thoughts = [data["text"] for kind, data in events if kind == "thought"]
        self.assertEqual(
            progress,
            ["I found the project layout. Next I'll read x.py."])
        self.assertEqual(
            thoughts, ["The user wants me to understand x.py."])
        self.assertNotIn("I found the project layout", thoughts[0])
        kinds = [kind for kind, _data in events]
        self.assertLess(kinds.index("progress"), kinds.index("thought"))

    def test_no_progress_note_when_model_does_not_choose_one(self) -> None:
        (self.root / "x.py").write_text("x = 1\n", encoding="utf-8")
        agent = Agent(self.config())
        agent.llm = FakeLLM([
            ChatResponse(
                content="",
                tool_calls=[ToolCall(
                    "c1", "read_file", json.dumps({"path": "x.py"}))],
                reasoning="I will read the file.",
                usage={"prompt_tokens": 10, "completion_tokens": 5},
                finish_reason="tool_calls",
            ),
            ChatResponse(
                content="Done.",
                usage={"prompt_tokens": 10, "completion_tokens": 5},
            ),
        ])
        kinds: list[str] = []
        agent.run("Read x.py", emit=lambda kind, _data: kinds.append(kind))
        self.assertNotIn("progress", kinds)
        self.assertIn("thought", kinds)

    def test_model_led_turn_previews_silent_phase_changes_without_repeating_reads(self) -> None:
        cfg = self.config()
        cfg.model_led = True
        (self.root / "assets.txt").write_text("sprites", encoding="utf-8")
        agent = Agent(cfg)
        agent.llm.close()
        self.addCleanup(agent.close)
        agent.llm = FakeLLM([
            ChatResponse(content="", reasoning="Internal reasoning not for the user.",
                         tool_calls=[ToolCall("read1", "read_file", '{"path":"assets.txt"}')]),
            ChatResponse(content="", tool_calls=[
                ToolCall("read2", "list_directory", '{"path":"."}')]),
            ChatResponse(content="I’ll put the game and its controls in one HTML file.",
                         tool_calls=[ToolCall("edit", "write_file", json.dumps(
                             {"path": "game.html", "content": "<p>Game</p>"}))]),
            ChatResponse(content="", tool_calls=[
                ToolCall("read3", "read_file", '{"path":"game.html"}')]),
            ChatResponse(content="I created the game file."),
        ])
        events = []
        agent.run("Build a 2D game", emit=lambda kind, data: events.append((kind, data)))

        notes = [data["text"] for kind, data in events if kind == "action_preview"]
        self.assertEqual(notes, ["Next: Read assets.txt", "Next: Read game.html"])
        self.assertIn(("progress", {"text": "I’ll put the game and its controls in one HTML file."}),
                      events)
        for preview, tool_id in zip(notes, ("read1", "read3")):
            before = events.index(("action_preview", {"text": preview}))
            self.assertEqual(events[before + 1][0], "tool_start")
            self.assertEqual(events[before + 1][1]["id"], tool_id)
        receipt = agent.session.ui_turns()[-1]
        self.assertEqual([row["before"] for row in receipt["milestones"] if "before" in row],
                         ["read1", "read3"])

    def test_wallpaper_completion_claims_stay_provisional_when_checks_are_blocked(self):
        (self.root / "requirements.txt").write_text("typer>=0.9\n", encoding="utf-8")
        cfg = self.config()
        cfg.auto_verify = True
        cfg.verify_command = "pytest -q"
        agent = Agent(cfg)
        agent.llm.close()
        agent.llm = FakeLLM([
            ChatResponse(content="The task is complete. Let me verify it.",
                         tool_calls=[ToolCall("write-1", "write_file", json.dumps(
                             {"path": "wallpaper.svg", "content": "<svg/>"}))]),
            ChatResponse(content="The task is complete and verified."),
            ChatResponse(content="The task is complete and verified again."),
        ])
        events = []
        with patch("my_agent.verify.run_foreground", return_value={
            "exit_code": 2,
            "stdout": ("ERROR collecting tests/test_cli.py\n"
                       "E ModuleNotFoundError: No module named 'typer'\n"
                       "Interrupted: 1 error during collection\n"),
            "stderr": "",
        }):
            answer = agent.run("Make an interactive wallpaper",
                               emit=lambda kind, data: events.append((kind, data)))
        from my_agent.session import Session

        self.assertEqual(agent.outcome, "blocked")
        self.assertEqual(agent.last_verification, "blocked")
        self.assertIn("VERIFICATION BLOCKED", answer)
        self.assertTrue(all(p.get("provisional") for k, p in events if k == "delta"))
        self.assertFalse(any(k == "progress" for k, _ in events))
        self.assertEqual([p["ok"] for k, p in events if k == "final"], [False])
        self.assertEqual(events[-1][0], "turn_result")
        self.assertEqual(events[-1][1]["verification"], "blocked")
        session = Session.load(cfg.session_dir, agent.session.id)
        receipt = session.ui_turns()[-1]
        self.assertEqual(receipt["id"], session.messages[0]["ui_turn"])
        self.assertEqual(receipt["outcome"], "blocked")
        notes = [n["text"] for n in receipt["milestones"]]
        self.assertIn("Updated wallpaper.svg.", notes)
        self.assertIn("Running project checks.", notes)
        self.assertEqual(sum("Verification blocked" in text for text in notes), 1)


if __name__ == "__main__":
    unittest.main()
