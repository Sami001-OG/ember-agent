from __future__ import annotations

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from my_agent.config import Config
from my_agent.graph import Agent, is_social_message
from my_agent.intent import is_self_contained
from tests.test_deterministic import ScriptedLLM, call, response


class SocialIntentTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def agent_with(self, responses) -> tuple[Agent, ScriptedLLM]:
        root = self.root
        config = Config(workdir=root, session_dir=root / "sessions",
                        memory_file=root / "memory.json",
                        goals_file=root / "goals.json",
                        permissions_file=root / "permissions.json",
                        mcp_config=root / "mcp.json",
                        custom_models_file=root / "custom.json",
                        autonomy_mode="auto", auto_verify=True,
                        checkpoints=True, tracing=False, auto_compact=False,
                        calibrate_effort=False, adaptive_planning=False,
                        behaviour_probes=False, preload_workspace_map=True)
        agent = Agent(config)
        self.addCleanup(agent.close)
        agent.llm.close()
        llm = ScriptedLLM(responses)
        agent.llm = agent.context.llm = llm
        return agent, llm

    def test_short_greetings_are_social_but_tasks_are_not(self):
        for text in ("hiiiii", "hello there", "thanks!", "good morning", "what's up"):
            self.assertTrue(is_social_message(text), text)
        for text in ("hi can you fix tests", "fix the parser", "why is the test failing?",
                     "hello world code", "review the project"):
            self.assertFalse(is_social_message(text), text)

    def test_social_turn_sends_no_tools_and_skips_project_discovery(self):
        agent, llm = self.agent_with([response("Hi! How can I help?")])
        self.assertEqual(agent.run("hiiiii"), "Hi! How can I help?")
        self.assertEqual(llm.tool_schemas, [[]])
        self.assertIn("brief social message", llm.calls[0][0]["content"])

    def test_intent_distinguishes_education_from_inspection_and_actions(self):
        for prompt in (
            "Explain how quicksort works.",
            "Could you explain the differences between a list and a tuple?",
            "How do I run tests with pytest?",
            "How does a git commit work?",
            "What does this code do?\n```python\nprint('@log.txt')\n```",
            "Can you review this code?\n```python\nx = 1 / 0\n```",
            "Fix this snippet.\n```python\nx = 1 / 0\n```",
            "Thanks, that helped!",
            "I had a rough day.",
            "Write a haiku about compilers.",
            "Write a function that reverses a string.",
            "Can you show me an example of a closure?",
            "Tell me something interesting.",
        ):
            with self.subTest(prompt=prompt):
                self.assertTrue(is_self_contained(prompt))
        for prompt in (
            "Could you run the server?",
            "Why are the tests failing?",
            "Explain the existing implementation.",
            "Explain @parser.txt",
            "Explain what a list is, then run the tests.",
            "What is the latest Python release?",
            "What time is it?",
            "Explain that.",
            "Write a function to fix the parser.",
            "Write a script in my project to clean the logs.",
            "Tell me about the failing test.",
            "Explain our architecture.",
            "Describe the SPEC requirements.",
            "Review our tests.",
            "Review this code and update parser.py.\n```python\nx = 1\n```",
        ):
            with self.subTest(prompt=prompt):
                self.assertFalse(is_self_contained(prompt))

    def test_educational_turn_bypasses_workspace_context_and_checkpoints(self):
        (self.root / "AGENTS.md").write_text("Workspace-only instructions", encoding="utf-8")
        agent, llm = self.agent_with([response("A hash map pairs keys with values.")])
        with ExitStack() as stack:
            for name in ("expand_references", "parse_requirements", "detect_verify_command"):
                stack.enter_context(patch(f"my_agent.graph.{name}", side_effect=AssertionError(name)))
            for owner, name in (
                (agent, "_workspace_map"), (agent, "_system_prompt"),
                (agent, "_tool_schemas"), (agent.checkpoints, "capture_workspace"),
            ):
                stack.enter_context(patch.object(owner, name, side_effect=AssertionError(name)))
            self.assertEqual(agent.run("Explain hash maps."), "A hash map pairs keys with values.")
            app_stats = agent.context_stats(inspect_workspace=False)
        self.assertEqual(llm.tool_schemas, [[]])
        self.assertEqual(agent.step_snapshots, [])
        self.assertEqual(app_stats["source"], "provider")
        self.assertNotIn("Workspace-only", llm.calls[0][0]["content"])

    def test_chat_route_has_no_verification_verdict_or_milestones(self):
        agent, _llm = self.agent_with([response("A closure captures its scope.")])
        events = []
        answer = agent.run(
            "Explain closures.", emit=lambda kind, data: events.append((kind, data)))
        self.assertEqual(answer, "A closure captures its scope.")
        result = next(data for kind, data in events if kind == "turn_result")
        self.assertFalse(result["show_verdict"])
        self.assertNotIn("milestone", [kind for kind, _data in events])
        self.assertFalse(agent.session.ui_turns()[0]["show_verdict"])

    def test_workspace_turn_keeps_settled_verdict_visibility(self):
        agent, _llm = self.agent_with([response("I need the failing output.")])
        events = []
        agent.run("fix the parser",
                  emit=lambda kind, data: events.append((kind, data)))
        result = next(data for kind, data in events if kind == "turn_result")
        self.assertTrue(result["show_verdict"])

    def test_unsolicited_tool_calls_on_chat_route_never_execute(self):
        agent, llm = self.agent_with([
            response(calls=[call("write_file", path="would-edit.txt", content="unexpected")]),
            response("A queue is first in, first out."),
        ])
        events = []
        answer = agent.run("Explain queues.", emit=lambda kind, data: events.append(kind))
        self.assertEqual(answer, "A queue is first in, first out.")
        self.assertEqual(llm.tool_schemas, [[], []])
        self.assertNotIn("tool_start", events)
        self.assertIn("stream_reset", events)
        self.assertFalse((self.root / "would-edit.txt").exists())
        self.assertFalse(any("tool_calls" in row for row in agent.session.messages))

    def test_explicit_workspace_requests_and_steering_keep_tools(self):
        (self.root / "project.txt").write_text("Project content", encoding="utf-8")
        agent, llm = self.agent_with([
            response("An initial explanation."),
            response(calls=[call("read_file", path="project.txt")]),
            response("Project content."),
        ])
        notes = iter([[], ["Read @project.txt instead."]])
        answer = agent.run("Explain data structures.", steer=lambda: next(notes, []))
        self.assertEqual(answer, "Project content.")
        self.assertEqual(llm.tool_schemas[0], [])
        self.assertTrue(all(llm.tool_schemas[1:]))
        self.assertIn("Workspace:", llm.calls[1][0]["content"])
        self.assertTrue(any("Attached Context" in row.get("content", "") for row in llm.calls[1]))
