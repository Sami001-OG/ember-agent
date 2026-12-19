"""Agent tool-allowlist enforcement in the central policy gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from my_agent.config import Config
from my_agent.policy import PolicyGate
from my_agent.tools.registry import Tool, ToolContext


def tool(name: str, *, risk: str = "low", read_only: bool = True) -> Tool:
    return Tool(name=name, description="", parameters={},
                handler=lambda *a, **k: "ok", risk=risk,
                read_only=read_only)


class AgentToolPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def config(self, **kwargs) -> Config:
        values = dict(
            workdir=self.root,
            session_dir=self.root / ".sessions",
            memory_file=self.root / "memory.json",
            permissions_file=self.root / "permissions.json",
            context_dump_dir=self.root / ".dumps",
            autonomy_mode="auto",
            danger_patterns=False,
            structural_shell=False,
        )
        values.update(kwargs)
        return Config(**values)

    def check(self, gate: PolicyGate, target: Tool, args: dict | None = None,
              ask=None):
        ctx = ToolContext(config=gate.config, ask_user=ask)
        return gate.check(target, args or {}, ctx)

    def test_disallowed_direct_tool_is_denied_in_auto_mode(self) -> None:
        cfg = self.config(allowed_tools={"read_file"})
        gate = PolicyGate(cfg)
        decision = self.check(gate, tool("write_file", risk="medium", read_only=False),
                              {"path": "x.py", "content": "x"})
        self.assertFalse(decision.allowed)
        self.assertIn("not allowed", decision.reason)
        self.assertIn("write_file", decision.reason)

    def test_disallowed_tool_never_prompts_in_classic_modes(self) -> None:
        for mode in ("hybrid", "approval"):
            with self.subTest(mode=mode):
                cfg = self.config(allowed_tools={"read_file"}, autonomy_mode=mode)
                gate = PolicyGate(cfg)
                asked: list[str] = []
                decision = self.check(
                    gate, tool("write_file", risk="medium", read_only=False),
                    {"path": "x.py", "content": "x"},
                    ask=lambda question, options=None: asked.append(question) or "a")
                self.assertFalse(decision.allowed)
                self.assertEqual(asked, [])

    def test_skip_permissions_cannot_bypass_tool_allowlist(self) -> None:
        cfg = self.config(allowed_tools={"read_file"},
                          dangerously_skip_permissions=True)
        gate = PolicyGate(cfg)
        denied = self.check(gate, tool("write_file", risk="medium", read_only=False),
                            {"path": "x.py", "content": "x"})
        self.assertFalse(denied.allowed)
        self.assertNotIn("skipped", denied.reason)
        allowed = self.check(gate, tool("read_file"), {"path": "x.py"})
        self.assertTrue(allowed.allowed)
        self.assertIn("skipped", allowed.reason)

    def test_auto_approval_paths_cannot_bypass_tool_allowlist(self) -> None:
        cfg = self.config(allowed_tools={"read_file"},
                          shell_allow=["echo hi"], deny_tools=set())
        gate = PolicyGate(cfg)
        terminal = tool("terminal", risk="high", read_only=False)
        args = {"command": "echo hi"}
        action, resource = gate._resource(terminal, args)
        gate.saved[(action, resource)] = "allow"
        gate.rules = [gate._parse_rules([
            {"action": action, "resource": resource, "effect": "allow"},
        ])[0]]
        decision = self.check(gate, terminal, args)
        self.assertFalse(decision.allowed)
        self.assertIn("not allowed", decision.reason)

    def test_empty_allowed_tools_means_unrestricted(self) -> None:
        for allowed in (set(), None):
            with self.subTest(allowed=allowed):
                cfg = self.config()
                cfg.allowed_tools = allowed  # type: ignore[assignment]
                gate = PolicyGate(cfg)
                decision = self.check(
                    gate, tool("write_file", risk="medium", read_only=False),
                    {"path": "x.py", "content": "x"})
                self.assertTrue(decision.allowed)

    def test_allowed_tool_still_obeys_normal_permission_policy(self) -> None:
        cfg = self.config(allowed_tools={"write_file"}, autonomy_mode="auto")
        gate = PolicyGate(cfg)
        target = tool("write_file", risk="medium", read_only=False)
        args = {"path": "x.py", "content": "x"}
        self.assertTrue(self.check(gate, target, args).allowed)
        cfg.autonomy_mode = "approval"
        denied = self.check(gate, target, args, ask=lambda q, o=None: "d")
        self.assertFalse(denied.allowed)
        self.assertIn("denied by user", denied.reason)

    def test_deny_tools_message_and_precedence_are_preserved(self) -> None:
        cfg = self.config(allowed_tools={"read_file"}, deny_tools={"write_file"})
        gate = PolicyGate(cfg)
        decision = self.check(
            gate, tool("write_file", risk="medium", read_only=False),
            {"path": "x.py", "content": "x"})
        self.assertFalse(decision.allowed)
        self.assertIn("DENY_TOOLS", decision.reason)

    def test_edited_arguments_cannot_reintroduce_disallowed_tool(self) -> None:
        cfg = self.config(allowed_tools={"read_file"})
        gate = PolicyGate(cfg)
        target = tool("write_file", risk="medium", read_only=False)
        problem = gate._edited_problem(target, {"path": "x.py", "content": "x"})
        self.assertIn("not allowed", problem)

    def test_external_verification_check_respects_tool_allowlist(self) -> None:
        cfg = self.config(allowed_tools={"read_file"})
        gate = PolicyGate(cfg)
        verify = tool("verify", risk="medium", read_only=False)
        decision = gate.check(verify, {}, ToolContext(config=cfg))
        self.assertFalse(decision.allowed)


if __name__ == "__main__":
    unittest.main()
