"""Multi-file patch rules use the same targets as the file tool."""

import json
import tempfile
import unittest
from pathlib import Path

from my_agent.config import Config
from my_agent.policy import PolicyGate, Rule
from my_agent.tools.builtin import apply_patch
from my_agent.tools.registry import Tool, ToolContext


class PatchPermissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = Config(workdir=self.root, session_dir=self.root / ".sessions",
                             permissions_file=self.root / "permissions.json",
                             autonomy_mode="auto", policies_json="", deny_tools=set())
        self.gate = PolicyGate(self.config)
        self.tool = Tool(name="apply_patch", description="Patch files", handler=apply_patch,
                         parameters={"required": ["patch_text"],
                                     "properties": {"patch_text": {"type": "string"}}},
                         read_only=False)

    @staticmethod
    def args(*names):
        return {"patch_text": "*** Begin Patch\n" + "".join(
            f"*** Add File: {name}\n+sample\n" for name in names) + "*** End Patch\n"}

    def decide(self, args, ask=None):
        return self.gate.check(self.tool, args, ToolContext(config=self.config, ask_user=ask))

    def test_deny_any_target_overrides_auto_and_saved_approval(self):
        args = self.args("ok.txt", "locked.txt")
        self.gate.saved[self.gate._resource(self.tool, args)] = "allow"
        self.gate.rules = [Rule("edit", "*", "allow"), Rule("edit", "locked.txt", "deny")]
        self.assertFalse(self.decide(args, lambda *_: self.fail("must not prompt")).allowed)
        self.assertFalse((self.root / "ok.txt").exists())

    def test_ask_on_one_target_and_exact_patch_grant(self):
        args = self.args("ok.txt", "review.txt")
        self.gate.rules = [Rule("edit", "review.txt", "ask")]
        self.assertFalse(self.decide(args).allowed)
        self.assertTrue(self.decide(args, lambda *_: "always").always)
        self.assertTrue(self.decide(args).allowed)
        self.assertFalse(self.decide(self.args("review.txt")).allowed)

    def test_hard_policy_and_edited_arguments(self):
        self.gate.policies = [Rule("edit", "locked.txt", "deny")]
        self.gate.rules = [Rule("edit", "*", "ask"), Rule("edit", "locked.txt", "allow")]
        self.assertFalse(self.decide(self.args("locked.txt")).allowed)
        edited = json.dumps(self.args("ok.txt", "locked.txt"))
        self.assertFalse(self.decide(self.args("ok.txt"), lambda *_: edited).allowed)

    def test_path_rules_check_canonical_target(self):
        try:
            (self.root / "alias").symlink_to("locked.txt")
        except OSError as exc:
            self.skipTest(str(exc))
        self.gate.rules = [Rule("edit", "locked.txt", "deny")]
        self.assertFalse(self.decide(self.args("alias")).allowed)

    def test_tool_preflights_protected_targets_before_any_write(self):
        args = self.args("new/ok.txt", ".env")
        self.assertFalse(self.decide(args).allowed)
        result = json.loads(apply_patch(ToolContext(config=self.config), **args))
        self.assertIn("protected path", result["error"])
        self.assertFalse((self.root / "new").exists())

    def test_allowed_patch_is_applied(self):
        args = self.args("one.txt", "two.txt")
        decision = self.decide(args)
        self.assertTrue(decision.allowed)
        result = json.loads(apply_patch(ToolContext(config=self.config), **decision.args))
        self.assertEqual(result["files"], 2)
        self.assertEqual((self.root / "two.txt").read_text(), "sample\n")

    def test_invalid_configured_permissions_fail_closed(self):
        for content in ("{", '{"rules": [{"action":"edit","resource":"*.txt","effect":"typo"}]}'):
            with self.subTest(content=content):
                self.config.permissions_file.write_text(content)
                self.gate = PolicyGate(self.config)
                decision = self.decide(self.args("one.txt"))
                self.assertFalse(decision.allowed)
                self.assertIn("AGENT_PERMISSIONS_FILE", decision.reason)

    def test_malformed_hard_policy_is_not_discarded(self):
        from dataclasses import replace

        self.gate = PolicyGate(replace(self.config, policies_json='{"unexpected": []}',
                                       dangerously_skip_permissions=True))
        decision = self.decide(self.args("one.txt"))
        self.assertFalse(decision.allowed)
        self.assertIn("AGENT_POLICIES", decision.reason)
