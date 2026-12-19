"""Parser-only tests for structural shell grammar policy.

These tests call the static analyser with dummy workspace paths and never
execute the commands under test.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from my_agent.security import analyze


class ShellGrammarPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "build").mkdir()
        (self.root / "a.txt").write_text("a", encoding="utf-8")
        (self.root / "script.sh").write_text("true\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def assert_allowed(self, command: str) -> None:
        self.assertEqual(analyze(command, self.root), [], command)

    def assert_denied(self, command: str, marker: str) -> None:
        problems = analyze(command, self.root)
        self.assertTrue(problems, command)
        self.assertIn(marker, " ".join(problems).lower(), command)

    def test_ordinary_commands_and_quoted_literals_are_preserved(self) -> None:
        for command in (
            "rm -rf ./build",
            "echo hi > out.txt",
            "cp a.txt copy.txt",
            "mkdir -p src/pkg",
            "find . -name '*.py' -delete",
            "chmod +x script.sh",
            "cat a.txt | wc -l",
            "echo hi && echo bye || echo fallback",
            "echo '(' '{' 'if then fi'",
            'printf "%s\\n" "(paren) {brace} while done"',
            "grep -n 'while' a.txt",
            "echo if then fi for while done",
            "echo !",
            "find . -exec echo {} \\;",
            "find . -exec echo {} +",
            "git rev-parse HEAD@{1}",
            "echo {a} HEAD@{1} {}",
            "python3 -c \"print('ok (yes) {no}')\"",
            "cat a.txt 2> err.log",
            "echo x 2>&1",
            "cat <<'EOF'\n(not a subshell) {not a group} if then fi\nEOF",
            "python3 - <<'PY'\nprint('ok')\nPY",
            "sh -c 'echo ok'",
            "env sh -c 'echo ok'",
            r"echo \(not a subshell\) \{not a group\}",
            "echo ok # (rm -rf /) { } if",
        ):
            with self.subTest(command=command):
                self.assert_allowed(command)

    def test_subshells_and_parenthesized_groups_are_denied(self) -> None:
        for command in (
            "(rm -rf /)",
            "(echo safe)",
            "echo ok && (rm -rf /)",
            "touch one; (touch two)",
            "sh -c '(rm -rf /)'",
            "sh -lc '(rm -rf /)'",
            "eval '(rm -rf /)'",
            "env sh -c '(rm -rf /)'",
        ):
            with self.subTest(command=command):
                self.assert_denied(command, "subshell")

    def test_process_substitution_is_denied(self) -> None:
        for command in (
            "cat <(rm -rf /)",
            "echo hi > >(cat)",
            "sh -c 'cat <(rm -rf /)'",
            "diff <(cat a.txt) <(cat a.txt)",
        ):
            with self.subTest(command=command):
                self.assert_denied(command, "process substitution")

    def test_brace_groups_and_expansion_are_denied(self) -> None:
        for command in (
            "{ rm -rf /; }",
            "{ echo hi; }",
            "echo {a,b}",
            "echo {1..3}",
            "touch file{1,2}",
            "touch file{1..3}",
            "sh -c '{ touch x; }'",
        ):
            with self.subTest(command=command):
                self.assert_denied(command, "brace")

    def test_control_structures_are_denied(self) -> None:
        for command in (
            "if true; then touch x; fi",
            "if true\nthen\n touch x\nfi",
            "for f in a b; do rm -rf /; done",
            "while true; do touch x; done",
            "until false; do touch x; done",
            "case x in x) touch y;; esac",
            "function f { touch x; }",
            "sh -c 'if true; then touch x; fi'",
            "time if true; then touch x; fi",
        ):
            with self.subTest(command=command):
                self.assert_denied(command, "control")

    def test_negation_and_here_strings_are_denied(self) -> None:
        for command in ("! rm -rf /", "! touch x"):
            with self.subTest(command=command):
                self.assert_denied(command, "negation")
        for command in ("cat <<< hi", "grep x <<< 'if'"):
            with self.subTest(command=command):
                self.assert_denied(command, "here-string")

    def test_heredoc_bodies_do_not_hide_later_commands(self) -> None:
        command = "cat <<'EOF'\n(body)\nEOF\n(rm -rf /)"
        self.assert_denied(command, "subshell")


if __name__ == "__main__":
    unittest.main()
