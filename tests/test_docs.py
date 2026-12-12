"""Documentation and command-catalog consistency checks."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DocsTests(unittest.TestCase):
    def test_every_tui_handler_has_help_and_vice_versa(self) -> None:
        from my_agent.ui.commands import COMMAND_REGISTRY, HANDLERS

        built_in = {spec.name for spec in COMMAND_REGISTRY.specs()
                    if not spec.custom}
        self.assertEqual(set(HANDLERS), built_in)
        self.assertEqual(COMMAND_REGISTRY.missing_handlers(), [])

    def test_env_example_documents_core_flags(self) -> None:
        text = (ROOT / ".env.example").read_text(encoding="utf-8")
        for key in ("SHELL_TIMEOUT=", "EMBER_SKIP_PERMISSIONS=",
                    "EMBER_AUTH_FILE=", "AUTONOMY_MODE="):
            self.assertIn(key, text)

    def test_reasoning_alias_is_gone(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("/reasoning", readme)

    def test_packaging_includes_skills_and_coverage_config(self) -> None:
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("assets/skills", pyproject)
        self.assertIn("fail_under", pyproject)
        self.assertIn('license = "MIT"', pyproject)
        self.assertTrue((ROOT / "LICENSE").exists())
        self.assertTrue((ROOT / "my_agent" / "assets" / "skills").is_dir())

if __name__ == "__main__":
    unittest.main()
