"""Conditional harness self-awareness for the model.


Ordinary coding turns should not pay for a description of Ember itself. When a
goal asks about the harness, its tools, configuration, limits, or modifying the
agent, inject a concise, secret-free description of what is actually running.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

from pathlib import Path
from typing import Any


TRIGGERS = (
    "harness", "ember", "my_agent", "your source", "your code", "yourself",
    "your self", "self-modif", "modify you", "customize you", "your tools",
    "your capabilities", "what can you do", "how do you work", "your config",
    "your prompt", "system prompt", "your model", "your provider",
    "restart", "hot reload", "sandbox", "permission mode", "autonomy mode",
    "connect provider", "add a provider", "auth.json", "agents.md",
    "skill.md", "custom command", "hook", "plugin", "mcp", "toolset",
    "environment", "workspace layout", "are you conscious", "self-aware",
)
# These are common in normal work and would fire too often on their own.
_AMBIGUOUS = {"environment", "workspace layout", "plugin", "hook", "mcp",
              "toolset", "restart"}


def needed(goal: str) -> bool:
    text = f" {str(goal or '').lower()} "
    for marker in TRIGGERS:
        if marker in text:
            if marker in _AMBIGUOUS and not any(
                    other in text for other in ("your ", "ember", "harness",
                                                "agent", "config", "how do")):
                continue
            return True
    return False


def render(config: Any, ledger: Any = None) -> str:
    """A compact, truthful description of the running harness."""
    root = Path(__file__).resolve().parent.parent
    provider = str(getattr(config, "model", "")).split("/", 1)[0]
    model = str(getattr(config, "model", "")).split("/", 1)[-1]
    toolsets = ", ".join(sorted(getattr(config, "toolsets", set()))) or "none"
    mode = str(getattr(config, "autonomy_mode", "hybrid"))
    verify = str(getattr(config, "verify_command", "") or "").strip()
    verify_state = f"explicit: {verify}" if verify else (
        "auto-detected" if getattr(config, "auto_verify", True) else "off")
    requirements = ""
    if ledger is not None and getattr(ledger, "requirements", None):
        requirements = (f"\n- Pinned acceptance ledger: "
                        f"{len(ledger.requirements)} requirement(s) this turn.")
    try:
        from .sandbox import describe
        sandbox = describe()
    except Exception as exc:  # noqa: BLE001
        logger.debug("swallowed exception", exc_info=exc)
        sandbox = "process limits only"
    return (
        "## Harness awareness (only loaded for harness-related turns)\n"
        f"- You are Ember, running from `{root}` as the Python package "
        "`my_agent`. The CLI entry point is `./ember`.\n"
        f"- Active model: `{provider}/{model}`. Autonomy mode: `{mode}`. "
        f"Enabled toolsets: {toolsets}.\n"
        f"- Workspace: `{Path(getattr(config, 'workdir', '.'))}`. "
        f"Verification: {verify_state}.\n"
        "- This process loaded its Python modules at start. Edits to "
        "`my_agent/*.py` are not hot-reloaded; restart `./ember` to apply "
        "them. Skills under `skills/*/SKILL.md` are hot-reloaded.\n"
        "- Self-customization surfaces: `AGENTS.md` (project instructions, "
        "read on each turn), `skills/<name>/SKILL.md`, "
        "`.agent/commands/*.md` (custom slash commands), `.agent_hooks/` "
        "(lifecycle hooks), and configuration environment variables.\n"
        "- Provider credentials can be stored with `/connect` in "
        "`~/.config/ember/auth.json` (mode 0600); custom endpoints live in "
        "`custom_models.json`. Keys are never printed.\n"
        "- Safety boundaries: hardline commands, `DENY_TOOLS`, protected "
        "paths, structural shell policy, approvals. "
        "`--dangerously-skip-permissions` removes prompts, not those blocks.\n"
        f"- Limits: {sandbox}. No model-weight changes, and no autonomous "
        "self-rewrite loop. Self-improvement "
        "requires an explicit request, tests, and review."
        f"{requirements}"
    )
