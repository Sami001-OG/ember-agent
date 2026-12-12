"""User-visible tool previews and milestones, not model reasoning."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .safety import scrub


_TOOL_PREVIEWS = {
    "tool_search": ("discover", "Find available tools", ""),
    "tool_describe": ("discover", "Inspect a tool's inputs", "id"),
    "read_file": ("inspect", "Read", "path"),
    "list_directory": ("inspect", "Inspect the directory", "path"),
    "glob": ("inspect", "Find project files", ""),
    "grep": ("inspect", "Search the workspace", ""),
    "project_context": ("inspect", "Inspect the project layout", ""),
    "write_file": ("edit", "Write", "path"),
    "patch": ("edit", "Edit", "path"),
    "apply_patch": ("edit", "Apply a patch", ""),
    "terminal": ("run", "Run", "command"),
    "process": ("run", "Start a process", "command"),
    "execute_code": ("run", "Run a Python snippet", ""),
    "web_search": ("research", "Search the web", ""),
    "web_fetch": ("research", "Fetch a web page", ""),
    "http_request": ("research", "Make a network request", ""),
    "delegate_task": ("delegate", "Delegate part of the task", ""),
}


_COMPLETION = re.compile(
    r"^\s*(?:done|finished|complete(?:d)?|verified)[.!]?(?:\s|$)"
    r"|\b(?:task|work|implementation|deliverable|project|requirements)"
    r"(?:\s+(?:is|are|has been|have been|now|successfully|fully))*"
    r"\s+(?:complete(?:d)?|done|finished|verified)\b"
    r"|\b(?:fully verified|all (?:tests|checks) (?:passed|are green))\b",
    re.IGNORECASE,
)


def completion_claim(text: str) -> bool:
    return bool(_COMPLETION.search(text))


class TurnPresentation:
    def __init__(self) -> None:
        self.milestones: list[dict[str, str]] = []
        self.checks: list[dict[str, object]] = []
        self._seen: set[str] = set()
        self._edits = 0
        self._denials = 0
        self._reads = 0
        self._last_tool = ""
        self._preview_phase = ""
        self._preview_count = 0
        self._public_note = False

    def preview(self, kind: str, data: dict) -> str:
        """Fill silent phase transitions without narrating every tool call."""
        if kind == "step":
            self._public_note = False
        elif kind == "progress":
            self._public_note = True
        elif kind == "tool_start":
            name = data.get("name")
            action = _TOOL_PREVIEWS.get(name)
            if action is None:
                return ""  # verify has its own milestone; routine helpers stay quiet.
            args = data.get("args") or {}
            if name == "process" and args.get("action") != "start":
                return ""
            phase, verb, field = action
            if phase == self._preview_phase:
                return ""
            self._preview_phase = phase
            if not self._public_note and self._preview_count < 8:
                detail = args.get(field) if field else ""
                target = " ".join(scrub(detail).split()) if isinstance(detail, str) else ""
                if len(target) > 120:
                    target = target[:119].rstrip() + "…"
                note = f"Next: {verb} {target}" if target else f"Next: {verb}"
                self.milestones.append({"text": note, "before": str(data.get("id") or "")})
                self._preview_count += 1
                return note
        return ""

    def observe(self, kind: str, data: dict) -> str:
        text = ""
        after = self._last_tool
        name = data.get("name")
        if kind == "tool_start" and name == "verify":
            text = "Running project checks."
        if kind == "tool_result":
            after = self._last_tool = str(data.get("id") or "")
            try:
                report = json.loads(data.get("result") or "{}")
            except (TypeError, ValueError):
                return ""
            if not isinstance(report, dict):
                return ""
            if name == "verify":
                if len(self.checks) < 12:
                    self.checks.append({
                        "command": scrub(str(report.get("command") or ""))[:300],
                        "passed": report.get("passed"),
                        "status": scrub(str(report.get("status") or ""))[:40],
                        "output": scrub(str(report.get("output") or ""))[:2000],
                    })
                if report.get("passed") is True:
                    text = "Project checks passed."
                elif report.get("infrastructure"):
                    text = "Verification blocked: the checks produced no verdict."
                    if report.get("hint"):
                        text += " " + str(report["hint"])
                elif report.get("error_class") != "policy_denied" and (
                        "passed" in report or report.get("error")):
                    text = "Project checks failed. Work is not verified."
            if report.get("error_class") == "policy_denied" and self._denials < 3:
                reason = str(report.get("error") or "Tool denied.")
                text = reason if reason.startswith("Tool denied:") else f"Tool denied: {reason}"
                if text not in self._seen:
                    self._denials += 1
            if (name in {"write_file", "patch"} and self._edits < 4
                    and report.get("changed") is True and report.get("path")
                    and not report.get("error")):
                path = Path(str(report["path"])).name
                text = f"Updated {path}."
                if text not in self._seen:
                    self._edits += 1
            if (not text and not self._edits and name in
                    {"read_file", "list_directory", "glob", "grep", "project_context"}
                    and not report.get("error") and report.get("ok") is not False):
                self._reads += 1
                if self._reads == 8:
                    text = "Workspace inspection: 8 read actions, no edits reported yet."
        text = " ".join(scrub(text).split())[:280]
        if not text or text in self._seen:
            return ""
        self._seen.add(text)
        self.milestones.append({"text": text, "after": after})
        return text
