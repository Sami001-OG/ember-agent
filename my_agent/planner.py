"""Cheap, deterministic planning for genuinely multi-deliverable goals.

No model call: the requirement ledger already names the deliverables. Planning
is only injected when the goal is large or explicitly enumerated, because a
plan costs prompt tokens on every step.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .requirements import Ledger

_ENUMERATED = re.compile(r"(?:^|\n)\s*(?:\d+[.)]|[-*])\s+\S")
_CLAUSE = re.compile(r"\b(?:and then|then|also|plus)\b", re.IGNORECASE)


@dataclass
class Plan:
    steps: list[str]
    reason: str = ""

    def render(self) -> str:
        return "\n".join(f"- {step}" for step in self.steps)


def should_plan(ledger: Ledger | None, goal: str) -> bool:
    text = str(goal or "")
    requirements = len(ledger.requirements) if ledger is not None else 0
    enumerated = len(_ENUMERATED.findall(text))
    if enumerated >= 3:
        return True
    if len(text) >= 400 and (requirements >= 3 or len(_CLAUSE.findall(text)) >= 2):
        return True
    return requirements >= 6 and len(text) >= 200


def build(ledger: Ledger | None, goal: str, limit: int = 8) -> Plan:
    steps: list[str] = []
    if ledger is not None:
        for item in ledger.requirements:
            if item.kind == "function":
                steps.append(f"implement `{item.target}` per the spec")
            elif item.kind == "constraint":
                steps.append(f"wire `{item.target}`")
            elif item.kind == "behaviour":
                steps.append(f"match: {item.text[:90]}")
    if not steps:
        for match in _ENUMERATED.finditer(str(goal or "")):
            line = match.group(0).strip()
            if line:
                steps.append(line[:100])
    if not steps:
        steps = ["read the task and the workspace",
                 "make the smallest change that satisfies it",
                 "verify, then report"]
    seen: list[str] = []
    for step in steps:
        if step not in seen:
            seen.append(step)
    reason = ("enumerated deliverables" if _ENUMERATED.search(str(goal or ""))
              else "multi-deliverable spec")
    return Plan(seen[:limit], reason)
