"""Destructive-command detection for shell approvals (Hermes-style patterns)."""

from __future__ import annotations

import re

PATTERNS: list[tuple[str, str]] = [
    (r"\brm\s+-rf?\b", "recursive delete"),
    (r"\bmkfs\b", "filesystem format"),
    (r"\bdd\s+if=", "raw disk write"),
    (r"\bdrop\s+table\b", "destructive SQL"),
    (r"\bdelete\s+from\b(?!\s+.*\bwhere\b)", "destructive SQL"),
    (r">\s*/etc/", "system config overwrite"),
    (r"\bsystemctl\s+(stop|disable)\b", "service manipulation"),
    (r"\bcurl\b[^\n|]*\|\s*(sh|bash)\b", "remote code execution"),
    (r":\(\)\s*\{", "fork bomb"),
    (r"\bkill\s+-9\b", "forced process kill"),
    (r"\bshutdown\b|\breboot\b", "system shutdown"),
    (r"\b(?:del|erase)\b", "Windows file delete"),
    (r"\b(?:rd|rmdir)\b", "Windows directory delete"),
    (r"\bfind\b[^\n]*\s-delete\b", "find delete"),
    (r"\bfind\b[^\n]*\s-exec\s+(?:rm|del|erase|shred)\b", "find exec delete"),
    (r"\bformat\s+[a-z]:", "Windows disk format"),
    (r"\bdiskpart\b", "Windows disk partitioning"),
    (r"\bremove-item\b[^\n]*-recurse\b[^\n]*-force\b", "PowerShell recursive delete"),
    (r"\b(?:bcdedit|reg\s+delete|takeown|icacls)\b", "Windows system modification"),
]


def detect(command: str) -> list[str]:
    lowered = command.lower()
    return [label for pattern, label in PATTERNS
            if re.search(pattern, lowered)]


def is_dangerous(command: str) -> bool:
    return bool(detect(command))
