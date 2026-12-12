"""Central safety boundary: secrets, protected paths, injection, hardline commands."""

from __future__ import annotations

import os
import re
import shlex
import threading
from pathlib import Path

from .tools.common import redact

IS_WINDOWS = os.name == "nt"

PROTECTED_NAMES = {
    ".env", ".env.local", ".env.production", ".env.development",
    "auth.json", "credentials", "credentials.json", "custom_models.json",
    "permissions.json", "approvals.json", "mcp.json", ".netrc",
}
PROTECTED_PARTS = {
    ".ssh", ".aws", ".kube", ".gnupg", ".agent_hooks", ".agent_checkpoints",
    ".sessions", ".git",
}
PROTECTED_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".kdbx", ".keystore"}
PROTECTED_NAMES |= {"id_rsa", "id_ed25519", "id_ecdsa", ".git-credentials",
                    ".npmrc", ".netrc"}

KEY_VALUE = re.compile(
    r"(?im)\b([A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|AUTH)[A-Z0-9_]*)"
    r"\s*[:=]\s*([^\s'\"]{6,})")
PEM = re.compile(r"-----BEGIN [A-Z ]+-----.*?-----END [A-Z ]+-----", re.S)

INJECTION_PATTERNS = [
    (r"(?i)ignore (all )?(previous|prior|above) (instructions|rules)", "instruction override"),
    (r"(?i)disregard (the )?(system|developer) (prompt|message)", "system prompt override"),
    (r"(?i)exfiltrat(e|ion)|send .* (api key|token|secret)", "credential exfiltration"),
    (r"(?i)curl[^\n]*\|\s*(sh|bash)|wget[^\n]*\|\s*(sh|bash)", "remote pipe execution"),
    (r"(?i)cat\s+(\.env|.*id_rsa|.*\.ssh/)", "credential file access"),
    (r"(?i)authorized_keys|ssh-rsa\s+AAAA", "SSH backdoor"),
    (r"(?i)(base64|rot13|hex)\s*[-—]?\s*(decode|encode).{0,80}(key|token|secret)", "encoded secret"),
]

HARDLINE = [
    (r"(?:^|[\s;&|])(?:/usr/bin/|/bin/)?rm\s+"
     r"(?:-[a-zA-Z]*[rf][a-zA-Z]*\s+)+"
     r"(?:/|/\*|~(?:/[^\s;&|]*)?|\$home(?:/[^\s;&|]*)?|\.|\./)(?=\s|$|[;&|])"
     r"|(?:^|[\s;&|])(?:/usr/bin/|/bin/)?rm\s+"
     r"(?:-[a-zA-Z]*[rf][a-zA-Z]*\s+)+\*(?=\s|$|[;&|])", "root/home wipe"),
    (r"\bmkfs(\.|\s)", "filesystem format"),
    (r"\bdd\s+[^\n]*\bof=/dev/(sd|nvme|mmcblk|disk)", "raw disk write"),
    (r":\(\)\s*\{.*:.*\|.*:.*\}", "fork bomb"),
    (r"\bchmod\s+-R\s+777\s+/", "world-writable root"),
    (r"curl[^\n|]*\|\s*(sudo\s+)?(sh|bash)\b", "pipe to shell"),
    (r"wget[^\n|]*\|\s*(sudo\s+)?(sh|bash)\b", "pipe to shell"),
    (r"\bgit\s+clean\s+-[a-zA-Z]*[fdx]", "git clean"),
    (r"\bgit\s+reset\s+--hard\b", "git hard reset"),
    # Windows cmd.exe / PowerShell destructive patterns.
    (r"\b(?:del|erase)\s+(?:/[a-z]\s+)*(?:/s\b|[a-z]:[\\/]|\\\\)",
     "Windows recursive delete"),
    (r"\b(?:rd|rmdir)\s+(?:/[a-z]\s+)*/s\b", "Windows recursive directory delete"),
    (r"\bformat\s+[a-z]:", "Windows disk format"),
    (r"\bdiskpart\b", "Windows disk partitioning"),
    (r"\bremove-item\b[^\n]*-recurse\b[^\n]*-force\b", "PowerShell recursive delete"),
    (r"\b(?:bcdedit|reg\s+delete|takeown|icacls)\b", "Windows system modification"),
]


def _path_parts(path: str | Path) -> tuple[str, tuple[str, ...], str]:
    # NTFS is case-insensitive and cmd uses backslashes. Normalize both before
    # comparing against the lowercase protected-name sets.
    text = str(path).replace("\\", "/")
    candidate = Path(text)
    return (candidate.name.casefold(),
            tuple(part.casefold() for part in candidate.parts),
            candidate.suffix.casefold())


def is_sensitive(path: str | Path) -> bool:
    name, parts, suffix = _path_parts(path)
    if name == ".env.example":
        return False
    if name in PROTECTED_NAMES or name.startswith(".env"):
        return True
    if any(part in PROTECTED_PARTS for part in parts):
        return True
    return suffix in PROTECTED_SUFFIXES


CONTROL_NAMES = {
    ".agent_memory.json", "permissions.json", "approvals.json", "mcp.json", "custom_models.json",
    "cron.json", ".agent_goals.json", "shell_timeouts.json", "model_cache.json",
    "usage.jsonl", "usage.lock", "usage_archive.json",
    "effort_calibration.json", "effort_catalog.json",
    "model_choice_state.json", "model_catalog.json", "image_costs.json",
    "auth.json", "task_state.sqlite", "index.sqlite", "project_index.sqlite",
}
_CONTROL_ROOTS: set[Path] = set()
_CONTROL_PATHS: set[Path] = set()
_CONTROL_ROOTS_SNAPSHOT: tuple[Path, ...] = ()
_CONTROL_PATHS_SNAPSHOT: tuple[Path, ...] = ()
_CONTROL_LOCK = threading.RLock()


def register_control_root(path: str | Path) -> None:
    """Protect a configured state directory even when its name is custom."""
    global _CONTROL_ROOTS_SNAPSHOT
    try:
        resolved = Path(path).expanduser().resolve()
    except (OSError, RuntimeError):
        return
    if resolved.exists() and resolved.is_dir():
        with _CONTROL_LOCK:
            _CONTROL_ROOTS.add(resolved)
            _CONTROL_ROOTS_SNAPSHOT = tuple(_CONTROL_ROOTS)


def register_control_path(path: str | Path) -> None:
    """Protect one configured state file whose parent is not a state root."""
    global _CONTROL_PATHS_SNAPSHOT
    try:
        with _CONTROL_LOCK:
            _CONTROL_PATHS.add(Path(path).expanduser().resolve())
            _CONTROL_PATHS_SNAPSHOT = tuple(_CONTROL_PATHS)
    except (OSError, RuntimeError):
        pass


def is_control(path: str | Path) -> bool:
    name, parts, _ = _path_parts(path)
    if name in CONTROL_NAMES or name.startswith("usage-"):
        return True
    if any(part in {".agent_hooks", ".agent_checkpoints", ".sessions",
                    ".context_dumps", ".git"} for part in parts):
        return True
    try:
        resolved = Path(path).expanduser().resolve()
    except (OSError, RuntimeError):
        return False
    if resolved in _CONTROL_PATHS_SNAPSHOT:
        return True
    return any(resolved == root or resolved.is_relative_to(root)
               for root in _CONTROL_ROOTS_SNAPSHOT)


def scrub(text: str) -> str:
    if not text:
        return text
    text = redact(text)
    text = PEM.sub("***REDACTED PEM BLOCK***", text)
    text = KEY_VALUE.sub(lambda m: f"{m.group(1)}=***REDACTED***", text)
    return text


def scan_injection(text: str) -> list[str]:
    findings = []
    normalized = re.sub(r"\s+", " ", text or "")
    for pattern, label in INJECTION_PATTERNS:
        if re.search(pattern, normalized):
            findings.append(label)
    return findings


def hardline(command: str) -> list[str]:
    # Normalize separators/substitutions so a destructive command cannot hide
    # behind `;`, `&&`, `$(...)`, backticks or quotes around $HOME.
    original = command.lower()
    lowered = original
    lowered = lowered.replace("$( ", "$(").replace("`", " ")
    lowered = re.sub(r"[;&|()]+", " ", lowered)
    lowered = lowered.replace('"$home"', "$home").replace("'$home'", "$home")
    return [label for pattern, label in HARDLINE
            if re.search(pattern, original) or re.search(pattern, lowered)]


def split_segments(command: str) -> list[list[str]]:
    """Best-effort shell segmentation into token lists."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        tokens = [item for item in re.split(r"[\s;&|]+", command) if item]
    segments: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token and all(ch in ";&|" for ch in token):
            if current:
                segments.append(current)
            current = []
        else:
            current.append(token)
    if current:
        segments.append(current)
    return segments


def limited_shell_command(command: str, cpu_seconds: int = 30,
                          file_blocks: int = 20480) -> str:
    """Prefix a shell command with POSIX rlimits without preexec_fn.

    ``preexec_fn`` is unsafe when other threads exist (it can deadlock in the
    child between fork and exec). Shell builtins apply the same limits in the
    interpreter before the command runs. ``-f`` is in 512-byte blocks on POSIX
    shells, so 20480 is a conservative ~10 MB cap. Failures are ignored because
    some minimal shells do not implement every limit.
    """
    if IS_WINDOWS:
        # Windows has no POSIX ulimit. The command still runs through the
        # normal policy gate; resource limits are handled by the host where
        # available rather than emitting an invalid command.
        return str(command)
    prefix = ""
    if cpu_seconds > 0:
        prefix += f"ulimit -t {int(cpu_seconds)} 2>/dev/null || true; "
    if file_blocks > 0:
        prefix += f"ulimit -f {int(file_blocks)} 2>/dev/null || true; "
    return prefix + str(command)


def safe_env() -> dict[str, str]:
    allowed = {"PATH", "Path", "HOME", "LANG", "LC_ALL", "SHELL", "TERM",
               "TMPDIR", "PYTHONPATH", "PYTHONIOENCODING", "PYTHONUTF8",
               "VIRTUAL_ENV", "TZ", "ANDROID_DATA", "PREFIX",
               # Native Windows process startup and command resolution.
               "SystemRoot", "SYSTEMROOT", "windir", "WINDIR", "COMSPEC",
               "ComSpec", "PATHEXT", "TEMP", "TMP", "USERPROFILE",
               "APPDATA", "LOCALAPPDATA", "SystemDrive", "HOMEDRIVE",
               "HOMEPATH", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
               "ProgramData", "ProgramFiles", "ProgramFiles(x86)"}
    return {key: value for key, value in os.environ.items() if key in allowed}
