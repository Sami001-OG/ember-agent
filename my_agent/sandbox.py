"""Best-effort process isolation with explicit capability detection.

Kernel namespaces are not available on every host (Termux denies
`unshare(CLONE_NEWUSER)` and ships no bubblewrap). We never pretend otherwise:
the doctor command reports which layer is active, and the fallback still
uses the workspace as its working directory and a scrubbed environment.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

IS_WINDOWS = os.name == "nt"


@dataclass(frozen=True)
class Capabilities:
    bubblewrap: str
    unshare: str
    prlimit: str
    mode: str

    def as_dict(self) -> dict[str, object]:
        return {"bubblewrap": bool(self.bubblewrap),
                "unshare": bool(self.unshare),
                "prlimit": bool(self.prlimit), "mode": self.mode}


def detect() -> Capabilities:
    bwrap = (shutil.which("bwrap") or "") if not IS_WINDOWS else ""
    unshare = shutil.which("unshare") or ""
    prlimit = shutil.which("prlimit") or ""
    # Presence of `unshare` does not mean unprivileged namespaces work (Termux
    # denies them), so only claim a jail when bubblewrap is actually present.
    mode = "bwrap" if bwrap else "limits"
    return Capabilities(bwrap, unshare, prlimit, mode)


def command_shell() -> str:
    """Choose the platform shell used by managed subprocesses."""
    if IS_WINDOWS:
        return os.environ.get("COMSPEC", "cmd.exe")
    if Path("/bin/sh").is_file():
        return "/bin/sh"
    return shutil.which("sh") or "/system/bin/sh"


def shell_flag() -> str:
    return "/c" if IS_WINDOWS else "-c"


def _bwrap_base(binary: str, root: Path, *, required: bool) -> list[str]:
    argv = [binary, "--die-with-parent", "--unshare-pid",
            "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
    if required:
        argv += ["--unshare-net", "--unshare-ipc", "--unshare-uts",
                 "--new-session", "--cap-drop", "ALL"]
    for shared in ("/usr", "/bin", "/lib", "/lib64", "/opt"):
        if Path(shared).exists():
            argv += ["--ro-bind", shared, shared]
    # Do not expose all of /etc (shadow, sudoers) inside the sandbox.
    for item in ("/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf",
                 "/etc/ssl", "/etc/ca-certificates", "/etc/pki"):
        if Path(item).exists():
            argv += ["--ro-bind", item, item]
    return [*argv, "--bind", str(root), str(root), "--chdir", str(root), "--"]


_NAMESPACES = ("mnt", "pid", "net")
_PROBE = " && ".join(f"readlink /proc/self/ns/{ns}" for ns in _NAMESPACES)


@lru_cache(maxsize=16)
def _probe_required(argv: tuple[str, ...], binary_version: tuple[int, ...]) -> bool:
    # A binary being on PATH (or returning success) doesn't prove that the
    # host permits the namespaces. Only run this constant diagnostic.
    try:
        outer = [os.readlink(f"/proc/self/ns/{ns}") for ns in _NAMESPACES]
        result = subprocess.run(
            [*argv, "/bin/sh", "-c", _PROBE], env={"PATH": "/usr/bin:/bin", "LANG": "C"},
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=3, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    inner = result.stdout.splitlines()
    return (result.returncode == 0 and len(inner) == len(outer)
            and all(actual.startswith(f"{ns}:[") and actual != parent
                    for ns, actual, parent in zip(_NAMESPACES, inner, outer)))


def wrap(command: str, workdir: Path, caps: Capabilities | None = None, *,
         required: bool = False) -> tuple[list[str], str]:
    """Build the command. Required mode returns no command if unverified."""
    caps = caps or detect()
    root = Path(workdir).resolve()
    if required and root == root.parent:
        return [], "blocked"
    if caps.bubblewrap:
        binary = Path(caps.bubblewrap).resolve()
        argv = _bwrap_base(str(binary), root, required=required)
        if not required:
            return [*argv, "/bin/sh", "-c", command], "bwrap"
        try:
            info = binary.stat()
            version = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            trusted_path = not binary.is_relative_to(root)
        except OSError:
            trusted_path = False
            version = ()
        if trusted_path and _probe_required(tuple(argv), version):
            return [*argv, "/bin/sh", "-c", command], "bwrap"
    if required:
        return [], "blocked"
    # Unprivileged user namespaces are often denied; use them only for network
    # isolation when the caller explicitly asks for it, never as a fake jail.
    return [command_shell(), shell_flag(), command], "limits"


def describe(caps: Capabilities | None = None, *, required_workdir: Path | None = None) -> str:
    caps = caps or detect()
    if required_workdir is not None:
        _, mode = wrap("", required_workdir, caps, required=True)
        if mode != "bwrap":
            return "Blocked: required bubblewrap namespaces could not be verified on this host."
        return "bubblewrap (verified mount, PID and network isolation; workspace writable)"
    if caps.mode == "bwrap":
        return "bubblewrap installed (kernel namespace support not verified)"
    return ("No kernel isolation. Namespace support is not verified. "
            "The terminal uses structural policy and a scrubbed environment. "
            "Python and custom shell runners also apply rlimits.")
