"""Best-effort post-edit formatting using installed project formatters.

The formatter is intentionally advisory: it never raises into the agent loop,
never touches protected paths, and reports whether it actually changed the
file so the model can distinguish a no-op from a real rewrite.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import shutil
import threading
import tomllib
from pathlib import Path
from typing import Any

from .safety import is_control, is_sensitive, safe_env, scrub
from .tools.processes import run_foreground

# Extension -> ordered candidate commands (executable + args).
FORMATTERS: dict[str, tuple[tuple[str, ...], ...]] = {
    ".py": (("ruff", "format"), ("black",)),
    ".js": (("prettier", "--write"),),
    ".jsx": (("prettier", "--write"),),
    ".ts": (("prettier", "--write"),),
    ".tsx": (("prettier", "--write"),),
    ".json": (("prettier", "--write"),),
    ".md": (("prettier", "--write"),),
    ".go": (("gofmt", "-w"),),
    ".rs": (("rustfmt",),),
    ".sh": (("shfmt", "-w"),),
    ".c": (("clang-format", "-i"),),
    ".h": (("clang-format", "-i"),),
    ".cpp": (("clang-format", "-i"),),
}

MAX_FORMAT_BYTES = 2_000_000
MAX_PROJECT_CACHE = 64
_project_cache: "OrderedDict[tuple[Path, tuple[tuple[int, int], ...]], tuple[str, ...]]" = OrderedDict()
_project_cache_lock = threading.Lock()


def _config_root(path: Path) -> Path:
    """Find the nearest ancestor with a project config, not just the file dir."""
    current = path.parent
    for candidate in (current, *current.parents):
        if ((candidate / "pyproject.toml").is_file()
                or (candidate / "package.json").is_file()):
            return candidate
        if candidate == candidate.parent:
            break
    return current


def project_preference(path: Path) -> tuple[str, ...]:
    """Executables a project declares in pyproject.toml / package.json."""
    root = _config_root(path)
    pyproject = root / "pyproject.toml"
    package = root / "package.json"
    stamp = tuple(
        (candidate.stat().st_mtime_ns, candidate.stat().st_size)
        if candidate.is_file() else (0, 0)
        for candidate in (pyproject, package)
    )
    key = (root, stamp)
    with _project_cache_lock:
        cached = _project_cache.get(key)
        if cached is not None:
            _project_cache.move_to_end(key)
            return cached
    preferred: list[str] = []
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            tools = data.get("tool") or {}
            if "ruff" in tools:
                preferred.append("ruff")
            if "black" in tools:
                preferred.append("black")
        except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError):
            pass
    if package.is_file():
        try:
            data = json.loads(package.read_text(encoding="utf-8"))
            deps = {**(data.get("dependencies") or {}),
                    **(data.get("devDependencies") or {})}
            if "prettier" in deps:
                preferred.append("prettier")
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            pass
    result = tuple(dict.fromkeys(preferred))
    with _project_cache_lock:
        _project_cache[key] = result
        _project_cache.move_to_end(key)
        while len(_project_cache) > MAX_PROJECT_CACHE:
            _project_cache.popitem(last=False)
    return result


def format_file(path: str | Path, config) -> dict:
    """Run the first available formatter for *path*. Never raises."""
    if not bool(getattr(config, "formatter", True)):
        return {"enabled": False}
    if getattr(config, "sandbox", "auto") == "required":
        return {"skipped": "host formatters are disabled when kernel isolation is required"}
    target = Path(path)
    if not target.is_file():
        return {"skipped": "missing"}
    try:
        rel = target.resolve().relative_to(Path(config.workdir).resolve()).as_posix()
    except (ValueError, OSError):
        return {"skipped": "outside workspace"}
    if is_control(rel) or is_sensitive(rel):
        return {"skipped": "protected path"}
    try:
        if target.stat().st_size > MAX_FORMAT_BYTES:
            return {"skipped": "file too large"}
    except OSError:
        return {"skipped": "unreadable"}

    defaults = FORMATTERS.get(target.suffix.lower(), ())
    preferred = project_preference(target)
    ordered = [command for command in defaults if command[0] in preferred]
    ordered += [command for command in defaults if command not in ordered]

    override = str(getattr(config, "format_command", "") or "").strip()
    candidates: list[tuple[str, ...]] = []
    if override:
        candidates.append(tuple(override.split()))
    candidates.extend(ordered)

    last: dict[str, Any] | None = None
    before = ""
    try:
        before = hashlib.sha256(target.read_bytes()).hexdigest()
    except OSError:
        return {"skipped": "unreadable"}
    for command in candidates:
        if not command or not shutil.which(command[0]):
            continue
        try:
            result = run_foreground([*command, str(target)], target.parent, 30,
                                    env=safe_env())
            try:
                after = hashlib.sha256(target.read_bytes()).hexdigest()
            except OSError:
                after = before
            code = result.get("exit_code")
            report = {
                "formatter": command[0],
                "exit_code": code,
                "ok": code == 0,
                "changed": after != before,
                "output": scrub((result.get("stdout") or "") +
                                (result.get("stderr") or "")).strip()[:1000],
            }
            if result.get("timed_out"):
                report["error"] = "formatter timed out after 30s"
            if code == 0:
                return report
            last = report
        except Exception as exc:  # noqa: BLE001
            last = {"formatter": command[0], "ok": False, "changed": False,
                    "error": f"{type(exc).__name__}: {exc}"[:400]}
    if last is not None:
        return last
    return {"skipped": "no formatter"}
