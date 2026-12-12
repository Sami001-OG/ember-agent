"""Project verification: detect and run the right test command.

A builder harness is only as good as its definition of done. After the agent
changes files it runs the project's own checks and feeds the result back into
the loop, so a green answer means the code actually works.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import shlex
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .safety import scrub
from .security import sandbox_env
from .tools.processes import run_foreground

# Verification outcomes are deliberately richer than a boolean. A harness or
# environment failure must never be reported as an implementation failure:
# ``blocked`` and ``inconclusive`` say "we could not establish the truth",
# while ``failed`` is reserved for checks that actually ran and rejected the
# workspace. Completion gating treats those cases differently.
STATUSES = ("passed", "failed", "blocked", "inconclusive", "cancelled")


@dataclass
class VerifyResult:
    command: str
    exit_code: int
    output: str
    passed: bool
    status: str = "failed"
    infrastructure: bool = False
    verified_at: float = 0.0
    hint: str = ""

    def as_dict(self) -> dict[str, object]:
        result = {
            "command": self.command,
            "exit_code": self.exit_code,
            "passed": self.passed,
            "status": self.status,
            "infrastructure": self.infrastructure,
            "verified_at": self.verified_at,
            "output": self.output,
        }
        if self.hint:
            result["hint"] = self.hint
        return result


def _quote_executable(path: str) -> str:
    return subprocess.list2cmdline([path]) if os.name == "nt" else shlex.quote(path)


def _detect_base(root: Path) -> str:
    """Pick the project's test command."""
    makefile = root / "Makefile"
    if makefile.exists():
        try:
            if any(line.strip().startswith("test:")
                   for line in makefile.read_text(encoding="utf-8").splitlines()):
                return "make test"
        except OSError:
            pass
    package = root / "package.json"
    if package.exists():
        try:
            scripts = json.loads(package.read_text(encoding="utf-8")).get("scripts") or {}
            if isinstance(scripts, dict) and scripts.get("test"):
                return "npm test"
        except (json.JSONDecodeError, OSError):
            pass
    if (root / "go.mod").exists():
        return "go test ./..."
    if (root / "Cargo.toml").exists():
        return "cargo test"
    python_tests = root / "tests"
    tests = [p for p in python_tests.glob("test_*.py")] if python_tests.is_dir() else []
    if tests:
        try:
            source = "\n".join(p.read_text(encoding="utf-8", errors="ignore")
                               for p in tests[:10])
        except OSError:
            source = ""
        # A pytest-style test does not have to import pytest: a module-level
        # ``def test_...`` with plain asserts is enough. Running that through
        # unittest discovers zero tests and exits 5, which used to look like a
        # failed implementation even though every test passed.
        uses_pytest = bool(re.search(
            r"^(?:(?:async )?def test_|import pytest\b|from pytest\b)",
            source, re.MULTILINE))
        uses_unittest = "unittest" in source
        try:
            pytest_module = importlib.util.find_spec("pytest") is not None
        except (ImportError, ValueError):
            pytest_module = False
        pytest_bin = shutil.which("pytest")
        venv = root / ".venv" / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python")
        executable = str(venv) if venv.is_file() else sys.executable
        python = _quote_executable(executable)
        if uses_pytest:
            if venv.is_file():
                # Do not use a global pytest whose interpreter may not have the
                # workspace's dependencies. A missing local runner is blocked.
                return f"{python} -m pytest -q"
            if pytest_module:
                # Python adds the project directory to sys.path in module mode.
                # The pytest console script can fail to import a src-free app.
                return f"{_quote_executable(sys.executable)} -m pytest -q"
            if pytest_bin:
                return "pytest -q"
        if uses_unittest:
            return f"{python} -m unittest discover -s tests -q"
        if pytest_bin:
            return "pytest -q"
        if pytest_module:
            return f"{_quote_executable(sys.executable)} -m pytest -q"
        return ""
    if (root / "pyproject.toml").exists() or (root / "setup.cfg").exists():
        return "pytest -q"
    return ""


def _collection_dependency_hint(root: Path, command: str, output: str) -> str:
    """Recognize missing declared dependencies, not broken project imports."""
    if ("pytest" not in command.lower()
            or not re.search(r"interrupted: .*errors? during collection", output,
                             re.IGNORECASE)
            or re.search(r"\b(?:AssertionError|SyntaxError)\b|^\s*FAILED\s",
                         output, re.MULTILINE)):
        return ""
    modules = set(re.findall(r"ModuleNotFoundError: No module named ['\"]"
                             r"([a-zA-Z0-9_]+)['\"]", output))
    if not modules:
        return ""
    dependencies: list[str] = []
    for name in ("requirements.txt", "requirements-dev.txt", "pyproject.toml"):
        try:
            with (root / name).open(encoding="utf-8") as stream:
                text = stream.read(65_536)
            if name.endswith(".toml"):
                project = tomllib.loads(text).get("project", {})
                if not isinstance(project, dict):
                    continue
                required = project.get("dependencies")
                if isinstance(required, list):
                    dependencies.extend(required)
                optional = project.get("optional-dependencies")
                if isinstance(optional, dict):
                    for group in optional.values():
                        if isinstance(group, list):
                            dependencies.extend(group)
            else:
                dependencies.extend(text.splitlines())
        except (OSError, ValueError):
            continue
    declared = {match[0].lower().replace("-", "_") for entry in dependencies
                if isinstance(entry, str)
                and (match := re.match(r"[A-Za-z0-9_-]+", entry.strip()))}
    if not all(module.lower() in declared and not (root / module).exists()
               and not (root / f"{module}.py").exists()
               and not (root / "src" / module).exists()
               and not (root / "src" / f"{module}.py").exists()
               for module in modules):
        return ""
    return ("Missing declared Python dependencies in the check environment: "
            + ", ".join(sorted(modules)) + ". Use the project environment; "
            "this check did not verify the deliverable.")


def check_command_hint(root: Path, command: str, output: str) -> str:
    """A short diagnosis when the project check command itself is broken.

    This is deliberately narrow: it must not turn a genuine failing test into
    an environment excuse. It only speaks for errors that show the command or
    its discovery arguments are invalid.
    """
    text = str(output or "").lower()
    cmd = str(command or "").lower()
    if "start directory is not importable" in text:
        tests = root / "tests"
        if tests.is_dir() and not (tests / "__init__.py").exists():
            return (
                "The project check command is invalid: `-t .` makes the "
                "unpackaged `tests/` directory unimportable. Remove `-t .` "
                "or use `-t tests`. This is a check-command problem, not an "
                "implementation failure. Do not inspect the standard library.")
        return (
            "The project check command's discovery arguments are invalid. "
            "Fix the check command or report blocked; do not inspect the "
            "standard library.")
    if "no module named pytest" in text or "no module named 'pytest'" in text:
        return (
            "The configured test runner is not installed in the selected "
            "Python. Use the project's existing runner or report blocked; do "
            "not install packages.")
    if ("is not recognized as an internal or external command" in text
            or re.search(r"(?m)^(?:/bin/)?(?:sh|bash|cmd|env): .*"
                         r"(?:command not found|not found|no such file)", text)) \
            and any(token in cmd for token in (
                "make", "pytest", "npm", "go test", "cargo", "unittest",
                "ruff", "mypy")):
        return (
            "The project check command itself is missing or invalid. Fix the "
            "check definition or report blocked; do not inspect files outside "
            "the workspace.")
    return _collection_dependency_hint(root, command, output)


def detect_command(root: Path, configured: str = "") -> str:
    """Test command plus any configured, installed static checks."""
    if configured.strip():
        return configured.strip()
    base = _detect_base(root)
    if not base:
        return ""
    prefix: list[str] = []
    if os.getenv("VERIFY_LINT", "0") in {"0", "false", "no"}:
        return base
    pyproject = root / "pyproject.toml"
    configured_text = ""
    if pyproject.is_file():
        try:
            configured_text = pyproject.read_text(encoding="utf-8")
        except OSError:
            configured_text = ""
    if "[tool.ruff]" in configured_text and shutil.which("ruff"):
        prefix.append("ruff check .")
    if (("[tool.mypy]" in configured_text or (root / "mypy.ini").exists())
            and shutil.which("mypy")):
        prefix.append("mypy .")
    return " && ".join(prefix + [base])


def run(command: str, root: Path, timeout: int = 180,
        max_output: int = 20000, *, cancelled: Callable[[], bool] | None = None,
        sandbox: str = "auto") -> VerifyResult:
    """Run *command* in *root* and return a redacted, truncated result.

    The result separates three questions that a single exit code conflates:

    - did the check run at all (``status``/``infrastructure``),
    - did it accept the workspace (``passed``),
    - what did it print (``output``).

    An exception raised by the harness itself, a missing interpreter, or an
    unavailable sandbox is ``blocked``. A timeout is ``inconclusive`` because
    time may hide either a hang in the project or a slow host. Only a completed
    command with a non-zero exit status is a genuine ``failed`` check.
    """
    verified_at = time.time()
    hint = ""
    try:
        args, shell = command, True
        if sandbox == "required":
            from .sandbox import wrap
            args, mode = wrap(command, root, required=True)
            if mode != "bwrap":
                return VerifyResult(
                    command, 1,
                    "Kernel isolation is required for verification, but "
                    "bubblewrap isolation could not be verified on this host.", False,
                    status="blocked", infrastructure=True,
                    verified_at=verified_at)
            shell = False
        env = sandbox_env()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        completed = run_foreground(args, root, timeout, shell=shell, env=env,
                                   cancelled=cancelled)
        code = completed["exit_code"]
        output = completed["stdout"] + completed["stderr"]
        if completed.get("timed_out"):
            output = f"verification timed out after {timeout}s"
            code = 124
            status, infrastructure = "inconclusive", True
        elif completed.get("cancelled"):
            output, code = "verification cancelled", 130
            status, infrastructure = "cancelled", True
        else:
            status, infrastructure = ("passed" if code == 0 else "failed"), False
            if code != 0:
                hint = (_collection_dependency_hint(root, command, output)
                        or check_command_hint(root, command, output))
                if ("-m pytest" in command and re.search(
                        r"^.+: No module named ['\"]?pytest['\"]?\s*$",
                        output, re.IGNORECASE | re.MULTILINE)):
                    hint = "The selected project Python does not have pytest installed."
                if hint:
                    status, infrastructure = "blocked", True
            # Zero collected tests is a detection or environment mismatch, not
            # evidence the code failed. Python 3.11 unittest exits 0 in this
            # case; 3.14 exits 5. The output is the reliable signal.
            if re.search(r"Ran 0 tests|NO TESTS RAN|no tests ran|no tests collected",
                         output, re.IGNORECASE):
                status, infrastructure = "inconclusive", True
    except Exception as exc:  # noqa: BLE001
        # The check never produced a verdict. Report the real failure class
        # instead of pretending the implementation was rejected.
        output = (f"verification blocked: harness error "
                  f"{type(exc).__name__}: {exc}")
        code = 1
        status, infrastructure = "blocked", True
    output = scrub(output)
    output = output.strip() or "(no output)"
    if len(output) > max_output:
        output = output[:max_output] + "\n… truncated"
    return VerifyResult(command=command, exit_code=code, output=output,
                        passed=status == "passed", status=status,
                        infrastructure=infrastructure,
                        verified_at=verified_at, hint=hint)
