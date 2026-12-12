"""Extract and execute behavioural examples from a specification.

Names alone are a weak acceptance test: `mask_email` can exist and still be
wrong. This module turns literal examples (`mask_email('a@x') == '*@x'`) and
raise clauses (`chunk([1], 0) raises ValueError`) into real probes, executed in
an isolated subprocess. Prose that cannot be turned into a call is reported as
unverifiable rather than silently treated as satisfied.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_COMPARE = r"(?:==|→|->|returns?|should return|must return)"
_EXPECTED = re.compile(
    rf"([A-Za-z_]\w*)\s*\(([^()\n]*)\)\s*{_COMPARE}\s*([^\n;]+)",
    re.IGNORECASE)
_RAISES = re.compile(
    r"([A-Za-z_]\w*)\s*\(([^()\n]*)\)[^\n]{0,60}?"
    r"(?:raises?|must raise|rejects?|must reject|must throw|throws?)\s+"
    r"([A-Za-z_][\w.]*)", re.IGNORECASE)
_RAISES_REVERSED = re.compile(
    r"(?:raises?|must raise|rejects?|must reject|must throw|throws?)\s+"
    r"([A-Za-z_][\w.]*)[^\n]{0,40}?([A-Za-z_]\w*)\s*\(([^()\n]*)\)",
    re.IGNORECASE)


@dataclass(frozen=True)
class Probe:
    function: str
    args: tuple
    expect: object = None
    raises: str = ""
    source: str = ""

    def describe(self) -> str:
        call = f"{self.function}({', '.join(map(repr, self.args))})"
        if self.raises:
            return f"{call} raises {self.raises}"
        return f"{call} == {self.expect!r}"


def _literal(text: str):
    value = text.strip().strip("`").strip().rstrip(".,;:")
    lowered = value.lower()
    if lowered in {"true", "false", "none", "null"}:
        return {"true": True, "false": False, "none": None,
                "null": None}[lowered]
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError, TypeError, MemoryError):
        return _MISSING
    if isinstance(parsed, (str, int, float, bool, type(None), list, tuple, dict, set)):
        if isinstance(parsed, (set, tuple)):
            parsed = list(parsed) if not isinstance(parsed, tuple) else list(parsed)
        return parsed
    return _MISSING


class _Missing:
    pass


_MISSING = _Missing()


def _args(text: str):
    try:
        parsed = ast.literal_eval("[" + text + "]") if text.strip() else []
    except (ValueError, SyntaxError, TypeError, MemoryError):
        return None
    return tuple(parsed) if isinstance(parsed, (list, tuple)) else None


def extract(text: str) -> list[Probe]:
    """Find every literal behavioural example in *text*."""
    probes: list[Probe] = []
    seen: set[tuple] = set()

    def add(function: str, args: str, expect=_MISSING, raises: str = "") -> None:
        values = _args(args)
        if values is None or not function:
            return
        if expect is _MISSING and not raises:
            return
        key = (function, tuple(map(repr, values)), repr(expect), raises)
        if key in seen:
            return
        seen.add(key)
        probes.append(Probe(function, values,
                            None if expect is _MISSING else expect,
                            raises, args))

    for line in text.splitlines():
        for match in _EXPECTED.finditer(line):
            expected = _literal(match.group(3))
            add(match.group(1), match.group(2), expect=expected)
        for match in _RAISES.finditer(line):
            add(match.group(1), match.group(2), raises=match.group(3))
        for match in _RAISES_REVERSED.finditer(line):
            add(match.group(2), match.group(3), raises=match.group(1))
    return probes


_SKIP_PARTS = {".git", ".venv", "venv", "node_modules", "site-packages",
               "build", "dist", ".tox", ".mypy_cache", ".pytest_cache",
               "__pycache__"}


def _module_for(workdir: Path, function: str) -> Path | None:
    for path in sorted(workdir.rglob("*.py")):
        try:
            parts = set(path.relative_to(workdir).parts)
        except ValueError:
            continue
        if parts & _SKIP_PARTS or "tests" in parts or path.name.startswith("test_"):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except (SyntaxError, OSError):
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and \
                    node.name == function:
                return path
    return None


_SCRIPT = '''
import importlib.util, json, sys
path, specs = sys.argv[1], json.loads(sys.argv[2])
spec = importlib.util.spec_from_file_location("probe_target", path)
module = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(module)
except Exception as exc:
    print(json.dumps({"load_error": f"{type(exc).__name__}: {exc}"}))
    raise SystemExit(0)
out = []
for item in specs:
    fn = getattr(module, item["function"], None)
    if fn is None:
        out.append({"ok": None, "detail": "function missing"})
        continue
    try:
        result = fn(*item["args"])
    except Exception as exc:
        wanted = item.get("raises") or ""
        ok = bool(wanted) and type(exc).__name__ == wanted.split(".")[-1]
        out.append({"ok": ok, "detail": f"raised {type(exc).__name__}: {exc}"})
        continue
    if item.get("raises"):
        out.append({"ok": False, "detail": f"did not raise {item['raises']}"})
    else:
        ok = result == item["expect"]
        out.append({"ok": ok, "detail": f"returned {result!r}"})
print(json.dumps({"results": out}))
'''


def run(workdir: Path, probes: list[Probe], timeout: int = 15) -> list[dict]:
    """Execute probes against the implementation; [] when not runnable."""
    grouped: dict[str, list[Probe]] = {}
    for probe in probes:
        grouped.setdefault(probe.function, []).append(probe)
    results: list[dict] = []
    for function, items in grouped.items():
        path = _module_for(workdir, function)
        if path is None:
            results.extend({"ok": None, "detail": "function not implemented",
                            "probe": item.describe()} for item in items)
            continue
        specs = [{"function": item.function, "args": list(item.args),
                  "expect": item.expect, "raises": item.raises} for item in items]
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                         encoding="utf-8") as stream:
            stream.write(_SCRIPT)
            script = stream.name
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-P", script, str(path),
                 json.dumps(specs, default=str)],
                cwd=workdir, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                env={"PATH": os.environ.get("PATH", ""),
                     "PYTHONIOENCODING": "utf-8"})
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise RuntimeError(f"behaviour probe failed to run: {exc}") from exc
        finally:
            try:
                os.unlink(script)
            except OSError:
                pass
        try:
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError) as exc:
            raise RuntimeError(
                f"behaviour probe produced no JSON: "
                f"{(proc.stderr or proc.stdout)[-300:]}") from exc
        if "load_error" in payload:
            results.append({"ok": False, "detail": payload["load_error"],
                            "probe": function})
            continue
        for item, outcome in zip(items, payload.get("results") or []):
            outcome["probe"] = item.describe()
            results.append(outcome)
    return results
