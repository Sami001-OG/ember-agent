"""Plugin-style hooks with lifecycle events, shell handlers and timeouts."""


from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import importlib.util
import inspect
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from .safety import safe_env
from .tools.processes import terminate_group


Hook = Callable[..., Any]

EVENTS = {
    "session_start", "session_end", "pre_llm_call", "post_llm_call",
    "pre_tool_call", "post_tool_call", "before_compaction",
    "after_compaction", "agent_end",
}


class HookBus:
    def __init__(self, directory: Path | None = None, timeout: int = 10) -> None:
        self.directory = directory
        self.timeout = timeout
        self.handlers: dict[str, list[Hook]] = {event: [] for event in EVENTS}
        self.shell_hooks: dict[str, list[tuple[list[str], int]]] = {
            event: [] for event in EVENTS}
        self.loaded: list[str] = []
        self._threads: list[threading.Thread] = []
        if directory and directory.is_dir():
            self.load(directory)

    # ------------------------------------------------------------------ #
    def load(self, directory: Path) -> None:
        for path in sorted(directory.glob("*.py")):
            if path.name.startswith("_"):
                continue
            spec = importlib.util.spec_from_file_location(
                f"ember_hook_{path.stem}", path)
            if not spec or not spec.loader:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            try:
                spec.loader.exec_module(module)
            except Exception as exc:  # noqa: BLE001
                logger.debug("swallowed exception", exc_info=exc)
                continue
            self.loaded.append(path.name)
            for event in EVENTS:
                handler = getattr(module, event, None)
                if callable(handler):
                    self.handlers[event].append(handler)
        manifest = directory / "hooks.json"
        if manifest.exists():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                for item in data.get("hooks", []) if isinstance(data, dict) else data:
                    if not isinstance(item, dict):
                        continue
                    event = str(item.get("event") or "")
                    command = item.get("command") or []
                    if event not in EVENTS or not command:
                        continue
                    argv = command if isinstance(command, list) else str(command).split()
                    self.shell_hooks[event].append(
                        (argv, int(item.get("timeout") or self.timeout)))
            except (json.JSONDecodeError, OSError, TypeError, ValueError):
                pass

    # ------------------------------------------------------------------ #
    def close(self, timeout: float = 2.0) -> None:
        for thread in list(self._threads):
            if thread.is_alive():
                thread.join(timeout=timeout)
        self._threads.clear()

    def emit(self, event: str, payload: dict[str, Any] | None = None,
             ctx: Any = None) -> list[dict[str, Any]]:
        if event not in EVENTS:
            return []
        payload = payload or {}
        results: list[dict[str, Any]] = []

        def run_handler(handler: Hook) -> None:
            box: dict[str, Any] = {}
            done = threading.Event()

            def target() -> None:
                try:
                    try:
                        arity = len(inspect.signature(handler).parameters)
                    except (TypeError, ValueError):
                        arity = 2
                    if arity >= 3 and event == "pre_tool_call":
                        box["value"] = handler(ctx, payload.get("name", ""),
                                               dict(payload.get("args") or {}))
                    elif arity >= 3 and event == "post_tool_call":
                        box["value"] = handler(ctx, payload.get("name", ""),
                                               dict(payload.get("args") or {}),
                                               str(payload.get("result") or ""))
                    elif arity >= 2:
                        box["value"] = handler(ctx, payload) if ctx is not None else handler(payload)
                    else:
                        box["value"] = handler(payload)
                except Exception as exc:  # noqa: BLE001
                    box["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    done.set()

            thread = threading.Thread(target=target, daemon=True)
            self._threads.append(thread)
            self._threads = self._threads[-32:]
            thread.start()
            if not done.wait(self.timeout):
                box["error"] = f"hook timed out after {self.timeout}s"
            results.append(box)

        for handler in list(self.handlers[event]):
            run_handler(handler)
        for argv, timeout in list(self.shell_hooks[event]):
            box: dict[str, Any] = {}
            done = threading.Event()

            def shell_target(argv=argv, timeout=timeout) -> None:
                try:
                    # Hooks are trusted local code, but a shell hook has no
                    # reason to inherit provider keys or other secrets.
                    env = safe_env()
                    env["EMBER_HOOK_EVENT"] = event
                    with subprocess.Popen(
                        argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=env,
                        start_new_session=True,
                    ) as proc:
                        try:
                            stdout, stderr = proc.communicate(
                                json.dumps(payload, ensure_ascii=False), timeout=timeout)
                        except subprocess.TimeoutExpired:
                            terminate_group(proc, grace=0.1)
                            raise
                        if proc.returncode:
                            box["error"] = f"hook exited {proc.returncode}: {stderr[:200]}"
                        elif stdout.strip():
                            box["value"] = json.loads(stdout)
                except Exception as exc:  # noqa: BLE001
                    box["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    done.set()

            thread = threading.Thread(target=shell_target, daemon=True)
            self._threads.append(thread)
            self._threads = self._threads[-32:]
            thread.start()
            if not done.wait(timeout):
                box["error"] = f"shell hook timed out after {timeout}s"
            results.append(box)
        return results

    # ------------------------------------------------------------------ #
    def before(self, ctx: Any, name: str, args: dict[str, Any]) -> dict[str, Any] | None:
        """Compatibility wrapper for pre_tool_call."""
        results = self.emit("pre_tool_call", {"name": name, "args": args}, ctx)
        merged = dict(args)
        for result in results:
            if result.get("error"):
                # A timed-out or failed pre-tool hook must not approve the
                # original arguments by default.
                return {"error": str(result.get("error"))}
            value = result.get("value")
            if not isinstance(value, dict):
                continue
            if value.get("block"):
                return {"error": str(value.get("reason") or "blocked by hook")}
            if isinstance(value.get("args"), dict):
                merged.update(value["args"])
            elif isinstance(value, dict):
                merged.update({k: v for k, v in value.items()
                               if k not in {"block", "reason", "result"}})
        return merged

    def after(self, ctx: Any, name: str, args: dict[str, Any], result: str) -> str:
        """Compatibility wrapper for post_tool_call."""
        results = self.emit("post_tool_call",
                            {"name": name, "args": args, "result": result}, ctx)
        for item in results:
            value = item.get("value")
            if isinstance(value, dict) and isinstance(value.get("result"), str):
                result = value["result"]
        return result
