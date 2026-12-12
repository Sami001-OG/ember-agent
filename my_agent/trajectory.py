"""Full execution traces plus a deterministic analyser.

Every model call and tool call is appended as JSONL next to the session. Traces
are best-effort: a tracing failure must never break the agent.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .safety import scrub
from .session import Session


class TraceRecorder:
    def __init__(self, session_dir: Path, session_id: str, enabled: bool = True,
                 max_bytes: int = 5_000_000, notify=None) -> None:
        self.enabled = bool(enabled)
        self.path = Path(session_dir) / f"{session_id}.trace.jsonl"
        self.started = time.monotonic()
        self.model_calls = 0
        self.tool_calls = 0
        self.errors = 0
        self.max_bytes = max(1024, int(max_bytes))
        self.rotations = 0
        self.notice = ""
        self._notify = notify

    def _rotate(self) -> None:
        previous = self.path.with_name(self.path.name + ".1")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                previous.unlink()
            except OSError:
                pass
            self.path.rename(previous)
        except OSError:
            # Rotation is best-effort; never break the agent turn.
            return
        self.rotations += 1
        self.notice = (f"trace rotated at {self.max_bytes // 1_000_000} MB "
                       f"(previous kept as {previous.name})")
        if self._notify is not None:
            try:
                self._notify(self.notice)
            except Exception:  # noqa: BLE001
                pass

    def _write(self, row: dict[str, Any]) -> None:
        if not self.enabled:
            return
        row.setdefault("ts", round(time.time(), 4))
        row.setdefault("elapsed", round(time.monotonic() - self.started, 3))
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists() and self.path.stat().st_size >= self.max_bytes:
                self._rotate()
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False,
                                        default=str)[:20_000] + "\n")
            try:
                import os
                os.chmod(self.path, 0o600)
            except OSError:
                pass
        except OSError:
            self.enabled = False

    def model(self, step: int, prompt_tokens: int, usage: dict,
              duration: float, retries: int = 0, tool_calls: int = 0,
              content_chars: int = 0, *, prefix_changed: bool | None = None,
              request_profile: dict | None = None, phase: str = "work",
              finish_reason: str = "") -> None:
        self.model_calls += 1
        row = {"type": "model", "step": step, "duration": round(duration, 3),
               "prompt_tokens": int(prompt_tokens),
               "usage": {k: v for k, v in (usage or {}).items()
                         if isinstance(v, (int, float))},
               "retries": int(retries), "tool_calls": int(tool_calls),
               "content_chars": int(content_chars)}
        if phase != "work":
            row["phase"] = phase
        if finish_reason:
            row["finish_reason"] = finish_reason
        if prefix_changed is not None:
            row["prefix_changed"] = prefix_changed
        if isinstance(request_profile, dict):
            row["request_cache"] = request_profile
        self._write(row)

    def compaction(self, step: int, report: dict[str, Any]) -> None:
        self._write({"type": "compaction", "step": step, **{
            key: report[key] for key in (
                "offloaded", "collapsed", "summarized", "trimmed", "compacted_calls")
            if key in report
        }})

    def interrupted(self, step: int, snapshots: list[dict], failed_retries: int) -> None:
        self._write({"type": "model_interrupted", "step": step,
                     "attempts": len(snapshots), "failed_retries": failed_retries,
                     "known_usage": [{k: v for k, v in usage.items()
                                      if isinstance(v, (int, float))}
                                      for usage in snapshots]})

    def provider_attempts(self, step: int, attempts: list[dict]) -> None:
        for item in attempts:
            self._write({"type": "provider_attempt", "step": step,
                         **{name: item[name] for name in (
                             "attempt", "kind", "status", "seconds", "stream_reason")}})

    def tool(self, step: int, name: str, args: dict, result: str,
             duration: float, ok: bool) -> None:
        self.tool_calls += 1
        if not ok:
            self.errors += 1
        self._write({"type": "tool", "step": step, "name": name,
                     "duration": round(duration, 3), "ok": bool(ok),
                     "args": _brief(args), "result_chars": len(result or ""),
                     "result": (result or "")[:400]})

    def finish(self, outcome: str, final: str, *, verification: str = "",
               stop_reason: str = "") -> None:
        self._write({"type": "finish", "outcome": outcome, "verification": verification,
                     "model_calls": self.model_calls,
                     "tool_calls": self.tool_calls, "errors": self.errors,
                     "final_chars": len(final or ""), "stop_reason": stop_reason,
                     "detail": scrub(str(final or ""))[:500]})


def _brief(args: dict, limit: int = 400) -> dict:
    out: dict[str, Any] = {}
    for key, value in (args or {}).items():
        text = value if isinstance(value, (int, float, bool)) else scrub(str(value))
        if isinstance(text, str) and len(text) > 200:
            text = text[:200] + "..."
        out[str(key)] = text
    return dict(list(out.items())[:12])


def analyze(path: Path) -> dict[str, Any]:
    """Summarise a trace: calls, retries, repeats, files and failures."""
    rows: list[dict] = []
    if not Path(path).exists():
        return {"error": f"no trace at {path}"}
    previous = Path(str(path) + ".1")
    sources = [previous, Path(path)] if previous.exists() else [Path(path)]
    for source in sources:
        try:
            lines = source.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    models = [row for row in rows if row.get("type") == "model"]
    tools = [row for row in rows if row.get("type") == "tool"]
    names = Counter(str(row.get("name")) for row in tools)
    signatures = Counter(
        f"{row.get('name')}:{json.dumps(row.get('args') or {}, sort_keys=True)}"
        for row in tools)
    files = sorted({str((row.get("args") or {}).get("path"))
                    for row in tools
                    if str(row.get("name")) in {"write_file", "patch", "apply_patch",
                                                "read_file"}
                    and (row.get("args") or {}).get("path")})
    finish = next((row for row in reversed(rows)
                   if row.get("type") == "finish"), {})
    auxiliary_failures = [index for index, row in enumerate(models)
                          if row.get("phase") == "session_title"
                          and row.get("finish_reason") == "error"]
    measured_models = [row for index, row in enumerate(models)
                       if index not in set(auxiliary_failures)]
    usage = [row.get("usage") or {} for row in measured_models]
    phases: dict[str, list[dict]] = {}
    for row, record in zip(measured_models, usage):
        phases.setdefault(row.get("phase") or "work", []).append(record)
    interrupted = [row for row in rows if row.get("type") == "model_interrupted"]
    interrupted_attempts = sum(int(row.get("attempts", 0)) for row in interrupted)
    def total(key: str, records: list[dict] = usage) -> int | float | None:
        # Don't replace absent provider measurements with local estimates.
        if interrupted_attempts or not records or not all(key in record for record in records):
            return None
        if key == "provider_cost_usd":
            return sum(float(record[key]) for record in records)
        return sum(int(record[key]) for record in records)

    usage_keys = ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens")
    work = phases.get("work", [])
    maintenance = [record for phase, records in phases.items() if phase != "work"
                   for record in records]
    cache_groups = {"first_work": work[:1], "later_work": work[1:],
                    "maintenance": maintenance}
    return {
        "path": str(path),
        "usage": {key: total(key) for key in usage_keys},
        "auxiliary_failures": len(auxiliary_failures),
        "provider_cost_usd": total("provider_cost_usd"),
        "phases": {phase: {"calls": len(records),
                           "usage": {key: total(key, records) for key in usage_keys}}
                   for phase, records in phases.items()},
        "cache_groups": {group: {"calls": len(records), **{
            key: total(key, records) for key in ("prompt_tokens", "cached_tokens")}}
                         for group, records in cache_groups.items()},
        "model_finish_reasons": dict(Counter(row["finish_reason"] for row in models
                                             if row.get("finish_reason"))),
        "stop_reason": finish.get("stop_reason", ""),
        "verification": finish.get("verification") or None,
        "events": len(rows),
        "model_calls": len(models),
        "prefix_changes": sum(row.get("prefix_changed") is True for row in models),
        "prefix_observations": sum(isinstance(row.get("prefix_changed"), bool)
                                   for row in models),
        "compactions": sum(row.get("type") == "compaction" for row in rows),
        "tool_calls": len(tools),
        "tool_result_chars": sum(int(row.get("result_chars") or 0) for row in tools),
        "tool_errors": sum(1 for row in tools if not row.get("ok")),
        "retries": (sum(int(row.get("retries") or 0) for row in models)
                    + sum(int(row.get("failed_retries") or 0) for row in interrupted)),
        "interrupted_attempts": interrupted_attempts,
        "repeated_calls": sum(count - 1 for count in signatures.values()
                              if count > 1),
        "tools": dict(names.most_common(12)),
        "files": files[:30],
        "verify_runs": names.get("verify", 0),
        "verify_failures": sum(1 for row in tools
                               if row.get("name") == "verify" and not row.get("ok")),
        "model_seconds": round(sum(float(row.get("duration") or 0)
                                   for row in models), 3),
        "tool_seconds": round(sum(float(row.get("duration") or 0)
                                  for row in tools), 3),
        "outcome": finish.get("outcome", ""),
    }


def export(session: Session, path: Path, redact: bool = True) -> int:
    """Write the session as one ShareGPT conversation; return message count."""
    turns: list[dict[str, Any]] = []
    for message in session.messages:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "tool":
            content = f"[tool result] {content}"
        elif role == "assistant" and message.get("tool_calls"):
            calls = ", ".join(
                (call.get("function") or {}).get("name", "tool")
                for call in message["tool_calls"])
            content = f"{content}\n[tool calls: {calls}]".strip()
        if not str(content).strip():
            continue
        turns.append({"from": "human" if role == "user" else "gpt",
                      "value": scrub(str(content)) if redact else str(content)})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([{"conversations": turns}], ensure_ascii=False,
                               indent=2), encoding="utf-8")
    return len(turns)
