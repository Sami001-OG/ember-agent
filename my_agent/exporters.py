"""Session export formats: JSON, JSONL, Markdown and standalone HTML."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from .safety import scrub
from .session import Session


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_value(item) for key, item in value.items()}
    return value


def _messages(session: Session, do_redact: bool) -> list[dict[str, Any]]:
    rows = []
    for message in session.messages:
        item = dict(message)
        if do_redact:
            item["content"] = scrub(str(item.get("content") or ""))
            if "reasoning" in item:
                item["reasoning"] = scrub(str(item.get("reasoning") or ""))
            calls = []
            for call in item.get("tool_calls") or []:
                call = dict(call)
                function = dict(call.get("function") or {})
                function["arguments"] = scrub(str(function.get("arguments") or ""))
                call["function"] = function
                calls.append(call)
            if calls:
                item["tool_calls"] = calls
        rows.append(item)
    return rows


def _receipts(session: Session, do_redact: bool) -> list[dict[str, Any]]:
    rows = session.ui_turns()
    return [_redact_value(row) for row in rows] if do_redact else rows


def export_json(session: Session, path: Path, do_redact: bool = False) -> int:
    payload = {
        "id": session.id,
        "title": scrub(session.title) if do_redact else session.title,
        "created": session.created, "updated": session.updated,
        "messages": _messages(session, do_redact),
        "turns": _receipts(session, do_redact),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(payload["messages"])


def _fence(text: str, language: str = "text") -> str:
    """Fence text with one more backtick than its longest run."""
    runs = [len(match) for match in re.findall(r"`+", str(text or ""))]
    marker = "`" * max(3, (max(runs) + 1) if runs else 3)
    return f"{marker}{language}\n{str(text or '').rstrip()}\n{marker}"


def _tool_names(messages: list[dict[str, Any]]) -> dict[str, str]:
    names: dict[str, str] = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            call_id = str(call.get("id") or "")
            name = str((call.get("function") or {}).get("name") or "")
            if call_id and name:
                names[call_id] = name
    return names


def _pretty_args(raw: Any) -> str:
    try:
        return json.dumps(json.loads(str(raw or "")), ensure_ascii=False, indent=2)
    except (TypeError, ValueError, RecursionError):
        return str(raw or "")


def export_markdown(session: Session, path: Path, do_redact: bool = False) -> int:
    title = scrub(session.title) if do_redact else session.title
    lines = [f"# {title or 'Session'} ({session.id})", ""]
    messages = _messages(session, do_redact)
    names = _tool_names(messages)
    for message in messages:
        role = message.get("role", "unknown")
        content = str(message.get("content") or "")
        if role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            name = names.get(call_id, "")
            label = f"tool: {name}" if name else "tool"
            suffix = f" ({call_id})" if call_id else ""
            lines.extend([f"## {label}{suffix}", ""])
            lines.extend([_fence(content), ""])
            continue
        lines.extend([f"## {role}", ""])
        reasoning = str(message.get("reasoning") or "")
        if reasoning:
            lines.extend(["### Reasoning", "", _fence(reasoning), ""])
        calls = message.get("tool_calls") or []
        if calls:
            lines.extend(["### Tool calls", ""])
            for call in calls:
                function = call.get("function") or {}
                name = function.get("name") or "tool"
                call_id = str(call.get("id") or "")
                suffix = f" (`{call_id}`)" if call_id else ""
                lines.extend([f"- `{name}`{suffix}", "",
                              _fence(_pretty_args(function.get("arguments")), "json"), ""])
        if content:
            lines.extend([content, ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return len(messages)


def export_html(session: Session, path: Path, do_redact: bool = False) -> int:
    cards = []
    messages = _messages(session, do_redact)
    for message in messages:
        role = html.escape(str(message.get("role", "unknown")))
        parts = []
        reasoning = str(message.get("reasoning") or "")
        if reasoning:
            parts.append("<details><summary>Reasoning</summary>"
                         f"<pre>{html.escape(reasoning)}</pre></details>")
        content = str(message.get("content") or "")
        if content:
            content_html = html.escape(content).replace("\n", "<br>")
            parts.append(f"<div>{content_html}</div>")
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            name = html.escape(str(function.get("name") or "tool"))
            args = _pretty_args(function.get("arguments"))
            parts.append(f"<details><summary>Tool call · {name}</summary>"
                         f"<pre>{html.escape(args)}</pre></details>")
        cards.append(f'<div class="msg {role}"><b>{role}</b>{"".join(parts)}</div>')
    title_text = (scrub(session.title) if do_redact else session.title) or "Session"
    document = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title_text or session.id)}</title>"
        "<style>body{font:14px system-ui;background:#151413;color:#e9e5dc;"
        "max-width:900px;margin:2rem auto;padding:0 1rem}"
        ".msg{border-left:3px solid #e08a63;padding:.5rem 1rem;margin:1rem 0;"
        "background:#232120}.user{border-color:#86a9c9}.tool{opacity:.75}"
        "pre{white-space:pre-wrap;word-break:break-word}"
        "summary{cursor:pointer;opacity:.8}</style></head><body>"
        f"<h1>{html.escape(title_text)}</h1>"
        f"<p>{html.escape(session.id)}</p>{''.join(cards)}</body></html>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    return len(messages)


def export_jsonl(session: Session, path: Path, do_redact: bool = False) -> int:
    """One JSON object per line, ideal for another agent or a stream reader."""
    rows: list[dict[str, Any]] = [{
        "type": "session", "id": session.id,
        "title": scrub(session.title) if do_redact else session.title,
        "created": session.created, "updated": session.updated,
    }]
    messages = _messages(session, do_redact)
    names = _tool_names(messages)
    for message in messages:
        row = {"type": "message", **message}
        if row.get("role") == "tool":
            row["name"] = names.get(str(row.get("tool_call_id") or ""), "")
        rows.append(row)
    for receipt in _receipts(session, do_redact):
        rows.append({"type": "turn", **receipt})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                    encoding="utf-8")
    return len(rows)


EXPORTERS = {
    "json": export_json,
    "jsonl": export_jsonl,
    "md": export_markdown,
    "html": export_html,
}
