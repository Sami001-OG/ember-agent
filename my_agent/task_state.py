"""Structured, incremental task state persisted in SQLite.

Keeps the nine fields the agent needs to resume work without replaying the
whole conversation: objective, completed, pending, decisions, constraints,
files, execution, errors and verification results. Updates are field-scoped —
the summary is never regenerated from scratch after every operation.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

FIELDS = ("objective", "completed", "pending", "decisions", "constraints",
          "files", "execution", "errors", "verification")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS task_state (
    session TEXT NOT NULL,
    field TEXT NOT NULL,
    value TEXT NOT NULL,
    updated REAL NOT NULL,
    PRIMARY KEY (session, field)
)
"""
MAX_ITEMS = 40


class TaskState:
    def __init__(self, db_path: Path, session_id: str) -> None:
        self.db_path = db_path
        self.session = session_id
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(_SCHEMA)

    @staticmethod
    def delete_session(db_path: Path, session_id: str) -> None:
        """Drop a deleted session's private task state, if present."""
        if not Path(db_path).exists():
            return
        try:
            with closing(sqlite3.connect(db_path, timeout=5)) as conn:
                with conn:
                    conn.execute("DELETE FROM task_state WHERE session=?", (session_id,))
        except sqlite3.Error:
            pass

    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=5)
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass
        return conn

    def update(self, field: str, value: str, append: bool = False) -> None:
        if field not in FIELDS:
            raise ValueError(f"unknown task state field: {field}")
        text = str(value or "").strip()
        if not text:
            with closing(self._connect()) as conn:
                with conn:
                    conn.execute(
                        "DELETE FROM task_state WHERE session=? AND field=?",
                        (self.session, field))
            return
        with closing(self._connect()) as conn:
            with conn:
                if append:
                    row = conn.execute(
                        "SELECT value FROM task_state WHERE session=? AND field=?",
                        (self.session, field)).fetchone()
                    items: list[str] = []
                    if row:
                        try:
                            parsed = json.loads(row[0])
                            items = (list(parsed) if isinstance(parsed, list)
                                     else [str(parsed)])
                        except (json.JSONDecodeError, TypeError):
                            items = [row[0]]
                    if text not in items:
                        items.append(text[:400])
                    items = items[-MAX_ITEMS:]
                    payload = json.dumps(items, ensure_ascii=False)
                else:
                    payload = text[:2000]
                conn.execute(
                    "INSERT OR REPLACE INTO task_state VALUES (?,?,?,?)",
                    (self.session, field, payload, time.time()))

    def get(self, field: str) -> Any:
        if field not in FIELDS:
            return ""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT value FROM task_state WHERE session=? AND field=?",
                (self.session, field)).fetchone()
        if not row:
            return [] if field not in {"objective", "execution", "verification"} else ""
        list_fields = {"completed", "pending", "decisions", "constraints",
                       "files", "errors"}
        try:
            parsed = json.loads(row[0])
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except (json.JSONDecodeError, TypeError):
            pass
        if field in list_fields:
            return [row[0]]
        return row[0]

    def snapshot(self) -> dict[str, Any]:
        return {field: self.get(field) for field in FIELDS}

    def clear(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.execute("DELETE FROM task_state WHERE session=?", (self.session,))

    def context(self, limit: int = 1400, *, fields: tuple[str, ...] = FIELDS,
                compact: bool = False) -> str:
        lines: list[str] = []
        used = 0
        item_limit, per_item = ((8, 400) if not compact
                                else (5, 240))
        for field in fields:
            value = self.get(field)
            if not value:
                continue
            if isinstance(value, list):
                rendered = "; ".join(str(item) for item in value[-item_limit:])
            else:
                rendered = str(value)[:per_item]
            rendered = " ".join(rendered.split())
            if not rendered:
                continue
            line = f"- {field}: {rendered[:per_item]}"
            if compact and used + len(line) + 1 > limit:
                break
            lines.append(line)
            used += len(line) + 1
        text = "\n".join(lines)
        return text[:limit]
