"""Task list used by the agent for planning and progress tracking."""

from __future__ import annotations

import uuid
from dataclasses import dataclass


@dataclass
class Task:
    id: str
    text: str
    status: str = "pending"  # pending | in_progress | done | cancelled


class TodoList:
    def __init__(self) -> None:
        self.tasks: list[Task] = []

    def set(self, items: list[str]) -> str:
        self.tasks = [Task(id=f"t{i + 1}", text=text) for i, text in enumerate(items)]
        return self.render()

    def add(self, text: str) -> str:
        self.tasks.append(Task(id=f"t{uuid.uuid4().hex[:4]}", text=text))
        return self.render()

    def update(self, task_id: str, status: str, text: str | None = None) -> str:
        for task in self.tasks:
            if task.id == task_id:
                task.status = status
                if text:
                    task.text = text
                return self.render()
        raise ValueError(f"No task with id {task_id}")

    def as_dict(self) -> list[dict[str, str]]:
        return [{"id": task.id, "text": task.text, "status": task.status}
                for task in self.tasks]

    def load(self, rows: list[dict[str, str]] | None) -> None:
        self.tasks = [Task(id=str(row.get("id") or f"t{i + 1}"),
                           text=str(row.get("text") or ""),
                           status=str(row.get("status") or "pending"))
                      for i, row in enumerate(rows or [])]

    def clear(self) -> str:
        self.tasks = []
        return "Task list cleared."

    def render(self) -> str:
        if not self.tasks:
            return "No tasks yet."
        icons = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]", "cancelled": "[-]"}
        lines = [f"{icons.get(t.status, '[?]')} {t.id}: {t.text}" for t in self.tasks]
        done = sum(1 for t in self.tasks if t.status == "done")
        lines.append(f"Progress: {done}/{len(self.tasks)} done")
        return "\n".join(lines)

    def context(self) -> str:
        if not self.tasks:
            return ""
        return "Current plan:\n" + self.render()
