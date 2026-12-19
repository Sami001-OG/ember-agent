"""Lightweight persistent memory (facts) with keyword search."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .tools.common import atomic_write_text, preserve_corrupt


class Memory:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.items: list[dict[str, str]] = []
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                self.items = loaded if isinstance(loaded, list) else []
            except (json.JSONDecodeError, OSError):
                preserve_corrupt(path)
                self.items = []

    def save(self) -> None:
        atomic_write_text(self.path, json.dumps(self.items, ensure_ascii=False, indent=2))

    def add(self, text: str, category: str = "fact") -> str:
        item = {
            "id": uuid.uuid4().hex[:8],
            "text": text,
            "category": category,
            "created": datetime.now(timezone.utc).isoformat(),
        }
        self.items.append(item)
        self.save()
        return item["id"]

    def search(self, query: str, limit: int = 6) -> list[dict[str, str]]:
        words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
        scored = []
        for item in self.items:
            text = item["text"].lower()
            score = sum(1 for word in words if word in text)
            if score:
                scored.append((score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:limit]]

    def remove(self, item_id: str) -> bool:
        before = len(self.items)
        self.items = [i for i in self.items if i["id"] != item_id]
        self.save()
        return len(self.items) < before

    def list(self, limit: int = 20) -> list[dict[str, str]]:
        return self.items[-limit:]

    def context(self, query: str = "", limit: int = 5) -> str:
        items = self.search(query, limit) if query else self.list(limit)
        if not items:
            return ""
        # Keep the selected set but render it in storage order so score-order
        # changes between queries reuse the same prompt prefix.
        selected = {id(item) for item in items}
        items = [item for item in self.items if id(item) in selected]
        return "\n".join(f"- [{i['category']}] {i['text']}" for i in items)
