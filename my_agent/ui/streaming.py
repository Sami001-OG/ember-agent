"""State and frame pacing for the live answer preview.

The graph can stream an accepted answer prefix separately from provisional
text.  ``LiveAnswer`` keeps both, bounds the preview buffer separately from
the rendered window, and optionally paces newly revealed
characters over a frame timer.  The rate is measured from incoming character
arrivals (a tokens-per-second proxy); an explicit ``tokens_per_second`` hint
from ``answer_segment`` calibrates the rate between requests.
"""

from __future__ import annotations

import math
import time
from typing import Any

PREVIEW_LIMIT = 16_000
FRAME_INTERVAL = 1 / 30

_CHARS_PER_TOKEN = 4.0
_DEFAULT_CHARS_PER_SECOND = 240.0
_MIN_CHARS_PER_SECOND = 20.0
_MAX_CHARS_PER_SECOND = 20_000.0
# Small test/replay replies stay immediate; longer live prose is paced.
_SMOOTH_MIN_CHARS = 120
_INITIAL_REVEAL_CHARS = 16
# Keep a single large burst from taking seconds to uncover.
_BURST_REVEAL_SECONDS = 1.0
_MAX_REVEAL_SECONDS = 2.0
# Ignore timer-less bursts from the same instant when measuring arrival rate.
_MIN_SAMPLE_SECONDS = 0.005


def _finite_positive(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        return 0.0
    return number


class LiveAnswer:
    """Accepted prefix + provisional tail with optional smooth reveal."""

    def __init__(self, limit: int = PREVIEW_LIMIT) -> None:
        self.limit = max(1, int(limit))
        self.accepted = ""
        self.tail = ""
        self.revealed = 0
        self.rate = 0.0
        self._last_event_at: float | None = None
        self._last_frame_at: float | None = None
        self._carry = 0.0

    def preview(self) -> str:
        """Return the exact text the live row may show (capped preview)."""
        if len(self.accepted) >= self.limit:
            return self.accepted[: self.limit]
        room = self.limit - len(self.accepted)
        return self.accepted + self.tail[:room]

    target_text = preview

    def visible_text(self) -> str:
        target = self.preview()
        shown = max(0, min(self.revealed, len(target)))
        return target[:shown]

    @property
    def animating(self) -> bool:
        return self.revealed < len(self.preview())

    def clear(self) -> None:
        self.accepted = ""
        self.tail = ""
        self.revealed = 0
        self.rate = 0.0
        self._last_event_at = None
        self._last_frame_at = None
        self._carry = 0.0

    def flush(self) -> bool:
        """Reveal the complete target immediately (final/cleanup path)."""
        target_len = len(self.preview())
        changed = self.revealed < target_len
        self.revealed = target_len
        self._last_frame_at = None
        self._carry = 0.0
        return changed

    def accept_segment(
        self,
        text: str,
        *,
        now: float | None = None,
        tps: Any = None,
        smooth: bool = False,
    ) -> bool:
        """Replace the accepted prefix with cumulative raw ``text``."""
        old_preview = self.preview()
        old_visible = self.visible_text()
        old_len = len(old_preview)
        was_animating = self.revealed < old_len
        self.accepted = str(text or "")[:self.limit]
        # A cumulative accepted prefix supersedes any provisional tail.
        self.tail = ""
        self._transition(
            old_preview, old_len, was_animating,
            now=now, tps=tps, smooth=smooth,
        )
        return (self.preview() != old_preview
                or self.visible_text() != old_visible)

    def append_tail(
        self,
        piece: str,
        *,
        now: float | None = None,
        tps: Any = None,
        smooth: bool = False,
    ) -> bool:
        """Append provisional delta text after the accepted prefix."""
        piece = str(piece or "")
        if not piece:
            return False
        old_preview = self.preview()
        old_visible = self.visible_text()
        old_len = len(old_preview)
        was_animating = self.revealed < old_len
        room = self.limit - min(len(self.accepted), self.limit)
        if room > 0:
            self.tail = (self.tail + piece)[:room]
        else:
            self.tail = ""
        self._transition(
            old_preview, old_len, was_animating,
            now=now, tps=tps, smooth=smooth,
        )
        return (self.preview() != old_preview
                or self.visible_text() != old_visible)

    def rollback_tail(self) -> bool:
        """Discard only the provisional tail, preserving accepted prefix."""
        return self.drop_tail()

    def drop_tail(self) -> bool:
        old_preview = self.preview()
        old_visible = self.visible_text()
        self.tail = ""
        target_len = len(self.preview())
        if self.revealed > target_len:
            self.revealed = target_len
        if self.revealed >= target_len:
            self._last_frame_at = None
            self._carry = 0.0
        return (self.preview() != old_preview
                or self.visible_text() != old_visible)

    def advance(self, now: float | None = None, *, smooth: bool = True) -> bool:
        """Advance one frame; return whether visible text grew."""
        if not smooth:
            return self.flush()
        target_len = len(self.preview())
        if self.revealed >= target_len:
            self._last_frame_at = None
            self._carry = 0.0
            return False
        current = time.monotonic() if now is None else float(now)
        if self._last_frame_at is None:
            dt = FRAME_INTERVAL
        else:
            dt = current - self._last_frame_at
        self._last_frame_at = current
        if dt <= 0:
            return False
        rate = self.rate if self.rate > 0 else _DEFAULT_CHARS_PER_SECOND
        self._carry += rate * dt
        step = int(self._carry)
        if step <= 0:
            return False
        self._carry -= step
        old_len = self.revealed
        self.revealed = min(target_len, self.revealed + step)
        if self.revealed >= target_len:
            self._last_frame_at = None
            self._carry = 0.0
        return self.revealed != old_len

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _observe(self, added: int, now: float | None, tps: Any) -> None:
        hint = _finite_positive(tps) * _CHARS_PER_TOKEN
        if added <= 0 and not hint:
            return
        current = time.monotonic() if now is None else float(now)
        dt = (None if self._last_event_at is None
              else current - self._last_event_at)
        self._last_event_at = current
        if hint:
            self.rate = 0.5 * (self.rate + hint) if self.rate else hint
        elif dt is not None and dt >= _MIN_SAMPLE_SECONDS:
            instant = added / dt
            if self.rate <= 0:
                self.rate = instant
            else:
                self.rate = 0.65 * self.rate + 0.35 * instant
        elif self.rate <= 0:
            # A burst without elapsed time still matters; keep it bounded.
            self.rate = max(
                _DEFAULT_CHARS_PER_SECOND,
                added / _BURST_REVEAL_SECONDS,
            )
        if self.rate <= 0:
            self.rate = _DEFAULT_CHARS_PER_SECOND
        # A huge accepted segment should reveal progressively, not crawl.
        minimum = max(added, len(self.preview()) - self.revealed) / _MAX_REVEAL_SECONDS
        self.rate = min(
            _MAX_CHARS_PER_SECOND,
            max(_MIN_CHARS_PER_SECOND, self.rate, minimum),
        )

    def _transition(
        self,
        old_preview: str,
        old_len: int,
        was_animating: bool,
        *,
        now: float | None,
        tps: Any,
        smooth: bool,
    ) -> None:
        new_preview = self.preview()
        new_len = len(new_preview)
        current = time.monotonic() if now is None else float(now)
        replaced = not new_preview.startswith(old_preview)
        if not replaced:
            added = max(0, new_len - old_len)
        else:
            added = new_len if new_len > old_len else 0
        self._observe(added, current, tps)
        if new_len == 0:
            self.revealed = 0
            self._last_frame_at = None
            self._carry = 0.0
            return
        if not smooth:
            self.revealed = new_len
            self._last_frame_at = None
            self._carry = 0.0
            return
        if was_animating:
            self.revealed = min(self.revealed, new_len)
            if self.revealed < new_len and self._last_frame_at is None:
                self._last_frame_at = current
            elif self.revealed >= new_len:
                self._last_frame_at = None
                self._carry = 0.0
            return
        should_animate = (
            new_len > _SMOOTH_MIN_CHARS or added > _SMOOTH_MIN_CHARS
        )
        if not should_animate:
            self.revealed = new_len
            self._last_frame_at = None
            self._carry = 0.0
            return
        if old_len == 0 or replaced:
            frame_budget = int(
                (self.rate or _DEFAULT_CHARS_PER_SECOND) * FRAME_INTERVAL
            )
            self.revealed = min(
                new_len,
                max(1, min(_INITIAL_REVEAL_CHARS, frame_budget or 1)),
            )
        else:
            # Keep an already visible prefix on screen and pace only the rest.
            self.revealed = min(self.revealed, old_len, new_len)
        self._last_frame_at = current
        self._carry = 0.0
