"""Lazy/virtualized Markdown and bounded live-preview widgets for the TUI.

Long settled answers stay exact in ``Markdown.source`` but only the Markdown
blocks near the transcript viewport are materialized.  Off-screen chunks are
represented by lightweight fixed-height placeholders, so settling or replaying
a 20k-100k character answer never builds thousands of widgets on the UI
thread.  Scrolling materializes the chunks that come into view and releases
the ones that leave it.

The live preview keeps one complete renderable/plain value for compatibility
with existing inspection helpers, but only lays out a small rolling tail of
the streamed text.  Updating a frame therefore never re-wraps the full
preview buffer.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from markdown_it import MarkdownIt
from rich.cells import cell_len
from rich.text import Text
from textual.content import Content
from textual.widgets import Markdown, Static
from textual.containers import Vertical

logger = logging.getLogger(__name__)

# Above this size an answer is chunked and virtualized.  Shorter answers keep
# Textual's normal Markdown rendering path (including every block widget).
LAZY_MARKDOWN_CHARS = 2_500
# Chunk packing limits: enough text for a useful screenful, few enough chunks
# that placeholder/layout work stays bounded, while blocks inside a chunk are
# materialized incrementally within a small per-frame time budget.
CHUNK_TARGET_MIN = 900
CHUNK_TARGET_MAX = 1_400
CHUNK_MAX_CHARS = CHUNK_TARGET_MIN
CHUNK_MAX_GROUPS = 48
CHUNK_MAX_LINES = 64
SPAN_SPLIT_CHARS = 700
LIST_SPLIT_CHARS = 450
MATERIALIZE_BUDGET_SECONDS = 0.012
PLACEHOLDER_MOUNT_BATCH = 32

# The live row shows at most this many wrapped lines in the terminal.  The
# public compatibility string (render().plain) still reflects the old
# PREVIEW_LIMIT window so copy/inspection behavior and tests stay stable.
LIVE_VIEWPORT_LINES = 12
LIVE_MIN_VIEWPORT_CHARS = 360
LIVE_MAX_VIEWPORT_CHARS = 1_400
FALLBACK_PLAIN_CHARS = 1_200


def estimate_markdown_lines(source: str, width: int) -> int:
    """Cheap line-count estimate for a Markdown chunk (matches block flow)."""
    width = max(8, int(width or 40))
    total = 0
    in_fence = False
    for raw in source.splitlines() or [""]:
        line = raw.rstrip("\r\n")
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            total += 1
            in_fence = not in_fence
            continue
        if not line:
            if in_fence:
                total += 1
            continue
        cells = cell_len(line)
        total += max(1, math.ceil(cells / width))
    return max(1, total)


_LIST_ITEM_RE = re.compile(r"^(\s*)(?:[-*+]|\d+[.)])\s+")


def _split_long_line(line: str, limit: int) -> list[str]:
    if len(line) <= limit:
        return [line]
    return [line[i:i + limit] for i in range(0, len(line), limit)]


def _split_lines_by_chars(lines: list[str], limit: int) -> list[str]:
    pieces: list[str] = []
    current: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal current, size
        if current:
            pieces.append("".join(current))
        current = []
        size = 0

    for raw in lines:
        line = raw if raw.endswith(("\n", "\r")) else raw + "\n"
        if len(line) > limit:
            flush()
            for part in _split_long_line(line.rstrip("\r\n"), limit):
                pieces.append(part + "\n")
            continue
        if current and size + len(line) > limit:
            flush()
        current.append(line)
        size += len(line)
    flush()
    return pieces or [""]


def _split_fence_span(lines: list[str], limit: int) -> list[str] | None:
    """Split a huge fenced code block into re-fenced display chunks."""
    first_index = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first_index is None:
        return None
    opening = lines[first_index].rstrip("\r\n")
    match = re.match(r"^(\s*)(`{3,}|~{3,})(.*)$", opening)
    if not match:
        return None
    fence_char = match.group(2)[0]
    fence_len = len(match.group(2))
    close_re = re.compile(
        rf"^\s*{re.escape(fence_char)}{{{fence_len},}}\s*$")
    last_index = None
    for i in range(len(lines) - 1, first_index, -1):
        if close_re.match(lines[i].rstrip("\r\n")):
            last_index = i
            break
    if last_index is None:
        # Unterminated fence: still keep each displayed chunk valid.
        body = lines[first_index + 1:]
        closing = match.group(1) + fence_char * fence_len + "\n"
    else:
        body = lines[first_index + 1:last_index]
        closing = lines[last_index]
        if not closing.endswith(("\n", "\r")):
            closing += "\n"
    body_pieces = _split_lines_by_chars(body, max(120, limit - len(opening) - 8))
    opening_line = opening + "\n"
    return [opening_line + piece + closing for piece in body_pieces]


def _split_list_span(lines: list[str], limit: int) -> list[str] | None:
    """Split a huge list at item boundaries when possible.

    Only list blocks that actually begin with a list item are split this way;
    otherwise leading prose would be lost when a paragraph happens to contain
    list-like continuation lines.
    """
    first_index = next(
        (i for i, line in enumerate(lines) if line.strip()), None)
    if first_index is None:
        return None
    first_item = _LIST_ITEM_RE.match(lines[first_index])
    if first_item is None:
        return None
    prefix = "".join(lines[:first_index])
    base_indent = len(first_item.group(1))
    items: list[list[str]] = []
    current: list[str] = []
    for line in lines[first_index:]:
        item = _LIST_ITEM_RE.match(line)
        if item and len(item.group(1)) <= base_indent:
            if current:
                items.append(current)
            current = [line]
        else:
            if current:
                current.append(line)
            else:
                current = [line]
    if current:
        items.append(current)
    if len(items) < 2:
        return None
    pieces: list[str] = []
    current = []
    size = 0
    for item in items:
        item_text = "".join(item)
        if len(item_text) > limit:
            if current:
                pieces.append("".join(current))
                current, size = [], 0
            # A single oversized item still needs hard wrapping to bound a chunk.
            for part in _split_lines_by_chars(item, limit):
                pieces.append(part)
            continue
        if current and size + len(item_text) > limit:
            pieces.append("".join(current))
            current, size = [], 0
        current.append(item_text)
        size += len(item_text)
    if current:
        pieces.append("".join(current))
    if pieces and prefix:
        pieces[0] = prefix + pieces[0]
    return pieces or None


def _split_span(lines: list[str], limit: int = CHUNK_MAX_CHARS) -> list[str]:
    """Split one oversized top-level Markdown block into bounded sources."""
    limit = min(int(limit), SPAN_SPLIT_CHARS)
    text = "".join(lines)
    if len(text) <= limit and len(lines) <= CHUNK_MAX_LINES:
        return [text]
    fenced = _split_fence_span(lines, limit)
    if fenced:
        return fenced
    listed = _split_list_span(lines, min(limit, LIST_SPLIT_CHARS))
    if listed:
        return listed
    return _split_lines_by_chars(lines, limit)


def _parse_source(source: str,
                  parser_factory: Callable[[], MarkdownIt] | None = None) -> list[Any]:
    parser = MarkdownIt("gfm-like") if parser_factory is None else parser_factory()
    return parser.parse(source)


def _group_tokens(tokens: list[Any]) -> list[list[Any]]:
    """Group a flat markdown-it token stream into top-level blocks."""
    groups: list[list[Any]] = []
    current: list[Any] = []
    depth = 0
    for token in tokens:
        nesting = int(getattr(token, "nesting", 0) or 0)
        if depth == 0 and nesting >= 0 and token.type != "inline":
            current = []
        current.append(token)
        if nesting == 1:
            depth += 1
        elif nesting == -1:
            depth = max(0, depth - 1)
        if depth == 0 and (nesting == -1 or (nesting == 0
                                             and token.type != "inline")):
            if current:
                groups.append(current)
                current = []
    if current:
        groups.append(current)
    return groups


def split_markdown_chunks(
    source: str,
    *,
    parser_factory: Callable[[], MarkdownIt] | None = None,
    limit: int | None = None,
) -> list[str]:
    """Split a long Markdown document into complete, bounded display chunks.

    Top-level block line spans come from the same markdown-it parser Textual
    uses.  Normal blocks are packed into small groups; an oversized paragraph,
    list, or fence is subdivided at safe display boundaries.  The concatenation
    is for display only — the widget retains ``source`` verbatim.
    """
    if not source:
        return [""]
    if limit is None:
        limit = max(
            CHUNK_TARGET_MIN,
            min(CHUNK_TARGET_MAX, len(source) // 24),
        )
    lines = source.splitlines(keepends=True)
    if not lines:
        return [source]
    try:
        tokens = _parse_source(source, parser_factory)
    except Exception as exc:  # noqa: BLE001
        logger.debug("markdown structure parse failed", exc_info=exc)
        return _split_lines_by_chars(lines, limit)

    spans: list[tuple[int, int]] = []
    depth = 0
    start_line: int | None = None
    end_line: int | None = None
    line_cursor = 0
    for token in tokens:
        nesting = int(getattr(token, "nesting", 0) or 0)
        token_map = getattr(token, "map", None)
        if depth == 0 and nesting >= 0 and token.type != "inline":
            if token_map and len(token_map) >= 2:
                start_line, end_line = int(token_map[0]), int(token_map[1])
            else:
                start_line, end_line = line_cursor, line_cursor + 1
            if nesting == 0:
                spans.append((start_line, end_line))
                line_cursor = max(line_cursor, end_line)
                start_line = end_line = None
        if nesting == 1:
            depth += 1
        elif nesting == -1:
            depth = max(0, depth - 1)
            if depth == 0 and start_line is not None:
                if token_map and len(token_map) >= 2:
                    end_line = max(end_line or 0, int(token_map[1]))
                spans.append((start_line, end_line or start_line + 1))
                line_cursor = max(line_cursor, end_line or start_line + 1)
                start_line = end_line = None
        if token.type in {"fence", "code_block", "hr", "html_block"}:
            if token_map and len(token_map) >= 2:
                line_cursor = max(line_cursor, int(token_map[1]))
    if depth and start_line is not None:
        spans.append((start_line, end_line or len(lines)))

    total_lines = len(lines)
    cleaned: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        start = max(0, min(start, total_lines))
        end = max(start, min(end, total_lines))
        if end <= start:
            continue
        if cleaned and start < cleaned[-1][1]:
            start = cleaned[-1][1]
        if end > start:
            cleaned.append((start, end))
    if not cleaned:
        cleaned = [(0, total_lines)]

    chunks: list[str] = []
    pending_start = 0
    pending_end = 0
    pending_chars = 0
    pending_groups = 0

    def flush_pending() -> None:
        nonlocal pending_start, pending_chars, pending_groups
        if pending_groups:
            chunks.append("".join(lines[pending_start:pending_end]))
        pending_start = pending_end
        pending_chars = 0
        pending_groups = 0

    for index, (start, end) in enumerate(cleaned):
        span_lines = lines[start:end]
        span_text = "".join(span_lines)
        if index == 0 and start > 0:
            # Attach leading blank lines to the first chunk.
            pending_start = 0
            start = 0
            span_lines = lines[start:end]
            span_text = "".join(span_lines)
        oversized = (len(span_text) > limit
                     or len(span_lines) > CHUNK_MAX_LINES)
        if oversized:
            flush_pending()
            sub_sources = _split_span(span_lines, limit)
            for sub in sub_sources:
                if sub:
                    chunks.append(sub)
            pending_start = end
            pending_end = end
            continue
        if pending_groups and (
                pending_chars + len(span_text) > limit
                or pending_groups >= CHUNK_MAX_GROUPS):
            flush_pending()
        if not pending_groups:
            pending_start = pending_end
        pending_groups += 1
        pending_chars += len(span_text)
        pending_end = end

    # Include any trailing source lines in the final chunk rather than losing
    # them from the display.
    if cleaned:
        last_end = cleaned[-1][1]
        if pending_groups and last_end >= pending_end:
            pending_end = total_lines
        elif not pending_groups and last_end < total_lines:
            pending_start = last_end
            pending_end = total_lines
            pending_groups = 1
    flush_pending()
    if not chunks:
        chunks = _split_lines_by_chars(lines, limit)
    return chunks


def fallback_plain_text(source: str, limit: int = FALLBACK_PLAIN_CHARS) -> str:
    """Bounded plain-text view used when Markdown parsing/mounting fails."""
    source = str(source or "")
    if limit < 40:
        limit = 40
    if len(source) <= limit:
        return source
    head = max(20, (limit * 2) // 3)
    tail = max(20, limit - head)
    return source[:head] + "\n…\n" + source[-tail:]


@dataclass
class _Chunk:
    source: str
    estimate: int
    container: Any
    materialized: bool = False
    busy: bool = False
    started: bool = False
    failed: bool = False
    pending: list[list[Any]] = field(default_factory=list)


class VirtualChunk(Vertical):
    """One bounded Markdown chunk; fixed-height while it is off-screen."""

    DEFAULT_CSS = """
    VirtualChunk {
        width: 1fr;
        height: auto;
    }
    """

    def __init__(self, lines: int) -> None:
        super().__init__(classes="md-chunk")
        self.estimated_lines = lines
        self.styles.height = max(1, int(lines))


class LazyMarkdown(Markdown):
    """Markdown widget that virtualizes long answers around the viewport."""

    def __init__(self, markdown: str | None = None, **kwargs: Any) -> None:
        self._virtual_mode = False
        self._chunks: list[_Chunk] = []
        self._generation = 0
        self._chunk_width = 0
        self._sync_scheduled = False
        self._sync_task: asyncio.Task[None] | None = None
        self._layout_sync_screen: Any = None
        self._op_lock = asyncio.Lock()
        super().__init__(markdown, **kwargs)

    def _cancel_sync(self) -> None:
        task = self._sync_task
        self._sync_task = None
        self._sync_scheduled = False
        if task is not None and not task.done():
            task.cancel()

    def _plain_fallback_static(self, text: str, classes: str) -> Static:
        widget = Static(Text(fallback_plain_text(text)),
                        classes=classes, markup=False)
        try:
            widget.styles.width = "1fr"
        except Exception:  # noqa: BLE001
            pass
        return widget

    async def _mount_update_fallback(self, markdown: str) -> None:
        """Show a bounded plain-text preview when virtual setup fails."""
        try:
            self._cancel_sync()
        except Exception:  # noqa: BLE001
            pass
        self._virtual_mode = False
        self._chunks = []
        self._markdown = markdown
        self._table_of_contents = None
        try:
            self._last_parsed_line = len(markdown.splitlines())
        except Exception:  # noqa: BLE001
            self._last_parsed_line = 0
        try:
            if self.children:
                await self.remove_children()
        except Exception as exc:  # noqa: BLE001
            logger.debug("markdown fallback cleanup failed", exc_info=exc)
        try:
            await self.mount(self._plain_fallback_static(
                markdown, "answer-fallback"))
        except Exception as exc:  # noqa: BLE001
            logger.debug("markdown update fallback mount failed", exc_info=exc)
        try:
            self.post_message(
                Markdown.TableOfContentsUpdated(self, []).set_sender(self)
            )
            self.refresh(layout=True)
        except Exception:  # noqa: BLE001
            pass

    async def update(self, markdown: str) -> None:
        markdown = str(markdown or "")
        if len(markdown) <= LAZY_MARKDOWN_CHARS:
            self._cancel_sync()
            try:
                # Base Markdown.update owns its lock and mounts blocks normally.
                self._theme = self.app.theme
                self._generation += 1
                self._virtual_mode = False
                self._chunks = []
                self._table_of_contents = None
                if self.children:
                    await self.remove_children()
                await super().update(markdown)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.debug("markdown update failed; using plain fallback",
                             exc_info=exc)
                await self._mount_update_fallback(markdown)
            return
        try:
            self._cancel_sync()
            async with self.lock:
                self._theme = self.app.theme
                self._generation += 1
                generation = self._generation
                self._table_of_contents = None
                self._virtual_mode = True
                if self.children:
                    await self.remove_children()
                chunks = await asyncio.to_thread(
                    split_markdown_chunks,
                    markdown,
                    parser_factory=self._parser_factory,
                )
                if generation != self._generation:
                    return
                width = self._estimate_width()
                self._chunk_width = width
                endpoints = [VirtualChunk(estimate_markdown_lines(src, width))
                             for src in chunks]
                self._chunks = [
                    _Chunk(source=src, estimate=widget.estimated_lines,
                           container=widget)
                    for src, widget in zip(chunks, endpoints)
                ]
                # Mount lightweight fixed-height placeholders in small
                # batches so even a 100k answer never does one giant mount.
                for start in range(0, len(endpoints), PLACEHOLDER_MOUNT_BATCH):
                    await self.mount_all(
                        endpoints[start:start + PLACEHOLDER_MOUNT_BATCH])
                    await asyncio.sleep(0)
                if generation != self._generation:
                    return
                # Materialize the first visible group(s) before exposing the
                # settled answer so the first visible frame has real Markdown
                # rather than a blank placeholder.
                initial = self._initial_chunk_index()
                if 0 <= initial < len(self._chunks):
                    await self._materialize(initial)
                if generation != self._generation:
                    return
                self._markdown = markdown
                self._last_parsed_line = len(markdown.splitlines())
                self.post_message(
                    Markdown.TableOfContentsUpdated(self, []).set_sender(self)
                )
                self.schedule_sync()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("lazy markdown update failed; using plain fallback",
                         exc_info=exc)
            await self._mount_update_fallback(markdown)

    def on_mount(self) -> None:
        self._subscribe_layout_sync()

    def _subscribe_layout_sync(self) -> None:
        try:
            screen = self.screen
            signal = getattr(screen, "screen_layout_refresh_signal", None)
        except Exception as exc:  # noqa: BLE001
            logger.debug("layout refresh signal unavailable", exc_info=exc)
            return
        if signal is None or self._layout_sync_screen is screen:
            return
        self._unsubscribe_layout_sync()
        try:
            signal.subscribe(self, self._on_screen_layout_refresh)
            self._layout_sync_screen = screen
        except Exception as exc:  # noqa: BLE001
            logger.debug("layout refresh subscription failed", exc_info=exc)

    def _unsubscribe_layout_sync(self) -> None:
        screen = self._layout_sync_screen
        self._layout_sync_screen = None
        if screen is None:
            return
        try:
            signal = getattr(screen, "screen_layout_refresh_signal", None)
            if signal is not None:
                signal.unsubscribe(self)
        except Exception as exc:  # noqa: BLE001
            logger.debug("layout refresh unsubscription failed", exc_info=exc)

    def _on_screen_layout_refresh(self, _screen: Any = None) -> None:
        # Scrolling or resizing changes where this widget sits in its viewport
        # after the scroll callback itself has already run.  Resync once the
        # layout (and therefore chunk regions) has settled.
        if self._virtual_mode and self.is_mounted:
            self.schedule_sync()

    def on_unmount(self) -> None:
        self._unsubscribe_layout_sync()
        task = self._sync_task
        self._sync_task = None
        if task is not None and not task.done():
            task.cancel()

    def _keep_follow(self) -> None:
        try:
            view = self.app._view()
            if getattr(view, "following", False):
                view.follow_end()
        except Exception:  # noqa: BLE001
            pass

    def _initial_chunk_index(self) -> int:
        if not self._chunks:
            return -1
        try:
            view = self.app._view()
        except Exception:
            view = None
        if view is None:
            return len(self._chunks) - 1
        near_end = (
            bool(getattr(view, "following", True))
            or getattr(view, "scroll_y", 0) >= max(
                0, getattr(view, "max_scroll_y", 0) - 2)
        )
        # If the reader is scrolled away, don't eagerly materialize a chunk
        # for an answer that may be off-screen; the post-layout sync will
        # load it only if it is actually visible.
        return len(self._chunks) - 1 if near_end else -1

    def _estimate_width(self) -> int:
        try:
            width = self.content_size.width or self.size.width
        except Exception:
            width = 0
        if not width:
            try:
                width = max(20, self.app.size.width - 10)
            except Exception:
                width = 40
        return max(8, int(width))

    # ------------------------------------------------------------------ #
    # Virtualization
    # ------------------------------------------------------------------ #
    def schedule_sync(self) -> None:
        if not self._virtual_mode or self._sync_scheduled:
            return
        if not self.is_mounted:
            return
        self._sync_scheduled = True
        self.call_after_refresh(self._start_sync)

    def _start_sync(self) -> None:
        self._sync_scheduled = False
        if not self._virtual_mode or not self.is_mounted:
            return
        if self._sync_task is not None and not self._sync_task.done():
            self._sync_scheduled = True
            self.call_after_refresh(self._start_sync)
            return
        try:
            self._sync_task = asyncio.create_task(self._sync_loop())
        except RuntimeError as exc:  # no loop (shutdown/test teardown)
            logger.debug("lazy markdown sync unavailable", exc_info=exc)
            self._sync_task = None

    def _visible_indices(self) -> list[int]:
        if not self._chunks:
            return []
        view = None
        try:
            view = self.app._view()
        except Exception:
            view = None
        last = len(self._chunks) - 1
        if view is None or view.size.height <= 0 or self.region.height <= 0:
            return [last] if view is None or getattr(
                view, "following", True) else [0]
        top = view.region.y
        bottom = view.region.y + view.region.height
        # Fully off-screen answers keep no chunks materialized.
        if self.region.bottom <= top or self.region.y >= bottom:
            return []
        center = (top + bottom) / 2
        following = bool(getattr(view, "following", True))
        matches: list[tuple[float, int]] = []
        for index, chunk in enumerate(self._chunks):
            region = chunk.container.region
            if region.height <= 0:
                continue
            if region.bottom > top and region.y < bottom:
                distance = abs((region.y + region.bottom) / 2 - center)
                matches.append((distance, index))
        if matches:
            matches.sort()
            # Every chunk genuinely overlapping the viewport is materialized;
            # tall terminals can show more than the old fixed four-chunk cap.
            indices = [index for _, index in matches]
            if not following or last in indices:
                return indices
            # While following output, stale geometry from before the follow
            # scroll must not materialize the top of the answer.
        if following:
            # Bottom-anchored window (robust before/after layout shifts).
            remaining = max(1, view.region.height)
            tail_indices: list[int] = []
            for index in range(last, -1, -1):
                if index >= len(self._chunks):
                    continue
                chunk = self._chunks[index]
                if chunk.materialized and chunk.container.region.height > 0:
                    height = chunk.container.region.height
                else:
                    height = max(1, chunk.estimate)
                tail_indices.append(index)
                remaining -= height
                if remaining <= 0:
                    break
            return tail_indices or [last]
        # Layout regions may be temporarily stale while scrolling; infer the
        # chunk from cumulative estimates so scrolling still progresses.
        near_end = (
            following
            or view.scroll_y >= max(0, view.max_scroll_y - 2)
        )
        offset = 0
        offsets: list[tuple[int, int]] = []
        for chunk in self._chunks:
            height = max(1, chunk.estimate)
            offsets.append((offset, offset + height))
            offset += height
        scroll_top = max(0.0, float(view.region.y) - float(self.region.y))
        scroll_bottom = scroll_top + max(1, view.region.height)
        fallback = [
            index for index, (start, end) in enumerate(offsets)
            if end > scroll_top and start < scroll_bottom
        ]
        if not matches and near_end:
            fallback = [last]
        if not fallback:
            fallback = [last if near_end else 0]
        return fallback

    async def _sync_loop(self) -> None:
        # One materialize/dematerialize action per refresh so Textual can
        # settle layout before the next visibility decision.
        acted = False
        try:
            async with self._op_lock:
                if not self.is_mounted or not self._virtual_mode:
                    return
                desired = self._visible_indices()
                pending = [
                    index for index in desired
                    if index < len(self._chunks)
                    and not self._chunks[index].materialized
                    and not self._chunks[index].busy
                ]
                if pending:
                    await self._materialize(pending[0])
                    acted = True
                    return
                keep = set(desired)
                for index in desired:
                    keep.add(index - 1)
                    keep.add(index + 1)
                extras = [
                    index for index, chunk in enumerate(self._chunks)
                    if (chunk.materialized or chunk.started)
                    and index not in keep
                ]
                if extras:
                    await self._dematerialize(extras[0])
                    acted = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("lazy markdown sync failed", exc_info=exc)
        finally:
            self._sync_task = None
            if acted and self.is_mounted and self._virtual_mode:
                self.call_after_refresh(self.schedule_sync)

    async def _materialize_fallback(self, chunk: _Chunk) -> None:
        """Render one failed chunk as bounded plain text, without retries."""
        try:
            if chunk.container.children:
                await chunk.container.remove_children()
        except Exception as exc:  # noqa: BLE001
            logger.debug("markdown chunk fallback cleanup failed", exc_info=exc)
        try:
            widget = self._plain_fallback_static(
                chunk.source, "md-fallback")
            await chunk.container.mount(widget)
            chunk.container.styles.height = "auto"
        except Exception as exc:  # noqa: BLE001
            logger.debug("markdown chunk fallback mount failed", exc_info=exc)
            try:
                chunk.container.styles.height = chunk.estimate
            except Exception:  # noqa: BLE001
                pass
        finally:
            chunk.pending = []
            chunk.started = False
            chunk.failed = True
            chunk.materialized = True
            self.call_after_refresh(self._keep_follow)

    async def _materialize(self, index: int) -> None:
        chunk = self._chunks[index]
        if chunk.materialized or chunk.busy:
            return
        chunk.busy = True
        try:
            if chunk.failed:
                await self._materialize_fallback(chunk)
                return
            if not chunk.started:
                tokens = await asyncio.to_thread(
                    _parse_source, chunk.source, self._parser_factory)
                if not self.is_attached or not chunk.container.is_attached:
                    return
                chunk.pending = _group_tokens(tokens)
                chunk.started = True
            budget_start = time.perf_counter()
            while chunk.pending:
                group_tokens = chunk.pending[0]
                blocks = list(self._parse_markdown(group_tokens))
                if blocks:
                    await chunk.container.mount_all(blocks)
                chunk.pending.pop(0)
                if not chunk.pending:
                    break
                if time.perf_counter() - budget_start >= MATERIALIZE_BUDGET_SECONDS:
                    break
            if not chunk.pending:
                chunk.container.styles.height = "auto"
                chunk.materialized = True
                chunk.started = False
                self.call_after_refresh(self._keep_follow)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("markdown chunk materialize failed; using plain fallback",
                         exc_info=exc)
            await self._materialize_fallback(chunk)
        finally:
            chunk.busy = False

    async def _dematerialize(self, index: int) -> None:
        chunk = self._chunks[index]
        if not (chunk.materialized or chunk.started):
            return
        try:
            if chunk.materialized:
                region = chunk.container.region
                if region.height > 0:
                    chunk.estimate = max(1, int(region.height))
            if chunk.container.children:
                await chunk.container.remove_children()
            chunk.container.styles.height = chunk.estimate
            chunk.materialized = False
            chunk.started = False
            chunk.pending = []
            self.call_after_refresh(self._keep_follow)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("markdown chunk dematerialize failed", exc_info=exc)

    def on_resize(self, event: Any) -> None:
        if not self._virtual_mode:
            return
        width = self._estimate_width()
        if width == self._chunk_width:
            return
        self._chunk_width = width
        for chunk in self._chunks:
            if not chunk.materialized:
                estimate = estimate_markdown_lines(chunk.source, width)
                if estimate != chunk.estimate:
                    chunk.estimate = estimate
                    chunk.container.styles.height = estimate
        self.call_after_refresh(self._keep_follow)
        self.schedule_sync()


class _PreviewRenderable:
    """Thin render bridge: full ``.plain`` for tests, bounded Visual for layout."""

    def __init__(self, plain: str, content: Content) -> None:
        self.plain = plain
        self._content = content

    def visualize(self) -> Content:
        return self._content


class LivePreview(Static):
    """Streaming preview whose layout/render cost is bounded by a tail window."""

    def __init__(self, *args: Any, classes: str = "stream", **kwargs: Any) -> None:
        kwargs.setdefault("markup", False)
        if not args:
            args = ("",)
        super().__init__(*args, classes=classes, **kwargs)
        self._full_plain = ""
        self._display_plain = ""
        self._renderable = _PreviewRenderable("", Content(""))
        self._display_height = 0

    @property
    def content(self) -> str:
        """Compatibility content used by transcript inspection helpers."""
        return self._full_plain

    def update_preview(self, visible: str, cursor_style: str,
                       *, width: int = 0) -> None:
        prefix = "…\n" if len(visible) > 16_000 else ""
        base = visible[-16_000:] if len(visible) > 16_000 else visible
        full_base = prefix + base
        self._full_plain = full_base + "▍"
        view_width = max(16, int(width or 40))
        try:
            layout_width = (
                self.content_size.width
                or (self.size.width if self.size.width > 0 else 0)
                or max(8, view_width - 6)
            )
        except Exception:
            layout_width = max(8, view_width - 6)
        layout_width = max(8, int(layout_width))
        max_chars = max(
            LIVE_MIN_VIEWPORT_CHARS,
            min(LIVE_MAX_VIEWPORT_CHARS, layout_width * LIVE_VIEWPORT_LINES),
        )
        if len(full_base) > max_chars:
            tail = full_base[-max_chars:]
            newline = tail.find("\n")
            if 0 <= newline < len(tail) - 1:
                tail = tail[newline + 1:]
            display_base = "…\n" + tail
        else:
            display_base = full_base
        if display_base == self._display_plain and self._renderable.plain == self._full_plain:
            return
        self._display_plain = display_base
        text = Text(display_base)
        text.append("▍", style=cursor_style)
        try:
            content = Content.from_rich_text(text, console=self.app.console)
        except Exception:
            content = Content(text.plain)
        self._renderable = _PreviewRenderable(self._full_plain, content)
        # Layout only when the wrapped row height actually changes.  Most
        # streamed deltas slide within the same bounded tail height and only
        # need a repaint, avoiding a full-screen layout pass per frame.
        try:
            new_height = content.get_height(self.styles, max(1, layout_width))
        except Exception:
            new_height = -1
        needs_layout = (
            self._display_height == 0
            or new_height < 0
            or new_height != self._display_height
        )
        if new_height > 0:
            self._display_height = new_height
        self.refresh(layout=needs_layout)

    def render(self) -> Any:
        return self._renderable

    def update(self, content: Any = "", *, layout: bool = True) -> None:
        """Fallback for callers that pass plain text/Text to a stream row."""
        if isinstance(content, Text):
            visible = content.plain
            if visible.endswith("▍"):
                visible = visible[:-1]
            style = ""
            for span in content.spans:
                if str(span.style):
                    style = str(span.style)
        else:
            visible = str(content)
            if visible.endswith("▍"):
                visible = visible[:-1]
            style = ""
        self.update_preview(visible, style)
