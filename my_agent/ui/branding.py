"""Cell-aligned Ember wordmark with smaller variants for compact terminals."""

from __future__ import annotations

import json
from math import sin, tau

from rich.style import Style
from rich.text import Text


# The original Ember flame, kept for historical screenshots and exports.
LANDING_LOGO_JSON = (
    r"          ▄\n"
    r"          ██▄\n"
    r"         ████\n"
    r"        █████\n"
    r"       ██████\n"
    r"      ███████ ▄\n"
    r"   ▄ ██████████\n"
    r"   █████████████\n"
    r"  ██████▀███████\n"
    r"  █████   ██████\n"
    r"  ████     █████\n"
    r"   ███  ▄  ████\n"
    r"    ▀█ ▄█▄ █▀\n"
    r"       ▀▀▀"
)
LANDING_LOGO = json.loads('"' + LANDING_LOGO_JSON + '"').splitlines()

# Each row is one pixel high. Two rows share a terminal cell, so the logo
# uses nearly-square pixels instead of stretching each glyph vertically.
_EMBER = (
    "........b......",
    ".......ab......",
    "......abb......",
    ".....abbc..a...",
    ".....abccb.b...",
    "...a.abbccbb...",
    "...abccdccbba..",
    "..abbcddedcba..",
    "..abcdeeedcba..",
    "...abcdeedcba..",
    "....bcdeedba...",
    "......bcc......",
)
_SMALL_EMBER = (
    "...b...",
    "..ab...",
    "..bca..",
    ".abdcb.",
    ".bdeca.",
    "..cdc..",
)
_LETTERS = {
    "E": ("wwwwww", "ww....", "ww....", "wwwww.", "ww....", "ww....", "wwwwww"),
    "M": ("w....w", "ww..ww", "wwwwww", "wwwwww", "ww..ww", "ww..ww", "ww..ww"),
    "B": ("wwwww.", "ww..ww", "ww..ww", "wwwww.", "ww..ww", "ww..ww", "wwwww."),
    "R": ("wwwww.", "ww..ww", "ww..ww", "wwwww.", "ww.ww.", "ww..ww", "ww...w"),
}
_WORDMARK = tuple(".".join(row) for row in zip(*(_LETTERS[c] for c in "EMBER")))
_COMPACT_LETTERS = {
    "E": ("www", "w..", "www", "w..", "www"),
    "M": ("w...w", "ww.ww", "w.w.w", "w...w", "w...w"),
    "B": ("www.", "w..w", "www.", "w..w", "www."),
    "R": ("www.", "w..w", "www.", "w.w.", "w..w"),
}
_COMPACT_WORDMARK = tuple(".".join(row) for row in zip(*(_COMPACT_LETTERS[c] for c in "EMBER")))
LANDING_HERO_WIDTH = len(_EMBER[0]) + 3 + len(_WORDMARK[0])
COMPACT_HERO_WIDTH = len(_SMALL_EMBER[0]) + 2 + len(_COMPACT_WORDMARK[0])
LANDING_WIDTH = 80

# Three cells across: a wind-blown tip, a broad base and the heat of the
# core. The base flares before the tip rises; a stray spark peels away.
FIRE_FRAMES = (
    (" ▟ ", "▐▄▛", 1), (" ▟▖", "▜▙▌", 2), (" ▐▖", "▜▄▌", 2),
    (" ▙ ", "▐▙▛", 1), ("▗▄ ", "▐▄▛", 0), (" ▄ ", "▐▄▌", 0),
    (" ▗ ", "▜▟▌", 1), (" ▟ ", "▜▄▛", 2), ("▗▟ ", "▐▟▛", 3),
    (" ▟⠄", "▐▄▛", 2), (" ▐⠂", "▜▄▌", 1), (" ▄ ", "▜▙▌", 1),
    (" ▙ ", "▐▙▛", 2), ("▗▙ ", "▐▄▛", 2), ("▗▄ ", "▐▟▛", 1),
    (" ▖ ", "▐▄▌", 0), (" ▄ ", "▜▄▌", 1), (" ▟ ", "▜▟▌", 2),
    (" ▟▖", "▜▄▛", 3), (" ▙▖", "▐▙▛", 2), (" ▙ ", "▐▄▌", 1),
    (" ▄ ", "▜▄▌", 0), (" ▗ ", "▜▟▌", 1), (" ▟ ", "▐▟▛", 1),
)
_FIRE_COLORS = {
    # Cooler outer edge, orange body, golden inner flame, luminous base.
    True:  ("#E9532C", "#FF782D", "#FFAA36", "#FFCB55", "#FFE184", "#FFF4BA"),
    False: ("#AD3218", "#CB4114", "#ED7212", "#F89719", "#FFB935", "#FFD567"),
}
_COMPACT_EDGES = str.maketrans("▜▐▌▛", "▟▗▖▙")
_HOTTER = str.maketrans("cde", "def")


def run_flame(frame: int, *, dark: bool, label: str, compact: bool = False) -> Text:
    """Flicker in place; even the single-row sprite keeps a two-tone core."""
    tip, base, heat = FIRE_FRAMES[frame % len(FIRE_FRAMES)]
    colors = _FIRE_COLORS[dark]
    text = Text(no_wrap=True)
    if compact:
        # Without a separate tip the silhouette must taper at the top.
        base = base.translate(_COMPACT_EDGES)
    else:
        text.append(tip[0], style=colors[0])
        text.append(tip[1], style=colors[heat // 2 + 1])
        text.append(tip[2], style=colors[0])
        text.append("\n")
    text.append(base[0], style=colors[1 if base[0] in "▜▟" else 0])
    text.append(base[1], style=Style(color=colors[heat + 2], bgcolor=colors[heat // 2 + 1]))
    text.append(base[2], style=colors[1 if base[2] in "▛▙" else 0])
    text.append(f"  {label}")
    return text


def _half_cells(top: str, bottom: str, palette: dict[str, str]) -> Text:
    text = Text()
    for upper, lower in zip(top, bottom):
        if upper == lower:
            text.append(" " if upper == "." else "█", style=palette.get(upper))
        elif lower == ".":
            text.append("▀", style=palette[upper])
        elif upper == ".":
            text.append("▄", style=palette[lower])
        else:
            text.append("▀", style=Style(color=palette[upper], bgcolor=palette[lower]))
    return text


def _flicker(mark: tuple[str, ...], frame: int) -> list[str]:
    """Move heat up through the flame, bending its tip more than its base."""
    phase = tau * frame / len(FIRE_FRAMES)
    large = mark is _EMBER
    rows = []
    for y, row in enumerate(mark):
        flex = 1 - y / (len(mark) - 1)
        wind = sin(2 * phase + y * 0.5) + 0.45 * sin(3 * phase + y * 0.9)
        shift = round(wind * flex * (1.6 if large else 0.85))
        if shift > 0:
            row = "." * shift + row[:-shift]
        elif shift < 0:
            row = row[-shift:] + "." * -shift
        if sin(3 * phase + y * 0.8) > 0.2:
            row = row.translate(_HOTTER)
        rows.append(row)
    # A spark detaches from alternating sides and fades as it rises.
    age = frame % 12
    if age < (6 if large else 3):
        y = (5 if large else 2) - age
        x = (3 if large else 1) - age // 2
        if frame >= 12:
            x = len(mark[0]) - x - 1
        rows[y] = rows[y][:x] + ("c" if age == 0 else "a") + rows[y][x + 1:]
    return rows


def landing_hero(*, foreground: str, dark: bool, width: int, height: int, frame: int = 0) -> Text:
    """Choose a pixel grid that fits both axes without stretching the glyphs."""
    frame %= len(FIRE_FRAMES)
    palette = {**dict(zip("abcdef", _FIRE_COLORS[dark])), "w": foreground}
    text = Text(no_wrap=True)
    if height < 14 or width < 16:
        text.append("◆ ", style=_FIRE_COLORS[dark][1 + FIRE_FRAMES[frame][2]])
        text.append("Ember", style=f"bold {foreground}")
        return text

    mark = _SMALL_EMBER
    wordmark = ()
    gap = "   "
    if width >= LANDING_HERO_WIDTH and height >= 23:
        mark = _EMBER
        empty = "." * len(_WORDMARK[0])
        wordmark = (empty,) * 2 + _WORDMARK + (empty,) * 3
    elif width >= COMPACT_HERO_WIDTH and height >= 18:
        gap = "  "
        wordmark = _COMPACT_WORDMARK + ("." * len(_COMPACT_WORDMARK[0]),)
    flame = _flicker(mark, frame)
    for row in range(0, len(flame), 2):
        if row:
            text.append("\n")
        text.append_text(_half_cells(flame[row], flame[row + 1], palette))
        text.append(gap)
        if wordmark:
            text.append_text(_half_cells(wordmark[row], wordmark[row + 1], palette))
        else:
            text.append("Ember" if row == 2 else " " * 5, style=f"bold {foreground}")
    return text
