"""Small pure-Python 5-field cron matcher and next-run calculator."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def _field(raw: str, low: int, high: int) -> set[int] | None:
    raw = raw.strip()
    if raw == "*":
        return None
    values: set[int] = set()
    for part in raw.split(","):
        if "/" in part:
            base, step_raw = part.split("/", 1)
            step = int(step_raw)
            if step <= 0:
                raise ValueError("cron step must be positive")
            if base == "*":
                start, end = low, high
            elif "-" in base:
                start, end = (int(x) for x in base.split("-", 1))
            else:
                start = int(base)
                end = high
        elif "-" in part:
            start, end = (int(x) for x in part.split("-", 1))
            step = 1
        else:
            start = end = int(part)
            step = 1
        if start < low or end > high or end < start:
            raise ValueError(f"cron field out of range: {part}")
        values.update(range(start, end + 1, step))
    return values


def parse(expr: str) -> tuple[set[int] | None, ...]:
    fields = expr.split()
    if len(fields) != 5:
        raise ValueError("cron expression must have 5 fields")
    return (_field(fields[0], 0, 59), _field(fields[1], 0, 23),
            _field(fields[2], 1, 31), _field(fields[3], 1, 12),
            _field(fields[4], 0, 6))


def matches(expr: str, moment: datetime) -> bool:
    minute, hour, day, month, weekday = parse(expr)
    values = (moment.minute, moment.hour, moment.day, moment.month,
              (moment.weekday() + 1) % 7)
    minute_ok = minute is None or moment.minute in minute
    hour_ok = hour is None or moment.hour in hour
    month_ok = month is None or moment.month in month
    day_value = values[2]
    weekday_value = values[4]
    if day is not None and weekday is not None:
        day_ok = day_value in day or weekday_value in weekday
    else:
        day_ok = (day is None or day_value in day) and \
                 (weekday is None or weekday_value in weekday)
    return minute_ok and hour_ok and month_ok and day_ok


def next_run(expr: str, after: datetime | None = None,
             limit_days: int = 35, tz: str = "") -> datetime | None:
    if after is None:
        try:
            after = datetime.now(ZoneInfo(tz)) if tz else datetime.now()
        except ZoneInfoNotFoundError:
            after = datetime.now()
    moment = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    deadline = moment + timedelta(days=limit_days)
    while moment <= deadline:
        if matches(expr, moment):
            return moment
        moment += timedelta(minutes=1)
    return None
