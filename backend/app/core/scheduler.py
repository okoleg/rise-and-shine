"""Alarm scheduler: decides which alarms are due and emits events.

Pure business logic: no FastAPI, no database, no I/O. Time is always passed in.
See docs/specs/01-core-module.md.
"""

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from datetime import time as TimeOfDay
from typing import Protocol

_TIME_PATTERN = re.compile(r"([01]\d|2[0-3]):([0-5]\d)")


class InvalidAlarmError(ValueError):
    """Raised when an alarm is constructed with invalid data."""


@dataclass(frozen=True)
class Alarm:
    id: int
    kid_name: str
    time: str
    message: str = ""
    repeat_days: frozenset[int] = field(default_factory=frozenset)
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.kid_name.strip():
            raise InvalidAlarmError(f"Alarm {self.id}: kid_name must not be empty")
        if not _TIME_PATTERN.fullmatch(self.time):
            raise InvalidAlarmError(
                f"Invalid alarm time {self.time!r}: expected HH:MM (00:00-23:59)"
            )
        bad_days = sorted(d for d in self.repeat_days if not 0 <= d <= 6)
        if bad_days:
            raise InvalidAlarmError(
                f"Alarm {self.id}: invalid repeat_days {bad_days}: "
                "expected 0 (Mon) to 6 (Sun)"
            )

    @property
    def time_of_day(self) -> TimeOfDay:
        hours, minutes = self.time.split(":")
        return TimeOfDay(int(hours), int(minutes))

    def runs_on(self, day: date) -> bool:
        return not self.repeat_days or day.weekday() in self.repeat_days


@dataclass(frozen=True)
class AlarmEvent:
    alarm_id: int
    kid_name: str
    message: str
    scheduled_at: datetime


def _days_between(first: date, last: date) -> Iterator[date]:
    day = first
    while day <= last:
        yield day
        day += timedelta(days=1)


def get_due_events(
    alarms: Iterable[Alarm],
    now: datetime,
    window: timedelta = timedelta(minutes=1),
) -> list[AlarmEvent]:
    """Return events for enabled alarms scheduled within (now - window, now]."""
    if window <= timedelta(0):
        raise ValueError(f"window must be positive, got {window}")

    start = now - window
    events: list[AlarmEvent] = []
    for alarm in alarms:
        if not alarm.enabled:
            continue
        # Check every calendar day the window touches, so windows that cross
        # midnight or span several days (e.g. laptop asleep) lose nothing.
        for day in _days_between(start.date(), now.date()):
            scheduled_at = datetime.combine(day, alarm.time_of_day, now.tzinfo)
            if start < scheduled_at <= now and alarm.runs_on(day):
                events.append(
                    AlarmEvent(
                        alarm_id=alarm.id,
                        kid_name=alarm.kid_name,
                        message=alarm.message,
                        scheduled_at=scheduled_at,
                    )
                )
    return sorted(events, key=lambda e: (e.scheduled_at, e.alarm_id))


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    """Real clock using the laptop's local time."""

    def now(self) -> datetime:
        return datetime.now()


def get_due_events_now(
    alarms: Iterable[Alarm],
    clock: Clock,
    window: timedelta = timedelta(minutes=1),
) -> list[AlarmEvent]:
    return get_due_events(alarms, clock.now(), window)
