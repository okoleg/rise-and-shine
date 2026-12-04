from datetime import datetime, timedelta, timezone

import pytest

from backend.app.core.scheduler import (
    Alarm,
    AlarmEvent,
    InvalidAlarmError,
    get_due_events,
    get_due_events_now,
)

MONDAY_0700 = datetime(2026, 12, 7, 7, 0)  # 2026-12-07 is a Monday
WEEKDAYS = frozenset({0, 1, 2, 3, 4})


def make_alarm(**overrides: object) -> Alarm:
    fields: dict[str, object] = {
        "id": 1,
        "kid_name": "Sam",
        "time": "07:00",
        "message": "Time to get up!",
    }
    fields.update(overrides)
    return Alarm(**fields)  # type: ignore[arg-type]


def test_alarm_due_now_returns_event() -> None:
    now = MONDAY_0700 + timedelta(seconds=30)
    events = get_due_events([make_alarm(repeat_days=WEEKDAYS)], now)
    assert events == [
        AlarmEvent(
            alarm_id=1,
            kid_name="Sam",
            message="Time to get up!",
            scheduled_at=MONDAY_0700,
        )
    ]


def test_alarm_exactly_at_now_is_due_but_not_at_window_start() -> None:
    alarm = make_alarm()
    assert get_due_events([alarm], MONDAY_0700) == [
        AlarmEvent(1, "Sam", "Time to get up!", scheduled_at=MONDAY_0700)
    ]
    # One window later the same occurrence must not fire again.
    assert get_due_events([alarm], MONDAY_0700 + timedelta(minutes=1)) == []


def test_window_crossing_midnight_uses_previous_weekday() -> None:
    sunday_alarm = make_alarm(time="23:59", repeat_days=frozenset({6}))
    monday_0000 = datetime(2026, 12, 7, 0, 0, 30)
    events = get_due_events([sunday_alarm], monday_0000, window=timedelta(minutes=2))
    assert [e.scheduled_at for e in events] == [datetime(2026, 12, 6, 23, 59)]


def test_weekday_filter_and_disabled_alarms_are_skipped() -> None:
    weekend_only = make_alarm(id=2, repeat_days=frozenset({5, 6}))
    disabled = make_alarm(id=3, enabled=False)
    every_day = make_alarm(id=4)
    events = get_due_events([weekend_only, disabled, every_day], MONDAY_0700)
    assert [e.alarm_id for e in events] == [4]


def test_get_due_events_now_uses_injected_clock() -> None:
    class FixedClock:
        def now(self) -> datetime:
            return MONDAY_0700

    assert get_due_events_now([make_alarm()], FixedClock()) == [
        AlarmEvent(1, "Sam", "Time to get up!", scheduled_at=MONDAY_0700)
    ]


@pytest.mark.parametrize("bad_time", ["25:00", "7:00", "07:60", "seven", ""])
def test_invalid_time_raises_clear_error(bad_time: str) -> None:
    with pytest.raises(InvalidAlarmError, match="expected HH:MM"):
        make_alarm(time=bad_time)


@pytest.mark.parametrize("bad_name", ["", "   "])
def test_empty_kid_name_raises_clear_error(bad_name: str) -> None:
    with pytest.raises(InvalidAlarmError, match="kid_name must not be empty"):
        make_alarm(kid_name=bad_name)


def test_invalid_repeat_day_and_window_raise() -> None:
    with pytest.raises(InvalidAlarmError, match=r"expected 0 \(Mon\) to 6 \(Sun\)"):
        make_alarm(repeat_days=frozenset({7}))
    with pytest.raises(ValueError, match="window must be positive"):
        get_due_events([make_alarm()], MONDAY_0700, window=timedelta(0))


def test_time_with_trailing_newline_is_rejected() -> None:
    with pytest.raises(InvalidAlarmError, match="expected HH:MM"):
        make_alarm(time="07:00\n")


def test_window_longer_than_a_day_returns_every_occurrence() -> None:
    # Shrunk Hypothesis counterexample: a 2-day window (e.g. laptop asleep)
    # used to drop the occurrence two calendar days back.
    alarm = make_alarm(id=0, time="00:01", message="")
    now = datetime(2026, 12, 7, 0, 0)
    events = get_due_events([alarm], now, window=timedelta(days=2))
    assert [e.scheduled_at for e in events] == [
        datetime(2026, 12, 5, 0, 1),
        datetime(2026, 12, 6, 0, 1),
    ]


def test_timezone_aware_now_keeps_its_timezone() -> None:
    tz = timezone(timedelta(hours=2))
    now = MONDAY_0700.replace(tzinfo=tz)
    events = get_due_events([make_alarm()], now)
    assert [e.scheduled_at for e in events] == [now]
    assert events[0].scheduled_at.tzinfo is tz


def test_get_due_events_now_passes_the_window_through() -> None:
    class FixedClock:
        def now(self) -> datetime:
            return MONDAY_0700 + timedelta(minutes=5)

    events = get_due_events_now([make_alarm()], FixedClock(), timedelta(minutes=10))
    assert [e.scheduled_at for e in events] == [MONDAY_0700]
