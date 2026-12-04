"""Property-based tests for the scheduler's public API (get_due_events)."""

from collections import Counter
from datetime import date, datetime, timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

from backend.app.core.scheduler import Alarm, AlarmEvent, get_due_events

PROPERTY_SETTINGS = settings(max_examples=300, deadline=None)

# A two-day range around a Sunday -> Monday midnight (2026-12-06 is a Sunday).
EARLIEST = datetime(2026, 12, 5, 0, 0)
LATEST = datetime(2026, 12, 8, 0, 0)

times = st.builds(
    lambda h, m: f"{h:02d}:{m:02d}",
    st.integers(min_value=0, max_value=23),
    st.integers(min_value=0, max_value=59),
)
repeat_days = st.frozensets(st.integers(min_value=0, max_value=6))
windows = st.timedeltas(min_value=timedelta(minutes=5), max_value=timedelta(days=3))


@st.composite
def alarm_lists(draw: st.DrawFn) -> list[Alarm]:
    count = draw(st.integers(min_value=1, max_value=4))
    return [
        Alarm(
            id=i,
            kid_name="Sam",
            time=draw(times),
            repeat_days=draw(repeat_days),
            enabled=draw(st.booleans()),
        )
        for i in range(count)
    ]


def expected_occurrences(
    alarms: list[Alarm], start: datetime, end: datetime
) -> Counter[tuple[int, datetime]]:
    """Independent oracle: every (alarm_id, time) in (start, end] that should fire."""
    found: Counter[tuple[int, datetime]] = Counter()
    for alarm in alarms:
        if not alarm.enabled:
            continue
        hours, minutes = (int(part) for part in alarm.time.split(":"))
        day: date = start.date()
        while day <= end.date():
            at = datetime(day.year, day.month, day.day, hours, minutes)
            runs = not alarm.repeat_days or day.weekday() in alarm.repeat_days
            if runs and start < at <= end:
                found[(alarm.id, at)] += 1
            day += timedelta(days=1)
    return found


@PROPERTY_SETTINGS
@given(
    alarms=alarm_lists(),
    start=st.datetimes(min_value=EARLIEST, max_value=LATEST),
    window=windows,
)
def test_back_to_back_windows_fire_each_alarm_exactly_once(
    alarms: list[Alarm], start: datetime, window: timedelta
) -> None:
    """Sliding (t - w, t] windows over 48h: no gaps, no duplicates."""
    span = timedelta(hours=48)
    steps = -(-span // window)  # ceil division
    fired: Counter[tuple[int, datetime]] = Counter()
    for k in range(1, steps + 1):
        for event in get_due_events(alarms, start + k * window, window):
            fired[(event.alarm_id, event.scheduled_at)] += 1

    assert fired == expected_occurrences(alarms, start, start + steps * window)


@PROPERTY_SETTINGS
@given(
    alarms=alarm_lists(),
    now=st.datetimes(min_value=EARLIEST, max_value=LATEST),
    window=windows,
)
def test_every_event_lies_inside_the_window(
    alarms: list[Alarm], now: datetime, window: timedelta
) -> None:
    by_id = {alarm.id: alarm for alarm in alarms}
    for event in get_due_events(alarms, now, window):
        assert now - window < event.scheduled_at <= now
        alarm = by_id[event.alarm_id]
        assert alarm.enabled
        assert event.scheduled_at.strftime("%H:%M") == alarm.time


name_alphabet = st.sampled_from(
    ["a", "Z", "\u00e9", "\u0416", "\u674e", "\U0001f996", "\u26bd",
     "\U0001f469\u200d\U0001f467", "\u200b", "\u00a0", " "]
)
kid_names = st.lists(name_alphabet, min_size=1, max_size=20).map("".join).filter(
    lambda name: bool(name.strip())
)


@PROPERTY_SETTINGS
@given(kid_name=kid_names, message=st.text(max_size=50))
def test_unicode_kid_names_round_trip_unchanged(kid_name: str, message: str) -> None:
    alarm = Alarm(id=1, kid_name=kid_name, time="07:00", message=message)
    now = datetime(2026, 12, 7, 7, 0)
    assert get_due_events([alarm], now) == [
        AlarmEvent(1, kid_name, message, scheduled_at=now)
    ]
