# Spec 01 — Core Module: Alarm Scheduler

**Status:** Draft · **Week:** 2 · **Track 2 role:** "system event" module

## Purpose

Decide which alarms and reminders are due at a given moment and emit them as events. Later modules (phrase generator, voice, Telegram) consume these events. This module only decides *what is due*. It plays no sound, calls no TTS or LLM, sends no messages and has no UI.

## Contracts

All types live in `backend/app/core/scheduler.py`. They are frozen dataclasses, so they are plain Python with no FastAPI or SQLAlchemy imports.

### Input: `Alarm`

| Field | Type | Rules |
|---|---|---|
| `id` | `int` | identifier of the alarm |
| `kid_name` | `str` | must not be empty or whitespace |
| `time` | `str` | `"HH:MM"`, 24-hour, `00:00`–`23:59` |
| `message` | `str` | reminder text; may be empty (a default phrase is used later) |
| `repeat_days` | `frozenset[int]` | weekdays `0`=Mon … `6`=Sun; **empty = every day** |
| `enabled` | `bool` | disabled alarms never fire; default `True` |

Validation runs on construction. If any rule is broken it raises `InvalidAlarmError` (a subclass of `ValueError`) with a clear message, e.g. `Invalid alarm time '25:00': expected HH:MM (00:00-23:59)`.

Example:

```python
Alarm(
    id=1,
    kid_name="Sam",
    time="07:00",
    message="Time to get up — pancakes are waiting!",
    repeat_days=frozenset({0, 1, 2, 3, 4}),  # Mon–Fri
)
```

### Output: `AlarmEvent`

| Field | Type | Meaning |
|---|---|---|
| `alarm_id` | `int` | which alarm fired |
| `kid_name` | `str` | who to wake or remind |
| `message` | `str` | reminder text copied from the alarm |
| `scheduled_at` | `datetime` | the exact moment the alarm was scheduled for |

Example:

```python
AlarmEvent(
    alarm_id=1,
    kid_name="Sam",
    message="Time to get up — pancakes are waiting!",
    scheduled_at=datetime(2026, 12, 7, 7, 0),  # Monday 07:00
)
```

### Function

```python
def get_due_events(
    alarms: Iterable[Alarm],
    now: datetime,
    window: timedelta = timedelta(minutes=1),
) -> list[AlarmEvent]
```

An alarm is **due** when it is enabled and one of its occurrences falls inside the half-open window `(now - window, now]`.
- An occurrence is the alarm's `time` on a calendar date whose weekday is in `repeat_days` (or any date if `repeat_days` is empty).
- Every calendar day the window touches is checked, so a window that crosses midnight or spans several days (e.g. the laptop was asleep) loses no occurrence. For example, an alarm at `23:59` on Sunday with `now` = Monday `00:00:30` and a 2-minute window is due, and the weekday check uses Sunday.
- An alarm whose time is **exactly** `now` is due. One at exactly `now - window` is not, so a caller polling every `window` gets each event only once.
- Events are returned sorted by `scheduled_at`, then by `alarm_id`.
- `window` must be positive, or the function raises `ValueError`.

### Injectable clock

```python
class Clock(Protocol):
    def now(self) -> datetime: ...

class SystemClock:  # real clock, local time
    def now(self) -> datetime: ...

def get_due_events_now(alarms, clock: Clock, window=...) -> list[AlarmEvent]
```

Business logic never calls `datetime.now()` directly. Tests pass a fixed time, or a fake clock. Times are naive local laptop time, and callers must not mix naive and timezone-aware datetimes.

## Implementation steps

1. Define `InvalidAlarmError`, plus the `Alarm` DTO with `__post_init__` validation and the `AlarmEvent` DTO.
2. Implement `get_due_events`: check the window, skip disabled alarms, compute the occurrence on every day the window touches, filter by weekday and window, then sort.
3. Add the `Clock` protocol, `SystemClock` and `get_due_events_now`.
4. Add tests in `backend/tests/test_scheduler.py` covering the happy path, edge cases (exactly at `now`, crossing midnight, weekday filter, disabled) and invalid input (bad time, empty kid name), then run `make check`.

## Constraints

- **No new dependencies:** only the standard library (`dataclasses`, `datetime`, `typing`).
- **Database access only through the repository layer:** the scheduler receives alarms as input and never touches the database. An `Alarm` table, its migration and `repository/alarms.py` are future work.
- **No network calls**, no file or audio I/O.
- **Time is passed in** (`now` or a `Clock`), so every test is deterministic.
- **Module boundaries:** `core/` does not import FastAPI or SQLAlchemy.

## Out of scope

Persisting alarms, an HTTP API, a background loop that polls the scheduler, sound and TTS, LLM phrases, Telegram, the UI, time zones and daylight-saving handling, and snooze.
