"""Physical session windows derived from the admitted calendar and OMS template."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta

from joseph_mini.oms.timers import CalendarSchedule, TradingSessions, _session_days


@dataclass(frozen=True, slots=True)
class PhysicalSession:
    """One continuous, timezone-aware window belonging to a trading day."""

    trading_day: date
    start: datetime
    end: datetime
    previous_evening: bool


def physical_sessions(
    sessions: TradingSessions, calendar: CalendarSchedule, start: date, end: date
) -> tuple[PhysicalSession, ...]:
    """Resolve inclusive trading-day bounds; missing calendar rows raise TimerReplayError.

    The calendar must include every civil day searched for a previous trading day.
    Night-session closure rules are identical to the OMS timer scheduler.
    """
    if end < start:
        raise ValueError("end must not precede start")
    days, _ = _session_days(sessions, calendar, start, end)
    return tuple(
        PhysicalSession(day.day, window.start, window.end, window.night)
        for day in days
        for window in day.windows
    )


def blocks_target(stamp: datetime, windows: tuple[PhysicalSession, ...] | None) -> bool:
    """Apply the existing five-minute guard at each admitted session close."""
    lead = timedelta(minutes=5)
    if windows is None:
        # Older callers supply only a switch and local wall times.
        return any(
            close - lead <= stamp <= close
            for close in (
                stamp.replace(hour=h, minute=m, second=0, microsecond=0)
                for h, m in ((11, 30), (15, 0))
            )
        )
    for window in windows:
        at = stamp if stamp.utcoffset() is not None else stamp.replace(tzinfo=window.start.tzinfo)
        if window.start <= at <= window.end:
            return at >= window.end - lead
    return True
