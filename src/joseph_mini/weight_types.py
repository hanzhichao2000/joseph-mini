"""Shared weight replay records and timestamp conversions for daily inputs."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from joseph_mini.capabilities import FUTURE_BAR, FUTURE_BAR_MINUTE

CONTRACT_BARS = FUTURE_BAR_MINUTE
CONTRACT_DAY = FUTURE_BAR


class WeightStrategyError(ValueError):
    """A weight strategy or its framework inputs are unusable; the message is safe to show."""


@dataclass(frozen=True)
class DailySnapshot:
    day: date
    previous_day: date
    selector: str
    cutoff: datetime
    contract: str | None
    reason: str | None = None
    receipt: Any = None
    declared_product: str | None = None


@dataclass(frozen=True)
class WeightDecision:
    as_of: datetime
    weights: tuple[tuple[str, float], ...]
    composite: tuple[Mapping[str, Any], ...] | None = None


def row_day(row: Mapping[str, Any]) -> date:
    return date.fromisoformat(str(row["day"])[:10])


def local_time(value: datetime | str, zone: ZoneInfo) -> datetime:
    stamp = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise WeightStrategyError("contract events must carry timezone-aware timestamps")
    return stamp.astimezone(zone).replace(tzinfo=None)


def aware_clock(value: Any) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
    except ValueError:
        return None
    return stamp if isinstance(stamp, datetime) and stamp.utcoffset() is not None else None


@dataclass
class ReplayEvidence:
    universe: list[dict[str, Any]] = field(default_factory=list, init=False)
    context: dict[tuple[date, int], dict[str, Any]] = field(default_factory=dict, init=False)
    recorded_decisions: list[dict[str, Any]] = field(default_factory=list, init=False)
    target_counts: dict[date, int] = field(default_factory=dict, init=False)
    gaps: list[dict[str, Any]] = field(default_factory=list, init=False)
