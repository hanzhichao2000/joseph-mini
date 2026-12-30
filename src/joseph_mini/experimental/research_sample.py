"""Fixed research observation shared by studies and reports."""

from dataclasses import dataclass
from datetime import date, datetime


@dataclass(frozen=True)
class Sample:
    day: date
    cutoff: datetime
    asset: str
    contract: str | None
    factor_id: str
    horizon: int
    score: float | None
    actual: float | None
    reason: str | None
    availability_assumption: str | None = None
