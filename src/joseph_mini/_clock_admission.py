"""Internal, opt-in evidence for a complete immutable clock fixture.

The caller supplies the complete calendar-derived grid, including warmup. Passing
this scan does not establish that a source will never silently revise data.
"""

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from joseph_dal import CoverageCell
from joseph_dal.preflight import PreflightResult

from joseph_mini.as_of import _instant, _trading_day
from joseph_mini.batch import _merged_events


@dataclass(frozen=True)
class _ClockAdmission:
    capability: str
    # Actual admitted records and their selected scopes, not a caller manifest.
    revisions: tuple[tuple[str, str, str, frozenset[CoverageCell]], ...]
    grid: frozenset[tuple[CoverageCell, datetime]]
    fields: frozenset[str]


def _admit_incremental_clock(
    capability: str,
    admitted: PreflightResult,
    grid: Mapping[CoverageCell, AbstractSet[datetime]],
    fields: AbstractSet[str],
) -> _ClockAdmission:
    """Scan selected cells once; grid must describe every replay and warmup clock.

    The source's row ``subject`` must identify the DAL cell symbol. The caller
    owns calendar completeness and must bind subsequent reads to this result's
    revision identities, scopes, grid and fields.
    """
    if not grid or not fields or any(not isinstance(f, str) or not f for f in fields):
        raise ValueError("clock grid and required fields must be non-empty")
    expected: set[tuple[CoverageCell, datetime]] = set()
    for cell, stamps in grid.items():
        if cell.capability_id != capability or not cell.symbol or not stamps:
            raise ValueError("clock grid requires non-empty cells for the capability")
        for stamp in stamps:
            if not isinstance(stamp, datetime) or stamp.utcoffset() != timedelta(0):
                raise ValueError("grid clocks must be UTC")
            expected.add((cell, stamp.astimezone(UTC)))
    cells = set(grid)
    revisions = tuple(
        (
            r.revision.record.source,
            r.revision.record.revision_id,
            r.revision.record.content_digest,
            frozenset(r.scope & cells),
        )
        for r in admitted.revisions
        if r.scope & cells
    )
    if not revisions or set().union(*(r[3] for r in revisions)) != cells:
        raise ValueError("clock grid is outside admitted revision scope")
    seen: set[tuple[CoverageCell, datetime]] = set()
    with closing(_merged_events(capability, admitted, cells)) as stream:
        for stamp, row in stream:
            if not isinstance(stamp, datetime) or stamp.utcoffset() != timedelta(0):
                raise ValueError("stream clock must be UTC")
            clock = stamp.astimezone(UTC)
            timestamp = row.get("timestamp")
            if _instant(timestamp) != clock or not isinstance(timestamp, (str, datetime)):
                raise ValueError("row timestamp must match stream clock")
            # A zero offset is required for the source timestamp itself.
            try:
                raw = datetime.fromisoformat(timestamp) if isinstance(timestamp, str) else timestamp
                if raw.utcoffset() != timedelta(0):
                    raise ValueError("row timestamp must be UTC")
            except (ValueError, AttributeError) as exc:
                raise ValueError("row timestamp must be UTC") from exc
            day = _trading_day(row.get("day"), capability)
            subject = row.get("subject")
            if not isinstance(subject, str) or not subject:
                raise ValueError("clock row requires a cell subject")
            coordinate = (CoverageCell(capability, day, subject), clock)
            if coordinate not in expected or coordinate in seen:
                raise ValueError("unexpected or duplicate clock coordinate")
            known = _instant(row.get("known_at"))
            if known is None or known > clock:
                raise ValueError("clock row is missing or late")
            availability = row.get("availability", {})
            if not isinstance(availability, Mapping):
                raise TypeError("invalid field availability")
            for name in fields:
                if name not in row or row[name] is None:
                    raise ValueError("required signal field missing")
                if name in availability:
                    visible = _instant(availability[name])
                    if visible is None or visible > clock:
                        raise ValueError("required signal field is late")
            seen.add(coordinate)
    if seen != expected:
        raise ValueError("clock grid is incomplete")
    return _ClockAdmission(capability, revisions, frozenset(expected), frozenset(fields))
