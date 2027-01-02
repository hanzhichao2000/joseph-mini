"""Internal, opt-in evidence for a complete immutable clock fixture.

The caller supplies the complete calendar-derived grid, including warmup. Passing
this scan does not establish that a source will never silently revise data.
"""

from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from joseph_dal import CoverageCell, canonical_futures_contract
from joseph_dal.preflight import PreflightResult

from joseph_mini.as_of import (
    AsOfView,
    _field_clocks,
    _instant,
    _ParsedRow,
    _trading_day,
    _visible_parsed,
)
from joseph_mini.as_of import validate_decision_rows as _validate_decision_rows
from joseph_mini.batch import _merged_events
from joseph_mini.capabilities import FUTURE_BAR


@dataclass(frozen=True)
class _ClockHistory:
    days: tuple[date, ...]
    timestamps: tuple[datetime, ...]
    rows: tuple[Mapping[str, object], ...]

    def window(self, first: date, day: date) -> tuple[int, int]:
        return bisect_left(self.days, first), bisect_right(self.days, day)

    def view(self, clock: str, stamp: datetime, left: int, right: int, day: date) -> AsOfView:
        end = bisect_right(self.timestamps, stamp, left, right)
        return AsOfView._verified_clock_slice(
            clock, stamp, self.rows[left:end], self.timestamps[left:end], day
        )


@dataclass(frozen=True)
class _ClockAdmission:
    capability: str
    # Actual admitted records and their selected scopes, not a caller manifest.
    revisions: tuple[tuple[str, str, str, frozenset[CoverageCell]], ...]
    grid: frozenset[tuple[CoverageCell, datetime]]
    fields: frozenset[str]
    history: _ClockHistory | None = None


def _admit_incremental_clock(
    capability: str,
    admitted: PreflightResult,
    grid: Mapping[CoverageCell, AbstractSet[datetime]],
    fields: AbstractSet[str],
    *,
    keep_history: bool = False,
    daily_members: Mapping[CoverageCell, frozenset[CoverageCell]] | None = None,
) -> _ClockAdmission:
    """Scan selected cells once; grid must describe every replay and warmup clock.

    A row's cell symbol is its non-empty ``subject`` (product for futures), else
    ``symbol``, else ``instrument`` (canonical spot rows). The caller owns
    calendar completeness and must bind subsequent reads to this result's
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
    empty: set[CoverageCell] = set()
    for item in admitted.revisions:
        scope = item.scope & cells
        if not scope:
            continue
        proof = getattr(item.provider, "covered_empty", None)
        if proof is not None:
            if not callable(proof):
                raise ValueError("invalid empty clock proof")
            declared = proof(item.revision)
            if not isinstance(declared, frozenset) or any(
                not isinstance(cell, CoverageCell) or cell.capability_id != capability
                for cell in declared
            ):
                raise ValueError("invalid empty clock proof")
            # A revision may cover more cells than this replay selected.
            empty.update(declared & scope)
    by_day_symbol: dict[
        tuple[date | None, str | None], list[tuple[CoverageCell, AbstractSet[datetime]]]
    ] = {}
    for cell, stamps in grid.items():
        by_day_symbol.setdefault((cell.day, cell.symbol), []).append((cell, stamps))
    # Coverage stays logical. A settled daily product needs one event for
    # every active physical member at each requested instant.
    pending: dict[tuple[CoverageCell, datetime], set[CoverageCell]] = {}
    if capability == FUTURE_BAR and daily_members:
        for cell, stamp in expected:
            if cell not in daily_members:
                continue
            if cell in empty:
                raise ValueError("empty clock proof conflicts with daily members")
            members = daily_members[cell]
            if not members or any(
                member != CoverageCell(FUTURE_BAR, cell.day, member.symbol)
                or canonical_futures_contract(cell.symbol or "", member.symbol or "")
                != member.symbol
                for member in members
            ):
                raise ValueError("invalid daily clock binding")
            pending[cell, stamp] = set(members)
    seen: set[tuple[CoverageCell, datetime]] = set()
    days: list[date] = []
    timestamps: list[datetime] = []
    rows: list[Mapping[str, object]] = []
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
                subject = row.get("symbol")
            if not isinstance(subject, str) or not subject:
                subject = row.get("instrument")
            if not isinstance(subject, str) or not subject:
                raise ValueError("clock row requires a cell subject")
            found: CoverageCell | None = None
            group = by_day_symbol.get((day, subject))
            if group is not None:
                for candidate, stamps in group:
                    if clock in stamps:
                        if found is not None:
                            raise ValueError("unexpected or duplicate clock coordinate")
                        found = candidate
            if found is None:
                raise ValueError("unexpected or duplicate clock coordinate")
            coordinate = (found, clock)
            if coordinate[0] in empty:
                raise ValueError("empty clock cell contains an event")
            remaining = pending.get(coordinate)
            if remaining is not None:
                symbol = row.get("symbol")
                if row.get("product") != found.symbol or not isinstance(symbol, str):
                    raise ValueError("invalid daily clock identity")
                physical = CoverageCell(FUTURE_BAR, day, symbol)
                if physical not in remaining:
                    raise ValueError("unexpected or duplicate clock coordinate")
                remaining.remove(physical)
            elif coordinate not in expected or coordinate in seen:
                raise ValueError("unexpected or duplicate clock coordinate")
            known = _instant(row.get("known_at"))
            if known is None or known > clock:
                raise ValueError("clock row is missing or late")
            availability = _field_clocks(row)
            if availability is None:
                availability = {}
            if not isinstance(availability, Mapping):
                raise TypeError("invalid field availability")
            for name in fields:
                if name not in row or row[name] is None:
                    raise ValueError("required signal field missing")
                if "availability" in row or name in availability:
                    visible = _instant(availability.get(name))
                    if visible is None or visible > clock:
                        raise ValueError(
                            "required signal field is missing a published clock or is late"
                        )
            identity = ("subject",) if remaining is None else ("subject", "symbol", "product")
            for key in identity:
                if key in availability:
                    visible = _instant(availability[key])
                    if visible is None or visible > clock:
                        raise ValueError(f"required signal field {key} is late")
            _validate_decision_rows(capability, (row,))
            seen.add(coordinate)
            if keep_history:
                available = tuple((key, _instant(value)) for key, value in availability.items())
                # Keep the ordinary AsOf path where a day overlaps out of order
                # or where an optional value becomes visible after its own bar.
                if (days and day < days[-1]) or any(
                    visible is None or visible > clock for _, visible in available
                ):
                    keep_history = False
                    days.clear()
                    timestamps.clear()
                    rows.clear()
                else:
                    parsed = _ParsedRow(day, clock, known, available, clock, len(rows), row)
                    visible_row = _visible_parsed(parsed, clock, False, None)
                    if visible_row is None:
                        keep_history = False
                        days.clear()
                        timestamps.clear()
                        rows.clear()
                    else:
                        days.append(day)
                        timestamps.append(clock)
                        rows.append(visible_row)
    required = expected
    if empty:
        required = {point for point in expected if point[0] not in empty}
    if seen != required or any(pending.values()):
        raise ValueError("clock grid is incomplete")
    if empty:
        if any(cell.day is None for cell in cells):
            raise ValueError("empty clock proof requires dated cells")
        first_observed: dict[str | None, date] = {}
        for cell, _ in seen:
            assert cell.day is not None
            first_observed[cell.symbol] = min(cell.day, first_observed.get(cell.symbol, cell.day))
        for cell in empty:
            assert cell.day is not None
            if cell.symbol in first_observed and cell.day >= first_observed[cell.symbol]:
                raise ValueError("empty clock cell is not in the initial prefix")
    history = _ClockHistory(tuple(days), tuple(timestamps), tuple(rows)) if keep_history else None
    return _ClockAdmission(capability, revisions, frozenset(expected), frozenset(fields), history)
