"""Weight decision windows, views and per-decision call helpers."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime
from heapq import merge
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from joseph_dal import CoverageCell
from joseph_dal.preflight import PreflightResult

from joseph_mini.as_of import (
    AsOfView,
    _field_clocks,
    _instant,
    _ParsedRow,
    _trading_day,
    _WeightDecisionDeclaration,
)
from joseph_mini.as_of import validate_decision_rows as _validate_decision_rows
from joseph_mini.batch_providers import BatchError
from joseph_mini.batch_universe import bind_minute_grid
from joseph_mini.capabilities import FUTURE_BAR_MINUTE_INTERVAL
from joseph_mini.futures_host import (
    _read_selection_evidence,
    _record_selection_evidence,
)
from joseph_mini.weight_types import CONTRACT_DAY, DailySnapshot, WeightDecision

if TYPE_CHECKING:
    from joseph_mini.daily_securities import SecurityMarket


@dataclass
class _WeightInputs:
    admitted: Mapping[str, PreflightResult]
    strategy_cells: Mapping[str, set[CoverageCell]]
    cells: Mapping[str, set[CoverageCell]]
    contract_day: Sequence[Mapping[str, Any]]
    windows: Mapping[str, Any] = field(default_factory=dict)
    provenance: list[dict[str, Any]] = field(default_factory=list)
    selector_evidence: dict[datetime, Any] = field(default_factory=dict)
    daily_clock: bool = False
    security: SecurityMarket | None = None
    minute_interval: int = FUTURE_BAR_MINUTE_INTERVAL
    fixed_daily_symbols: frozenset[str] = frozenset()
    settled_open: bool = False
    admission_state: Any = None
    minute_bindings: Mapping[date, DailySnapshot] = field(default_factory=dict)


def _window_days(day: date, calendar: tuple[date, ...], lookback: int) -> tuple[date, ...]:
    index = bisect_left(calendar, day)
    return calendar[max(0, index - lookback) : index + 1]


def _cells_on(cells: set[CoverageCell], days: tuple[date, ...]) -> set[CoverageCell]:
    sessions = frozenset(days)
    return {cell for cell in cells if cell.day in sessions}


def _cells_by_day(
    cells: set[CoverageCell] | frozenset[CoverageCell],
) -> dict[date | None, set[CoverageCell]]:
    """Group one declared scope, leaving ordering and undated cells to the caller."""
    groups: dict[date | None, set[CoverageCell]] = defaultdict(set)
    for cell in cells:
        groups[cell.day].add(cell)
    return groups


class _ParsedWindow:
    def __init__(
        self, events: Mapping[str, Sequence[tuple[datetime, Any]]], window: tuple[date, ...]
    ) -> None:
        if not window:
            raise ValueError("decision window requires a session")
        self._session_day = window[-1]
        self._rows: dict[str, list[_ParsedRow]] = {}
        self._arrivals: dict[str, list[datetime]] = {}
        self._frozen: dict[int, tuple[tuple[object, ...], Mapping[str, object]]] = {}
        self._last_cutoff: datetime | None = None
        self._dated: frozenset[str] | None = None
        self._visible: dict[str, dict[int, Mapping[str, object]]] = {}
        self._changes: dict[str, list[tuple[datetime, int]]] = {}
        for capability, rows in events.items():
            by_day: dict[date, list[tuple[datetime, int, _ParsedRow]]] = {}
            for ordinal, (arrival, row) in enumerate(rows):
                if not isinstance(row, Mapping):
                    raise BatchError(f"capability {capability!r} requires named observation rows")
                _validate_decision_rows(capability, (row,))
                day = _trading_day(row.get("day"), capability)
                availability = _field_clocks(row)
                clocks = (
                    tuple((key, _instant(value)) for key, value in availability.items())
                    if isinstance(availability, Mapping)
                    else ()
                )
                parsed = _ParsedRow(
                    day,
                    _instant(row.get("timestamp")),
                    _instant(row.get("known_at")),
                    clocks,
                    arrival,
                    ordinal,
                    row,
                )
                by_day.setdefault(day, []).append((arrival, ordinal, parsed))
            merged = list(merge(*(by_day.get(session, ()) for session in window)))
            self._rows[capability] = [row for _, _, row in merged]
            self._arrivals[capability] = [arrival for arrival, _, _ in merged]
            self._changes[capability] = sorted(
                (clock, index)
                for index, record in enumerate(self._rows[capability])
                for clock in (
                    record.arrival,
                    record.timestamp,
                    record.known_at,
                    *(c for _, c in record.availability),
                )
                if clock is not None
            )

    def parsed_at(self, stamp: datetime) -> dict[str, tuple[_ParsedRow, ...]]:
        return {
            capability: tuple(rows[: bisect_right(self._arrivals[capability], stamp)])
            for capability, rows in self._rows.items()
        }

    def view_at(
        self, stamp: datetime, *, dated_capabilities: set[str], verified_clock: str | None = None
    ) -> AsOfView:
        from joseph_mini import as_of

        cutoff = _instant(stamp)
        if cutoff is None:
            raise ValueError("as_of must be timezone-aware")
        dated = frozenset(dated_capabilities)
        rebuild = self._last_cutoff is None or cutoff <= self._last_cutoff or dated != self._dated
        if rebuild:
            self._frozen.clear()
            self._visible = {cap: {} for cap in self._rows}
        for cap, records in self._rows.items():
            indices: Iterable[int]
            if rebuild:
                indices = range(bisect_right(self._arrivals[cap], cutoff))
            else:
                assert self._last_cutoff is not None
                changes = self._changes[cap]
                start = bisect_right(changes, (self._last_cutoff, len(records)))
                end = bisect_right(changes, (cutoff, len(records)))
                indices = {
                    index for _, index in changes[start:end] if records[index].arrival <= cutoff
                }
            for index in indices:
                row = as_of._visible_parsed(records[index], cutoff, cap in dated, self._frozen)
                if row is None:
                    self._visible[cap].pop(index, None)
                else:
                    if "subject" in records[index].row and "subject" not in row:
                        raise ValueError("required subject is not published")
                    self._visible[cap][index] = row
        self._last_cutoff = cutoff
        self._dated = dated
        rows = {}
        timestamps = {}
        for cap, visible in sorted(self._visible.items()):
            order = sorted(visible)
            records = self._rows[cap]
            rows[cap] = tuple(visible[index] for index in order)
            timestamps[cap] = tuple(records[index].timestamp for index in order)
        result = object.__new__(AsOfView)
        object.__setattr__(result, "as_of", stamp)
        object.__setattr__(result, "verified_clock", verified_clock)
        object.__setattr__(result, "session_day", self._session_day)
        object.__setattr__(result, "_ordered_clock", None)
        object.__setattr__(result, "_rows", MappingProxyType(rows))
        object.__setattr__(result, "_timestamps", MappingProxyType(timestamps))
        return result

    def rows_at(self, stamp: datetime) -> dict[str, tuple[Mapping[str, object], ...]]:
        return {
            cap: tuple(record.row for record in rows) for cap, rows in self.parsed_at(stamp).items()
        }


def _decision_view(view: AsOfView) -> AsOfView:
    from joseph_mini.as_of import decision_view, validate_decision_rows

    return decision_view(view, validate_decision_rows)


def _call_weight_decision(strategy: Any, stamp: datetime, view: Any) -> WeightDecision:
    try:
        composite = getattr(strategy, "decide_composite", None)
        if callable(composite):
            return WeightDecision(stamp, (), tuple(composite(stamp, view)))
        return WeightDecision(stamp, tuple(strategy.decide(stamp, view)))
    except Exception as exc:
        from joseph_mini.futures_host import SelectorEvidenceError

        if isinstance(exc, SelectorEvidenceError):
            raise BatchError(str(exc)) from exc
        raise BatchError("weight strategy decision failed") from exc


def _weight_view(
    inputs: _WeightInputs,
    declaration: _WeightDecisionDeclaration,
    day: date,
    calendar: tuple[date, ...],
    stamp: datetime,
    cache: dict[date, _ParsedWindow],
    verified_clock: str | None = None,
) -> AsOfView:
    """The decision view of the strategy's admitted inputs as of ``stamp`` on ``day``."""
    from joseph_mini import batch as batch_module

    window = _window_days(day, calendar, declaration.lookback_sessions)
    if day not in cache:
        cache.clear()
        events: dict[str, list[tuple[datetime, Any]]] = {}
        for capability, cells in inputs.strategy_cells.items():
            selected = _cells_on(cells, window)
            with closing(stream := batch_module._weight_events(inputs, capability, selected)):
                events[capability] = list(stream)
            for index, (arrival, row) in enumerate(events[capability]):
                if (
                    capability == CONTRACT_DAY
                    and (inputs.fixed_daily_symbols or inputs.settled_open)
                    and ("field_known_at" in row or "availability" in row)
                ):
                    from joseph_mini.daily_futures import fixed_decision_row, physical_bar_cell

                    cell = physical_bar_cell(row)
                    # A selector can request a fixed observation independently of today's target.
                    # Project only physical keys admitted for this exact day and symbol.
                    if (
                        inputs.settled_open
                        and isinstance(row.get("product"), str)
                        and row.get("subject") == row.get("product")
                        and CoverageCell(capability, cell.day, row.get("product")) in selected
                    ):
                        continue
                    if cell not in selected or (
                        inputs.fixed_daily_symbols and cell.symbol not in inputs.fixed_daily_symbols
                    ):
                        raise BatchError("physical future-bar does not match an admitted contract")
                    events[capability][index] = arrival, fixed_decision_row(row, arrival)
                elif "availability" in row and "subject" in row:
                    row_day = _trading_day(row.get("day"), capability)
                    if not any(
                        cell.day == row_day and cell.symbol == row["subject"] for cell in selected
                    ):
                        raise ValueError("subject does not match an admitted cell")
        cache[day] = _ParsedWindow(events, window)
    return batch_module._decision_view(
        cache[day].view_at(stamp, dated_capabilities={CONTRACT_DAY}, verified_clock=verified_clock)
    )


def _weight_decisions(
    strategy: Any,
    declaration: _WeightDecisionDeclaration,
    inputs: _WeightInputs,
    day: date,
    calendar: tuple[date, ...],
    stamp: datetime,
    cache: dict[date, _ParsedWindow],
    verified_clock: str | None = None,
    views: dict[datetime, AsOfView] | None = None,
    selection_history: list[Any] | None = None,
    *,
    settled: bool = False,
) -> WeightDecision:
    from joseph_mini import batch as batch_module

    view = _weight_view(inputs, declaration, day, calendar, stamp, cache, verified_clock)
    if selection_history is not None:
        object.__setattr__(view, "_selection_history", tuple(selection_history))
    recorded = len(getattr(strategy, "decisions", ()))
    if settled:
        if views is None:
            raise BatchError("settled decisions require a retained decision view")
        decision = WeightDecision(stamp, tuple((product, 0.0) for product in strategy.products))
    else:
        decision = batch_module._call_weight_decision(strategy, stamp, view)
    evidence_hook = getattr(strategy, "selection_evidence", None)
    if callable(evidence_hook) and not settled:
        inputs.selector_evidence[stamp] = _read_selection_evidence(strategy, stamp, view)
        _record_selection_evidence(strategy, recorded, inputs.selector_evidence[stamp])
    if views is not None:
        if stamp in views:
            raise BatchError(f"duplicate decision view at {stamp}")
        views[stamp] = view
    return decision


def _ordered_weight_days(
    strategy: Any,
    declaration: Any,
    inputs: Any,
    days: tuple[date, ...],
    calendar: tuple[date, ...],
    keep_views: bool = False,
    selection_history: list[Any] | None = None,
    verify_clock_grid: bool = True,
    timers: Any = None,
) -> Generator[datetime | tuple[list[WeightDecision], dict[datetime, Any]] | None, None, None]:
    """Deliver each trading day's decisions to the settled-day engine in session order.

    With ``timers``, the strategy decides only at its fired timer boundaries, each over the
    view as of the fire time, instead of at every clock event.
    """
    from contextlib import closing
    from itertools import chain

    from joseph_dal.preflight import PreflightResult

    from joseph_mini import batch as batch_module

    host: Any = batch_module

    clock = declaration.clock
    cells = inputs.strategy_cells[clock]
    admitted = inputs.admitted.get(clock)
    shared = isinstance(strategy, host.FuturesHost)
    verified_clock = None
    history = None
    window_clock_provenance: list[dict[str, Any]] = []
    clock_request = getattr(strategy, "incremental_clock_request", None)
    if (
        clock_request is not None
        and selection_history is None
        and verify_clock_grid
        and timers is None
    ):
        from joseph_mini._clock_admission import _admit_incremental_clock

        try:
            request = clock_request()
            if request is not None:
                grid, fields = request
                if inputs.minute_bindings:
                    grid = bind_minute_grid(grid, inputs.minute_bindings)
                if set(grid) != cells:
                    raise ValueError("incremental clock grid must cover all declared clock cells")
                if admitted is None:
                    window = inputs.windows[clock]
                    revisions = []
                    by_day = _cells_by_day(cells)
                    for day in sorted(by_day, key=str):
                        provider, result = window.select(by_day.pop(day))
                        revisions.extend(result.revisions)
                        window_clock_provenance.append(
                            host._window_provenance(clock, provider, result, window)
                        )
                    admitted = PreflightResult(
                        host._coalesce_scoped_revisions(revisions), [], {"revisions": []}
                    )
                from joseph_dal import verify as dal_verify

                covers = getattr(dal_verify, "replay_verification_covers", None)
                keep_history = (
                    set(inputs.strategy_cells) == {clock}
                    and covers is not None
                    and covers(scoped.revision for scoped in admitted.revisions)
                )
                proof = _admit_incremental_clock(
                    clock, admitted, grid, fields, keep_history=keep_history
                )
                verified_clock, history = proof.capability, proof.history
                if history is not None and window_clock_provenance:
                    inputs.provenance.extend(window_clock_provenance)
                del request, grid
        except (TypeError, ValueError) as exc:
            raise host.BatchError(f"incremental clock admission failed: {exc}") from exc
    if history is not None:
        for day in days:
            first_day = host._window_days(day, calendar, declaration.lookback_sessions)[0]
            start, _ = history.window(first_day, day)
            first_index, stop = history.window(day, day)
            yield history.timestamps[first_index] if first_index < stop else None
            day_decisions: list[WeightDecision] = []
            day_views: dict[datetime, Any] = {}
            view = None
            try:
                for index in range(first_index, stop):
                    stamp = history.timestamps[index]
                    if (
                        index > first_index
                        and history.timestamps[index - 1] == stamp
                        and (shared or host._has_selector_evidence(strategy))
                    ):
                        continue
                    view = host._decision_view(history.view(clock, stamp, start, stop, day))
                    recorded = len(getattr(strategy, "decisions", ()))
                    decision = host._call_weight_decision(strategy, stamp, view)
                    evidence_hook = getattr(strategy, "selection_evidence", None)
                    if callable(evidence_hook):
                        inputs.selector_evidence[stamp] = host._read_selection_evidence(
                            strategy, stamp, view
                        )
                        host._record_selection_evidence(
                            strategy, recorded, inputs.selector_evidence[stamp]
                        )
                    if keep_views:
                        if stamp in day_views:
                            raise host.BatchError(f"duplicate decision view at {stamp}")
                        day_views[stamp] = view
                    day_decisions.append(decision)
            except BaseException:
                day_views.clear()
                view = None
                raise
            view = None
            yield day_decisions, day_views
        return

    cache: dict[date, Any] = {}
    for day in days:
        decisions: list[WeightDecision] = []
        day_views = {}
        with closing(stream := host._weight_events(inputs, clock, host._cells_on(cells, (day,)))):
            day_events = (
                (stamp, row)
                for stamp, row in stream
                if host._trading_day(row.get("day"), clock) == day
            )
            first = next(day_events, None)
            yield first[0] if first is not None else None
            try:
                if timers is not None:
                    rows = [row for _, row in chain((first,) if first else (), day_events)]
                    decisions, timer_views = timers.day(
                        day,
                        rows,
                        lambda at, day=day: host._weight_view(
                            inputs, declaration, day, calendar, at, cache, verified_clock
                        ),
                    )
                    if keep_views:
                        day_views.update(timer_views)
                clock_events = (
                    chain((first,) if first is not None else (), day_events)
                    if timers is None
                    else ()
                )
                for stamp, row in clock_events:
                    if shared:
                        known = host._instant(row.get("known_at"))
                        observed = host._instant(row.get("timestamp"))
                        if observed is None or observed > stamp or known is None or known > stamp:
                            raise host.BatchError(f"invalid admitted clock event on {day}")
                    if (
                        (shared or host._has_selector_evidence(strategy))
                        and decisions
                        and decisions[-1].as_of == stamp
                    ):
                        continue
                    decisions.append(
                        host._weight_decisions(
                            strategy,
                            declaration,
                            inputs,
                            day,
                            calendar,
                            stamp,
                            cache,
                            clock if shared else verified_clock,
                            day_views if keep_views else None,
                            selection_history,
                        )
                    )
            except BaseException:
                day_views.clear()
                raise
        yield decisions, day_views
