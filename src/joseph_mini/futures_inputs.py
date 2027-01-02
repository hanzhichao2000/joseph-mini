"""Admitted futures windows, selector snapshots and point-in-time field access."""

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from itertools import groupby
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple
from zoneinfo import ZoneInfo

from joseph_mini.as_of import _visible_row
from joseph_mini.capabilities import (
    FUTURE_BAR_MINUTE_INTERVAL,
    FUTURE_CONTRACT_CATALOG,
)
from joseph_mini.settlement_quality import SettlementQuality, settlement_prices
from joseph_mini.trading.models import Bar
from joseph_mini.trading.position import MarginRates
from joseph_mini.weight_types import (
    CONTRACT_BARS,
    CONTRACT_DAY,
    DailySnapshot,
    WeightStrategyError,
    aware_clock,
    local_time,
    row_day,
)

if TYPE_CHECKING:
    from joseph_mini.futures_terms import FuturesTerms

_SNAPSHOT_SCALARS = (type(None), bool, int, float, str, bytes, date, datetime, Decimal)


@dataclass(frozen=True)
class _ObservedSnapshot(DailySnapshot):
    """Keep the observation ceiling separate from the selector decision."""

    observation_cutoff: datetime | None = None


def _snapshot_row(row: Mapping[str, Any]) -> dict[str, Any]:
    memo: dict[int, Any] = {}
    return {
        key: value if type(value) in _SNAPSHOT_SCALARS else deepcopy(value, memo)
        for key, value in row.items()
    }


def _fixed_catalog_receipt(
    selector: str,
    day: date,
    previous_day: date,
    cutoff: datetime,
    instance: str,
    catalogs: Sequence[tuple[Any, Any]],
    observation_cutoff: datetime | None = None,
) -> Any:
    """Bind an exact physical ID to verified, causally complete catalog evidence."""
    import json
    from importlib.metadata import version

    from joseph_dal.universe_filter import Receipt, admitted_catalog

    visible_at = observation_cutoff or cutoff
    matches: list[tuple[Mapping[str, Any], tuple[str, ...], tuple[str, ...]]] = []
    seen: dict[str, Mapping[str, Any]] = {}
    if not catalogs:
        raise WeightStrategyError("fixed composite requires an admitted catalog scope")
    try:
        for cell, result in catalogs:
            if (
                getattr(cell, "capability_id", None) != FUTURE_CONTRACT_CATALOG
                or getattr(cell, "day", None) != previous_day
                or not isinstance(getattr(cell, "symbol", None), str)
            ):
                raise ValueError("invalid catalog scope")
            rows, identities = admitted_catalog(result, cell, visible_at)
            cell_matches: list[Mapping[str, Any]] = []
            eligible_symbols: list[str] = []
            for row in rows:
                if not isinstance(row, Mapping) or row.get("product") != cell.symbol:
                    raise ValueError("invalid catalog product")
                symbol, listing, maturity, known = (
                    row.get(k) for k in ("symbol", "listing_date", "maturity_date", "known_at")
                )
                clocks = row.get("field_known_at")
                if (
                    not isinstance(symbol, str)
                    or not symbol
                    or type(listing) is not date
                    or type(maturity) is not date
                    or maturity < listing
                    or not isinstance(known, datetime)
                    or known.utcoffset() is None
                    or known > visible_at
                    or not isinstance(clocks, Mapping)
                ):
                    raise ValueError("invalid catalog metadata")
                for name in ("symbol", "product", "listing_date", "maturity_date"):
                    clock = clocks.get(name)
                    if (
                        not isinstance(clock, datetime)
                        or clock.utcoffset() is None
                        or clock > visible_at
                    ):
                        raise ValueError("invalid catalog metadata clock")
                if symbol in seen and seen[symbol] != row:
                    raise ValueError("conflicting catalog contract")
                seen[symbol] = row
                if listing <= previous_day and maturity >= day:
                    eligible_symbols.append(symbol)
                    if symbol == selector:
                        cell_matches.append(row)
            for row in cell_matches:
                matches.append((row, identities, tuple(sorted(set(eligible_symbols)))))
        if len(matches) != 1 or not matches[0][1]:
            raise ValueError("missing or ambiguous fixed contract")
    except (TypeError, ValueError) as exc:
        raise WeightStrategyError(f"fixed composite catalog evidence: {exc}") from exc
    return Receipt(
        "catalog",
        "fixed",
        selector,
        instance,
        (
            ("catalog_product", str(matches[0][0]["product"])),
            ("catalog_peers", json.dumps(matches[0][2], separators=(",", ":"))),
        ),
        matches[0][1],
        day,
        previous_day,
        cutoff,
        version("joseph-dal"),
    )


class _BarInput(NamedTuple):
    timestamp: datetime
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    point: bool
    limit_up: float | None
    limit_down: float | None
    interval: int
    execution_point: Literal["open", "valuation"] | None = None
    opening_capacity: float | None = None


@dataclass
class FuturesInputs:
    """Index admitted observations and bind one selection per day and selector."""

    products: tuple[str, ...]
    timezone: str
    identity: str
    decision_timing: str | None = None
    research: bool = False
    quality: SettlementQuality | None = None
    instance: str | None = None
    calendar: tuple[date, ...] = ()
    settlement_cutoffs: Mapping[date, datetime] | None = None
    session_close: Mapping[date, datetime] | None = None
    bar_interval: int = FUTURE_BAR_MINUTE_INTERVAL
    margin_class: Literal["speculative", "hedging"] = "speculative"
    futures_terms: "FuturesTerms | None" = None
    settled_open: bool = False
    zone: ZoneInfo = field(init=False)
    bars: dict[tuple[date, datetime, str], Bar] = field(default_factory=dict, init=False)
    _bar_rows: dict[tuple[date, datetime, str], Mapping[str, Any]] = field(
        default_factory=dict, init=False
    )
    _bar_arrivals: dict[tuple[date, datetime, str], datetime] = field(
        default_factory=dict, init=False
    )
    bars_by_day: dict[date, dict[str, list[Bar]]] = field(default_factory=dict, init=False)
    _bar_inputs: dict[date, list[_BarInput]] = field(default_factory=dict, init=False)
    _incremental_bars: bool = field(default=False, init=False, repr=False)
    _bar_snapshots: dict[date, list[tuple[tuple[date, datetime, str], dict[str, Any]]]] = field(
        default_factory=dict, init=False
    )
    _contract_rows: list[dict[str, Any]] = field(default_factory=list, init=False)
    _contract_ranges: dict[date, range] = field(default_factory=dict, init=False)
    _contract_indices: dict[str, list[tuple[date, int]]] = field(default_factory=dict, init=False)
    _economic_index: dict[tuple[date, str, str], tuple[list[datetime], list[Any]]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if type(self.settled_open) is not bool:
            raise WeightStrategyError("settled_open must be a boolean")
        if self.futures_terms is not None and self.futures_terms.margin_class != self.margin_class:
            raise WeightStrategyError("execution terms and strategy margin classes disagree")
        try:
            self.zone = ZoneInfo(self.timezone)
        except Exception as exc:
            raise WeightStrategyError("invalid strategy timezone") from exc

    _daily_snapshots: dict[date, DailySnapshot] = field(default_factory=dict, init=False)
    _selector_snapshots: dict[tuple[date, str], DailySnapshot] = field(
        default_factory=dict, init=False
    )

    def prepare_snapshot(
        self,
        day: date,
        previous_day: date,
        cutoff: datetime,
        selector: str,
        plugin: Any,
        admitted_inputs: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> DailySnapshot:
        if previous_day >= day or cutoff.utcoffset() is None or not selector:
            raise WeightStrategyError("invalid daily snapshot inputs")
        observation_cutoff = admitted_inputs.get("_observation_cutoff", cutoff)
        if (
            not isinstance(observation_cutoff, datetime)
            or observation_cutoff.utcoffset() is None
            or observation_cutoff > cutoff
        ):
            raise WeightStrategyError("invalid selector observation cutoff")
        key = (day, selector)
        if key in self._selector_snapshots:
            snapshot = self._selector_snapshots[key]
            if (
                snapshot.previous_day != previous_day
                or snapshot.cutoff != cutoff
                or (getattr(snapshot, "observation_cutoff", None) or snapshot.cutoff)
                != observation_cutoff
            ):
                raise WeightStrategyError("daily snapshot identity changed")
            return snapshot
        primary = self._daily_snapshots.get(day)
        if primary is not None and (
            primary.previous_day != previous_day or primary.cutoff != cutoff
        ):
            raise WeightStrategyError("daily snapshot identity changed")
        from joseph_dal import is_selector

        if is_selector(selector):
            from joseph_dal.universe_filter import DataError, NormalNull, Receipt, Resolved

            if plugin is None:
                raise WeightStrategyError("selector requires an activated Universe plugin")
            inputs = dict(admitted_inputs)
            inputs.pop("_observation_cutoff", None)
            inputs["cutoff"] = cutoff
            result = plugin.resolve(
                day, previous_day, inputs, selector, self.instance or self.identity, dict(config)
            )
            if isinstance(result, DataError):
                raise WeightStrategyError(
                    f"Universe data error on {day} for {self.identity} {selector}: {result.cause}"
                )
            if isinstance(result, (Resolved, NormalNull)):
                receipt = result.receipt
                if not isinstance(receipt, Receipt) or (
                    receipt.day != day
                    or receipt.previous_day != previous_day
                    or receipt.selector != selector
                    or receipt.instance != (self.instance or self.identity)
                    or receipt.cutoff != cutoff
                ):
                    raise WeightStrategyError("selector receipt conflicts with snapshot")
            if isinstance(result, Resolved):
                if not isinstance(result.contract, str) or not result.contract:
                    raise WeightStrategyError("resolved selector requires a physical contract")
                snapshot = _ObservedSnapshot(
                    day,
                    previous_day,
                    selector,
                    cutoff,
                    result.contract,
                    receipt=result.receipt,
                    observation_cutoff=observation_cutoff,
                )
            elif isinstance(result, NormalNull):
                snapshot = _ObservedSnapshot(
                    day,
                    previous_day,
                    selector,
                    cutoff,
                    None,
                    result.reason,
                    result.receipt,
                    observation_cutoff=observation_cutoff,
                )
            else:
                raise WeightStrategyError("invalid Universe plugin result")
        elif any(marker in selector for marker in ("%", "@", "$", "*")):
            raise WeightStrategyError("invalid Universe selector")
        else:
            receipt = None
            if "fixed_catalogs" in admitted_inputs:
                receipt = _fixed_catalog_receipt(
                    selector,
                    day,
                    previous_day,
                    cutoff,
                    self.instance or self.identity,
                    admitted_inputs["fixed_catalogs"],
                    observation_cutoff,
                )
            snapshot = _ObservedSnapshot(
                day,
                previous_day,
                selector,
                cutoff,
                selector,
                receipt=receipt,
                observation_cutoff=observation_cutoff,
            )
        self._selector_snapshots[key] = snapshot
        self._daily_snapshots.setdefault(day, snapshot)
        return snapshot

    def load(
        self,
        events: Mapping[str, Sequence[Mapping[str, Any]]],
        calendar: Sequence[date],
        bar_arrivals: Mapping[tuple[date, datetime, str], datetime] | None = None,
    ) -> dict[date, list[_BarInput]]:
        """Index future-bar rows and snapshot host bar inputs for replay."""
        self.calendar = tuple(calendar)
        bar_rows = self.load_bars(events.get(CONTRACT_BARS, ()), bar_arrivals)
        ordered_rows = sorted(events.get(CONTRACT_DAY, ()), key=self._row_day)
        self._contract_rows.clear()
        self._contract_ranges.clear()
        self._contract_indices.clear()
        self._economic_index.clear()
        for day, day_rows in groupby(ordered_rows, key=self._row_day):
            start = len(self._contract_rows)
            for event in day_rows:
                row = dict(event)
                self._contract_indices.setdefault(row["symbol"], []).append(
                    (day, len(self._contract_rows))
                )
                self._contract_rows.append(row)
            self._contract_ranges[day] = range(start, len(self._contract_rows))
        return bar_rows

    def load_bars(
        self,
        rows: Iterable[Mapping[str, Any]],
        arrivals: Mapping[tuple[date, datetime, str], datetime] | None = None,
    ) -> dict[date, list[_BarInput]]:
        normalized = {
            (day, self._local(stamp), symbol): arrival
            for (day, stamp, symbol), arrival in (arrivals or {}).items()
        }
        by_day = self._partition_bars(rows)
        keys: Iterable[tuple[date, datetime, str]]
        if self._incremental_bars:
            keys = normalized.keys()
        else:
            retained_keys = set(self._bar_rows)
            for key in self._bar_arrivals.keys() - retained_keys:
                del self._bar_arrivals[key]
            keys = retained_keys
        for key in keys:
            if key in normalized:
                if self._bar_arrivals.get(key) != normalized[key]:
                    self._bar_arrivals[key] = normalized[key]
            else:
                self._bar_arrivals.pop(key, None)
        return by_day

    def _extend_valuations(
        self,
        day: date,
        points: Sequence[tuple[datetime, Any]],
        lookback: int,
        calendar: tuple[date, ...],
    ) -> None:
        """Add newly resolved close marks without admitting a second opening."""
        from joseph_mini.daily_futures import _ExecutionPoint

        for arrival, row in points:
            key = (day, self._local(row["timestamp"]), row["symbol"])
            if (
                row_day(row) != day
                or row.get("_trusted_execution_point") is not _ExecutionPoint.VALUATION
                or key in self._bar_rows
            ):
                raise WeightStrategyError("invalid additional valuation")
            self._bar_arrivals[key] = arrival
        rows = self._partition_bars((row for _, row in points), extend_day=day)
        self.retain_bar_window(day, lookback, calendar, rows)

    def _partition_bars(
        self, rows: Iterable[Mapping[str, Any]], *, extend_day: date | None = None
    ) -> dict[date, list[_BarInput]]:
        # Timestamp order does not imply trading-day order when night sessions overlap.
        grouped: dict[date, list[tuple[tuple[date, datetime, str], Mapping[str, Any]]]] = {}
        seen: set[tuple[date, datetime, str]] = set()
        opening_points: set[tuple[date, str]] = set()
        cell_intervals: dict[tuple[date, Any], set[int]] = {}
        for row in rows:
            day = self._row_day(row)
            if self.settled_open:
                from joseph_mini.daily_futures import _ExecutionPoint

                trusted = row.get("_trusted_execution_point")
                if trusted not in (_ExecutionPoint.OPEN, _ExecutionPoint.VALUATION):
                    raise WeightStrategyError("settled opening execution requires admitted points")
                if trusted is _ExecutionPoint.OPEN:
                    opening_key = (day, row["symbol"])
                    if opening_key in opening_points or any(
                        item.execution_point == "open" and item.symbol == row["symbol"]
                        for item in self._bar_inputs.get(day, ())
                    ):
                        raise WeightStrategyError("duplicate opening point for contract and day")
                    opening_points.add(opening_key)
            if not row.get("_point_observation", False):
                interval = row.get("interval", self.bar_interval)
                if type(interval) is not int or interval <= 0:
                    raise WeightStrategyError(f"invalid {CONTRACT_BARS} interval {interval!r}")
                cell = (day, row.get("subject", row.get("product")))
                cell_intervals.setdefault(cell, set()).add(interval)
            stamp = row["timestamp"]
            if self.futures_terms is not None and self.decision_timing == "next_open":
                from joseph_mini.futures_terms import next_open_bar_end

                try:
                    stamp = next_open_bar_end(row)
                except ValueError as exc:
                    raise WeightStrategyError(str(exc)) from exc
            key = (day, self._local(stamp), row["symbol"])
            if key in seen:
                raise WeightStrategyError("duplicate contract bar")
            seen.add(key)
            grouped.setdefault(day, []).append((key, row))
        for (day, subject), intervals in cell_intervals.items():
            listed = ", ".join(map(str, sorted(intervals)))
            if len(intervals) > 1:
                raise WeightStrategyError(
                    f"{CONTRACT_BARS} cell {subject} on {day} carries rows of several intervals: "
                    f"{listed}"
                )
            if intervals != {self.bar_interval}:
                raise WeightStrategyError(
                    f"{CONTRACT_BARS} cell {subject} on {day} has row interval {listed} that "
                    f"differs from the instance bar interval {self.bar_interval}"
                )
        for session in () if self._incremental_bars else self._bar_inputs.keys() - grouped.keys():
            del self._bar_inputs[session]
            del self._bar_snapshots[session]
            for bars in self.bars_by_day.pop(session, {}).values():
                for bar in bars:
                    self.bars.pop((session, bar.timestamp, bar.symbol), None)
        for key in () if self._incremental_bars else self._bar_rows.keys() - seen:
            del self._bar_rows[key]
        for session, session_rows in grouped.items():
            if session == extend_day:
                previous = self._bar_snapshots.get(session, ())
                session_rows[:0] = previous
                seen.update(key for key, _ in previous)
            if self._bar_snapshots.get(session) == session_rows:
                continue
            for old_key, _ in self._bar_snapshots.get(session, ()):
                if old_key not in seen:
                    self._bar_rows.pop(old_key, None)
                    self._bar_arrivals.pop(old_key, None)
            for day_bars in self.bars_by_day.pop(session, {}).values():
                for item in day_bars:
                    self.bars.pop((session, item.timestamp, item.symbol), None)
            self._bar_snapshots[session] = [(key, _snapshot_row(row)) for key, row in session_rows]
            self._bar_inputs[session] = [
                _BarInput(
                    key[1],
                    key[2],
                    row["open"],
                    row["high"],
                    row["low"],
                    row["close"],
                    row["volume"],
                    row.get("_point_observation", False),
                    row.get("_limit_up"),
                    row.get("_limit_down"),
                    row.get("interval", self.bar_interval),
                    row["_trusted_execution_point"].value if self.settled_open else None,
                    (
                        row["opening_capacity"]
                        if self.settled_open
                        and row["_trusted_execution_point"] is _ExecutionPoint.OPEN
                        else None
                    ),
                )
                for key, row in session_rows
            ]
            for key, row in session_rows:
                self._bar_rows[key] = (
                    {
                        name: value
                        for name, value in row.items()
                        if name != "_trusted_execution_point"
                    }
                    if self.settled_open
                    else row
                )
        return dict(self._bar_inputs)

    def retain_bar_window(
        self,
        day: date,
        lookback: int,
        calendar: Sequence[date],
        rows_by_day: Mapping[date, Sequence[_BarInput]],
    ) -> None:
        index = bisect_left(calendar, day)
        window = (*calendar[max(0, index - lookback) : index], day)
        window_set = set(window)
        for expired in self._bar_inputs.keys() - window_set:
            del self._bar_inputs[expired]
            del self._bar_snapshots[expired]
        for key in list(self._bar_rows):
            if key[0] not in window_set:
                del self._bar_rows[key]
                self._bar_arrivals.pop(key, None)
        for expired in self.bars_by_day.keys() - window_set:
            for symbol, bars in self.bars_by_day.pop(expired).items():
                for bar in bars:
                    key = (expired, bar.timestamp, symbol)
                    del self.bars[key]
                    self._bar_rows.pop(key, None)
                    self._bar_arrivals.pop(key, None)
        for session in window:
            if session in self.bars_by_day:
                continue
            day_bars: dict[str, list[Bar]] = {}
            for row in rows_by_day.get(session, ()):
                bar = Bar(
                    timestamp=row.timestamp,
                    open_time=(
                        row.timestamp
                        if row.point
                        else row.timestamp - timedelta(minutes=row.interval)
                    ),
                    trading_date=session,
                    symbol=row.symbol,
                    open=row.open,
                    high=row.high,
                    low=row.low,
                    close=row.close,
                    volume=row.volume,
                    limit_up=row.limit_up,
                    limit_down=row.limit_down,
                    execution_point=row.execution_point,
                    opening_capacity=row.opening_capacity,
                )
                self.bars[(session, row.timestamp, row.symbol)] = bar
                day_bars.setdefault(row.symbol, []).append(bar)
            self.bars_by_day[session] = day_bars

    _row_day = staticmethod(row_day)

    def _day_rows(self, day: date) -> Iterable[Mapping[str, Any]]:
        return (self._contract_rows[index] for index in self._contract_ranges.get(day, range(0)))

    def _local(self, value: datetime | str) -> datetime:
        return local_time(value, self.zone)

    def _aware(self, stamp: datetime) -> datetime:
        return stamp.replace(tzinfo=self.zone)

    def _cutoff(self, rows: Iterable[Mapping[str, Any]]) -> datetime:
        """The latest future-bar timestamp, naive in the strategy timezone."""
        stamps = [self._local(row["timestamp"]) for row in rows if row.get("timestamp")]
        if not stamps:
            raise WeightStrategyError("future-bar rows carry no timestamp")
        return max(stamps)

    _clock = staticmethod(aware_clock)

    def _opportunity(self, day: date, timestamp: datetime, managed: set[str]) -> dict[str, Bar]:
        as_of = (
            self._aware(timestamp)
            if self.decision_timing == "next_close" or self.settled_open
            else None
        )
        return {name: self._bar(day, timestamp, name, as_of) for name in sorted(managed)}

    def _margin_rates(self, day: date, contract: str, as_of: datetime) -> MarginRates:
        if self.settled_open and self._local(as_of).date() < day:
            # Both planned legs and actual residual positions/orders need tomorrow's
            # effective schedule at today's decision, before any opening observation.
            admit = getattr(self.futures_terms, "admit_day", None)
            if callable(admit):
                admit(day, {contract}, as_of, opening_symbols=set())
        prefix = "hedge_" if self.margin_class == "hedging" else ""
        return MarginRates(
            long=float(self._economic_field(day, contract, f"{prefix}margin_rate_long", as_of)),
            short=float(self._economic_field(day, contract, f"{prefix}margin_rate_short", as_of)),
        )

    def _economic_field(self, day: date, contract: str, name: str, as_of: datetime) -> Any:
        if self.futures_terms is not None:
            try:
                return self.futures_terms.validate(day, contract, as_of)[name]
            except ValueError as exc:
                raise WeightStrategyError(str(exc)) from exc
        key = (day, contract, name)
        if key not in self._economic_index:
            previous = max(
                (
                    d
                    for d, symbol, field_name in self._economic_index
                    if symbol == contract and field_name == name and d < day
                ),
                default=None,
            )
            if previous is None:
                clocks: list[datetime] = []
                values: list[Any] = []
            else:
                old_clocks, old_values = self._economic_index[(previous, contract, name)]
                clocks, values = old_clocks.copy(), old_values.copy()
            indices = self._contract_indices.get(contract, ())
            start = bisect_right(indices, (previous, len(self._contract_rows))) if previous else 0
            end = bisect_right(indices, (day, len(self._contract_rows)))
            for row_day, index in indices[start:end]:
                row = self._contract_rows[index]
                if name not in row:
                    continue
                published = self._field_clock(row, name)
                if published is not None:
                    position = bisect_left(clocks, published)
                    if position == len(clocks) or clocks[position] != published:
                        clocks.insert(position, published)
                        values.insert(position, row[name])
            self._economic_index[key] = (clocks, values)
        clocks, values = self._economic_index[key]
        index = bisect_right(clocks, as_of) - 1
        if index < 0:
            raise WeightStrategyError(
                f"missing {name} for {contract} at cutoff {as_of.isoformat()}"
            )
        return values[index]

    def _field_clock(self, row: Mapping[str, Any], name: str) -> datetime | None:
        if "availability" in row:
            availability = row.get("availability")
            return (
                self._clock(availability.get(name)) if isinstance(availability, Mapping) else None
            )
        return self._clock(row.get("known_at", row.get("timestamp")))

    def _settlement_prices(
        self,
        day_rows: Iterable[Mapping[str, Any]],
        required: set[str],
        day: date,
        cutoff: datetime,
    ) -> dict[str, float]:
        return settlement_prices(
            day_rows,
            required,
            day,
            cutoff,
            settled_open=self.settled_open,
            explicit_cutoff=self.settlement_cutoffs is not None,
            quality=self.quality,
        )

    def _has_price(self, day: date, timestamp: datetime, symbol: str, as_of: datetime) -> bool:
        try:
            self._bar(day, timestamp, symbol, as_of)
        except WeightStrategyError:
            return False
        return True

    def _bar(
        self, day: date, timestamp: datetime, symbol: str, as_of: datetime | None = None
    ) -> Bar:
        key = (day, timestamp, symbol)
        if (
            key not in self.bars
            and as_of is not None
            and (self.decision_timing == "next_close" or self.settled_open)
        ):
            candidates = [
                bar.timestamp
                for bar in self.bars_by_day.get(day, {}).get(symbol, ())
                if bar.timestamp <= timestamp
            ]
            if candidates:
                key = (day, max(candidates), symbol)
        try:
            if as_of is not None:
                row = _visible_row(self._bar_rows[key], as_of, False)
                arrival = self._bar_arrivals.get(key)
                if row is None or "close" not in row or (arrival is not None and arrival > as_of):
                    raise KeyError(symbol)
            return self.bars[key]
        except KeyError as exc:
            raise WeightStrategyError(
                f"missing contract bar for {symbol} at {timestamp.isoformat()}"
            ) from exc

    def snapshot(self, day: date) -> DailySnapshot | None:
        return self._daily_snapshots.get(day)

    def bind_primary(self, day: date, snapshot: DailySnapshot) -> None:
        self._daily_snapshots[day] = snapshot

    def bind_minute_snapshot(self, snapshot: DailySnapshot) -> None:
        """Keep admission and replay on the same selector and physical contract."""
        self.bind_selector(snapshot)
        self.bind_primary(snapshot.day, snapshot)

    def bind_selector(self, snapshot: DailySnapshot) -> None:
        key = (snapshot.day, snapshot.selector)
        if self._selector_snapshots.setdefault(key, snapshot) != snapshot:
            raise WeightStrategyError("daily snapshot identity changed")

    def selector_history(self) -> Mapping[tuple[date, str], DailySnapshot]:
        return MappingProxyType(self._selector_snapshots)

    @contextmanager
    def snapshot_transaction(self) -> Iterator[None]:
        primary = self._daily_snapshots.copy()
        selectors = self._selector_snapshots.copy()
        try:
            yield
        except Exception:
            self._daily_snapshots = primary
            self._selector_snapshots = selectors
            raise

    def has_day(self, day: date) -> bool:
        return day in self._contract_ranges

    def visible_products(self, contract: str, day: date, cutoff: datetime) -> set[Any]:
        return {
            visible.get("product")
            for source_day, index in self._contract_indices.get(contract, ())
            if source_day <= day
            and (visible := _visible_row(self._contract_rows[index], cutoff.astimezone(UTC), True))
            is not None
        }
