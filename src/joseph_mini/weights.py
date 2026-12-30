"""Weight strategies: framework data, daily universe snapshots and portfolio sizing."""

from bisect import bisect_left, bisect_right
from collections.abc import Generator, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from itertools import groupby
from math import isclose, isfinite
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast
from zoneinfo import ZoneInfo

from joseph_mini.as_of import _field_clocks, _visible_row
from joseph_mini.capabilities import (
    FUTURE_BAR,
    FUTURE_BAR_MINUTE,
    FUTURE_BAR_MINUTE_INTERVAL,
    FUTURE_CONTRACT_CATALOG,
)
from joseph_mini.portfolio import Allocation, SettledLots, SettledSizing

if TYPE_CHECKING:
    from joseph_mini.batch import TargetBuilder
    from joseph_mini.batch_replay import ReplayDay
    from joseph_mini.futures_terms import FuturesTerms
from joseph_mini.trading.models import Bar, Position
from joseph_mini.trading.position import MarginRates

CONTRACT_BARS = FUTURE_BAR_MINUTE
CONTRACT_DAY = FUTURE_BAR


_SNAPSHOT_SCALARS = (type(None), bool, int, float, str, bytes, date, datetime, Decimal)


def _snapshot_row(row: Mapping[str, Any]) -> dict[str, Any]:
    memo: dict[int, Any] = {}
    return {
        key: value if type(value) in _SNAPSHOT_SCALARS else deepcopy(value, memo)
        for key, value in row.items()
    }


class WeightStrategyError(ValueError):
    """A weight strategy or its framework inputs are unusable; the message is safe to show."""


def _opening_cutoffs(
    day: date,
    opportunities: Sequence[tuple[str, float, set[str], dict[str, Bar]]],
    unfinished: Iterable[str],
    bars_by_symbol: Mapping[str, Sequence[Bar]],
    aware: Any,
) -> dict[str, datetime]:
    cutoffs: dict[str, datetime] = {}
    for _, _, managed, bars in opportunities:
        for name in managed:
            bar = bars.get(name)
            if bar is None:
                raise WeightStrategyError(f"missing opening bar for {name} on {day}")
            at = aware(bar.open_time)
            cutoffs[name] = min(cutoffs.get(name, at), at)
    for name in unfinished:
        pending_bars = bars_by_symbol.get(name)
        if not pending_bars:
            raise WeightStrategyError(f"missing opening bar for {name} on {day}")
        at = aware(min(bar.open_time for bar in pending_bars))
        cutoffs[name] = min(cutoffs.get(name, at), at)
    return cutoffs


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


@dataclass(frozen=True)
class _PreparedPhysicalTarget:
    contract: str | None
    quantity: float | None


@dataclass(frozen=True)
class _PreparedCompositeTarget:
    as_of: datetime
    contract: str
    product: str
    weight: float
    quantity: float = 0.0


def _prepare_composite(
    builder: Any,
    as_of: datetime,
    signals: Sequence[Mapping[str, Any]],
    context: Any,
    products: tuple[str, ...],
    *,
    deferred: bool = False,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Resolve all contributions before asking the strategy to allocate."""
    from joseph_alpha.identity import SignalTarget, compose_targets  # type: ignore[import-untyped]

    resolved = []
    product_map: dict[str, str] = {}
    source_map: dict[str, list[dict[str, Any]]] = {}
    for item in signals:
        if not isinstance(item, Mapping) or set(item) != {"signal", "as_of", "selector", "weight"}:
            raise WeightStrategyError("invalid composite signal")
        stamp, selector, weight = item["as_of"], item["selector"], item["weight"]
        if (
            not isinstance(stamp, datetime)
            or stamp.utcoffset() is None
            or stamp.astimezone(UTC) != as_of.astimezone(UTC)
            or not isinstance(selector, str)
            or not selector.strip()
            or isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not isfinite(weight)
        ):
            raise WeightStrategyError("invalid composite signal")
        contract, product = context.composite_identity(selector, as_of)
        if product not in products or (
            contract in product_map and product_map[contract] != product
        ):
            raise WeightStrategyError("ambiguous composite product mapping")
        product_map[contract] = product
        resolved.append(SignalTarget(item["signal"], stamp, contract, weight))
        source_map.setdefault(contract, []).append(dict(item))
    combined = compose_targets(resolved)
    for item in combined:
        price, multiplier = (
            context.price(item.contract, as_of),
            context.multiplier(item.contract, as_of),
        )
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) or v <= 0
            for v in (price, multiplier)
        ):
            raise WeightStrategyError("invalid composite sizing inputs")
    build = getattr(builder, "build_composite_targets", None)
    if not callable(build):
        raise WeightStrategyError("composite strategy requires build_composite_targets")
    pairs = (
        [
            (
                _PreparedCompositeTarget(
                    as_of, item.contract, product_map[item.contract], item.weight
                ),
                item,
            )
            for item in combined
        ]
        if deferred
        else list(build(as_of, resolved, product_map, context))
    )
    if len(pairs) != len(combined):
        raise WeightStrategyError("invalid composite target count")
    weights, targets, sources = [], [], []
    for pair, expected in zip(pairs, combined, strict=True):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise WeightStrategyError("invalid composite target")
        target, actual = pair
        product = product_map[expected.contract]
        qty = getattr(target, "quantity", None)
        if (
            actual != expected
            or getattr(target, "as_of", None) != as_of
            or getattr(target, "contract", None) != expected.contract
            or getattr(target, "product", None) != product
            or getattr(target, "weight", None) != expected.weight
            or isinstance(qty, bool)
            or not isinstance(qty, (int, float))
            or not isfinite(qty)
        ):
            raise WeightStrategyError("invalid composite target")
        weights.append((product, expected.weight))
        targets.append(target)
        sources.append(source_map[expected.contract])
    return weights, targets, sources


def _fixed_catalog_receipt(
    selector: str,
    day: date,
    previous_day: date,
    cutoff: datetime,
    instance: str,
    catalogs: Sequence[tuple[Any, Any]],
) -> Any:
    """Bind an exact physical ID to verified, causally complete catalog evidence."""
    import json
    from importlib.metadata import version

    from joseph_dal.universe_filter import Receipt, admitted_catalog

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
            rows, identities = admitted_catalog(result, cell, cutoff)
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
                    or known > cutoff
                    or not isinstance(clocks, Mapping)
                ):
                    raise ValueError("invalid catalog metadata")
                for name in ("symbol", "product", "listing_date", "maturity_date"):
                    clock = clocks.get(name)
                    if (
                        not isinstance(clock, datetime)
                        or clock.utcoffset() is None
                        or clock > cutoff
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


def _universe_evidence(
    snapshot: DailySnapshot | None,
) -> tuple[dict[str, str] | None, dict[str, Any] | None]:
    if snapshot is not None:
        receipt = snapshot.receipt
        if receipt is None:
            return None, None
        return {"name": receipt.rule, "version": receipt.plugin_version}, {
            "plugin": receipt.plugin,
            "rule": receipt.rule,
            "selector": receipt.selector,
            "instance": receipt.instance,
            "filters": dict(receipt.filters),
            "input_identities": list(receipt.input_identities),
            "day": receipt.day.isoformat(),
            "previous_day": receipt.previous_day.isoformat(),
            "cutoff": receipt.cutoff.isoformat(),
            "plugin_version": receipt.plugin_version,
        }
    return None, None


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
class WeightReplay:
    """Turns a weight strategy's targets into engine days."""

    products: tuple[str, ...]
    timezone: str
    allocation: Allocation
    share: float
    identity: str
    builder: "TargetBuilder"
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
    universe: list[dict[str, Any]] = field(default_factory=list, init=False)
    context: dict[tuple[date, int], dict[str, Any]] = field(default_factory=dict, init=False)
    recorded_decisions: list[dict[str, Any]] = field(default_factory=list, init=False)
    target_counts: dict[date, int] = field(default_factory=dict, init=False)
    gaps: list[dict[str, Any]] = field(default_factory=list, init=False)
    opportunity_sizing: dict[tuple[date, int], tuple[str, float, float, float]] = field(
        default_factory=dict, init=False
    )
    _sizing_inputs: dict[str, tuple[str, float, float, float]] = field(
        default_factory=dict, init=False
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

    def plan_security_day(
        self,
        day: date,
        rows: Iterable[Mapping[str, Any]],
        weights: Sequence[tuple[str, float]] | None,
        positions: Sequence[Position],
        *,
        lot_size: int,
        auxiliary: Iterable[str] = (),
    ) -> "ReplayDay":
        """Convert admitted, normalized security rows into one funded engine day.

        Suspended rows must already carry their admitted valuation mark; this
        method never manufactures a price or sizes against an unknown budget.
        """
        from joseph_mini.batch_replay import ReplayDay

        if type(lot_size) is not int or lot_size <= 0:
            raise WeightStrategyError("security lot size must be a positive integer")
        excluded = frozenset(auxiliary)
        bars: dict[str, Bar] = {}
        actions: dict[str, Mapping[str, Any]] = {}
        tradable: dict[str, bool] = {}
        stamps: set[datetime] = set()
        seen: set[str] = set()
        for row in rows:
            symbol = row.get("symbol")
            if not isinstance(symbol, str) or not symbol or symbol in seen:
                raise WeightStrategyError("invalid or duplicate security symbol")
            seen.add(symbol)
            if row.get("asset_type") == "INDEX":
                if symbol not in excluded or row.get("tradable", False) is not False:
                    raise WeightStrategyError("index cannot be a trading target")
                continue
            if row.get("asset_type") != "ETF":
                raise WeightStrategyError("security observation requires an explicit ETF identity")
            stamp = self._clock(row.get("timestamp"))
            known = self._clock(row.get("known_at"))
            price, volume = row.get("close"), row.get("volume")
            split, dividend = row.get("split", 1.0), row.get("dividend", 0.0)
            trading = row.get("tradable", True)
            if any(
                type(v) not in (int, float) or not isfinite(cast(float, v))
                for v in (price, volume, split, dividend)
            ):
                raise WeightStrategyError(f"invalid security observation for {symbol} on {day}")
            price, volume = cast(float, price), cast(float, volume)
            split, dividend = cast(float, split), cast(float, dividend)
            if (
                self._row_day(row) != day
                or stamp is None
                or known is None
                or known > stamp
                or stamp.astimezone(self.zone).date() != day
                or row.get("subject", symbol) != symbol
                or type(trading) is not bool
                or price <= 0
                or volume < 0
                or split <= 0
                or dividend < 0
            ):
                raise WeightStrategyError(f"invalid security observation for {symbol} on {day}")
            payment = row.get("payment")
            if dividend:
                try:
                    if not isinstance(payment, str) or date.fromisoformat(payment) < day:
                        raise ValueError
                except ValueError:
                    raise WeightStrategyError(f"invalid dividend for {symbol} on {day}") from None
            if split != 1 and symbol not in excluded and type(row.get("round_up")) is not bool:
                raise WeightStrategyError(f"missing split rounding for {symbol} on {day}")
            local = self._local(stamp)
            stamps.add(local)
            if symbol in excluded:
                continue
            ohl = (
                tuple(row.get(field) for field in ("open", "high", "low"))
                if trading
                else (None, None, None)
            )
            if all(value is None for value in ohl):
                opening, high, low = price, price, price
            elif any(
                type(value) not in (int, float)
                or not isfinite(cast(float, value))
                or cast(float, value) <= 0
                for value in ohl
            ):
                raise WeightStrategyError(f"invalid security OHLC for {symbol} on {day}")
            else:
                opening, high, low = cast(tuple[float, float, float], ohl)
                if high < max(opening, low, price) or low > min(opening, high, price):
                    raise WeightStrategyError(f"invalid security OHLC for {symbol} on {day}")
            tradable[symbol] = trading
            bars[symbol] = Bar(
                symbol=symbol,
                trading_date=day,
                share_split=split != 1,
                timestamp=local,
                open_time=local,
                open=opening,
                high=high,
                low=low,
                close=price,
                volume=volume if trading else 0,
                limit_up=row.get("limit_up"),
                limit_down=row.get("limit_down"),
            )
            if dividend or split != 1:
                actions[symbol] = {
                    "dividend": dividend,
                    "payment": payment,
                    "split": split,
                    "round_up": row.get("round_up", False),
                }
        if len(stamps) != 1 or not bars:
            raise WeightStrategyError(f"security session {day} needs aligned price observations")
        pairs = tuple(weights) if weights is not None else ()
        targets = dict(pairs)
        if (
            len(targets) != len(pairs)
            or any(not isinstance(s, str) or not s or s in excluded for s in targets)
            or any(
                type(w) not in (int, float) or not isfinite(w) or w < 0 for w in targets.values()
            )
            or sum(targets.values()) > 1
        ):
            raise WeightStrategyError("invalid funded target")
        held = {p.symbol for p in positions if p.quantity}
        required = held | {s for s, weight in pairs if weight > 0}
        missing = sorted(required - bars.keys())
        if missing:
            raise WeightStrategyError(f"missing security price for {missing[0]} on {day}")
        suspended = (
            tuple(sorted(s for s in required if not tradable[s])) if weights is not None else ()
        )
        members = [(s, weight) for s, weight in pairs if weight > 0]
        named = {s for s, _ in members}
        recorded = (
            tuple(members + [(s, 0.0) for s in bars if s not in named])
            if weights is not None
            else ()
        )
        opportunities = (
            [(s, weight, {s}, bars) for s, weight in recorded]
            if weights is not None and not suspended
            else []
        )
        local = next(iter(stamps))
        return ReplayDay(
            opportunities,
            {symbol: bar.close for symbol, bar in bars.items()},
            dict.fromkeys(bars, 0.0),
            dict.fromkeys(bars, 1.0),
            local,
            [bars],
            security_actions=actions,
            lot_size=lot_size,
            suspended=suspended,
            recorded_targets=recorded,
        )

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
        key = (day, selector)
        if key in self._selector_snapshots:
            snapshot = self._selector_snapshots[key]
            if snapshot.previous_day != previous_day or snapshot.cutoff != cutoff:
                raise WeightStrategyError("daily snapshot identity changed")
            return snapshot
        primary = self._daily_snapshots.get(day)
        if primary is not None and (
            primary.previous_day != previous_day or primary.cutoff != cutoff
        ):
            raise WeightStrategyError("daily snapshot identity changed")
        from joseph_dal import is_selector

        if is_selector(selector):
            from joseph_dal.universe_filter import DataError, NormalNull, Resolved

            if plugin is None:
                raise WeightStrategyError("selector requires an activated Universe plugin")
            inputs = dict(admitted_inputs, cutoff=cutoff)
            result = plugin.resolve(
                day, previous_day, inputs, selector, self.instance or self.identity, dict(config)
            )
            if isinstance(result, DataError):
                raise WeightStrategyError(
                    f"Universe data error on {day} for {self.identity} {selector}: {result.cause}"
                )
            if isinstance(result, Resolved):
                snapshot = DailySnapshot(
                    day, previous_day, selector, cutoff, result.contract, receipt=result.receipt
                )
            elif isinstance(result, NormalNull):
                snapshot = DailySnapshot(
                    day, previous_day, selector, cutoff, None, result.reason, result.receipt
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
                )
            snapshot = DailySnapshot(day, previous_day, selector, cutoff, selector, receipt=receipt)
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
        keys = set(self._bar_rows)
        for key in () if self._incremental_bars else self._bar_arrivals.keys() - keys:
            del self._bar_arrivals[key]
        for key in normalized.keys() if self._incremental_bars else keys:
            if key in normalized:
                if self._bar_arrivals.get(key) != normalized[key]:
                    self._bar_arrivals[key] = normalized[key]
            else:
                self._bar_arrivals.pop(key, None)
        return by_day

    def _partition_bars(self, rows: Iterable[Mapping[str, Any]]) -> dict[date, list[_BarInput]]:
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
            if (
                self.futures_terms is not None
                and getattr(self.builder, "decision_timing", None) == "next_open"
            ):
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
        for expired in self._bar_inputs.keys() - set(window):
            del self._bar_inputs[expired]
            del self._bar_snapshots[expired]
        for key in list(self._bar_rows):
            if key[0] not in window:
                del self._bar_rows[key]
                self._bar_arrivals.pop(key, None)
        for expired in self.bars_by_day.keys() - set(window):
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

    @staticmethod
    def _row_day(row: Mapping[str, Any]) -> date:
        return date.fromisoformat(str(row["day"])[:10])

    def _day_rows(self, day: date) -> Iterable[Mapping[str, Any]]:
        return (self._contract_rows[index] for index in self._contract_ranges.get(day, range(0)))

    def _local(self, value: datetime | str) -> datetime:
        stamp = value if isinstance(value, datetime) else datetime.fromisoformat(value)
        if stamp.utcoffset() is None:
            raise WeightStrategyError("contract events must carry timezone-aware timestamps")
        return stamp.astimezone(self.zone).replace(tzinfo=None)

    def _aware(self, stamp: datetime) -> datetime:
        return stamp.replace(tzinfo=self.zone)

    def _cutoff(self, rows: Iterable[Mapping[str, Any]]) -> datetime:
        """The latest future-bar timestamp, naive in the strategy timezone."""
        stamps = [self._local(row["timestamp"]) for row in rows if row.get("timestamp")]
        if not stamps:
            raise WeightStrategyError("future-bar rows carry no timestamp")
        return max(stamps)

    @staticmethod
    def _clock(value: Any) -> datetime | None:
        try:
            stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
        except ValueError:
            return None
        return stamp if isinstance(stamp, datetime) and stamp.utcoffset() is not None else None

    def plan(
        self,
        day: date,
        decisions: Sequence[WeightDecision],
        positions: tuple[Position, ...],
        *,
        unfinished_contracts: Iterable[str] = (),
    ) -> "ReplayDay":
        """Build the engine's day using its prepared daily snapshot."""
        post_close = (
            getattr(self.builder, "decision_timing", None) == "next_close" or self.settled_open
        )
        if self.settled_open:
            cutoff = self.settlement_cutoffs.get(day) if self.settlement_cutoffs else None
            if cutoff is None or cutoff.utcoffset() is None:
                raise WeightStrategyError(f"missing timezone-aware settlement cutoff for {day}")
            if any(
                decision.as_of.utcoffset() is None
                or decision.as_of < cutoff
                or self._local(decision.as_of).date() != day
                for decision in decisions
            ):
                raise WeightStrategyError("decision precedes settlement cutoff")
        if post_close:
            decisions = tuple(d for d in decisions if d.weights or d.composite)
        self.target_counts[day] = sum(
            len(decision.composite) if decision.composite is not None else len(decision.weights)
            for decision in decisions
        )
        span = self._contract_ranges.get(day)
        snapshot = self._daily_snapshots.get(day)
        # No contract-day rows today is legitimate only when the Universe resolved
        # nothing (the product is not listed yet), nothing is held, and no order
        # remains unfinished; otherwise missing rows must fail closed.
        unfinished_contracts = tuple(unfinished_contracts)
        if span is None and (
            snapshot is None or snapshot.contract is not None or positions or unfinished_contracts
        ):
            raise WeightStrategyError(f"missing future-bar rows for {day}")
        if snapshot is None and decisions:
            raise WeightStrategyError("missing daily snapshot")
        held = {position.symbol for position in positions if position.quantity}
        # Overnight orders can fill before today's first target is executed.
        carried = held | set(unfinished_contracts)
        from joseph_mini.daily_futures import _physical_matches_product

        for symbol in carried:
            matching_products = [
                product for product in self.products if _physical_matches_product(symbol, product)
            ]
            if not matching_products:
                raise WeightStrategyError(f"held contract {symbol} has no declared product")
            if len(matching_products) > 1:
                raise WeightStrategyError(
                    f"held contract {symbol} requires explicit physical ownership"
                )
        opportunities: list[tuple[str, float, set[str], dict[str, Bar]]] = []
        opportunity_times: list[datetime] = []
        consumed = 0
        if snapshot is not None and any(
            decision.as_of.utcoffset() is None or decision.as_of < snapshot.cutoff
            for decision in decisions
        ):
            raise WeightStrategyError("decision precedes daily snapshot cutoff")
        decision_stamps = {self._local(decision.as_of) for decision in decisions}
        if (
            snapshot is not None
            and snapshot.contract is None
            and not (
                self.settled_open
                and any(
                    source_day == day and candidate.contract is not None
                    for (source_day, _), candidate in self._selector_snapshots.items()
                )
            )
        ):
            if any(decision.composite for decision in decisions):
                raise WeightStrategyError("composite selector has no authoritative mapping")
            from joseph_mini.daily_futures import _physical_matches_product

            selector_products = dict(
                zip(getattr(self.builder, "universe", ()), self.products, strict=False)
            )
            product = snapshot.declared_product or selector_products.get(snapshot.selector)
            if product is None and len(self.products) == 1:
                product = self.products[0]
            if product is None:
                raise WeightStrategyError("missing declared product for selector")
            known = {symbol for symbol in carried if _physical_matches_product(symbol, product)}
            rule, receipt = _universe_evidence(snapshot)
            self.universe.append(
                {
                    "day": day.isoformat(),
                    "index": consumed,
                    "product": snapshot.selector,
                    "decision_id": None,
                    "version": None,
                    "status": "null",
                    "contract": None,
                    "gaps": [],
                    "rule": rule,
                    "receipt": receipt,
                }
            )
            earliest = self._local(snapshot.cutoff)
            for symbol in sorted(carried & known):
                if self.settled_open and not decisions:
                    continue
                stamp = min(
                    (
                        bar.timestamp
                        for bar in self.bars_by_day.get(day, {}).get(symbol, ())
                        if bar.timestamp >= earliest
                    ),
                    default=None,
                )
                if self.settled_open:
                    stamp = self._local(decisions[0].as_of)
                if stamp is None:
                    continue
                opportunities.append(
                    (symbol, 0.0, {symbol}, self._opportunity(day, stamp, {symbol}))
                )
                opportunity_times.append(stamp)
            decisions = ()
        products_at_cutoff: dict[tuple[str, datetime], str] = {}
        for weight_decision in decisions:
            as_of, weights = weight_decision.as_of, weight_decision.weights
            stamp = self._local(as_of)
            context = _Context(self, day, as_of, snapshot, products_at_cutoff)
            sources = None
            composite_targets = None
            if weight_decision.composite is not None:
                combined_weights, composite_targets, sources = _prepare_composite(
                    self.builder,
                    as_of,
                    weight_decision.composite,
                    context,
                    self.products,
                    deferred=self.settled_open,
                )
                weights = tuple(combined_weights)
            if not weights:
                continue
            # A resolved contract with no bar at the decision time cannot be priced; its
            # weight stays visible as a gap instead of reaching the builder.
            unpriced = {
                index
                for index, (product, _) in enumerate(weights)
                if (
                    resolved := (
                        composite_targets[index].contract
                        if composite_targets is not None
                        else context.main(product, as_of)
                    )
                )
                is not None
                and not self._has_price(day, stamp, resolved, as_of)
            }
            priced = [weight for index, weight in enumerate(weights) if index not in unpriced]
            if composite_targets is not None and unpriced:
                raise WeightStrategyError("composite contract has no admissible price")
            deferred = self.settled_open
            built = (
                composite_targets
                if composite_targets is not None
                else [
                    _PreparedPhysicalTarget(
                        contract := context.main(product, as_of),
                        0.0 if contract is not None else None,
                    )
                    for product, _ in priced
                ]
                if deferred
                else list(self.builder.build_targets(as_of, priced, context))
                if priced
                else []
            )
            if len(built) != len(priced):
                raise WeightStrategyError("a target builder must return one target per weight")
            current_contracts = (
                {target.contract for target in composite_targets}
                if composite_targets is not None
                else set()
            )
            built = list(built)
            claimed_old: set[str] = set()
            for offset, (product, weight) in enumerate(weights):
                index = consumed + (
                    weight_decision.composite.index(sources[offset][0])
                    if sources is not None and weight_decision.composite is not None
                    else offset
                )
                if offset in unpriced:
                    resolved = context.main(product, as_of)
                    self.gaps.append(
                        {
                            "trading_date": day,
                            "decision_id": f"{day.isoformat()}#{index}",
                            "reason": f"no contract bar for {resolved} at the decision time",
                        }
                    )
                    continue
                target = built.pop(0)
                contract = getattr(target, "contract", None)
                quantity = getattr(target, "quantity", None)
                expected_contract = (
                    context.composite_identity(sources[offset][0]["selector"], as_of)[0]
                    if sources is not None
                    else context.main(product, as_of)
                )
                if contract != expected_contract:
                    raise WeightStrategyError(
                        "a target's contract must be the one the host resolved"
                    )
                if contract is not None and quantity is None:
                    raise WeightStrategyError("a sized target must carry the allocation's quantity")
                if contract is not None and quantity is not None and not deferred:
                    sizing = self._sizing_inputs.get(contract)
                    if sizing is None or sizing[:2] != (contract, weight):
                        sizing = (
                            contract,
                            weight,
                            context.price(contract, as_of),
                            context.multiplier(contract, as_of),
                        )
                        self._sizing_inputs[contract] = sizing
                    expected = self.allocation.sized(
                        product, contract, weight, sizing[2], sizing[3], instance=self.instance
                    )
                    if not isclose(quantity, expected):
                        raise WeightStrategyError(
                            "a target's quantity must come from the injected allocation"
                        )
                evidence_snapshot = snapshot if sources is None else None
                if self.settled_open and sources is None and contract is not None:
                    evidence_snapshot = context.snapshot_for_target(product, contract, as_of)
                rule, receipt = _universe_evidence(evidence_snapshot)
                receipts = []
                if sources is not None:
                    for item in sources[offset]:
                        source = self._selector_snapshots.get((day, item["selector"]))
                        matching = (
                            [source]
                            if source is not None
                            else [
                                candidate
                                for (source_day, _), candidate in self._selector_snapshots.items()
                                if source_day == day and candidate.contract == contract
                            ]
                        )
                        for candidate in matching:
                            _, evidence = _universe_evidence(candidate)
                            if evidence is not None and evidence not in receipts:
                                receipts.append(evidence)
                self.universe.append(
                    {
                        "day": day.isoformat(),
                        "index": index,
                        "product": product,
                        "decision_id": None,
                        "version": None,
                        "status": "resolved",
                        "contract": contract,
                        "gaps": [],
                        "rule": rule,
                        "receipt": receipt,
                        **(
                            {
                                "contributions": [
                                    dict(item, as_of=item["as_of"].isoformat())
                                    for item in sources[offset]
                                ],
                                "receipts": receipts,
                            }
                            if sources is not None
                            else {}
                        ),
                    }
                )
                if contract is None or quantity is None:
                    self.gaps.append(
                        {
                            "trading_date": day,
                            "decision_id": f"{day.isoformat()}#{index}",
                            "reason": getattr(target, "reason", None)
                            or "universe gap: no effective main contract",
                        }
                    )
                    continue
                episode_share = self.allocation.episode_share(product, self.instance)
                self.opportunity_sizing[(day, len(opportunities))] = (
                    product,
                    weight,
                    context.price(contract, as_of),
                    context.multiplier(contract, as_of),
                )
                self.context[(day, len(opportunities))] = {
                    "share": episode_share,
                    "notional": episode_share * abs(weight),
                    "decision_id": f"{day.isoformat()}#{index}",
                }
                assert snapshot is not None
                from joseph_mini.daily_futures import _physical_matches_product

                old_contracts = {
                    symbol
                    for symbol in carried - current_contracts - claimed_old
                    if _physical_matches_product(symbol, product)
                }
                claimed_old.update(old_contracts)
                managed = {contract} | old_contracts
                opportunities.append(
                    (contract, quantity, managed, self._opportunity(day, stamp, managed))
                )
                opportunity_times.append(stamp)
            consumed += (
                len(weight_decision.composite)
                if weight_decision.composite is not None
                else len(weights)
            )
        # A futures slice is admitted in product order whatever order the
        # strategy listed it in; the engine itself keeps the order it is given.
        order = sorted(
            range(len(opportunities)),
            key=lambda i: (
                next(iter(opportunities[i][3].values())).timestamp,
                opportunities[i][0][6:-4],
                opportunities[i][0],
            ),
        )
        if order != list(range(len(opportunities))):
            for name in ("context", "opportunity_sizing"):
                table = getattr(self, name)
                setattr(
                    self,
                    name,
                    {
                        **{key: value for key, value in table.items() if key[0] != day},
                        **{
                            (day, new): table[(day, old)]
                            for new, old in enumerate(order)
                            if (day, old) in table
                        },
                    },
                )
            opportunities = [opportunities[i] for i in order]
            opportunity_times = [opportunity_times[i] for i in order]
        from joseph_mini.batch_replay import ReplayDay

        day_rows = tuple(self._day_rows(day))
        economics = {row["symbol"]: row for row in day_rows}
        stamps = {self._local(decision.as_of) for decision in decisions}
        stamps.update(
            bar.timestamp for bars in self.bars_by_day.get(day, {}).values() for bar in bars
        )
        required = carried | {name for _, _, managed, _ in opportunities for name in managed}
        economic_updates = {}
        for stamp in stamps:
            due = {
                name
                for name, bars in self.bars_by_day.get(day, {}).items()
                if name in required and any(bar.timestamp == stamp for bar in bars)
            }
            for when, (_, _, managed, _) in zip(opportunity_times, opportunities, strict=True):
                if when == stamp:
                    due.update(managed)
            economic_updates[stamp] = {
                name: float(self._economic_field(day, name, "multiplier", self._aware(stamp)))
                for name in due
            }
        for name in held | {opportunity[0] for opportunity in opportunities}:
            if name not in economics:
                raise WeightStrategyError(f"missing future-bar row for {name} on {day}")
        if self.settlement_cutoffs is not None:
            cutoff = self.settlement_cutoffs.get(day)
            if cutoff is None or cutoff.utcoffset() is None:
                raise WeightStrategyError(f"missing timezone-aware settlement cutoff for {day}")
            close = self.session_close.get(day) if self.session_close is not None else None
            if close is None or close.utcoffset() is None:
                raise WeightStrategyError(f"missing authoritative session close for {day}")
            session_end = self._local(close)
            settlement_timestamp = self._local(cutoff)
            if session_end.date() != day or settlement_timestamp <= session_end:
                raise WeightStrategyError(f"invalid settlement cutoff or session close for {day}")
            day_bars = self.bars_by_day.get(day, {})
            empty_universe = snapshot is not None and snapshot.contract is None and not required
            final_bar = max(
                (bar.timestamp for bars in day_bars.values() for bar in bars), default=None
            )
            if final_bar != session_end and not (final_bar is None and empty_universe):
                raise WeightStrategyError(f"incomplete session close bars for {day}")
            checked_stamps = (
                {bar.timestamp for bars in day_bars.values() for bar in bars}
                if post_close
                else stamps | decision_stamps
            )
            if settlement_timestamp.date() != day or any(
                stamp >= settlement_timestamp for stamp in checked_stamps
            ):
                raise WeightStrategyError(f"invalid settlement cutoff for {day}")
        elif day_rows:
            settlement_timestamp = self._cutoff(day_rows)
        else:
            # Empty day: the snapshot cutoff is when "nothing is listed" became known.
            assert snapshot is not None
            settlement_timestamp = self._local(snapshot.cutoff)
        settlement_cutoff = self._aware(settlement_timestamp)
        settlement_prices = self._settlement_prices(day_rows, required, day, settlement_cutoff)
        default_fill_cutoff = self._aware(min(stamps, default=settlement_timestamp))
        fill_cutoffs: dict[str, datetime] = {}
        if (
            self.futures_terms is not None
            and getattr(self.builder, "decision_timing", None) == "next_open"
        ):
            fill_cutoffs = _opening_cutoffs(
                day,
                () if self.settled_open else opportunities,
                required if self.settled_open else unfinished_contracts,
                self.bars_by_day.get(day, {}),
                self._aware,
            )
            opening_fallback = min(fill_cutoffs.values(), default=default_fill_cutoff)
            for name in required:
                if name not in fill_cutoffs:
                    bars = self.bars_by_day.get(day, {}).get(name)
                    fill_cutoffs[name] = (
                        self._aware(min(bar.open_time for bar in bars))
                        if bars
                        else opening_fallback
                    )
        else:
            fill_cutoffs = dict.fromkeys(required, default_fill_cutoff)
        post_rates: dict[str, MarginRates] = {}
        if post_close and opportunity_times:
            index = self.calendar.index(day)
            if index + 1 < len(self.calendar):
                next_day = self.calendar[index + 1]
                decision_cutoff = self._aware(min(opportunity_times))
                # Resolve next-session terms for old legs only if still obligated
                # after today's fills, cancellations and settlement.
                planned = (
                    {name for name, _, _, _ in opportunities} if self.settled_open else required
                )
                post_rates = {
                    name: self._margin_rates(next_day, name, decision_cutoff)
                    for name in sorted(planned)
                }
        rates = {
            name: (
                post_rates[name]
                if post_close and name not in carried and name in post_rates
                else self._margin_rates(day, name, settlement_cutoff)
            )
            for name in required
        }
        initial_rates = {
            name: (
                self._margin_rates(day, name, fill_cutoffs[name])
                if name in carried
                else rates[name]
            )
            for name in required
        }
        replay = ReplayDay(
            opportunities=opportunities,
            settlement_price=settlement_prices,
            margin_rates=rates,
            multiplier={
                name: float(self._economic_field(day, name, "multiplier", settlement_cutoff))
                for name in required
            },
            settlement_timestamp=settlement_timestamp,
            bars=list(_bars_of_the_day(self.bars_by_day.get(day, {})).values()),
            economic_updates=economic_updates,
            fill_margin_rates=(
                initial_rates
                if post_close
                else {name: self._margin_rates(day, name, fill_cutoffs[name]) for name in required}
            ),
            decision_times=opportunity_times if post_close else (),
            post_settlement_margin_rates=post_rates,
        )
        return replay

    def build_settled_targets(
        self,
        day: date,
        as_of: datetime,
        weights: Mapping[str, float] | None,
        plan: "ReplayDay",
        equity: float,
        sizing: SettledSizing,
        composite: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Bind Portfolio results to real targets after the account settles."""
        results: dict[str, SettledLots] = {}
        contributions: dict[str, list[float]] = {}
        if composite is not None:
            resolution = _Context(self, day, as_of, self._daily_snapshots.get(day), {})
            for signal in composite:
                contract, _ = resolution.composite_identity(signal["selector"], as_of)
                contributions.setdefault(contract, []).append(signal["weight"])
        for index, (contract, _, _, _) in enumerate(plan.opportunities):
            product, planned_weight, price, multiplier = self.opportunity_sizing[(day, index)]
            weight = planned_weight if weights is None else weights[product]
            if contract in results:
                raise WeightStrategyError("duplicate settled physical target")
            try:
                results[contract] = sizing.decide(
                    index,
                    product,
                    contract,
                    weight,
                    price,
                    multiplier,
                    equity,
                    contributions=tuple(contributions[contract]) if composite is not None else None,
                )
            except (KeyError, ValueError) as exc:
                raise WeightStrategyError(str(exc)) from exc
        if weights is not None and {result.product for result in results.values()} != set(weights):
            raise WeightStrategyError("settled feedback requires one opportunity per product")
        context = _Context(self, day, as_of, self._daily_snapshots.get(day), {}, True, results)
        if composite is not None:
            _, targets, _ = _prepare_composite(
                self.builder, as_of, composite, context, self.products
            )
        else:
            ordered_weights = (
                list(weights.items())
                if weights is not None
                else [(result.product, result.weight) for result in results.values()]
            )
            targets = list(self.builder.build_targets(as_of, ordered_weights, context))
        if len(targets) != len(results):
            raise WeightStrategyError("a target builder must return one target per physical leg")
        seen: set[str] = set()
        for target in targets:
            target_contract = getattr(target, "contract", None)
            if (
                not isinstance(target_contract, str)
                or target_contract not in results
                or target_contract in seen
            ):
                raise WeightStrategyError("a target's contract must be the one the host resolved")
            seen.add(target_contract)
            result = results[target_contract]
            price, multiplier = (
                context.price(target_contract, as_of),
                context.multiplier(target_contract, as_of),
            )
            if price != result.price or multiplier != result.multiplier:
                raise WeightStrategyError("settled target differs from prepared pricing")
            quantity = getattr(target, "quantity", None)
            if type(quantity) not in (int, float) or quantity != result.quantity:
                raise WeightStrategyError(
                    "a target's quantity must come from the injected allocation"
                )
        for index in range(len(plan.opportunities)):
            result = sizing.result(index)
            self.opportunity_sizing[(day, index)] = (
                result.product,
                result.weight,
                result.price,
                result.multiplier,
            )

    def _opportunity(self, day: date, timestamp: datetime, managed: set[str]) -> dict[str, Bar]:
        as_of = (
            self._aware(timestamp)
            if getattr(self.builder, "decision_timing", None) == "next_close" or self.settled_open
            else None
        )
        return {name: self._bar(day, timestamp, name, as_of) for name in sorted(managed)}

    def _margin_rates(self, day: date, contract: str, as_of: datetime) -> MarginRates:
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
        visible: dict[str, tuple[datetime, float]] = {}
        for row in day_rows:
            if self.settled_open:
                row = {**row, "availability": _field_clocks(row)}
            if self.settlement_cutoffs is not None and not isinstance(
                row.get("availability"), Mapping
            ):
                continue
            published = self._field_clock(row, "settle")
            observed = self._clock(row.get("timestamp"))
            if (
                self.settlement_cutoffs is not None
                and row["symbol"] in required
                and published is not None
                and observed is not None
                and published < observed
            ):
                raise WeightStrategyError(
                    f"inconsistent settlement clock for {row['symbol']} on {day}"
                )
            if published is None or published > cutoff:
                continue
            if self.settlement_cutoffs is not None:
                known = self._clock(row.get("known_at"))
                if known is None or known > cutoff or observed is None or observed > cutoff:
                    continue
            raw_price = row.get("settle")
            if raw_price is None or isinstance(raw_price, bool):
                continue
            try:
                price = float(raw_price)
            except (TypeError, ValueError, OverflowError):
                continue
            if not isfinite(price) or price <= 0:
                continue
            symbol = row["symbol"]
            if symbol not in visible or published >= visible[symbol][0]:
                visible[symbol] = (published, price)
        if missing := required - visible.keys():
            contracts = ", ".join(sorted(missing))
            raise WeightStrategyError(
                f"settlement gap on {day} at {cutoff.isoformat()}: missing visible price for {contracts}"
            )
        return {symbol: price for symbol, (_, price) in visible.items()}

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
            and (
                getattr(self.builder, "decision_timing", None) == "next_close" or self.settled_open
            )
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


class _InstanceAllocation:
    def __init__(
        self, replay: WeightReplay, settled: Mapping[str, SettledLots] | None = None
    ) -> None:
        self._replay = replay
        self._settled = settled

    def share(self, instance_count: int) -> float:
        if self._settled is not None:
            if instance_count != 1 or not self._settled:
                raise WeightStrategyError("settled allocation requires one funded account")
            return next(iter(self._settled.values())).equity
        return self._replay.allocation.share(instance_count)

    def target(
        self,
        product: str,
        contract: str,
        weight: float,
        price: float,
        multiplier: float,
    ) -> float:
        if self._settled is not None:
            result = self._settled.get(contract)
            if result is None or (product, weight, price, multiplier) != (
                result.product,
                result.weight,
                result.price,
                result.multiplier,
            ):
                raise WeightStrategyError("settled allocation inputs differ from Portfolio result")
            return result.quantity
        return self._replay.allocation.target(
            product, contract, weight, price, multiplier, instance=self._replay.instance
        )

    def episode_share(self, product: str, instance: str | None = None) -> float:
        if self._settled is not None:
            return self.share(1)
        return self._replay.allocation.episode_share(
            product, instance if instance is not None else self._replay.instance
        )


@dataclass(frozen=True, slots=True)
class _Context:
    """Target builder inputs bound to the host's decision cutoff."""

    _replay: WeightReplay
    _day: date
    _as_of: datetime
    _snapshot: DailySnapshot | None = None

    _visible_products: dict[tuple[str, datetime], str] | None = None
    _settled_sizing: bool = False
    _settled_results: Mapping[str, SettledLots] | None = None

    def _require_cutoff(self, as_of: datetime) -> None:
        if (
            not isinstance(as_of, datetime)
            or as_of.utcoffset() is None
            or as_of.astimezone(UTC) != self._as_of.astimezone(UTC)
        ):
            raise WeightStrategyError("TargetContext requires the host's decision cutoff")

    def snapshot_for_target(self, product: str, contract: str, as_of: datetime) -> DailySnapshot:
        """Bind a physical target to its unique same-day selection evidence."""
        from joseph_mini.daily_futures import _physical_matches_product

        self._require_cutoff(as_of)
        matches = [
            (selector, snapshot)
            for (day, selector), snapshot in self._replay._selector_snapshots.items()
            if day == self._day and snapshot.contract == contract
        ]
        if len(matches) != 1:
            raise WeightStrategyError(f"missing or ambiguous selection evidence for {contract}")
        selector, snapshot = matches[0]
        if (
            selector != snapshot.selector
            or snapshot.day != self._day
            or (
                self._snapshot is not None
                and (
                    snapshot.previous_day != self._snapshot.previous_day
                    or snapshot.cutoff != self._snapshot.cutoff
                )
            )
        ):
            raise WeightStrategyError(f"selection evidence has invalid session for {contract}")
        if snapshot.selector == contract and snapshot.receipt is None:
            if snapshot.cutoff > as_of or not _physical_matches_product(contract, product):
                raise WeightStrategyError(f"invalid fixed contract evidence for {contract}")
        else:
            resolved, resolved_product = self.composite_identity(snapshot.selector, as_of)
            if resolved != contract or (
                resolved_product != product and snapshot.selector != product
            ):
                raise WeightStrategyError(f"selection evidence conflicts with target {contract}")
        return snapshot

    def main(self, product: str, as_of: datetime) -> str | None:
        self._require_cutoff(as_of)
        if self._replay.products.count(product) > 1:
            raise WeightStrategyError(f"ambiguous product {product} requires explicit selectors")
        if self._replay.settled_open and self._replay._selector_snapshots:
            from joseph_mini.daily_futures import _physical_matches_product

            matches = set()
            for (day, selector), snapshot in self._replay._selector_snapshots.items():
                if day != self._day or snapshot.contract is None:
                    continue
                if selector == snapshot.contract and snapshot.receipt is None:
                    if snapshot.cutoff > as_of:
                        raise WeightStrategyError("fixed contract is not yet available")
                    if product in self._replay.products and _physical_matches_product(
                        selector, product
                    ):
                        matches.add(selector)
                else:
                    contract, resolved_product = self.composite_identity(selector, as_of)
                    if resolved_product == product or selector == product:
                        matches.add(contract)
            if len(matches) > 1:
                raise WeightStrategyError(
                    f"ambiguous product {product} requires explicit selectors"
                )
            if matches:
                return next(iter(matches))
            return None
        if self._snapshot is not None:
            selector = self._snapshot.selector
            instrument = selector.rsplit(".", 1)[-1]
            suffix = instrument.removeprefix(product.rsplit(".", 1)[-1])
            if product != selector and not (
                product in self._replay.products
                and suffix != instrument
                and suffix
                and (suffix[0].isdigit() or suffix[0] in "%@$*")
            ):
                return None
            return self._snapshot.contract
        return None

    def composite_identity(self, selector: str, as_of: datetime) -> tuple[str, str]:
        self._require_cutoff(as_of)
        snapshot = self._replay._selector_snapshots.get((self._day, selector))
        if snapshot is None and self._snapshot is not None:
            # Backward-compatible product alias is allowed only when exactly one
            # resolved selector is backed by an admitted product row.
            matches = []
            for (day, name), candidate in self._replay._selector_snapshots.items():
                if day == self._day and candidate.contract is not None:
                    try:
                        contract, product = self.composite_identity(name, as_of)
                    except WeightStrategyError:
                        continue
                    if selector == product:
                        matches.append((contract, product))
            if len(matches) == 1 and self._replay.products.count(selector) == 1:
                return matches[0]
        if snapshot is None or snapshot.contract is None:
            raise WeightStrategyError("composite selector has no authoritative mapping")
        resolved_product = self._snapshot_product(snapshot, as_of)
        if snapshot.receipt is not None and snapshot.receipt.rule == "fixed":
            import json

            fields = dict(snapshot.receipt.filters)
            catalog_product = fields.get("catalog_product")
            try:
                peers = json.loads(fields["catalog_peers"])
            except (KeyError, ValueError, TypeError) as exc:
                raise WeightStrategyError("invalid fixed catalog receipt") from exc
            if (
                not isinstance(catalog_product, str)
                or not catalog_product
                or not isinstance(peers, list)
                or snapshot.contract not in peers
                or any(not isinstance(item, str) or not item for item in peers)
            ):
                raise WeightStrategyError("invalid fixed catalog receipt")
            for (snapshot_day, _), other in self._replay._selector_snapshots.items():
                if (
                    snapshot_day != self._day
                    or other is snapshot
                    or other.receipt is None
                    or other.contract is None
                ):
                    continue
                other_product = self._snapshot_product(other, as_of)
                if other.receipt.rule == "fixed":
                    other_catalog = dict(other.receipt.filters).get("catalog_product")
                    if not other_catalog:
                        raise WeightStrategyError("invalid fixed catalog receipt")
                    if (other_catalog == catalog_product) != (other_product == resolved_product):
                        raise WeightStrategyError(
                            "fixed contract product conflicts with catalog authority"
                        )
                elif (
                    other.contract in peers
                    and set(snapshot.receipt.input_identities).intersection(
                        other.receipt.input_identities
                    )
                    and other_product != resolved_product
                ):
                    raise WeightStrategyError(
                        "fixed contract product conflicts with catalog authority"
                    )
        return snapshot.contract, resolved_product

    def _snapshot_product(self, snapshot: DailySnapshot, as_of: datetime) -> str:
        if snapshot.contract is None or snapshot.cutoff > as_of:
            raise WeightStrategyError("composite selector is not yet available")
        receipt = snapshot.receipt
        if receipt is None and snapshot.declared_product is None:
            raise WeightStrategyError("composite selector lacks authority receipt")
        if receipt is not None and (
            receipt.day != snapshot.day
            or receipt.previous_day != snapshot.previous_day
            or receipt.selector != snapshot.selector
            or receipt.instance != (self._replay.instance or self._replay.identity)
            or receipt.cutoff != snapshot.cutoff
        ):
            raise WeightStrategyError("composite selector receipt conflicts with snapshot")
        # Reuse only validated product evidence from the same immutable input window.
        key = (snapshot.contract, snapshot.cutoff)
        if self._visible_products is not None and key in self._visible_products:
            cached_product = self._visible_products[key]
            if (
                snapshot.declared_product is not None
                and cached_product != snapshot.declared_product
            ):
                raise WeightStrategyError("invalid contract product evidence")
            return cached_product
        rows = [
            visible
            for day, index in self._replay._contract_indices.get(snapshot.contract, ())
            if day <= self._day
            and (
                visible := _visible_row(
                    self._replay._contract_rows[index], snapshot.cutoff.astimezone(UTC), True
                )
            )
            is not None
        ]
        products = {row.get("product") for row in rows}
        if len(products) != 1:
            raise WeightStrategyError("missing or conflicting contract product evidence")
        product = next(iter(products))
        if (
            not isinstance(product, str)
            or product not in self._replay.products
            or (snapshot.declared_product is not None and product != snapshot.declared_product)
        ):
            raise WeightStrategyError("invalid contract product evidence")
        if self._visible_products is not None:
            self._visible_products[key] = product
        return product

    def price(self, contract: str, as_of: datetime) -> float:
        self._require_cutoff(as_of)
        return self._replay._bar(
            self._day, self._replay._local(self._as_of), contract, self._as_of
        ).close

    def multiplier(self, contract: str, as_of: datetime) -> float:
        self._require_cutoff(as_of)
        return float(self._replay._economic_field(self._day, contract, "multiplier", self._as_of))

    @property
    def allocation(self) -> _InstanceAllocation:
        return _InstanceAllocation(self._replay, self._settled_results)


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
                if set(grid) != cells:
                    raise ValueError("incremental clock grid must cover all declared clock cells")
                if admitted is None:
                    window = inputs.windows[clock]
                    revisions = []
                    for day in sorted({cell.day for cell in cells}, key=str):
                        provider, result = window.select(
                            {cell for cell in cells if cell.day == day}
                        )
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


def _bars_of_the_day(day_bars: Mapping[str, Sequence[Bar]]) -> dict[datetime, dict[str, Bar]]:
    """Every bar of the day, by timestamp: the gateway fills a held order at its contract's next
    bar, not at the next decision, and an order can wait on a contract no decision names today."""
    grouped: dict[datetime, dict[str, Bar]] = {}
    for name in sorted(day_bars):
        for bar in day_bars[name]:
            grouped.setdefault(bar.timestamp, {})[name] = bar
    return grouped
