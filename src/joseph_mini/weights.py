"""Weight strategies: framework data, as-of universe resolution and portfolio sizing."""

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from itertools import groupby
from math import isclose, isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple, Self
from zoneinfo import ZoneInfo

from joseph_dal.universe import (
    Bundle,
    BundleBuilder,
    Resolution,
    RolloverState,
    Rule,
    UniverseDeclaration,
    effective,
    resolve,
)

from joseph_mini.as_of import _visible_row
from joseph_mini.portfolio import Allocation

if TYPE_CHECKING:
    from joseph_mini.batch import ReplayDay, TargetBuilder
from joseph_mini.trading.models import Bar, Position

CONTRACT_BARS = "contract-bars-5m"
CONTRACT_DAY = "contract-day"


_SNAPSHOT_SCALARS = (type(None), bool, int, float, str, bytes, date, datetime, Decimal)


def _freeze_contract_value(value: Any) -> Any:
    if type(value) in _SNAPSHOT_SCALARS:
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_contract_value(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_contract_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_contract_value(item) for item in value)
    raise TypeError("contract-day rows must contain immutable scalar or container values")


class _SharedContractRows(tuple[Mapping[str, Any], ...]):
    """An owned, recursively immutable snapshot shared within a batch run."""

    def __new__(cls, rows: Iterable[Mapping[str, Any]]) -> Self:
        return super().__new__(cls, (_freeze_contract_value(row) for row in rows))


def _snapshot_row(row: Mapping[str, Any]) -> dict[str, Any]:
    memo: dict[int, Any] = {}
    return {
        key: value if type(value) in _SNAPSHOT_SCALARS else deepcopy(value, memo)
        for key, value in row.items()
    }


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


@dataclass(frozen=True)
class WeightDecision:
    as_of: datetime
    weights: tuple[tuple[str, float], ...]


def _universe_evidence(
    snapshot: DailySnapshot | None, legacy_rule: Rule | None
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
    if legacy_rule is None:
        return None, None
    return {"name": legacy_rule.name, "version": legacy_rule.version}, None


class _BarInput(NamedTuple):
    timestamp: datetime
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class WeightReplay:
    """Turns a weight strategy's targets into engine days."""

    products: tuple[str, ...]
    timezone: str
    rule: Rule | None
    allocation: Allocation
    share: float
    identity: str
    builder: "TargetBuilder"
    instance: str | None = None
    state: tuple[RolloverState, ...] = ()
    calendar: tuple[date, ...] = ()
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
    _contract_rows: list[Mapping[str, Any]] = field(default_factory=list, init=False)
    _contract_ranges: dict[date, range] = field(default_factory=dict, init=False)
    _contract_clocks: tuple[datetime, ...] = field(default=(), init=False)
    _bundle_builder: BundleBuilder | None = field(default=None, init=False, repr=False)
    _bundle_rows: int = field(default=0, init=False)
    _contract_indices: dict[str, list[tuple[date, int]]] = field(default_factory=dict, init=False)
    _economic_index: dict[tuple[date, str, str], tuple[list[datetime], list[Any]]] = field(
        default_factory=dict, init=False, repr=False
    )
    universe: list[dict[str, Any]] = field(default_factory=list, init=False)
    context: dict[tuple[date, int], dict[str, Any]] = field(default_factory=dict, init=False)
    target_counts: dict[date, int] = field(default_factory=dict, init=False)
    gaps: list[dict[str, Any]] = field(default_factory=list, init=False)
    opportunity_sizing: dict[tuple[date, int], tuple[str, float, float, float]] = field(
        default_factory=dict, init=False
    )
    _sizing_inputs: dict[str, tuple[str, float, float, float]] = field(
        default_factory=dict, init=False
    )

    def __post_init__(self) -> None:
        try:
            self.zone = ZoneInfo(self.timezone)
        except Exception as exc:
            raise WeightStrategyError("invalid strategy timezone") from exc

    _daily_snapshots: dict[date, DailySnapshot] = field(default_factory=dict, init=False)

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
        if day in self._daily_snapshots:
            snapshot = self._daily_snapshots[day]
            if snapshot.selector != selector or snapshot.previous_day != previous_day:
                raise WeightStrategyError("daily snapshot identity changed")
            return snapshot
        if previous_day >= day or cutoff.utcoffset() is None or not selector:
            raise WeightStrategyError("invalid daily snapshot inputs")
        if selector.endswith(("%1", "@1", "$1", "*1")):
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
            snapshot = DailySnapshot(day, previous_day, selector, cutoff, selector)
        self._daily_snapshots[day] = snapshot
        return snapshot

    def load(
        self,
        events: Mapping[str, Sequence[Mapping[str, Any]]],
        calendar: Sequence[date],
        bar_arrivals: Mapping[tuple[date, datetime, str], datetime] | None = None,
    ) -> dict[date, list[_BarInput]]:
        """Index contract-day rows and snapshot host bar inputs for replay."""
        self.calendar = tuple(calendar)
        self._bundle_builder = BundleBuilder(self.calendar, self.state)
        self._bundle_rows = 0
        bar_rows = self.load_bars(events.get(CONTRACT_BARS, ()), bar_arrivals)
        contract_rows = events.get(CONTRACT_DAY, ())
        # Ordinary callers retain the historical top-level snapshot semantics.
        if not isinstance(contract_rows, _SharedContractRows):
            contract_rows = tuple(dict(row) for row in contract_rows)
        ordered_rows = sorted(contract_rows, key=self._row_day)
        self._contract_rows.clear()
        self._contract_ranges.clear()
        self._contract_indices.clear()
        self._economic_index.clear()
        clocks = set()
        for day, day_rows in groupby(ordered_rows, key=self._row_day):
            start = len(self._contract_rows)
            for event in day_rows:
                row = event
                self._contract_indices.setdefault(row["symbol"], []).append(
                    (day, len(self._contract_rows))
                )
                self._contract_rows.append(row)
                for value in (row.get("known_at"), *(row.get("availability") or {}).values()):
                    if (stamp := self._clock(value)) is not None:
                        clocks.add(stamp)
            self._contract_ranges[day] = range(start, len(self._contract_rows))
        self._contract_clocks = tuple(sorted(clocks))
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
        for row in rows:
            day = self._row_day(row)
            key = (day, self._local(row["timestamp"]), row["symbol"])
            if key in seen:
                raise WeightStrategyError("duplicate contract bar")
            seen.add(key)
            grouped.setdefault(day, []).append((key, row))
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
                )
                for key, row in session_rows
            ]
            for key, row in session_rows:
                self._bar_rows[key] = row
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
                    open_time=row.timestamp - timedelta(minutes=5),
                    trading_date=session,
                    symbol=row.symbol,
                    open=row.open,
                    high=row.high,
                    low=row.low,
                    close=row.close,
                    volume=row.volume,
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
        """The latest contract-day timestamp, naive in the strategy timezone."""
        stamps = [self._local(row["timestamp"]) for row in rows if row.get("timestamp")]
        if not stamps:
            raise WeightStrategyError("contract-day rows carry no timestamp")
        return max(stamps)

    @staticmethod
    def _clock(value: Any) -> datetime | None:
        try:
            stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
        except ValueError:
            return None
        return stamp if isinstance(stamp, datetime) and stamp.utcoffset() is not None else None

    def _bundle_at(self, day: date, cutoff: datetime) -> Bundle:
        stop = self._contract_ranges[day].stop
        if self._bundle_builder is None or stop < self._bundle_rows:
            self._bundle_builder = BundleBuilder(self.calendar, self.state)
            self._bundle_rows = 0
        self._bundle_builder.add_rows(self._contract_rows[self._bundle_rows : stop])
        self._bundle_rows = stop
        return self._bundle_builder.bundle(cutoff=cutoff, identity=self.identity)

    def prior(self, day: date, as_of: datetime) -> Resolution | None:
        """Resolve the trading day before `day` so the first decision has a current contract."""
        earlier = [value for value in self.calendar if value < day]
        span = self._contract_ranges.get(earlier[-1]) if earlier else None
        if span is None:
            return None
        rows = self._contract_rows[: span.stop]
        clocks = [
            stamp
            for row in rows
            for value in (row.get("known_at"), *(row.get("availability") or {}).values())
            if (stamp := self._clock(value)) is not None and stamp <= as_of
        ]
        if not clocks:
            return None
        cutoff = max(clocks)
        bundle = self._bundle_at(earlier[-1], cutoff)
        if self.rule is None:
            raise WeightStrategyError("prior resolution requires a legacy rule")
        return resolve(
            UniverseDeclaration(products=list(self.products), rule=self.rule),
            bundle,
            cutoff=cutoff,
            trading_day=earlier[-1],
        )

    def plan(
        self,
        day: date,
        decisions: Sequence[WeightDecision],
        positions: tuple[Position, ...],
        previous: Resolution | None,
        *,
        unfinished_contracts: Iterable[str] = (),
    ) -> tuple["ReplayDay", Resolution | None]:
        """Build the engine's day using a prepared snapshot when one is available."""
        self.target_counts[day] = sum(len(decision.weights) for decision in decisions)
        span = self._contract_ranges.get(day)
        snapshot = self._daily_snapshots.get(day)
        # No contract-day rows today is legitimate only when the Universe resolved
        # nothing (the product is not listed yet), nothing is held, and no order
        # remains unfinished; otherwise missing rows must fail closed.
        unfinished_contracts = tuple(unfinished_contracts)
        if span is None and (
            snapshot is None or snapshot.contract is not None or positions or unfinished_contracts
        ):
            raise WeightStrategyError(f"missing contract-day rows for {day}")
        resolution = previous
        held = {position.symbol for position in positions}
        opportunities: list[tuple[str, float, set[str], dict[str, Bar]]] = []
        consumed = 0
        bundle = None
        previous_boundary = -1
        declaration = None
        if snapshot is None and decisions:
            if self.rule is None:
                raise WeightStrategyError("legacy resolution requires a rule")
            declaration = UniverseDeclaration(products=list(self.products), rule=self.rule)
        if snapshot is not None and snapshot.contract is None:
            known = (
                {snapshot.selector}
                if not any(marker in snapshot.selector for marker in ("%", "@", "$", "*"))
                else {
                    item.contract
                    for item in self._daily_snapshots.values()
                    if item.selector == snapshot.selector and item.contract is not None
                }
            )
            rule, receipt = _universe_evidence(snapshot, self.rule)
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
            for symbol in sorted(held & known):
                stamp = min(
                    (
                        bar.timestamp
                        for bar in self.bars_by_day.get(day, {}).get(symbol, ())
                        if bar.timestamp >= earliest
                    ),
                    default=earliest,
                )
                opportunities.append(
                    (symbol, 0.0, {symbol}, self._opportunity(day, stamp, {symbol}))
                )
            decisions = ()
        for weight_decision in decisions:
            as_of, weights = weight_decision.as_of, weight_decision.weights
            stamp = self._local(as_of)
            if snapshot is not None and (as_of.utcoffset() is None or as_of < snapshot.cutoff):
                raise WeightStrategyError("decision precedes daily snapshot cutoff")
            if not weights:
                continue
            if snapshot is None:
                boundary = bisect_right(self._contract_clocks, as_of)
                if bundle is None or boundary != previous_boundary:
                    bundle = self._bundle_at(day, as_of)
                    previous_boundary = boundary
                assert declaration is not None
                resolution = resolve(
                    declaration, bundle, cutoff=as_of, previous=resolution, trading_day=day
                )
            context = _Context(self, day, resolution, as_of, snapshot)
            # A resolved contract with no bar at the decision time cannot be priced; its
            # weight stays visible as a gap instead of reaching the builder.
            unpriced = {
                index
                for index, (product, _) in enumerate(weights)
                if (resolved := context.main(product, as_of)) is not None
                and not self._has_price(day, stamp, resolved, as_of)
            }
            priced = [weight for index, weight in enumerate(weights) if index not in unpriced]
            built = list(self.builder.build_targets(as_of, priced, context)) if priced else []
            if len(built) != len(priced):
                raise WeightStrategyError("a target builder must return one target per weight")
            for offset, (product, weight) in enumerate(weights):
                index = consumed + offset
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
                expected_contract = context.main(product, as_of)
                if contract != expected_contract:
                    raise WeightStrategyError(
                        "a target's contract must be the one the host resolved"
                    )
                if contract is not None and quantity is None:
                    raise WeightStrategyError("a sized target must carry the allocation's quantity")
                if contract is not None and quantity is not None:
                    sizing = self._sizing_inputs.get(product)
                    if sizing is None or sizing[:2] != (contract, weight):
                        sizing = (
                            contract,
                            weight,
                            context.price(contract, as_of),
                            context.multiplier(contract, as_of),
                        )
                        self._sizing_inputs[product] = sizing
                    episode_share = self.allocation.episode_share(product, self.instance)
                    expected = episode_share * weight / (sizing[2] * sizing[3])
                    if not isclose(quantity, expected):
                        raise WeightStrategyError(
                            "a target's quantity must come from the injected allocation"
                        )
                decision = (
                    next(d for d in resolution.decisions if d.product == product)
                    if snapshot is None and resolution is not None
                    else None
                )
                rule, receipt = _universe_evidence(snapshot, self.rule)
                self.universe.append(
                    {
                        "day": day.isoformat(),
                        "index": index,
                        "product": product,
                        "decision_id": decision.decision_id if decision else None,
                        "version": decision.version if decision else None,
                        "status": decision.status if decision else "resolved",
                        "contract": contract,
                        "gaps": [gap.reason for gap in decision.gaps] if decision else [],
                        "rule": rule,
                        "receipt": receipt,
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
                if snapshot is not None:
                    known = {
                        item.contract
                        for item in self._daily_snapshots.values()
                        if item.selector == snapshot.selector and item.contract is not None
                    }
                else:
                    known = self._product_symbols(product, resolution) if resolution else set()
                managed = {contract} | (held & known)
                opportunities.append(
                    (contract, quantity, managed, self._opportunity(day, stamp, managed))
                )
            consumed += len(weights)
        from joseph_mini.batch import ReplayDay

        day_rows = tuple(self._day_rows(day))
        economics = {row["symbol"]: row for row in day_rows}
        stamps = {self._local(decision.as_of) for decision in decisions}
        stamps.update(
            bar.timestamp for bars in self.bars_by_day.get(day, {}).values() for bar in bars
        )
        required = (
            held
            | set(unfinished_contracts)
            | {name for _, _, managed, _ in opportunities for name in managed}
        )
        economic_updates = {
            stamp: {
                name: float(self._economic_field(day, name, "multiplier", self._aware(stamp)))
                for name in required
            }
            for stamp in stamps
        }
        for name in held | {opportunity[0] for opportunity in opportunities}:
            if name not in economics:
                raise WeightStrategyError(f"missing contract-day row for {name} on {day}")
        if day_rows:
            settlement_timestamp = self._cutoff(day_rows)
        else:
            # Empty day: the snapshot cutoff is when "nothing is listed" became known.
            assert snapshot is not None
            settlement_timestamp = self._local(snapshot.cutoff)
        settlement_cutoff = self._aware(settlement_timestamp)
        settlement_prices = self._settlement_prices(day_rows, required, day, settlement_cutoff)
        fill_cutoff = self._aware(min(stamps, default=settlement_timestamp))
        replay = ReplayDay(
            opportunities=opportunities,
            settlement_price=settlement_prices,
            margin_rates={
                name: float(self._economic_field(day, name, "margin_rate", settlement_cutoff))
                for name in required
            },
            multiplier={
                name: float(self._economic_field(day, name, "multiplier", settlement_cutoff))
                for name in required
            },
            settlement_timestamp=settlement_timestamp,
            bars=list(_bars_of_the_day(self.bars_by_day.get(day, {})).values()),
            economic_updates=economic_updates,
            fill_margin_rates={
                name: float(self._economic_field(day, name, "margin_rate", fill_cutoff))
                for name in required
            },
        )
        return replay, resolution

    def _product_symbols(self, product: str, resolution: Resolution) -> set[str]:
        """Contracts a product has been mapped to, so a target manages only its own positions."""
        symbols = {sym for (name, _), sym in resolution.mapping.items() if name == product}
        for state in self.state:
            if state.product == product and state.current:
                symbols.add(state.current)
            symbols.update(
                sym for state in self.state if state.product == product for _, sym in state.history
            )
        return symbols

    def _opportunity(self, day: date, timestamp: datetime, managed: set[str]) -> dict[str, Bar]:
        return {name: self._bar(day, timestamp, name) for name in sorted(managed)}

    def _economic_field(self, day: date, contract: str, name: str, as_of: datetime) -> Any:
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
        availability = row.get("availability") or {}
        return self._clock(availability.get(name, row.get("known_at", row.get("timestamp"))))

    def _settlement_prices(
        self,
        day_rows: Iterable[Mapping[str, Any]],
        required: set[str],
        day: date,
        cutoff: datetime,
    ) -> dict[str, float]:
        visible: dict[str, tuple[datetime, float]] = {}
        for row in day_rows:
            published = self._field_clock(row, "settle")
            if published is None or published > cutoff:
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
    def __init__(self, replay: WeightReplay) -> None:
        self._replay = replay

    def share(self, instance_count: int) -> float:
        return self._replay.allocation.share(instance_count)

    def target(
        self,
        product: str,
        contract: str,
        weight: float,
        price: float,
        multiplier: float,
    ) -> float:
        return self._replay.allocation.target(
            product, contract, weight, price, multiplier, instance=self._replay.instance
        )

    def episode_share(self, product: str, instance: str | None = None) -> float:
        return self._replay.allocation.episode_share(
            product, instance if instance is not None else self._replay.instance
        )


@dataclass(frozen=True, slots=True)
class _Context:
    """Target builder inputs bound to the host's decision cutoff."""

    _replay: WeightReplay
    _day: date
    _resolution: Resolution | None
    _as_of: datetime
    _snapshot: DailySnapshot | None = None

    def _require_cutoff(self, as_of: datetime) -> None:
        if (
            not isinstance(as_of, datetime)
            or as_of.utcoffset() is None
            or as_of.astimezone(UTC) != self._as_of.astimezone(UTC)
        ):
            raise WeightStrategyError("TargetContext requires the host's decision cutoff")

    def main(self, product: str, as_of: datetime) -> str | None:
        self._require_cutoff(as_of)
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
        if self._resolution is None:
            return None
        return effective(self._resolution, product, self._as_of, trading_day=self._day)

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
        return _InstanceAllocation(self._replay)


def _bars_of_the_day(day_bars: Mapping[str, Sequence[Bar]]) -> dict[datetime, dict[str, Bar]]:
    """Every bar of the day, by timestamp: the gateway fills a held order at its contract's next
    bar, not at the next decision, and an order can wait on a contract no decision names today."""
    grouped: dict[datetime, dict[str, Bar]] = {}
    for name in sorted(day_bars):
        for bar in day_bars[name]:
            grouped.setdefault(bar.timestamp, {})[name] = bar
    return grouped
