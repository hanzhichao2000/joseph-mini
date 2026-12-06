"""Weight strategies: framework data, as-of universe resolution and portfolio sizing."""

from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from itertools import groupby, islice
from math import isclose
from typing import TYPE_CHECKING, Any, NamedTuple
from zoneinfo import ZoneInfo

from joseph_dal.universe import (
    Resolution,
    RolloverState,
    Rule,
    UniverseDeclaration,
    build_bundle,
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


class WeightStrategyError(ValueError):
    """A weight strategy or its framework inputs are unusable; the message is safe to show."""


@dataclass(frozen=True)
class WeightDecision:
    as_of: datetime
    weights: tuple[tuple[str, float], ...]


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
    """Turns a weight strategy's targets into engine days, resolving as of each decision time."""

    products: tuple[str, ...]
    timezone: str
    rule: Rule
    allocation: Allocation
    share: float
    identity: str
    builder: "TargetBuilder"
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
    _contract_rows: list[dict[str, Any]] = field(default_factory=list, init=False)
    _contract_ranges: dict[date, range] = field(default_factory=dict, init=False)
    universe: list[dict[str, Any]] = field(default_factory=list, init=False)
    context: dict[tuple[date, int], dict[str, Any]] = field(default_factory=dict, init=False)
    target_counts: dict[date, int] = field(default_factory=dict, init=False)
    gaps: list[dict[str, Any]] = field(default_factory=list, init=False)
    _sizing_inputs: dict[str, tuple[str, float, float, float]] = field(
        default_factory=dict, init=False
    )

    def __post_init__(self) -> None:
        try:
            self.zone = ZoneInfo(self.timezone)
        except Exception as exc:
            raise WeightStrategyError("invalid strategy timezone") from exc

    def load(
        self,
        events: Mapping[str, Sequence[Mapping[str, Any]]],
        calendar: Sequence[date],
        bar_arrivals: Mapping[tuple[date, datetime, str], datetime] | None = None,
    ) -> dict[date, list[_BarInput]]:
        """Index contract-day rows and snapshot host bar inputs for replay."""
        self.calendar = tuple(calendar)
        bar_rows = self.load_bars(events.get(CONTRACT_BARS, ()), bar_arrivals)
        ordered_rows = sorted(events.get(CONTRACT_DAY, ()), key=self._row_day)
        self._contract_rows.clear()
        self._contract_ranges.clear()
        for day, day_rows in groupby(ordered_rows, key=self._row_day):
            start = len(self._contract_rows)
            self._contract_rows.extend(dict(row) for row in day_rows)
            self._contract_ranges[day] = range(start, len(self._contract_rows))
        return bar_rows

    def load_bars(
        self,
        rows: Iterable[Mapping[str, Any]],
        arrivals: Mapping[tuple[date, datetime, str], datetime] | None = None,
    ) -> dict[date, list[_BarInput]]:
        self._bar_rows.clear()
        self._bar_arrivals = {
            (day, self._local(stamp), symbol): arrival
            for (day, stamp, symbol), arrival in (arrivals or {}).items()
        }
        return self._partition_bars(rows)

    def _partition_bars(self, rows: Iterable[Mapping[str, Any]]) -> dict[date, list[_BarInput]]:
        # Timestamp order does not imply trading-day order when night sessions overlap.
        by_day: dict[date, list[_BarInput]] = {}
        seen: set[tuple[date, datetime, str]] = set()
        for row in rows:
            day = self._row_day(row)
            stamp, symbol = self._local(row["timestamp"]), row["symbol"]
            key = (day, stamp, symbol)
            if key in seen:
                raise WeightStrategyError("duplicate contract bar")
            seen.add(key)
            self._bar_rows[key] = row
            by_day.setdefault(day, []).append(
                _BarInput(
                    stamp, symbol, row["open"], row["high"], row["low"], row["close"], row["volume"]
                )
            )
        return by_day

    def retain_bar_window(
        self,
        day: date,
        lookback: int,
        calendar: Sequence[date],
        rows_by_day: Mapping[date, Sequence[_BarInput]],
    ) -> None:
        index = bisect_left(calendar, day)
        window = (*calendar[max(0, index - lookback) : index], day)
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

    def _known_rows(
        self, rows: Iterable[Mapping[str, Any]], as_of: datetime
    ) -> list[Mapping[str, Any]]:
        """Universe rows known as a whole; economics fields have their own cutoff."""
        return [
            row
            for row in rows
            if any(
                (stamp := self._clock(value)) is not None and stamp <= as_of
                for value in (
                    row.get("known_at"),
                    (row.get("availability") or {}).get(self.rule.metric),
                )
            )
        ]

    def prior(self, day: date) -> Resolution | None:
        """Resolve the trading day before `day` so the first decision has a current contract."""
        earlier = [value for value in self.calendar if value < day]
        span = self._contract_ranges.get(earlier[-1]) if earlier else None
        if span is None:
            return None
        rows = self._contract_rows[: span.stop]
        cutoff = self._aware(self._cutoff(rows))
        bundle = build_bundle(
            rows, self.calendar, self.state, cutoff=cutoff, identity=self.identity
        )
        return resolve(
            UniverseDeclaration(products=list(self.products), rule=self.rule), bundle, cutoff=cutoff
        )

    def plan(
        self,
        day: date,
        decisions: Sequence[WeightDecision],
        positions: tuple[Position, ...],
        previous: Resolution | None,
    ) -> tuple["ReplayDay", Resolution | None]:
        """Build the engine's day, resolving the main contract for each nonempty decision."""
        self.target_counts[day] = sum(len(decision.weights) for decision in decisions)
        span = self._contract_ranges.get(day)
        if span is None:
            raise WeightStrategyError(f"missing contract-day rows for {day}")
        declaration = UniverseDeclaration(products=list(self.products), rule=self.rule)
        resolution = previous
        held = {position.symbol for position in positions}
        opportunities: list[tuple[str, float, set[str], dict[str, Bar]]] = []
        consumed = 0
        for weight_decision in decisions:
            as_of, weights = weight_decision.as_of, weight_decision.weights
            if not weights:
                continue
            # Every decision time is its own cutoff: a row not known yet is no input, and a
            # field published later must not hide a value that is already known.
            bundle = build_bundle(
                self._known_rows(islice(self._contract_rows, span.stop), as_of),
                self.calendar,
                self.state,
                cutoff=as_of,
                identity=self.identity,
            )
            resolution = resolve(declaration, bundle, cutoff=as_of, previous=resolution)
            context = _Context(self, day, resolution, as_of)
            stamp = self._local(as_of)
            # A resolved contract with no bar at the decision time cannot be priced; its
            # weight stays visible as a gap instead of reaching the builder.
            unpriced = {
                index
                for index, (product, _) in enumerate(weights)
                if (resolved := effective(resolution, product, as_of)) is not None
                and not self._has_price(day, stamp, resolved, as_of)
            }
            priced = [weight for index, weight in enumerate(weights) if index not in unpriced]
            built = list(self.builder.build_targets(as_of, priced, context)) if priced else []
            if len(built) != len(priced):
                raise WeightStrategyError("a target builder must return one target per weight")
            for offset, (product, weight) in enumerate(weights):
                index = consumed + offset
                if offset in unpriced:
                    resolved = effective(resolution, product, as_of)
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
                expected_contract = effective(resolution, product, as_of)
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
                    expected = self.share * weight / (sizing[2] * sizing[3])
                    if not isclose(quantity, expected):
                        raise WeightStrategyError(
                            "a target's quantity must come from the injected allocation"
                        )
                decision = next(d for d in resolution.decisions if d.product == product)
                self.universe.append(
                    {
                        "day": day.isoformat(),
                        "index": index,
                        "product": product,
                        "decision_id": decision.decision_id,
                        "version": decision.version,
                        "status": decision.status,
                        "contract": contract,
                        "gaps": [gap.reason for gap in decision.gaps],
                        "rule": {"name": self.rule.name, "version": self.rule.version},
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
                self.context[(day, len(opportunities))] = {
                    "share": self.share,
                    "notional": self.share * abs(weight),
                    "decision_id": f"{day.isoformat()}#{index}",
                }
                managed = {contract} | (held & self._product_symbols(product, resolution))
                opportunities.append(
                    (contract, quantity, managed, self._opportunity(day, stamp, managed))
                )
            consumed += len(weights)
        from joseph_mini.batch import ReplayDay

        economics = {row["symbol"]: row for row in self._day_rows(day)}
        stamps = {self._local(decision.as_of) for decision in decisions}
        stamps.update(
            bar.timestamp for bars in self.bars_by_day.get(day, {}).values() for bar in bars
        )
        required = held | {name for _, _, managed, _ in opportunities for name in managed}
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
        replay = ReplayDay(
            opportunities=opportunities,
            settlement_price={name: float(row["settle"]) for name, row in economics.items()},
            margin_rates={name: float(row["margin_rate"]) for name, row in economics.items()},
            multiplier={name: float(row["multiplier"]) for name, row in economics.items()},
            settlement_timestamp=self._cutoff(self._day_rows(day)),
            bars=list(_bars_of_the_day(self.bars_by_day.get(day, {})).values()),
            economic_updates=economic_updates,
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
        candidates = []
        for row in self._contract_rows:
            if self._row_day(row) > day or row["symbol"] != contract or name not in row:
                continue
            availability = row.get("availability") or {}
            published = self._clock(
                availability.get(name, row.get("known_at", row.get("timestamp")))
            )
            if published is not None and published <= as_of:
                candidates.append((published, row[name]))
        if not candidates:
            raise WeightStrategyError(f"missing {name} for {contract} at the decision cutoff")
        return max(candidates, key=lambda candidate: candidate[0])[1]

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


@dataclass(frozen=True, slots=True)
class _Context:
    """Target builder inputs bound to the host's decision cutoff."""

    _replay: WeightReplay
    _day: date
    _resolution: Resolution
    _as_of: datetime

    def _require_cutoff(self, as_of: datetime) -> None:
        if (
            not isinstance(as_of, datetime)
            or as_of.utcoffset() is None
            or as_of.astimezone(UTC) != self._as_of.astimezone(UTC)
        ):
            raise WeightStrategyError("TargetContext requires the host's decision cutoff")

    def main(self, product: str, as_of: datetime) -> str | None:
        self._require_cutoff(as_of)
        return effective(self._resolution, product, self._as_of)

    def price(self, contract: str, as_of: datetime) -> float:
        self._require_cutoff(as_of)
        return self._replay._bar(
            self._day, self._replay._local(self._as_of), contract, self._as_of
        ).close

    def multiplier(self, contract: str, as_of: datetime) -> float:
        self._require_cutoff(as_of)
        return float(self._replay._economic_field(self._day, contract, "multiplier", self._as_of))

    @property
    def allocation(self) -> Allocation:
        return self._replay.allocation


def _bars_of_the_day(day_bars: Mapping[str, Sequence[Bar]]) -> dict[datetime, dict[str, Bar]]:
    """Every bar of the day, by timestamp: the gateway fills a held order at its contract's next
    bar, not at the next decision, and an order can wait on a contract no decision names today."""
    grouped: dict[datetime, dict[str, Bar]] = {}
    for name in sorted(day_bars):
        for bar in day_bars[name]:
            grouped.setdefault(bar.timestamp, {})[name] = bar
    return grouped
