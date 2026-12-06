"""Weight strategies: framework data, as-of universe resolution and portfolio sizing."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from itertools import groupby
from math import isclose
from typing import TYPE_CHECKING, Any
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

from joseph_mini.portfolio import Allocation

if TYPE_CHECKING:
    from joseph_mini.batch import ReplayDay, TargetBuilder
from joseph_mini.trading.models import Bar, Position

CONTRACT_BARS = "contract-bars-5m"
CONTRACT_DAY = "contract-day"


class WeightStrategyError(ValueError):
    """A weight strategy or its framework inputs are unusable; the message is safe to show."""


@dataclass(frozen=True)
class WeightTarget:
    timestamp: datetime
    product: str
    weight: float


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
    bars: dict[tuple[datetime, str], Bar] = field(default_factory=dict, init=False)
    bars_by_day: dict[date, dict[str, list[Bar]]] = field(default_factory=dict, init=False)
    contract_days: dict[date, list[dict[str, Any]]] = field(default_factory=dict, init=False)
    rows_upto: dict[date, list[dict[str, Any]]] = field(default_factory=dict, init=False)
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
        self, events: Mapping[str, Sequence[Mapping[str, Any]]], calendar: Sequence[date]
    ) -> None:
        """Index admitted contract bars and contract-day rows."""
        self.calendar = tuple(calendar)
        for row in events.get(CONTRACT_BARS, ()):
            symbol, stamp = row["symbol"], self._local(row["timestamp"])
            key = (stamp, symbol)
            if key in self.bars:
                raise WeightStrategyError("duplicate contract bar")
            bar = Bar(
                timestamp=stamp,
                open_time=stamp - timedelta(minutes=5),
                trading_date=date.fromisoformat(str(row["day"])[:10]),
                symbol=symbol,
                open=row["open"],
                high=row["high"],
                low=row["low"],
                close=row["close"],
                volume=row["volume"],
            )
            self.bars[key] = bar
            self.bars_by_day.setdefault(bar.trading_date, {}).setdefault(symbol, []).append(bar)
        for row in events.get(CONTRACT_DAY, ()):
            self.contract_days.setdefault(date.fromisoformat(str(row["day"])[:10]), []).append(
                dict(row)
            )
        collected: list[dict[str, Any]] = []
        for day in sorted(self.contract_days):
            collected = collected + self.contract_days[day]
            self.rows_upto[day] = collected

    def _local(self, value: datetime | str) -> datetime:
        stamp = value if isinstance(value, datetime) else datetime.fromisoformat(value)
        if stamp.utcoffset() is None:
            raise WeightStrategyError("contract events must carry timezone-aware timestamps")
        return stamp.astimezone(self.zone).replace(tzinfo=None)

    def _aware(self, stamp: datetime) -> datetime:
        return stamp.replace(tzinfo=self.zone)

    def _cutoff(self, rows: Sequence[Mapping[str, Any]]) -> datetime:
        """The latest contract-day timestamp of a day, naive in the strategy timezone."""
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
        self, rows: Sequence[Mapping[str, Any]], as_of: datetime
    ) -> list[Mapping[str, Any]]:
        """Rows with a clock at or before the decision time; the bundle then excludes the
        other fields of a row one by one. A row unknown as a whole is not an input yet."""
        return [
            row
            for row in rows
            if any(
                (stamp := self._clock(value)) is not None and stamp <= as_of
                for value in (row.get("known_at"), *(row.get("availability") or {}).values())
            )
        ]

    def prior(self, day: date) -> Resolution | None:
        """Resolve the trading day before `day` so the first decision has a current contract."""
        earlier = [value for value in self.calendar if value < day]
        rows = self.rows_upto.get(earlier[-1]) if earlier else None
        if not rows:
            return None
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
        targets: Sequence[WeightTarget],
        positions: tuple[Position, ...],
        previous: Resolution | None,
    ) -> tuple["ReplayDay", Resolution | None]:
        """Build the engine's day from the targets, resolving the main contract at each `as_of`."""
        self.target_counts[day] = len(targets)
        rows = self.rows_upto.get(day)
        if rows is None:
            raise WeightStrategyError(f"missing contract-day rows for {day}")
        declaration = UniverseDeclaration(products=list(self.products), rule=self.rule)
        resolution = previous
        held = {position.symbol for position in positions}
        opportunities: list[tuple[str, float, set[str], dict[str, Bar]]] = []
        consumed = 0
        for as_of, batch in groupby(targets, key=lambda target: self._aware(target.timestamp)):
            # Every decision time is its own cutoff: a row not known yet is no input, and a
            # field published later must not hide a value that is already known.
            bundle = build_bundle(
                self._known_rows(rows, as_of),
                self.calendar,
                self.state,
                cutoff=as_of,
                identity=self.identity,
            )
            resolution = resolve(declaration, bundle, cutoff=as_of, previous=resolution)
            context = _Context(self, day, resolution)
            weights = [(target.product, target.weight) for target in batch]
            stamp = as_of.replace(tzinfo=None)
            # A resolved contract with no bar at the decision time cannot be priced; its
            # weight stays visible as a gap instead of reaching the builder.
            unpriced = {
                index
                for index, (product, _) in enumerate(weights)
                if (resolved := effective(resolution, product, as_of)) is not None
                and (stamp, resolved) not in self.bars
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
                    previous_sizing = self._sizing_inputs.get(product)
                    if previous_sizing is None or previous_sizing[:2] != (contract, weight):
                        previous_sizing = (
                            contract,
                            weight,
                            self._bar(stamp, contract).close,
                            float(self._quote(day, contract)["multiplier"]),
                        )
                        self._sizing_inputs[product] = previous_sizing
                    expected = self.share * weight / (previous_sizing[2] * previous_sizing[3])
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
                    (contract, quantity, managed, self._opportunity(stamp, managed))
                )
            consumed += len(weights)
        from joseph_mini.batch import ReplayDay

        day_rows = self.contract_days.get(day, ())
        economics = {row["symbol"]: row for row in day_rows}
        for name in held | {opportunity[0] for opportunity in opportunities}:
            if name not in economics:
                raise WeightStrategyError(f"missing contract-day row for {name} on {day}")
        replay = ReplayDay(
            opportunities=opportunities,
            settlement_price={name: float(row["settle"]) for name, row in economics.items()},
            margin_rates={name: float(row["margin_rate"]) for name, row in economics.items()},
            multiplier={name: float(row["multiplier"]) for name, row in economics.items()},
            settlement_timestamp=self._cutoff(day_rows),
            bars=list(
                _bars_of_the_day(self.bars_by_day.get(day, {}), held, opportunities).values()
            ),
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

    def _opportunity(self, timestamp: datetime, managed: set[str]) -> dict[str, Bar]:
        return {name: self._bar(timestamp, name) for name in sorted(managed)}

    def _quote(self, day: date, contract: str) -> Mapping[str, Any]:
        for row in self.contract_days.get(day, ()):
            if row["symbol"] == contract:
                return row
        raise WeightStrategyError(f"missing contract-day row for {contract} on {day}")

    def _bar(self, timestamp: datetime, symbol: str) -> Bar:
        try:
            return self.bars[(timestamp, symbol)]
        except KeyError as exc:
            raise WeightStrategyError(
                f"missing contract bar for {symbol} at {timestamp.isoformat()}"
            ) from exc


class _Context:
    """What the host injects into a strategy's target builder at one decision time."""

    def __init__(self, replay: "WeightReplay", day: date, resolution: Resolution) -> None:
        self.replay = replay
        self.day = day
        self.resolution = resolution

    def main(self, product: str, as_of: datetime) -> str | None:
        return effective(self.resolution, product, as_of)

    def price(self, contract: str, as_of: datetime) -> float:
        return self.replay._bar(as_of.replace(tzinfo=None), contract).close

    def multiplier(self, contract: str, as_of: datetime) -> float:
        return float(self.replay._quote(self.day, contract)["multiplier"])

    @property
    def allocation(self) -> Allocation:
        return self.replay.allocation


def _bars_of_the_day(
    day_bars: Mapping[str, Sequence[Bar]],
    held: set[str],
    opportunities: Sequence[tuple[str, float, set[str], Mapping[str, Bar]]],
) -> dict[datetime, dict[str, Bar]]:
    """Every bar of the day, by timestamp, for the contracts a decision can touch or an order can
    wait on: the gateway fills a held order at the contract's next bar, not at the next decision."""
    names = set(held)
    for _, _, managed, _ in opportunities:
        names |= managed
    grouped: dict[datetime, dict[str, Bar]] = {}
    for name in sorted(names):
        for bar in day_bars.get(name, ()):
            grouped.setdefault(bar.timestamp, {})[name] = bar
    return grouped
