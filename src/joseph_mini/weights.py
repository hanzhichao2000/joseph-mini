"""Weight strategies: framework data, as-of universe resolution and portfolio sizing."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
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
    from joseph_mini.batch import ReplayDay
from joseph_mini.trading.models import Bar, Position

CONTRACT_BARS = "contract-bars-5m"
CONTRACT_DAY = "contract-day"


class WeightStrategyError(ValueError):
    """A weight strategy or its framework inputs are unusable; the message is safe to show."""


@dataclass(frozen=True)
class Target:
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
    state: tuple[RolloverState, ...] = ()
    calendar: tuple[date, ...] = ()
    zone: ZoneInfo = field(init=False)
    bars: dict[tuple[datetime, str], Bar] = field(default_factory=dict, init=False)
    contract_days: dict[date, list[dict[str, Any]]] = field(default_factory=dict, init=False)
    rows_upto: dict[date, list[dict[str, Any]]] = field(default_factory=dict, init=False)
    universe: list[dict[str, Any]] = field(default_factory=list, init=False)
    context: dict[tuple[date, int], dict[str, Any]] = field(default_factory=dict, init=False)
    target_counts: dict[date, int] = field(default_factory=dict, init=False)
    gaps: list[dict[str, Any]] = field(default_factory=list, init=False)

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
            self.bars[key] = Bar(
                timestamp=stamp,
                open_time=stamp - timedelta(minutes=5),
                trading_date=stamp.date(),
                symbol=symbol,
                open=row["open"],
                high=row["high"],
                low=row["low"],
                close=row["close"],
                volume=row["volume"],
            )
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
        targets: Sequence[Target],
        positions: tuple[Position, ...],
        previous: Resolution | None,
    ) -> tuple["ReplayDay", Resolution | None]:
        """Build the engine's day from the targets, resolving the main contract at each `as_of`."""
        self.target_counts[day] = len(targets)
        rows = self.rows_upto.get(day)
        if rows is None:
            raise WeightStrategyError(f"missing contract-day rows for {day}")
        bundle = build_bundle(
            rows,
            self.calendar,
            self.state,
            cutoff=self._aware(max(target.timestamp for target in targets)),
            identity=self.identity,
        )
        declaration = UniverseDeclaration(products=list(self.products), rule=self.rule)
        resolution = previous
        held = {position.symbol for position in positions}
        opportunities: list[tuple[str, float, set[str], dict[str, Bar]]] = []
        for index, target in enumerate(targets):
            as_of = self._aware(target.timestamp)
            resolution = resolve(declaration, bundle, cutoff=as_of, previous=resolution)
            contract = effective(resolution, target.product, as_of)
            decision = next(d for d in resolution.decisions if d.product == target.product)
            if not any(
                entry["day"] == day.isoformat() and entry["product"] == target.product
                for entry in self.universe
            ):
                self.universe.append(
                    {
                        "day": day.isoformat(),
                        "product": target.product,
                        "decision_id": decision.decision_id,
                        "version": decision.version,
                        "status": decision.status,
                        "contract": contract,
                        "gaps": [gap.reason for gap in decision.gaps],
                        "rule": {"name": self.rule.name, "version": self.rule.version},
                    }
                )
            if contract is None:
                self.gaps.append(
                    {
                        "trading_date": day,
                        "decision_id": f"{day.isoformat()}#{index}",
                        "reason": "universe gap: no effective main contract",
                    }
                )
                continue
            quote = self._quote(day, contract)
            price = self._bar(target.timestamp, contract).close
            quantity = self.allocation.target(
                target.product, contract, target.weight, price, float(quote["multiplier"])
            )
            self.context[(day, len(opportunities))] = {
                "share": self.share,
                "notional": self.share * abs(target.weight),
            }
            managed = {contract} | held
            opportunities.append(
                (contract, quantity, managed, self._opportunity(target.timestamp, managed))
            )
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
        )
        return replay, resolution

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
