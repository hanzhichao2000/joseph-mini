"""Translate admitted daily ETF weights to whole-share targets for the order owner."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from math import isfinite
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from joseph_dal import CoverageCell

from joseph_mini.as_of import AsOfView, _instant, _visible_row
from joseph_mini.trading.day_engine import DayResult, IntradayContext
from joseph_mini.trading.models import Bar, Position

if TYPE_CHECKING:
    from joseph_mini.batch import Engine, ReplayDay, _DecisionSettings, _DirectStrategy


def adapt_daily(strategy: Any, config: Any, providers: Any) -> Any:
    """Check the offline instrument declaration before calendar or market access."""
    if getattr(strategy, "clock", None) != "daily_bars":
        if isinstance(config.universe, list):
            raise ValueError("explicit daily universe requires a daily security strategy")
        return strategy
    sources = config.dal.sources.get("daily_bars", ())
    if len(sources) != 1:
        raise ValueError("one registered daily security provider required")
    provider = providers[sources[0]].provider
    if (
        "daily_bars" not in providers[sources[0]].capabilities
        or not isinstance(config.universe, list)
        or len(config.universe) != 1
        or config.universe[0].symbol != strategy.primary_instrument
        or provider.validate_cash_universe(config.model_dump()) is not True
    ):
        raise ValueError("daily security is outside the provider catalog")
    if (
        strategy.target_kind != "weights"
        or strategy.decision_timing != "next_close"
        or strategy.planning != "calendar"
        or strategy.warmup_sessions != 0
        or strategy.lookback_sessions != 0
        or strategy.session_admission is not False
        or not callable(strategy.decide)
        or config.execution != "immediate"
        or config.order_owner != "mini-reference"
        or len(config.strategies) != 1
        or len(config.portfolios) != 1
        or config.portfolios[0].klass != "EqualNotional"
        or config.session_close
        or config.settlement_cutoffs
        or not 0 < config.trading_gateway.params.get("participation", 0) <= 1
    ):
        raise ValueError("unsupported daily security execution settings")
    return DailySecurity(strategy)


class DailySecurity:
    """A single funded instrument with an admitted daily clock and no corporate actions."""

    planning = "calendar"
    decision_timing = "next_close"
    session_admission = False
    warmup_sessions = 0

    def __init__(self, strategy: Any):
        self.source = strategy
        self.symbol = strategy.primary_instrument
        self.timezone = strategy.timezone
        self.zone = ZoneInfo(self.timezone)
        self.decisions: list[dict[str, Any]] = []
        self.rows: dict[date, dict[str, Any]] = {}

    def describe(self) -> dict[str, str]:
        return {"clock": "daily_bars", "primary_instrument": self.symbol, "timezone": self.timezone}

    def plan(self, sessions: list[date], warmup: list[date]) -> None:
        self.sessions = tuple(sessions)
        self.source.plan(list(sessions), list(warmup))

    def demands(self, start: date, end: date) -> set[CoverageCell]:
        required = {CoverageCell("daily_bars", day, self.symbol) for day in self.sessions}
        if set(self.source.demands(start, end)) != required:
            raise ValueError("daily demands differ from admitted calendar and symbol")
        return required

    @staticmethod
    def at_close(arrival: datetime, row: dict[str, Any]) -> dict[str, Any]:
        """Reject late observations before the stream timestamp is discarded."""
        close = _instant(row["timestamp"])
        if close is None or arrival.utcoffset() is None or arrival > close:
            raise ValueError("daily observation unavailable at close")
        visible = _visible_row(row, close, True)
        if visible is None or visible.keys() != row.keys():
            raise ValueError("daily fields unavailable at close")
        return dict(visible)

    def prepare(self, start: date, end: date, events: Any) -> dict[date, Any]:
        from joseph_mini.batch import ReplayDay

        plans = {}
        for row in events["daily_bars"]:
            day = date.fromisoformat(row["day"])
            stamp = datetime.fromisoformat(row["timestamp"])
            known = datetime.fromisoformat(row["known_at"])
            price, volume = row["close"], row["volume"]
            if (
                row["symbol"] != self.symbol
                or row["subject"] != self.symbol
                or row["asset_type"] != "ETF"
                or type(row["dividend"]) not in (int, float)
                or type(row["split"]) not in (int, float)
                or row["dividend"] != 0
                or row["split"] != 1
                or type(row["tradable"]) is not bool
                or any(type(v) not in (int, float) or not isfinite(v) for v in (price, volume))
                or price <= 0
                or volume < 0
                or day in plans
                or stamp.utcoffset() is None
                or known.utcoffset() is None
                or known > stamp
                or stamp.astimezone(self.zone).date() != day
            ):
                raise ValueError("invalid or unsupported daily security observation")
            local = stamp.astimezone(self.zone).replace(tzinfo=None)
            bar = Bar(
                symbol=self.symbol,
                trading_date=day,
                timestamp=local,
                open_time=local,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=volume if row["tradable"] else 0,
                limit_up=row.get("limit_up"),
                limit_down=row.get("limit_down"),
            )
            bars = {self.symbol: bar}
            plan = ReplayDay(
                [(self.symbol, 0.0, {self.symbol}, bars)],
                {self.symbol: price},
                {self.symbol: 0.0},
                {self.symbol: 1.0},
                local,
                [bars],
            )
            self.rows[day] = row
            plans[day] = lambda positions, plan=plan: plan
        if tuple(sorted(plans)) != self.sessions:
            raise ValueError("missing daily session")
        return plans

    def on_opportunity(self, context: IntradayContext) -> float:
        day = context.trading_date
        row = self.rows[day]
        stamp = datetime.fromisoformat(row["timestamp"])
        view = AsOfView(
            {"daily_bars": [row]},
            capabilities={"daily_bars"},
            dated_capabilities={"daily_bars"},
            as_of=stamp,
            day=day,
            calendar=self.sessions,
            lookback_sessions=0,
        )
        ((symbol, weight),) = self.source.decide(stamp, view)
        if (
            symbol != self.symbol
            or type(weight) not in (int, float)
            or not isfinite(weight)
            or not 0 <= weight <= 1
        ):
            raise ValueError("invalid funded target")
        assert context.available_cash is not None
        price = Decimal(str(context.close))
        equity = Decimal(str(context.available_cash)) + Decimal(str(context.current_long)) * price
        target = int(equity * Decimal(str(weight)) // price)
        self.decisions.append(
            {
                "decision_id": f"{day}#0",
                "trading_date": day,
                "timestamp": context.as_of,
                "symbol": symbol,
                "weight": weight,
                "target_quantity": target,
                "inputs": {},
            }
        )
        return float(target)


def _run_direct_days(
    engine: Engine,
    strategy: _DirectStrategy,
    days: Sequence[date],
    plans: Mapping[date, Callable[[tuple[Position, ...]], ReplayDay]],
    multiplier: dict[str, float],
    margin_rates: dict[str, float],
    settings: _DecisionSettings,
) -> tuple[tuple[date, DayResult], ...]:
    from joseph_mini.batch import BatchError, _record_date

    options: dict[str, Any] = {}
    if isinstance(strategy, DailySecurity):
        options.update(funded=True, next_close=True, decision_bars_to_feed=False)
    results: list[tuple[date, DayResult]] = []
    positions: tuple[Position, ...] = ()
    for day in days:
        plan = plans[day](positions)
        multiplier.update(plan.multiplier)
        margin_rates.update(plan.margin_rates)
        result = engine.replay_batch_day(
            trading_date=day,
            opportunities=plan.opportunities,
            contract_bars=plan.bars,
            settlement_price=plan.settlement_price,
            margin_rates=plan.margin_rates,
            settlement_timestamp=plan.settlement_timestamp,
            finalize=day == days[-1],
            next_open=settings.timing == "next_open",
            on_opportunity=settings.callback,
            **options,
        )
        results.append((day, result))
        positions = result.positions
    if hasattr(strategy, "decisions"):
        records = list(strategy.decisions)
        recorded = Counter(_record_date(record["trading_date"]) for record in records)
        for day, result in results:
            if recorded[day] != len(result.allocations):
                raise BatchError(f"recorded decisions do not match opportunities on {day}")
    return tuple(results)
