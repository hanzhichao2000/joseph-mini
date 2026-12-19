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


class DailyCommission:
    """Explicit gateway rate for whole-share securities with a unit multiplier."""

    def __init__(self, bp: float):
        self.rate = bp / 10000

    def cost(self, symbol: str, trading_day: date, at: datetime) -> Any:
        from joseph_dal.execution_costs import CostRecord

        return CostRecord(symbol, trading_day, at, self.rate, 0.0, 1.0)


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
        or not config.universe
        or strategy.primary_instrument not in {item.symbol for item in config.universe}
        or provider.validate_daily_universe(config.model_dump()) is not True
    ):
        raise ValueError("daily security is outside the provider catalog")
    if (
        strategy.target_kind != "weights"
        or strategy.decision_timing != "next_close"
        or strategy.planning != "calendar"
        or type(strategy.warmup_sessions) is not int
        or strategy.warmup_sessions < 0
        or type(strategy.lookback_sessions) is not int
        or strategy.lookback_sessions < 0
        or strategy.session_admission is not False
        or not callable(strategy.decide)
        or config.execution != "immediate"
        or config.order_owner != "mini-reference"
        or (
            len(config.strategies) != 1
            and (
                any(len(e.accounts) != 1 for e in config.strategies)
                or len({e.accounts[0] for e in config.strategies}) != len(config.strategies)
            )
        )
        or len(config.portfolios) != 1
        or config.portfolios[0].klass != "EqualNotional"
        or config.session_close
        or config.settlement_cutoffs
        or not 0 < config.trading_gateway.params.get("participation", 0) <= 1
    ):
        raise ValueError("unsupported daily security execution settings")
    return DailySecurity(strategy, tuple(item.symbol for item in config.universe))


class DailySecurity:
    """Funded instruments with an admitted daily clock and dated corporate actions."""

    planning = "calendar"
    decision_timing = "next_close"
    session_admission = False

    def __init__(self, strategy: Any, symbols: tuple[str, ...]):
        self.source = strategy
        self.symbol = strategy.primary_instrument
        self.symbols = symbols
        self.warmup_sessions = strategy.warmup_sessions
        self.lookback_sessions = strategy.lookback_sessions
        self.pending_switch: set[str] = set()
        self.weights: dict[str, float] = {}
        self.timezone = strategy.timezone
        self.zone = ZoneInfo(self.timezone)
        self.decisions: list[dict[str, Any]] = []
        self.rows: dict[date, dict[str, dict[str, Any]]] = {}

    def describe(self) -> dict[str, str]:
        return {"clock": "daily_bars", "primary_instrument": self.symbol, "timezone": self.timezone}

    def plan(self, sessions: list[date], warmup: list[date]) -> None:
        self.sessions = tuple(sessions)
        self.warmup_dates = tuple(warmup)
        self.calendar = (*self.warmup_dates, *self.sessions)
        self.source.plan(list(sessions), list(warmup))

    def demands(self, start: date, end: date) -> set[CoverageCell]:
        required = {
            CoverageCell("daily_bars", day, symbol)
            for day in self.calendar
            for symbol in self.symbols
            if day >= getattr(self.source, "listings", {}).get(symbol, date.min)
            and getattr(self.source, "security_events", {})
            .get((day, symbol), {})
            .get("tradable", True)
        }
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

    def _security_rows(self, rows: Any) -> Any:
        """Attach dated terms to raw bars. Only explicit suspensions may use a prior mark."""
        terms = getattr(self.source, "security_events", None)
        if terms is None:
            yield from rows
            return
        raw = {}
        for row in rows:
            key = (date.fromisoformat(row["day"]), row["symbol"])
            if key in raw:
                raise ValueError("duplicate daily observation")
            raw[key] = row
        prior: dict[str, dict[str, Any]] = {}
        for day in self.calendar:
            for symbol in self.symbols:
                if day < getattr(self.source, "listings", {}).get(symbol, date.min):
                    continue
                action = terms.get((day, symbol), {})
                if set(action) - {"tradable", "split", "dividend", "round_up", "payment"}:
                    raise ValueError("invalid security event")
                row = raw.pop((day, symbol), None)
                last = prior.get(symbol)
                if action.get("tradable", True) is False:
                    if row is not None or last is None:
                        raise ValueError("invalid suspension")
                    stamp = (
                        datetime.fromisoformat(last["timestamp"])
                        .replace(year=day.year, month=day.month, day=day.day)
                        .isoformat()
                    )
                    row = dict(
                        last,
                        day=day.isoformat(),
                        date=day.isoformat(),
                        volume=0,
                        timestamp=stamp,
                        known_at=stamp,
                    )
                if row is None:
                    raise ValueError("missing raw daily observation")
                bar = dict(
                    row,
                    asset_type="ETF",
                    tradable=True,
                    dividend=0.0,
                    split=1.0,
                    round_up=False,
                    payment=None,
                )
                bar.update(action)
                growth = (
                    bar["close"] * bar["split"] / (last["close"] - bar["dividend"]) if last else 1.0
                )
                bar["adj_close"] = growth * (last["adj_close"] if last else 1.0)
                prior[symbol] = bar
                yield bar
        if raw:
            raise ValueError("unexpected daily observation")

    def prepare(self, start: date, end: date, events: Any) -> dict[date, Any]:
        from joseph_mini.batch import ReplayDay

        plans = {}
        for row in self._security_rows(events["daily_bars"]):
            day = date.fromisoformat(row["day"])
            symbol = row["symbol"]
            stamp = datetime.fromisoformat(row["timestamp"])
            known = datetime.fromisoformat(row["known_at"])
            price, volume = row["close"], row["volume"]
            if (
                symbol not in self.symbols
                or row["subject"] != symbol
                or row["asset_type"] != "ETF"
                or type(row["dividend"]) not in (int, float)
                or type(row["split"]) not in (int, float)
                or not isfinite(row["dividend"])
                or row["dividend"] < 0
                or not isfinite(row["split"])
                or row["split"] <= 0
                or (
                    row["dividend"]
                    and (not row.get("payment") or date.fromisoformat(row["payment"]) < day)
                )
                or (row["split"] != 1 and type(row.get("round_up")) is not bool)
                or type(row["tradable"]) is not bool
                or any(type(v) not in (int, float) or not isfinite(v) for v in (price, volume))
                or price <= 0
                or volume < 0
                or symbol in self.rows.get(day, {})
                or stamp.utcoffset() is None
                or known.utcoffset() is None
                or known > stamp
                or stamp.astimezone(self.zone).date() != day
            ):
                raise ValueError("invalid or unsupported daily security observation")
            self.rows.setdefault(day, {})[symbol] = row
        if set(self.rows) != set(self.calendar) or any(
            set(rows)
            != {
                s
                for s in self.symbols
                if d >= getattr(self.source, "listings", {}).get(s, date.min)
            }
            for d, rows in self.rows.items()
        ):
            raise ValueError("missing daily session or instrument")
        for day in self.sessions:
            rows = self.rows[day]
            stamps = {datetime.fromisoformat(row["timestamp"]) for row in rows.values()}
            if len(stamps) != 1:
                raise ValueError("daily instrument closes must align")
            local = next(iter(stamps)).astimezone(self.zone).replace(tzinfo=None)
            bars = {
                symbol: Bar(
                    symbol=symbol,
                    trading_date=day,
                    share_split=row["split"] != 1,
                    timestamp=local,
                    open_time=local,
                    open=row["close"],
                    high=row["close"],
                    low=row["close"],
                    close=row["close"],
                    volume=row["volume"] if row["tradable"] else 0,
                    limit_up=row.get("limit_up"),
                    limit_down=row.get("limit_down"),
                )
                for symbol, row in rows.items()
            }
            plan = ReplayDay(
                [(symbol, 0.0, {symbol}, bars) for symbol in bars],
                {symbol: bar.close for symbol, bar in bars.items()},
                dict.fromkeys(bars, 0.0),
                dict.fromkeys(bars, 1.0),
                local,
                [bars],
            )
            plans[day] = lambda positions, plan=plan: plan
        return plans

    def on_opportunity(self, context: IntradayContext) -> float:
        day = context.trading_date
        row = self.rows[day][context.symbol]
        stamp = datetime.fromisoformat(row["timestamp"])
        if context.opportunity_index == 0:
            self.previous_weights = self.weights
            self.rebalance = getattr(self.source, "needs_review", lambda d: True)(day)
            if self.rebalance:
                idx = self.calendar.index(day)
                view = AsOfView(
                    {
                        "daily_bars": [
                            row
                            for d in self.calendar[max(0, idx - self.lookback_sessions) : idx + 1]
                            for row in self.rows[d].values()
                        ]
                    },
                    capabilities={"daily_bars"},
                    dated_capabilities={"daily_bars"},
                    as_of=stamp,
                    day=day,
                    calendar=self.calendar,
                    lookback_sessions=self.lookback_sessions,
                )
                pairs = list(self.source.decide(stamp, view))
            else:
                pairs = list(self.weights.items())
            self.weights = dict(pairs)
            if (
                len(self.weights) != len(pairs)
                or not set(self.weights) <= set(self.rows[day])
                or any(
                    type(w) not in (int, float) or not isfinite(w) or w < 0
                    for w in self.weights.values()
                )
                or sum(self.weights.values()) > 1
            ):
                raise ValueError("invalid funded target")
        symbol = context.symbol
        weight = self.weights.get(symbol, 0.0)
        assert context.funded_equity is not None
        price = Decimal(str(context.close))
        target = int(context.funded_equity * Decimal(str(weight)) // price)
        # A partial position bought before the sale cannot use its proceeds.
        # Reconsider it after the sale, including after a cancelled purchase.
        if target <= context.current_long:
            self.pending_switch.discard(symbol)
        elif any(f.side == "SELL" and f.symbol != symbol for f in context.fills):
            self.pending_switch.add(symbol)
        elif any(f.side == "BUY" and f.symbol == symbol for f in context.fills):
            self.pending_switch.discard(symbol)
        if (
            getattr(self.source, "hold_between_reviews", False)
            and symbol not in self.pending_switch
            and weight
            and context.current_long
            and (
                not self.rebalance
                or (len(self.weights) == 1 and self.weights == self.previous_weights)
            )
        ):
            target = int(context.current_long)
        self.decisions.append(
            {
                "decision_id": f"{day}#{context.opportunity_index}",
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
        if isinstance(strategy, DailySecurity):
            actions = {
                k: r for k, r in strategy.rows[day].items() if r["dividend"] or r["split"] != 1
            }
            if actions:
                options["security_actions"] = actions
            else:
                options.pop("security_actions", None)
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
