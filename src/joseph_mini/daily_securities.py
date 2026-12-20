"""Admit daily ETF weights to the funded Batch route; the engine owns their sizing."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from math import isfinite
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from joseph_dal import CoverageCell

from joseph_mini.as_of import AsOfView, _instant, _visible_row
from joseph_mini.batch_progress import ReplayProgress
from joseph_mini.trading.day_engine import DayResult
from joseph_mini.trading.models import Bar, Position
from joseph_mini.trading.sizing import WholeLots

if TYPE_CHECKING:
    from joseph_mini.batch import Engine, ReplayDay, _DecisionSettings, _DirectStrategy


class DailyCommission:
    """Explicit gateway rate for whole-share securities with a unit multiplier."""

    def __init__(self, bp: float):
        self.rate = bp / 10000

    def cost(self, symbol: str, trading_day: date, at: datetime) -> Any:
        from joseph_dal.execution_costs import CostRecord

        return CostRecord(symbol, trading_day, at, self.rate, 0.0, 1.0)


def _declared_unit(strategy: Any) -> int:
    """The experiment's declared trading unit; no exchange default is assumed."""
    lot_size = getattr(strategy, "lot_size", None)
    if isinstance(lot_size, bool) or type(lot_size) is not int or lot_size <= 0:
        raise ValueError("daily strategy must declare a positive integer lot_size measurement unit")
    return lot_size


def _daily_terms(
    provider: Any, config: Any, expected: Any = None
) -> tuple[dict[str, date], dict[tuple[date, str], dict[str, Any]]] | None:
    """Validate the provider's dated listings and security events before any data loads."""

    if expected is not None:
        verified = getattr(provider, "verified_daily_terms", None)
        if not callable(verified):
            raise ValueError("provider cannot verify daily action coverage")
        listings, events, record = verified(config.model_dump())
        if record != expected or expected.capability_id != "daily_bars" or expected.window is None:
            raise ValueError("daily action revision mismatch")
        if set(listings) != {item.symbol for item in config.universe}:
            raise ValueError("incomplete action scope")
        for day, symbol in events:
            if symbol not in listings or not expected.window.start <= day <= expected.window.end:
                raise ValueError("event outside action coverage")
    else:
        daily_terms = getattr(provider, "daily_terms", None)
        if not callable(daily_terms):
            return None
        listings, events = daily_terms(config.model_dump())
    if not isinstance(listings, Mapping) or not isinstance(events, Mapping):
        raise TypeError("daily terms must be listings and security event mappings")
    for symbol, listed in listings.items():
        if not isinstance(symbol, str) or type(listed) is not date:
            raise ValueError("daily listings require symbol keys and date values")
    for key, action in events.items():
        if (
            not isinstance(key, tuple)
            or len(key) != 2
            or type(key[0]) is not date
            or not isinstance(key[1], str)
            or not isinstance(action, Mapping)
            or set(action) - {"tradable", "split", "dividend", "round_up", "payment"}
        ):
            raise ValueError("invalid security event")
        day = key[0]
        if "tradable" in action and type(action["tradable"]) is not bool:
            raise ValueError("invalid security event")
        for name in ("split", "dividend"):
            if name in action and (
                isinstance(action[name], bool)
                or not isinstance(action[name], (int, float))
                or not isfinite(action[name])
                or action[name] < 0
            ):
                raise ValueError("invalid security event")
        if "split" in action and action["split"] <= 0:
            raise ValueError("invalid security event")
        if "round_up" in action and type(action["round_up"]) is not bool:
            raise ValueError("invalid security event")
        if "payment" in action and (
            not isinstance(action["payment"], str) or date.fromisoformat(action["payment"]) < day
        ):
            raise ValueError("invalid security event")
        if action.get("dividend") and "payment" not in action:
            raise ValueError("invalid security event")
    return dict(listings), dict(events)


def _admitted_portfolios(config: Any, strategy: Any) -> bool:
    """One legacy EqualNotional policy, or a composed instance bound to a declared portfolio.

    Each strategy of either route owns one account and no account is shared, so
    independent accounts may each bind a different composed portfolio.
    """
    if getattr(config, "decision_path", None) is None:
        from joseph_mini.batch_config import allocation_name

        return (
            len(config.portfolios) == 1
            and allocation_name(config.portfolios[0].klass) == "EqualNotional"
        )
    from joseph_mini.decision_host import ComposedDecision

    if not isinstance(strategy, ComposedDecision):
        return False
    declared = {portfolio.id for portfolio in config.portfolios}
    entry = next((item for item in config.strategies if item.id == strategy.strategy_id), None)
    accounts = {account.id: account for account in config.accounts}
    return (
        entry is not None
        and entry.portfolio in declared
        and len(entry.accounts) == 1
        and accounts[entry.accounts[0]].lot_size == strategy.lot_size > 0
    )


def adapt_daily(strategy: Any, config: Any, providers: Any) -> Any:
    """Check the offline instrument declaration before calendar or market access."""
    if getattr(strategy, "clock", None) != "daily_bars":
        if isinstance(config.universe, list):
            raise ValueError("explicit daily universe requires a daily security strategy")
        return strategy
    _declared_unit(strategy)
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
        or not _admitted_portfolios(config, strategy)
        or config.session_close
        or config.settlement_cutoffs
        or not 0 < config.trading_gateway.params.get("participation", 0) <= 1
    ):
        raise ValueError("unsupported daily security execution settings")
    expected = None
    if getattr(config.dal, "corporate_actions", None) is not None:
        from joseph_mini.batch_pin import read_expected_record

        expected = read_expected_record(
            config.dal.expected_records["daily_bars"],
            config.dal.revisions["daily_bars"],
            sources,
            providers,
        )
    memory = getattr(config.dal, "memory", None)
    memory_bound = memory is not None and sources[0] in memory.providers
    terms = ({}, {}) if memory_bound else _daily_terms(provider, config, expected)
    auxiliary: set[str] = set()
    if memory_bound:
        if getattr(providers[sources[0]], "memory_batch", False) is not True:
            raise ValueError("bound daily memory source is not a memory provider")
        auxiliary = {
            symbol
            for entry in config.strategies
            for columns in (getattr(entry, "auxiliary_signals", None) or {}).values()
            for symbol in columns
        }
        if any(auxiliary.intersection(entry.instruments) for entry in config.strategies):
            raise ValueError("read-only auxiliary instrument cannot be a trading target")
    security = DailySecurity(
        strategy,
        tuple(item.symbol for item in config.universe),
        terms,
        memory_rows=memory_bound,
        auxiliary=auxiliary,
    )
    if expected is not None and expected.window is not None:
        security.action_window = (expected.window.start, expected.window.end)
    return security


class DailySecurity:
    """Funded instruments with an admitted daily clock and dated corporate actions."""

    planning = "calendar"
    decision_timing = "next_close"
    session_admission = False

    def __init__(
        self,
        strategy: Any,
        symbols: tuple[str, ...],
        terms: tuple[dict[str, date], dict[tuple[date, str], dict[str, Any]]] | None = None,
        *,
        memory_rows: bool = False,
        auxiliary: set[str] | None = None,
    ):
        self.source = strategy
        self.symbol = strategy.primary_instrument
        self.symbols = symbols
        self.warmup_sessions = strategy.warmup_sessions
        self.lookback_sessions = strategy.lookback_sessions
        # A composed source may narrow its warm-up and window once the calendar is known,
        # and may read auxiliary columns that never receive a target.
        self.warmup_days: Callable[[Sequence[date], date], list[date]] | None = getattr(
            strategy, "warmup_days", None
        )
        self.memory_rows = memory_rows
        self.auxiliary = frozenset(getattr(strategy, "auxiliary_instruments", ())) | frozenset(
            auxiliary or ()
        )
        self.lot_size = _declared_unit(strategy)
        self.weights: dict[str, float] = {}
        # Dated terms are consumed here per day; the decision only sees as-of rows.
        listings, events = (
            terms
            if terms is not None
            else (
                dict(getattr(strategy, "listings", {}) or {}),
                dict(getattr(strategy, "security_events", {}) or {}),
            )
        )
        self.listings: dict[str, date] = dict(listings)
        self.action_window: tuple[date, date] | None = None
        self.security_events: dict[tuple[date, str], dict[str, Any]] = dict(events)
        self.snapshots: dict[date, dict[str, float] | None] = {}
        self.traces: dict[date, dict[str, Any]] = {}
        self.skipped: list[tuple[date, date, tuple[str, ...]]] = []
        self.timezone = strategy.timezone
        self.zone = ZoneInfo(self.timezone)
        self.decisions: list[dict[str, Any]] = []
        self.rows: dict[date, dict[str, dict[str, Any]]] = {}
        self._day_bars: dict[date, tuple[dict[str, Bar], datetime]] = {}

    def describe(self) -> dict[str, Any]:
        identity: dict[str, Any] = {
            "clock": "daily_bars",
            "primary_instrument": self.symbol,
            "timezone": self.timezone,
        }
        if self.action_window:
            actions = self.security_events.values()
            identity["source_actions"] = {
                "distributions": sum(bool(a.get("dividend")) for a in actions),
                "conversions": sum(a.get("split", 1) != 1 for a in actions),
                "halts": sum(a.get("tradable") is False for a in actions),
            }
        return identity

    def plan(self, sessions: list[date], warmup: list[date]) -> None:
        self.sessions = tuple(sessions)
        self.warmup_dates = tuple(warmup)
        self.calendar = (*self.warmup_dates, *self.sessions)
        if self.action_window and self.calendar:
            start, end = self.action_window
            if self.calendar[0] < start or self.calendar[-1] > end:
                raise ValueError("daily actions must cover warm-up and replay")
        bind = getattr(self.source, "bind_daily_eligibility", None)
        if callable(bind):
            # The host demands the same grid: listing dates and suspended cells
            # only, never the dated events themselves.
            bind(
                self.listings,
                frozenset(
                    (day, symbol)
                    for (day, symbol), terms in self.security_events.items()
                    if not terms.get("tradable", True)
                ),
            )
        self.source.plan(list(sessions), list(warmup))
        window = self.source.lookback_sessions
        if type(window) is not int or window < 0:
            raise ValueError("daily strategy must declare a non-negative integer lookback_sessions")
        self.lookback_sessions = window

    def demands(self, start: date, end: date) -> set[CoverageCell]:
        grid = {(day, symbol) for day in self.calendar for symbol in self.symbols}
        excluded = {
            cell
            for cell in grid
            if cell[0] < self.listings.get(cell[1], date.min)
            or not self.security_events.get(cell, {}).get("tradable", True)
        }
        required = {CoverageCell("daily_bars", day, symbol) for day, symbol in grid - excluded}
        # Dated terms may come from the provider; the source may demand the whole
        # calendar or only the cells it knows are tradable.
        declared = {(cell.day, cell.symbol) for cell in self.source.demands(start, end)}
        if not declared <= grid or (declared & (grid - excluded)) != grid - excluded:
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
        """Keep memory rows authoritative; legacy terms can supply suspensions and actions."""
        terms = self.security_events
        raw = {}
        for row in rows:
            key = (date.fromisoformat(row["day"]), row["symbol"])
            if key in raw:
                raise ValueError("duplicate daily observation")
            raw[key] = row
        prior: dict[str, dict[str, Any]] = {}
        for day in self.calendar:
            for symbol in self.symbols:
                if day < self.listings.get(symbol, date.min):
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
                    # A prior mark carries no event of its own; only this day's
                    # declared terms may act on it.
                    row = dict(
                        last,
                        day=day.isoformat(),
                        date=day.isoformat(),
                        volume=0,
                        timestamp=stamp,
                        known_at=stamp,
                        dividend=0.0,
                        split=1.0,
                        payment=None,
                    )
                    row.pop("round_up", None)
                if row is None:
                    raise ValueError("missing raw daily observation")
                # Memory observations carry vendor prices and actions explicitly.
                if self.memory_rows:
                    required = {
                        "asset_type",
                        "tradable",
                        "dividend",
                        "split",
                        "payment",
                        "adj_close",
                    }
                    if not required <= row.keys():
                        raise ValueError("incomplete memory daily observation")
                    adjusted = row["adj_close"]
                    if (
                        type(adjusted) not in (int, float)
                        or not isfinite(adjusted)
                        or adjusted <= 0
                    ):
                        raise ValueError("memory daily observation requires vendor adjusted close")
                    if row["split"] != 1 and symbol not in self.auxiliary:
                        raise ValueError(
                            "traded instrument split is unsupported for memory daily data"
                        )
                # Dated terms override the raw flags; absent both keep the raw evidence.
                bar = dict(row) if self.memory_rows else dict(row, asset_type="ETF")
                for name, default in (
                    ("tradable", True),
                    ("dividend", 0.0),
                    ("split", 1.0),
                    ("payment", None),
                ):
                    bar.setdefault(name, default)
                bar.update(action)
                # A conversion needs an explicit rounding policy; prepare rejects
                # a split without one.
                if bar["split"] == 1:
                    bar.setdefault("round_up", False)
                if not self.memory_rows:
                    growth = (
                        bar["close"] * bar["split"] / (last["close"] - bar["dividend"])
                        if last
                        else 1.0
                    )
                    bar["adj_close"] = growth * (last["adj_close"] if last else 1.0)
                prior[symbol] = bar
                yield bar
        if raw:
            raise ValueError("unexpected daily observation")

    def prepare(self, start: date, end: date, events: Any) -> dict[date, Any]:
        plans: dict[date, Any] = {}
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
                or (
                    row["split"] != 1
                    and not (self.memory_rows and symbol in self.auxiliary)
                    and type(row.get("round_up")) is not bool
                )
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
            set(rows) != {s for s in self.symbols if d >= self.listings.get(s, date.min)}
            for d, rows in self.rows.items()
        ):
            raise ValueError("missing daily session or instrument")
        for day in self.sessions:
            self._day_bars[day] = self._session_bars(day)[:2]
        reviews = self._review_days()
        for review in reviews:
            self._publish(review)
        for review in reviews:
            following = next((day for day in self.sessions if day > review), None)
            if following is not None:
                # A review only sets weights at its close; the next session sizes
                # and trades them. A later review of the same next session wins.
                plans[following] = lambda positions, day=following, review=review: (
                    self._plan_day(day, review, positions)
                    if self.snapshots[review] is not None
                    else self._idle_day(day)
                )
        for day in self.sessions:
            plans.setdefault(day, lambda positions, day=day: self._idle_day(day))
        return plans

    def _session_bars(self, day: date) -> tuple[dict[str, Bar], datetime, datetime]:
        rows = self.rows[day]
        stamps = {datetime.fromisoformat(row["timestamp"]) for row in rows.values()}
        if len(stamps) != 1:
            raise ValueError("daily instrument closes must align")
        stamp = next(iter(stamps))
        local = stamp.astimezone(self.zone).replace(tzinfo=None)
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
            if not (self.memory_rows and symbol in self.auxiliary)
        }
        return bars, local, stamp

    def _review_days(self) -> tuple[date, ...]:
        """The declared review closes, or every session the source asks to review."""
        declared = getattr(self.source, "review_days", None)
        if declared is None:
            review = getattr(self.source, "needs_review", lambda d: True)
            return tuple(day for day in self.sessions if review(day))
        if (
            not isinstance(declared, tuple)
            or not declared
            or any(type(day) is not date for day in declared)
            or list(declared) != sorted(set(declared))
            or any(day not in self.calendar for day in declared)
            or (self.warmup_dates and declared[0] < self.warmup_dates[-1])
        ):
            raise ValueError("review days must be an increasing tuple of calendar dates")
        return declared

    def _publish(self, day: date) -> None:
        """Run one review from the rows visible at that close.

        The strategy returns ranked weights, an empty selection that liquidates,
        or None, which publishes no plan: nothing is traded at the next session.
        """
        _, _, stamp = self._session_bars(day)
        idx = self.calendar.index(day)
        # The window spans every close a review reads: lookback + 1 sessions, or as many
        # sessions as the oldest month-end of a month-end factor lies back.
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
        trace = getattr(self.source, "trace", None)
        before = len(trace) if isinstance(trace, list) else 0
        pairs = self.source.decide(stamp, view)
        # Only a record this review actually appended is its trace.
        appended = trace if isinstance(trace, list) and len(trace) > before else None
        self.traces[day] = dict(appended[-1]) if appended else {}
        if pairs is None:
            self.snapshots[day] = None
            return
        pairs = list(pairs)
        weights = dict(pairs)
        if (
            len(weights) != len(pairs)
            or (self.memory_rows and bool(set(weights) & self.auxiliary))
            or not {symbol for symbol, w in weights.items() if w > 0} <= set(self.rows[day])
            or any(
                type(w) not in (int, float) or not isfinite(w) or w < 0 for w in weights.values()
            )
            or sum(weights.values()) > 1
        ):
            raise ValueError("invalid funded target")
        self.weights = weights
        self.snapshots[day] = weights

    def _idle_day(self, day: date) -> ReplayDay:
        """A session without a plan: value, corporate actions and due payments only."""
        from joseph_mini.batch import ReplayDay

        bars, local = self._day_bars[day]
        return ReplayDay(
            (),
            {symbol: bar.close for symbol, bar in bars.items()},
            dict.fromkeys(bars, 0.0),
            dict.fromkeys(bars, 1.0),
            local,
            [bars],
        )

    def _plan_day(self, day: date, review: date, positions: Sequence[Position]) -> ReplayDay:
        """The published snapshot in rank order, then every other symbol at zero.

        The engine sizes the batch at this close against the positions it holds,
        so an exit is planned from what is actually held and confirmed sales fund
        purchases at the same boundary.
        """
        from joseph_mini.batch import ReplayDay

        bars, local = self._day_bars[day]
        decided_at = self._session_bars(review)[1]
        weights = self.snapshots[review]
        assert weights is not None
        members = [(symbol, weight) for symbol, weight in weights.items() if weight > 0]
        named = {symbol for symbol, _ in members}
        # A positive target or a real holding needs its bar; only listed symbols
        # with a bar may be padded with an exit at zero.
        if any(symbol not in bars for symbol in named) or any(
            p.symbol in self.symbols and p.quantity and p.symbol not in bars for p in positions
        ):
            raise ValueError("missing bar for a target or holding")
        involved = named | {
            p.symbol for p in positions if p.symbol in self.symbols and p.symbol not in named
        }
        # A suspension anywhere in the basket skips the whole rebalance at this
        # close; the next review trades again from what is actually held.
        suspended = tuple(s for s in sorted(involved) if not self.rows[day][s]["tradable"])
        # Read-only auxiliary columns hold no trading authority: no exit target is even
        # offered for them, so the sizer and gateway never see the instrument.
        opportunities = [(symbol, weight, {symbol}, bars) for symbol, weight in members] + [
            (symbol, 0.0, {symbol}, bars)
            for symbol in self.symbols
            if symbol not in named and symbol in bars and symbol not in self.auxiliary
        ]
        inputs = dict(self.traces.get(review, {}))
        if suspended:
            inputs["skipped_suspended"] = list(suspended)
        for index, (symbol, weight, _, _) in enumerate(opportunities):
            self.decisions.append(
                {
                    "decision_id": f"{day.isoformat()}#{index}",
                    "trading_date": review,
                    "timestamp": decided_at,
                    "execution_date": day,
                    "symbol": symbol,
                    "weight": weight,
                    "target_quantity": None,
                    "inputs": dict(inputs),
                }
            )
        if suspended:
            self.skipped.append((day, review, suspended))
            return self._idle_day(day)
        return ReplayDay(
            opportunities,
            {symbol: bar.close for symbol, bar in bars.items()},
            dict.fromkeys(bars, 0.0),
            dict.fromkeys(bars, 1.0),
            local,
            [bars],
        )


def _run_direct_days(
    engine: Engine,
    strategy: _DirectStrategy,
    days: Sequence[date],
    plans: Mapping[date, Callable[[tuple[Position, ...]], ReplayDay]],
    multiplier: dict[str, float],
    margin_rates: dict[str, float],
    settings: _DecisionSettings,
    progress: ReplayProgress | None = None,
) -> tuple[tuple[date, DayResult], ...]:
    from joseph_mini.batch import BatchError, _record_date

    options: dict[str, Any] = {}
    if isinstance(strategy, DailySecurity):
        options.update(
            funded=True,
            next_close=True,
            decision_bars_to_feed=False,
            sizer=WholeLots(),
            lot_size=strategy.lot_size,
        )
    results: list[tuple[date, DayResult]] = []
    positions: tuple[Position, ...] = ()
    for day in days:
        plan = plans[day](positions)
        multiplier.update(plan.multiplier)
        margin_rates.update(plan.margin_rates)
        if isinstance(strategy, DailySecurity):
            actions = {
                k: r
                for k, r in strategy.rows[day].items()
                if (r["dividend"] or r["split"] != 1)
                and not (strategy.memory_rows and k in strategy.auxiliary)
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
        if progress is not None:
            progress.advance()
        positions = result.positions
    if hasattr(strategy, "decisions"):
        records = list(strategy.decisions)
        # A record names its execution session; an older record falls back to its date.
        recorded = Counter(
            _record_date(record.get("execution_date", record["trading_date"])) for record in records
        )
        skipped = (
            {d for d, _, _ in strategy.skipped} if isinstance(strategy, DailySecurity) else set()
        )
        for day, result in results:
            if day in skipped:
                if result.allocations or result.fills or not recorded[day]:
                    raise BatchError(f"invalid suspended basket on {day}")
                continue
            if recorded[day] != len(result.allocations):
                raise BatchError(f"recorded decisions do not match opportunities on {day}")
    return tuple(results)
