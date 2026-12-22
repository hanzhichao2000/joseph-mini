"""Admit daily ETF weights to the funded Batch route; the engine owns their sizing."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from math import isfinite
from typing import TYPE_CHECKING, Any, cast
from zoneinfo import ZoneInfo

from joseph_dal import CoverageCell, capability_descriptor_for_receipt

from joseph_mini.as_of import AsOfView, _instant, _visible_row
from joseph_mini.batch_progress import ReplayProgress
from joseph_mini.capabilities import EXECUTION_COSTS, SPOT_BAR
from joseph_mini.portfolio import SessionCapital
from joseph_mini.trading.day_engine import DayResult
from joseph_mini.trading.models import Position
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
    provider: Any, config: Any, expected: Any = None, capability: str = SPOT_BAR
) -> tuple[dict[str, date], dict[tuple[date, str], dict[str, Any]]] | None:
    """Validate the provider's dated listings and security events before any data loads."""

    if expected is not None:
        verified = getattr(provider, "verified_daily_terms", None)
        if not callable(verified):
            raise ValueError("provider cannot verify daily action coverage")
        listings, events, record = verified(config.model_dump())
        legacy = getattr(provider, "legacy_capability_id", None)
        declarations = getattr(provider, "capabilities", ())
        try:
            resolved_legacy = (
                capability_descriptor_for_receipt(legacy).capability_id == capability
                if isinstance(legacy, str)
                else False
            )
        except ValueError:
            resolved_legacy = False
        adapted = (
            isinstance(legacy, str)
            and expected.capability_id == legacy
            and resolved_legacy
            and any(item.capability_id == capability for item in declarations)
            and isinstance(getattr(provider, "legacy_adapter", None), dict)
        )
        if (
            record != expected
            or (expected.capability_id != capability and not adapted)
            or expected.window is None
        ):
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
    if expected is None:
        events = {
            key: {"tradable": action["tradable"]}
            for key, action in events.items()
            if "tradable" in action
        }
    return dict(listings), dict(events)


def _admitted_portfolios(config: Any, strategy: Any) -> bool:
    """One legacy EqualNotional policy, or a composed instance bound to a declared portfolio.

    Each strategy of either route owns one account and no account is shared, so
    independent accounts may each bind a different composed portfolio.
    """
    if getattr(config, "decision_path", None) is None:
        return len(config.portfolios) == 1 and config.portfolios[0].klass == "EqualNotional"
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


def daily_at_close(arrival: datetime, row: dict[str, Any]) -> dict[str, Any]:
    """Reject late observations before the stream timestamp is discarded."""
    close = _instant(row["timestamp"])
    if close is None or arrival.utcoffset() is None or arrival > close:
        raise ValueError("daily observation unavailable at close")
    visible = _visible_row(row, close, True)
    if visible is None or visible.keys() != row.keys():
        raise ValueError("daily fields unavailable at close")
    return dict(visible)


@dataclass
class SecurityMarket:
    """Admitted daily-security terms and normalized observations for one strategy."""

    symbols: tuple[str, ...]
    listings: Mapping[str, date]
    security_events: Mapping[tuple[date, str], Mapping[str, Any]]
    memory: bool
    auxiliary: frozenset[str]
    window: tuple[date, date] | None
    lot_size: int
    sessions: tuple[date, ...] = ()
    warmup: tuple[date, ...] = ()
    lookback: int = 0
    rows: Mapping[date, Mapping[str, dict[str, Any]]] = field(default_factory=dict)

    def plan_source(self, strategy: Any, sessions: Sequence[date], warmup: Sequence[date]) -> None:
        self.sessions, self.warmup = tuple(sessions), tuple(warmup)
        self.lookback = plan_daily_source(
            strategy,
            self.sessions,
            self.warmup,
            self.listings,
            self.security_events,
            self.window,
        )

    def demands(self, strategy: Any, start: date, end: date) -> set[CoverageCell]:
        return daily_demands(
            strategy,
            (*self.warmup, *self.sessions),
            self.symbols,
            self.listings,
            self.security_events,
            start,
            end,
        )

    def load(
        self, strategy: Any, events: Mapping[str, Sequence[Mapping[str, Any]]], clock: str
    ) -> None:
        calendar = (*self.warmup, *self.sessions)
        raw = normalize_daily_rows(
            events[clock],
            calendar,
            self.symbols,
            self.listings,
            self.security_events,
            self.memory,
            self.auxiliary,
        )
        self.rows = index_daily_rows(
            raw,
            calendar,
            self.symbols,
            self.listings,
            self.memory,
            self.auxiliary,
            ZoneInfo(strategy.timezone),
        )

    def declared_products(self) -> set[str]:
        return {symbol.rsplit(".", 1)[-1].upper() for symbol in self.symbols}

    def planning_scope(self) -> tuple[tuple[str, ...], tuple[date, ...], tuple[date, ...]]:
        return (), self.sessions, (*self.warmup, *self.sessions)

    def replay_calendar(self) -> tuple[tuple[date, ...], tuple[date, ...]]:
        days = tuple(sorted(set(self.sessions)))
        return days, tuple(sorted({*self.warmup, *days}))


def admit_security_market(
    strategy: Any, config: Any, providers: Any, *, base_dir: Any = None
) -> SecurityMarket | None:
    """Validate daily declarations and return admitted terms without wrapping the source."""
    if not isinstance(config.universe, list):
        return None
    lot_size = _declared_unit(strategy)
    clock = getattr(strategy, "clock", None)
    if not isinstance(clock, str) or not clock:
        raise ValueError("daily security requires a declared clock")
    sources = config.dal.sources.get(clock, ())
    if len(sources) != 1:
        raise ValueError("one registered daily security provider required")
    provider = providers[sources[0]].provider
    if (
        clock not in providers[sources[0]].capabilities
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
        from joseph_dal import resolve_expected_record

        expected = resolve_expected_record(
            clock,
            config.dal.expected_records[clock],
            config.dal.revisions[clock],
            sources,
            providers,
            base_dir=base_dir,
        )
    from joseph_dal.cache_policy import resolve_cache_policy

    memory_bound = not resolve_cache_policy(providers[sources[0]], config.dal.providers).effective
    terms = ({}, {}) if memory_bound else _daily_terms(provider, config, expected, clock)
    auxiliary = {
        symbol
        for entry in config.strategies
        for columns in (getattr(entry, "auxiliary_signals", None) or {}).values()
        for symbol in columns
    }
    if any(auxiliary.intersection(entry.instruments) for entry in config.strategies):
        raise ValueError("read-only auxiliary instrument cannot be a trading target")
    action_window = (
        (expected.window.start, expected.window.end)
        if expected is not None and expected.window is not None
        else None
    )
    listings, actions = (
        terms
        if terms is not None
        else (
            dict(getattr(strategy, "listings", {}) or {}),
            dict(getattr(strategy, "security_events", {}) or {}),
        )
    )
    return SecurityMarket(
        tuple(item.symbol for item in config.universe),
        listings,
        actions,
        memory_bound,
        frozenset(auxiliary) | frozenset(getattr(strategy, "auxiliary_instruments", ())),
        action_window,
        lot_size,
    )


def result_fields(strategy: Any, security: SecurityMarket | None) -> dict[str, Any]:
    if security is not None:
        return {
            "sessions": security.sessions,
            "warmup_dates": security.warmup,
            "identity": daily_identity(strategy, security.window, security.security_events),
            "decisions_recorded": True,
        }
    describe = getattr(strategy, "describe", None)
    return {
        "sessions": tuple(getattr(strategy, "sessions", ())),
        "warmup_dates": tuple(getattr(strategy, "warmup_dates", ())),
        "identity": describe() if callable(describe) else {},
        "decisions_recorded": hasattr(strategy, "decisions"),
    }


def strategy_sessions(strategy: Any, security: SecurityMarket | None) -> tuple[date, ...]:
    return security.sessions if security is not None else tuple(getattr(strategy, "sessions", ()))


def strategy_days(
    strategy: Any, security: SecurityMarket | None, field_name: str
) -> tuple[date, ...]:
    if security is not None:
        return security.warmup if field_name == "warmup_dates" else security.sessions
    return tuple(getattr(strategy, field_name, ()))


def demand_cells(strategy: Any, security: SecurityMarket | None, start: date, end: date) -> Any:
    return (
        security.demands(strategy, start, end)
        if security is not None
        else strategy.demands(start, end)
    )


def replay_calendar(
    strategy: Any, security: SecurityMarket | None
) -> tuple[tuple[date, ...], tuple[date, ...]]:
    if security is not None:
        return security.replay_calendar()
    sessions = tuple(getattr(strategy, "sessions", ()))
    warmup = tuple(getattr(strategy, "warmup_dates", ()))
    days = tuple(sorted(set(sessions)))
    return days, tuple(sorted({*warmup, *days}))


def declaration_with_lookback(declaration: Any, security: SecurityMarket | None) -> Any:
    if security is None or declaration is None:
        return declaration
    from dataclasses import replace

    return replace(declaration, lookback_sessions=security.lookback)


def security_commission(config: Any) -> DailyCommission | None:
    if config.dal.sources.get(EXECUTION_COSTS):
        return None
    return DailyCommission(float(config.trading_gateway.params["commission_bp"]))


def daily_at_close_rows(stream: Any) -> list[dict[str, Any]]:
    return [daily_at_close(arrival, row) for arrival, row in stream]


def account_products(strategy: Any, security: SecurityMarket | None, config: Any) -> set[str]:
    if security is not None:
        return security.declared_products()
    from joseph_mini.batch_universe import weight_products as _weight_products

    return {product.rsplit(".", 1)[-1].upper() for product in _weight_products(strategy, config)}


def planning_scope(
    strategy: Any, security: SecurityMarket | None, config: Any
) -> tuple[tuple[str, ...], tuple[date, ...], tuple[date, ...]]:
    if security is not None:
        return security.planning_scope()

    from joseph_mini.batch_universe import weight_products as _weight_products

    sessions = tuple(getattr(strategy, "sessions", ()))
    return (
        _weight_products(strategy, config),
        sessions,
        (*getattr(strategy, "warmup_dates", ()), *sessions),
    )


def session_capital(
    results: Sequence[tuple[date, DayResult]],
    positions: Sequence[Position],
    unfinished: bool,
) -> SessionCapital:
    return SessionCapital(
        True,
        results[-1][1].capital if results else 0.0,
        bool(positions or unfinished),
    )


def plan_daily_source(
    source: Any,
    sessions: Sequence[date],
    warmup: Sequence[date],
    listings: Mapping[str, date],
    security_events: Mapping[tuple[date, str], Mapping[str, Any]],
    action_window: tuple[date, date] | None,
) -> int:
    calendar = (*warmup, *sessions)
    if action_window and calendar:
        start, end = action_window
        if calendar[0] < start or calendar[-1] > end:
            raise ValueError("daily actions must cover warm-up and replay")
    bind = getattr(source, "bind_daily_eligibility", None)
    if callable(bind):
        # The host demands the same grid: listing dates and suspended cells
        # only, never the dated events themselves.
        bind(
            listings,
            frozenset(
                (day, symbol)
                for (day, symbol), terms in security_events.items()
                if not terms.get("tradable", True)
            ),
        )
    source.plan(list(sessions), list(warmup))
    window = source.lookback_sessions
    if type(window) is not int or window < 0:
        raise ValueError("daily strategy must declare a non-negative integer lookback_sessions")
    return window


def daily_demands(
    source: Any,
    calendar: Sequence[date],
    symbols: Sequence[str],
    listings: Mapping[str, date],
    security_events: Mapping[tuple[date, str], Mapping[str, Any]],
    start: date,
    end: date,
) -> set[CoverageCell]:
    grid = {(day, symbol) for day in calendar for symbol in symbols}
    excluded = {
        cell
        for cell in grid
        if cell[0] < listings.get(cell[1], date.min)
        or not security_events.get(cell, {}).get("tradable", True)
    }
    required = {CoverageCell(source.clock, day, symbol) for day, symbol in grid - excluded}
    # Dated terms may come from the provider; the source may demand the whole
    # calendar or only the cells it knows are tradable.
    declared = {(cell.day, cell.symbol) for cell in source.demands(start, end)}
    if not declared <= grid or (declared & (grid - excluded)) != grid - excluded:
        raise ValueError("daily demands differ from admitted calendar and symbol")
    return required


def normalize_daily_rows(
    rows: Any,
    calendar: Sequence[date],
    symbols: Sequence[str],
    listings: Mapping[str, date],
    security_events: Mapping[tuple[date, str], Mapping[str, Any]],
    memory_rows: bool,
    auxiliary: frozenset[str],
) -> Any:
    """Keep memory rows authoritative; legacy terms can supply suspensions and actions."""
    terms = security_events
    raw = {}
    for row in rows:
        key = (date.fromisoformat(row["day"]), row["symbol"])
        if key in raw:
            raise ValueError("duplicate daily observation")
        raw[key] = row
    prior: dict[str, dict[str, Any]] = {}
    identities: dict[str, str] = {}
    for day in calendar:
        for symbol in symbols:
            if day < listings.get(symbol, date.min):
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
            asset_type = row.get("asset_type")
            if asset_type not in ("ETF", "INDEX"):
                raise ValueError("daily observation requires an explicit supported asset type")
            if symbol in identities and identities[symbol] != asset_type:
                raise ValueError("contradictory daily asset identity")
            identities[symbol] = asset_type
            if asset_type == "INDEX":
                if symbol not in auxiliary or row.get("tradable", False) is not False:
                    raise ValueError("index observations must be non-tradable auxiliary signals")
                if action:
                    raise ValueError("index observation cannot have security events")
                yield dict(row)
                continue
            if row.get("tradable") is False and action.get("tradable") is True:
                raise ValueError("contradictory tradability evidence")
            # Memory observations carry vendor prices and actions explicitly.
            if memory_rows:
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
                if type(adjusted) not in (int, float) or not isfinite(adjusted) or adjusted <= 0:
                    raise ValueError("memory daily observation requires vendor adjusted close")
                if row["split"] != 1 and symbol not in auxiliary:
                    raise ValueError("traded instrument split is unsupported for memory daily data")
            bar = dict(row)
            if not memory_rows:
                # Only dated terms can authorize security actions. Reject conflicts
                # before deriving adjusted prices or handing a bar to the engine.
                for field, neutral in (
                    ("dividend", 0.0),
                    ("split", 1.0),
                    ("payment", None),
                    ("round_up", False),
                ):
                    value = bar.pop(field, neutral)
                    if (field in ("dividend", "split") and isinstance(value, bool)) or (
                        value != neutral and value != action.get(field, neutral)
                    ):
                        raise ValueError("daily bar contains an unverified security event")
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
            if not memory_rows:
                growth = (
                    bar["close"] * bar["split"] / (last["close"] - bar["dividend"]) if last else 1.0
                )
                bar["adj_close"] = growth * (last["adj_close"] if last else 1.0)
            prior[symbol] = bar
            yield bar
    if raw:
        raise ValueError("unexpected daily observation")


def index_daily_rows(
    normalized: Any,
    calendar: Sequence[date],
    symbols: Sequence[str],
    listings: Mapping[str, date],
    memory_rows: bool,
    auxiliary: frozenset[str],
    zone: ZoneInfo,
) -> dict[date, dict[str, dict[str, Any]]]:
    indexed: dict[date, dict[str, dict[str, Any]]] = {}
    for row in normalized:
        day = date.fromisoformat(row["day"])
        symbol = row["symbol"]
        stamp = datetime.fromisoformat(row["timestamp"])
        known = datetime.fromisoformat(row["known_at"])
        if row.get("asset_type") == "INDEX":
            if (
                symbol not in symbols
                or symbol not in auxiliary
                or row["subject"] != symbol
                or row.get("tradable", False) is not False
                or symbol in indexed.get(day, {})
                or stamp.utcoffset() is None
                or known.utcoffset() is None
                or known > stamp
                or stamp.astimezone(zone).date() != day
            ):
                raise ValueError("invalid or unsupported index observation")
            indexed.setdefault(day, {})[symbol] = row
            continue
        price, volume = row["close"], row["volume"]
        if (
            symbol not in symbols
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
                and not (memory_rows and symbol in auxiliary)
                and type(row.get("round_up")) is not bool
            )
            or type(row["tradable"]) is not bool
            or any(type(v) not in (int, float) or not isfinite(v) for v in (price, volume))
            or price <= 0
            or volume < 0
            or symbol in indexed.get(day, {})
            or stamp.utcoffset() is None
            or known.utcoffset() is None
            or known > stamp
            or stamp.astimezone(zone).date() != day
        ):
            raise ValueError("invalid or unsupported daily security observation")
        indexed.setdefault(day, {})[symbol] = row
    if set(indexed) != set(calendar) or any(
        set(rows) != {s for s in symbols if d >= listings.get(s, date.min)}
        for d, rows in indexed.items()
    ):
        raise ValueError("missing daily session or instrument")
    return indexed


def daily_review_days(
    source: Any, sessions: Sequence[date], warmup_dates: Sequence[date], calendar: Sequence[date]
) -> tuple[date, ...]:
    """The declared review closes, or every session the source asks to review."""
    declared = getattr(source, "review_days", None)
    if declared is None:
        review = getattr(source, "needs_review", lambda d: True)
        return tuple(day for day in sessions if review(day))
    if (
        not isinstance(declared, tuple)
        or not declared
        or any(type(day) is not date for day in declared)
        or list(declared) != sorted(set(declared))
        or any(day not in calendar for day in declared)
        or (warmup_dates and declared[0] < warmup_dates[-1])
    ):
        raise ValueError("review days must be an increasing tuple of calendar dates")
    return declared


def daily_execution_reviews(sessions: Sequence[date], reviews: Sequence[date]) -> dict[date, date]:
    """Map each execution session to its latest preceding published review."""
    executions: dict[date, date] = {}
    for review in reviews:
        following = next((day for day in sessions if day > review), None)
        if following is not None:
            executions[following] = review
    return executions


def daily_identity(strategy: Any, action_window: Any, events: Mapping[Any, Any]) -> dict[str, Any]:
    identity: dict[str, Any] = {
        "clock": strategy.clock,
        "primary_instrument": strategy.primary_instrument,
        "timezone": strategy.timezone,
    }
    if action_window:
        actions = events.values()
        identity["source_actions"] = {
            "distributions": sum(bool(a.get("dividend")) for a in actions),
            "conversions": sum(a.get("split", 1) != 1 for a in actions),
            "halts": sum(a.get("tradable") is False for a in actions),
        }
    return identity


def daily_decision_records(
    day: date,
    review: date,
    decided_at: datetime,
    targets: Sequence[tuple[str, float]],
    trace: Mapping[str, Any],
    suspended: Sequence[str],
) -> list[dict[str, Any]]:
    """Record all published targets, including a suspended basket's skipped targets."""
    inputs = dict(trace)
    if suspended:
        inputs["skipped_suspended"] = list(suspended)
    return [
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
        for index, (symbol, weight) in enumerate(targets)
    ]


def publish_daily(
    source: Any,
    day: date,
    calendar: tuple[date, ...],
    rows: Mapping[date, Mapping[str, dict[str, Any]]],
    lookback_sessions: int,
    memory_rows: bool,
    auxiliary: frozenset[str],
) -> tuple[dict[str, float] | None, dict[str, Any]]:
    stamps = {datetime.fromisoformat(row["timestamp"]) for row in rows[day].values()}
    if len(stamps) != 1:
        raise ValueError("daily instrument closes must align")
    stamp = next(iter(stamps))
    idx = calendar.index(day)
    # The window spans every close a review reads: lookback + 1 sessions, or as many
    # sessions as the oldest month-end of a month-end factor lies back.
    view = AsOfView(
        {
            source.clock: [
                row
                for d in calendar[max(0, idx - lookback_sessions) : idx + 1]
                for row in rows[d].values()
            ]
        },
        capabilities={source.clock},
        dated_capabilities={source.clock},
        as_of=stamp,
        day=day,
        calendar=calendar,
        lookback_sessions=lookback_sessions,
    )
    trace = getattr(source, "trace", None)
    before = len(trace) if isinstance(trace, list) else 0
    pairs = source.decide(stamp, view)
    # Only a record this review actually appended is its trace.
    appended = trace if isinstance(trace, list) and len(trace) > before else None
    result_trace = dict(appended[-1]) if appended else {}
    if pairs is None:
        return None, result_trace
    pairs = list(pairs)
    weights = dict(pairs)
    if (
        len(weights) != len(pairs)
        or (memory_rows and bool(set(weights) & auxiliary))
        or not {symbol for symbol, w in weights.items() if w > 0} <= set(rows[day])
        or any(type(w) not in (int, float) or not isfinite(w) or w < 0 for w in weights.values())
        or sum(weights.values()) > 1
    ):
        raise ValueError("invalid funded target")
    return weights, result_trace


def prepare_security_reviews(
    strategy: Any,
    security: SecurityMarket | None,
    days: tuple[date, ...],
    calendar: tuple[date, ...],
) -> tuple[dict[date, tuple[dict[str, float] | None, dict[str, Any]]], dict[date, date]]:
    """Publish every scheduled review and map execution sessions to those reviews."""
    if security is None:
        return {}, {}
    reviews = daily_review_days(strategy, days, security.warmup, calendar)
    published = {
        review: publish_daily(
            strategy,
            review,
            calendar,
            security.rows,
            security.lookback,
            security.memory,
            security.auxiliary,
        )
        for review in reviews
    }
    return published, daily_execution_reviews(days, reviews)


def security_day_stamp(security: SecurityMarket, day: date) -> datetime:
    stamps = {datetime.fromisoformat(row["timestamp"]) for row in security.rows[day].values()}
    if len(stamps) != 1:
        from joseph_mini.batch_providers import BatchError

        raise BatchError("daily instrument closes must align")
    return next(iter(stamps))


def replay_security_day(
    security: SecurityMarket,
    day: date,
    review: date | None,
    reviews: Mapping[date, tuple[dict[str, float] | None, dict[str, Any]]],
    positions: tuple[Position, ...],
    replay: Any,
    engine: Any,
    multiplier: dict[str, float],
    margin_rates: dict[str, float],
    *,
    finalize: bool,
    transfer: float,
) -> DayResult:
    """Plan, record and replay one funded daily-security session."""
    targets, trace = reviews[review] if review is not None else (None, {})
    plan = replay.plan_security_day(
        day,
        security.rows[day].values(),
        tuple(targets.items()) if targets is not None else None,
        positions,
        lot_size=security.lot_size,
        auxiliary=security.auxiliary,
    )
    if review is not None and targets is not None:
        replay.recorded_decisions.extend(
            daily_decision_records(
                day,
                review,
                replay._local(security_day_stamp(security, review)),
                plan.recorded_targets,
                trace,
                plan.suspended,
            )
        )
    multiplier.update(plan.multiplier)
    margin_rates.update(plan.margin_rates)
    return cast(
        DayResult,
        engine.replay_batch_day(
            trading_date=day,
            opportunities=plan.opportunities,
            contract_bars=plan.bars,
            settlement_price=plan.settlement_price,
            margin_rates=plan.margin_rates,
            settlement_timestamp=plan.settlement_timestamp,
            finalize=finalize,
            next_open=False,
            next_close=True,
            funded=True,
            decision_bars_to_feed=False,
            sizer=WholeLots(),
            lot_size=plan.lot_size,
            security_actions=plan.security_actions,
            portfolio_transfer=transfer,
        ),
    )


class DailySecurity:
    """Retired direct daily-security input, identified for early rejection."""

    decision_timing = "next_close"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


def admit_security_strategy(
    strategy: Any, config: Any, providers: Any, *, base_dir: Any = None
) -> SecurityMarket | None:
    if isinstance(strategy, DailySecurity) and strategy.decision_timing == "next_close":
        from joseph_mini.batch_providers import BatchError

        raise BatchError("unsupported timing next_close for direct DailySecurity")
    return admit_security_market(strategy, config, providers, base_dir=base_dir)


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
        for day, result in results:
            if recorded[day] != len(result.allocations):
                raise BatchError(f"recorded decisions do not match opportunities on {day}")
    return tuple(results)
