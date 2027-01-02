"""Admit daily ETF weights to the funded Batch route; the engine owns their sizing."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import date, datetime
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

from joseph_dal import (
    CoverageCell,
    capability_descriptor_for_receipt,
    default_capability_registry,
)
from joseph_dal.manifest_replay import load_bundle_plan

from joseph_mini.as_of import AsOfView, _instant, _visible_row
from joseph_mini.batch_admission import AdmissionState
from joseph_mini.batch_providers import BatchError
from joseph_mini.batch_replay import EngineDay, ReplayDay
from joseph_mini.capabilities import (
    CORPORATE_ACTION,
    EXECUTION_COSTS,
    SECURITY_STATUS,
    SPOT_BAR,
    securities_manifest_roles,
)
from joseph_mini.oms.timers import TradingSessions
from joseph_mini.portfolio import SessionCapital
from joseph_mini.trading.day_engine import DayResult
from joseph_mini.trading.models import Bar, Position
from joseph_mini.trading.sizing import WholeLots
from joseph_mini.weight_types import WeightStrategyError, aware_clock, local_time, row_day


class OpeningPoint(Bar):
    is_opening_point: Literal[True] = True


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
    listings, validated = _validate_terms_mappings(listings, events)
    if expected is None:
        return listings, {
            key: {"tradable": action["tradable"]}
            for key, action in validated.items()
            if "tradable" in action
        }
    return listings, validated


def _day_value(value: Any) -> date:
    if type(value) is date:
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise ValueError("expected a datetime.date or ISO date string")


def _stamp_value(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        return datetime.fromisoformat(value)
    raise ValueError("expected a datetime or ISO timestamp string")


def _validate_terms_mappings(
    listings: Any, events: Any
) -> tuple[dict[str, date], dict[tuple[date, str], dict[str, Any]]]:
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
    return dict(listings), {key: dict(action) for key, action in events.items()}


def _admit_manifest_security_roles(
    config: Any,
    providers: Mapping[str, Any],
    zone: ZoneInfo,
    *,
    work_dir: Any = None,
    base_dir: Any = None,
    admission_state: AdmissionState | None = None,
) -> tuple[
    dict[str, date],
    dict[tuple[date, str], dict[str, Any]],
    tuple[date, date] | None,
    set[tuple[date, str]],
    dict[date, datetime],
    list[dict[str, Any]],
]:
    """Admit corporate-action and security-status roles from a pinned DAL manifest bundle."""
    universe_symbols = {item.symbol for item in config.universe}
    end_day = _day_value(config.end)
    cutoff = datetime.combine(end_day, datetime.max.time(), tzinfo=zone)
    sources = {role: tuple(ids) for role, ids in config.dal.sources.items()}
    state = (
        admission_state
        if admission_state is not None
        else AdmissionState(
            config=config,
            providers=providers,
            base_dir=Path(base_dir) if base_dir is not None else Path.cwd(),
            cache_dir=None,
            manifests={},
        )
    )
    context = state.context_for(cutoff=cutoff)
    provenance: list[dict[str, Any]] = []
    if work_dir is not None:
        active_dir = Path(work_dir) / "security-roles"
        active_dir.mkdir(parents=True, exist_ok=True)
        work_context: Any = nullcontext(active_dir)
    else:
        work_context = TemporaryDirectory(prefix="joseph-mini-sec-roles-")
    with work_context as active_work:
        role_work = Path(active_work)
        request = state._request(
            {},
            role_work,
            allow_partial=False,
            required_demands=None,
            context=context,
            capability_contexts=None,
            cache_dir=None,
            expected_records={},
        )
        # Use DAL's authenticated role scopes, including sparse publication days.
        roles = load_bundle_plan(request, default_capability_registry(), sources).roles
        required = securities_manifest_roles()
        if missing := required - roles.keys():
            raise ValueError(f"missing security roles: {sorted(missing)}")

        def scope(role: str) -> frozenset[CoverageCell]:
            return frozenset(
                c
                for c in roles[role].covered
                if c.symbol in universe_symbols and c.day is not None and c.day <= end_day
            )

        status_cells = scope(SECURITY_STATUS)
        action_cells = scope(CORPORATE_ACTION)
        demands: dict[str, frozenset[CoverageCell]] = {}
        if status_cells:
            demands[SECURITY_STATUS] = status_cells
        if action_cells:
            demands[CORPORATE_ACTION] = action_cells
        admitted = (
            state._admit_raw(demands, role_work, cache_dir=None, context=context)
            if demands
            else None
        )
        if admitted is not None:
            for capability in demands:
                role_window = admitted.window(capability)
                provenance.append(
                    state.read_provenance(capability, role_window.provider_id, role_window.result)
                )
        status_rows = (
            list(admitted.capability(SECURITY_STATUS).events(status_cells, cutoff=cutoff))
            if admitted is not None and SECURITY_STATUS in demands
            else []
        )
        action_rows = (
            list(admitted.capability(CORPORATE_ACTION).events(action_cells, cutoff=cutoff))
            if admitted is not None and CORPORATE_ACTION in demands
            else []
        )

    status_days: set[tuple[date, str]] = set()
    clocks: dict[date, datetime] = {}

    def require_visible(day: date, row: Mapping[str, Any]) -> None:
        for value in (row["known_at"], *row.get("field_known_at", {}).values()):
            stamp = _stamp_value(value)
            if stamp.utcoffset() is None or stamp.astimezone(zone).date() > day:
                raise ValueError(f"security evidence unavailable on {day}")
            clocks[day] = max(clocks.get(day, stamp), stamp)

    status_by_symbol: dict[str, dict[date, Mapping[str, Any]]] = {s: {} for s in universe_symbols}
    for row in status_rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("symbol"), str):
            raise TypeError("invalid admitted security-status row")
        symbol = row["symbol"]
        if symbol not in status_by_symbol:
            continue
        day = _day_value(row["day"])
        if day in status_by_symbol[symbol] and status_by_symbol[symbol][day] != row:
            raise ValueError(f"conflicting security-status rows for {symbol} on {day}")
        require_visible(day, row)
        status_days.add((day, symbol))
        status_by_symbol[symbol][day] = row

    listings: dict[str, date] = {}
    events: dict[tuple[date, str], dict[str, Any]] = {}
    all_status_days: set[date] = set()
    for symbol, by_day in status_by_symbol.items():
        if not by_day:
            raise ValueError(f"no admitted security-status evidence for {symbol}")
        listing_dates = {_day_value(row["listing_date"]) for row in by_day.values()}
        if len(listing_dates) != 1:
            raise ValueError(f"conflicting listing_date in security-status for {symbol}")
        listing_date = next(iter(listing_dates))
        listed_days = sorted(day for day, row in by_day.items() if row.get("listed") is True)
        if (
            (not listed_days and listing_date <= end_day)
            or (listed_days and listed_days[0] < listing_date)
            or (listed_days and listing_date in by_day and listed_days[0] != listing_date)
        ):
            raise ValueError(f"listed=True first day differs from listing_date for {symbol}")
        listings[symbol] = listing_date
        for day, row in by_day.items():
            if type(row.get("listed")) is not bool or type(row.get("tradable")) is not bool:
                raise ValueError("security-status listed and tradable must be bool")
            all_status_days.add(day)
            if day >= listing_date:
                events[(day, symbol)] = {"tradable": row["tradable"]}

    for row in action_rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("symbol"), str):
            raise TypeError("invalid admitted corporate-action row")
        symbol = row["symbol"]
        if symbol not in universe_symbols:
            continue
        cash_dividend = row.get("cash_dividend")
        ratio = row.get("conversion_ratio")
        has_dividend = cash_dividend is not None and cash_dividend != 0
        has_split = ratio is not None and ratio != 1
        if not has_dividend and not has_split:
            continue
        if row.get("ex_date") is None:
            raise ValueError("corporate-action dividend/split lacks ex_date evidence")
        ex_day = _day_value(row["ex_date"])
        require_visible(ex_day, row)
        action: dict[str, Any] = {}
        if has_dividend and cash_dividend is not None:
            action["dividend"] = float(cash_dividend)
        if has_split and ratio is not None:
            action["split"] = float(ratio)
        if row.get("round_up") is not None:
            action["round_up"] = row["round_up"]
        if row.get("payment_date") is not None:
            action["payment"] = _day_value(row["payment_date"]).isoformat()
        target = events.get((ex_day, symbol), {})
        merged = dict(target)
        for field_name, value in action.items():
            if field_name in merged and merged[field_name] != value:
                raise ValueError(f"conflicting corporate-action events on {ex_day} for {symbol}")
            merged[field_name] = value
        events[(ex_day, symbol)] = merged

    listings, events = _validate_terms_mappings(listings, events)
    if set(listings) != universe_symbols:
        raise ValueError("incomplete admitted listing scope for manifest security universe")
    window = (min(all_status_days), max(all_status_days)) if all_status_days else None
    return listings, events, window, status_days, clocks, provenance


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


_ReportGap = Callable[[date, str, datetime | None], None]


class RuntimeGaps:
    """Bounded diagnostics for one Batch replay, shared by its strategy instances."""

    def __init__(self) -> None:
        self._seen: set[tuple[str, CoverageCell, datetime | None]] = set()
        self._first = ""

    def recorder(
        self, provider: str, source: str, clock: str, warnings: list[dict[str, Any]]
    ) -> _ReportGap:
        reported: set[tuple[CoverageCell, datetime | None]] = set()

        def missing(day: date, symbol: str, opening: datetime | None) -> None:
            cell = CoverageCell(clock, day, symbol)
            if (cell, opening) in reported:
                return
            reported.add((cell, opening))
            at = opening.isoformat() if opening else day.isoformat()
            granularity = "opening_point" if opening else "daily"
            warnings.append(
                {
                    "code": "runtime_data_gap",
                    "provider": provider,
                    "source": source,
                    "capability": clock,
                    "symbol": symbol,
                    "day": day.isoformat(),
                    "at": at,
                    "granularity": granularity,
                }
            )
            key = (source, cell, opening)
            if key in self._seen:
                return
            self._seen.add(key)
            count = len(self._seen)
            detail = (
                f"provider={provider} source={source} capability={clock} "
                f"symbol={symbol} at={at} granularity={granularity}"
            )
            if count == 1:
                self._first = detail
            if count > 10:
                raise BatchError(f"Runtime data gap #{count}: {detail}. Run limit of 10 exceeded.")
            print(f"WARNING: Runtime data gap {count}/10: {detail}", file=sys.stderr, flush=True)

        return missing

    def close(self) -> None:
        if self._seen:
            print(
                f"Runtime data gap summary: {len(self._seen)} unique missing observations. "
                f"First gap: {self._first}",
                file=sys.stderr,
            )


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
    manifest_mode: bool = False
    status_days: set[tuple[date, str]] = field(default_factory=set)
    evidence_clocks: dict[date, datetime] = field(default_factory=dict)
    provenance: list[dict[str, Any]] = field(default_factory=list)
    opening_sessions: TradingSessions | None = None
    missing: dict[date, set[str]] = field(default_factory=dict)
    report_gap: _ReportGap | None = None

    def plan_source(self, strategy: Any, sessions: Sequence[date], warmup: Sequence[date]) -> None:
        self.sessions, self.warmup = tuple(sessions), tuple(warmup)
        if self.manifest_mode:
            for day in (*warmup, *sessions):
                for symbol in self.symbols:
                    if (day, symbol) not in self.status_days:
                        raise ValueError(f"missing security-status for {symbol} on {day}")
        self.lookback = plan_daily_source(
            strategy,
            self.sessions,
            self.warmup,
            self.listings,
            self.security_events,
            self.window,
            manifest_mode=self.manifest_mode,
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
        self.missing.clear()

        def record(day: date, symbol: str) -> None:
            if self.report_gap is None:
                raise ValueError("missing raw daily observation")
            self.report_gap(day, symbol, None)
            self.missing.setdefault(day, set()).add(symbol)

        calendar = (*self.warmup, *self.sessions)
        raw = normalize_daily_rows(
            events[clock],
            calendar,
            self.symbols,
            self.listings,
            self.security_events,
            self.memory,
            self.auxiliary,
            raw_price_only=self.manifest_mode,
            on_missing=record,
        )
        self.rows = index_daily_rows(
            raw,
            calendar,
            self.symbols,
            self.listings,
            self.memory,
            self.auxiliary,
            ZoneInfo(strategy.timezone),
            missing=self.missing,
        )

        if self.manifest_mode:
            for day in calendar:
                if self.rows.get(day) and self.evidence_clocks[day] > security_day_stamp(self, day):
                    raise ValueError(f"security evidence unavailable at session close on {day}")

    def declared_products(self) -> set[str]:
        return {symbol.rsplit(".", 1)[-1].upper() for symbol in self.symbols}

    def planning_scope(self) -> tuple[tuple[str, ...], tuple[date, ...], tuple[date, ...]]:
        return (), self.sessions, (*self.warmup, *self.sessions)

    def replay_calendar(self) -> tuple[tuple[date, ...], tuple[date, ...]]:
        days = tuple(sorted(set(self.sessions)))
        return days, tuple(sorted({*self.warmup, *days}))


def admit_security_market(
    strategy: Any,
    config: Any,
    providers: Any,
    *,
    base_dir: Any = None,
    work_dir: Any = None,
    admission_state: AdmissionState | None = None,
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
    manifest_mode = getattr(config.dal, "manifest", None) is not None
    if (
        clock not in providers[sources[0]].capabilities
        or not config.universe
        or strategy.primary_instrument not in {item.symbol for item in config.universe}
        or (not manifest_mode and provider.validate_daily_universe(config.model_dump()) is not True)
    ):
        raise ValueError("daily security is outside the provider catalog")
    opening_points = (
        getattr(config.trading_gateway, "effective", {}).get("accepts_opening_points") is True
    )
    if (
        strategy.target_kind != "weights"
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
        or (
            not opening_points
            and not 0 < config.trading_gateway.params.get("participation", 0) <= 1
        )
    ):
        raise ValueError("unsupported daily security execution settings")
    if opening_points and config.trading_sessions is None:
        raise ValueError("opening points require trading_sessions")
    template = None
    if opening_points:
        template = config.trading_sessions.template()
        if any(w.previous_evening or w.end <= w.start for w in template.windows):
            raise ValueError("opening points require same-day trading windows")
    expected = None
    if not manifest_mode and getattr(config.dal, "corporate_actions", None) is not None:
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

    memory_bound = (
        False
        if manifest_mode
        else not resolve_cache_policy(providers[sources[0]], config.dal.providers).effective
    )
    auxiliary = {
        symbol
        for entry in config.strategies
        for columns in (getattr(entry, "auxiliary_signals", None) or {}).values()
        for symbol in columns
    }
    if any(auxiliary.intersection(entry.instruments) for entry in config.strategies):
        raise ValueError("read-only auxiliary instrument cannot be a trading target")
    status_days: set[tuple[date, str]] = set()
    clocks: dict[date, datetime] = {}
    role_provenance: list[dict[str, Any]] = []
    if manifest_mode:
        listings, actions, action_window, status_days, clocks, role_provenance = (
            _admit_manifest_security_roles(
                config,
                providers,
                ZoneInfo(strategy.timezone),
                work_dir=work_dir,
                base_dir=base_dir,
                admission_state=admission_state,
            )
        )
    else:
        terms = ({}, {}) if memory_bound else _daily_terms(provider, config, expected, clock)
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
        manifest_mode=manifest_mode,
        status_days=status_days,
        evidence_clocks=clocks,
        provenance=role_provenance,
        opening_sessions=template,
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
    *,
    manifest_mode: bool = False,
) -> int:
    calendar = (*warmup, *sessions)
    if action_window and calendar:
        start, end = action_window
        if calendar[0] < start or calendar[-1] > end:
            raise ValueError("daily actions must cover warm-up and replay")
    bind = getattr(source, "bind_daily_eligibility", None)
    if callable(bind):
        from joseph_mini.decision_host import ComposedDecision

        # The built-in host uses the dated grid privately for eligibility. Never
        # hand future status evidence to an arbitrary strategy callback.
        if manifest_mode and type(source) is not ComposedDecision:
            bind({}, frozenset())
        else:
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
    raw_price_only: bool = False,
    on_missing: Callable[[date, str], None] | None = None,
) -> Any:
    """Keep memory rows authoritative; legacy terms can supply suspensions and actions."""
    terms = security_events
    raw = {}
    for row in rows:
        key = (_day_value(row["day"]), row["symbol"])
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
            if raw_price_only and row is not None and row.get("adj_close") is not None:
                raise ValueError("pre-adjusted daily close is refused in manifest mode")
            last = prior.get(symbol)
            if action.get("tradable", True) is False:
                if row is not None or last is None:
                    raise ValueError("invalid suspension")
                stamp = (
                    _stamp_value(last["timestamp"])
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
                if on_missing is None:
                    raise ValueError("missing raw daily observation")
                if action.get("tradable", True) is not True:
                    raise ValueError("invalid security event")
                on_missing(day, symbol)
                if action.keys() - {"tradable"}:
                    raise BatchError(
                        f"Cannot verify corporate action without a bar for {symbol} on {day}"
                    )
                continue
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
    *,
    missing: Mapping[date, set[str]] | None = None,
) -> dict[date, dict[str, dict[str, Any]]]:
    indexed: dict[date, dict[str, dict[str, Any]]] = {}
    for row in normalized:
        day = _day_value(row["day"])
        symbol = row["symbol"]
        stamp = _stamp_value(row["timestamp"])
        known = _stamp_value(row["known_at"])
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
    for day in missing or ():
        if not indexed.get(day):
            raise BatchError(f"Cannot establish a session clock without observations on {day}")
    if set(indexed) != set(calendar):
        raise ValueError("missing daily session or instrument")
    for d, rows in indexed.items():
        required = {s for s in symbols if d >= listings.get(s, date.min)}
        if missing and d in missing:
            required -= missing[d]
        if set(rows) != required:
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
    stamps = {_stamp_value(row["timestamp"]) for row in rows[day].values()}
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
) -> tuple[frozenset[date], date | None]:
    """Identify scheduled reviews and the initial warmup review."""
    if security is None:
        return frozenset(), None
    reviews = daily_review_days(strategy, days, security.warmup, calendar)
    return frozenset(reviews), next((day for day in reviews if day < days[0]), None)


def security_day_stamp(security: SecurityMarket, day: date) -> datetime:
    stamps = {_stamp_value(row["timestamp"]) for row in security.rows[day].values()}
    if len(stamps) != 1:
        raise BatchError("daily instrument closes must align")
    return next(iter(stamps))


def plan_security_day(
    day: date,
    rows: Iterable[Mapping[str, Any]],
    weights: Sequence[tuple[str, float]] | None,
    positions: Sequence[Position],
    *,
    zone: ZoneInfo,
    lot_size: int,
    auxiliary: Iterable[str] = (),
) -> ReplayDay:
    """Convert admitted, normalized security rows into one funded engine day.

    Suspended rows must already carry their admitted valuation mark; this
    function never manufactures a price or sizes against an unknown budget.
    """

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
        stamp = aware_clock(row.get("timestamp"))
        known = aware_clock(row.get("known_at"))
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
            row_day(row) != day
            or stamp is None
            or known is None
            or known > stamp
            or stamp.astimezone(zone).date() != day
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
        local = local_time(stamp, zone)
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
        or any(type(w) not in (int, float) or not isfinite(w) or w < 0 for w in targets.values())
        or sum(targets.values()) > 1
    ):
        raise WeightStrategyError("invalid funded target")
    held = {p.symbol for p in positions if p.quantity}
    required = held | {s for s, weight in pairs if weight > 0}
    missing = sorted(required - bars.keys())
    if missing:
        raise WeightStrategyError(f"missing security price for {missing[0]} on {day}")
    suspended = tuple(sorted(s for s in required if not tradable[s])) if weights is not None else ()
    members = [(s, weight) for s, weight in pairs if weight > 0]
    named = {s for s, _ in members}
    recorded = (
        tuple(members + [(s, 0.0) for s in bars if s not in named]) if weights is not None else ()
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


def plan_security_engine_day(
    security: SecurityMarket,
    day: date,
    review: date | None,
    strategy: Any,
    calendar: tuple[date, ...],
    positions: tuple[Position, ...],
    zone: ZoneInfo,
    *,
    finalize: bool,
    transfer: float,
    next_close: bool = False,
    pending: frozenset[str] = frozenset(),
) -> tuple[EngineDay, list[dict[str, Any]]]:
    """Plan one funded daily-security session without touching the engine."""
    if security.missing:
        if missing := security.missing.get(day):
            held = {p.symbol for p in positions if p.quantity}
            obligations = [
                f"{symbol} ({reason})"
                for reason, symbols in (("held position", held), ("pending order", pending))
                for symbol in sorted(missing.intersection(symbols))
            ]
            if obligations:
                raise BatchError(f"Missing settlement price on {day}: {', '.join(obligations)}")
        if review is not None:
            # An incomplete decision window cannot safely produce even an exit signal.
            end = calendar.index(review)
            if any(
                d in security.missing for d in calendar[max(0, end - security.lookback) : end + 1]
            ):
                review = None
    targets, trace = (
        publish_daily(
            strategy,
            review,
            calendar,
            security.rows,
            security.lookback,
            security.memory,
            security.auxiliary,
        )
        if review is not None
        else (None, {})
    )
    plan = plan_security_day(
        day,
        security.rows[day].values(),
        tuple(targets.items()) if targets is not None else None,
        positions,
        zone=zone,
        lot_size=security.lot_size,
        auxiliary=security.auxiliary,
    )
    opening_bars = None
    if security.opening_sessions is not None:
        template = security.opening_sessions
        start = min(window.start for window in template.windows if not window.previous_evening)
        opened = datetime.combine(day, start, tzinfo=ZoneInfo(template.timezone))
        opened = local_time(opened, zone)
        if opened.date() != day:
            raise ValueError("opening point must be on the trading day in strategy timezone")
        if opened >= local_time(security_day_stamp(security, day), zone):
            raise ValueError("opening point must precede daily close")
        points = {}
        for group in plan.bars:
            for symbol, bar in group.items():
                row = security.rows[day][symbol]
                if not row.get("tradable", True):
                    if row.get("split", 1) != 1:
                        raise ValueError(
                            "opening-point execution cannot handle a split during suspension"
                        )
                    continue
                if any(row.get(key) is None for key in ("open", "high", "low", "close")):
                    # Partial or inconsistent OHLC already failed in plan_security_day.
                    # A close-only observation can settle, but cannot execute at the open.
                    if security.report_gap is None:
                        raise ValueError(f"opening point requires raw OHLC for {symbol} on {day}")
                    security.report_gap(day, symbol, opened)
                    continue
                points[symbol] = OpeningPoint(
                    **bar.model_dump(
                        exclude={"timestamp", "open_time", "open", "high", "low", "close", "volume"}
                    ),
                    timestamp=opened,
                    open_time=opened,
                    open=bar.open,
                    high=bar.open,
                    low=bar.open,
                    close=bar.open,
                    volume=0,
                )
        opening_bars = [points]
    records: list[dict[str, Any]] = []
    if review is not None and targets is not None:
        records = daily_decision_records(
            day,
            review,
            local_time(security_day_stamp(security, review), zone),
            plan.recorded_targets,
            trace,
            plan.suspended,
        )
    return (
        EngineDay(
            trading_date=day,
            plan=plan,
            finalize=finalize,
            next_open=False,
            next_close=next_close,
            funded=True,
            decision_bars_to_feed=False,
            contract_bars=opening_bars,
            portfolio_transfer=transfer,
            sizer=WholeLots(),
        ),
        records,
    )


class DailySecurity:
    """Retired direct daily-security input, identified for early rejection."""

    decision_timing = "next_close"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


def admit_security_strategy(
    strategy: Any,
    config: Any,
    providers: Any,
    *,
    base_dir: Any = None,
    work_dir: Any = None,
    admission_state: AdmissionState | None = None,
) -> SecurityMarket | None:
    if isinstance(strategy, DailySecurity) and strategy.decision_timing == "next_close":
        from joseph_mini.batch_providers import BatchError

        raise BatchError("unsupported timing next_close for direct DailySecurity")
    return admit_security_market(
        strategy,
        config,
        providers,
        base_dir=base_dir,
        work_dir=work_dir,
        admission_state=admission_state,
    )
