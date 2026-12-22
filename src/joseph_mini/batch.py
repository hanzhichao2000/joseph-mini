"""Plan and replay configured strategies through the settled-day engine."""

import json
import logging
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import ExitStack, closing
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta
from functools import partial
from heapq import merge
from importlib import import_module
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType, ModuleType
from typing import Any, Protocol, cast, runtime_checkable
from zoneinfo import ZoneInfo

import joseph_exec
import joseph_trading_gw
from joseph_dal import (
    RETIRED_CAPABILITY_IDS,
    CoverageCell,
    discover_batch_providers,
    resolve_cache_root,
    validate_capability_id,
)
from joseph_dal.exceptions import DalHostError
from joseph_dal.preflight import GapError, PreflightResult
from joseph_dal.schemas import default_registry
from joseph_dal.streaming import ScopedRevision, Stream, open_stream
from joseph_dal.verify import AdmittedRevision

from joseph_mini.as_of import (
    AsOfView,
    _instant,
    _MissingDecideError,
    _ParsedRow,
    _trading_day,
    _WeightDecisionDeclaration,
    _WeightDeclarationError,
)
from joseph_mini.as_of import (
    validate_decision_rows as _validate_decision_rows,
)
from joseph_mini.batch_admission import (
    AdmissionState,
    resolve_authority_context,
)
from joseph_mini.batch_admission import (
    prepare_pinned_admissions as _prepare_pinned_admissions,
)
from joseph_mini.batch_admission import (
    prepare_window_admissions as _prepare_window_admissions,
)
from joseph_mini.batch_admission import (
    scope_rows as _scope_rows,  # noqa: F401
)
from joseph_mini.batch_admission import (
    selector_manifest_scope as _selector_manifest_scope,
)
from joseph_mini.batch_config import (
    AccountConfig,
    BatchConfig,
    ConfigError,
    bind_universe_symbols,
    open_configured_execution,
    universe_filter_plugins,
    validate_execution_config,
)
from joseph_mini.batch_pin import _provenance
from joseph_mini.batch_progress import Progress, ReplayProgress, report
from joseph_mini.batch_providers import BatchError as BatchError  # noqa: PLC0414
from joseph_mini.batch_providers import (
    coalesce_scoped_revisions as _coalesce_scoped_revisions,  # noqa: F401
)
from joseph_mini.batch_providers import has_uncached_source, offline_settings
from joseph_mini.batch_results import (
    BatchInstanceResult,
    PublishedBatch,
    build_results,
    reserve_output,
    write_results,
)
from joseph_mini.batch_universe import (
    execution_cost_cells as _execution_cost_cells,
)
from joseph_mini.batch_universe import (
    fixed_catalog_products as _fixed_catalog_products,
)
from joseph_mini.batch_universe import (
    framework_cells as _framework_cells,
)
from joseph_mini.batch_universe import (
    has_selector_evidence as _has_selector_evidence,
)
from joseph_mini.batch_universe import (
    instruments as _instruments,
)
from joseph_mini.batch_universe import (
    is_selector as _is_selector,
)
from joseph_mini.batch_universe import (
    weight_products as _weight_products,
)
from joseph_mini.capabilities import (
    CONTRACT_OBSERVATION,
    EXECUTION_COSTS,
    FUTURE_CONTRACT_AUTHORITY,
    FUTURE_CONTRACT_CATALOG,
    TRADING_CALENDAR,
    future_bar_minute_cell,
)
from joseph_mini.daily_futures import (
    _is_daily_clock_stream,
    _stamped_events,
)
from joseph_mini.daily_securities import (
    DailySecurity,
    _run_direct_days,
    adapt_daily,
    admit_daily,
    cash_admission_inputs,
    cash_demand_cells,
    cash_load_rows,
    cash_plan_source,
    daily_at_close,
    daily_replay_calendar,
    daily_result_fields,
    replay_cash_days,
)
from joseph_mini.decision_host import build_decision_hosts, decision_registries, registered_factory
from joseph_mini.futures_host import (
    FuturesHost,
    _read_selection_evidence,
    _record_selection_evidence,
    bind_futures,
)
from joseph_mini.oms import discover_order_owners
from joseph_mini.portfolio import (
    EpisodeSizing,
    SessionCapital,
    SessionFunding,
    episode_resize_callback,
)
from joseph_mini.runtime import RuntimeContext, bootstrap_context
from joseph_mini.trading.day_engine import CostInputs, DayResult, TargetCallback, TradingDayEngine
from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.models import Bar, Position
from joseph_mini.trading.sizing import PositionSizer
from joseph_mini.weights import (
    CONTRACT_BARS,
    CONTRACT_DAY,
    DailySnapshot,
    WeightDecision,
    WeightReplay,
    WeightStrategyError,
    _ordered_weight_days,
)

CALENDAR = TRADING_CALENDAR


def _enter_replay_verification(
    replay_scope: ExitStack, revisions: Iterable[AdmittedRevision]
) -> None:
    from joseph_dal import verify as dal_verify

    verify_replay = getattr(dal_verify, "replay_verification", None)
    if verify_replay is not None:
        replay_scope.enter_context(verify_replay(revisions))


@dataclass(frozen=True)
class ReplayDay:
    opportunities: Sequence[tuple[str, float, set[str], Mapping[str, Bar]]]
    settlement_price: Mapping[str, float]
    margin_rates: Mapping[str, float]
    multiplier: Mapping[str, float]
    settlement_timestamp: datetime
    bars: Sequence[Mapping[str, Bar]] = ()
    economic_updates: Mapping[datetime, Mapping[str, float]] = field(default_factory=dict)
    fill_margin_rates: Mapping[str, float] = field(default_factory=dict)
    decision_times: Sequence[datetime] = ()
    post_settlement_margin_rates: Mapping[str, float] = field(default_factory=dict)


@runtime_checkable
class TargetBuilder(Protocol):
    """A strategy that turns a decision's weights into targets through the host's context."""

    def build_targets(
        self, as_of: datetime, weights: Sequence[tuple[str, float]], context: Any
    ) -> Sequence[Any]: ...


@runtime_checkable
class Strategy(Protocol):
    """Common batch strategy inputs, for direct quantities or clock-driven weights.

    Direct-quantity strategies may define `bind_account(share)`, called after replay manifest
    loading and before session planning or provider admission. Weight strategies are never bound.
    Neither the account nor the commission schedule is handed to a strategy.
    """

    session_admission: bool
    decision_timing: str

    def demands(self, start: date, end: date) -> Iterable[CoverageCell]: ...


@dataclass(frozen=True)
class _DecisionSettings:
    timing: str
    callback: TargetCallback | None


class Engine(Protocol):
    """The direct batch scheduler's day-atomic replay contract."""

    def replay_batch_day(
        self,
        *,
        trading_date: date,
        opportunities: Sequence[tuple[str, float, set[str], Mapping[str, Bar]]],
        contract_bars: Sequence[Mapping[str, Bar]],
        settlement_price: Mapping[str, float],
        margin_rates: Mapping[str, float],
        settlement_timestamp: datetime,
        finalize: bool,
        next_open: bool,
        on_opportunity: TargetCallback | None,
        sizer: PositionSizer | None = None,
        lot_size: int | None = None,
    ) -> DayResult: ...


class _DirectStrategy(Strategy, Protocol):
    def prepare(
        self, start: date, end: date, events: Mapping[str, Sequence[Any]]
    ) -> Mapping[date, Callable[[tuple[Position, ...]], ReplayDay]]: ...


class _WeightStrategy(Strategy, TargetBuilder, Protocol):
    products: tuple[str, ...]
    timezone: str

    def decide(self, as_of: datetime, view: AsOfView) -> Sequence[tuple[str, float]]: ...


@dataclass
class _PlannedStrategy:
    klass: str
    strategy: Strategy
    declaration: _WeightDecisionDeclaration | None
    strategy_cells: dict[str, set[CoverageCell]]
    demands: dict[str, set[CoverageCell]]
    planning: list[dict[str, Any]]
    uses_selector: bool
    execution: joseph_exec.Execution | None
    settings: _DecisionSettings
    expiry_schedule: dict[date, tuple[bool, datetime | None]]
    daily_clock: bool = False
    cash: dict[str, Any] | None = None


@dataclass
class _WeightInputs:
    admitted: Mapping[str, PreflightResult]
    strategy_cells: Mapping[str, set[CoverageCell]]
    cells: Mapping[str, set[CoverageCell]]
    contract_day: Sequence[Mapping[str, Any]]
    windows: Mapping[str, Any] = field(default_factory=dict)
    provenance: list[dict[str, Any]] = field(default_factory=list)
    selector_evidence: dict[datetime, Any] = field(default_factory=dict)
    daily_clock: bool = False
    cash: dict[str, Any] | None = None


def _merged_events(
    capability: str, result: PreflightResult, cells: set[CoverageCell] | None = None
) -> Generator[tuple[datetime, Any], None, None]:
    if result.manifest.get("mode") == "memory":
        # Rows stay in this process; the source's ordered events replace revision streams.
        yield from cast(Any, result).events()
        return
    with ExitStack() as stack:
        streams = []
        for revision in sorted(result.revisions, key=lambda item: item.revision.record.revision_id):
            if cells is not None:
                scope = revision.scope & cells
                if not scope:
                    continue
                revision = ScopedRevision(revision.revision, scope, revision.provider)
            stream: Stream[AdmittedRevision, Any] = open_stream((revision,), capability)
            streams.append(
                _stamped_events(stack.enter_context(closing(stream)), revision.scope, capability)
            )
        # The stable merge uses revision ID order to break ties, like the former stable sort.
        yield from merge(*streams, key=lambda item: item[0])


def _window_provenance(
    capability: str, provider: str, result: PreflightResult, window: Any
) -> dict[str, Any]:
    method = getattr(window, "provenance_for_result", None)
    if callable(method):
        return cast(dict[str, Any], method(provider, result))
    return _provenance(capability, provider, result)


def _weight_events(
    inputs: _WeightInputs, capability: str, cells: set[CoverageCell], *, optional: bool = False
) -> Generator[tuple[datetime, Any], None, None]:
    """Resolve each actual session demand against its window before reading it."""
    window = inputs.windows.get(capability)
    if window is None:
        yield from _merged_events(capability, inputs.admitted[capability], cells)
        return
    groups: dict[tuple[date | None, str | None], set[CoverageCell]] = {}
    for cell in cells:
        groups.setdefault((cell.day, cell.symbol if optional else None), set()).add(cell)
    streams = []
    with ExitStack() as stack:
        for key in sorted(groups, key=str):
            requested = groups[key]
            if not requested <= window.cells:
                raise BatchError(f"invalid scoped demand for {capability}")
            try:
                provider, result = window.select(requested)
            except BatchError:
                if optional:
                    continue
                raise
            inputs.provenance.append(_window_provenance(capability, provider, result, window))
            streams.append(stack.enter_context(closing(_merged_events(capability, result))))
        yield from merge(*streams, key=lambda item: item[0])


def _payloads(
    events: Generator[tuple[datetime, Any], None, None],
) -> Generator[Any, None, None]:
    with closing(events):
        for _, event in events:
            yield event


def _decode(
    capability: str, provider: str, result: PreflightResult
) -> tuple[Generator[Any, None, None], dict[str, Any]]:
    """Return provenance and a lazy stream; consumers must close the stream."""
    return _payloads(_merged_events(capability, result)), _provenance(capability, provider, result)


def _replay(
    config: BatchConfig,
    strategy: _DirectStrategy,
    events: Mapping[str, Sequence[Any]],
    initial_capital: float,
    cost_inputs: CostInputs,
    settings: _DecisionSettings,
    account: AccountConfig,
    progress: ReplayProgress | None = None,
) -> tuple[tuple[date, DayResult], ...]:
    start, end = _window(config)
    plans = strategy.prepare(start, end, events)
    days = sorted(plans)
    if not days or days[0] < start or days[-1] > end:
        raise BatchError("strategy must prepare replay days within the configured interval")
    multiplier: dict[str, float] = {}
    margin_rates: dict[str, float] = {}
    feed = GatewayFeed()
    engine = TradingDayEngine(
        initial_capital=initial_capital,
        multiplier=multiplier,
        margin_rate=margin_rates,
        cost_inputs=cost_inputs,
        session_admission=strategy.session_admission,
        order_owner=config.order_owner,
        integer_lots=not account.fractional_diagnostic,
        leverage_limit=account.leverage_limit,
        gateway=joseph_trading_gw.open_session(
            config.gateway,
            feed=feed,
            cost_inputs=cost_inputs,
            **config.trading_gateway.params,
        ),
        feed=feed,
        route=False,
    )
    return _run_direct_days(
        engine, strategy, days, plans, multiplier, margin_rates, settings, progress
    )


def _load_plugins(
    names: Sequence[str], *, composed: bool = False
) -> tuple[list[ModuleType], dict[str, type[Any]]]:
    from joseph_mini.plugin_registration import load_plugins

    return load_plugins(names, composed=composed, importer=import_module, error_type=BatchError)


def batch_sources(
    config: BatchConfig, modules: list[ModuleType], offline: dict[str, Any] | None
) -> tuple[dict[str, Any], bool]:
    dal = config.dal
    ids = {name for priority in dal.sources.values() for name in priority}
    try:
        providers = discover_batch_providers(
            modules,
            offline_config=offline,
            provider_ids=ids,
            schemas=default_registry(),
            provider_settings=dal.providers,
        )
        if ids - providers.keys():
            raise BatchError("source priority references an unregistered provider")
    except DalHostError as exc:
        raise BatchError(str(exc)) from None
    return providers, has_uncached_source(config, providers)


def runtime_context(config: BatchConfig) -> RuntimeContext:
    """Register the selected providers' offline declarations in one runtime context."""
    modules, _ = _load_plugins(config.plugins, composed=config.decision_path is not None)
    declarations, reservations = offline_settings(config, modules)
    return bootstrap_context(declarations=declarations, reservations=reservations)


def _record_date(value: Any) -> date:
    return value if type(value) is date else date.fromisoformat(str(value)[:10])


def _window(config: BatchConfig) -> tuple[date, date]:
    if config.start is None or config.end is None:
        raise BatchError("start and end dates are required")
    return config.start, config.end


def _reject_retired_capability(capability: Any) -> None:
    if not isinstance(capability, str):
        return
    if capability in RETIRED_CAPABILITY_IDS:
        raise BatchError(f"retired capability {capability} is unsupported")
    try:
        validate_capability_id(capability)
    except ValueError as exc:
        if "retired capability" in str(exc):
            raise BatchError(str(exc)) from None


def _read_provenance(
    capability: str, provider: str, result: PreflightResult, cache: Any
) -> dict[str, Any]:
    if hasattr(cache, "read_provenance"):
        return cast(dict[str, Any], cast(Any, cache).read_provenance(capability, provider, result))
    return _provenance(capability, provider, result)


def _prepare_pinned_calendar(
    config: BatchConfig,
    validated: Sequence[tuple[str, Strategy, _WeightDecisionDeclaration | None, _DecisionSettings]],
    providers: Mapping[str, Any],
    admission_cache: AdmissionState,
    *,
    work_dir: Path,
    base_dir: Path,
) -> None:
    """Admit the pinned calendar once, for the widest planning range a strategy requests."""
    planning = [
        strategy
        for _, strategy, _, _ in validated
        if getattr(strategy, "planning", "none") == "calendar"
    ]
    if not planning:
        return
    start, end = _window(config)
    first = start
    last = end
    for strategy in planning:
        last = max(last, _calendar_end(config, strategy, end))
        if count := _warmup_sessions(strategy):
            first = min(first, start - timedelta(days=max(21, 3 * count)))
    admission_cache.pinned_one(
        CALENDAR,
        _calendar_cells(first, last),
        (),
        work_dir / CALENDAR,
    )


class _CombinedExecutionCostInputs:
    def __init__(self, inputs: tuple[Any, ...]) -> None:
        self._inputs = inputs

    @property
    def receipt(self) -> Any:
        return self._inputs[0].receipt

    def cost(self, symbol: str, trading_day: date, at: datetime) -> Any:
        records = []
        for inputs in self._inputs:
            try:
                records.append(inputs.cost(symbol, trading_day, at))
            except ValueError:
                continue
        if not records:
            raise ValueError("missing or unavailable execution costs")
        latest = max(record.known_at for record in records)
        matches = {record for record in records if record.known_at == latest}
        if len(matches) != 1:
            raise ValueError("conflicting execution costs")
        return matches.pop()


class _ZonedCostInputs:
    def __init__(self, inputs: CostInputs, timezone: str):
        self._inputs: Any = inputs
        self._zone = ZoneInfo(timezone)

    @property
    def receipt(self) -> Any:
        return self._inputs.receipt

    def cost(self, symbol: str, trading_day: date, at: datetime) -> Any:
        if at.utcoffset() is None:
            at = at.replace(tzinfo=self._zone)
        record = self._inputs.cost(symbol, trading_day, at)
        # The gateway compares a naive venue clock in the time zone of known_at.
        # Preserve the instant while expressing it in the strategy's market zone.
        return replace(record, known_at=record.known_at.astimezone(self._zone))


def _execution_cost_inputs(
    config: BatchConfig,
    strategy: Strategy,
    start: date,
    end: date,
    providers: Mapping[str, Any],
    admission_cache: AdmissionState,
    *,
    work_dir: Path,
    cache_dir: Path | None,
    manifests: Mapping[str, Mapping[str, Any]],
    base_dir: Path,
    provenance: list[dict[str, Any]],
    cash: bool = False,
) -> CostInputs:
    from joseph_dal.execution_costs import ExecutionCostInputs

    if cash and not config.dal.sources.get(EXECUTION_COSTS):
        from joseph_mini.daily_securities import DailyCommission

        return DailyCommission(float(config.trading_gateway.params["commission_bp"]))
    provider, admitted = admission_cache.admit_cached(
        EXECUTION_COSTS,
        _execution_cost_cells(strategy, start, end),
        work_dir=work_dir / EXECUTION_COSTS,
        cache_dir=cache_dir,
    )
    provenance.append(_provenance(EXECUTION_COSTS, provider, admitted))
    inputs = tuple(
        ExecutionCostInputs(scoped.revision)
        for scoped in admitted.revisions
        if scoped.revision.record.capability_id == EXECUTION_COSTS
    )
    if not inputs:
        raise BatchError("missing admitted execution costs")
    combined = inputs[0] if len(inputs) == 1 else _CombinedExecutionCostInputs(inputs)
    return _ZonedCostInputs(combined, getattr(strategy, "timezone", "Asia/Shanghai"))


def _calendar_end(config: BatchConfig, strategy: Strategy, end: date) -> date:
    if not config.filters or not getattr(strategy, "primary_instrument", None):
        return end
    if not any(map(_is_selector, _instruments(strategy))):
        return end
    limits = [
        options["min_sessions_before_expiry"]
        for options in config.filters.filters.values()
        if "min_sessions_before_expiry" in options
    ]
    # Like warm-up planning, allow for weekends and exchange holidays.
    return end + timedelta(days=max(21, 3 * (max(limits) + 1))) if limits else end


def _expiry_calendar(
    day: date, cutoff: datetime, limit: int, schedule: Mapping[date, tuple[bool, datetime | None]]
) -> tuple[date, ...]:
    # A future closure is just as informative as a scheduled trading day.
    # Never skip an unknown civil day to reach a later published session.
    sessions: list[date] = []
    current = day
    while len(sessions) < limit + 2 and current in schedule:
        trading, known_at = schedule[current]
        if known_at is None or known_at > cutoff:
            raise BatchError(f"trading calendar unavailable at decision for {current}")
        if trading:
            sessions.append(current)
        current += timedelta(days=1)
    return tuple(sessions)


def _calendar_days(
    events: Iterable[Any], schedule: dict[date, tuple[bool, datetime | None]] | None = None
) -> set[date]:
    days = set()
    for row in events:
        if schedule is not None:
            day = _record_date(row.get("trade_date", row.get("day")))
            if day in schedule or type(row.get("is_trading")) is not bool:
                raise BatchError(f"ambiguous trading calendar for {day}")
            known_at = _instant(row.get("known_at"))
            if "availability" in row:
                field_time = _instant(row["availability"].get("is_trading"))
                known_at = max(known_at, field_time) if known_at and field_time else None
            schedule[day] = (row["is_trading"], known_at)
        if not row.get("is_trading", True):
            continue
        days.add(_record_date(row.get("trade_date", row.get("day"))))
    return days


def _warmup_sessions(strategy: Strategy) -> int:
    count = getattr(strategy, "warmup_sessions", None)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise BatchError("invalid warm-up session count")
    return count


def _calendar_cells(first: date, end: date) -> set[CoverageCell]:
    return {
        CoverageCell(CALENDAR, first + timedelta(days=offset), None)
        for offset in range((end - first).days + 1)
    }


def _plan(
    config: BatchConfig,
    strategy: Strategy,
    providers: Mapping[str, Any],
    *,
    work_dir: Path,
    cache: Path | None,
    manifests: Mapping[str, Mapping[str, Any]],
    revisions: tuple[Path, ...],
    admission_cache: AdmissionState,
    expiry_schedule: dict[date, tuple[bool, datetime | None]],
    cash: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Derive sessions and warm-up from the admitted calendar before data demands exist."""
    count = _warmup_sessions(strategy)
    start, end = _window(config)
    first = start - timedelta(days=max(21, 3 * count)) if count else start
    last = _calendar_end(config, strategy, end)
    cells = _calendar_cells(first, last)

    def admit_calendar(requested: set[CoverageCell]) -> tuple[str, PreflightResult]:
        window = admission_cache.pinned.get(CALENDAR)
        if window is not None:
            return admission_cache.scope_pinned(CALENDAR, requested)
        return admission_cache.admit_single(
            CALENDAR,
            requested,
            work_dir=work_dir,
            cache_dir=cache,
        )

    missing_prefix = None
    try:
        provider, result = admit_calendar(cells)
    except BatchError as error:
        gap = error.__cause__
        # Trim estimated calendar edges only. Never admit a gap inside the interval.
        if not isinstance(gap, GapError) or not gap.gaps:
            raise
        suffix = cells - gap.gaps
        suffix_days = sorted(cell.day for cell in suffix if cell.day is not None)
        if (
            not suffix_days
            or suffix_days[0] > start
            or suffix_days[-1] < end
            or ((suffix_days[-1] - suffix_days[0]).days + 1 != len(suffix_days))
        ):
            raise
        missing_prefix = error
        provider, result = admit_calendar(suffix)
    events, source = _decode(CALENDAR, provider, result)
    with closing(events):
        days = _calendar_days(events, expiry_schedule if last > end else None)
    sessions = sorted(day for day in days if start <= day <= end)
    if not sessions:
        raise BatchError(f"calendar has no sessions between {start} and {end}")
    select = getattr(strategy, "warmup_days", None)
    if callable(select):
        # A month-end host names the sessions its first review reads; the count above
        # only sized the admission.
        try:
            warmup = list(select(days, start))
        except ValueError as exc:
            raise BatchError(str(exc)) from exc
    else:
        warmup = sorted(day for day in days if day < start)[-count:] if count else []
        if len(warmup) < count:
            if missing_prefix is not None:
                raise missing_prefix
            earliest = min(days).isoformat() if days else "none"
            raise BatchError(
                f"calendar supplies {len(warmup)} of {count} warm-up sessions before {start} "
                f"(earliest admitted calendar date {earliest})"
            )
    plan = getattr(strategy, "plan", None)
    if cash is not None:
        cash_plan_source(strategy, cash, sessions, warmup)
    elif callable(plan):
        plan(sessions, warmup)
    else:
        unplanned: Any = strategy
        unplanned.sessions = sessions
        unplanned.warmup_dates = warmup
    return [source]


def run_batch(
    config: BatchConfig,
    *,
    base_dir: Path,
    output: Path | None = None,
    date_source: str = "config",
    runtime: RuntimeContext | None = None,
    progress: Progress | None = None,
) -> PublishedBatch | None:
    """Return uncached results in process or publish a cached batch to the required output."""
    report(progress, "validation")
    modules, registrations = _load_plugins(
        config.plugins, composed=config.decision_path is not None
    )
    composed = decision_registries(modules) if config.decision_path else None
    hosts: dict[str, Any] = {}
    try:
        config, hosts = bind_futures(config, modules, registrations)
        if composed is not None:
            hosts = build_decision_hosts(config, composed)
    except ConfigError as exc:
        raise BatchError(str(exc)) from None
    except Exception as exc:
        raise BatchError("invalid composed decision roles") from exc
    owners = discover_order_owners()
    try:
        routes = config.validate_routes()
        validate_execution_config(config, owners=owners)
        config.trading_gateway.validate_pricing()
    except ConfigError as exc:
        raise BatchError(str(exc)) from None
    start, end = _window(config)
    accounts = {routes[account.id]: account for account in config.accounts}
    bindings = [routes[entry.account] for entry in config.strategies]
    counts = Counter(bindings)
    shares = [accounts[a].initial_capital / counts[a] for a in bindings]
    logging.getLogger(__name__).info("Using gateway %s", config.gateway)
    for entry in config.strategies:
        logging.getLogger(__name__).info(
            "Bound strategy %s to portfolio %s and account %s",
            entry.id,
            entry.portfolio,
            entry.account,
        )
    attach = None
    if composed is None and (
        config.factors or any("factor" in entry.params for entry in config.strategies)
    ):
        from joseph_mini.batch_signals import prepare_signals

        attach = prepare_signals(config, base_dir)
    universe_plugins: dict[str, Any] = {}
    plugin_names = universe_filter_plugins(config)
    if plugin_names is not None:
        try:
            from joseph_dal.universe_filter import activate_filters

            universe_plugins = activate_filters(plugin_names)
        except Exception as exc:
            raise BatchError("cannot activate Universe plugins") from exc
    providers, memory = batch_sources(
        config, modules, dict(runtime.values) if runtime is not None else None
    )
    if memory and output is not None:
        raise BatchError("uncached providers cannot publish to an output directory")
    if not memory and output is None:
        raise BatchError("output directory is required")
    pinned = bool(
        (config.dal.revisions.keys() - {FUTURE_CONTRACT_AUTHORITY}) or config.dal.replay_manifests
    )
    override = base_dir / config.dal.cache_dir if config.dal.cache_dir is not None else None
    cache = None if pinned or memory else resolve_cache_root(override)
    if (
        output is not None
        and cache is not None
        and (cache.is_relative_to(output.resolve()) or output.resolve().is_relative_to(cache))
    ):
        raise BatchError("cache and output directories must be disjoint")

    cash_admissions: dict[int, dict[str, Any]] = {}
    validated: list[tuple[str, Strategy, _WeightDecisionDeclaration | None, _DecisionSettings]] = []
    for entry in config.strategies:
        factory = registered_factory(registrations, entry.klass) if not hosts else None
        if not hosts and factory is None:
            raise BatchError("unregistered strategy class")
        try:
            strategy = factory(**entry.params) if factory is not None else hosts[entry.id]
            if not hosts:
                bind_universe_symbols(strategy, config)
            if attach is not None:
                attach(strategy, entry)
            if hasattr(strategy, "initial_capital") or hasattr(strategy, "commission_config"):
                raise TypeError("strategy must not declare capital or commission")
            _reject_retired_capability(getattr(strategy, "clock", None))
            if isinstance(strategy, DailySecurity) and strategy.decision_timing == "next_close":
                raise BatchError("unsupported timing next_close for direct DailySecurity")
            strategy = adapt_daily(strategy, config, providers)
            admission = admit_daily(strategy, config, providers, base_dir=base_dir)
            if admission is not None:
                cash_admissions[id(strategy)] = cash_admission_inputs(strategy, admission)
            weights = getattr(strategy, "target_kind", None) == "weights"
            intraday = hasattr(strategy, "on_opportunity")
            callback = getattr(strategy, "on_opportunity", None)
            timing = getattr(strategy, "decision_timing", "next_open")
            if intraday:
                if weights:
                    raise BatchError("on_opportunity requires a direct-quantity strategy")
                try:
                    if not callable(callback):
                        raise TypeError("missing callback")
                    signature(callback).bind(object())
                except (TypeError, ValueError) as exc:
                    raise BatchError("on_opportunity must take a decision context") from exc
            allowed: tuple[str, ...] = (
                ("same_close", "next_open") if weights or intraday else ("same_close",)
            )
            if weights and timing == "next_close":
                allowed += ("next_close",)
            if (not intraday and not isinstance(strategy, Strategy)) or timing not in allowed:
                raise TypeError("invalid precomputed target strategy")
            if not isinstance(strategy.session_admission, bool) or not callable(strategy.demands):
                raise TypeError("invalid strategy inputs")
            if not weights and not callable(getattr(strategy, "prepare", None)):
                raise TypeError("invalid strategy preparation")
        except BatchError:
            raise
        except Exception as exc:
            raise BatchError(f"invalid strategy or parameters for {entry.klass}") from exc
        declaration = None
        if weights:
            try:
                declaration = _WeightDecisionDeclaration.from_strategy(strategy)
            except (_WeightDeclarationError, _MissingDecideError) as exc:
                raise BatchError(str(exc)) from exc
            except Exception as exc:
                raise BatchError(f"invalid strategy or parameters for {entry.klass}") from exc
        validated.append((entry.klass, strategy, declaration, _DecisionSettings(timing, callback)))

    if any(declaration is None for _, _, declaration, _ in validated) and config.execution_params:
        raise BatchError("direct-quantity strategies do not yet support execution_params")

    batch_features = getattr(owners[config.order_owner], "batch_features", ())
    if (
        batch_features
        and "direct-quantity" not in batch_features
        and any(declaration is None for _, _, declaration, _ in validated)
    ):
        raise BatchError(
            f"order owner {config.order_owner!r} requires direct-quantity batch support"
        )

    timings = list(
        dict.fromkeys(
            settings.timing
            for _, strategy, declaration, settings in validated
            if declaration is not None
        )
    )
    probe_execution: Any = None
    if timings:
        algo_factory = joseph_exec.discover_execution_algos().get(config.execution)
        if (
            getattr(algo_factory, "features", None) is None
            or getattr(algo_factory, "capabilities", None) is None
        ):
            try:
                probe_execution = open_configured_execution(config)
            except ConfigError as exc:
                raise BatchError(str(exc)) from None
        for timing in timings:
            try:
                validate_execution_config(
                    config,
                    decision_timing=timing,
                    owners=owners,
                    execution=probe_execution,
                )
            except ConfigError as exc:
                raise BatchError(str(exc)) from None
        declared_execution: Any = probe_execution if probe_execution is not None else algo_factory
        if "split" in declared_execution.features and declared_execution.capabilities:
            raise BatchError(
                f"batch replay does not supply later-clock views for splitting "
                f"algorithm {getattr(declared_execution, 'algo_id', config.execution)!r}"
            )

    # No shared order book yet. Physical simulation can only partition known,
    # disjoint product sets. Direct strategies have no verified product universe.
    for physical_id, account in accounts.items():
        if account.kind != "physical" or counts[physical_id] < 2:
            continue
        occupied: set[str] = set()
        for bound, (_, strategy, declaration, _) in zip(bindings, validated, strict=True):
            if bound != physical_id:
                continue
            if declaration is None:
                raise BatchError("shared physical simulation requires disjoint declared products")
            declared_products = {
                product.rsplit(".", 1)[-1].upper() for product in _weight_products(strategy, config)
            }
            if occupied.intersection(declared_products):
                raise BatchError("overlapping products in a simulated physical account")
            occupied.update(declared_products)

    manifests: dict[str, Mapping[str, Any]] = {}
    for capability, path in config.dal.replay_manifests.items():
        try:
            manifest = json.loads((base_dir / path).read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise TypeError("expected manifest object")
            manifests[capability] = manifest
        except (OSError, TypeError, ValueError) as exc:
            raise BatchError(f"invalid DAL replay manifest for {capability}") from exc
    if output is not None and output.exists() and (output.is_symlink() or any(output.iterdir())):
        raise BatchError("output directory must be new or empty")

    for share, (_, strategy, declaration, _) in zip(shares, validated, strict=True):
        if declaration is None:
            bind = getattr(strategy, "bind_account", None)
            if bind is not None:
                bind(share)

    instances: list[_PlannedStrategy] = []
    admission_cache = AdmissionState(
        config=config,
        providers=providers,
        base_dir=base_dir,
        cache_dir=cache,
        manifests=manifests,
    )
    authority = resolve_authority_context(
        config, providers, base_dir, cache if cache is not None else resolve_cache_root()
    )
    admission_cache.authority = authority
    report(progress, "planning")
    with TemporaryDirectory(prefix="joseph-batch-") as temp, ExitStack() as replay_scope:
        pinned_work = Path(temp) / "pinned"
        if config.dal.revisions.get(CALENDAR):
            _prepare_pinned_calendar(
                config,
                validated,
                providers,
                admission_cache,
                work_dir=pinned_work,
                base_dir=base_dir,
            )
        for klass, strategy, declaration, settings in validated:
            planning: list[dict[str, Any]] = []
            expiry_schedule: dict[date, tuple[bool, datetime | None]] = {}
            if getattr(strategy, "planning", "none") == "calendar":
                try:
                    planning = _plan(
                        config,
                        strategy,
                        providers,
                        work_dir=Path(temp) / f"plan-{len(instances)}",
                        cache=cache,
                        manifests=manifests,
                        revisions=tuple(
                            base_dir / p for p in config.dal.revisions.get(CALENDAR, ())
                        ),
                        admission_cache=admission_cache,
                        expiry_schedule=expiry_schedule,
                        cash=cash_admissions.get(id(strategy)),
                    )
                except BatchError:
                    raise
                except Exception as exc:
                    raise BatchError(f"calendar planning failed for {klass}") from exc
            try:
                demands: dict[str, set[CoverageCell]] = {}
                cash = cash_admissions.get(id(strategy))
                cells = (
                    cash_demand_cells(strategy, cash, start, end)
                    if cash is not None
                    else strategy.demands(start, end)
                )
                for cell in cells:
                    if not isinstance(cell, CoverageCell) or cell.day is None:
                        raise ValueError("expected dated coverage cells")
                    demands.setdefault(cell.capability_id, set()).add(cell)
                for capability in sorted(demands):
                    _reject_retired_capability(capability)
                strategy_cells = {capability: set(cells) for capability, cells in demands.items()}
                uses_selector = (
                    declaration is not None
                    and cash is None
                    and (
                        any(map(_is_selector, _instruments(strategy)))
                        or bool(_fixed_catalog_products(strategy))
                    )
                )
                if (
                    uses_selector
                    and CONTRACT_DAY in strategy_cells
                    and FUTURE_CONTRACT_CATALOG in strategy_cells
                ):
                    selectors = tuple(filter(_is_selector, _instruments(strategy)))
                    if selectors and not _has_selector_evidence(strategy):
                        raise BatchError(f"missing selection evidence for selector {selectors[0]}")
                execution = None
                daily_clock = False
                if declaration is not None:
                    declaration.require_clock_demand(strategy_cells.keys())
                    if probe_execution is not None:
                        execution, probe_execution = probe_execution, None
                    else:
                        try:
                            execution = open_configured_execution(config)
                        except ConfigError as exc:
                            raise BatchError(str(exc)) from None
                    try:
                        validate_execution_config(
                            config,
                            decision_timing=settings.timing,
                            owners=owners,
                            execution=execution,
                        )
                    except ConfigError as exc:
                        raise BatchError(str(exc)) from None
                    try:
                        joseph_exec.check_capabilities(execution, strategy_cells.keys())
                    except joseph_exec.ExecutionError:

                        def safe(value: str) -> str:
                            return value if re.fullmatch(r"[A-Za-z0-9_.-]+", value) else "<invalid>"

                        missing = sorted(set(execution.capabilities) - strategy_cells.keys())
                        raise BatchError(
                            f"algorithm {safe(execution.algo_id)} has unadmitted capabilities "
                            f"{', '.join(map(safe, missing))} for strategy {safe(klass)}"
                        ) from None
                    products = _weight_products(strategy, config) if cash is None else ()
                    sessions = tuple(getattr(strategy, "sessions", ()))
                    history = (*getattr(strategy, "warmup_dates", ()), *sessions)
                    if settings.timing == "next_open":
                        _, clock_admission = admission_cache.admit_cached(
                            declaration.clock,
                            strategy_cells[declaration.clock],
                            work_dir=Path(temp) / "clock" / str(len(instances)),
                            cache_dir=cache,
                        )
                        daily_clock = _is_daily_clock_stream(clock_admission, declaration.clock)
                    if cash is None and (daily_clock or settings.timing == "next_close"):
                        from joseph_mini.daily_futures import plan_execution_inputs

                        plan_execution_inputs(
                            config, strategy, products, sessions, uses_selector, demands
                        )
                    for product in products:
                        for cell in _framework_cells(
                            history,
                            ()
                            if uses_selector or daily_clock or settings.timing == "next_close"
                            else sessions,
                            product,
                        ):
                            demands.setdefault(cell.capability_id, set()).add(cell)
            except _WeightDeclarationError as exc:
                raise BatchError(str(exc)) from exc
            except BatchError:
                raise
            except Exception as exc:
                raise BatchError(f"invalid strategy or parameters for {klass}") from exc
            if not demands or demands.keys() - config.dal.sources.keys():
                raise BatchError(f"configure sources for each demand of {klass}")
            instances.append(
                _PlannedStrategy(
                    klass,
                    strategy,
                    declaration,
                    strategy_cells,
                    demands,
                    planning,
                    uses_selector,
                    execution,
                    settings,
                    expiry_schedule,
                    daily_clock,
                    cash,
                )
            )

        weight_sessions: dict[str | None, tuple[date, ...]] = {}
        for account_id, instance in zip(bindings, instances, strict=True):
            if instance.declaration is not None:
                sessions = tuple(
                    sorted(
                        set(
                            instance.cash["sessions"]
                            if instance.cash
                            else getattr(instance.strategy, "sessions", ())
                        )
                    )
                )
                if weight_sessions.setdefault(account_id, sessions) != sessions:
                    raise BatchError(
                        "weight strategies sharing an account require the same trading sessions"
                    )

        report(progress, "admission", 0, len(instances))
        if authority is not None:
            _enter_replay_verification(replay_scope, [authority.revision])
        if config.dal.revisions.keys() - {FUTURE_CONTRACT_AUTHORITY}:
            _prepare_pinned_admissions(
                admission_cache,
                instances,
                universe_plugins,
                work_dir=pinned_work,
            )
            _enter_replay_verification(
                replay_scope,
                (
                    scoped.revision
                    for window in admission_cache.pinned.values()
                    for scoped in window.result.revisions
                ),
            )
        authority_provenance = authority.provenance() if authority else None
        if not pinned and FUTURE_CONTRACT_AUTHORITY in config.dal.sources:
            assert cache is not None
            _prepare_window_admissions(
                admission_cache,
                instances,
                universe_plugins,
                work_dir=Path(temp) / "window",
            )

        if output is not None:
            try:
                reserve_output(output)
            except (FileExistsError, ValueError) as exc:
                raise BatchError("output directory must be new or empty") from exc
        published: list[BatchInstanceResult] = []
        pending_weights: list[tuple[int, Any, Any]] = []
        # Each instance is budgeted within its own account.
        prepared = []
        for index, instance in enumerate(instances, start=1):
            strategy = instance.strategy
            declaration = instance.declaration
            instance_id = config.strategies[index - 1].id
            events: dict[str, Sequence[Any]] = {}
            admitted_inputs: dict[str, PreflightResult] = {}
            provenance = list(instance.planning)
            if authority_provenance is not None:
                provenance.append(authority_provenance)
            for demand_index, (capability, cells) in enumerate(sorted(instance.demands.items())):
                if declaration is not None and capability in admission_cache.windows:
                    continue
                provider, admitted = admission_cache.admit_cached(
                    capability,
                    cells,
                    work_dir=Path(temp) / "replay" / instance_id / str(demand_index),
                    cache_dir=cache,
                    allow_manifest_subset=instance.uses_selector,
                )
                if (
                    instance.cash is not None
                    and declaration is not None
                    and capability == declaration.clock
                ):
                    source = _provenance(capability, provider, admitted)
                    with closing(stream := _merged_events(capability, admitted)):
                        events[capability] = [
                            daily_at_close(arrival, row) for arrival, row in stream
                        ]
                elif declaration is None:
                    decoded, source = _decode(capability, provider, admitted)
                    with closing(decoded):
                        events[capability] = list(decoded)
                else:
                    source = _read_provenance(capability, provider, admitted, admission_cache)
                    admitted_inputs[capability] = admitted
                provenance.append(source)
            cost_inputs = _execution_cost_inputs(
                config,
                strategy,
                start,
                end,
                providers,
                admission_cache,
                work_dir=Path(temp) / "replay" / instance_id / "cost-inputs",
                cache_dir=cache,
                manifests=manifests,
                base_dir=base_dir,
                provenance=provenance,
                cash=instance.cash is not None,
            )
            report(progress, "admission", index, len(instances))
            prepared.append(
                (instance_id, instance, events, admitted_inputs, provenance, cost_inputs)
            )

        if admission_cache.window_mode:
            _enter_replay_verification(
                replay_scope,
                (
                    scoped.revision
                    for window in admission_cache.windows.values()
                    for candidate in window.candidates
                    for scoped in candidate.result.revisions
                ),
            )

        # Only active allocation can redistribute idle cash, and only among the
        # weight strategies bound to that account. Direct quantities keep fixed budgets.
        policies = {p.id: p.klass for p in config.portfolios}
        active = {
            i
            for i, entry in enumerate(config.strategies)
            if policies[entry.portfolio] == "ActiveEqualNotional"
            and instances[i].declaration is not None
        }
        pools = {
            i: (bindings[i] if i in active else i)
            for i, instance in enumerate(instances)
            if instance.declaration is not None
        }
        pool_sizes = Counter(pools.values())
        funding = {key: SessionFunding(shares[i] * pool_sizes[key]) for i, key in pools.items()}
        replay = ReplayProgress(
            progress,
            (
                len(i.cash["sessions"] if i.cash else getattr(i.strategy, "sessions", ()))
                for i in instances
            ),
        )
        for instance_id, instance, events, admitted_inputs, provenance, cost_inputs in prepared:
            index = len(published)
            share = shares[index]
            account = accounts[bindings[index]]
            klass, strategy = instance.klass, instance.strategy
            declaration = instance.declaration
            extra: dict[str, Any] = {}
            days: tuple[tuple[date, DayResult], ...]
            try:
                if declaration is not None:
                    weight_inputs = _WeightInputs(
                        admitted_inputs,
                        instance.strategy_cells,
                        instance.demands,
                        events.get(CONTRACT_DAY, ()),
                        admission_cache.windows,
                        provenance,
                        daily_clock=instance.daily_clock,
                        cash=instance.cash,
                    )
                    if instance.cash is not None:
                        cash_load_rows(strategy, instance.cash, events, declaration.clock)
                    if CONTRACT_DAY in instance.demands:
                        stream = (
                            _weight_events(
                                weight_inputs,
                                CONTRACT_DAY,
                                instance.demands[CONTRACT_DAY],
                                optional=True,
                            )
                            if CONTRACT_DAY in admission_cache.windows
                            else _weight_events(
                                weight_inputs,
                                CONTRACT_DAY,
                                instance.demands[CONTRACT_DAY],
                            )
                        )
                        with closing(stream):
                            weight_inputs.contract_day = [row for _, row in stream]
                    assert instance.execution is not None
                    worker = _replay_weights(
                        config,
                        cast(_WeightStrategy, strategy),
                        declaration,
                        weight_inputs,
                        share,
                        cost_inputs,
                        provenance,
                        instance_id,
                        universe_plugins,
                        providers,
                        Path(temp) / "replay" / instance_id / "universe",
                        cache,
                        manifests,
                        base_dir,
                        admission_cache,
                        funding[pools[index]].capital,
                        account=account,
                        decision_timing=instance.settings.timing,
                        execution=instance.execution,
                        uses_selector=instance.uses_selector,
                        expiry_schedule=instance.expiry_schedule,
                    )
                    pending_weights.append((len(published), worker, strategy))
                    days = ()
                else:
                    days = _replay(
                        config,
                        cast(_DirectStrategy, strategy),
                        events,
                        share,
                        cost_inputs,
                        instance.settings,
                        account,
                        replay,
                    )
            except BatchError:
                raise
            except Exception as exc:
                raise BatchError(f"replay failed for {instance_id}") from exc
            published.append(
                BatchInstanceResult(
                    instance_id,
                    klass,
                    days,
                    provenance,
                    instance.settings.timing,
                    planning=instance.planning,
                    **daily_result_fields(strategy, instance.cash),
                    decisions=list(strategy.decisions) if hasattr(strategy, "decisions") else [],
                    split_trace=instance.execution is not None
                    and "split" in instance.execution.features,
                    **extra,
                )
            )
        scheduled: dict[int, date] = {}

        def advance(index: int, worker: Any, strategy: Any, allocation: Any = None) -> None:
            try:
                day = worker.send(allocation)
            except StopIteration as completed:
                scheduled.pop(index, None)
                days, replay = completed.value
                declaration = instances[index].declaration
                assert declaration is not None
                published[index] = replace(
                    published[index],
                    days=days,
                    logical_orders=tuple(
                        {
                            item.logical_order_id: item
                            for _, result in days
                            for item in result.logical_orders
                        }.values()
                    ),
                    remainders=tuple(item for _, result in days for item in result.remainders),
                    physical_logical_ids={
                        key: value
                        for _, result in days
                        for key, value in result.physical_logical_ids.items()
                    },
                    universe=replay.universe,
                    allocation_context=replay.context,
                    universe_gaps=replay.gaps,
                    input_bounds={
                        "bounded": True,
                        "clock": declaration.clock,
                        "lookback_sessions": declaration.lookback_sessions,
                    },
                    decisions=replay.cash_decisions
                    if instances[index].cash
                    else list(strategy.decisions)
                    if hasattr(strategy, "decisions")
                    else [],
                )
            except BatchError:
                raise
            except Exception as exc:
                raise BatchError(f"replay failed for {config.strategies[index].id}") from exc
            else:
                scheduled[index] = day

        workers = {index: (worker, strategy) for index, worker, strategy in pending_weights}
        try:
            for index, (worker, strategy) in workers.items():
                advance(index, worker, strategy)
            while scheduled:
                day = min(scheduled.values())
                cutoffs = {}
                for index, scheduled_day in scheduled.items():
                    if scheduled_day == day:
                        worker, _ = workers[index]
                        try:
                            cutoffs[index] = next(worker)
                        except BatchError:
                            raise
                        except Exception as exc:
                            raise BatchError(
                                f"replay failed for {config.strategies[index].id}"
                            ) from exc
                states = {}
                for index in cutoffs:
                    worker, _ = workers[index]
                    try:
                        cutoff = min(
                            (
                                stamp
                                for other, stamp in cutoffs.items()
                                if bindings[other] == bindings[index] and stamp is not None
                            ),
                            default=None,
                        )
                        states[index] = worker.send(cutoff)
                    except BatchError:
                        raise
                    except Exception as exc:
                        raise BatchError(
                            f"replay failed for {config.strategies[index].id}"
                        ) from exc
                grouped: dict[str | int, dict[int, SessionCapital]] = {}
                for index, state in states.items():
                    grouped.setdefault(pools[index], {})[index] = (
                        state if index in active else replace(state, eligible=True)
                    )
                for key, pool in grouped.items():
                    count, changes = funding[key].allocate(pool)
                    for index in pool:
                        worker, strategy = workers[index]
                        advance(index, worker, strategy, (count, changes.get(index, 0.0)))
                        replay.advance()
        finally:
            for worker, _ in workers.values():
                worker.close()
    report(progress, "publication")
    runtime_config = runtime.redacted_config() if runtime is not None else None
    if output is None:
        return build_results(
            start,
            end,
            published,
            date_source=date_source,
            configuration=config,
            base_dir=base_dir,
            runtime_config=runtime_config,
            contract_authority=authority_provenance,
        )
    write_results(
        output,
        start,
        end,
        published,
        date_source=date_source,
        configuration=config,
        base_dir=base_dir,
        runtime_config=runtime_config,
        contract_authority=authority_provenance,
    )
    return None


def _window_days(day: date, calendar: tuple[date, ...], lookback: int) -> tuple[date, ...]:
    index = bisect_left(calendar, day)
    return calendar[max(0, index - lookback) : index + 1]


def _cells_on(cells: set[CoverageCell], days: tuple[date, ...]) -> set[CoverageCell]:
    sessions = frozenset(days)
    return {cell for cell in cells if cell.day in sessions}


class _ParsedWindow:
    def __init__(
        self, events: Mapping[str, Sequence[tuple[datetime, Any]]], window: tuple[date, ...]
    ) -> None:
        self._rows: dict[str, list[_ParsedRow]] = {}
        self._arrivals: dict[str, list[datetime]] = {}
        self._frozen: dict[int, tuple[tuple[object, ...], Mapping[str, object]]] = {}
        self._last_cutoff: datetime | None = None
        self._dated: frozenset[str] | None = None
        self._visible: dict[str, dict[int, Mapping[str, object]]] = {}
        self._changes: dict[str, list[tuple[datetime, int]]] = {}
        for capability, rows in events.items():
            by_day: dict[date, list[tuple[datetime, int, _ParsedRow]]] = {}
            for ordinal, (arrival, row) in enumerate(rows):
                if not isinstance(row, Mapping):
                    raise BatchError(f"capability {capability!r} requires named observation rows")
                _validate_decision_rows(capability, (row,))
                day = _trading_day(row.get("day"), capability)
                availability = row.get("availability")
                clocks = (
                    tuple((key, _instant(value)) for key, value in availability.items())
                    if isinstance(availability, Mapping)
                    else ()
                )
                parsed = _ParsedRow(
                    day,
                    _instant(row.get("timestamp")),
                    _instant(row.get("known_at")),
                    clocks,
                    arrival,
                    ordinal,
                    row,
                )
                by_day.setdefault(day, []).append((arrival, ordinal, parsed))
            merged = list(merge(*(by_day.get(session, ()) for session in window)))
            self._rows[capability] = [row for _, _, row in merged]
            self._arrivals[capability] = [arrival for arrival, _, _ in merged]
            self._changes[capability] = sorted(
                (clock, index)
                for index, record in enumerate(self._rows[capability])
                for clock in (
                    record.arrival,
                    record.timestamp,
                    record.known_at,
                    *(c for _, c in record.availability),
                )
                if clock is not None
            )

    def parsed_at(self, stamp: datetime) -> dict[str, tuple[_ParsedRow, ...]]:
        return {
            capability: tuple(rows[: bisect_right(self._arrivals[capability], stamp)])
            for capability, rows in self._rows.items()
        }

    def view_at(
        self, stamp: datetime, *, dated_capabilities: set[str], verified_clock: str | None = None
    ) -> AsOfView:
        from joseph_mini import as_of

        cutoff = _instant(stamp)
        if cutoff is None:
            raise ValueError("as_of must be timezone-aware")
        dated = frozenset(dated_capabilities)
        rebuild = self._last_cutoff is None or cutoff <= self._last_cutoff or dated != self._dated
        if rebuild:
            self._frozen.clear()
            self._visible = {cap: {} for cap in self._rows}
        for cap, records in self._rows.items():
            indices: Iterable[int]
            if rebuild:
                indices = range(bisect_right(self._arrivals[cap], cutoff))
            else:
                assert self._last_cutoff is not None
                changes = self._changes[cap]
                start = bisect_right(changes, (self._last_cutoff, len(records)))
                end = bisect_right(changes, (cutoff, len(records)))
                indices = {
                    index for _, index in changes[start:end] if records[index].arrival <= cutoff
                }
            for index in indices:
                row = as_of._visible_parsed(records[index], cutoff, cap in dated, self._frozen)
                if row is None:
                    self._visible[cap].pop(index, None)
                else:
                    if "subject" in records[index].row and "subject" not in row:
                        raise ValueError("required subject is not published")
                    self._visible[cap][index] = row
        self._last_cutoff = cutoff
        self._dated = dated
        result = object.__new__(AsOfView)
        object.__setattr__(result, "as_of", stamp)
        object.__setattr__(result, "verified_clock", verified_clock)
        object.__setattr__(result, "_ordered_clock", None)
        object.__setattr__(
            result,
            "_rows",
            MappingProxyType(
                {
                    cap: tuple(rows[index] for index in sorted(rows))
                    for cap, rows in sorted(self._visible.items())
                }
            ),
        )
        object.__setattr__(
            result,
            "_timestamps",
            MappingProxyType(
                {
                    cap: tuple(self._rows[cap][index].timestamp for index in sorted(rows))
                    for cap, rows in sorted(self._visible.items())
                }
            ),
        )
        return result

    def rows_at(self, stamp: datetime) -> dict[str, tuple[Mapping[str, object], ...]]:
        return {
            cap: tuple(record.row for record in rows) for cap, rows in self.parsed_at(stamp).items()
        }


def _decision_view(view: AsOfView) -> AsOfView:
    from joseph_mini.as_of import decision_view, validate_decision_rows

    return decision_view(view, validate_decision_rows)


def _call_weight_decision(strategy: _WeightStrategy, stamp: datetime, view: Any) -> WeightDecision:
    try:
        composite = getattr(strategy, "decide_composite", None)
        if callable(composite):
            return WeightDecision(stamp, (), tuple(composite(stamp, view)))
        return WeightDecision(stamp, tuple(strategy.decide(stamp, view)))
    except Exception as exc:
        from joseph_mini.futures_host import SelectorEvidenceError

        if isinstance(exc, SelectorEvidenceError):
            raise BatchError(str(exc)) from exc
        raise BatchError("weight strategy decision failed") from exc


def _weight_decisions(
    strategy: _WeightStrategy,
    declaration: _WeightDecisionDeclaration,
    inputs: _WeightInputs,
    day: date,
    calendar: tuple[date, ...],
    stamp: datetime,
    cache: dict[date, _ParsedWindow],
    verified_clock: str | None = None,
    views: dict[datetime, AsOfView] | None = None,
    selection_history: list[Any] | None = None,
) -> WeightDecision:
    window = _window_days(day, calendar, declaration.lookback_sessions)
    if day not in cache:
        cache.clear()
        events: dict[str, list[tuple[datetime, Any]]] = {}
        for capability, cells in inputs.strategy_cells.items():
            selected = _cells_on(cells, window)
            with closing(stream := _weight_events(inputs, capability, selected)):
                events[capability] = list(stream)
            for _, row in events[capability]:
                if "availability" in row and "subject" in row:
                    row_day = _trading_day(row.get("day"), capability)
                    if not any(
                        cell.day == row_day and cell.symbol == row["subject"] for cell in selected
                    ):
                        raise ValueError("subject does not match an admitted cell")
        cache[day] = _ParsedWindow(events, window)
    view = _decision_view(
        cache[day].view_at(stamp, dated_capabilities={CONTRACT_DAY}, verified_clock=verified_clock)
    )
    if selection_history is not None:
        object.__setattr__(view, "_selection_history", tuple(selection_history))
    recorded = len(getattr(strategy, "decisions", ()))
    decision = _call_weight_decision(strategy, stamp, view)
    evidence_hook = getattr(strategy, "selection_evidence", None)
    if callable(evidence_hook):
        inputs.selector_evidence[stamp] = _read_selection_evidence(strategy, stamp, view)
        _record_selection_evidence(strategy, recorded, inputs.selector_evidence[stamp])
    if views is not None:
        if stamp in views:
            raise BatchError(f"duplicate decision view at {stamp}")
        views[stamp] = view
    return decision


def _replay_weights(
    config: BatchConfig,
    strategy: _WeightStrategy,
    declaration: _WeightDecisionDeclaration,
    inputs: _WeightInputs,
    share: float,
    cost_inputs: CostInputs,
    provenance: list[dict[str, Any]],
    instance_id: str,
    universe_plugins: dict[str, Any],
    providers: Mapping[str, Any],
    work_dir: Path,
    cache: Path | None,
    manifests: Mapping[str, Mapping[str, Any]],
    base_dir: Path,
    admission_cache: AdmissionState,
    weight_capital: float,
    *,
    account: AccountConfig,
    decision_timing: str,
    execution: joseph_exec.Execution,
    uses_selector: bool,
    expiry_schedule: Mapping[date, tuple[bool, datetime | None]],
) -> Generator[
    date | datetime | SessionCapital | None,
    datetime | tuple[int, float] | None,
    tuple[tuple[tuple[date, DayResult], ...], WeightReplay],
]:
    """Replay a weight strategy: targets become engine days resolved as of each decision time."""
    start, end = _window(config)
    days, calendar = daily_replay_calendar(strategy, inputs.cash)
    if not days or days[0] < start or days[-1] > end:
        raise BatchError(
            "a weight strategy needs planned replay days within the configured interval"
        )
    daily_open = inputs.daily_clock and decision_timing == "next_open"
    daily_close = decision_timing == "next_close"
    selection_hooks = uses_selector and _has_selector_evidence(strategy)
    if (daily_open or daily_close) and account.fractional_diagnostic:
        raise BatchError(f"daily {decision_timing} requires whole lots")
    policy = EpisodeSizing(weight_capital)
    policy.share(1)
    identity = ",".join(
        str(revision.get("revision_id"))
        for entry in provenance
        if entry.get("capability") == CONTRACT_DAY
        for revision in entry.get("revisions", ())
    )
    replay = WeightReplay(
        inputs.cash["symbols"] if inputs.cash else strategy.products,
        strategy.timezone,
        policy,
        share,
        identity,
        strategy,
        instance=instance_id,
        settlement_cutoffs=config.settlement_cutoffs,
        session_close=config.session_close,
    )
    replay.load({CONTRACT_DAY: inputs.contract_day}, calendar)
    multiplier: dict[str, float] = {}
    margin_rates: dict[str, float] = {}
    feed = GatewayFeed()
    engine = TradingDayEngine(
        initial_capital=0.0,
        multiplier=multiplier,
        margin_rate=margin_rates,
        cost_inputs=cost_inputs,
        session_admission=strategy.session_admission,
        order_owner=config.order_owner,
        integer_lots=not account.fractional_diagnostic,
        leverage_limit=account.leverage_limit,
        gateway=joseph_trading_gw.open_session(
            config.gateway,
            feed=feed,
            cost_inputs=cost_inputs,
            **config.trading_gateway.params,
            **({"bar_class": "daily"} if daily_close else {}),
        ),
        feed=feed,
        execution=execution,
    )
    results: list[tuple[date, DayResult]] = []
    positions: tuple[Position, ...] = ()
    current_snapshots: dict[date, tuple[DailySnapshot, ...]] = {}

    if inputs.cash is not None:
        return cast(
            tuple[tuple[tuple[date, DayResult], ...], WeightReplay],
            (
                yield from replay_cash_days(
                    strategy, inputs.cash, days, calendar, replay, engine, multiplier, margin_rates
                )
            ),
        )

    def before_day(day: date, cutoff: datetime) -> DailySnapshot:
        instruments = _instruments(strategy)
        index = calendar.index(day)
        if index == 0:
            raise BatchError("a weight strategy requires a previous trading session")
        previous_day = calendar[index - 1]

        def fixed_catalogs() -> list[tuple[Any, Any]]:
            from joseph_dal.universe_filter import require_filter

            gathered: dict[Any, Any] = {}
            for dynamic in filter(_is_selector, instruments):
                filter_plugin = require_filter(universe_plugins, dynamic)
                name = next(
                    key for key, value in universe_plugins.items() if value is filter_plugin
                )
                options = config.filters.filters.get(name, {}) if config.filters else {}
                demand = filter_plugin.expand([dynamic], [previous_day], options)
                provider, admitted = admission_cache.admit_cached(
                    FUTURE_CONTRACT_CATALOG,
                    demand.items,
                    work_dir=work_dir / day.isoformat() / "catalog",
                    cache_dir=cache,
                    allow_manifest_subset=True,
                )
                provenance.append(
                    _read_provenance(FUTURE_CONTRACT_CATALOG, provider, admitted, admission_cache)
                )
                for cell in demand.items:
                    if cell in gathered:
                        continue
                    gathered[cell] = (
                        _selector_manifest_scope(
                            FUTURE_CONTRACT_CATALOG, provider, admitted, {cell}
                        )
                        if FUTURE_CONTRACT_CATALOG in manifests
                        else admitted
                    )
            for product in _fixed_catalog_products(strategy):
                cell = CoverageCell(FUTURE_CONTRACT_CATALOG, previous_day, product)
                if cell in gathered:
                    continue
                provider, admitted = admission_cache.admit_cached(
                    FUTURE_CONTRACT_CATALOG,
                    {cell},
                    work_dir=work_dir / day.isoformat() / "catalog",
                    cache_dir=cache,
                    allow_manifest_subset=True,
                )
                provenance.append(
                    _read_provenance(FUTURE_CONTRACT_CATALOG, provider, admitted, admission_cache)
                )
                gathered[cell] = (
                    _selector_manifest_scope(FUTURE_CONTRACT_CATALOG, provider, admitted, {cell})
                    if FUTURE_CONTRACT_CATALOG in manifests
                    else admitted
                )
            return list(gathered.items())

        catalogs: dict[str, Any] = {}

        def resolve_one(selector: str) -> DailySnapshot:
            plugin = None
            admitted_inputs: dict[str, Any] = {}
            options: dict[str, Any] = {}
            if _is_selector(selector):
                from joseph_dal.universe_filter import require_filter

                try:
                    plugin = require_filter(universe_plugins, selector)
                except ValueError as exc:
                    raise BatchError(
                        f"invalid or unregistered Universe selector {selector!r} for {instance_id}"
                    ) from exc
                try:
                    name = next(key for key, value in universe_plugins.items() if value is plugin)
                    options = config.filters.filters.get(name, {}) if config.filters else {}
                    catalog_demand = plugin.expand([selector], [previous_day], options)
                    capability = FUTURE_CONTRACT_CATALOG
                    provider, catalog = admission_cache.admit_cached(
                        capability,
                        catalog_demand.items,
                        work_dir=work_dir / day.isoformat() / "catalog",
                        cache_dir=cache,
                        allow_manifest_subset=True,
                    )
                    provenance.append(
                        _read_provenance(capability, provider, catalog, admission_cache)
                    )
                    visible_catalog = (
                        _selector_manifest_scope(
                            capability, provider, catalog, catalog_demand.items
                        )
                        if capability in manifests
                        else catalog
                    )
                    catalogs[selector] = (visible_catalog, catalog_demand.items)
                    admitted_inputs["catalog"] = visible_catalog
                    admitted_inputs["calendar"] = (
                        _expiry_calendar(
                            day, cutoff, options["min_sessions_before_expiry"], expiry_schedule
                        )
                        if "min_sessions_before_expiry" in options
                        else calendar
                    )
                    demand = plugin.observation_demand(
                        day, previous_day, visible_catalog, cutoff, selector
                    )
                    if demand.items:
                        capability = CONTRACT_OBSERVATION
                        provider, observations = admission_cache.admit_cached(
                            capability,
                            demand.items,
                            work_dir=work_dir / day.isoformat() / "observations",
                            cache_dir=cache,
                            allow_manifest_subset=True,
                        )
                        provenance.append(
                            _read_provenance(capability, provider, observations, admission_cache)
                        )
                        admitted_inputs["observations"] = (
                            _selector_manifest_scope(
                                capability, provider, observations, demand.items
                            )
                            if capability in manifests
                            else observations
                        )
                except BatchError:
                    raise
                except Exception as exc:
                    raise BatchError(
                        f"Universe catalog or observation admission failed for "
                        f"{instance_id} on {day} ({selector})"
                    ) from exc
            if not _is_selector(selector) and callable(getattr(strategy, "decide_composite", None)):
                try:
                    admitted_inputs["fixed_catalogs"] = fixed_catalogs()
                except Exception as exc:
                    raise BatchError(
                        f"fixed composite {FUTURE_CONTRACT_CATALOG} admission failed"
                    ) from exc
            try:
                return replay.prepare_snapshot(
                    day, previous_day, cutoff, selector, plugin, admitted_inputs, options
                )
            except WeightStrategyError as exc:
                raise BatchError(str(exc)) from exc

        previous_snapshots = replay._daily_snapshots.copy()
        previous_selector_snapshots = replay._selector_snapshots.copy()
        provenance_checkpoint = len(provenance)
        try:
            resolved = tuple(resolve_one(selector) for selector in instruments)
            if isinstance(strategy, FuturesHost) and strategy.has_listing_budget:
                resolved_primary = cast(DailySnapshot, strategy.bind_members(resolved, catalogs))
                replay._daily_snapshots[day] = resolved_primary
            elif len(instruments) > 1 and any(item.contract is None for item in resolved):
                raise BatchError("missing composite instrument resolution")
            else:
                resolved_primary = resolved[0]
        except Exception:
            replay._daily_snapshots.clear()
            replay._daily_snapshots.update(previous_snapshots)
            replay._selector_snapshots.clear()
            replay._selector_snapshots.update(previous_selector_snapshots)
            del provenance[provenance_checkpoint:]
            raise
        current_snapshots[day] = resolved
        return resolved_primary

    def execution_bars(
        day: date, contracts: set[str], stamped: list[tuple[datetime, Any]], *, market_loaded: bool
    ) -> None:
        products = set(strategy.products)
        if CONTRACT_BARS in inputs.windows and contracts:
            products = {
                str(row["product"])
                for row in inputs.contract_day
                if row.get("symbol") in contracts and row.get("product") in strategy.products
            }
            known = {
                str(row["symbol"])
                for row in inputs.contract_day
                if row.get("symbol") in contracts and row.get("product") in products
            }
            if known != contracts:
                raise BatchError(
                    f"missing {CONTRACT_DAY} for {', '.join(sorted(contracts - known))} on {day}"
                )
        cells = {future_bar_minute_cell(CONTRACT_BARS, day, product) for product in products}
        missing_cells = cells - inputs.cells.get(CONTRACT_BARS, set())
        if missing_cells and not market_loaded:
            if CONTRACT_BARS in inputs.windows and not contracts:
                with closing(
                    stream := _weight_events(inputs, CONTRACT_BARS, missing_cells, optional=True)
                ):
                    stamped.extend(stream)
                return
            names = ", ".join(sorted(contracts))
            try:
                provider, admitted = admission_cache.admit_cached(
                    CONTRACT_BARS,
                    missing_cells,
                    work_dir=work_dir / day.isoformat() / "execution-bars",
                    cache_dir=cache,
                    allow_manifest_subset=True,
                )
            except BatchError as exc:
                subject = f" for {names}" if names else ""
                raise BatchError(f"{exc}{subject} on {day}") from exc
            source = _read_provenance(CONTRACT_BARS, provider, admitted, admission_cache)
            if CONTRACT_BARS not in manifests or source not in provenance:
                provenance.append(source)
            with closing(stream := _merged_events(CONTRACT_BARS, admitted, missing_cells)):
                stamped.extend(stream)
        present = {row["symbol"] for _, row in stamped if WeightReplay._row_day(row) == day}
        if missing := contracts - present:
            names = ", ".join(sorted(missing))
            raise BatchError(f"missing {CONTRACT_BARS} for {names} on {day}")

    requested_history = getattr(strategy, "selection_history", False)
    if type(requested_history) is not bool or (
        requested_history and not (daily_open and uses_selector)
    ):
        raise BatchError("selection history requires a daily selector strategy")
    history_view: list[Any] | None = [] if requested_history else None
    history_records: dict[date, list[Any]] = {}
    if requested_history:
        from joseph_mini.daily_futures import validate_history_clock

        validate_history_clock(inputs.strategy_cells[declaration.clock], calendar)
    ordered = _ordered_weight_days(
        strategy,
        declaration,
        inputs,
        days,
        calendar,
        keep_views=selection_hooks or bool(execution.capabilities),
        selection_history=history_view,
    )
    previous_window: set[date] = set()
    replay._incremental_bars = True
    try:
        for day in days:
            yield day
            cutoff = next(ordered)
            assert cutoff is None or isinstance(cutoff, datetime)
            window = _window_days(day, calendar, declaration.lookback_sessions)
            new_window = tuple(session for session in window if session not in previous_window)
            previous_window = set(window)
            stamped: list[tuple[datetime, Any]] = []
            admitted_bars = inputs.admitted.get(CONTRACT_BARS)
            if admitted_bars is not None or CONTRACT_BARS in inputs.windows:
                with closing(
                    stream := _weight_events(
                        inputs,
                        CONTRACT_BARS,
                        _cells_on(inputs.cells.get(CONTRACT_BARS, set()), new_window),
                    )
                ):
                    stamped = list(stream)
            if (daily_open or daily_close) and not uses_selector:
                from joseph_mini.daily_futures import fixed_instrument_points

                stamped = fixed_instrument_points(
                    inputs, day, _instruments(strategy), daily_close, declaration.clock
                )
            unfinished = engine.unfinished_contracts
            carried = {position.symbol for position in positions} | set(unfinished)
            if (daily_open or daily_close) and cutoff is None:
                raise BatchError(f"missing daily decision clock on {day}")
            market_loaded = uses_selector and cutoff is None and bool(carried)
            if uses_selector and cutoff is None:
                if market_loaded:
                    execution_bars(day, carried, stamped, market_loaded=False)
                cutoff = min(
                    (stamp for stamp, row in stamped if WeightReplay._row_day(row) == day),
                    default=None,
                )
            session_cutoff = yield cutoff
            assert session_cutoff is None or isinstance(session_cutoff, datetime)
            snapshot = None
            early_decisions = None
            if selection_hooks:
                from joseph_mini.daily_futures import (
                    reconcile_held_selectors,
                    selection_day_decisions,
                )

                if session_cutoff is None:
                    raise BatchError(f"missing selector decision clock on {day}")
                early_decisions = next(ordered)
                assert isinstance(early_decisions, tuple)
                try:
                    snapshot = selection_day_decisions(
                        day,
                        calendar,
                        session_cutoff,
                        strategy,
                        replay,
                        early_decisions,
                        carried,
                        current_snapshots,
                        None
                        if isinstance(strategy, FuturesHost)
                        else inputs.selector_evidence.get(session_cutoff, {}),
                    )
                except ValueError as exc:
                    raise BatchError(str(exc)) from exc
            elif session_cutoff is not None:
                snapshot = before_day(day, session_cutoff)
            elif uses_selector:
                # A flat, clockless session can establish a null without bars.
                # If the evidence cannot establish a snapshot at midnight, use
                # the first available bar as the cutoff, as on carried days.
                sources_before_snapshot = len(provenance)
                try:
                    snapshot = before_day(day, datetime.combine(day, time.min, replay.zone))
                except BatchError as early_error:
                    del provenance[sources_before_snapshot:]
                    try:
                        execution_bars(day, set(), stamped, market_loaded=False)
                    except BatchError as market_error:
                        raise early_error from market_error
                    session_cutoff = min(
                        (stamp for stamp, row in stamped if WeightReplay._row_day(row) == day),
                        default=None,
                    )
                    if session_cutoff is None:
                        raise
                    market_loaded = True
                    snapshot = before_day(day, session_cutoff)
            if uses_selector and (snapshot is not None or (selection_hooks and carried)):
                required = carried | {
                    item.contract
                    for item in current_snapshots.get(day, ())
                    if item.contract is not None
                }
                if required:
                    if daily_open or daily_close:
                        from joseph_mini.daily_futures import dynamic_execution_points

                        stamped.extend(
                            dynamic_execution_points(
                                day,
                                required,
                                config,
                                providers,
                                admission_cache,
                                work_dir,
                                cache,
                                manifests,
                                base_dir,
                                provenance,
                                daily_close=daily_close,
                                contract_day=daily_close,
                                clock=declaration.clock,
                            )
                        )
                    else:
                        execution_bars(day, required, stamped, market_loaded=market_loaded)
                    if session_cutoff is None:
                        session_cutoff = min(
                            stamp for stamp, row in stamped if WeightReplay._row_day(row) == day
                        )
            if history_view is not None:
                from joseph_mini.daily_futures import selection_history

                history_view[:] = selection_history(
                    day,
                    calendar,
                    declaration.lookback_sessions,
                    inputs,
                    before_day,
                    current_snapshots,
                    history_records,
                    config,
                    providers,
                    admission_cache,
                    work_dir,
                    cache,
                    manifests,
                    base_dir,
                    provenance,
                    clock=declaration.clock,
                )
            bar_arrivals = {
                (
                    WeightReplay._row_day(row),
                    datetime.fromisoformat(row["timestamp"]),
                    row["symbol"],
                ): stamp
                for stamp, row in stamped
            }
            bar_rows = replay.load_bars((row for _, row in stamped), bar_arrivals)
            eligible = snapshot is None or any(
                item.contract is not None for item in current_snapshots.get(day, ())
            )
            allocation = yield SessionCapital(
                eligible, results[-1][1].capital if results else 0.0, bool(positions or unfinished)
            )
            assert isinstance(allocation, tuple)
            count, transfer = allocation
            if eligible:
                replay.share = policy.share(count)
            value = early_decisions if selection_hooks else next(ordered)
            assert isinstance(value, tuple)
            decisions, day_views = value
            views: dict[datetime, AsOfView] = {}
            try:
                for stamp in day_views:
                    key = replay._local(stamp)
                    if key in views:
                        raise BatchError(f"duplicate decision view at {key}")
                    views[key] = day_views[stamp]
                runtime_policy = deepcopy(policy)
                runtime_sizing_inputs = replay._sizing_inputs.copy()
                try:
                    replay.retain_bar_window(day, declaration.lookback_sessions, calendar, bar_rows)
                    plan = replay.plan(day, decisions, positions, unfinished_contracts=unfinished)
                except WeightStrategyError as exc:
                    raise BatchError(str(exc)) from exc
                multiplier.update(plan.multiplier)
                margin_rates.update(plan.fill_margin_rates)

                resize_target = episode_resize_callback(
                    replay, plan, runtime_policy, day, instance_id, runtime_sizing_inputs
                )
                engine.set_decision_views(views)
                engine._strict_session_order = config.settlement_cutoffs is not None
                engine._liquidation_timestamp = (
                    max(
                        (bar.timestamp for group in plan.bars for bar in group.values()),
                        default=None,
                    )
                    if config.settlement_cutoffs is not None
                    else None
                )
                engine._feed._liquidation_bar_visible = (
                    (
                        lambda symbol, stamp, day=day: replay._has_price(
                            day, stamp, symbol, replay._aware(stamp)
                        )
                    )
                    if config.settlement_cutoffs is not None
                    else None
                )
                replay_day = engine.replay_target_day
                if daily_open or daily_close:
                    replay_day = partial(
                        engine.replay_batch_day, decision_bars_to_feed=False, next_close=daily_close
                    )
                if daily_close:
                    from joseph_mini.daily_futures import post_close_engine_options

                    replay_options = post_close_engine_options(replay, plan, day)
                else:
                    replay_options = {
                        "funding_timestamp": replay._local(session_cutoff)
                        if session_cutoff
                        else None,
                        "resize_target": resize_target,
                    }
                result = replay_day(
                    trading_date=day,
                    opportunities=plan.opportunities,
                    contract_bars=(
                        [group for group in plan.bars if next(iter(group.values())).volume > 0]
                        if daily_open
                        else plan.bars
                    ),
                    economic_updates=plan.economic_updates,
                    settlement_price=plan.settlement_price,
                    margin_rates=plan.margin_rates,
                    settlement_timestamp=plan.settlement_timestamp,
                    finalize=day == days[-1],
                    next_open=decision_timing == "next_open",
                    portfolio_transfer=transfer,
                    **replay_options,
                )
            finally:
                engine._liquidation_timestamp = None
                engine._feed._liquidation_bar_visible = None
                engine._strict_session_order = False
                engine.set_decision_views({})
                views.clear()
                day_views.clear()
            if selection_hooks and isinstance(strategy, FuturesHost):
                reconcile_held_selectors(
                    strategy,
                    decisions,
                    result.positions,
                    engine.unfinished_contracts,
                    plan.opportunities,
                    snapshot_history=replay._selector_snapshots,
                    day=day,
                )
            policy._episode_shares = runtime_policy._episode_shares
            policy.sizings = runtime_policy.sizings
            replay._sizing_inputs = runtime_sizing_inputs
            results.append((day, result))
            if (
                not result.positions
                and not engine.unfinished_contracts
                and (positions or unfinished or plan.opportunities)
            ):
                policy.release(instance_id)
                replay._sizing_inputs.clear()
            positions = result.positions
    finally:
        ordered.close()
    if hasattr(strategy, "decisions"):
        records = list(strategy.decisions)
        recorded = Counter(_record_date(record["trading_date"]) for record in records)
        for day, _ in results:
            if recorded[day] != replay.target_counts[day]:
                raise BatchError(f"recorded decisions do not match targets on {day}")
    return tuple(results), replay
