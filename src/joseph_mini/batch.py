"""Plan and replay configured strategies through the settled-day engine."""

import json
import logging
import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from contextlib import ExitStack, closing
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction
from heapq import merge
from importlib import import_module
from inspect import signature
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any, Literal, Protocol, cast, overload, runtime_checkable
from uuid import uuid4
from zoneinfo import ZoneInfo

import joseph_exec
from joseph_api import RevisionRecord
from joseph_dal import (
    RETIRED_CAPABILITY_IDS,
    AdmissionRequest,
    AdmissionResult,
    BatchProviderRegistration,
    CoverageCell,
    discover_batch_providers,
    resolve_cache_root,
    validate_capability_id,
)
from joseph_dal import (
    is_selector as _is_selector,
)
from joseph_dal.exceptions import DalHostError
from joseph_dal.preflight import GapError, PreflightResult
from joseph_dal.schemas import default_registry
from joseph_dal.streaming import ScopedRevision, Stream, open_stream
from joseph_dal.verify import AdmittedRevision

import joseph_mini.batch_prepare as _batch_prepare
from joseph_mini.as_of import (
    AsOfView,
    _instant,
    _MissingDecideError,
    _trading_day,  # noqa: F401
    _WeightDecisionDeclaration,
    _WeightDeclarationError,
)
from joseph_mini.as_of import (
    validate_decision_rows as _validate_decision_rows,  # noqa: F401
)
from joseph_mini.batch_admission import (  # noqa: F401 - re-export the report counter helper
    AdmissionState,
    _merge_source_counters,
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
from joseph_mini.batch_config import (
    FUTURES_COSTS_MIGRATION_ERROR,
    AccountConfig,
    BatchConfig,
    ConfigError,
    bind_universe_symbols,
    canonical_physical_product,
    open_configured_execution,
    universe_filter_plugins,
    validate_execution_config,
    validate_tick_selection,
)
from joseph_mini.batch_pin import _provenance
from joseph_mini.batch_prepare import (
    _build_prepare_report,
    _pit_availability_summary,  # noqa: F401
)
from joseph_mini.batch_progress import Progress, ReplayProgress, report
from joseph_mini.batch_providers import BatchError as BatchError  # noqa: PLC0414
from joseph_mini.batch_providers import (
    _CombinedExecutionCostInputs,
    _execution_cost_cells,
    _ZonedCostInputs,
    has_uncached_source,
    offline_settings,
)
from joseph_mini.batch_providers import (
    coalesce_scoped_revisions as _coalesce_scoped_revisions,  # noqa: F401
)
from joseph_mini.batch_replay import (
    Engine,  # noqa: F401
    ReplayDay,
    _DecisionSettings,
    _record_date,
    create_replay_engine,
    gateway_execution_params,
    run_direct_days,
)
from joseph_mini.batch_results import (
    BatchInstanceResult,
    PublishedBatch,
    build_results,
    reserve_output,
    write_results,
)
from joseph_mini.batch_signals import _demand_cells
from joseph_mini.batch_tick_checkpoint import TickCheckpoint
from joseph_mini.batch_timers import (
    TIMER_BARS,
    EffectiveTimers,
    TimerHost,
    WeightTimers,
    is_timer_strategy,
    validate_timer_strategy,
)
from joseph_mini.batch_universe import (
    bind_minute_clock,
    framework_minute_interval,
    minute_interval_warning,
)
from joseph_mini.batch_universe import (
    fixed_catalog_products as _fixed_catalog_products,
)
from joseph_mini.batch_universe import (
    framework_cells as _framework_cells,
)
from joseph_mini.batch_universe import (
    future_bar_minute_cells as _future_bar_minute_cells,
)
from joseph_mini.batch_universe import (
    has_selector_evidence as _has_selector_evidence,
)
from joseph_mini.batch_universe import (
    instruments as _instruments,
)
from joseph_mini.batch_universe import (
    selector_catalog_cells as _selector_catalog_cells,
)
from joseph_mini.batch_weight_decisions import (
    _call_weight_decision as _call_weight_decision,  # noqa: PLC0414
)
from joseph_mini.batch_weight_decisions import (
    _cells_on,  # noqa: F401
    _ParsedWindow,  # noqa: F401
    _weight_decisions,  # noqa: F401
    _weight_view,  # noqa: F401
    _WeightInputs,
    _window_days,  # noqa: F401
)
from joseph_mini.batch_weight_decisions import (
    _decision_view as _decision_view,  # noqa: PLC0414
)
from joseph_mini.batch_weight_decisions import (
    _ordered_weight_days as _ordered_weight_days,  # noqa: PLC0414
)
from joseph_mini.batch_weight_replay import (
    SelectorPrepareError,
    _prepare_clock_cutoffs,
    _replay_weights,
    admitted_execution_binding,
    collect_prepared_execution_inputs,
    prepare_declared_minutes,
    prepare_selector_coverage,
    validate_prepared_daily_execution,
)
from joseph_mini.capabilities import (
    EXECUTION_COSTS,
    EXECUTION_TERMS,
    FUTURE_BAR,
    FUTURE_BAR_MINUTE,
    FUTURE_BAR_MINUTE_INTERVAL,
    FUTURE_CONTRACT_AUTHORITY,
    FUTURE_CONTRACT_CATALOG,
    SPOT_BAR_MINUTE,
    TRADING_CALENDAR,
)
from joseph_mini.daily_futures import (
    _is_daily_clock_stream,
    _stamped_events,
)
from joseph_mini.daily_securities import (
    SecurityMarket,
    account_products,
    admit_security_strategy,
    daily_at_close_rows,
    declaration_with_lookback,
    demand_cells,
    planning_scope,
    replay_calendar,
    result_fields,
    security_commission,
    strategy_sessions,
)
from joseph_mini.decision_host import build_decision_hosts, decision_registries, registered_factory
from joseph_mini.futures_host import (
    FuturesHost,
    _read_selection_evidence,  # noqa: F401
    _record_selection_evidence,  # noqa: F401
    bind_futures,
)
from joseph_mini.oms import discover_order_owners
from joseph_mini.portfolio import (
    SessionCapital,
    SessionFunding,
)
from joseph_mini.result_ownership import ReplaySource
from joseph_mini.runtime import RuntimeContext, bootstrap_context
from joseph_mini.settlement_quality import enter_settlement_reads
from joseph_mini.trading.day_engine import CostInputs, DayResult
from joseph_mini.trading.models import Position
from joseph_mini.weight_types import (
    CONTRACT_DAY,
)

CALENDAR = TRADING_CALENDAR


def _bar_demand_context(
    admission_cache: Any,
    cells: Iterable[CoverageCell],
    planning_history: Iterable[date],
    timezone_name: str,
) -> Any:
    from zoneinfo import ZoneInfo

    context = admission_cache.bar_context(cells, planning_history)
    days = [
        cell.day for cell in cells if cell.capability_id == CONTRACT_DAY and cell.day is not None
    ]
    cutoff = context.cutoff or (
        datetime.combine(max(days), datetime.max.time(), tzinfo=ZoneInfo(timezone_name))
        if days
        else None
    )
    return context if context.cutoff is not None else replace(context, cutoff=cutoff)


_run_direct_days = run_direct_days


def _enter_replay_verification(
    replay_scope: ExitStack, revisions: Iterable[AdmittedRevision]
) -> None:
    from joseph_dal import verify as dal_verify

    verify_replay = getattr(dal_verify, "replay_verification", None)
    if verify_replay is not None:
        replay_scope.enter_context(verify_replay(revisions))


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

    def demands(self, start: date, end: date) -> Iterable[Any]: ...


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
    security: SecurityMarket | None = None
    minute_interval: int = FUTURE_BAR_MINUTE_INTERVAL
    warnings: list[dict[str, Any]] = field(default_factory=list)
    timer_calendar: dict[date, tuple[bool, datetime | None]] | None = None
    timers: EffectiveTimers | None = None
    bound_minute_open: bool = False


# Keep runtime resolution of the moved private report annotations compatible.
_batch_prepare._PlannedStrategy = _PlannedStrategy  # type: ignore[attr-defined]


def _timer_record(timers: EffectiveTimers | None) -> list[dict[str, Any]]:
    # Runs without configured timers keep their run record unchanged.
    if timers is None or set(timers.sources) == {"strategy"}:
        return []
    return timers.record


def _merged_events(
    capability: str, result: PreflightResult, cells: set[CoverageCell] | None = None
) -> Generator[tuple[datetime, Any], None, None]:
    def validate_event(event: tuple[datetime, Any]) -> tuple[datetime, Any]:
        _, row = event
        if (
            capability == FUTURE_BAR_MINUTE
            and isinstance(row, Mapping)
            and row.get("_point_observation")
        ):
            raise BatchError("invalid execution bar source")
        return event

    if result.manifest.get("mode") == "memory":
        # Rows stay in this process; the source's ordered events replace revision streams.
        from joseph_mini.daily_futures import memory_daily_row, physical_bar_cell

        physical = (
            cells is not None
            and capability == FUTURE_BAR
            and all(canonical_physical_product(cell.symbol) is not None for cell in cells)
        )
        for event in cast(Any, result).events():
            if physical and cells is not None and physical_bar_cell(event[1]) not in cells:
                continue
            if capability == FUTURE_BAR:
                event = event[0], memory_daily_row(event[1])
            yield validate_event(event)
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
        for event in merge(*streams, key=lambda item: item[0]):
            yield validate_event(event)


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
    timers: TimerHost | None = None,
    schedule: Mapping[date, tuple[bool, datetime | None]] | None = None,
    *,
    capture: Callable[[str, object, object], None] | None = None,
) -> tuple[tuple[date, DayResult], ...]:
    start, end = _window(config)
    plans = strategy.prepare(start, end, events)
    if timers is not None:
        plans = timers.wrap(plans, start, end)
    days = sorted(plans)
    if not days or days[0] < start or days[-1] > end:
        raise BatchError("strategy must prepare replay days within the configured interval")
    engine, multiplier, margin_rates = create_replay_engine(
        initial_capital=initial_capital,
        cost_inputs=cost_inputs,
        config=config,
        account=account,
        session_admission=strategy.session_admission,
        route=False,
        schedule=schedule,
    )
    if timers is not None:
        engine._owner_wakeups = True

    def capture_days(completed: object) -> None:
        if capture is not None:
            capture(account.id, completed, ())

    return _run_direct_days(
        engine,
        strategy,
        days,
        plans,
        multiplier,
        margin_rates,
        settings,
        progress,
        **({"capture_days": capture_days} if capture is not None else {}),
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


def _build_published_tick_request(
    config: BatchConfig,
    *,
    providers: Mapping[str, BatchProviderRegistration],
    trusted_provider: type[Any],
    days: tuple[date, ...],
    base_dir: Path,
    work_dir: Path,
) -> tuple[AdmissionRequest, RevisionRecord]:
    """Prepare one fixed published Tick request using a host-selected provider identity.

    The caller supplies the trusted provider class from its own binding, never from
    configuration or a strategy. This does not enable Tick replay: the standard
    host must first establish all execution and decision capabilities.
    """
    profile = config.tick_replay
    if profile is None:
        raise BatchError("tick profile is required")
    capability = profile.capability
    names = config.dal.sources.get(capability, [])
    revisions = config.dal.revisions.get(capability, [])
    expected_path = config.dal.expected_records.get(capability)
    if (
        type(trusted_provider) is not type
        or len(names) != 1
        or len(revisions) != 1
        or expected_path is None
        or type(days) is not tuple
        or not days
        or any(type(day) is not date for day in days)
        or tuple(sorted(set(days))) != days
        or config.start is None
        or config.end is None
        or days[0] < config.start
        or days[-1] > config.end
        or profile.mode != "tick"
        or profile.policy not in ("current_book", "next_fresh_tick")
        or profile.resolution not in ("microsecond", "nanosecond")
        or (
            profile.resolution == "nanosecond"
            and getattr(trusted_provider, "checked_tick_ns_v1", None) is not True
        )
        or type(profile.contracts) is not tuple
        or not profile.contracts
        or any(canonical_physical_product(symbol) is None for symbol in profile.contracts)
        or len(set(profile.contracts)) != len(profile.contracts)
    ):
        raise BatchError("tick published input requires one pinned provider and complete scope")
    registration = providers.get(names[0])
    if (
        not isinstance(registration, BatchProviderRegistration)
        or registration.provider_id != names[0]
        or registration.provider is not trusted_provider
        or registration.transports != ("file",)
        or getattr(trusted_provider, "published_only", None) is not True
        or getattr(trusted_provider, "requires_expected_record", None) is not True
        or getattr(trusted_provider, "tick_cell_v1", None) is not True
        or capability not in registration.capabilities
    ):
        raise BatchError("tick published provider is not trusted for this binding")
    try:
        expected_record = RevisionRecord.model_validate_json(
            (base_dir / expected_path).read_bytes()
        )
    except (OSError, ValueError, TypeError):
        raise BatchError("tick expected record is unavailable or invalid") from None
    if (
        expected_record.capability_id != capability
        or expected_record.revision_id != profile.revision
    ):
        raise BatchError("tick expected record does not match the configured revision")
    demand = frozenset(
        CoverageCell(capability, day, symbol) for day in days for symbol in profile.contracts
    )
    request = AdmissionRequest(
        demands={capability: demand},
        sources={capability: names},
        providers={names[0]: registration},
        work_dir=work_dir,
        base_dir=base_dir,
        revisions={capability: revisions},
        expected_records={capability: expected_path},
        declared_capabilities={capability: registration.capabilities[capability]},
        read_policy="strict_local",
    )
    return request, expected_record


@dataclass(frozen=True, slots=True)
class _TickCalendarBinding:
    days: tuple[date, ...]
    sessions: tuple[Any, ...]
    contracts: frozenset[str]
    window_start: datetime
    window_end: datetime

    def trading_day_at(self, *, symbol: str, at: datetime) -> date:
        if (
            symbol not in self.contracts
            or not isinstance(at, datetime)
            or at.utcoffset() is None
            or at.tzinfo != self.window_start.tzinfo
            or not self.window_start <= at <= self.window_end
        ):
            raise ValueError("tick is outside its admitted window")
        matches = [
            window.trading_day for window in self.sessions if window.start <= at <= window.end
        ]
        if len(matches) != 1:
            raise ValueError("tick does not belong to one admitted session")
        return cast(date, matches[0])


def _bind_tick_calendar(
    result: AdmissionResult,
    *,
    expected_record: RevisionRecord,
    config: BatchConfig,
    planned_days: tuple[date, ...],
    window_start: datetime,
    window_end: datetime,
    base_dir: Path,
) -> _TickCalendarBinding:
    """Bind an independently pinned calendar and session template to a Tick window.

    The caller must obtain ``result`` through strict-local published admission;
    this function verifies its public window and rows without reading Tick data.
    """
    if (
        not isinstance(result, AdmissionResult)
        or not isinstance(expected_record, RevisionRecord)
        or expected_record.capability_id != CALENDAR
        or config.tick_replay is None
        or type(config.tick_replay.contracts) is not tuple
        or not config.tick_replay.contracts
        or any(
            canonical_physical_product(symbol) is None for symbol in config.tick_replay.contracts
        )
        or len(set(config.tick_replay.contracts)) != len(config.tick_replay.contracts)
        or config.trading_sessions is None
        or type(config.start) is not date
        or type(config.end) is not date
        or config.start > config.end
        or type(planned_days) is not tuple
        or not planned_days
        or any(type(day) is not date for day in planned_days)
        or tuple(sorted(set(planned_days))) != planned_days
        or not isinstance(window_start, datetime)
        or not isinstance(window_end, datetime)
        or window_start.utcoffset() is None
        or window_end.utcoffset() is None
        or window_start.tzinfo != window_end.tzinfo
        or window_start > window_end
    ):
        raise BatchError("invalid tick calendar binding")
    from joseph_mini.batch_tick_admission import reject_submicrosecond

    template = config.trading_sessions.template()
    research = config.tick_replay.research_mode == "im-b"
    if research and (
        template.timezone != "Asia/Shanghai"
        or tuple((item.start, item.end, item.previous_evening) for item in template.windows)
        != ((time(9, 30), time(11, 30), False), (time(13), time(15), False))
    ):
        raise BatchError("IM-B requires its declared CFFEX trading sessions")
    # Resolving an evening session needs the previous trading day and every
    # intervening civil day, up to the scheduler's 31-day search bound.
    first = (
        config.start - timedelta(days=31)
        if any(w.previous_evening for w in template.windows)
        else config.start
    )
    required = frozenset(_calendar_cells(first, config.end))
    try:
        expected_path = config.dal.expected_records.get(CALENDAR)
        if (
            expected_path is None
            or len(config.dal.sources.get(CALENDAR, ())) != 1
            or len(config.dal.revisions.get(CALENDAR, ())) != 1
        ):
            raise ValueError("calendar requires a fixed source, revision and expected record")
        configured_record = RevisionRecord.model_validate_json(
            (base_dir / expected_path).read_bytes()
        )
        window = result.window(CALENDAR)
        if (
            configured_record != expected_record
            or window.mode != "revision"
            or window.expected_record != expected_record
            or not required <= window.demand
            or not required <= window.scope
            or window.gaps
            or expected_record.window is None
            or expected_record.window.start > first
            or expected_record.window.end < config.end
        ):
            raise ValueError("calendar revision or coverage is incomplete")
        rows: dict[date, tuple[bool, datetime | None]] = {}
        day_bounds: dict[date, tuple[datetime, datetime]] = {}
        for stamp, row in result.iter_events(CALENDAR, required):
            if (
                not isinstance(stamp, datetime)
                or stamp.utcoffset() is None
                or (not research and stamp > window_start)
                or not isinstance(row, Mapping)
            ):
                raise ValueError("invalid calendar event")
            raw_day = row.get("trade_date")
            if type(raw_day) is date:
                day = raw_day
            elif type(raw_day) is str:
                day = date.fromisoformat(raw_day)
            else:
                raise ValueError("invalid calendar day")
            if (
                type(raw_day) is str
                and day.isoformat() != raw_day
                or day in rows
                or ("day" in row and str(row["day"]) != day.isoformat())
                or CoverageCell(CALENDAR, day, None) not in required
                or type(row.get("is_trading")) is not bool
            ):
                raise ValueError("ambiguous calendar day")
            known = _instant(reject_submicrosecond(row.get("known_at")))
            if research:
                assumed = _instant(row.get("research_assumed_known_at"))
                actual = _instant(row.get("published_at"))
                before_open = datetime.combine(day, time(9), ZoneInfo(template.timezone))
                if (
                    known is None
                    or known != stamp
                    or assumed is None
                    or assumed != max(before_open, actual or before_open)
                    or assumed > datetime.combine(day, time(9, 30), ZoneInfo(template.timezone))
                ):
                    raise ValueError("calendar research source or availability is invalid")
            elif known is None or known > window_start:
                raise ValueError("calendar was not known by window start")
            for key in ("availability", "field_known_at"):
                fields = row.get(key)
                if fields is None:
                    continue
                if not isinstance(fields, Mapping):
                    raise TypeError("invalid calendar field availability")
                for name in ("trade_date", "is_trading", "session_start", "session_end"):
                    if name in fields:
                        available = _instant(reject_submicrosecond(fields[name]))
                        if available is None or (not research and available > window_start):
                            raise ValueError("calendar field was not known by window start")
            if row["is_trading"] and config.start <= day <= config.end:
                session_start = _instant(reject_submicrosecond(row.get("session_start")))
                session_end = _instant(reject_submicrosecond(row.get("session_end")))
                if research and session_start is None and session_end is None:
                    zone = ZoneInfo(template.timezone)
                    session_start = datetime.combine(day, template.windows[0].start, zone)
                    session_end = datetime.combine(day, template.windows[-1].end, zone)
                if session_start is None or session_end is None or session_start > session_end:
                    raise ValueError("missing or invalid calendar session bounds")
                day_bounds[day] = (session_start, session_end)
            rows[day] = (row["is_trading"], known)
        if set(rows) != {cell.day for cell in required}:
            raise ValueError("calendar rows are missing")
        actual_days = tuple(
            day for day in sorted(rows) if config.start <= day <= config.end and rows[day][0]
        )
        if actual_days != planned_days:
            raise ValueError("trading days do not match calendar")
        from joseph_mini.trading.session_clock import physical_sessions

        raw_sessions = physical_sessions(template, rows, config.start, config.end)
        assert config.tick_replay is not None
        resolution = config.tick_replay.resolution

        def session_clock(value: datetime) -> datetime:
            if resolution == "nanosecond":
                from importlib import import_module

                return cast(
                    datetime, import_module("joseph_api.clock").EpochNanosecond.from_datetime(value)
                )
            return value

        sessions = tuple(
            replace(
                item,
                start=session_clock(
                    max(
                        item.start.astimezone(window_start.tzinfo),
                        day_bounds[item.trading_day][0],
                        window_start,
                    )
                ),
                end=session_clock(
                    min(
                        item.end.astimezone(window_start.tzinfo),
                        day_bounds[item.trading_day][1],
                        window_end,
                    )
                ),
            )
            for item in sorted(raw_sessions, key=lambda item: item.start)
            if item.trading_day in day_bounds
            and max(item.start, day_bounds[item.trading_day][0], window_start)
            <= min(item.end, day_bounds[item.trading_day][1], window_end)
        )
        if not sessions or any(a.end >= b.start for a, b in pairwise(sessions)):
            raise ValueError("trading sessions overlap or are unavailable")
        binding = _TickCalendarBinding(
            actual_days, sessions, frozenset(config.tick_replay.contracts), window_start, window_end
        )
        endpoints: tuple[tuple[datetime, date], ...] = ((window_start, actual_days[0]),)
        if not research:
            endpoints = (*endpoints, (window_end, actual_days[-1]))
        for endpoint, day in endpoints:
            matching = [item for item in sessions if item.start <= endpoint <= item.end]
            if len(matching) != 1 or matching[0].trading_day != day:
                raise ValueError("tick window endpoint does not cover its boundary trading day")
        if any(
            not any(
                item.trading_day == day and item.start <= window_end and item.end >= window_start
                for item in sessions
            )
            for day in actual_days
        ):
            raise ValueError("tick window omits an admitted trading day")
    except Exception as exc:  # noqa: BLE001 - external calendar boundary
        raise BatchError(f"tick calendar admission failed: {type(exc).__name__}") from None
    return binding


def _admit_bound_published_ticks(
    config: BatchConfig,
    *,
    providers: Mapping[str, BatchProviderRegistration],
    trusted_provider: type[Any],
    binding: _TickCalendarBinding,
    base_dir: Path,
    work_dir: Path,
    encode: Callable[[Mapping[str, Any]], bytes],
    last_prices: dict[tuple[Any, ...], tuple[float, str | None]] | None = None,
) -> tuple[Any, Any]:
    """Pass one request and the same calendar-derived bounds to the published adapter."""
    from joseph_mini.batch_tick_published import PublishedTickDay, admit_published_tick_window

    if config.tick_replay is None or binding.contracts != frozenset(config.tick_replay.contracts):
        raise BatchError("tick calendar and profile contracts differ")
    precision = config.tick_replay.resolution
    plans = []
    for day in binding.days:
        sessions = tuple(session for session in binding.sessions if session.trading_day == day)
        if not sessions:
            raise BatchError("tick calendar day has no effective session")
        plans.append(PublishedTickDay(day, sessions[0].start, sessions[-1].end, binding.contracts))
    request, expected = _build_published_tick_request(
        config,
        providers=providers,
        trusted_provider=trusted_provider,
        days=binding.days,
        base_dir=base_dir,
        work_dir=work_dir,
    )

    def encode_checked(row: Mapping[str, Any]) -> bytes:
        clock_type = datetime
        if precision == "nanosecond":
            from importlib import import_module

            clock_type = import_module("joseph_api.clock").EpochNanosecond
        if any(
            type(row.get(key)) is not clock_type
            for key in ("event_at", "received_at", "available_at")
        ):
            raise ValueError("tick clocks do not match the selected exact resolution")
        if last_prices is not None:
            price = row.get("last_price")
            if type(price) not in (int, float, Decimal):
                raise ValueError("admitted tick lacks a numeric last_price")
            try:
                value = float(cast(int | float | Decimal, price))
            except (OverflowError, ValueError):
                raise ValueError("invalid admitted last_price") from None
            if not math.isfinite(value) or value <= 0:
                raise ValueError("invalid admitted last_price")
            key = tuple(
                row.get(k)
                for k in ("symbol", "event_at", "received_at", "available_at", "sequence")
            )
            if key in last_prices:
                raise ValueError("duplicate admitted last_price identity")
            exact = Fraction(cast(int | Decimal, price)) if type(price) in (int, Decimal) else None
            exact_text = f"{exact.numerator}/{exact.denominator}" if exact is not None else None
            last_prices[key] = value, exact_text
        return encode(row)

    try:
        return admit_published_tick_window(
            request,
            trusted_provider=trusted_provider,
            capability=config.tick_replay.capability,
            expected_record=expected,
            days=tuple(plans),
            encode=encode_checked,
            trading_day_at=binding.trading_day_at,
            precision=precision,
            research_mode=config.tick_replay.research_mode,
        )
    except Exception as exc:  # noqa: BLE001 - external published input boundary
        raise BatchError(f"tick published input admission failed: {type(exc).__name__}") from None


class _TickDecisionBinding:
    """Build decisions only from the active day port's pre-advance snapshot."""

    def __init__(
        self,
        callback: Callable[..., Any],
        *,
        contracts: tuple[str, ...],
        history_limit: int | None = None,
        precision: str = "microsecond",
        allow_auto: bool = False,
    ) -> None:
        from joseph_mini.tick_strategy import TickIntentValidator

        self._validator = TickIntentValidator(
            callback,
            contracts=contracts,
            history_limit=history_limit,
            precision=precision,
            allow_auto=allow_auto,
        )
        self._port: Any = None

    def begin_day(self, day: date, port: Any) -> None:
        from joseph_mini.trading.intraday_driver import IntradayReplayPort

        if type(port) is not IntradayReplayPort:
            raise ValueError("tick decision requires an actual intraday host port")
        self._validator.begin_day(day)
        self._port = port

    def decide(self, event: Any) -> tuple[Any, ...]:
        from joseph_mini.tick_strategy import (
            TickAccountFacts,
            TickActiveOrder,
            TickDecisionContext,
            TickFill,
            TickObservation,
            TickPosition,
            TickRefusal,
            tick_account_valuation,
        )

        if self._port is None or event.category != "tick":
            raise ValueError("tick decision is outside an active trading day")
        tick = event.payload
        observation = TickObservation(
            tick.symbol,
            tick.event_at,
            tick.received_at,
            tick.available_at,
            tick.visible_at,
            tick.sequence,
            tick.payload,
        )
        snapshot = self._port.snapshot(event.clock)
        if snapshot.account.cutoff != event.clock:
            raise ValueError("tick account snapshot has the wrong cutoff")
        legs: dict[str, dict[str, Any]] = {}
        for leg in snapshot.account.legs:
            if leg.direction not in ("LONG", "SHORT"):
                raise ValueError("unsupported tick position direction")
            bucket = legs.setdefault(leg.symbol, {})
            if leg.direction in bucket:
                raise ValueError("duplicate tick position direction")
            bucket[leg.direction] = leg
        positions = []
        for symbol, directions in sorted(legs.items()):
            long = directions.get("LONG")
            short = directions.get("SHORT")
            positions.append(
                TickPosition(
                    symbol,
                    long.today_quantity if long else 0,
                    long.yesterday_quantity if long else 0,
                    short.today_quantity if short else 0,
                    short.yesterday_quantity if short else 0,
                )
            )
        fills = tuple(
            TickFill(
                fill.fill_id,
                fill.order_id,
                fill.symbol,
                fill.side,
                fill.offset,
                fill.timestamp,
                fill.visible_at,
                fill.quantity,
                fill.price,
                fill.fee,
            )
            for fill in snapshot.fills
        )
        observations = self._validator.observations_with(observation)
        projection = snapshot.account
        valuation = tick_account_valuation(projection)
        account = TickAccountFacts(
            event.clock,
            snapshot.account.cash_balance,
            tuple(positions),
            fills,
            tuple(TickRefusal(order_id, reason) for order_id, reason in snapshot.refusals),
            tuple(TickActiveOrder(*row) for row in snapshot.active_orders),
            tuple(
                TickRefusal(order_id, reason) for order_id, reason in snapshot.cancellation_refusals
            ),
            snapshot.active_orders_available,
            valuation,
            snapshot.margin_usage,
        )
        context = TickDecisionContext(event.clock, observation, observations, account)
        return self._validator.decide(context)


def _validate_tick_host(config: BatchConfig, *, offline: dict[str, Any] | None = None) -> Any:
    """Refuse an unbound tick profile even if configuration validation was bypassed."""
    try:
        validate_tick_selection(config)
        if config.tick_replay is not None:
            from joseph_mini.batch_tick_host import preflight_tick

            return preflight_tick(config, offline)
        return None
    except ConfigError as exc:
        raise BatchError(f"tick host admission failed: {exc}") from None
    except BatchError:
        raise
    except Exception as exc:  # noqa: BLE001 - untrusted registration boundary
        raise BatchError(f"tick host admission failed: {type(exc).__name__}") from None


def runtime_context(config: BatchConfig) -> RuntimeContext:
    """Register the selected providers' offline declarations in one runtime context."""
    prepared = _validate_tick_host(config)
    modules = (
        prepared.modules
        if prepared is not None
        else _load_plugins(config.plugins, composed=config.decision_path is not None)[0]
    )
    declarations, reservations = offline_settings(config, modules)
    return bootstrap_context(declarations=declarations, reservations=reservations)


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
    timers: Collection[int] = (),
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
        first = min(first, _calendar_start(config, strategy, start, timer=id(strategy) in timers))
    admission_cache.pinned_one(
        CALENDAR,
        _calendar_cells(first, last),
        (),
        work_dir / CALENDAR,
    )


class _NoExecutionInputs:
    """Market-only requests have no authority to price orders."""

    def cost(self, symbol: str, trading_day: date, at: datetime) -> Any:
        raise BatchError(f"missing execution-terms for {symbol} on {trading_day}")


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
    security: bool = False,
    planned: _PlannedStrategy | None = None,
    margin_class: str = "speculative",
) -> CostInputs:
    from joseph_dal.execution_costs import ExecutionCostInputs

    if security and (commission := security_commission(config)) is not None:
        return commission
    cost_cells = _execution_cost_cells(strategy, start, end)
    if not security and EXECUTION_TERMS in config.dal.sources:
        from joseph_mini.batch_futures_v2 import admit_terms

        if planned is None:
            raise BatchError("futures execution requires a planned strategy")
        if planned.declaration is None:
            clock = getattr(strategy, "execution_cutoff", None)
            if not callable(clock):
                raise BatchError("direct futures execution requires execution_cutoff(day)")
            cutoffs: dict[date, datetime | None] = {}
            for cell in cost_cells:
                if cell.day is not None:
                    stamp = clock(cell.day)
                    if not isinstance(stamp, datetime) or stamp.utcoffset() is None:
                        raise BatchError(f"invalid execution cutoff on {cell.day}")
                    cutoffs[cell.day] = stamp
        else:
            cutoffs = _prepare_clock_cutoffs(
                [planned], admission_cache, work_dir=work_dir / "clock", cache=cache_dir
            )[0]
        return admit_terms(
            planned,
            margin_class,
            admission_cache,
            work_dir,
            cache_dir,
            provenance,
            cutoffs,
            cost_cells,
        )
    if not security:
        if EXECUTION_COSTS in config.dal.sources or planned and planned.declaration is not None:
            raise BatchError(FUTURES_COSTS_MIGRATION_ERROR)
        return _NoExecutionInputs()
    context = admission_cache.context_for(
        {cell.day for cell in cost_cells if cell.day is not None},
        instrument_kind=getattr(strategy, "instrument_kind", None),
    )
    provider, admitted = admission_cache.admit_cached(
        EXECUTION_COSTS,
        cost_cells,
        work_dir=work_dir / EXECUTION_COSTS,
        cache_dir=cache_dir,
        context=context,
    )
    source = _provenance(EXECUTION_COSTS, provider, admitted)
    binding = context.contract_binding
    if binding is not None and binding.by_product_day and "catalog_binding" not in source:
        # DAL records lineage only for bindings it resolves; record Mini's explicit one.
        source["catalog_binding"] = {"binding": binding.summary()}
    provenance.append(source)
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


def _calendar_start(config: BatchConfig, strategy: Strategy, start: date, *, timer: bool) -> date:
    """First calendar day planning admits: warm-up, or a timer session held the evening before."""
    count = _warmup_sessions(strategy)
    first = start - timedelta(days=max(21, 3 * count)) if count else start
    sessions = config.trading_sessions
    if (
        timer
        and sessions is not None
        and any(window.previous_evening for window in sessions.windows)
    ):
        # A session held on the previous evening needs the previous trading day's row.
        first = min(first, start - timedelta(days=21))
    return first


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
    security: SecurityMarket | None = None,
    timer_calendar: dict[date, tuple[bool, datetime | None]] | None = None,
    daily_close: bool = False,
) -> list[dict[str, Any]]:
    """Derive sessions and warm-up from the admitted calendar before data demands exist."""
    count = _warmup_sessions(strategy)
    start, end = _window(config)
    session_clock = (
        config.trading_sessions is not None
        and (daily_close or strategy.session_admission)
        and security is None
    )
    first = _calendar_start(
        config, strategy, start, timer=timer_calendar is not None or session_clock
    )
    if first < start and config.dal.manifest is not None and timer_calendar is None:
        lower = admission_cache.bundle_start(CALENDAR, work_dir)
        if lower is not None:
            first = max(first, min(lower, start))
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
        days = _calendar_days(
            events, expiry_schedule if last > end or session_clock else timer_calendar
        )
    admission_cache.calendar_sessions = set(days)
    if timer_calendar is not None and (last > end or session_clock):
        timer_calendar.update(expiry_schedule)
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
    if security is not None:
        security.plan_source(strategy, sessions, warmup)
    elif callable(plan):
        plan(sessions, warmup)
    else:
        unplanned: Any = strategy
        unplanned.sessions = sessions
        unplanned.warmup_dates = warmup
    return [source]


def _dynamic_observation_instance(instance: _PlannedStrategy) -> bool:
    return (
        instance.uses_selector
        and not _has_selector_evidence(instance.strategy)
        and any(map(_is_selector, _instruments(instance.strategy)))
    )


class _RequiredMarginFieldError(BatchError):
    pass


def _missing_margin_field(row: Mapping[str, Any], name: str) -> bool:
    value = row.get(name)
    return (
        value is None
        or (isinstance(value, float) and math.isnan(value))
        or name in (row.get("missing") or ())
    )


@overload
def run_batch(
    config: BatchConfig,
    *,
    base_dir: Path,
    output: Path | None = None,
    date_source: str = "config",
    runtime: RuntimeContext | None = None,
    progress: Progress | None = None,
    prepare_only: Literal[False] = False,
    tick_checkpoint: TickCheckpoint | None = None,
    ownership_audit: bool = False,
    ownership_receipt: Callable[[str], None] | None = None,
) -> PublishedBatch | None: ...


@overload
def run_batch(
    config: BatchConfig,
    *,
    base_dir: Path,
    output: Path | None = None,
    date_source: str = "config",
    runtime: RuntimeContext | None = None,
    progress: Progress | None = None,
    prepare_only: Literal[True],
    tick_checkpoint: TickCheckpoint | None = None,
    ownership_audit: bool = False,
    ownership_receipt: Callable[[str], None] | None = None,
) -> dict[str, Any]: ...


def run_batch(
    config: BatchConfig,
    *,
    base_dir: Path,
    output: Path | None = None,
    date_source: str = "config",
    runtime: RuntimeContext | None = None,
    progress: Progress | None = None,
    prepare_only: bool = False,
    tick_checkpoint: TickCheckpoint | None = None,
    ownership_audit: bool = False,
    ownership_receipt: Callable[[str], None] | None = None,
) -> PublishedBatch | dict[str, Any] | None:
    """Replay and publish a batch, or admit its pre-replay demands and report preparation."""
    if tick_checkpoint is not None:
        if (
            type(tick_checkpoint) is not TickCheckpoint
            or config.tick_replay is None
            or prepare_only
            or ownership_audit
        ):
            raise BatchError("checkpoint requires a Tick replay")
        if tick_checkpoint.capturing and output is not None:
            raise BatchError("checkpoint capture cannot publish results")
    if ownership_audit and prepare_only:
        raise BatchError("ownership audit requires replay")
    if ownership_receipt is not None and not ownership_audit:
        raise BatchError("ownership receipt requires ownership audit")
    if not prepare_only:
        return _run_batch(
            config,
            base_dir=base_dir,
            output=output,
            date_source=date_source,
            runtime=runtime,
            progress=progress,
            prepare_only=False,
            tick_checkpoint=tick_checkpoint,
            ownership_audit=ownership_audit,
            ownership_receipt=ownership_receipt,
        )
    tracker: dict[str, Any] = {
        "stage_statuses": {},
        "current": "calendar-planning",
        "in_admission": False,
        "admission": None,
        "instances": [],
        "stage_order": [
            "calendar-planning",
            "decision-clock",
            "demand-admission",
            "execution-cost-admission",
        ],
    }
    try:
        return _run_batch(
            config,
            base_dir=base_dir,
            output=output,
            date_source=date_source,
            runtime=runtime,
            progress=progress,
            prepare_only=True,
            _tracker=tracker,
        )
    except BatchError as exc:
        if isinstance(exc, _RequiredMarginFieldError):
            raise
        admission_cache = tracker["admission"]
        if not tracker["in_admission"] or admission_cache is None:
            raise
        start, end = _window(config)
        return _build_prepare_report(
            config=config,
            start=start,
            end=end,
            admission_cache=admission_cache,
            instances=tracker["instances"],
            stage_order=tracker["stage_order"],
            stage_statuses=tracker["stage_statuses"],
            current_stage=tracker["current"],
            error=exc,
        )


def _research_roster_cutoff(
    clocks: Mapping[date, datetime], day: date, enabled: bool
) -> datetime | None:
    cutoff = clocks.get(day)
    if enabled and cutoff is None:
        raise BatchError(f"missing decision clock for research catalog on {day}")
    return cutoff


def _run_batch(
    config: BatchConfig,
    *,
    base_dir: Path,
    output: Path | None = None,
    date_source: str = "config",
    runtime: RuntimeContext | None = None,
    progress: Progress | None = None,
    prepare_only: bool = False,
    _tracker: dict[str, Any] | None = None,
    tick_checkpoint: TickCheckpoint | None = None,
    ownership_audit: bool = False,
    ownership_receipt: Callable[[str], None] | None = None,
) -> PublishedBatch | dict[str, Any] | None:
    """Return uncached results in process or publish a cached batch to the required output."""
    prepared_tick = _validate_tick_host(
        config, offline=dict(runtime.values) if runtime is not None else None
    )
    if config.tick_replay is not None:
        from joseph_mini.batch_tick_universe import TickUniversePreflight, run_tick_universe

        if isinstance(prepared_tick, TickUniversePreflight):
            if (
                ownership_audit
                or tick_checkpoint is not None
                or (prepare_only and output is not None)
            ):
                raise BatchError("tick Universe preparation does not accept output or replay state")
            return run_tick_universe(config, prepared_tick, base_dir, prepare_only)
        if prepare_only or ownership_audit:
            raise BatchError("tick batch does not support prepare-only or ownership audit")
        if output is not None and (
            output.is_symlink()
            or (output.exists() and (not output.is_dir() or any(output.iterdir())))
        ):
            raise BatchError("output directory must be new or empty")
        from joseph_mini.batch_tick_host import assemble_tick_instance

        try:
            report(progress, "validation")
            tick_instance = assemble_tick_instance(
                config,
                base_dir=base_dir,
                prepared=prepared_tick,
                checkpoint=tick_checkpoint,
            )
            if tick_instance is None:
                return None
        except Exception as exc:
            reason = (
                "unsupported snapshot payload"
                if str(exc) == "unsupported snapshot payload"
                else type(exc).__name__
            )
            raise BatchError(f"tick batch replay failed: {reason}") from exc
        report(progress, "publication")
        start, end = _window(config)
        runtime_config = runtime.redacted_config() if runtime is not None else None
        if output is None:
            return build_results(
                start,
                end,
                [tick_instance],
                date_source=date_source,
                configuration=config,
                base_dir=base_dir,
                runtime_config=runtime_config,
            )
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".batch-stage-", dir=output.parent) as staging:
                staged = Path(staging) / "result"
                reserve_output(staged)
                write_results(
                    staged,
                    start,
                    end,
                    [tick_instance],
                    date_source=date_source,
                    configuration=config,
                    base_dir=base_dir,
                    runtime_config=runtime_config,
                )
                if output.is_symlink():
                    raise ValueError("output is a symlink")
                if output.exists():
                    output.rmdir()
                staged.rename(output)
        except (OSError, ValueError) as exc:
            raise BatchError("tick batch result publication failed") from exc
        return None
    report(progress, "validation")
    if config.dal.research_inputs is not None:
        print("joseph batch: WARNING: research_inputs_low_quality", file=sys.stderr)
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
    security_work = None
    try:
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
        if prepare_only and memory:
            raise BatchError("uncached providers cannot be prepared: nothing to cache")
        if prepare_only and output is not None:
            raise BatchError("output directory is not allowed with prepare-only")
        if not memory and output is None and not prepare_only:
            raise BatchError("output directory is required")
        pinned = bool(
            (config.dal.revisions.keys() - {FUTURE_CONTRACT_AUTHORITY})
            or config.dal.replay_manifests
        )
        manifests: dict[str, Mapping[str, Any]] = {}
        for capability, path in config.dal.replay_manifests.items():
            try:
                manifest = json.loads((base_dir / path).read_text(encoding="utf-8"))
                if not isinstance(manifest, dict):
                    raise TypeError("expected manifest object")
                manifests[capability] = manifest
            except (OSError, TypeError, ValueError) as exc:
                raise BatchError(f"invalid DAL replay manifest for {capability}") from exc
        decision_config = config
        if config.dal.future_bar_roles is not None:
            decision_config = config.model_copy(deep=True)
            decision_config.dal.sources[FUTURE_BAR] = [config.dal.future_bar_roles["decision"]]
        admission_cache = AdmissionState(
            config=decision_config,
            providers=providers,
            base_dir=base_dir,
            cache_dir=None,
            manifests=manifests,
        )
        override = base_dir / config.dal.cache_dir if config.dal.cache_dir is not None else None
        try:
            no_cache = (
                pinned or memory or (override is None and admission_cache.bundle_disallows_cache())
            )
        except BatchError:
            # Bundle authentication now runs before the calendar admission block.
            if _tracker is not None:
                _tracker.update(admission=admission_cache, in_admission=True)
            raise
        if no_cache:
            cache = None
        else:
            cache = resolve_cache_root(override)
        if (
            output is not None
            and cache is not None
            and (cache.is_relative_to(output.resolve()) or output.resolve().is_relative_to(cache))
        ):
            raise BatchError("cache and output directories must be disjoint")
        admission_cache.cache_dir = cache
        security_work = TemporaryDirectory(prefix="joseph-batch-security-")
        security_work_dir = Path(security_work.name)
        security_admissions: dict[int, SecurityMarket] = {}
        timer_sets: dict[int, EffectiveTimers] = {}
        validated: list[
            tuple[str, Strategy, _WeightDecisionDeclaration | None, _DecisionSettings]
        ] = []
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
                security = admit_security_strategy(
                    strategy,
                    config,
                    providers,
                    base_dir=base_dir,
                    work_dir=security_work_dir,
                    admission_state=admission_cache,
                )
                if security is not None:
                    security_admissions[id(strategy)] = security
                weights = getattr(strategy, "target_kind", None) == "weights"
                intraday = hasattr(strategy, "on_opportunity")
                callback = getattr(strategy, "on_opportunity", None)
                timing = (
                    None
                    if composed is not None and security is not None
                    else getattr(strategy, "decision_timing", "next_open")
                )
                if not intraday and composed is None and not hasattr(strategy, "decision_timing"):
                    raise TypeError("missing decision timing")
                if security is not None and composed is None and weights and timing != "next_close":
                    raise BatchError("daily security weights require next_close decision timing")
                if intraday:
                    if weights:
                        raise BatchError("on_opportunity requires a direct-quantity strategy")
                    try:
                        if not callable(callback):
                            raise TypeError("missing callback")
                        signature(callback).bind(object())
                    except (TypeError, ValueError) as exc:
                        raise BatchError("on_opportunity must take a decision context") from exc
                timer = is_timer_strategy(strategy, entry.timers)
                if timer:
                    if timing is None:
                        raise BatchError("timer subscriptions require explicit decision timing")
                    timer_sets[id(strategy)] = validate_timer_strategy(
                        strategy, config, timing=timing, weights=weights, configured=entry.timers
                    )
                allowed: tuple[str, ...] = (
                    ("same_close", "next_open") if weights or intraday or timer else ("same_close",)
                )
                if weights and timing == "next_close":
                    allowed += ("next_close",)
                if (not intraday and not isinstance(strategy, Strategy)) or (
                    security is None and timing not in allowed
                ):
                    raise TypeError("invalid precomputed target strategy")
                if not isinstance(strategy.session_admission, bool) or not callable(
                    strategy.demands
                ):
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
            if (
                security is None
                and declaration is not None
                and FUTURE_CONTRACT_CATALOG in config.dal.sources
                and EXECUTION_COSTS in config.dal.sources
                and EXECUTION_TERMS not in config.dal.sources
            ):
                raise BatchError(FUTURES_COSTS_MIGRATION_ERROR)
            if (
                security is None
                and declaration is not None
                and EXECUTION_TERMS in config.dal.sources
            ):
                from joseph_mini.batch_futures_v2 import validate_strategy

                if timing is None:
                    raise BatchError("futures require explicit decision timing")
                validate_strategy(config, strategy, declaration, timing)
            if config.dal.future_bar_roles is not None and (
                security is not None
                or declaration is None
                or EXECUTION_TERMS not in config.dal.sources
            ):
                raise BatchError("dual-source future-bar requires futures execution terms")
            validated.append(
                (entry.klass, strategy, declaration, _DecisionSettings(timing, callback))
            )
    finally:
        if security_work is not None:
            security_work.cleanup()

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
                    weights=True,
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
            security = security_admissions.get(id(strategy))
            declared_products = account_products(strategy, security, config)
            if occupied.intersection(declared_products):
                raise BatchError("overlapping products in a simulated physical account")
            occupied.update(declared_products)

    if output is not None and output.exists() and (output.is_symlink() or any(output.iterdir())):
        raise BatchError("output directory must be new or empty")

    for share, (_, strategy, declaration, _) in zip(shares, validated, strict=True):
        if declaration is None:
            bind = getattr(strategy, "bind_account", None)
            if bind is not None:
                bind(share)

    instances: list[_PlannedStrategy] = []
    authority = resolve_authority_context(
        config, providers, base_dir, cache if cache is not None else resolve_cache_root()
    )
    admission_cache.authority = authority
    stage_statuses: dict[str, str] = _tracker["stage_statuses"] if _tracker is not None else {}
    if prepare_only and _tracker is not None:
        _tracker["admission"] = admission_cache
        _tracker["current"] = "calendar-planning"
        _tracker["in_admission"] = True
    report(progress, "planning")
    with TemporaryDirectory(prefix="joseph-batch-") as temp, ExitStack() as replay_scope:
        enter_settlement_reads(replay_scope, config)
        pinned_work = Path(temp) / "pinned"
        if config.dal.revisions.get(CALENDAR):
            _prepare_pinned_calendar(
                config,
                validated,
                providers,
                admission_cache,
                work_dir=pinned_work,
                base_dir=base_dir,
                timers=timer_sets.keys(),
            )
        for klass, strategy, declaration, settings in validated:
            security = security_admissions.get(id(strategy))
            planning: list[dict[str, Any]] = []
            expiry_schedule: dict[date, tuple[bool, datetime | None]] = {}
            timer_calendar: dict[date, tuple[bool, datetime | None]] | None = (
                {} if id(strategy) in timer_sets else None
            )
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
                        security=security,
                        timer_calendar=timer_calendar,
                        daily_close=settings.timing == "next_close"
                        or (
                            settings.timing == "next_open"
                            and declaration is not None
                            and declaration.clock == FUTURE_BAR
                        ),
                    )
                except BatchError:
                    raise
                except Exception as exc:
                    raise BatchError(f"calendar planning failed for {klass}") from exc
            declaration = declaration_with_lookback(declaration, security)
            try:
                demands: dict[str, set[CoverageCell]] = {}
                cells = (
                    _demand_cells(strategy, start, end)
                    if security is None
                    else demand_cells(strategy, security, start, end)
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
                    and security is None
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
                minute_interval = FUTURE_BAR_MINUTE_INTERVAL
                interval_warnings: list[dict[str, Any]] = []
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
                            weights=True,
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
                    products, sessions, history = planning_scope(strategy, security, config)
                    if uses_selector:
                        bind_minute_clock(
                            config,
                            strategy,
                            declaration,
                            strategy_cells,
                            demands,
                            history,
                            instance_id=config.strategies[len(instances)].id,
                            state=admission_cache,
                            universe_plugins=universe_plugins,
                            expiry_schedule=expiry_schedule,
                            work_dir=Path(temp) / "bind-clock" / str(len(instances)),
                            provenance=planning,
                        )
                    if settings.timing == "next_open":
                        _, clock_admission = admission_cache.admit_cached(
                            declaration.clock,
                            strategy_cells[declaration.clock],
                            work_dir=Path(temp) / "clock" / str(len(instances)),
                            cache_dir=cache,
                            context=admission_cache.bar_context(
                                strategy_cells[declaration.clock], history
                            ),
                        )
                        daily_clock = _is_daily_clock_stream(clock_admission, declaration.clock)
                        if security is None and EXECUTION_TERMS in config.dal.sources:
                            if daily_clock and declaration.clock != FUTURE_BAR:
                                raise BatchError(
                                    "futures execution requires an intraday clock for next_open"
                                )
                            if declaration.clock == FUTURE_BAR and not daily_clock:
                                raise BatchError(
                                    "daily next_open requires a daily future-bar clock"
                                )
                    if security is None and (daily_clock or settings.timing == "next_close"):
                        from joseph_mini.daily_futures import plan_execution_inputs

                        plan_execution_inputs(
                            config, strategy, products, sessions, uses_selector, demands
                        )
                    minute_interval = framework_minute_interval(declaration.clock, strategy_cells)
                    framework_minutes: list[CoverageCell] = []
                    research_clocks: dict[date, datetime] = {}
                    if (
                        uses_selector
                        and config.dal.research_futures_catalog
                        and config.dal.manifest is not None
                    ):
                        clock_cells = strategy_cells[declaration.clock]
                        _, clock_result = admission_cache.admit_cached(
                            declaration.clock,
                            clock_cells,
                            work_dir=Path(temp) / "research-clock" / str(len(instances)),
                            cache_dir=cache,
                            context=admission_cache.bar_context(clock_cells, history),
                        )
                        with closing(
                            _merged_events(declaration.clock, clock_result, clock_cells)
                        ) as stream:
                            for stamp, row in stream:
                                if isinstance(row, Mapping):
                                    day = _record_date(row.get("day"))
                                    if day in sessions and stamp.utcoffset() is not None:
                                        research_clocks[day] = min(
                                            research_clocks.get(day, stamp), stamp
                                        )
                        for session in sessions:
                            if session not in research_clocks:
                                raise BatchError(
                                    f"missing decision clock for research catalog on {session}"
                                )
                        # Only declared warmup dates may use the first decision's clock.
                        if sessions:
                            first_session = sessions[0]
                            for warmup_day in getattr(strategy, "warmup_dates", ()):
                                if warmup_day < first_session:
                                    research_clocks[warmup_day] = research_clocks[first_session]
                    framework_history = history
                    fixed_minute = (
                        not uses_selector
                        and security is None
                        and config.dal.manifest is not None
                        and EXECUTION_TERMS in config.dal.sources
                        and declaration.clock == FUTURE_BAR_MINUTE
                    )
                    if fixed_minute or (
                        uses_selector
                        and isinstance(strategy, FuturesHost)
                        and declaration.clock != CONTRACT_DAY
                        and not any(
                            getattr(child, "selection_history", False)
                            for child in strategy.children.values()
                        )
                    ):
                        # Declared signal warmup remains in strategy_cells. Framework
                        # execution history includes the prior session so the
                        # replay can verify the first resolved contract's product.
                        first = history.index(sessions[0]) if sessions else len(history)
                        framework_history = history[max(0, first - 1) :]
                    for product in products:
                        for cell in _framework_cells(
                            framework_history,
                            ()
                            if uses_selector
                            or daily_clock
                            or security is not None
                            or settings.timing == "next_close"
                            else sessions,
                            product,
                            minute_interval,
                        ):
                            if (
                                security is None
                                and EXECUTION_TERMS in config.dal.sources
                                and not uses_selector
                                and (
                                    cell.capability_id == CONTRACT_DAY
                                    or (
                                        config.dal.manifest is not None
                                        and cell.capability_id == FUTURE_BAR_MINUTE
                                    )
                                )
                            ):
                                for symbol in _instruments(strategy):
                                    physical = CoverageCell(
                                        cell.capability_id, cell.day, symbol, cell.interval
                                    )
                                    demands.setdefault(cell.capability_id, set()).add(physical)
                                    if physical.interval is not None:
                                        framework_minutes.append(physical)
                                continue
                            if (
                                uses_selector
                                and (
                                    config.dal.manifest is not None
                                    or admission_cache.minute_bindings.get(
                                        config.strategies[len(instances)].id
                                    )
                                )
                                and cell.capability_id == CONTRACT_DAY
                                and cell.day is not None
                            ):
                                roster = admission_cache.catalog_roster(
                                    cell.day,
                                    (product,),
                                    work_dir=Path(temp) / "plan-catalog" / cell.day.isoformat(),
                                    cache_dir=cache,
                                    cutoff=_research_roster_cutoff(
                                        research_clocks,
                                        cell.day,
                                        config.dal.research_futures_catalog,
                                    ),
                                ).get(product, set())
                                for symbol in sorted(roster):
                                    demands.setdefault(CONTRACT_DAY, set()).add(
                                        CoverageCell(CONTRACT_DAY, cell.day, symbol)
                                    )
                                continue
                            demands.setdefault(cell.capability_id, set()).add(cell)
                            if cell.interval is not None:
                                framework_minutes.append(cell)
                    if mismatch := minute_interval_warning(
                        declaration.clock, strategy_cells, framework_minutes, klass
                    ):
                        interval_warnings.append(mismatch)
                        print(
                            f"joseph batch: warning: {mismatch['code']} for {klass}: "
                            + json.dumps(mismatch["demands"], sort_keys=True),
                            file=sys.stderr,
                        )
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
                    security,
                    minute_interval,
                    interval_warnings,
                    timer_calendar,
                    timer_sets.get(id(strategy)),
                    bound_minute_open=(
                        settings.timing == "next_open"
                        and config.strategies[len(instances)].id in admission_cache.minute_bindings
                    ),
                )
            )

        stage_order = ["calendar-planning"]
        if config.dal.revisions.keys() - {FUTURE_CONTRACT_AUTHORITY}:
            stage_order.append("pinned-admission")
        if not pinned and FUTURE_CONTRACT_AUTHORITY in config.dal.sources:
            stage_order.append("window-admission")
        stage_order.extend(["decision-clock", "demand-admission", "execution-cost-admission"])
        enumerable_needed = any(
            instance.uses_selector and not _has_selector_evidence(instance.strategy)
            for instance in instances
        )
        observation_needed = any(_dynamic_observation_instance(instance) for instance in instances)
        if prepare_only and enumerable_needed:
            stage_order.append("enumerable-admission")
        if prepare_only and observation_needed:
            stage_order.append("observation-admission")
        stage_statuses["calendar-planning"] = (
            "completed"
            if any(getattr(i.strategy, "planning", "none") == "calendar" for i in instances)
            else "skipped"
        )
        if prepare_only and _tracker is not None:
            _tracker["stage_order"] = stage_order
            _tracker["instances"] = instances
            _tracker["current"] = "pinned-admission"

        weight_sessions: dict[str | None, tuple[date, ...]] = {}
        for account_id, instance in zip(bindings, instances, strict=True):
            if instance.declaration is not None:
                sessions = tuple(
                    sorted(set(strategy_sessions(instance.strategy, instance.security)))
                )
                if weight_sessions.setdefault(account_id, sessions) != sessions:
                    raise BatchError(
                        "weight strategies sharing an account require the same trading sessions"
                    )

        # Fixed daily weights need terms to bind framework days to physical bars.
        # Diagnose the missing source before admitting product-keyed fallback demands.
        if EXECUTION_TERMS not in config.dal.sources and any(
            instance.security is None
            and instance.declaration is not None
            and instance.declaration.clock == FUTURE_BAR
            and instance.settings.timing == "next_close"
            and not instance.uses_selector
            and len(_instruments(instance.strategy)) == 1
            for instance in instances
        ):
            if prepare_only and _tracker is not None:
                _tracker["current"] = "execution-cost-admission"
            raise BatchError(FUTURES_COSTS_MIGRATION_ERROR)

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
        stage_statuses["pinned-admission"] = "completed"
        if prepare_only and _tracker is not None:
            _tracker["current"] = "window-admission"
        if not pinned and FUTURE_CONTRACT_AUTHORITY in config.dal.sources:
            assert cache is not None
            _prepare_window_admissions(
                admission_cache,
                instances,
                universe_plugins,
                work_dir=Path(temp) / "window",
            )
        stage_statuses["window-admission"] = "completed"
        if prepare_only and _tracker is not None:
            _tracker["current"] = "demand-admission"

        if output is not None:
            try:
                reserve_output(output)
            except (FileExistsError, ValueError) as exc:
                raise BatchError("output directory must be new or empty") from exc
        run_id = uuid4().hex if ownership_audit else None
        sources: dict[str, ReplaySource] = {}

        def recorder(key: str) -> Callable[[str, object, object], None]:
            def capture(owner: str, days: object, initial: object) -> None:
                if run_id is None or key in sources:
                    raise BatchError("invalid replay source")
                sources[key] = ReplaySource(run_id, owner, key, days, initial)

            return capture

        published: list[BatchInstanceResult] = []
        pending_weights: list[tuple[int, Any, Any]] = []
        timer_hosts: dict[int, WeightTimers] = {}
        # Each instance is budgeted within its own account.
        prepare_minutes: list[_WeightInputs] = []
        prepare_daily: list[_WeightInputs] = []
        prepared = []
        for index, instance in enumerate(instances, start=1):
            strategy = instance.strategy
            declaration = instance.declaration
            instance_id = config.strategies[index - 1].id
            events: dict[str, Sequence[Any]] = {}
            admitted_inputs: dict[str, PreflightResult] = {}
            provenance = list(instance.planning)
            if instance.security is not None:
                provenance.extend(instance.security.provenance)
            if authority_provenance is not None:
                provenance.append(authority_provenance)
            planning_history = (
                *getattr(strategy, "warmup_dates", ()),
                *getattr(strategy, "sessions", ()),
            )
            for demand_index, (capability, cells) in enumerate(sorted(instance.demands.items())):
                if declaration is not None and capability in admission_cache.windows:
                    continue
                demand_context = _bar_demand_context(
                    admission_cache,
                    cells,
                    planning_history,
                    getattr(strategy, "timezone", "Asia/Shanghai"),
                )
                provider, admitted = admission_cache.admit_cached(
                    capability,
                    cells,
                    work_dir=Path(temp) / "replay" / instance_id / str(demand_index),
                    cache_dir=cache,
                    allow_manifest_subset=instance.uses_selector,
                    context=demand_context,
                )
                if (
                    instance.security is not None
                    and declaration is not None
                    and capability == declaration.clock
                ):
                    source = _provenance(capability, provider, admitted)
                    admitted_inputs[capability] = admitted
                    if not prepare_only or instance.security.manifest_mode:
                        with closing(stream := _merged_events(capability, admitted)):
                            events[capability] = daily_at_close_rows(stream)
                        if prepare_only:
                            instance.security.load(strategy, events, capability)
                elif declaration is None:
                    if prepare_only:
                        source = _provenance(capability, provider, admitted)
                    else:
                        decoded, source = _decode(capability, provider, admitted)
                        with closing(decoded):
                            events[capability] = list(decoded)
                else:
                    source = _read_provenance(capability, provider, admitted, admission_cache)
                    admitted_inputs[capability] = admitted
                provenance.append(source)
            if prepare_only:
                collect_prepared_execution_inputs(
                    instance, admitted_inputs, admission_cache, prepare_daily, prepare_minutes
                )
            if not prepare_only:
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
                    security=instance.security is not None,
                    planned=instance,
                    margin_class=accounts[bindings[index - 1]].margin_class,
                )
                prepared.append(
                    (instance_id, instance, events, admitted_inputs, provenance, cost_inputs)
                )
            report(progress, "admission", index, len(instances))

        stage_statuses["decision-clock"] = (
            "completed" if any(i.declaration is not None for i in instances) else "skipped"
        )
        stage_statuses["demand-admission"] = "completed"
        prepare_costs: dict[int, CostInputs] = {}
        if prepare_only:
            if _tracker is not None:
                _tracker["current"] = "execution-cost-admission"
            for index, instance in enumerate(instances):
                prepare_costs[index] = _execution_cost_inputs(
                    config,
                    instance.strategy,
                    start,
                    end,
                    providers,
                    admission_cache,
                    work_dir=Path(temp) / "replay" / config.strategies[index].id / "cost-inputs",
                    cache_dir=cache,
                    manifests=manifests,
                    base_dir=base_dir,
                    provenance=[],
                    security=instance.security is not None,
                    planned=instance,
                    margin_class=accounts[bindings[index]].margin_class,
                )
        stage_statuses["execution-cost-admission"] = (
            "completed"
            if any(
                cap == EXECUTION_COSTS or cap == EXECUTION_TERMS
                for cap, _, _ in admission_cache.admitted_results
            )
            else "skipped"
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

        if prepare_only:
            if _tracker is not None:
                _tracker["current"] = "enumerable-admission"
            for index, instance in enumerate(instances):
                if not instance.uses_selector:
                    continue
                strategy, entry = instance.strategy, config.strategies[index]
                if _has_selector_evidence(strategy):
                    terms = prepare_costs.get(index)
                    prepare_declared_minutes(instance, terms, entry.prepare_coverage)
                    continue
                session_days, calendar = replay_calendar(strategy, instance.security)
                previous = [
                    calendar[i - 1] for i, day in enumerate(calendar) if i and day in session_days
                ]
                catalog_cells = _selector_catalog_cells(
                    strategy, config, universe_plugins, previous
                )
                if catalog_cells and not config.dal.research_futures_catalog:
                    admission_cache.admit_cached(
                        FUTURE_CONTRACT_CATALOG,
                        catalog_cells,
                        work_dir=Path(temp) / "prepare" / str(index) / "catalog",
                        cache_dir=cache,
                        allow_manifest_subset=True,
                    )
                if (
                    instance.security is not None
                    or instance.settings.timing != "same_close"
                    or config.dal.manifest is not None
                    or admission_cache.minute_bindings.get(entry.id)
                ):
                    continue
                if minute_cells := _future_bar_minute_cells(
                    strategy, session_days, interval=instance.minute_interval
                ):
                    admission_cache.admit_cached(
                        FUTURE_BAR_MINUTE,
                        minute_cells,
                        work_dir=Path(temp) / "prepare" / str(index) / "minute",
                        cache_dir=cache,
                        allow_manifest_subset=True,
                        context=admission_cache.bar_context(minute_cells, calendar),
                    )
            stage_statuses["enumerable-admission"] = "completed"
            observation_instances = [
                (index, instance)
                for index, instance in enumerate(instances)
                if _dynamic_observation_instance(instance)
            ]
            if observation_instances and _tracker is not None:
                _tracker["current"] = "observation-admission"
            try:
                raw_cutoffs = _prepare_clock_cutoffs(
                    instances,
                    admission_cache,
                    work_dir=Path(temp) / "prepare" / "clock",
                    cache=cache,
                )
            except SelectorPrepareError as exc:
                stage_statuses["observation-admission"] = exc.stage_status
                raise BatchError(str(exc)) from exc
            except BatchError as exc:
                stage_statuses["observation-admission"] = "unresolved"
                raise BatchError(str(exc)) from exc
            except Exception as exc:
                stage_statuses["observation-admission"] = "failed"
                raise BatchError(f"selector preparation failed: {exc}") from exc
            group_cutoffs: dict[int, dict[date, datetime | None]] = {}
            for index, mapping in raw_cutoffs.items():
                group_cutoffs[index] = {
                    day: min(
                        (
                            stamp
                            for other, stamps in raw_cutoffs.items()
                            for other_day, stamp in stamps.items()
                            if other_day == day
                            and bindings[other] == bindings[index]
                            and stamp is not None
                        ),
                        default=None,
                    )
                    for day in mapping
                }
            for index, instance in observation_instances:
                minute_open = not instance.daily_clock and instance.settings.timing == "next_open"
                try:
                    prepare_selector_coverage(
                        config,
                        instance,
                        instance_id=config.strategies[index].id,
                        prepare_coverage=config.strategies[index].prepare_coverage,
                        day_cutoffs=group_cutoffs.get(index),
                        minute_decisions=raw_cutoffs.get(index) if minute_open else None,
                        work_dir=Path(temp) / "prepare" / str(index) / "selector",
                        admission_cache=admission_cache,
                        universe_plugins=universe_plugins,
                        cache=cache,
                        futures_terms=(
                            prepare_costs.get(index)
                            if isinstance(instance.strategy, FuturesHost)
                            or minute_open
                            or callable(getattr(prepare_costs.get(index), "admit_day", None))
                            else None
                        ),
                    )
                except SelectorPrepareError as exc:
                    stage_statuses["observation-admission"] = exc.stage_status
                    raise BatchError(str(exc)) from exc
                except BatchError as exc:
                    stage_statuses["observation-admission"] = "failed"
                    raise BatchError(str(exc)) from exc
                except Exception as exc:
                    stage_statuses["observation-admission"] = "failed"
                    raise BatchError(f"selector preparation failed: {exc}") from exc
            if observation_instances:
                stage_statuses["observation-admission"] = "completed"
            if any(cap == EXECUTION_TERMS for cap, _, _ in admission_cache.admitted_results):
                stage_statuses["execution-cost-admission"] = "completed"
            if _tracker is not None:
                _tracker["in_admission"] = False
            validate_prepared_daily_execution(config, prepare_daily)
            for inputs in prepare_minutes:
                bar_class, _ = admitted_execution_binding(inputs, FUTURE_BAR_MINUTE, "minute")
                gateway_execution_params(config, bar_class, required=(FUTURE_BAR_MINUTE,))
            return _build_prepare_report(
                config=config,
                start=start,
                end=end,
                admission_cache=admission_cache,
                instances=instances,
                stage_order=stage_order,
                stage_statuses=stage_statuses,
                current_stage=None,
            )

        # Only active allocation can redistribute idle balance, and only among the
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
            (len(strategy_sessions(i.strategy, i.security)) for i in instances),
        )
        for instance_id, instance, events, admitted_inputs, provenance, cost_inputs in prepared:
            index = len(published)
            share = shares[index]
            account = accounts[bindings[index]]
            klass, strategy = instance.klass, instance.strategy
            declaration = instance.declaration
            extra: dict[str, Any] = {}
            timer_fields: dict[str, Any] = {}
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
                        admission_state=admission_cache,
                        minute_bindings=admission_cache.minute_bindings.get(instance_id, {}),
                        fixed_daily_symbols=(
                            frozenset(_instruments(strategy))
                            if instance.security is None
                            and not instance.uses_selector
                            and instance.settings.timing == "next_close"
                            and declaration.clock == FUTURE_BAR
                            else frozenset()
                        ),
                        settled_open=(
                            instance.security is None
                            and instance.settings.timing == "next_open"
                            and declaration.clock == FUTURE_BAR
                            and EXECUTION_TERMS in config.dal.sources
                        ),
                        daily_clock=instance.daily_clock,
                        security=instance.security,
                        minute_interval=instance.minute_interval,
                    )
                    if instance.security is not None:
                        instance.security.load(strategy, events, declaration.clock)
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
                    weight_timers = None
                    if instance.timers is not None:
                        assert config.trading_sessions is not None
                        assert instance.timer_calendar is not None
                        spot_cells = instance.strategy_cells.get(SPOT_BAR_MINUTE, set())
                        spot_rows: list[Any] = []
                        if spot_cells:
                            with closing(
                                spot_stream := _weight_events(
                                    weight_inputs, SPOT_BAR_MINUTE, spot_cells
                                )
                            ):
                                spot_rows = [row for _, row in spot_stream]
                        weight_timers = WeightTimers(
                            strategy,
                            instance.timers.subscriptions,
                            config.trading_sessions.template(),
                            instance.timer_calendar,
                            instance.minute_interval or 1,
                            spot_rows=spot_rows,
                            spot_intervals={cell.interval for cell in spot_cells if cell.interval},
                            spot_symbols={cell.symbol for cell in spot_cells if cell.symbol},
                        )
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
                        timers=weight_timers,
                        warnings=instance.warnings,
                        **({"capture": recorder(instance_id)} if run_id is not None else {}),
                    )
                    if weight_timers is not None:
                        timer_hosts[len(published)] = weight_timers
                    pending_weights.append((len(published), worker, strategy))
                    days = ()
                else:
                    timers = None
                    if instance.timers is not None:
                        assert config.trading_sessions is not None
                        assert instance.timer_calendar is not None
                        timers = TimerHost(
                            strategy,
                            instance.timers.subscriptions,
                            config.trading_sessions.template(),
                            instance.timer_calendar,
                            events.get(TIMER_BARS, ()),
                            {
                                cell.interval
                                for cell in instance.strategy_cells.get(TIMER_BARS, ())
                                if cell.interval is not None
                            },
                            spot_rows=events.get(SPOT_BAR_MINUTE, ()),
                            spot_intervals={
                                cell.interval
                                for cell in instance.strategy_cells.get(SPOT_BAR_MINUTE, ())
                                if cell.interval is not None
                            },
                            spot_symbols={
                                cell.symbol
                                for cell in instance.strategy_cells.get(SPOT_BAR_MINUTE, ())
                                if cell.symbol is not None
                            },
                        )
                    instance.warnings.append({"code": "execution_source_continuity_unverified"})
                    days = _replay(
                        config,
                        cast(_DirectStrategy, strategy),
                        events,
                        share,
                        cost_inputs,
                        instance.settings,
                        account,
                        replay,
                        timers,
                        instance.expiry_schedule,
                        **({"capture": recorder(instance_id)} if run_id is not None else {}),
                    )
                    if timers is not None:
                        timer_fields["decisions_recorded"] = True
                        timer_fields["decisions"] = timers.decisions
                        instance.warnings.extend(timers.warnings)
            except BatchError:
                raise
            except Exception as exc:
                raise BatchError(f"replay failed for {instance_id}") from exc
            if config.dal.research_inputs is not None:
                instance.warnings.append(config.dal.research_inputs.warning())
            fields = result_fields(strategy, instance.security)
            execution_time = config.trading_gateway.params.get("fill_timing")
            if instance.security is not None and execution_time in ("next_open", "next_close"):
                default_policy = (
                    "sell_then_buy" if execution_time == "next_open" else "sell_and_buy"
                )
                policy = account.funding_policy or default_policy
                fields["identity"] = {
                    **fields["identity"],
                    "funding_policy": policy,
                    "resize_cash_buys": account.resize_cash_buys,
                    "same_open_net_sale_reuse_assumed": execution_time == "next_open"
                    and policy == "sell_then_buy",
                    "same_close_net_sale_reuse_assumed": execution_time == "next_close"
                    and policy == "sell_then_buy",
                }
            published.append(
                BatchInstanceResult(
                    instance_id,
                    klass,
                    days,
                    provenance,
                    instance.settings.timing,
                    None
                    if instance.settings.timing is None
                    else instance.settings.timing == "same_close",
                    planning=instance.planning,
                    **{
                        **fields,
                        "decisions": list(strategy.decisions)
                        if hasattr(strategy, "decisions")
                        else [],
                        **timer_fields,
                    },
                    split_trace=instance.execution is not None
                    and "split" in instance.execution.features,
                    warnings=instance.warnings,
                    timers=_timer_record(instance.timers),
                    **extra,
                )
            )
            if declaration is None and run_id is not None:
                published[-1] = replace(published[-1], source=sources.pop(instance_id, None))
        scheduled: dict[int, date] = {}

        def advance(index: int, worker: Any, strategy: Any, allocation: Any = None) -> None:
            try:
                day = worker.send(allocation)
            except StopIteration as completed:
                scheduled.pop(index, None)
                days, replay, initial_days = completed.value
                execution_days = (*initial_days, *days)
                declaration = instances[index].declaration
                assert declaration is not None
                published[index] = replace(
                    published[index],
                    days=days,
                    initial_days=initial_days,
                    logical_orders=tuple(
                        {
                            item.logical_order_id: item
                            for _, result in execution_days
                            for item in result.logical_orders
                        }.values()
                    ),
                    remainders=tuple(
                        item for _, result in execution_days for item in result.remainders
                    ),
                    physical_logical_ids={
                        key: value
                        for _, result in execution_days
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
                    decisions=replay.recorded_decisions
                    if instances[index].security is not None
                    else timer_hosts[index].decisions
                    if index in timer_hosts
                    else list(strategy.decisions)
                    if hasattr(strategy, "decisions")
                    else [],
                    decisions_recorded=index in timer_hosts or published[index].decisions_recorded,
                )
                if run_id is not None:
                    current = published[index]
                    published[index] = replace(
                        current, source=sources.pop(current.instance_id, None)
                    )
                if index in timer_hosts:
                    instances[index].warnings.extend(timer_hosts[index].warnings)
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
        result = build_results(
            start,
            end,
            published,
            date_source=date_source,
            configuration=config,
            base_dir=base_dir,
            runtime_config=runtime_config,
            contract_authority=authority_provenance,
            require_source=ownership_audit,
        )
        if run_id is not None and ownership_receipt is not None:
            ownership_receipt(run_id)
        return result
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
        require_source=ownership_audit,
    )
    if run_id is not None and ownership_receipt is not None:
        ownership_receipt(run_id)
    return None
