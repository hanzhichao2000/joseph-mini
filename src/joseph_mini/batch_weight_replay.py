"""Weight strategy day planning and funding-aware replay driver."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from math import isfinite
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

import joseph_exec
from joseph_dal import CoverageCell, parse_selector
from joseph_dal import is_selector as _is_selector

from joseph_mini.as_of import AsOfView, _instant, _trading_day
from joseph_mini.batch_admission import (
    AdmissionState,
    _admit_daily_product_bars,
    _daily_members,
    _DailyProductBars,
    _read_provenance,
    _window,
)
from joseph_mini.batch_admission import (
    selector_manifest_scope as _selector_manifest_scope,
)
from joseph_mini.batch_config import (
    AccountConfig,
    BatchConfig,
    canonical_physical_product,
    is_canonical_product_symbol,
)
from joseph_mini.batch_futures_v2 import _ExecutionMinutes, _HostMemberTerms
from joseph_mini.batch_providers import BatchError
from joseph_mini.batch_replay import (
    EngineDay,
    ExecutionInputGuard,
    ReplayDay,
    ReplayScheduler,
    _record_date,
    create_replay_engine,
    gateway_execution_params,
)
from joseph_mini.batch_universe import _admit_selector_inputs, bound_minute_snapshot
from joseph_mini.batch_universe import (
    fixed_catalog_products as _fixed_catalog_products,
)
from joseph_mini.batch_universe import has_selector_evidence as _has_selector_evidence
from joseph_mini.batch_universe import instruments as _instruments
from joseph_mini.batch_weight_decisions import _cells_on, _WeightInputs, _window_days
from joseph_mini.capabilities import (
    EXECUTION_TERMS,
    FUTURE_BAR,
    FUTURE_CONTRACT_CATALOG,
    SPOT_BAR,
    capability_descriptor,
    future_bar_minute_cell,
)
from joseph_mini.daily_futures import _research_daily_cutoff, _research_observation_cutoff
from joseph_mini.daily_securities import (
    plan_security_engine_day,
    prepare_security_reviews,
    replay_calendar,
    security_day_stamp,
    session_capital,
)
from joseph_mini.futures_host import FuturesHost
from joseph_mini.futures_inputs import FuturesInputs
from joseph_mini.futures_plan import FuturesDayPlanner
from joseph_mini.futures_targets import TargetContext
from joseph_mini.futures_terms import FuturesTerms
from joseph_mini.portfolio import (
    EpisodeSizing,
    SessionCapital,
    SettledSizing,
    episode_resize_callback,
    settled_resize_callback,
)
from joseph_mini.settlement_quality import SettlementQuality
from joseph_mini.trading._settled import _SettledDecision
from joseph_mini.trading.day_engine import CostInputs, DayResult, ExpiryExitError, SettledAccount
from joseph_mini.trading.models import Bar, Position
from joseph_mini.trading.position import MarginRate
from joseph_mini.weight_types import (
    CONTRACT_BARS,
    CONTRACT_DAY,
    DailySnapshot,
    ReplayEvidence,
    WeightStrategyError,
    row_day,
)


def _resolve_snapshot(
    replay: FuturesInputs,
    day: date,
    previous_day: date,
    cutoff: datetime,
    selector: str,
    plugin: Any,
    admitted_inputs: Mapping[str, Any],
    options: Mapping[str, Any],
) -> DailySnapshot:
    try:
        return replay.prepare_snapshot(
            day, previous_day, cutoff, selector, plugin, admitted_inputs, options
        )
    except BatchError:
        raise
    except Exception as exc:
        raise BatchError(str(exc)) from exc


def resolve_with_cutoff_fallback(
    day: date,
    zone: Any,
    session_cutoff: datetime | None,
    *,
    uses_selector: bool,
    resolve_at: Callable[[datetime], Any],
    load_day_stamps: Callable[[], Iterable[datetime]],
    provenance: list[Any],
) -> Any:
    """Resolve at the co-bound cutoff, or try midnight then execution-bar minimum cutoff."""
    if session_cutoff is not None:
        return resolve_at(session_cutoff)
    if not uses_selector:
        return None
    sources_before = len(provenance)
    try:
        return resolve_at(datetime.combine(day, time.min, zone))
    except BatchError as early_error:
        del provenance[sources_before:]
        try:
            stamps = tuple(load_day_stamps())
        except BatchError as market_error:
            raise early_error from market_error
        session_cutoff = min(stamps, default=None)
        if session_cutoff is None:
            raise
        return resolve_at(session_cutoff)


# Stable host entry point shared by daily replay and Tick preparation.
admit_selector_inputs = _admit_selector_inputs


def _research_selector_cutoff(
    day: date,
    sessions: Sequence[date],
    warmup_dates: Iterable[date],
    day_cutoffs: Mapping[date, datetime | None] | None,
    timezone_name: str = "Asia/Shanghai",
) -> datetime:
    cutoff = day_cutoffs.get(day) if day_cutoffs is not None else None
    if timezone_name == "Asia/Shanghai" and day in warmup_dates and day < sessions[0]:
        if cutoff is not None and cutoff.utcoffset() is None:
            raise SelectorPrepareError(
                f"invalid decision clock for research catalog on {day}",
                stage_status="unresolved",
            )
        cutoff = _research_daily_cutoff(day, cutoff, warmup=True)
    if cutoff is None or cutoff.utcoffset() is None:
        raise SelectorPrepareError(
            f"missing decision clock for research catalog on {day}",
            stage_status="unresolved",
        )
    return cutoff


def _prepare_clock_cutoffs(
    instances: Sequence[Any],
    admission_cache: AdmissionState,
    *,
    work_dir: Path,
    cache: Path | None,
    prepared: Mapping[int, dict[date, datetime | None]] | None = None,
) -> dict[int, dict[date, datetime | None]]:
    """Read each weight instance's replay clock cutoff per session from admitted clock rows."""
    from joseph_mini.batch import _merged_events

    result: dict[int, dict[date, datetime | None]] = {}
    for index, instance in enumerate(instances):
        if instance.declaration is None or instance.security is not None:
            continue
        # Same preparation, same ordered instances. Preserve each raw clock
        # until the caller groups by account, including days without a stamp.
        if prepared is not None and index in prepared:
            result[index] = prepared[index]
            continue
        strategy = instance.strategy
        days, calendar = replay_calendar(strategy, instance.security)
        clock = instance.declaration.clock
        clock_cells_by_day: dict[date | None, list[CoverageCell]] = {}
        for cell in instance.strategy_cells.get(clock, ()):
            clock_cells_by_day.setdefault(cell.day, []).append(cell)
        # Clock preparation precedes terms binding and sees only declared sources.
        sources = getattr(getattr(admission_cache.config, "dal", None), "sources", {})
        daily_open, daily_close, settled_open = _daily_execution(
            instance.daily_clock,
            instance.settings.timing,
            clock,
            has_terms=EXECUTION_TERMS in (sources or {}),
        )
        per_day: dict[date, datetime | None] = {}
        for day in days:
            day_clock_cells = set(clock_cells_by_day.get(day, ()))
            cutoff: datetime | None = None
            product_clock = (
                (daily_close or settled_open)
                and clock == FUTURE_BAR
                and (
                    settled_open
                    or any(is_canonical_product_symbol(cell.symbol) for cell in day_clock_cells)
                )
            )
            explicit: datetime | None = None
            if product_clock:
                configured = admission_cache.config.decision_cutoffs
                explicit = configured.get(day) if configured is not None else None
                if (
                    explicit is None
                    or explicit.utcoffset() is None
                    or explicit.astimezone(ZoneInfo(strategy.timezone)).date() != day
                ):
                    raise SelectorPrepareError(
                        f"missing or invalid explicit decision cutoff on {day}",
                        stage_status="unresolved",
                    )
            if day_clock_cells:
                try:
                    context = admission_cache.bar_context(day_clock_cells, calendar)
                    if explicit is not None:
                        context = replace(context, cutoff=explicit)
                    if settled_open and any(
                        is_canonical_product_symbol(cell.symbol) for cell in day_clock_cells
                    ):
                        _, clock_admitted, _ = _admit_daily_product_bars(
                            admission_cache,
                            day_clock_cells,
                            calendar,
                            strategy.timezone,
                            work_dir / str(index) / day.isoformat(),
                            cache,
                        )
                    else:
                        _, clock_admitted = admission_cache.admit_cached(
                            clock,
                            day_clock_cells,
                            work_dir=work_dir / str(index) / day.isoformat(),
                            strategy_clock=("cutoff", id(strategy)),
                            cache_dir=cache,
                            allow_manifest_subset=True,
                            context=context,
                        )
                    with closing(stream := _merged_events(clock, clock_admitted, day_clock_cells)):
                        for stamp, row in stream:
                            if isinstance(row, Mapping):
                                if _trading_day(row.get("day"), clock) == day:
                                    if explicit is not None and stamp > explicit:
                                        continue
                                    cutoff = stamp
                                    break
                            elif cutoff is None and not getattr(
                                getattr(getattr(admission_cache, "config", None), "dal", None),
                                "research_futures_catalog",
                                False,
                            ):
                                cutoff = stamp
                except BatchError as exc:
                    raise SelectorPrepareError(str(exc), stage_status="unresolved") from exc
                except Exception as exc:
                    raise SelectorPrepareError(
                        f"clock stream decoding failed on {day}", stage_status="unresolved"
                    ) from exc
            if (
                daily_open
                or daily_close
                or getattr(
                    getattr(getattr(admission_cache, "config", None), "dal", None),
                    "research_futures_catalog",
                    False,
                )
            ) and (cutoff is None or cutoff.utcoffset() is None):
                raise SelectorPrepareError(
                    f"missing daily decision clock on {day}", stage_status="unresolved"
                )
            per_day[day] = explicit if settled_open else cutoff
        result[index] = per_day
    return result


def _daily_execution(
    daily_clock: bool, timing: str | None, clock: str, *, has_terms: bool
) -> tuple[bool, bool, bool]:
    daily_open = bool(daily_clock and timing == "next_open")
    return daily_open, timing == "next_close", daily_open and clock == FUTURE_BAR and has_terms


class BatchDayPlanner:
    """Build daily weight replay plans without touching the engine."""

    def __init__(
        self,
        config: BatchConfig,
        strategy: Any,
        declaration: Any,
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
        decision_timing: str | None,
        execution: joseph_exec.Execution,
        uses_selector: bool,
        expiry_schedule: Mapping[date, tuple[bool, datetime | None]],
        timers: Any = None,
    ) -> None:
        self.config = config
        self.strategy = strategy
        self.declaration = declaration
        self.inputs = inputs
        self.share = share
        self.cost_inputs = cost_inputs
        self.provenance = provenance
        self.instance_id = instance_id
        self.universe_plugins = universe_plugins
        self.providers = providers
        self.work_dir = work_dir
        self.cache = cache
        self.manifests = manifests
        self.base_dir = base_dir
        self.admission_cache = admission_cache
        self.account = account
        self.decision_timing = decision_timing
        self.execution = execution
        self.uses_selector = uses_selector
        self.expiry_schedule = expiry_schedule
        self.timers = timers
        start, end = _window(config)
        self.security = inputs.security
        self.days, self.calendar = replay_calendar(strategy, self.security)
        if not self.days or self.days[0] < start or self.days[-1] > end:
            raise BatchError(
                "a weight strategy needs planned replay days within the configured interval"
            )
        self.daily_open, self.daily_close, self.settled_open = _daily_execution(
            inputs.daily_clock,
            decision_timing,
            declaration.clock,
            has_terms=isinstance(cost_inputs, FuturesTerms),
        )
        self.selection_hooks = uses_selector and _has_selector_evidence(strategy)
        if timers is not None and (self.security is not None or self.selection_hooks):
            raise BatchError(
                "weight timer subscriptions do not support security markets or selection evidence"
            )
        if account.fractional_diagnostic:
            if self.security is not None:
                raise BatchError("daily security requires whole lots")
            if self.daily_open or self.daily_close:
                raise BatchError(f"daily {decision_timing} requires whole lots")
        self.policy = EpisodeSizing(weight_capital)
        self.policy.share(1)
        self.zone = ZoneInfo(strategy.timezone)
        if self.security is None:
            identity = ",".join(
                str(revision.get("revision_id"))
                for entry in provenance
                if entry.get("capability") == CONTRACT_DAY
                for revision in entry.get("revisions", ())
            )
            market = FuturesInputs(
                strategy.products,
                strategy.timezone,
                identity,
                decision_timing=getattr(strategy, "decision_timing", None),
                instance=instance_id,
                settlement_cutoffs=config.settlement_cutoffs,
                session_close=config.session_close,
                bar_interval=inputs.minute_interval,
                margin_class=account.margin_class,
                futures_terms=cost_inputs if isinstance(cost_inputs, FuturesTerms) else None,
                settled_open=self.settled_open,
            )
            self.replay = FuturesDayPlanner(market, self.policy, strategy)
            self.replay.inputs.load({CONTRACT_DAY: inputs.contract_day}, self.calendar)
            self.evidence: ReplayEvidence = self.replay
        else:
            self.evidence = ReplayEvidence()
        self.current_snapshots: dict[date, tuple[DailySnapshot, ...]] = {}
        self.security_reviews: frozenset[date] = frozenset()
        self.initial_security_review: date | None = None
        self.history_view: list[Any] | None = None
        self.history_records: dict[date, list[Any]] = {}
        self.ordered: Any = None

    def prepare(self) -> None:
        self.security_reviews, self.initial_security_review = prepare_security_reviews(
            self.strategy, self.security, self.days, self.calendar
        )
        if self.security is None:
            requested_history = getattr(self.strategy, "selection_history", False)
            if type(requested_history) is not bool or (
                requested_history and not (self.daily_open and self.uses_selector)
            ):
                raise BatchError("selection history requires a daily selector strategy")
            self.history_view = [] if requested_history else None
            if requested_history:
                from joseph_mini.daily_futures import validate_history_clock

                validate_history_clock(
                    self.inputs.strategy_cells[self.declaration.clock], self.calendar
                )
            from joseph_mini import batch as batch_module

            self.ordered = (
                self._settled_ordered_days()
                if self.settled_open
                else batch_module._ordered_weight_days(
                    self.strategy,
                    self.declaration,
                    self.inputs,
                    self.days,
                    self.calendar,
                    keep_views=self.selection_hooks or bool(self.execution.capabilities),
                    selection_history=self.history_view,
                    verify_clock_grid=self.config.verify_clock_grid,
                    timers=self.timers,
                )
            )
            if self.timers is not None:
                self.timers.resolve = self._resolve_timer_symbol
            self.replay.inputs._incremental_bars = True

    def _settled_ordered_days(self) -> Generator[Any, None, None]:
        """Plan one explicit decision clock per session, without calling feedback early."""
        from joseph_mini.batch_weight_decisions import _weight_decisions

        feedback = callable(getattr(self.strategy, "decide_after_settlement", None))
        if feedback and self.selection_hooks:
            raise BatchError("settled feedback does not support strategy selection evidence")
        if self.timers is not None:
            raise BatchError("settled daily decisions do not support timers")
        verified_clock = (
            self._verified_settled_clock() if isinstance(self.strategy, FuturesHost) else None
        )
        cache: dict[date, Any] = {}
        for day in self.days:
            configured = self.config.decision_cutoffs
            stamp = configured.get(day) if configured is not None else None
            if (
                stamp is None
                or stamp.utcoffset() is None
                or stamp.astimezone(self.replay.inputs.zone).date() != day
            ):
                raise BatchError(f"missing or invalid explicit decision cutoff on {day}")
            yield stamp
            views: dict[datetime, AsOfView] = {}
            if day == self.days[-1]:
                yield [], views
                continue
            decision = _weight_decisions(
                self.strategy,
                self.declaration,
                self.inputs,
                day,
                self.calendar,
                stamp,
                cache,
                verified_clock,
                views=views,
                selection_history=self.history_view,
                settled=feedback,
            )
            yield [decision], views

    def _verified_settled_clock(self) -> str:
        """Verify the host's entire declared grid against the admitted revisions."""
        from joseph_dal.preflight import PreflightResult

        from joseph_mini._clock_admission import _admit_incremental_clock
        from joseph_mini.batch_providers import coalesce_scoped_revisions
        from joseph_mini.batch_weight_decisions import _cells_by_day

        try:
            if not self.config.verify_clock_grid:
                raise ValueError("clock grid verification is disabled")
            request = self.strategy.incremental_clock_request()
            if request is None:
                raise ValueError("host did not provide a verifiable clock grid")
            grid, fields = request
            clock = self.declaration.clock
            cells = self.inputs.strategy_cells[clock]
            if set(grid) != cells:
                raise ValueError("clock grid does not cover the declared cells")
            admitted = self.inputs.admitted.get(clock)
            members = admitted.members if isinstance(admitted, _DailyProductBars) else {}
            if admitted is None:
                window = self.inputs.windows[clock]
                members = _daily_members(window, cells)
                revisions = []
                by_day = _cells_by_day(cells)
                for day in sorted(by_day, key=str):
                    _, selected = window.select(by_day.pop(day))
                    revisions.extend(selected.revisions)
                admitted = PreflightResult(
                    coalesce_scoped_revisions(revisions), [], {"revisions": []}
                )
            proof = _admit_incremental_clock(clock, admitted, grid, fields, daily_members=members)
            if members:
                triggers: dict[tuple[date, datetime], dict[str, datetime]] = {}
                for cell, stamp in proof.grid:
                    if cell not in members or cell.day is None or cell.symbol is None:
                        continue
                    close = (self.config.session_close or {}).get(cell.day)
                    settlement = (self.config.settlement_cutoffs or {}).get(cell.day)
                    cutoff = (self.config.decision_cutoffs or {}).get(cell.day)
                    if close == stamp and settlement and cutoff and stamp < settlement <= cutoff:
                        triggers.setdefault((cell.day, cutoff), {})[cell.symbol] = stamp
                self.strategy._settled_clocks = triggers
            return proof.capability
        except (KeyError, TypeError, ValueError) as exc:
            raise BatchError(f"settled futures host clock verification failed: {exc}") from exc

    def _resolve_timer_symbol(self, symbol: str, invocation: Any) -> str | None:
        """The contract a timer symbol names on its day: a product or selector resolves through
        the day's admitted selection, any other symbol is a physical contract."""

        day = invocation.trading_day
        snapshot = self.replay.inputs.snapshot(day)
        at = invocation.boundary
        contract = TargetContext(self.replay.inputs, day, at, snapshot).main(symbol, at)
        if contract is not None:
            return contract
        if symbol in self.replay.inputs.products or (
            snapshot is not None and symbol == snapshot.selector
        ):
            return None
        return symbol

    def _fixed_catalogs(
        self, day: date, previous_day: date, observation_cutoff: datetime | None = None
    ) -> list[tuple[Any, Any]]:
        from joseph_dal.universe_filter import require_filter

        gathered: dict[CoverageCell, Any] = {}

        def gather(cells: set[CoverageCell] | frozenset[CoverageCell]) -> None:
            provider, admitted = self.admission_cache.admit_cached(
                FUTURE_CONTRACT_CATALOG,
                cells,
                work_dir=self.work_dir / day.isoformat() / "catalog",
                cache_dir=self.cache,
                allow_manifest_subset=True,
                context=self.admission_cache.context_for(
                    self.calendar,
                    cutoff=observation_cutoff,
                    instrument_kind="futures",
                )
                if observation_cutoff is not None
                else None,
            )
            entry = _read_provenance(
                FUTURE_CONTRACT_CATALOG, provider, admitted, self.admission_cache
            )
            if observation_cutoff is not None:
                entry["observation_cutoff"] = observation_cutoff.isoformat()
                entry["observation_cutoff_assumption"] = (
                    "research daily availability at 18:00 Asia/Shanghai"
                )
            self.provenance.append(entry)
            for cell in cells:
                if cell in gathered:
                    continue
                gathered[cell] = (
                    _selector_manifest_scope(FUTURE_CONTRACT_CATALOG, provider, admitted, {cell})
                    if FUTURE_CONTRACT_CATALOG in self.manifests
                    else admitted
                )

        for dynamic in filter(_is_selector, _instruments(self.strategy)):
            filter_plugin = require_filter(self.universe_plugins, dynamic)
            name = next(
                key for key, value in self.universe_plugins.items() if value is filter_plugin
            )
            options = self.config.filters.filters.get(name, {}) if self.config.filters else {}
            demand = filter_plugin.expand([dynamic], [previous_day], options)
            gather(demand.items)
        for product in _fixed_catalog_products(self.strategy):
            cell = CoverageCell(FUTURE_CONTRACT_CATALOG, previous_day, product)
            if cell not in gathered:
                gather({cell})
        return list(gathered.items())

    def _resolve_one(
        self,
        day: date,
        previous_day: date,
        cutoff: datetime,
        selector: str,
        catalogs: dict[str, Any],
    ) -> DailySnapshot:
        bound = bound_minute_snapshot(
            self.admission_cache, self.instance_id, day, previous_day, selector, cutoff
        )
        if bound is not None:
            self.replay.inputs.bind_minute_snapshot(bound)
            return bound
        plugin = None
        admitted_inputs: dict[str, Any] = {}
        options: dict[str, Any] = {}
        if _is_selector(selector):
            plugin, admitted_inputs, options, catalog_items = _admit_selector_inputs(
                selector,
                day=day,
                previous_day=previous_day,
                cutoff=cutoff,
                config=self.config,
                instance_id=self.instance_id,
                universe_plugins=self.universe_plugins,
                admission_cache=self.admission_cache,
                work_dir=self.work_dir,
                cache=self.cache,
                manifests=self.manifests,
                calendar=self.calendar,
                expiry_schedule=self.expiry_schedule,
                provenance=self.provenance,
            )
            catalogs[selector] = (admitted_inputs["catalog"], catalog_items)
        elif callable(getattr(self.strategy, "decide_composite", None)):
            try:
                observation_cutoff = _research_observation_cutoff(
                    selector, previous_day, cutoff, self.config.dal.research_inputs
                )
                if observation_cutoff is not None:
                    admitted_inputs["_observation_cutoff"] = observation_cutoff
                admitted_inputs["fixed_catalogs"] = self._fixed_catalogs(
                    day, previous_day, observation_cutoff
                )
            except Exception as exc:
                raise BatchError(
                    f"fixed composite {FUTURE_CONTRACT_CATALOG} admission failed"
                ) from exc
        return _resolve_snapshot(
            self.replay.inputs,
            day,
            previous_day,
            cutoff,
            selector,
            plugin,
            admitted_inputs,
            options,
        )

    def before_day(self, day: date, cutoff: datetime) -> DailySnapshot:
        instruments = _instruments(self.strategy)
        previous_day = _previous_session(self.calendar, day, BatchError)
        provenance_checkpoint = len(self.provenance)
        catalogs: dict[str, Any] = {}
        try:
            with self.replay.inputs.snapshot_transaction():
                resolved = tuple(
                    self._resolve_one(day, previous_day, cutoff, selector, catalogs)
                    for selector in instruments
                )
                if isinstance(self.strategy, FuturesHost) and self.strategy.has_listing_budget:
                    resolved_primary = cast(
                        DailySnapshot, self.strategy.bind_members(resolved, catalogs)
                    )
                    self.replay.inputs.bind_primary(day, resolved_primary)
                elif len(instruments) > 1 and any(item.contract is None for item in resolved):
                    raise BatchError("missing composite instrument resolution")
                else:
                    resolved_primary = resolved[0]
        except Exception:
            del self.provenance[provenance_checkpoint:]
            raise
        self.current_snapshots[day] = resolved
        return resolved_primary

    def execution_bars(
        self,
        day: date,
        contracts: set[str],
        stamped: list[tuple[datetime, Any]],
        *,
        market_loaded: bool,
        member_cutoff: datetime | None = None,
    ) -> _ExecutionMinutes | None:
        from joseph_mini import batch as batch_module

        products = set(self.strategy.products)
        if CONTRACT_BARS in self.inputs.windows and contracts:
            products = {
                str(row["product"])
                for row in self.inputs.contract_day
                if row.get("symbol") in contracts and row.get("product") in self.strategy.products
            }
            known = {
                str(row["symbol"])
                for row in self.inputs.contract_day
                if row.get("symbol") in contracts and row.get("product") in products
            }
            if known != contracts:
                raise BatchError(
                    f"missing {CONTRACT_DAY} for {', '.join(sorted(contracts - known))} on {day}"
                )
        physical = bool(
            self.config.dal.manifest is not None
            or (contracts and self.decision_timing == "next_open")
            or self.admission_cache.minute_bindings.get(self.instance_id)
        )
        cells = _minute_cells(
            day, contracts if physical else products, self.inputs.minute_interval, physical=physical
        )
        missing_cells = cells - self.inputs.cells.get(CONTRACT_BARS, set())
        if contracts and self.decision_timing == "next_open":
            # Clock discovery may already have loaded carried legs.
            present = {row["symbol"] for _, row in stamped if row_day(row) == day}
            missing_cells = {cell for cell in missing_cells if cell.symbol not in present}
        execution = None
        if missing_cells and not market_loaded:
            if CONTRACT_BARS in self.inputs.windows and not contracts:
                with closing(
                    stream := batch_module._weight_events(
                        self.inputs, CONTRACT_BARS, missing_cells, optional=True
                    )
                ):
                    stamped.extend(stream)
                return None
            names = ", ".join(sorted(contracts))
            try:
                admission = self.admission_cache.admit_cached(
                    CONTRACT_BARS,
                    missing_cells,
                    work_dir=self.work_dir / day.isoformat() / "execution-bars",
                    member_minutes=("execute", id(self.cost_inputs.planned), member_cutoff)
                    if member_cutoff is not None
                    and contracts
                    and isinstance(self.cost_inputs, _HostMemberTerms)
                    else None,
                    cache_dir=self.cache,
                    allow_manifest_subset=True,
                    context=self.admission_cache.bar_context(missing_cells, self.calendar),
                )
            except BatchError as exc:
                subject = f" for {names}" if names else ""
                raise BatchError(f"{exc}{subject} on {day}") from exc
            provider, admitted = admission
            source = batch_module._read_provenance(
                CONTRACT_BARS, provider, admitted, self.admission_cache
            )
            if CONTRACT_BARS not in self.manifests or source not in self.provenance:
                self.provenance.append(source)
            # A mixed list cannot prove which admission supplied each opening bar.
            complete = not stamped and missing_cells == cells
            with closing(
                stream := batch_module._merged_events(CONTRACT_BARS, admitted, missing_cells)
            ):
                stamped.extend(stream)
            if (
                complete
                and member_cutoff is not None
                and isinstance(self.cost_inputs, _HostMemberTerms)
            ):
                execution = _ExecutionMinutes(
                    self.cost_inputs.planned, member_cutoff, cells, admission, stamped
                )
        present = {row["symbol"] for _, row in stamped if row_day(row) == day}
        if missing := contracts - present:
            names = ", ".join(sorted(missing))
            raise BatchError(f"missing {CONTRACT_BARS} for {names} on {day}")
        return execution

    def bind_minute_openings(
        self,
        day: date,
        required: set[str],
        stamped: list[tuple[datetime, Any]],
        decision: datetime | None,
        *,
        bind_open: bool = True,
    ) -> None:
        """Use the same physical rows as matching without admitting a second clock."""
        from joseph_mini.batch_futures_v2 import _minute_openings

        if not isinstance(self.cost_inputs, FuturesTerms):
            raise BatchError(f"missing execution terms on {day}")
        interval = self.inputs.minute_interval
        cells = _minute_cells(day, required, interval, physical=True)
        strict = bool(self.inputs.minute_bindings)
        if strict and decision is None:
            raise BatchError(f"missing decision clock on {day}")
        try:
            openings = _minute_openings(
                stamped, cells, interval, {day: decision} if strict and decision else None
            )
            _bind_session_terms(
                self.cost_inputs, day, required, openings, decision, interval, bind_open
            )
        except ValueError as exc:
            raise BatchError(f"execution terms for {sorted(required)} on {day}: {exc}") from exc

    def target_plan(
        self,
        day: date,
        decisions: Any,
        positions: tuple[Position, ...],
        bar_rows: Any,
        unfinished_contracts: frozenset[str],
    ) -> ReplayDay:
        try:
            self.replay.inputs.retain_bar_window(
                day, self.declaration.lookback_sessions, self.calendar, bar_rows
            )
            return self.replay.plan(
                day,
                decisions,
                positions,
                unfinished_contracts=unfinished_contracts,
            )
        except WeightStrategyError as exc:
            raise BatchError(str(exc)) from exc

    def _host_decision(
        self,
        day: date,
        cutoff: datetime,
        positions: tuple[Position, ...],
        unfinished: frozenset[str],
        admitted: set[str],
        windows: Any,
        base: ReplayDay,
        decisions: list[Any],
        bind_views: Callable[[Mapping[datetime, Any]], None],
    ) -> _SettledDecision:
        """Resume the decision iterator only after successful account settlement."""
        from joseph_mini.daily_futures import dynamic_execution_points, selection_day_decisions

        market = self.replay.inputs
        carried = _carried_contracts(positions, unfinished)

        def resolve(account: SettledAccount) -> ReplayDay:
            if (
                account.as_of != market._local(cutoff)
                or account.settled_at != base.settlement_timestamp
            ):
                raise BatchError("unexpected settled account clock")
            # An unsubscribed child must not reuse yesterday's selection claims.
            if self.selection_hooks:
                self.strategy.selector_evidence = {}
            published, views = next(self.ordered)
            decisions.extend(published)
            bind_views({market._local(stamp): view for stamp, view in views.items()})
            if self.selection_hooks:
                try:
                    selection_day_decisions(
                        day,
                        self.calendar,
                        cutoff,
                        self.strategy,
                        market,
                        (published, views),
                        carried,
                        self.current_snapshots,
                    )
                except ValueError as exc:
                    raise BatchError(str(exc)) from exc
            if not any(decision.composite for decision in decisions):
                return base
            selected = _selected_contracts(self.current_snapshots.get(day, ()))
            missing = selected - admitted if self.selection_hooks else set()
            try:
                if missing:
                    # The additional legs have no opening obligations on this trading day.
                    points = dynamic_execution_points(
                        day,
                        missing,
                        self.config,
                        self.providers,
                        self.admission_cache,
                        self.work_dir,
                        self.cache,
                        self.manifests,
                        self.base_dir,
                        self.provenance,
                        daily_close=False,
                        contract_day=False,
                        settled_open=True,
                        windows=windows,
                        clock=self.declaration.clock,
                        opening_symbols=set(),
                    )
                    if isinstance(self.cost_inputs, _HostMemberTerms):
                        self.cost_inputs.admit_day(day, missing, cutoff, opening_symbols=set())
                    market._extend_valuations(
                        day, points, self.declaration.lookback_sessions, self.calendar
                    )
                plan = self.replay._plan(day, decisions, positions, unfinished, settled=base)
                snapshot = market.snapshot(day)
                if not plan.opportunities or (
                    snapshot is not None
                    and snapshot.contract is None
                    and all(
                        (day, i) not in self.replay.opportunity_sizing
                        and quantity == 0
                        and managed == {symbol}
                        for i, (symbol, quantity, managed, _) in enumerate(plan.opportunities)
                    )
                ):
                    return plan
                sizing = SettledSizing()
                self.replay.build_settled_targets(
                    day, cutoff, None, plan, account.net_equity, sizing, decisions[0].composite
                )
                quantity_for = settled_resize_callback(self.replay, plan, day, sizing)
                return replace(
                    plan,
                    opportunities=[
                        (
                            symbol,
                            quantity_for(
                                i,
                                symbol,
                                quantity,
                                bool(account.positions),
                                bool(account.pending_orders),
                                account.net_equity,
                            ),
                            managed,
                            bars,
                        )
                        for i, (symbol, quantity, managed, bars) in enumerate(plan.opportunities)
                    ],
                )
            except WeightStrategyError as exc:
                raise BatchError(str(exc)) from exc

        marks = tuple(
            bar
            for group in base.bars
            for bar in group.values()
            if bar.execution_point == "valuation"
            and bar.symbol in carried
            and market._has_price(day, bar.timestamp, bar.symbol, cutoff)
        )
        return _SettledDecision(resolve, marks)

    def _settled_feedback(
        self, day: date, stamp: datetime, view: AsOfView, plan: ReplayDay, sizing: SettledSizing
    ) -> Any:
        """Replace planning weights only after receiving the settled account."""
        strategy = self.strategy
        products = tuple(strategy.products)
        if len(set(products)) != len(products):
            raise BatchError("settled feedback requires unique products")
        indices = {
            self.replay.opportunity_sizing[(day, index)][0]: index
            for index in range(len(plan.opportunities))
        }
        if set(indices) != set(products) or len(indices) != len(plan.opportunities):
            raise BatchError("settled feedback requires one priced opportunity per product")

        # Execution opportunities may be sorted differently from declared products.
        decision_ids = {
            product: self.replay.context[(day, index)]["decision_id"]
            for product, index in indices.items()
        }

        def on_settled(account: Any) -> None:
            records = getattr(strategy, "decisions", None)
            before = len(records) if isinstance(records, list) else 0
            try:
                targets = list(strategy.decide_after_settlement(stamp, view, account))
                weights: dict[str, float] = {}
                for item in targets:
                    if not isinstance(item, (tuple, list)) or len(item) != 2:
                        raise ValueError("each target must be a (product, weight) pair")
                    product, weight = item
                    if (
                        product not in products
                        or product in weights
                        or type(weight) not in (int, float)
                        or not isfinite(weight)
                    ):
                        raise ValueError("invalid or duplicate product weight")
                    weights[product] = float(weight)
                if set(weights) != set(products):
                    raise ValueError("settled decision must include every product")
            except Exception as exc:
                raise BatchError(f"invalid settled weight decision: {exc}") from exc
            try:
                self.replay.build_settled_targets(
                    day, stamp, weights, plan, account.net_equity, sizing
                )
            except WeightStrategyError as exc:
                raise BatchError(str(exc)) from exc
            records = getattr(strategy, "decisions", None)
            if records is None:
                records = []
                try:
                    strategy.decisions = records
                except (AttributeError, TypeError) as exc:
                    raise BatchError("settled strategy must allow decision records") from exc
            if not isinstance(records, list):
                raise BatchError("settled strategy decisions must be a list")
            if len(records) == before:
                records.extend(
                    {
                        "decision_id": decision_ids[product],
                        "trading_date": day,
                        "timestamp": self.replay.inputs._local(stamp),
                        "symbol": product,
                        "weight": weights[product],
                        "inputs": {},
                    }
                    for product in products
                )
            elif len(records) != before + len(products):
                raise BatchError("settled strategy recorded the wrong number of decisions")
            else:
                recorded_weights: dict[str, float] = {}
                for record in records[before:]:
                    if not isinstance(record, Mapping):
                        raise BatchError("invalid settled decision evidence")
                    symbol, weight = record.get("symbol"), record.get("weight")
                    if (
                        not isinstance(symbol, str)
                        or symbol not in weights
                        or symbol in recorded_weights
                        or record.get("decision_id") != decision_ids[symbol]
                        or record.get("trading_date") != day
                        or record.get("timestamp") != self.replay.inputs._local(stamp)
                        or type(weight) not in (int, float)
                        or weight != weights[symbol]
                    ):
                        raise BatchError("settled decision evidence does not match targets")
                    recorded_weights[symbol] = weight

        return on_settled

    def prepare_futures_day(
        self,
        day: date,
        *,
        positions: tuple[Position, ...],
        unfinished_contracts: frozenset[str],
        decisions: Any,
        bar_rows: Any,
        session_cutoff: datetime | None,
        transfer: float,
        views: dict[datetime, AsOfView],
        finalize: bool,
    ) -> tuple[EngineDay, Any, Any]:
        runtime_policy = deepcopy(self.policy)
        runtime_sizing_inputs = self.replay._sizing_inputs.copy()
        host = self.settled_open and isinstance(self.strategy, FuturesHost)
        if host:
            cutoff = (self.config.decision_cutoffs or {}).get(day)
            close = (self.config.session_close or {}).get(day)
            settlement = (self.config.settlement_cutoffs or {}).get(day)
            if not cutoff or not close or not settlement or not close < settlement <= cutoff:
                raise BatchError(f"invalid settled host clock on {day}")
        if (
            host
            and self.selection_hooks
            and not bar_rows.get(day)
            and not positions
            and not unfinished_contracts
        ):
            assert cutoff and close and settlement
            # Without physical obligations, require the independently verified product close.
            observed = (self.strategy._settled_clocks or {}).get((day, cutoff))
            if not observed or any(stamp != close for stamp in observed.values()):
                raise BatchError(f"incomplete session close bars for {day}")
            self.replay.inputs.retain_bar_window(
                day, self.declaration.lookback_sessions, self.calendar, bar_rows
            )
            self.replay.target_counts[day] = 0
            plan = ReplayDay((), {}, {}, {}, self.replay.inputs._local(settlement))
        else:
            plan = self.target_plan(day, decisions, positions, bar_rows, unfinished_contracts)
        funding_timestamp: datetime | None
        post_times: Sequence[datetime] | None
        post_rates: Mapping[str, MarginRate] | None
        post_resize: Any
        on_settled = None
        if self.daily_close or self.settled_open:
            from joseph_mini.daily_futures import post_close_engine_options

            settled_sizing = SettledSizing() if self.settled_open else None
            options = post_close_engine_options(self.replay, plan, day, settled_sizing)
            funding_timestamp = cast(datetime, options["funding_timestamp"])
            post_times = cast(Sequence[datetime], options["post_settlement_decision_times"])
            post_rates = cast(Mapping[str, MarginRate], options["post_settlement_margin_rates"])
            post_resize = options["post_settlement_resize_target"]
            resize = None
            missing_sizing = {
                index
                for index in range(len(plan.opportunities))
                if (day, index) not in self.replay.opportunity_sizing
            }
            snapshot = self.replay.inputs.snapshot(day)
            exit_only = (
                self.settled_open
                and bool(plan.opportunities)
                and len(missing_sizing) == len(plan.opportunities)
                and snapshot is not None
                and snapshot.contract is None
                and all(
                    quantity == 0 and managed == {symbol}
                    for symbol, quantity, managed, _ in plan.opportunities
                )
            )
            if self.settled_open and missing_sizing and not exit_only:
                raise BatchError("settled opportunity lacks Portfolio sizing")
            if exit_only:
                # A normal-null Universe produces explicit zero targets for held
                # legs; there is no new Portfolio target to size or validate.
                post_resize = None
            if host and not finalize:
                assert cutoff and close
                post_times = (self.replay.inputs._local(cutoff),)
                post_resize = None
                if not plan.bars:
                    funding_timestamp = self.replay.inputs._local(close)
            elif (
                self.settled_open
                and not finalize
                and not exit_only
                and callable(getattr(self.strategy, "decide_after_settlement", None))
            ):
                if session_cutoff is None:
                    raise BatchError("settled feedback requires a decision cutoff")
                view = views.get(self.replay.inputs._local(session_cutoff))
                if view is None:
                    raise BatchError("settled feedback requires its bounded decision view")
                assert settled_sizing is not None
                on_settled = self._settled_feedback(day, session_cutoff, view, plan, settled_sizing)
            elif self.settled_open and not finalize and plan.opportunities and not exit_only:
                if session_cutoff is None or len(decisions) != 1:
                    raise BatchError("settled sizing requires one decision cutoff")
                assert settled_sizing is not None
                composite = decisions[0].composite

                def build_fixed(account: Any) -> None:
                    try:
                        self.replay.build_settled_targets(
                            day,
                            session_cutoff,
                            None,
                            plan,
                            account.net_equity,
                            settled_sizing,
                            composite,
                        )
                    except WeightStrategyError as exc:
                        raise BatchError(str(exc)) from exc

                on_settled = build_fixed
        else:
            funding_timestamp = (
                self.replay.inputs._local(session_cutoff) if session_cutoff else None
            )
            post_times = None
            post_rates = None
            post_resize = None
            resize = episode_resize_callback(
                self.replay,
                plan,
                runtime_policy,
                day,
                self.instance_id,
                runtime_sizing_inputs,
            )
        settlement_cutoffs = (
            self.config.settlement_cutoffs is not None or self.replay.inputs.research
        )
        liquidation_timestamp = (
            max(
                (bar.timestamp for group in plan.bars for bar in group.values()),
                default=None,
            )
            if settlement_cutoffs
            else None
        )
        liquidation_bar_visible = (
            (
                lambda symbol, stamp, day=day: self.replay.inputs._has_price(
                    day, stamp, symbol, self.replay.inputs._aware(stamp)
                )
            )
            if settlement_cutoffs
            else None
        )
        contract_bars: list[Mapping[str, Bar]] | None = None
        if self.settled_open:
            contract_bars = []
            for group in plan.bars:
                opening = {s: bar for s, bar in group.items() if bar.execution_point == "open"}
                if opening:
                    contract_bars.append(opening)
        elif self.daily_open:
            contract_bars = [group for group in plan.bars if next(iter(group.values())).volume > 0]
        # Expiry follows the replay calendar even when the strategy has no targets.
        admission_day = (
            self.calendar[self.calendar.index(day) + 1]
            if self.settled_open and not finalize
            else None
        )
        remaining_rate = None
        if admission_day is not None and post_times:
            cutoff = self.replay.inputs._aware(min(post_times))

            def resolve_remaining(symbol: str) -> MarginRate:
                try:
                    return self.replay.inputs._margin_rates(admission_day, symbol, cutoff)
                except WeightStrategyError as exc:
                    raise BatchError(str(exc)) from exc

            remaining_rate = resolve_remaining
        request = EngineDay(
            trading_date=day,
            plan=plan,
            finalize=finalize,
            next_open=self.decision_timing == "next_open",
            next_close=self.daily_close,
            funded=False,
            decision_bars_to_feed=not (self.daily_open or self.daily_close),
            portfolio_transfer=transfer,
            resize_target=resize,
            post_settlement_resize_target=post_resize,
            funding_timestamp=funding_timestamp,
            admission_day=admission_day,
            remaining_margin_rate=remaining_rate,
            post_settlement_decision_times=post_times,
            on_settled=on_settled,
            post_settlement_margin_rates=post_rates,
            contract_bars=contract_bars,
            margin_rates_update=plan.fill_margin_rates,
            decision_views=views,
            strict_session_order=settlement_cutoffs,
            liquidation_timestamp=liquidation_timestamp,
            liquidation_bar_visible=liquidation_bar_visible,
        )
        return request, runtime_policy, runtime_sizing_inputs


class SelectorPrepareError(BatchError):
    def __init__(self, message: str, *, stage_status: str = "unresolved") -> None:
        super().__init__(message)
        self.stage_status = stage_status


def _previous_session(calendar: tuple[date, ...], day: date, error: type[BatchError]) -> date:
    index = calendar.index(day)
    if index == 0:
        raise error("a weight strategy requires a previous trading session")
    return calendar[index - 1]


def _validate_host_prepare_terms(
    terms: Any, day: date, needed: set[str], cutoffs: Sequence[datetime]
) -> None:
    if not isinstance(terms, FuturesTerms):
        raise SelectorPrepareError("futures host requires admitted execution terms")
    if needed and not cutoffs:
        raise SelectorPrepareError(f"missing selector cutoff on {day}")
    for contract in sorted(needed):
        try:
            terms.validate(day, contract, min(cutoffs))
        except ValueError as exc:
            raise SelectorPrepareError(
                f"execution terms validation failed for {contract} on {day}: {exc}"
            ) from exc


def _requires_open(strategy: Any, day: date, first: date, bound: bool) -> bool:
    return day != first or bound or isinstance(strategy, FuturesHost)


def _bind_session_terms(
    terms: FuturesTerms,
    day: date,
    needed: set[str],
    openings: Mapping[tuple[date, str], datetime],
    decision: datetime | None,
    interval: int,
    bind_open: bool,
) -> dict[str, date]:
    """Apply identical visibility limits in preflight and replay."""
    from joseph_mini.batch_futures_v2 import _SessionGroupTerms

    if isinstance(terms, _SessionGroupTerms):
        terms.admit_session(day, needed, openings if bind_open else {})
    elif bind_open:
        terms.bind_opening_cutoffs(openings)
    maturities = {}
    for name in sorted(needed):
        opening = openings[day, name]
        at = opening
        if decision is not None:
            # No overnight order on a plain first session. If the first decision
            # is later, the first bar close still triggers an economic update.
            first_end = opening + timedelta(minutes=interval)
            if not bind_open and first_end < decision:
                at = first_end
        maturity = terms.validate(day, name, at)["maturity_date"]
        maturities[name] = maturity if type(maturity) is date else date.fromisoformat(maturity)
    return maturities


def _selected_contracts(snapshots: Iterable[DailySnapshot]) -> set[str]:
    return {item.contract for item in snapshots if item.contract is not None}


def _minute_cells(
    day: date, symbols: Iterable[str], interval: int, *, physical: bool
) -> set[CoverageCell]:
    cell = CoverageCell if physical else future_bar_minute_cell
    return {cell(CONTRACT_BARS, day, symbol, interval) for symbol in symbols}


def _execution_contracts(
    strategy: Any,
    selected: set[str],
    carried: set[str],
    declared: Sequence[str] = (),
    *,
    settled_open: bool = False,
) -> tuple[set[str], set[str] | None]:
    """Return physical demand and any settled opening subset, including empty carry."""
    fixed = {name for name in _instruments(strategy) if not _is_selector(name)}
    return selected | fixed | carried | set(declared), carried if settled_open else None


def _prepare_bound_minutes(
    instance: Any,
    state: AdmissionState,
    work_dir: Path,
    cache: Path | None,
    terms: FuturesTerms,
    day: date,
    decision: datetime | None,
    selected: set[str],
    declared: Sequence[str],
    maturities: dict[str, date],
    *,
    bind_open: bool = True,
) -> None:
    """Retain only replay selections through their admitted expiry, never warmup legs."""
    from joseph_mini.batch_futures_v2 import _host_opening_cutoffs

    possible = {name for name, maturity in maturities.items() if day <= maturity} - selected
    needed, _ = _execution_contracts(instance.strategy, selected, possible, declared)
    if not needed:
        return
    strict = getattr(instance, "bound_minute_open", False)
    if strict and decision is None:
        raise SelectorPrepareError(f"missing decision clock on {day}")
    try:
        openings = _host_opening_cutoffs(
            instance,
            state,
            work_dir,
            cache,
            {day},
            {day: needed},
            decisions={day: decision} if strict and decision else None,
        )
        verified = _bind_session_terms(
            terms, day, needed, openings, decision, instance.minute_interval, bind_open
        )
        maturities.update({name: verified[name] for name in selected | possible})
    except (BatchError, ValueError) as exc:
        raise SelectorPrepareError(
            f"execution coverage on {day}: selected {sorted(selected)}, "
            f"possible carry {sorted(possible)}, declared {sorted(declared)}: {exc}"
        ) from exc


def _validate_coverage_products(products: Sequence[str], prepare_coverage: Sequence[str]) -> None:
    for symbol in prepare_coverage:
        product = canonical_physical_product(symbol)
        if product is None or product not in products:
            raise SelectorPrepareError(
                f"prepare_coverage contract {symbol} is outside prepared product scope",
                stage_status="unresolved",
            )


def prepare_declared_minutes(instance: Any, terms: Any, declared: Sequence[str]) -> None:
    """Strategy evidence is runtime-only. Check fixed and declared legs without calling it."""
    from joseph_mini.batch_futures_v2 import _SessionGroupTerms

    if not isinstance(terms, _SessionGroupTerms):
        return
    _validate_coverage_products(instance.strategy.products, declared)
    first = min(terms.cutoffs, default=None)
    if first is None:
        return
    for day, decision in terms.cutoffs.items():
        _prepare_bound_minutes(
            instance,
            terms.state,
            terms.work_dir / day.isoformat(),
            terms.cache_dir,
            terms,
            day,
            decision,
            set(),
            declared,
            {},
            bind_open=_requires_open(instance.strategy, day, first, instance.bound_minute_open),
        )


def prepare_selector_coverage(
    config: BatchConfig,
    instance: Any,
    *,
    instance_id: str,
    prepare_coverage: Sequence[str] = (),
    day_cutoffs: Mapping[date, datetime | None] | None = None,
    minute_decisions: Mapping[date, datetime | None] | None = None,
    work_dir: Path,
    admission_cache: AdmissionState,
    universe_plugins: Mapping[str, Any],
    cache: Path | None,
    futures_terms: Any = None,
) -> None:
    """Admit T-1 catalog/observations and call DAL resolve per replay day without decisions."""
    from joseph_mini.batch import _merged_events
    from joseph_mini.daily_futures import (
        OPEN_CAPABILITY,
        history_positions,
        validate_history_clock,
    )

    strategy = instance.strategy
    declaration = instance.declaration
    if declaration is None:
        raise SelectorPrepareError("selector preparation requires a weight declaration")
    days, calendar = replay_calendar(strategy, instance.security)
    if not days:
        raise SelectorPrepareError("selector preparation has no replay sessions")
    selectors = tuple(item for item in _instruments(strategy) if _is_selector(item))
    if not selectors:
        return
    products = tuple(getattr(strategy, "products", ()) or ())
    do_t_catalog_check = bool(products) and all(
        is_canonical_product_symbol(product) for product in products
    )
    _validate_coverage_products(products, prepare_coverage)

    local_replay = FuturesInputs(
        products,
        strategy.timezone,
        instance_id,
        instance=instance_id,
        settlement_cutoffs=config.settlement_cutoffs,
        session_close=config.session_close,
    )
    local_provenance: list[dict[str, Any]] = []
    earlier_traded: set[str] = set()
    maturities: dict[str, date] = {}
    daily_open, daily_close, settled_open = _daily_execution(
        instance.daily_clock,
        instance.settings.timing,
        declaration.clock,
        has_terms=isinstance(futures_terms, FuturesTerms),
    )
    is_physical_path = daily_open or daily_close
    roster_products = (
        products
        if do_t_catalog_check
        else tuple(dict.fromkeys(parse_selector(selector)[0] for selector in selectors))
    )
    work_root = work_dir / instance_id

    reads_history = (
        getattr(strategy, "selection_history", False) is True
        and is_physical_path
        and not daily_close
    )
    prepare_days = list(days)
    if reads_history:
        selection_by_day: dict[date, set[str]] = {}
        validate_history_clock(instance.strategy_cells[declaration.clock], calendar)
        window = history_positions(calendar, days[0], declaration.lookback_sessions)
        prepare_days = [calendar[p] for p in window if calendar[p] not in days] + prepare_days

    for day in prepare_days:
        previous_day = _previous_session(calendar, day, SelectorPrepareError)
        if not getattr(config.dal, "research_futures_catalog", False):
            initial_cutoff = day_cutoffs.get(day) if day_cutoffs is not None else None
        else:
            declared = getattr(config, "decision_cutoffs", None)
            research_cutoffs = day_cutoffs
            if day in getattr(strategy, "warmup_dates", ()) and declared and day in declared:
                research_cutoffs = declared
            # The strategy may return a fresh iterator on each access.
            initial_cutoff = _research_selector_cutoff(
                day,
                days,
                getattr(strategy, "warmup_dates", ()),
                research_cutoffs,
                getattr(strategy, "timezone", "Asia/Shanghai"),
            )

        def resolve_at(
            stamp: datetime, day: date = day, previous_day: date = previous_day
        ) -> list[DailySnapshot]:
            resolved = []
            for selector in selectors:
                bound = bound_minute_snapshot(
                    admission_cache, instance_id, day, previous_day, selector, stamp
                )
                if bound is not None:
                    local_replay.bind_minute_snapshot(bound)
                    resolved.append(bound)
                    continue
                plugin, admitted_inputs, options, _ = _admit_selector_inputs(
                    selector,
                    day=day,
                    previous_day=previous_day,
                    cutoff=stamp,
                    config=config,
                    instance_id=instance_id,
                    universe_plugins=universe_plugins,
                    admission_cache=admission_cache,
                    work_dir=work_root,
                    cache=cache,
                    manifests=admission_cache.manifests,
                    calendar=calendar,
                    expiry_schedule=instance.expiry_schedule,
                    provenance=local_provenance,
                )
                snapshot = _resolve_snapshot(
                    local_replay,
                    day,
                    previous_day,
                    stamp,
                    selector,
                    plugin,
                    admitted_inputs,
                    options,
                )
                resolved.append(snapshot)
            return resolved

        def load_day_stamps(day: date = day) -> list[datetime]:
            cells = _minute_cells(day, products, instance.minute_interval, physical=False)
            if not cells:
                return []
            try:
                _, admitted = admission_cache.admit_cached(
                    CONTRACT_BARS,
                    cells,
                    work_dir=work_root / day.isoformat() / "fallback-bars",
                    cache_dir=cache,
                    allow_manifest_subset=True,
                    context=admission_cache.bar_context(cells, calendar),
                )
                with closing(stream := _merged_events(CONTRACT_BARS, admitted, cells)):
                    return [stamp for stamp, row in stream if row_day(row) == day]
            except BatchError:
                raise
            except Exception as exc:
                raise BatchError(str(exc)) from exc

        chosen = resolve_with_cutoff_fallback(
            day,
            local_replay.zone,
            initial_cutoff,
            uses_selector=True,
            resolve_at=resolve_at,
            load_day_stamps=load_day_stamps,
            provenance=local_provenance,
        )
        selected_today = _selected_contracts(chosen)
        if reads_history:
            selection_by_day[day] = selected_today
        if day not in days:
            continue

        roster: dict[str, set[str]] = {}
        member_terms = callable(getattr(futures_terms, "admit_day", None))
        research = getattr(config.dal, "research_futures_catalog", False)
        cutoffs = [snapshot.cutoff for snapshot in chosen]
        if (do_t_catalog_check or is_physical_path) and not member_terms:
            roster_cutoff = min(cutoffs, default=None) if research else None
            try:
                roster = admission_cache.catalog_roster(
                    day,
                    roster_products,
                    work_dir=work_root / day.isoformat() / "t-catalog",
                    cache_dir=cache,
                    cutoff=roster_cutoff,
                )
            except BatchError as exc:
                raise SelectorPrepareError(str(exc), stage_status="unresolved") from exc
            if do_t_catalog_check:
                for origin, contracts in (
                    ("selected", sorted(selected_today)),
                    ("prepare_coverage", prepare_coverage),
                ):
                    for contract in contracts:
                        product = canonical_physical_product(contract) or ""
                        if contract not in roster.get(product, set()):
                            raise SelectorPrepareError(
                                f"{origin} contract {contract} on {day} is not covered by "
                                "T-dated catalog binding"
                            )

        # Selection and funding can be earlier than this instance's first complete bar.
        minute_decision = minute_decisions.get(day) if minute_decisions is not None else None
        if (
            not instance.daily_clock
            and instance.settings.timing == "next_open"
            and not member_terms
            and futures_terms is not None
        ):
            _prepare_bound_minutes(
                instance,
                admission_cache,
                work_root / day.isoformat(),
                cache,
                futures_terms,
                day,
                minute_decision,
                selected_today,
                prepare_coverage,
                maturities,
                bind_open=_requires_open(
                    strategy, day, days[0], getattr(instance, "bound_minute_open", False)
                ),
            )
            continue

        possible = (
            futures_terms.prepare_candidates(day)
            if member_terms
            else earlier_traded.intersection(set().union(*roster.values()))
        )
        earlier_traded.update(selected_today)
        needed, opening_symbols = _execution_contracts(
            strategy, selected_today, possible, settled_open=settled_open, declared=prepare_coverage
        )
        if opening_symbols is not None:
            # Explicit coverage can represent obligations outside the replay state.
            opening_symbols = opening_symbols | set(prepare_coverage)
        research_member_contracts: set[str] = set()
        if futures_terms is not None:
            if minute_decision is not None:
                cutoffs = [minute_decision]
            if member_terms and needed and cutoffs:
                if opening_symbols is not None:
                    # Prior formal selections through expiry are potential carry,
                    # including a leg selected again today, not proof of holdings.
                    try:
                        futures_terms.admit_day(
                            day, needed, min(cutoffs), opening_symbols=opening_symbols
                        )
                    except BatchError as exc:
                        raise SelectorPrepareError(
                            f"execution admission on {day}, potential opening legs "
                            f"{sorted(opening_symbols)}: {exc}",
                            stage_status="unresolved",
                        ) from exc
                else:
                    futures_terms.admit_day(day, needed, min(cutoffs))
            elif daily_open and declaration.clock == FUTURE_BAR and not member_terms:
                from joseph_mini.batch_futures_v2 import _daily_opening_cutoffs

                futures_terms.bind_opening_cutoffs(
                    _daily_opening_cutoffs(
                        instance,
                        admission_cache,
                        work_root / day.isoformat(),
                        cache,
                        {day: needed if opening_symbols is None else opening_symbols},
                    )
                )
            _validate_host_prepare_terms(futures_terms, day, needed, cutoffs)
            if member_terms and getattr(config.dal, "research_futures_catalog", False):
                research_member_contracts = needed

        if research_member_contracts and not is_physical_path:
            cells = _minute_cells(
                day, research_member_contracts, instance.minute_interval, physical=True
            )
            try:
                admission_cache.admit_cached(
                    CONTRACT_BARS,
                    cells,
                    work_dir=work_root / day.isoformat() / "physical",
                    cache_dir=cache,
                    allow_manifest_subset=True,
                    context=admission_cache.bar_context(cells, calendar),
                )
            except BatchError as exc:
                raise SelectorPrepareError(str(exc), stage_status="unresolved") from exc
        if is_physical_path:
            # Standard manifest members have their own admission. Research
            # proofs additionally require explicit market cells for possible carry.
            physical_contracts = (
                needed - (possible - selected_today - set(prepare_coverage))
                if member_terms and not research_member_contracts
                else needed
            )
            daily_capability = FUTURE_BAR if daily_close else declaration.clock
            physical_cells = {(daily_capability, day, name) for name in physical_contracts}
            if not daily_close:
                openings = physical_contracts if opening_symbols is None else opening_symbols
                physical_cells.update((OPEN_CAPABILITY, day, name) for name in openings)
            if reads_history:
                for position in history_positions(calendar, day, declaration.lookback_sessions):
                    physical_cells.update(
                        (declaration.clock, history_day, contract)
                        for history_day in (calendar[position - 1], calendar[position])
                        for contract in selection_by_day.get(calendar[position], ())
                    )
            for capability, cell_day, contract in sorted(physical_cells):
                cells = {CoverageCell(capability, cell_day, contract)}
                try:
                    admission_cache.admit_cached(
                        capability,
                        cells,
                        work_dir=work_root / day.isoformat() / "physical",
                        cache_dir=cache,
                        allow_manifest_subset=True,
                    )
                except BatchError as exc:
                    raise SelectorPrepareError(
                        f"physical {capability} for {contract} on {cell_day}: {exc}",
                        stage_status="unresolved",
                    ) from exc
                except Exception as exc:
                    raise SelectorPrepareError(
                        f"physical execution cell admission failed for {contract} on {day}",
                        stage_status="unresolved",
                    ) from exc


def _execution_input_binding(planner: Any) -> tuple[Any, ...]:
    """Resolve a class only from the admitted inputs used by this replay path."""
    if planner.security is not None:
        capability, bar_class = planner.declaration.clock, "daily"
    elif planner.daily_close:
        capability, bar_class = FUTURE_BAR, "daily"
    elif getattr(planner, "settled_open", False):
        # Each opening pair is admitted independently during day preparation.
        return "opening_point", None
    elif planner.daily_open:
        # Opening points can come from a different execution source.
        return None, None
    else:
        capability, bar_class = CONTRACT_BARS, "minute"

    return admitted_execution_binding(planner.inputs, capability, bar_class)


def _verified_legacy_binding(
    inputs: _WeightInputs, capability: str, bar_class: str, scoped: Any, admitted: Any
) -> bool:
    """Accept only the registered adapter and its independently pinned admitted record."""
    from joseph_dal import resolve_expected_record

    state = inputs.admission_state
    source = getattr(scoped, "provider", None)
    registration = getattr(source, "registration", None)
    revision = getattr(scoped, "revision", None)
    record = getattr(revision, "record", None)
    if (
        state is None
        or source is None
        or registration is None
        or record is None
        or bar_class != "daily"
    ):
        return False
    try:
        if (
            capability_descriptor(capability).policy.receipt_role(record.capability_id)
            != "legacy_daily"
        ):
            return False
        provider_id = registration.provider_id
        provider = registration.provider
        configured = state.config.dal.sources[capability]
        expected_path = state.config.dal.expected_records[capability]
        pins = state.config.dal.revisions[capability]
        marker = getattr(provider, "legacy_adapter", None)
        if (
            state.providers.get(provider_id) is not registration
            or provider_id not in configured
            or getattr(source, "offline", None) is not provider
            or not isinstance(marker, dict)
            or not isinstance(marker.get("id"), str)
            or not marker["id"]
            or marker != admitted.manifest.get("legacy_adapter")
            or getattr(provider, "capability_id", None) != capability
            or getattr(provider, "legacy_capability_id", None) != record.capability_id
            or not source.compatible(revision)
        ):
            return False
        expected = resolve_expected_record(
            capability, expected_path, pins, configured, state.providers, base_dir=state.base_dir
        )
        return bool(record == expected)
    except Exception:  # noqa: BLE001 - incomplete identity evidence fails closed
        return False


def collect_prepared_execution_inputs(
    instance: Any,
    admitted: Any,
    state: AdmissionState,
    daily: list[_WeightInputs],
    minute: list[_WeightInputs],
) -> None:
    """Collect execution inputs needed to check a prepare-only report."""
    declaration = instance.declaration
    if declaration is None:
        return
    daily_security = instance.security is not None and declaration.clock == SPOT_BAR
    minute_futures = (
        instance.security is None
        and not instance.daily_clock
        and instance.settings.timing != "next_close"
    )
    if not daily_security and not minute_futures:
        return
    inputs = _WeightInputs(
        admitted,
        instance.strategy_cells,
        instance.demands,
        (),
        state.windows,
        minute_interval=instance.minute_interval,
        admission_state=state,
    )
    (daily if daily_security else minute).append(inputs)


def validate_prepared_daily_execution(config: Any, inputs: list[_WeightInputs]) -> None:
    """Validate admitted security bars before reporting preparation complete."""
    for item in inputs:
        bar_class, _ = admitted_execution_binding(item, SPOT_BAR, "daily")
        gateway_execution_params(config, bar_class, required=(SPOT_BAR,))


def admitted_execution_binding(
    inputs: _WeightInputs, capability: str, bar_class: str
) -> tuple[str | None, int | None]:
    """Confirm the execution class against the same coverage in preparation and replay."""
    requested = set(getattr(inputs, "cells", {}).get(capability, ()))
    if not requested:
        return None, None
    admitted = inputs.admitted.get(capability)
    window = inputs.windows.get(capability)
    if window is not None:
        try:
            _, admitted = window.select(requested)
        except Exception:  # noqa: BLE001 - an unverified selection cannot establish a class
            return None, None
    if admitted is None or getattr(admitted, "gaps", None):
        return None, None
    revisions = getattr(admitted, "revisions", ())
    records = [getattr(getattr(item, "revision", item), "record", None) for item in revisions]
    if any(getattr(record, "capability_id", None) != capability for record in records) and any(
        record != records[0] for record in records[1:]
    ):
        return None, None
    covered = set()
    for scoped in revisions:
        revision = getattr(scoped, "revision", scoped)
        record = getattr(revision, "record", None)
        scope = getattr(scoped, "scope", ())
        if getattr(record, "capability_id", None) != capability and not _verified_legacy_binding(
            inputs, capability, bar_class, scoped, admitted
        ):
            return None, None
        for cell in scope:
            if (
                cell.capability_id != capability
                or (bar_class == "minute" and cell.interval != inputs.minute_interval)
                or (bar_class == "daily" and cell.interval is not None)
            ):
                return None, None
            covered.add(cell)
    if not requested <= covered:
        return None, None
    return bar_class, inputs.minute_interval if bar_class == "minute" else None


def _carried_contracts(positions: Sequence[Position], unfinished: Iterable[str]) -> set[str]:
    return {position.symbol for position in positions if position.quantity > 0} | set(unfinished)


def _replay_weights(
    config: BatchConfig,
    strategy: Any,
    declaration: Any,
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
    decision_timing: str | None,
    execution: joseph_exec.Execution,
    uses_selector: bool,
    expiry_schedule: Mapping[date, tuple[bool, datetime | None]],
    timers: Any = None,
    warnings: list[dict[str, Any]] | None = None,
    capture: Callable[[str, object, object], None] | None = None,
) -> Generator[
    date | datetime | SessionCapital | None,
    datetime | tuple[int, float] | None,
    tuple[tuple[tuple[date, DayResult], ...], ReplayEvidence, tuple[tuple[date, DayResult], ...]],
]:
    """Drive one weight strategy through the shared daily scheduler."""
    from joseph_mini import batch as batch_module

    planner = BatchDayPlanner(
        config,
        strategy,
        declaration,
        inputs,
        share,
        cost_inputs,
        provenance,
        instance_id,
        universe_plugins,
        providers,
        work_dir,
        cache,
        manifests,
        base_dir,
        admission_cache,
        weight_capital,
        account=account,
        decision_timing=decision_timing,
        execution=execution,
        uses_selector=uses_selector,
        expiry_schedule=expiry_schedule,
        timers=timers,
    )
    binding = _execution_input_binding(planner)
    if planner.security is None:
        planner.replay.inputs.research = config.dal.research_inputs is not None
        planner.replay.inputs.quality = SettlementQuality.from_config(config, warnings)
    if binding[0] == "opening_point" and warnings is not None:
        warnings.append({"code": "execution_source_continuity_unverified"})
    if binding[0] is None and warnings is not None:
        warnings.extend(
            [
                {"code": "execution_class_unverified"},
                {"code": "execution_source_continuity_unverified"},
            ]
        )

    def validate_observed_class(bar_class: str) -> None:
        gateway_execution_params(config, bar_class)

    guard = ExecutionInputGuard(binding, validate_class=validate_observed_class)
    engine, multiplier, margin_rates = create_replay_engine(
        initial_capital=0.0,
        cost_inputs=cost_inputs,
        config=config,
        account=account,
        session_admission=strategy.session_admission,
        execution=execution,
        execution_bar_class=binding[0],
        funded_security=planner.security is not None,
        schedule=expiry_schedule,
    )
    if timers is not None:
        engine._owner_wakeups = True
    scheduler = ReplayScheduler(engine, multiplier, margin_rates)
    results: list[tuple[date, DayResult]] = []
    initial_results: list[tuple[date, DayResult]] = []
    positions: tuple[Position, ...] = ()
    planner.prepare()
    previous_window: set[date] = set()
    try:
        for day in planner.days:
            yield day
            if planner.security is not None:
                yield security_day_stamp(planner.security, day)
                allocation = yield session_capital(
                    results, positions, bool(scheduler.unfinished_contracts)
                )
                assert isinstance(allocation, tuple)
                _, transfer = allocation
                next_close = (
                    planner.config.trading_gateway.effective.get("fill_timing") == "next_close"
                )
                initial_review = planner.initial_security_review
                if day == planner.days[0] and initial_review is not None and initial_review < day:
                    initial_request, initial_records = plan_security_engine_day(
                        planner.security,
                        initial_review,
                        initial_review,
                        planner.strategy,
                        planner.calendar,
                        positions,
                        planner.zone,
                        finalize=False,
                        transfer=transfer,
                        next_close=next_close,
                    )
                    planner.evidence.recorded_decisions.extend(initial_records)
                    guard.check(_execution_input_binding(planner))
                    initial_result = scheduler.run_day(initial_request)
                    initial_results.append((initial_review, initial_result))
                    results.append((initial_review, initial_result))
                    positions = initial_result.positions
                    transfer = 0.0
                request, records = plan_security_engine_day(
                    planner.security,
                    day,
                    day if day in planner.security_reviews else None,
                    planner.strategy,
                    planner.calendar,
                    positions,
                    planner.zone,
                    finalize=day == planner.days[-1],
                    transfer=transfer,
                    next_close=next_close,
                    pending=scheduler.unfinished_contracts
                    if planner.security.missing
                    else frozenset(),
                )
                planner.evidence.recorded_decisions.extend(records)
                guard.check(_execution_input_binding(planner))
                result = scheduler.run_day(request)
                results.append((day, result))
                positions = result.positions
                continue
            cutoff = next(planner.ordered)
            assert cutoff is None or isinstance(cutoff, datetime)
            window = _window_days(day, planner.calendar, planner.declaration.lookback_sessions)
            new_window = tuple(session for session in window if session not in previous_window)
            previous_window = set(window)
            execution_minutes = None
            stamped: list[tuple[datetime, Any]] = []
            admitted_bars = planner.inputs.admitted.get(CONTRACT_BARS)
            if admitted_bars is not None or CONTRACT_BARS in planner.inputs.windows:
                with closing(
                    stream := batch_module._weight_events(
                        planner.inputs,
                        CONTRACT_BARS,
                        _cells_on(planner.inputs.cells.get(CONTRACT_BARS, set()), new_window),
                    )
                ):
                    stamped = list(stream)
            windows = None
            if (planner.daily_close or planner.settled_open) and (
                planner.config.trading_sessions is not None
            ):
                from joseph_mini.trading.session_clock import physical_sessions

                windows = physical_sessions(
                    planner.config.trading_sessions.template(), planner.expiry_schedule, day, day
                )
            if (planner.daily_open or planner.daily_close) and not planner.uses_selector:
                from joseph_mini.daily_futures import fixed_instrument_points

                confirmations = getattr(planner.config, "close_confirmation_cutoffs", None)
                confirmation = None
                if confirmations is not None:
                    confirmation = confirmations[day]
                    if cutoff != confirmation:
                        raise BatchError(f"close confirmation must match decision on {day}")
                stamped = fixed_instrument_points(
                    planner.inputs,
                    day,
                    _instruments(planner.strategy),
                    planner.daily_close,
                    planner.declaration.clock,
                    windows,
                    confirmation,
                    settled_open=planner.settled_open,
                )
                if confirmation is not None and any(
                    _instant(row.get("source_timestamp")) != confirmation for _, row in stamped
                ):
                    raise BatchError(f"daily settlement must match close confirmation on {day}")
            unfinished = scheduler.unfinished_contracts
            carried = _carried_contracts(positions, unfinished)
            if (planner.daily_open or planner.daily_close) and cutoff is None:
                raise BatchError(f"missing daily decision clock on {day}")
            market_loaded = False
            if planner.uses_selector and cutoff is None:
                if carried:
                    planner.execution_bars(day, carried, stamped, market_loaded=False)
                    market_loaded = True
                cutoff = min(
                    (
                        stamp
                        for stamp, row in stamped
                        if row_day(row) == day and (not carried or row["symbol"] in carried)
                    ),
                    default=None,
                )
            session_cutoff = yield cutoff
            assert session_cutoff is None or isinstance(session_cutoff, datetime)
            snapshot = None
            early_decisions = None
            settled_host = planner.settled_open and isinstance(planner.strategy, FuturesHost)
            if planner.selection_hooks and not settled_host:
                from joseph_mini.daily_futures import selection_day_decisions

                if session_cutoff is None:
                    raise BatchError(f"missing selector decision clock on {day}")
                early_decisions = next(planner.ordered)
                assert isinstance(early_decisions, tuple)
                try:
                    snapshot = selection_day_decisions(
                        day,
                        planner.calendar,
                        session_cutoff,
                        planner.strategy,
                        planner.replay.inputs,
                        early_decisions,
                        carried,
                        planner.current_snapshots,
                        None
                        if isinstance(planner.strategy, FuturesHost)
                        else planner.inputs.selector_evidence.get(session_cutoff, {}),
                    )
                except ValueError as exc:
                    raise BatchError(str(exc)) from exc
            elif not planner.selection_hooks:

                def load_day_stamps(
                    day: date = day,
                    stamped: list[tuple[datetime, Any]] = stamped,
                ) -> Iterable[datetime]:
                    nonlocal market_loaded
                    planner.execution_bars(day, set(), stamped, market_loaded=False)
                    market_loaded = True
                    return [stamp for stamp, row in stamped if row_day(row) == day]

                def resolve_at(stamp: datetime, day: date = day) -> DailySnapshot:
                    return planner.before_day(day, stamp)

                snapshot = resolve_with_cutoff_fallback(
                    day,
                    planner.zone,
                    session_cutoff,
                    uses_selector=planner.uses_selector,
                    resolve_at=resolve_at,
                    load_day_stamps=load_day_stamps,
                    provenance=planner.provenance,
                )
            admit_day = getattr(planner.cost_inputs, "admit_day", None)
            required: set[str] = set()
            opening_symbols = None
            if planner.uses_selector or callable(admit_day):
                selected = _selected_contracts(planner.current_snapshots.get(day, ()))
                required, opening_symbols = _execution_contracts(
                    planner.strategy, selected, carried, settled_open=planner.settled_open
                )
            if planner.uses_selector:
                if planner.decision_timing == "next_open" and not planner.daily_open:
                    # Product clock rows belong to the strategy view. Matching uses physical rows.
                    loaded = {
                        c.symbol
                        for c in planner.inputs.cells.get(CONTRACT_BARS, set())
                        if c.day == day
                    }
                    if carried and market_loaded:
                        loaded.update(carried)
                    loaded.intersection_update(required)
                    stamped[:] = [
                        (stamp, row)
                        for stamp, row in stamped
                        if row_day(row) != day or row["symbol"] in loaded
                    ]
                if required:
                    if planner.daily_open or planner.daily_close:
                        from joseph_mini.daily_futures import dynamic_execution_points

                        points = dynamic_execution_points(
                            day,
                            required,
                            planner.config,
                            planner.providers,
                            planner.admission_cache,
                            planner.work_dir,
                            planner.cache,
                            planner.manifests,
                            planner.base_dir,
                            planner.provenance,
                            daily_close=planner.daily_close,
                            contract_day=planner.daily_close,
                            settled_open=planner.settled_open,
                            windows=windows,
                            clock=planner.declaration.clock,
                            opening_symbols=opening_symbols,
                        )
                        stamped.extend(points)
                        if opening_symbols is not None:
                            from joseph_mini.daily_futures import _ExecutionPoint

                            openings = {
                                (day, row["symbol"]): stamp
                                for stamp, row in points
                                if row.get("_trusted_execution_point") is _ExecutionPoint.OPEN
                            }
                            if any((day, name) not in openings for name in opening_symbols):
                                raise BatchError(f"missing independent opening clock on {day}")
                            assert isinstance(planner.cost_inputs, FuturesTerms)
                            planner.cost_inputs.bind_opening_cutoffs(openings)
                    else:
                        next_open = planner.decision_timing == "next_open"
                        execution_minutes = planner.execution_bars(
                            day,
                            required,
                            stamped,
                            market_loaded=market_loaded and not next_open,
                            member_cutoff=(
                                cutoff if planner.inputs.minute_bindings else session_cutoff
                            )
                            if next_open and callable(admit_day)
                            else None,
                        )
                        if next_open and not callable(admit_day):
                            planner.bind_minute_openings(
                                day,
                                required,
                                stamped,
                                cutoff,
                                bind_open=bool(carried)
                                or _requires_open(
                                    planner.strategy,
                                    day,
                                    planner.days[0],
                                    bool(planner.inputs.minute_bindings),
                                ),
                            )
                    if session_cutoff is None:
                        session_cutoff = min(stamp for stamp, row in stamped if row_day(row) == day)
            if callable(admit_day) and required:
                if planner.inputs.minute_bindings and planner.decision_timing == "next_open":
                    # Funding can precede the instance's first complete minute.
                    if cutoff is None:
                        raise BatchError(
                            f"missing minute decision clock for futures terms on {day}"
                        )
                    terms_cutoff = cutoff
                else:
                    if session_cutoff is None:
                        raise BatchError(f"missing decision clock for futures terms on {day}")
                    terms_cutoff = session_cutoff
                if execution_minutes is not None:
                    admit_day(day, required, terms_cutoff, execution=execution_minutes)
                elif opening_symbols is not None and isinstance(
                    planner.cost_inputs, _HostMemberTerms
                ):
                    admit_day(day, required, terms_cutoff, opening_symbols=opening_symbols)
                else:
                    admit_day(day, required, terms_cutoff)
            if planner.history_view is not None:
                from joseph_mini.daily_futures import selection_history

                planner.history_view[:] = selection_history(
                    day,
                    planner.calendar,
                    planner.declaration.lookback_sessions,
                    planner.inputs,
                    planner.before_day,
                    planner.current_snapshots,
                    planner.history_records,
                    planner.config,
                    planner.providers,
                    planner.admission_cache,
                    planner.work_dir,
                    planner.cache,
                    planner.manifests,
                    planner.base_dir,
                    planner.provenance,
                    clock=planner.declaration.clock,
                )
            bar_arrivals = {
                (
                    row_day(row),
                    datetime.fromisoformat(row["timestamp"]),
                    row["symbol"],
                ): stamp
                for stamp, row in stamped
            }
            try:
                bar_rows = planner.replay.inputs.load_bars(
                    (row for _, row in stamped), bar_arrivals
                )
            except WeightStrategyError as exc:
                raise BatchError(str(exc)) from exc
            eligible = snapshot is None or any(
                item.contract is not None for item in planner.current_snapshots.get(day, ())
            )
            allocation = yield SessionCapital(
                eligible,
                results[-1][1].capital if results else 0.0,
                bool(positions or unfinished),
            )
            assert isinstance(allocation, tuple)
            count, transfer = allocation
            if eligible:
                planner.policy.share(count)
            deferred = settled_host and day != planner.days[-1]
            value: Any
            if deferred:
                value = ([], {})
            else:
                value = (
                    early_decisions
                    if planner.selection_hooks and not settled_host
                    else next(planner.ordered)
                )
            assert isinstance(value, tuple)
            decisions, day_views = value
            views: dict[datetime, AsOfView] = {}
            try:
                for stamp in day_views:
                    key = planner.replay.inputs._local(stamp)
                    if key in views:
                        raise BatchError(f"duplicate decision view at {key}")
                    views[key] = day_views[stamp]
                request, runtime_policy, runtime_sizing_inputs = planner.prepare_futures_day(
                    day,
                    positions=positions,
                    unfinished_contracts=unfinished,
                    decisions=decisions,
                    bar_rows=bar_rows,
                    session_cutoff=session_cutoff,
                    transfer=transfer,
                    views=views,
                    finalize=day == planner.days[-1],
                )
                if deferred:
                    assert cutoff is not None
                    decision = planner._host_decision(
                        day,
                        cutoff,
                        positions,
                        unfinished,
                        required,
                        windows,
                        request.plan,
                        decisions,
                        engine.set_decision_views,
                    )
                    request = replace(request, on_settled=decision)
                guard.check(_execution_input_binding(planner))
                try:
                    result = scheduler.run_day(request)
                except ExpiryExitError as exc:
                    raise BatchError(str(exc)) from exc
            finally:
                views.clear()
                day_views.clear()
            plan = request.plan
            if isinstance(request.on_settled, _SettledDecision):
                if request.on_settled.plan is None:
                    raise BatchError("missing settled host decision")
                plan = request.on_settled.plan
            if (
                planner.selection_hooks
                and isinstance(planner.strategy, FuturesHost)
                and not (settled_host and day == planner.days[-1])
            ):
                # No later decision needs retained selector evidence after final settlement.
                from joseph_mini.daily_futures import reconcile_held_selectors

                reconcile_held_selectors(
                    planner.strategy,
                    decisions,
                    result.positions,
                    scheduler.unfinished_contracts,
                    plan.opportunities,
                    snapshot_history=planner.replay.inputs.selector_history(),
                    day=day,
                )
            planner.policy._episode_shares = runtime_policy._episode_shares
            planner.policy.sizings = runtime_policy.sizings
            planner.replay._sizing_inputs = runtime_sizing_inputs
            results.append((day, result))
            if (
                not result.positions
                and not scheduler.unfinished_contracts
                and (positions or unfinished or plan.opportunities)
            ):
                planner.policy.release(instance_id)
                planner.replay._sizing_inputs.clear()
            positions = result.positions
    finally:
        if planner.ordered is not None:
            planner.ordered.close()
    if planner.security is None and hasattr(planner.strategy, "decisions"):
        records = list(planner.strategy.decisions)
        recorded = Counter(_record_date(record["trading_date"]) for record in records)
        for day, _ in results:
            if recorded[day] != planner.replay.target_counts[day]:
                raise BatchError(f"recorded decisions do not match targets on {day}")
    completed = tuple((day, result) for day, result in results if day in planner.days)
    initial = tuple(initial_results)
    if capture is not None:
        capture(account.id, completed, initial)
    return completed, planner.evidence, initial
