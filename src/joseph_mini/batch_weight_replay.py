"""Weight strategy day planning and funding-aware replay driver."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from datetime import date, datetime, time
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
from joseph_mini.batch_universe import (
    fixed_catalog_products as _fixed_catalog_products,
)
from joseph_mini.batch_universe import has_selector_evidence as _has_selector_evidence
from joseph_mini.batch_universe import instruments as _instruments
from joseph_mini.batch_weight_decisions import _WeightInputs
from joseph_mini.capabilities import (
    EXECUTION_TERMS,
    FUTURE_BAR,
    FUTURE_CONTRACT_CATALOG,
    future_bar_minute_cell,
)
from joseph_mini.daily_securities import (
    plan_security_engine_day,
    prepare_security_reviews,
    replay_calendar,
    security_day_stamp,
    session_capital,
)
from joseph_mini.futures_host import FuturesHost
from joseph_mini.futures_terms import FuturesTerms
from joseph_mini.portfolio import (
    EpisodeSizing,
    SessionCapital,
    SettledSizing,
    episode_resize_callback,
)
from joseph_mini.trading.day_engine import CostInputs, DayResult
from joseph_mini.trading.models import Bar, Position
from joseph_mini.trading.position import MarginRate
from joseph_mini.weights import (
    CONTRACT_BARS,
    CONTRACT_DAY,
    DailySnapshot,
    WeightReplay,
    WeightStrategyError,
)

_SelectorInputs = tuple[Any, dict[str, Any], dict[str, Any], Any]


def _admit_selector_inputs(selector: str, **kwargs: Any) -> _SelectorInputs:
    return _admit_group((selector,), **kwargs)[0]


def _selector_inputs(selectors: Sequence[str], **kwargs: Any) -> Iterator[_SelectorInputs]:
    """Batch only the built-in filter on a fixed research bundle at one decision clock."""
    from joseph_dal.futures_universe import FuturesUniverseFilter

    plugins = kwargs["universe_plugins"]
    dal = getattr(kwargs["config"], "dal", None)
    if (
        len(selectors) > 1
        and getattr(dal, "research_futures_catalog", False)
        and getattr(dal, "manifest", None) is not None
        and len(plugins) == 1
        and type(next(iter(plugins.values()))) is FuturesUniverseFilter
    ):
        yield from _admit_group(selectors, **kwargs)
    else:
        for selector in selectors:
            yield _admit_selector_inputs(selector, **kwargs)


def _admit_group(
    selectors: Sequence[str],
    *,
    day: date,
    previous_day: date,
    cutoff: datetime,
    config: BatchConfig,
    instance_id: str,
    universe_plugins: Mapping[str, Any],
    admission_cache: AdmissionState,
    work_dir: Path,
    cache: Path | None,
    manifests: Mapping[str, Any],
    calendar: Sequence[date],
    expiry_schedule: Mapping[date, tuple[bool, datetime | None]],
    provenance: list[dict[str, Any]],
) -> list[_SelectorInputs]:
    """Share DAL dispatch while keeping the catalog and observations local to each leg."""
    from inspect import signature

    from joseph_dal.daily_selection import DailyBars
    from joseph_dal.futures_universe import FuturesUniverseFilter
    from joseph_dal.universe_filter import DataDemand, require_filter

    from joseph_mini import batch as batch_module

    try:
        selector = selectors[0]
        plugin = require_filter(dict(universe_plugins), selector)
        for selector in selectors[1:]:
            if require_filter(dict(universe_plugins), selector) is not plugin:
                raise ValueError("incompatible selector filters")
    except ValueError as exc:
        raise BatchError(
            f"invalid or unregistered Universe selector {selector!r} for {instance_id}"
        ) from exc
    try:
        name = next(key for key, value in universe_plugins.items() if value is plugin)
        options = config.filters.filters.get(name, {}) if config.filters else {}
        legs = {s: plugin.expand([s], [previous_day], options).items for s in selectors}
        grouped = len(selectors) > 1
        capability = FUTURE_CONTRACT_CATALOG
        provider, catalog = admission_cache.admit_cached(
            capability,
            frozenset().union(*legs.values()),
            work_dir=work_dir / day.isoformat() / "catalog",
            cache_dir=cache,
            allow_manifest_subset=True,
            context=admission_cache.context_for(calendar, cutoff=cutoff, instrument_kind="futures"),
        )
        if grouped and catalog.gaps:
            raise BatchError(f"incomplete {capability} for {instance_id} on {day}")
        provenance.append(
            batch_module._read_provenance(capability, provider, catalog, admission_cache)
        )
        inputs = []
        demands = []
        by_capability: dict[str, set[CoverageCell]] = {}
        for selector in selectors:
            visible_catalog = (
                _selector_manifest_scope(capability, provider, catalog, legs[selector])
                if grouped or capability in manifests
                else catalog
            )
            admitted_inputs: dict[str, Any] = {
                "catalog": visible_catalog,
                "calendar": (
                    batch_module._expiry_calendar(
                        day,
                        cutoff,
                        options["min_sessions_before_expiry"],
                        expiry_schedule,
                    )
                    if "min_sessions_before_expiry" in options
                    else calendar
                ),
            }
            extra_params = signature(plugin.observation_demand).parameters
            demand = plugin.observation_demand(
                day,
                previous_day,
                visible_catalog,
                cutoff,
                selector,
                **({"config": options} if "config" in extra_params else {}),
            )
            demands.append(demand.items)
            for cell in demand.items:
                by_capability.setdefault(cell.capability_id, set()).add(cell)
            inputs.append(admitted_inputs)

        for input_capability, all_items in sorted(by_capability.items()):
            context = admission_cache.context_for(
                calendar, cutoff=cutoff, instrument_kind="futures"
            )
            daily = (
                admission_cache.selector_daily(instance_id, all_items, context)
                if input_capability == FUTURE_BAR
                and type(plugin) is FuturesUniverseFilter
                and getattr(admission_cache, "selector_windows", None)
                else None
            )
            if daily is not None:
                provider, bars_result = daily
            else:
                provider, bars_result = admission_cache.admit_cached(
                    input_capability,
                    all_items,
                    work_dir=work_dir / day.isoformat() / input_capability,
                    cache_dir=cache,
                    allow_manifest_subset=True,
                    context=context,
                )
            if grouped and bars_result.gaps:
                raise BatchError(f"incomplete {input_capability} for {instance_id} on {day}")
            provenance.append(
                batch_module._read_provenance(
                    input_capability, provider, bars_result, admission_cache
                )
            )
            for selector, admitted_inputs, cells in zip(selectors, inputs, demands, strict=True):
                items = {cell for cell in cells if cell.capability_id == input_capability}
                if not items:
                    continue
                scoped_result = (
                    _selector_manifest_scope(input_capability, provider, bars_result, items)
                    if grouped or input_capability in manifests
                    else bars_result
                )
                if input_capability == FUTURE_BAR:
                    cat_cell = CoverageCell(
                        FUTURE_CONTRACT_CATALOG, previous_day, parse_selector(selector)[0]
                    )
                    source = scoped_result.revisions[0].revision.record.source
                    daily_bars = DailyBars(admitted_inputs["catalog"], cat_cell, cutoff, source)
                    daily_bars.prepare(
                        DataDemand(frozenset(items)),
                        _admit_from_result(scoped_result),
                        cutoff=cutoff,
                    )
                    admitted_inputs["daily_bars"] = daily_bars
                else:
                    admitted_inputs["observations"] = scoped_result
    except BatchError:
        raise
    except Exception as exc:
        raise BatchError(
            f"Universe catalog or daily input admission failed for "
            f"{instance_id} on {day} ({', '.join(selectors)})"
        ) from exc
    return [(plugin, values, options, legs[s]) for s, values in zip(selectors, inputs, strict=True)]


def _admit_from_result(result: Any) -> Callable[[frozenset[CoverageCell]], Any]:
    return lambda _missing: result


def _resolve_snapshot(
    replay: WeightReplay,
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


def _research_selector_cutoff(
    day: date,
    sessions: Sequence[date],
    warmup_dates: Iterable[date],
    day_cutoffs: Mapping[date, datetime | None] | None,
) -> datetime:
    cutoff = day_cutoffs.get(day) if day_cutoffs is not None else None
    if day in warmup_dates and day < sessions[0]:
        cutoff = day_cutoffs.get(sessions[0]) if day_cutoffs is not None else None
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
) -> dict[int, dict[date, datetime | None]]:
    """Read each weight instance's replay clock cutoff per session from admitted clock rows."""
    from joseph_mini.batch import _merged_events

    result: dict[int, dict[date, datetime | None]] = {}
    for index, instance in enumerate(instances):
        if instance.declaration is None or instance.security is not None:
            continue
        strategy = instance.strategy
        days, calendar = replay_calendar(strategy, instance.security)
        clock = instance.declaration.clock
        clock_cells = tuple(instance.strategy_cells.get(clock, ()))
        daily_open = bool(instance.daily_clock and instance.settings.timing == "next_open")
        daily_close = instance.settings.timing == "next_close"
        by_day: dict[date, set[CoverageCell]] = {}
        for cell in clock_cells:
            if cell.day is not None:
                by_day.setdefault(cell.day, set()).add(cell)
        # A fixed selector's signal clock is declared before replay. Match its
        # full planning scope (including warmup), but open only today's cells.
        # Physical bars and daily clocks can require a session-specific cutoff.
        window_clock = (
            getattr(instance, "uses_selector", False)
            and admission_cache.config.dal.manifest is not None
            and not instance.daily_clock
            and not daily_close
            # Physical prices depend on contract selection.
            and clock != FUTURE_BAR
            and clock != CONTRACT_BARS
            # Membership and terms have their own authorization clocks.
            and clock != FUTURE_CONTRACT_CATALOG
            and clock != EXECUTION_TERMS
        )
        window_admitted = None
        per_day: dict[date, datetime | None] = {}
        for day in days:
            day_clock_cells = by_day.get(day, set())
            cutoff: datetime | None = None
            settled_open = (
                daily_open
                and clock == FUTURE_BAR
                and EXECUTION_TERMS in admission_cache.config.dal.sources
            )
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
                    if window_admitted is None:
                        requested = clock_cells if window_clock else day_clock_cells
                        context = admission_cache.bar_context(requested, calendar)
                        if explicit is not None:
                            context = replace(context, cutoff=explicit)
                        _, clock_admitted = admission_cache.admit_cached(
                            clock,
                            requested,
                            work_dir=work_dir / str(index) / day.isoformat(),
                            cache_dir=cache,
                            allow_manifest_subset=True,
                            context=context,
                        )
                        if window_clock:
                            window_admitted = clock_admitted
                    else:
                        clock_admitted = window_admitted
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


class WeightReplayPlanner:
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
        from joseph_mini.batch import _window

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
        self.daily_open = inputs.daily_clock and decision_timing == "next_open"
        self.daily_close = decision_timing == "next_close"
        self.settled_open = (
            self.daily_open
            and declaration.clock == FUTURE_BAR
            and isinstance(cost_inputs, FuturesTerms)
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
        identity = ",".join(
            str(revision.get("revision_id"))
            for entry in provenance
            if entry.get("capability") == CONTRACT_DAY
            for revision in entry.get("revisions", ())
        )
        self.replay = WeightReplay(
            self.security.symbols if self.security is not None else strategy.products,
            strategy.timezone,
            self.policy,
            share,
            identity,
            strategy,
            instance=instance_id,
            settlement_cutoffs=config.settlement_cutoffs,
            session_close=config.session_close,
            bar_interval=inputs.minute_interval,
            margin_class=account.margin_class,
            futures_terms=cost_inputs if isinstance(cost_inputs, FuturesTerms) else None,
            settled_open=self.settled_open,
        )
        self.replay.load({CONTRACT_DAY: inputs.contract_day}, self.calendar)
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
        self.replay._incremental_bars = True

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
                or stamp.astimezone(self.replay.zone).date() != day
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
            if admitted is None:
                window = self.inputs.windows[clock]
                revisions = []
                for day in sorted({cell.day for cell in cells}, key=str):
                    _, selected = window.select({cell for cell in cells if cell.day == day})
                    revisions.extend(selected.revisions)
                admitted = PreflightResult(
                    coalesce_scoped_revisions(revisions), [], {"revisions": []}
                )
            return _admit_incremental_clock(clock, admitted, grid, fields).capability
        except (KeyError, TypeError, ValueError) as exc:
            raise BatchError(f"settled futures host clock verification failed: {exc}") from exc

    def _resolve_timer_symbol(self, symbol: str, invocation: Any) -> str | None:
        """The contract a timer symbol names on its day: a product or selector resolves through
        the day's admitted selection, any other symbol is a physical contract."""
        from joseph_mini.weights import _Context

        day = invocation.trading_day
        snapshot = self.replay._daily_snapshots.get(day)
        at = invocation.boundary
        contract = _Context(self.replay, day, at, snapshot).main(symbol, at)
        if contract is not None:
            return contract
        if symbol in self.replay.products or (snapshot is not None and symbol == snapshot.selector):
            return None
        return symbol

    def _fixed_catalogs(self, day: date, previous_day: date) -> list[tuple[Any, Any]]:
        from joseph_dal.universe_filter import require_filter

        from joseph_mini import batch as batch_module

        instruments = _instruments(self.strategy)
        gathered: dict[Any, Any] = {}
        for dynamic in filter(_is_selector, instruments):
            filter_plugin = require_filter(self.universe_plugins, dynamic)
            name = next(
                key for key, value in self.universe_plugins.items() if value is filter_plugin
            )
            options = self.config.filters.filters.get(name, {}) if self.config.filters else {}
            demand = filter_plugin.expand([dynamic], [previous_day], options)
            provider, admitted = self.admission_cache.admit_cached(
                FUTURE_CONTRACT_CATALOG,
                demand.items,
                work_dir=self.work_dir / day.isoformat() / "catalog",
                cache_dir=self.cache,
                allow_manifest_subset=True,
            )
            self.provenance.append(
                batch_module._read_provenance(
                    FUTURE_CONTRACT_CATALOG, provider, admitted, self.admission_cache
                )
            )
            for cell in demand.items:
                if cell in gathered:
                    continue
                gathered[cell] = (
                    _selector_manifest_scope(FUTURE_CONTRACT_CATALOG, provider, admitted, {cell})
                    if FUTURE_CONTRACT_CATALOG in self.manifests
                    else admitted
                )
        for product in _fixed_catalog_products(self.strategy):
            cell = CoverageCell(FUTURE_CONTRACT_CATALOG, previous_day, product)
            if cell in gathered:
                continue
            provider, admitted = self.admission_cache.admit_cached(
                FUTURE_CONTRACT_CATALOG,
                {cell},
                work_dir=self.work_dir / day.isoformat() / "catalog",
                cache_dir=self.cache,
                allow_manifest_subset=True,
            )
            self.provenance.append(
                batch_module._read_provenance(
                    FUTURE_CONTRACT_CATALOG, provider, admitted, self.admission_cache
                )
            )
            gathered[cell] = (
                _selector_manifest_scope(FUTURE_CONTRACT_CATALOG, provider, admitted, {cell})
                if FUTURE_CONTRACT_CATALOG in self.manifests
                else admitted
            )
        return list(gathered.items())

    def _prepare_selectors(
        self, day: date, previous_day: date, cutoff: datetime, selectors: Sequence[str]
    ) -> Iterator[_SelectorInputs]:
        if not selectors:
            return
        yield from _selector_inputs(
            selectors,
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

    def _resolve_one(
        self,
        day: date,
        previous_day: date,
        cutoff: datetime,
        selector: str,
        catalogs: dict[str, Any],
        prepared: Iterator[_SelectorInputs],
    ) -> DailySnapshot:
        plugin = None
        admitted_inputs: dict[str, Any] = {}
        options: dict[str, Any] = {}
        if _is_selector(selector):
            plugin, admitted_inputs, options, catalog_items = next(prepared)
            catalogs[selector] = (admitted_inputs["catalog"], catalog_items)
        if not _is_selector(selector) and callable(
            getattr(self.strategy, "decide_composite", None)
        ):
            try:
                admitted_inputs["fixed_catalogs"] = self._fixed_catalogs(day, previous_day)
            except Exception as exc:
                raise BatchError(
                    f"fixed composite {FUTURE_CONTRACT_CATALOG} admission failed"
                ) from exc
        return _resolve_snapshot(
            self.replay,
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
        index = self.calendar.index(day)
        if index == 0:
            raise BatchError("a weight strategy requires a previous trading session")
        previous_day = self.calendar[index - 1]
        previous_snapshots = self.replay._daily_snapshots.copy()
        previous_selector_snapshots = self.replay._selector_snapshots.copy()
        provenance_checkpoint = len(self.provenance)
        catalogs: dict[str, Any] = {}
        try:
            prepared = self._prepare_selectors(
                day, previous_day, cutoff, tuple(s for s in instruments if _is_selector(s))
            )
            resolved = tuple(
                self._resolve_one(day, previous_day, cutoff, selector, catalogs, prepared)
                for selector in instruments
            )
            if isinstance(self.strategy, FuturesHost) and self.strategy.has_listing_budget:
                resolved_primary = cast(
                    DailySnapshot, self.strategy.bind_members(resolved, catalogs)
                )
                self.replay._daily_snapshots[day] = resolved_primary
            elif len(instruments) > 1 and any(item.contract is None for item in resolved):
                raise BatchError("missing composite instrument resolution")
            else:
                resolved_primary = resolved[0]
        except Exception:
            self.replay._daily_snapshots.clear()
            self.replay._daily_snapshots.update(previous_snapshots)
            self.replay._selector_snapshots.clear()
            self.replay._selector_snapshots.update(previous_selector_snapshots)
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
    ) -> None:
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
        cells = (
            {
                CoverageCell(CONTRACT_BARS, day, contract, self.inputs.minute_interval)
                for contract in contracts
            }
            if self.config.dal.manifest is not None
            else {
                future_bar_minute_cell(CONTRACT_BARS, day, product, self.inputs.minute_interval)
                for product in products
            }
        )
        missing_cells = cells - self.inputs.cells.get(CONTRACT_BARS, set())
        if missing_cells and not market_loaded:
            if CONTRACT_BARS in self.inputs.windows and not contracts:
                with closing(
                    stream := batch_module._weight_events(
                        self.inputs, CONTRACT_BARS, missing_cells, optional=True
                    )
                ):
                    stamped.extend(stream)
                return
            names = ", ".join(sorted(contracts))
            try:
                provider, admitted = self.admission_cache.admit_cached(
                    CONTRACT_BARS,
                    missing_cells,
                    work_dir=self.work_dir / day.isoformat() / "execution-bars",
                    cache_dir=self.cache,
                    allow_manifest_subset=True,
                    context=self.admission_cache.bar_context(missing_cells, self.calendar),
                )
            except BatchError as exc:
                subject = f" for {names}" if names else ""
                raise BatchError(f"{exc}{subject} on {day}") from exc
            source = batch_module._read_provenance(
                CONTRACT_BARS, provider, admitted, self.admission_cache
            )
            if CONTRACT_BARS not in self.manifests or source not in self.provenance:
                self.provenance.append(source)
            with closing(
                stream := batch_module._merged_events(CONTRACT_BARS, admitted, missing_cells)
            ):
                stamped.extend(stream)
        present = {row["symbol"] for _, row in stamped if WeightReplay._row_day(row) == day}
        if missing := contracts - present:
            names = ", ".join(sorted(missing))
            raise BatchError(f"missing {CONTRACT_BARS} for {names} on {day}")

    def target_plan(
        self,
        day: date,
        decisions: Any,
        positions: tuple[Position, ...],
        bar_rows: Any,
        unfinished_contracts: frozenset[str],
    ) -> ReplayDay:
        try:
            self.replay.retain_bar_window(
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
                        "timestamp": self.replay._local(stamp),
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
                        or record.get("timestamp") != self.replay._local(stamp)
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
        plan = self.target_plan(day, decisions, positions, bar_rows, unfinished_contracts)
        resize_target = episode_resize_callback(
            self.replay,
            plan,
            runtime_policy,
            day,
            self.instance_id,
            runtime_sizing_inputs,
        )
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
            if (
                self.settled_open
                and not finalize
                and callable(getattr(self.strategy, "decide_after_settlement", None))
            ):
                if session_cutoff is None:
                    raise BatchError("settled feedback requires a decision cutoff")
                view = views.get(self.replay._local(session_cutoff))
                if view is None:
                    raise BatchError("settled feedback requires its bounded decision view")
                assert settled_sizing is not None
                on_settled = self._settled_feedback(day, session_cutoff, view, plan, settled_sizing)
            elif self.settled_open and not finalize and plan.opportunities:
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
            funding_timestamp = self.replay._local(session_cutoff) if session_cutoff else None
            post_times = None
            post_rates = None
            post_resize = None
            resize = resize_target
        settlement_cutoffs = self.config.settlement_cutoffs is not None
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
                lambda symbol, stamp, day=day: self.replay._has_price(
                    day, stamp, symbol, self.replay._aware(stamp)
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
        admission_day = None
        remaining_rate = None
        if self.settled_open and post_times:
            next_day = self.calendar[self.calendar.index(day) + 1]
            admission_day = next_day
            cutoff = self.replay._aware(min(post_times))

            def resolve_remaining(symbol: str) -> MarginRate:
                try:
                    return self.replay._margin_rates(next_day, symbol, cutoff)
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


def prepare_selector_coverage(
    config: BatchConfig,
    instance: Any,
    *,
    instance_id: str,
    prepare_coverage: Sequence[str] = (),
    day_cutoffs: Mapping[date, datetime | None] | None = None,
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
    for symbol in prepare_coverage:
        product = canonical_physical_product(symbol)
        if product is None or product not in products:
            raise SelectorPrepareError(
                f"prepare_coverage contract {symbol} is outside prepared product scope",
                stage_status="unresolved",
            )

    local_replay = WeightReplay(
        products,
        strategy.timezone,
        EpisodeSizing(1.0),
        1.0,
        instance_id,
        strategy,
        instance=instance_id,
        settlement_cutoffs=config.settlement_cutoffs,
        session_close=config.session_close,
    )
    local_provenance: list[dict[str, Any]] = []
    selection_by_day: dict[date, set[str]] = {}
    daily_open = bool(instance.daily_clock and instance.settings.timing == "next_open")
    daily_close = instance.settings.timing == "next_close"
    is_physical_path = bool(selectors) and (daily_open or daily_close)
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
        validate_history_clock(instance.strategy_cells[declaration.clock], calendar)
        window = history_positions(calendar, days[0], declaration.lookback_sessions)
        prepare_days = [calendar[p] for p in window if calendar[p] not in days] + prepare_days

    for day in prepare_days:
        index = calendar.index(day)
        if index == 0:
            raise SelectorPrepareError("a weight strategy requires a previous trading session")
        previous_day = calendar[index - 1]
        initial_cutoff = day_cutoffs.get(day) if day_cutoffs is not None else None
        if getattr(config.dal, "research_futures_catalog", False):
            initial_cutoff = _research_selector_cutoff(
                day, days, getattr(strategy, "warmup_dates", ()), day_cutoffs
            )

        def resolve_at(
            stamp: datetime, day: date = day, previous_day: date = previous_day
        ) -> dict[str, str | None]:
            result_by_selector: dict[str, str | None] = {}
            prepared = _selector_inputs(
                selectors,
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
            for selector, (plugin, admitted_inputs, options, _) in zip(
                selectors, prepared, strict=True
            ):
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
                result_by_selector[selector] = snapshot.contract
            return result_by_selector

        def load_day_stamps(day: date = day) -> list[datetime]:
            cells = {
                future_bar_minute_cell(CONTRACT_BARS, day, product, instance.minute_interval)
                for product in products
            }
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
                    return [stamp for stamp, row in stream if WeightReplay._row_day(row) == day]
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
        selected_today = {contract for contract in chosen.values() if contract is not None}
        selection_by_day[day] = selected_today
        if day not in days:
            continue

        roster: dict[str, set[str]] = {}
        member_terms = callable(getattr(futures_terms, "admit_day", None))
        if (do_t_catalog_check or is_physical_path) and not member_terms:
            roster_cutoff = None
            if getattr(config.dal, "research_futures_catalog", False):
                roster_cutoff = min(
                    (
                        snapshot.cutoff
                        for (snapshot_day, _), snapshot in local_replay._selector_snapshots.items()
                        if snapshot_day == day
                    ),
                    default=None,
                )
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
                for contract in sorted(selected_today):
                    product = canonical_physical_product(contract) or ""
                    if contract not in roster.get(product, set()):
                        raise SelectorPrepareError(
                            f"selected contract {contract} on {day} is not covered by "
                            "T-dated catalog binding"
                        )
                for contract in prepare_coverage:
                    product = canonical_physical_product(contract) or ""
                    if contract not in roster.get(product, set()):
                        raise SelectorPrepareError(
                            f"prepare_coverage contract {contract} on {day} is not covered by "
                            "T-dated catalog binding"
                        )

        research_member_contracts: set[str] = set()
        if futures_terms is not None:
            listed_today = set().union(*roster.values()) if roster else set()
            previously_selected = {
                contract
                for earlier, contracts in selection_by_day.items()
                if earlier < day
                for contract in contracts
            }
            needed = selected_today | (previously_selected & listed_today) | set(prepare_coverage)
            if member_terms:
                needed |= {name for name in _instruments(strategy) if not _is_selector(name)}
                needed |= futures_terms.prepare_candidates(day)
            cutoffs = [
                snapshot.cutoff
                for (snapshot_day, _), snapshot in local_replay._selector_snapshots.items()
                if snapshot_day == day
            ]
            if member_terms and needed and cutoffs:
                futures_terms.admit_day(day, needed, min(cutoffs))
            elif daily_open and declaration.clock == FUTURE_BAR and not member_terms:
                from joseph_mini.batch_futures_v2 import _daily_opening_cutoffs

                futures_terms.bind_opening_cutoffs(
                    _daily_opening_cutoffs(
                        instance, admission_cache, work_root / day.isoformat(), cache, {day: needed}
                    )
                )
            _validate_host_prepare_terms(futures_terms, day, needed, cutoffs)
            if member_terms and getattr(config.dal, "research_futures_catalog", False):
                research_member_contracts = needed

        if research_member_contracts and not is_physical_path:
            cells = {
                CoverageCell(CONTRACT_BARS, day, contract, instance.minute_interval)
                for contract in research_member_contracts
            }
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
            listed_today = set().union(*roster.values()) if roster else set()
            previously_selected = {
                contract
                for earlier, contracts in selection_by_day.items()
                if earlier < day
                for contract in contracts
            }
            physical_contracts = sorted(
                selected_today
                | (previously_selected & listed_today)
                | set(prepare_coverage)
                | research_member_contracts
            )
            physical_cells = {
                (capability, day, contract)
                for contract in physical_contracts
                for capability in dict.fromkeys(
                    (FUTURE_BAR,) if daily_close else (declaration.clock, OPEN_CAPABILITY)
                )
            }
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
                    raise SelectorPrepareError(str(exc), stage_status="unresolved") from exc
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
    covered = set()
    for scoped in revisions:
        revision = getattr(scoped, "revision", scoped)
        record = getattr(revision, "record", None)
        scope = getattr(scoped, "scope", ())
        if getattr(record, "capability_id", None) != capability:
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
    tuple[tuple[tuple[date, DayResult], ...], WeightReplay, tuple[tuple[date, DayResult], ...]],
]:
    """Drive one weight strategy through the shared daily scheduler."""
    from joseph_mini import batch as batch_module
    from joseph_mini.batch_weight_decisions import _cells_on as cells_on
    from joseph_mini.batch_weight_decisions import _window_days as window_days

    planner = WeightReplayPlanner(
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
                        planner.replay,
                        finalize=False,
                        transfer=transfer,
                        next_close=next_close,
                    )
                    planner.replay.recorded_decisions.extend(initial_records)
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
                    planner.replay,
                    finalize=day == planner.days[-1],
                    transfer=transfer,
                    next_close=next_close,
                )
                planner.replay.recorded_decisions.extend(records)
                guard.check(_execution_input_binding(planner))
                result = scheduler.run_day(request)
                results.append((day, result))
                positions = result.positions
                continue
            cutoff = next(planner.ordered)
            assert cutoff is None or isinstance(cutoff, datetime)
            window = window_days(day, planner.calendar, planner.declaration.lookback_sessions)
            new_window = tuple(session for session in window if session not in previous_window)
            previous_window = set(window)
            stamped: list[tuple[datetime, Any]] = []
            admitted_bars = planner.inputs.admitted.get(CONTRACT_BARS)
            if admitted_bars is not None or CONTRACT_BARS in planner.inputs.windows:
                with closing(
                    stream := batch_module._weight_events(
                        planner.inputs,
                        CONTRACT_BARS,
                        cells_on(planner.inputs.cells.get(CONTRACT_BARS, set()), new_window),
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
            carried = {position.symbol for position in positions if position.quantity > 0} | set(
                unfinished
            )
            if (planner.daily_open or planner.daily_close) and cutoff is None:
                raise BatchError(f"missing daily decision clock on {day}")
            market_loaded = planner.uses_selector and cutoff is None and bool(carried)
            if planner.uses_selector and cutoff is None:
                if market_loaded:
                    planner.execution_bars(day, carried, stamped, market_loaded=False)
                cutoff = min(
                    (stamp for stamp, row in stamped if WeightReplay._row_day(row) == day),
                    default=None,
                )
            session_cutoff = yield cutoff
            assert session_cutoff is None or isinstance(session_cutoff, datetime)
            snapshot = None
            early_decisions = None
            if planner.selection_hooks:
                from joseph_mini.daily_futures import (
                    reconcile_held_selectors,
                    selection_day_decisions,
                )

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
                        planner.replay,
                        early_decisions,
                        carried,
                        planner.current_snapshots,
                        None
                        if isinstance(planner.strategy, FuturesHost)
                        else planner.inputs.selector_evidence.get(session_cutoff, {}),
                    )
                except ValueError as exc:
                    raise BatchError(str(exc)) from exc
            else:

                def load_day_stamps(
                    day: date = day,
                    stamped: list[tuple[datetime, Any]] = stamped,
                ) -> Iterable[datetime]:
                    nonlocal market_loaded
                    planner.execution_bars(day, set(), stamped, market_loaded=False)
                    market_loaded = True
                    return [stamp for stamp, row in stamped if WeightReplay._row_day(row) == day]

                def resolve_at(stamp: datetime, day: date = day) -> DailySnapshot:
                    return planner.before_day(day, stamp)

                snapshot = resolve_with_cutoff_fallback(
                    day,
                    planner.replay.zone,
                    session_cutoff,
                    uses_selector=planner.uses_selector,
                    resolve_at=resolve_at,
                    load_day_stamps=load_day_stamps,
                    provenance=planner.provenance,
                )
            if planner.uses_selector and (
                snapshot is not None or (planner.selection_hooks and carried)
            ):
                required = carried | {
                    item.contract
                    for item in planner.current_snapshots.get(day, ())
                    if item.contract is not None
                }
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
                        )
                        stamped.extend(points)
                        if planner.settled_open:
                            from joseph_mini.daily_futures import _ExecutionPoint

                            openings = {
                                (day, row["symbol"]): stamp
                                for stamp, row in points
                                if row.get("_trusted_execution_point") is _ExecutionPoint.OPEN
                            }
                            if any((day, name) not in openings for name in required):
                                raise BatchError(f"missing independent opening clock on {day}")
                            assert isinstance(planner.cost_inputs, FuturesTerms)
                            planner.cost_inputs.bind_opening_cutoffs(openings)
                    else:
                        planner.execution_bars(day, required, stamped, market_loaded=market_loaded)
                    if session_cutoff is None:
                        session_cutoff = min(
                            stamp for stamp, row in stamped if WeightReplay._row_day(row) == day
                        )
            admit_day = getattr(planner.cost_inputs, "admit_day", None)
            if callable(admit_day):
                required = (
                    carried
                    | {
                        item.contract
                        for item in planner.current_snapshots.get(day, ())
                        if item.contract is not None
                    }
                    | {name for name in _instruments(planner.strategy) if not _is_selector(name)}
                )
                if required:
                    if session_cutoff is None:
                        raise BatchError(f"missing decision clock for futures terms on {day}")
                    admit_day(day, required, session_cutoff)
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
                    WeightReplay._row_day(row),
                    datetime.fromisoformat(row["timestamp"]),
                    row["symbol"],
                ): stamp
                for stamp, row in stamped
            }
            try:
                bar_rows = planner.replay.load_bars((row for _, row in stamped), bar_arrivals)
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
                planner.replay.share = planner.policy.share(count)
            value = early_decisions if planner.selection_hooks else next(planner.ordered)
            assert isinstance(value, tuple)
            decisions, day_views = value
            views: dict[datetime, AsOfView] = {}
            try:
                for stamp in day_views:
                    key = planner.replay._local(stamp)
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
                guard.check(_execution_input_binding(planner))
                result = scheduler.run_day(request)
            finally:
                views.clear()
                day_views.clear()
            plan = request.plan
            if planner.selection_hooks and isinstance(planner.strategy, FuturesHost):
                reconcile_held_selectors(
                    planner.strategy,
                    decisions,
                    result.positions,
                    scheduler.unfinished_contracts,
                    plan.opportunities,
                    snapshot_history=planner.replay._selector_snapshots,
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
    return completed, planner.replay, initial
