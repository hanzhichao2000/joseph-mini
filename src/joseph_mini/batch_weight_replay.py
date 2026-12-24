"""Weight strategy day planning and funding-aware replay driver."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import closing
from copy import deepcopy
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

import joseph_exec
from joseph_dal import CoverageCell
from joseph_dal import is_selector as _is_selector

from joseph_mini.as_of import AsOfView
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
    ReplayDay,
    ReplayScheduler,
    _record_date,
    create_replay_engine,
)
from joseph_mini.batch_universe import (
    fixed_catalog_products as _fixed_catalog_products,
)
from joseph_mini.batch_universe import has_selector_evidence as _has_selector_evidence
from joseph_mini.batch_universe import instruments as _instruments
from joseph_mini.batch_weight_decisions import _WeightInputs
from joseph_mini.capabilities import (
    CONTRACT_OBSERVATION,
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
from joseph_mini.portfolio import (
    EpisodeSizing,
    SessionCapital,
    episode_resize_callback,
)
from joseph_mini.trading.day_engine import CostInputs, DayResult
from joseph_mini.trading.models import Position
from joseph_mini.weights import (
    CONTRACT_BARS,
    CONTRACT_DAY,
    DailySnapshot,
    WeightReplay,
    WeightStrategyError,
)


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
        decision_timing: str,
        execution: joseph_exec.Execution,
        uses_selector: bool,
        expiry_schedule: Mapping[date, tuple[bool, datetime | None]],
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
        start, end = _window(config)
        self.security = inputs.security
        self.days, self.calendar = replay_calendar(strategy, self.security)
        if not self.days or self.days[0] < start or self.days[-1] > end:
            raise BatchError(
                "a weight strategy needs planned replay days within the configured interval"
            )
        self.daily_open = inputs.daily_clock and decision_timing == "next_open"
        self.daily_close = decision_timing == "next_close"
        self.selection_hooks = uses_selector and _has_selector_evidence(strategy)
        if (self.daily_open or self.daily_close) and account.fractional_diagnostic:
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
        )
        self.replay.load({CONTRACT_DAY: inputs.contract_day}, self.calendar)
        self.current_snapshots: dict[date, tuple[DailySnapshot, ...]] = {}
        self.security_reviews: dict[date, tuple[dict[str, float] | None, dict[str, Any]]] = {}
        self.execution_reviews: dict[date, date] = {}
        self.history_view: list[Any] | None = None
        self.history_records: dict[date, list[Any]] = {}
        self.ordered: Any = None

    def prepare(self) -> None:
        self.security_reviews, self.execution_reviews = prepare_security_reviews(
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

            self.ordered = batch_module._ordered_weight_days(
                self.strategy,
                self.declaration,
                self.inputs,
                self.days,
                self.calendar,
                keep_views=self.selection_hooks or bool(self.execution.capabilities),
                selection_history=self.history_view,
                verify_clock_grid=self.config.verify_clock_grid,
            )
        self.replay._incremental_bars = True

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

    def _resolve_one(
        self,
        day: date,
        previous_day: date,
        cutoff: datetime,
        selector: str,
        catalogs: dict[str, Any],
    ) -> DailySnapshot:
        from joseph_dal.universe_filter import require_filter

        from joseph_mini import batch as batch_module

        plugin = None
        admitted_inputs: dict[str, Any] = {}
        options: dict[str, Any] = {}
        if _is_selector(selector):
            try:
                plugin = require_filter(self.universe_plugins, selector)
            except ValueError as exc:
                raise BatchError(
                    f"invalid or unregistered Universe selector {selector!r} for {self.instance_id}"
                ) from exc
            try:
                name = next(key for key, value in self.universe_plugins.items() if value is plugin)
                options = self.config.filters.filters.get(name, {}) if self.config.filters else {}
                catalog_demand = plugin.expand([selector], [previous_day], options)
                capability = FUTURE_CONTRACT_CATALOG
                provider, catalog = self.admission_cache.admit_cached(
                    capability,
                    catalog_demand.items,
                    work_dir=self.work_dir / day.isoformat() / "catalog",
                    cache_dir=self.cache,
                    allow_manifest_subset=True,
                )
                self.provenance.append(
                    batch_module._read_provenance(
                        capability, provider, catalog, self.admission_cache
                    )
                )
                visible_catalog = (
                    _selector_manifest_scope(capability, provider, catalog, catalog_demand.items)
                    if capability in self.manifests
                    else catalog
                )
                catalogs[selector] = (visible_catalog, catalog_demand.items)
                admitted_inputs["catalog"] = visible_catalog
                admitted_inputs["calendar"] = (
                    batch_module._expiry_calendar(
                        day,
                        cutoff,
                        options["min_sessions_before_expiry"],
                        self.expiry_schedule,
                    )
                    if "min_sessions_before_expiry" in options
                    else self.calendar
                )
                demand = plugin.observation_demand(
                    day, previous_day, visible_catalog, cutoff, selector
                )
                if demand.items:
                    capability = CONTRACT_OBSERVATION
                    provider, observations = self.admission_cache.admit_cached(
                        capability,
                        demand.items,
                        work_dir=self.work_dir / day.isoformat() / "observations",
                        cache_dir=self.cache,
                        allow_manifest_subset=True,
                    )
                    self.provenance.append(
                        batch_module._read_provenance(
                            capability, provider, observations, self.admission_cache
                        )
                    )
                    admitted_inputs["observations"] = (
                        _selector_manifest_scope(capability, provider, observations, demand.items)
                        if capability in self.manifests
                        else observations
                    )
            except BatchError:
                raise
            except Exception as exc:
                raise BatchError(
                    f"Universe catalog or observation admission failed for "
                    f"{self.instance_id} on {day} ({selector})"
                ) from exc
        if not _is_selector(selector) and callable(
            getattr(self.strategy, "decide_composite", None)
        ):
            try:
                admitted_inputs["fixed_catalogs"] = self._fixed_catalogs(day, previous_day)
            except Exception as exc:
                raise BatchError(
                    f"fixed composite {FUTURE_CONTRACT_CATALOG} admission failed"
                ) from exc
        try:
            return self.replay.prepare_snapshot(
                day, previous_day, cutoff, selector, plugin, admitted_inputs, options
            )
        except WeightStrategyError as exc:
            raise BatchError(str(exc)) from exc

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
            resolved = tuple(
                self._resolve_one(day, previous_day, cutoff, selector, catalogs)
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
        cells = {future_bar_minute_cell(CONTRACT_BARS, day, product) for product in products}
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
        post_rates: Mapping[str, float] | None
        post_resize: Any
        if self.daily_close:
            from joseph_mini.daily_futures import post_close_engine_options

            options = post_close_engine_options(self.replay, plan, day)
            funding_timestamp = cast(datetime, options["funding_timestamp"])
            post_times = cast(Sequence[datetime], options["post_settlement_decision_times"])
            post_rates = cast(Mapping[str, float], options["post_settlement_margin_rates"])
            post_resize = options["post_settlement_resize_target"]
            resize = None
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
        contract_bars = (
            [group for group in plan.bars if next(iter(group.values())).volume > 0]
            if self.daily_open
            else None
        )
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
            post_settlement_decision_times=post_times,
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


_CFE_RAW = re.compile(r"([A-Z]{1,3}\d{4})\.CFE")


def _catalog_physical(symbol: str, product: str) -> str:
    match = _CFE_RAW.fullmatch(symbol)
    if match is not None:
        return f"CFFEX.{match.group(1)}"
    if "." not in symbol and "." in product:
        return f"{product.split('.', 1)[0]}.{symbol}"
    return symbol


def prepare_selector_coverage(
    config: BatchConfig,
    instance: Any,
    *,
    instance_id: str,
    prepare_coverage: Sequence[str] = (),
    work_dir: Path,
    admission_cache: AdmissionState,
    universe_plugins: Mapping[str, Any],
    cache: Path | None,
) -> None:
    """Admit T-1 catalog/observations and call DAL resolve per replay day without decisions."""
    from joseph_dal.universe_filter import DataError, NormalNull, Resolved, require_filter

    from joseph_mini.as_of import _trading_day
    from joseph_mini.batch import _expiry_calendar, _merged_events

    strategy = instance.strategy
    declaration = instance.declaration
    if declaration is None:
        raise SelectorPrepareError("selector preparation requires a weight declaration")
    days, calendar = replay_calendar(strategy, instance.security)
    if not days:
        raise SelectorPrepareError("selector preparation has no replay sessions")
    observation_available = (
        CONTRACT_OBSERVATION in config.dal.sources
        or CONTRACT_OBSERVATION in admission_cache.pinned
        or CONTRACT_OBSERVATION in admission_cache.windows
    )
    if not observation_available:
        raise SelectorPrepareError(
            "configure a source for contract-observation", stage_status="unresolved"
        )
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

    zone = ZoneInfo(getattr(strategy, "timezone", "Asia/Shanghai"))
    clock = declaration.clock
    clock_cells = tuple(instance.strategy_cells.get(clock, ()))
    clock_context = admission_cache.bar_context(clock_cells, calendar)

    for day in days:
        index = calendar.index(day)
        if index == 0:
            raise SelectorPrepareError("a weight strategy requires a previous trading session")
        previous_day = calendar[index - 1]
        day_clock_cells = {cell for cell in clock_cells if cell.day == day}
        cutoff: datetime | None = None
        if day_clock_cells:
            try:
                _, clock_admitted = admission_cache.admit_cached(
                    clock,
                    day_clock_cells,
                    work_dir=work_dir / day.isoformat() / "clock",
                    cache_dir=cache,
                    allow_manifest_subset=True,
                    context=clock_context,
                )
            except BatchError as exc:
                raise SelectorPrepareError(str(exc), stage_status="unresolved") from exc
            with closing(stream := _merged_events(clock, clock_admitted, day_clock_cells)):
                for stamp, row in stream:
                    if isinstance(row, Mapping) and _trading_day(row.get("day"), clock) == day:
                        cutoff = stamp
                        break
        if cutoff is None:
            cutoff = datetime.combine(day, time.min, zone)

        selection_by_selector: dict[str, str | None] = {}
        for selector in selectors:
            try:
                plugin = require_filter(dict(universe_plugins), selector)
            except ValueError as exc:
                raise SelectorPrepareError(
                    f"invalid or unregistered Universe selector {selector!r} for {instance_id}",
                    stage_status="unresolved",
                ) from exc
            name = next(key for key, value in universe_plugins.items() if value is plugin)
            options = config.filters.filters.get(name, {}) if config.filters else {}
            try:
                catalog_demand = plugin.expand([selector], [previous_day], options)
                provider, catalog = admission_cache.admit_cached(
                    FUTURE_CONTRACT_CATALOG,
                    catalog_demand.items,
                    work_dir=work_dir / day.isoformat() / "catalog",
                    cache_dir=cache,
                    allow_manifest_subset=True,
                )
            except BatchError as exc:
                raise SelectorPrepareError(str(exc), stage_status="unresolved") from exc
            except Exception as exc:
                raise SelectorPrepareError(
                    f"Universe catalog admission failed for {instance_id} on {day} ({selector})"
                ) from exc
            visible_catalog = (
                _selector_manifest_scope(
                    FUTURE_CONTRACT_CATALOG, provider, catalog, catalog_demand.items
                )
                if FUTURE_CONTRACT_CATALOG in admission_cache.manifests
                else catalog
            )
            admitted_inputs: dict[str, Any] = {
                "catalog": visible_catalog,
                "calendar": (
                    _expiry_calendar(
                        day,
                        cutoff,
                        options["min_sessions_before_expiry"],
                        instance.expiry_schedule,
                    )
                    if "min_sessions_before_expiry" in options
                    else calendar
                ),
            }
            try:
                demand = plugin.observation_demand(
                    day, previous_day, visible_catalog, cutoff, selector
                )
            except Exception as exc:
                raise SelectorPrepareError(
                    f"Universe catalog or observation admission failed for "
                    f"{instance_id} on {day} ({selector})"
                ) from exc
            if demand.items:
                try:
                    provider, observations = admission_cache.admit_cached(
                        CONTRACT_OBSERVATION,
                        demand.items,
                        work_dir=work_dir / day.isoformat() / "observations",
                        cache_dir=cache,
                        allow_manifest_subset=True,
                    )
                except BatchError as exc:
                    raise SelectorPrepareError(str(exc), stage_status="unresolved") from exc
                admitted_inputs["observations"] = (
                    _selector_manifest_scope(
                        CONTRACT_OBSERVATION, provider, observations, demand.items
                    )
                    if CONTRACT_OBSERVATION in admission_cache.manifests
                    else observations
                )
            result = plugin.resolve(
                day,
                previous_day,
                dict(admitted_inputs, cutoff=cutoff),
                selector,
                instance_id,
                dict(options),
            )
            if isinstance(result, DataError):
                raise SelectorPrepareError(
                    f"Universe data error on {day} for {instance_id} {selector}: {result.cause}",
                    stage_status="failed",
                )
            if isinstance(result, Resolved):
                selection_by_selector[selector] = result.contract
            elif isinstance(result, NormalNull):
                selection_by_selector[selector] = None
            else:
                raise SelectorPrepareError("invalid Universe plugin result", stage_status="failed")

        selected_today = {
            contract for contract in selection_by_selector.values() if contract is not None
        }
        if do_t_catalog_check:
            t_cells = {CoverageCell(FUTURE_CONTRACT_CATALOG, day, product) for product in products}
            try:
                _, t_admitted = admission_cache.admit_cached(
                    FUTURE_CONTRACT_CATALOG,
                    t_cells,
                    work_dir=work_dir / day.isoformat() / "t-catalog",
                    cache_dir=cache,
                    allow_manifest_subset=True,
                )
            except BatchError as exc:
                raise SelectorPrepareError(str(exc), stage_status="unresolved") from exc
            roster: dict[str, set[str]] = {product: set() for product in products}
            with closing(stream := _merged_events(FUTURE_CONTRACT_CATALOG, t_admitted, t_cells)):
                for _, row in stream:
                    if not isinstance(row, Mapping):
                        continue
                    row_product, row_symbol = row.get("product"), row.get("symbol")
                    if isinstance(row_product, str) and isinstance(row_symbol, str):
                        roster.setdefault(row_product, set()).add(
                            _catalog_physical(row_symbol, row_product)
                        )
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
    decision_timing: str,
    execution: joseph_exec.Execution,
    uses_selector: bool,
    expiry_schedule: Mapping[date, tuple[bool, datetime | None]],
) -> Generator[
    date | datetime | SessionCapital | None,
    datetime | tuple[int, float] | None,
    tuple[tuple[tuple[date, DayResult], ...], WeightReplay],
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
    )
    engine, multiplier, margin_rates = create_replay_engine(
        initial_capital=0.0,
        cost_inputs=cost_inputs,
        config=config,
        account=account,
        session_admission=strategy.session_admission,
        execution=execution,
    )
    scheduler = ReplayScheduler(engine, multiplier, margin_rates)
    results: list[tuple[date, DayResult]] = []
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
                request, records = plan_security_engine_day(
                    planner.security,
                    day,
                    planner.execution_reviews.get(day),
                    planner.security_reviews,
                    positions,
                    planner.replay,
                    finalize=day == planner.days[-1],
                    transfer=transfer,
                )
                planner.replay.recorded_decisions.extend(records)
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
            if (planner.daily_open or planner.daily_close) and not planner.uses_selector:
                from joseph_mini.daily_futures import fixed_instrument_points

                stamped = fixed_instrument_points(
                    planner.inputs,
                    day,
                    _instruments(planner.strategy),
                    planner.daily_close,
                    planner.declaration.clock,
                )
            unfinished = scheduler.unfinished_contracts
            carried = {position.symbol for position in positions} | set(unfinished)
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
            elif session_cutoff is not None:
                snapshot = planner.before_day(day, session_cutoff)
            elif planner.uses_selector:
                sources_before_snapshot = len(planner.provenance)
                try:
                    snapshot = planner.before_day(
                        day, datetime.combine(day, time.min, planner.replay.zone)
                    )
                except BatchError as early_error:
                    del planner.provenance[sources_before_snapshot:]
                    try:
                        planner.execution_bars(day, set(), stamped, market_loaded=False)
                    except BatchError as market_error:
                        raise early_error from market_error
                    session_cutoff = min(
                        (stamp for stamp, row in stamped if WeightReplay._row_day(row) == day),
                        default=None,
                    )
                    if session_cutoff is None:
                        raise
                    market_loaded = True
                    snapshot = planner.before_day(day, session_cutoff)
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

                        stamped.extend(
                            dynamic_execution_points(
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
                                clock=planner.declaration.clock,
                            )
                        )
                    else:
                        planner.execution_bars(day, required, stamped, market_loaded=market_loaded)
                    if session_cutoff is None:
                        session_cutoff = min(
                            stamp for stamp, row in stamped if WeightReplay._row_day(row) == day
                        )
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
            bar_rows = planner.replay.load_bars((row for _, row in stamped), bar_arrivals)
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
    return tuple(results), planner.replay
