"""Strategy universe and framework demand helpers shared by Batch orchestration."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from joseph_dal import CoverageCell, is_selector, parse_selector

from joseph_mini.batch_providers import BatchError
from joseph_mini.batch_signals import _demand_cells
from joseph_mini.capabilities import (
    FUTURE_BAR,
    FUTURE_BAR_MINUTE,
    FUTURE_BAR_MINUTE_INTERVAL,
    FUTURE_CONTRACT_CATALOG,
    future_bar_minute_cell,
)
from joseph_mini.daily_futures import _research_observation_cutoff
from joseph_mini.weight_types import DailySnapshot

if TYPE_CHECKING:
    from joseph_mini.batch_admission import AdmissionState
    from joseph_mini.batch_config import BatchConfig


def instruments(strategy: Any) -> tuple[str, ...]:
    """Return the ordered explicit instruments declared by a weight strategy."""
    primary = getattr(strategy, "primary_instrument", None)
    additional = getattr(strategy, "additional_instruments", ())
    if not isinstance(primary, str) or not primary or primary.strip() != primary:
        raise BatchError("a primary_instrument is required")
    if not isinstance(additional, tuple) or any(
        not isinstance(item, str) or not item or item.strip() != item for item in additional
    ):
        raise BatchError("additional_instruments must be a tuple of nonempty instruments")
    values = (primary, *additional)
    for value in values:
        if any(marker in value for marker in "%@$*") and not is_selector(value):
            raise BatchError(f"invalid or unregistered Universe selector {value!r}")
    if len(set(values)) != len(values):
        raise BatchError("instrument declarations must be unique")
    if additional and not callable(getattr(strategy, "decide_composite", None)):
        raise BatchError("additional instruments require a composite strategy")
    return values


def fixed_catalog_products(strategy: Any) -> tuple[str, ...]:
    """Use only explicitly declared catalog scopes for fixed composite legs."""
    if not callable(getattr(strategy, "decide_composite", None)):
        return ()
    declared_instruments = instruments(strategy)
    if all(map(is_selector, declared_instruments)):
        return ()
    scopes = getattr(strategy, "catalog_products", None)
    if scopes is None:
        if any(map(is_selector, declared_instruments)):
            return ()
        scopes = getattr(strategy, "products", None)
        if isinstance(scopes, tuple):
            scopes = tuple(dict.fromkeys(scopes))
    if (
        not isinstance(scopes, tuple)
        or not scopes
        or any(not isinstance(item, str) or not item or item.strip() != item for item in scopes)
        or len(set(scopes)) != len(scopes)
    ):
        raise BatchError("catalog_products must be a unique nonempty tuple")
    return scopes


def has_selector_evidence(strategy: Any) -> bool:
    children = getattr(strategy, "children", {})
    return callable(getattr(strategy, "selection_evidence", None)) or any(
        callable(getattr(child, "selection_evidence", None)) for child in children.values()
    )


def weight_products(strategy: Any, config: Any) -> tuple[str, ...]:
    """Validate a weight strategy and return its products."""
    products = getattr(strategy, "products", None)
    timezone = getattr(strategy, "timezone", None)
    if (
        not isinstance(products, tuple)
        or not products
        or any(not isinstance(product, str) or not product for product in products)
        or not isinstance(timezone, str)
        or not timezone
    ):
        raise BatchError("a weight strategy declares products and a timezone")
    if getattr(strategy, "planning", "none") != "calendar":
        raise BatchError("a weight strategy opts into calendar planning")
    if not callable(getattr(strategy, "build_targets", None)):
        raise BatchError("a weight strategy builds its targets through build_targets")
    return products


def framework_minute_interval(
    clock: str, strategy_cells: Mapping[str, Iterable[CoverageCell]]
) -> int:
    """The clock's declared interval when the clock is the framework minute capability."""
    if clock == FUTURE_BAR_MINUTE:
        intervals = {cell.interval for cell in strategy_cells.get(clock, ())}
        if len(intervals) == 1 and None not in intervals:
            return int(intervals.pop() or FUTURE_BAR_MINUTE_INTERVAL)
    return FUTURE_BAR_MINUTE_INTERVAL


def framework_cells(
    history: Any, sessions: Any, product: str, interval: int = FUTURE_BAR_MINUTE_INTERVAL
) -> list[CoverageCell]:
    """Contract-day history and replay-session bars for a product."""
    cells = [CoverageCell(FUTURE_BAR, day, product) for day in history]
    cells.extend(CoverageCell(FUTURE_BAR_MINUTE, day, product, interval) for day in sessions)
    return cells


def minute_interval_warning(
    clock: str,
    strategy_cells: Mapping[str, Iterable[CoverageCell]],
    framework: Iterable[CoverageCell],
    component: str,
) -> dict[str, Any] | None:
    """A `minute_interval_mismatch` entry when an instance's minute demands differ in interval."""
    demands: set[tuple[str, int, str]] = set()
    for capability, cells in strategy_cells.items():
        owner = "clock" if capability == clock else component
        demands.update(
            (capability, cell.interval, owner) for cell in cells if cell.interval is not None
        )
    demands.update(
        (cell.capability_id, cell.interval, "framework execution bars")
        for cell in framework
        if cell.interval is not None
    )
    if len({interval for _, interval, _ in demands}) < 2:
        return None
    return {
        "code": "minute_interval_mismatch",
        "demands": [
            {"capability": capability, "interval": interval, "component": owner}
            for capability, interval, owner in sorted(demands)
        ],
    }


def execution_cost_cells(strategy: Any, start: date, end: date) -> set[CoverageCell]:
    """The execution-cost cells one strategy's replay sessions need."""
    from joseph_mini.capabilities import EXECUTION_COSTS

    days = (
        {cell.day for cell in _demand_cells(strategy, start, end) if cell.day is not None}
        if not getattr(strategy, "sessions", ())
        else set(strategy.sessions)
    )
    days.update(getattr(strategy, "review_days", None) or ())
    return {CoverageCell(EXECUTION_COSTS, day, None) for day in days}


def selector_catalog_cells(
    strategy: Any,
    config: Any,
    universe_plugins: Mapping[str, Any],
    previous: Any,
    *,
    ignore_missing: bool = False,
) -> set[CoverageCell]:
    from joseph_mini.capabilities import FUTURE_CONTRACT_CATALOG

    cells: set[CoverageCell] = {
        CoverageCell(FUTURE_CONTRACT_CATALOG, day, product)
        for day in previous
        for product in fixed_catalog_products(strategy)
    }
    from joseph_dal.universe_filter import require_filter

    for selector in filter(is_selector, instruments(strategy)):
        try:
            active = require_filter(dict(universe_plugins), selector)
        except ValueError:
            if ignore_missing:
                continue
            raise
        name = next(key for key, value in universe_plugins.items() if value is active)
        options = config.filters.filters.get(name, {}) if config.filters else {}
        cells.update(active.expand([selector], previous, options).items)
    return cells


def future_bar_minute_cells(
    strategy: Any, days: Any, *, capability: str = FUTURE_BAR_MINUTE, interval: int | None = None
) -> set[CoverageCell]:
    return {
        future_bar_minute_cell(capability, day, product, interval)
        for day in days
        for product in strategy.products
    }


def bind_minute_clock(
    config: Any,
    strategy: Any,
    declaration: Any,
    strategy_cells: dict[str, set[CoverageCell]],
    demands: dict[str, set[CoverageCell]],
    history: tuple[date, ...],
    *,
    instance_id: str,
    state: AdmissionState,
    universe_plugins: Mapping[str, Any],
    expiry_schedule: Mapping[date, tuple[bool, datetime | None]],
    work_dir: Path,
    provenance: list[dict[str, Any]],
) -> None:
    """Bind an explicitly timed product clock before asking DAL for physical minutes.

    A minute stream cannot determine the cutoff used to select that same stream.
    Keep existing fixed, composite and strategy-provided mappings untouched.
    """
    if (
        declaration.clock != FUTURE_BAR_MINUTE
        or not config.decision_cutoffs
        or (config.dal.manifest is None and FUTURE_BAR_MINUTE not in config.dal.revisions)
        or has_selector_evidence(strategy)
        or getattr(strategy, "has_listing_budget", False)
    ):
        return
    declared = instruments(strategy)
    if len(declared) != 1 or not is_selector(declared[0]):
        return
    selector = declared[0]
    product = parse_selector(selector)[0]
    cells = strategy_cells[FUTURE_BAR_MINUTE]
    if (
        strategy.products != (product,)
        or not cells
        or any(cell.symbol != product for cell in cells)
    ):
        return

    from joseph_mini.futures_inputs import FuturesInputs

    calendar = sorted(state.calendar_sessions)
    predecessors = dict(zip(calendar[1:], calendar[:-1], strict=True))
    zone = ZoneInfo(strategy.timezone)
    inputs = FuturesInputs((product,), strategy.timezone, instance_id, instance=instance_id)
    physical: set[CoverageCell] = set()
    bindings: dict[date, DailySnapshot] = {}
    sources: list[dict[str, Any]] = []
    for cell in sorted(cells, key=lambda item: item.day or date.min):
        day = cell.day
        if day is None or day not in history or day not in predecessors:
            raise BatchError(f"missing previous trading session for {selector} on {day}")
        if day not in bindings:
            cutoff = config.decision_cutoffs.get(day)
            if (
                cutoff is None
                or cutoff.utcoffset() is None
                or cutoff.astimezone(zone).date() != day
            ):
                raise BatchError(
                    f"missing or invalid minute selection cutoff for {selector} on {day}"
                )
            previous = predecessors[day]
            plugin, admitted, options, _ = _admit_selector_inputs(
                selector,
                day=day,
                previous_day=previous,
                cutoff=cutoff,
                config=config,
                instance_id=instance_id,
                universe_plugins=universe_plugins,
                admission_cache=state,
                work_dir=work_dir,
                cache=state.cache_dir,
                manifests=state.manifests,
                calendar=calendar,
                expiry_schedule=expiry_schedule,
                provenance=sources,
            )
            bindings[day] = inputs.prepare_snapshot(
                day, previous, cutoff, selector, plugin, admitted, options
            )
        contract = bindings[day].contract
        if contract is None:
            raise BatchError(f"no resolved minute contract for {selector} on {day}")
        physical.add(CoverageCell(FUTURE_BAR_MINUTE, day, contract, cell.interval))
    state.minute_bindings[instance_id] = bindings
    provenance.extend(sources)
    strategy_cells[FUTURE_BAR_MINUTE] = physical
    demands[FUTURE_BAR_MINUTE] = (demands[FUTURE_BAR_MINUTE] - cells) | physical


def bind_minute_grid(
    grid: Mapping[CoverageCell, Any], bindings: Mapping[date, DailySnapshot]
) -> dict[CoverageCell, Any]:
    """Translate only the bound product, preserving physical keys and all clock slots."""
    if not isinstance(grid, Mapping):
        raise TypeError("incremental clock grid must map coverage cells to timestamps")
    physical: dict[CoverageCell, Any] = {}
    for cell, stamps in grid.items():
        if not isinstance(cell, CoverageCell):
            raise TypeError("incremental clock grid requires coverage cells")
        snapshot = bindings.get(cell.day) if cell.day is not None else None
        if (
            snapshot is not None
            and cell.capability_id == FUTURE_BAR_MINUTE
            and cell.symbol == parse_selector(snapshot.selector)[0]
        ):
            cell = replace(cell, symbol=snapshot.contract)
        if cell in physical:
            raise ValueError("duplicate incremental clock cell after minute binding")
        physical[cell] = stamps
    return physical


def bound_minute_snapshot(
    state: AdmissionState,
    instance_id: str,
    day: date,
    previous_day: date,
    selector: str,
    cutoff: datetime,
) -> DailySnapshot | None:
    """Use exactly the decision that bound the minute demand, never rerank it."""
    bindings = getattr(state, "minute_bindings", {}).get(instance_id)
    if bindings is None:
        return None
    snapshot: DailySnapshot | None = bindings.get(day)
    if (
        snapshot is None
        or snapshot.selector != selector
        or snapshot.previous_day != previous_day
        or snapshot.cutoff > cutoff
    ):
        raise BatchError(f"minute selection identity or cutoff mismatch for {selector} on {day}")
    return snapshot


def _admit_selector_inputs(
    selector: str,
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
) -> tuple[Any, dict[str, Any], dict[str, Any], Any]:
    """Admit one selector's T-1 catalog and physical daily-bar inputs at the cutoff."""
    from inspect import signature

    from joseph_dal.daily_selection import DailyBars
    from joseph_dal.universe_filter import DataDemand, require_filter

    from joseph_mini import batch as batch_module
    from joseph_mini.batch_admission import selector_manifest_scope as _selector_manifest_scope

    try:
        plugin = require_filter(dict(universe_plugins), selector)
    except ValueError as exc:
        raise BatchError(
            f"invalid or unregistered Universe selector {selector!r} for {instance_id}"
        ) from exc
    try:
        name = next(key for key, value in universe_plugins.items() if value is plugin)
        options = config.filters.filters.get(name, {}) if config.filters else {}
        observation_cutoff = (
            _research_observation_cutoff(
                parse_selector(selector)[0],
                previous_day,
                cutoff,
                getattr(getattr(config, "dal", None), "research_inputs", None),
            )
            or cutoff
        )
        catalog_demand = plugin.expand([selector], [previous_day], options)
        capability = FUTURE_CONTRACT_CATALOG
        provider, catalog = admission_cache.admit_cached(
            capability,
            catalog_demand.items,
            work_dir=work_dir / day.isoformat() / "catalog",
            cache_dir=cache,
            allow_manifest_subset=True,
            context=admission_cache.context_for(
                calendar,
                cutoff=None if capability in manifests else observation_cutoff,
                instrument_kind="futures",
            ),
        )
        catalog_provenance = batch_module._read_provenance(
            capability, provider, catalog, admission_cache
        )
        if observation_cutoff != cutoff:
            catalog_provenance["observation_cutoff"] = observation_cutoff.isoformat()
            catalog_provenance["observation_cutoff_assumption"] = (
                "research daily availability at 18:00 Asia/Shanghai"
            )
        provenance.append(catalog_provenance)
        visible_catalog = (
            _selector_manifest_scope(capability, provider, catalog, catalog_demand.items)
            if capability in manifests
            else catalog
        )
        admitted_inputs: dict[str, Any] = {
            "catalog": visible_catalog,
            "_observation_cutoff": observation_cutoff,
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
            observation_cutoff,
            selector,
            **({"config": options} if "config" in extra_params else {}),
        )
        by_capability: dict[str, set[CoverageCell]] = {}
        for cell in demand.items:
            by_capability.setdefault(cell.capability_id, set()).add(cell)
        for input_capability, items in sorted(by_capability.items()):
            context = admission_cache.context_for(
                calendar, cutoff=observation_cutoff, instrument_kind="futures"
            )
            # Verify an entire physical replay manifest without applying today's cutoff
            # to its future rows. DailyBars below checks the scoped observation at O.
            verification_context = (
                admission_cache.context_for(calendar, instrument_kind="futures")
                if input_capability == FUTURE_BAR and input_capability in manifests
                else context
            )
            provider, bars_result = admission_cache.admit_cached(
                input_capability,
                items,
                work_dir=work_dir / day.isoformat() / input_capability,
                cache_dir=cache,
                allow_manifest_subset=True,
                context=verification_context,
            )
            provenance.append(
                batch_module._read_provenance(
                    input_capability, provider, bars_result, admission_cache
                )
            )
            scoped_result = (
                _selector_manifest_scope(input_capability, provider, bars_result, items)
                if input_capability in manifests
                else bars_result
            )
            if input_capability == FUTURE_BAR:
                cat_cell = CoverageCell(
                    FUTURE_CONTRACT_CATALOG, previous_day, parse_selector(selector)[0]
                )
                source = bars_result.revisions[0].revision.record.source
                daily_bars = DailyBars(catalog, cat_cell, observation_cutoff, source)
                daily_bars.prepare(
                    DataDemand(frozenset(items)),
                    _admit_from_result(scoped_result),
                    cutoff=observation_cutoff,
                )
                admitted_inputs["daily_bars"] = daily_bars
            else:
                admitted_inputs["observations"] = scoped_result
    except BatchError:
        raise
    except Exception as exc:
        raise BatchError(
            f"Universe catalog or daily input admission failed for "
            f"{instance_id} on {day} ({selector})"
        ) from exc
    return plugin, admitted_inputs, options, catalog_demand.items


def _admit_from_result(result: Any) -> Callable[[frozenset[CoverageCell]], Any]:
    return lambda _missing: result
