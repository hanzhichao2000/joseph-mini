"""Strategy universe and framework demand helpers shared by Batch orchestration."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

from joseph_dal import CoverageCell, is_selector

from joseph_mini.batch_providers import BatchError
from joseph_mini.batch_signals import _demand_cells
from joseph_mini.capabilities import (
    FUTURE_BAR,
    FUTURE_BAR_MINUTE,
    FUTURE_BAR_MINUTE_INTERVAL,
    future_bar_minute_cell,
)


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
