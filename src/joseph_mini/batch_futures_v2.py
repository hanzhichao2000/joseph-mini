"""Use admitted session catalogs and directional execution terms in Batch."""

from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from joseph_dal import ContractBinding, CoverageCell

from joseph_mini.batch_admission import AdmissionState
from joseph_mini.batch_config import BatchConfig, canonical_physical_product
from joseph_mini.batch_providers import BatchError
from joseph_mini.batch_universe import instruments
from joseph_mini.capabilities import (
    CONTRACT_OBSERVATION,
    EXECUTION_TERMS,
    FUTURE_BAR,
    FUTURE_BAR_MINUTE,
    FUTURE_CONTRACT_CATALOG,
)
from joseph_mini.futures_terms import FuturesTerms, next_open_bar_end


def validate_strategy(config: BatchConfig, strategy: Any, declaration: Any, timing: str) -> None:
    if declaration is None or timing not in ("same_close", "next_open"):
        raise BatchError(
            "futures execution supports same_close or intraday next_open weight strategies"
        )
    if (
        len(instruments(strategy)) != 1
        or canonical_physical_product(strategy.primary_instrument) is None
        or callable(getattr(strategy, "decide_composite", None))
    ):
        raise BatchError("futures execution requires a single fixed physical futures contract")
    if declaration.clock == FUTURE_BAR:
        raise BatchError("futures execution requires an intraday decision clock")
    if CONTRACT_OBSERVATION in config.dal.sources:
        raise BatchError("futures execution uses future-bar instead of contract-observation")
    if EXECUTION_TERMS not in config.dal.sources:
        raise BatchError(f"futures execution requires a source for {EXECUTION_TERMS}")


def _overnight_opens(
    planned: Any,
    state: AdmissionState,
    work_dir: Path,
    cache_dir: Path | None,
    days: set[date],
) -> dict[date, datetime]:
    """After the first session, an overnight order can fill before the decision clock."""
    from joseph_mini.batch import _merged_events

    if planned.settings.timing != "next_open" or not days:
        return {}
    required = days - {min(days)}
    symbol = planned.strategy.primary_instrument
    cells = planned.demands.get(FUTURE_BAR_MINUTE, set())
    if not cells:
        raise BatchError(f"missing execution bars for {symbol}")
    _, admitted = state.admit_cached(
        FUTURE_BAR_MINUTE,
        cells,
        work_dir=work_dir / "opening-bars",
        cache_dir=cache_dir,
        allow_manifest_subset=True,
        context=state.bar_context(cells, (*getattr(planned.strategy, "warmup_dates", ()), *days)),
    )
    opens: dict[date, datetime] = {}
    with closing(_merged_events(FUTURE_BAR_MINUTE, admitted, cells)) as stream:
        for _, row in stream:
            if row.get("symbol") != symbol:
                continue
            day = date.fromisoformat(str(row["day"]))
            if day not in days:
                continue
            try:
                stamp = next_open_bar_end(row)
            except ValueError as exc:
                raise BatchError(str(exc)) from exc
            if day not in required:
                continue
            interval = row.get("interval", planned.minute_interval)
            if (
                type(interval) is not int
                or interval <= 0
                or interval != planned.minute_interval
                or row.get("_point_observation")
            ):
                raise BatchError(f"invalid opening bar for {symbol} on {day}")
            start = stamp - timedelta(minutes=interval)
            opens[day] = min(opens.get(day, start), start)
    if missing := required - opens.keys():
        raise BatchError(f"missing opening bar for {symbol} on {min(missing)}")
    return opens


def admit_terms(
    planned: Any,
    margin_class: str,
    state: AdmissionState,
    work_dir: Path,
    cache_dir: Path | None,
    provenance: list[dict[str, Any]],
    cutoffs: dict[date, datetime | None],
    cost_cells: set[CoverageCell],
) -> FuturesTerms:
    from joseph_mini.batch import _merged_events

    days = {cell.day for cell in cost_cells if cell.day is not None}
    config = state.config
    strategy = planned.strategy
    opens = (
        _overnight_opens(planned, state, work_dir, cache_dir, days)
        if planned.declaration is not None
        else {day: at for day, at in cutoffs.items() if at is not None}
    )
    symbols = instruments(strategy)
    by_product: dict[str, tuple[str, ...]] = {}
    for symbol in symbols:
        product = canonical_physical_product(symbol)
        if product is None:
            raise BatchError("futures execution requires fixed physical futures contracts")
        by_product[product] = (*by_product.get(product, ()), symbol)
    binding = ContractBinding(
        {(product, day): contracts for product, contracts in by_product.items() for day in days}
    )
    cat_cells = {
        CoverageCell(FUTURE_CONTRACT_CATALOG, day, product)
        for product, day in binding.by_product_day
    }
    term_cells = {CoverageCell(EXECUTION_TERMS, day, None) for day in days}
    demands = {FUTURE_CONTRACT_CATALOG: cat_cells}
    demands[EXECUTION_TERMS] = term_cells
    admitted: dict[str, tuple[str, Any]] = {}
    if EXECUTION_TERMS in (config.dal.lake_snapshots or {}):
        # DAL binds each session's contracts from the pinned catalog in the same request.
        admitted = state.admit_group(
            demands,
            work_dir / EXECUTION_TERMS,
            cache_dir=cache_dir,
            context=state.context_for(
                days, instrument_kind="futures", catalog_products=frozenset(by_product)
            ),
        )
    if not admitted:
        bindings = {EXECUTION_TERMS: binding}
        for capability, cells in demands.items():
            admitted[capability] = state.admit_cached(
                capability,
                cells,
                work_dir=work_dir / capability,
                cache_dir=cache_dir,
                context=state.context_for(
                    days,
                    instrument_kind="futures",
                    contract_binding=bindings.get(capability),
                ),
                allow_manifest_subset=True,
            )
    rows = {}
    for capability, cells in demands.items():
        provider, result = admitted[capability]
        provenance.append(state.read_provenance(capability, provider, result))
        with closing(_merged_events(capability, result, cells)) as stream:
            rows[capability] = [row for _, row in stream]
    try:
        result = FuturesTerms(
            rows[FUTURE_CONTRACT_CATALOG],
            rows[EXECUTION_TERMS],
            margin_class,
            timezone=strategy.timezone,
            opening_cutoffs=opens,
        )
        for day in sorted(days):
            cutoff = cutoffs.get(day)
            if cutoff is None:
                raise BatchError(f"missing decision clock for futures terms on {day}")
            for symbol in symbols:
                result.validate(day, symbol, cutoff)
        return result
    except ValueError as exc:
        raise BatchError(str(exc)) from exc
