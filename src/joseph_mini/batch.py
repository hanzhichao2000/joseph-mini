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
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType, ModuleType
from typing import Any, Protocol, cast, runtime_checkable
from zoneinfo import ZoneInfo

import joseph_exec
import joseph_trading_gw
from joseph_api import RevisionRecord
from joseph_dal import (
    CoverageCell,
    discover_batch_providers,
    resolve_cache_root,
    select_preflight,
)
from joseph_dal.exceptions import DalHostError
from joseph_dal.preflight import GapError, PreflightResult
from joseph_dal.streaming import ScopedRevision, Stream, open_stream
from joseph_dal.verify import AdmittedRevision

from joseph_mini import batch_memory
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
from joseph_mini.batch_authority import AUTHORITY, Authority, resolve_authority
from joseph_mini.batch_config import (
    AccountConfig,
    BatchConfig,
    ConfigError,
    open_configured_execution,
    validate_execution_config,
)
from joseph_mini.batch_pin import _provenance, read_expected_record
from joseph_mini.batch_progress import Progress, ReplayProgress, report
from joseph_mini.batch_providers import BatchError as BatchError  # noqa: PLC0414
from joseph_mini.batch_providers import (
    _admission_error_message,
    _insufficient_coverage,
    offline_settings,
)
from joseph_mini.batch_results import (
    BatchInstanceResult,
    PublishedBatch,
    _WindowReceipt,
    build_results,
    reserve_output,
    write_results,
)
from joseph_mini.daily_securities import DailySecurity, _run_direct_days, adapt_daily
from joseph_mini.decision_host import build_decision_hosts, decision_registries, registered_factory
from joseph_mini.futures_host import FuturesHost, bind_futures
from joseph_mini.oms import discover_order_owners
from joseph_mini.portfolio import EpisodeSizing, SessionCapital, SessionFunding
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
)

CALENDAR = "trading_calendar"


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


@dataclass
class _WeightInputs:
    admitted: Mapping[str, PreflightResult]
    strategy_cells: Mapping[str, set[CoverageCell]]
    cells: Mapping[str, set[CoverageCell]]
    contract_day: Sequence[Mapping[str, Any]]
    windows: Mapping[str, Any] = field(default_factory=dict)
    provenance: list[dict[str, Any]] = field(default_factory=list)


def _stamped_events(stream: Stream[AdmittedRevision, Any]) -> Iterable[tuple[datetime, Any]]:
    while (stamp := stream.peek()) is not None:
        yield stamp, stream.next()


def _merged_events(
    capability: str, result: PreflightResult, cells: set[CoverageCell] | None = None
) -> Generator[tuple[datetime, Any], None, None]:
    if capability == "futures_bars":
        from joseph_mini.daily_futures import daily_events

        yield from daily_events(result, cells)
        return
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
            streams.append(_stamped_events(stack.enter_context(closing(stream))))
        # The stable merge uses revision ID order to break ties, like the former stable sort.
        yield from merge(*streams, key=lambda item: item[0])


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
    funded = isinstance(strategy, DailySecurity)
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
            **({"bar_class": "daily"} if funded else {}),
        ),
        feed=feed,
        route=funded,
        execution=open_configured_execution(config) if funded else None,
    )
    return _run_direct_days(
        engine, strategy, days, plans, multiplier, margin_rates, settings, progress
    )


def _load_plugins(
    names: Sequence[str], *, composed: bool = False
) -> tuple[list[ModuleType], dict[str, type[Any]]]:
    from joseph_mini.plugin_registration import load_plugins

    return load_plugins(names, composed=composed, importer=import_module, error_type=BatchError)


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


def _admit(
    config: BatchConfig,
    capability: str,
    cells: Iterable[CoverageCell],
    providers: Mapping[str, Any],
    *,
    work_dir: Path,
    cache: Path | None,
    manifests: Mapping[str, Mapping[str, Any]],
    revisions: tuple[Path, ...] = (),
    expected_record: RevisionRecord | None = None,
) -> tuple[str, PreflightResult]:
    """Select and preflight revisions once for a capability's combined demand."""
    if capability not in config.dal.sources:
        raise BatchError(f"configure a source for {capability}")
    if (memory := batch_memory.registration(config, capability, providers)) is not None:
        return batch_memory.admit(config, capability, cells, memory)
    try:
        provider_id, result = select_preflight(
            cells,
            config.dal.sources[capability],
            providers,
            work_dir=work_dir,
            cache_dir=cache,
            revisions=revisions,
            manifest=manifests.get(capability),
            expected_record=expected_record,
            persist_manifest=False,
        )
    except GapError as exc:
        raise _insufficient_coverage(capability, exc.gaps) from exc
    except Exception as exc:
        raise BatchError(
            f"data access failed for {capability}: {_admission_error_message(exc)}"
        ) from exc
    return provider_id, result


def _admit_cached(
    config: BatchConfig,
    capability: str,
    cells: Iterable[CoverageCell],
    providers: Mapping[str, Any],
    cache: dict[tuple[str, frozenset[CoverageCell]], tuple[str, PreflightResult]],
    *,
    work_dir: Path,
    cache_dir: Path | None,
    manifests: Mapping[str, Mapping[str, Any]],
    revisions: tuple[Path, ...] = (),
    allow_manifest_subset: bool = False,
) -> tuple[str, PreflightResult]:
    requested = frozenset(cells)
    if isinstance(cache, _AdmissionCache) and capability in cache.pinned:
        return cache.pinned[capability].scoped(requested)
    if isinstance(cache, _AdmissionCache) and cache.window_mode and capability in _GOVERNED:
        if capability not in cache.windows:
            raise BatchError(f"insufficient coverage for {capability}: required cells missing")
        return cache.windows[capability].select(requested)
    manifest = manifests.get(capability)
    if allow_manifest_subset and manifest is not None:
        # DAL validates a replay manifest against its exact demand. Keep that
        # validation and let the caller read only its requested cells.
        try:
            manifest_cells = frozenset(
                CoverageCell(row["capability_id"], date.fromisoformat(row["day"]), row["symbol"])
                for row in manifest["demand"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise BatchError(f"invalid DAL replay manifest for {capability}") from exc
        if missing := requested - manifest_cells:
            raise BatchError(
                f"insufficient coverage for {capability} in replay manifest: "
                f"{len(missing)} missing cells"
            )
        requested = manifest_cells
    key = (capability, requested)
    if key not in cache:
        admitted = _admit(
            config,
            capability,
            key[1],
            providers,
            work_dir=work_dir,
            cache=cache_dir,
            manifests=manifests,
            revisions=revisions,
        )
        if isinstance(cache, _AdmissionCache) and cache.authority and capability in _GOVERNED:
            _validate_window_authority(
                cache.authority.revision, [admitted[1]], lineage_path="lineage.json"
            )
        cache[key] = admitted
    return cache[key]


class _AdmissionCache(dict[tuple[str, frozenset[CoverageCell]], tuple[str, PreflightResult]]):
    def __init__(self) -> None:
        super().__init__()
        self.windows: dict[str, _WindowAdmission] = {}
        self.pinned: dict[str, _PinnedWindow] = {}
        self.window_mode = False
        self.authority: Authority | None = None


def _scope_rows(cells: Iterable[CoverageCell]) -> list[dict[str, str | None]]:
    """Write scope cells in the order DAL writes them into a receipt manifest."""
    return [
        {
            "capability_id": cell.capability_id,
            "day": cell.day.isoformat() if cell.day else None,
            "symbol": cell.symbol,
        }
        for cell in sorted(
            cells,
            key=lambda cell: (
                cell.capability_id,
                cell.day.isoformat() if cell.day else "",
                cell.symbol or "",
            ),
        )
    ]


@dataclass(frozen=True)
class _PinnedWindow:
    """One strict exact-pin admission of a capability's whole demand for one run."""

    capability: str
    cells: frozenset[CoverageCell]
    provider: str
    admitted: PreflightResult
    gaps: frozenset[CoverageCell]

    def scoped(self, cells: Iterable[CoverageCell]) -> tuple[str, PreflightResult]:
        """Derive one demand's result from the admitted revisions without admitting again."""
        requested = frozenset(cells)
        if not requested or not requested <= self.cells:
            raise BatchError(f"invalid scoped demand for {self.capability}")
        if missing := requested & self.gaps:
            gap = GapError(missing)
            raise _insufficient_coverage(self.capability, gap.gaps) from gap
        revisions = []
        rows = []
        for scoped, row in zip(
            self.admitted.revisions, self.admitted.manifest["revisions"], strict=True
        ):
            scope = scoped.scope & requested
            if scope:
                revisions.append(ScopedRevision(scoped.revision, scope, scoped.provider))
                rows.append(
                    {"root": row["root"], "record": row["record"], "scope": _scope_rows(scope)}
                )
        return self.provider, PreflightResult(tuple(revisions), [], {"revisions": rows})


def _selector_manifest_scope(
    capability: str, provider: str, admitted: PreflightResult, cells: Iterable[CoverageCell]
) -> PreflightResult:
    """Expose requested cells from an already fully verified replay manifest."""
    requested = frozenset(cells)
    _, scoped = _PinnedWindow(capability, requested, provider, admitted, frozenset()).scoped(
        requested
    )
    manifest = dict(admitted.manifest)
    manifest["demand"] = _scope_rows(requested)
    manifest["revisions"] = scoped.manifest["revisions"]
    return PreflightResult(scoped.revisions, [], manifest)


class _WindowAdmission:
    """Verified optional coverage, selected as a whole for each actual read demand."""

    def __init__(
        self,
        capability: str,
        cells: Iterable[CoverageCell],
        priority: Sequence[str],
        providers: Mapping[str, Any],
        *,
        work_dir: Path,
        cache_dir: Path,
    ) -> None:
        self.capability = capability
        self.cells = frozenset(cells)
        if not self.cells or any(cell.capability_id != capability for cell in self.cells):
            raise BatchError("window admission requires cells for one capability")
        self.candidates: list[tuple[str, PreflightResult, frozenset[CoverageCell]]] = []
        self._receipts: dict[int, _WindowReceipt] = {}
        for provider in priority:
            try:
                selected, result = cast(Any, select_preflight)(
                    self.cells,
                    [provider],
                    providers,
                    work_dir=work_dir / provider,
                    cache_dir=cache_dir,
                    allow_partial=True,
                    persist_manifest=False,
                )
                gaps = result.gaps
                covered = frozenset(
                    cell for revision in result.revisions for cell in revision.scope
                )
                if (
                    selected != provider
                    or not isinstance(gaps, frozenset)
                    or not gaps <= self.cells
                    or covered != self.cells - gaps
                ):
                    raise ValueError("invalid partial admission result")
            except Exception as exc:
                raise BatchError(
                    f"data access failed for {capability}: {_admission_error_message(exc)}"
                ) from exc
            # A lower provider whose complete coverage is contained in one
            # earlier provider cannot win any whole-demand selection.
            if not any(
                covered <= self.cells - previous_gaps for _, _, previous_gaps in self.candidates
            ):
                self.candidates.append((selected, result, gaps))
            if not gaps:
                break

    def _receipt(self, revision: AdmittedRevision) -> _WindowReceipt:
        # Candidates retain each revision for the life of the window. Session reads
        # share its receipt while maintaining their independent scope records.
        key = id(revision)
        if key not in self._receipts:
            self._receipts[key] = _WindowReceipt(revision.record.model_dump(mode="json"))
        return self._receipts[key]

    def select(self, cells: Iterable[CoverageCell]) -> tuple[str, PreflightResult]:
        requested = frozenset(cells)
        if not requested or not requested <= self.cells:
            raise BatchError(f"invalid scoped demand for {self.capability}")
        for provider, admitted, gaps in self.candidates:
            if requested & gaps:
                continue
            revisions = tuple(
                ScopedRevision(item.revision, item.scope & requested, item.provider)
                for item in admitted.revisions
                if item.scope & requested
            )
            manifest = {
                "revisions": [
                    {
                        "record": dict(self._receipt(item.revision)),
                        "scope": [
                            {
                                "capability_id": cell.capability_id,
                                "day": cell.day.isoformat() if cell.day else None,
                                "symbol": cell.symbol,
                            }
                            for cell in sorted(
                                item.scope,
                                key=lambda cell: (str(cell.day), str(cell.symbol)),
                            )
                        ],
                    }
                    for item in revisions
                ]
            }
            return provider, PreflightResult(revisions, [], manifest)
        raise BatchError(f"insufficient coverage for {self.capability}: required cells missing")


def _window_provenance(
    capability: str, provider: str, result: PreflightResult, window: _WindowAdmission
) -> dict[str, Any]:
    """Record each scoped read without retaining copies of the same admitted receipt."""
    source = _provenance(capability, provider, result)
    rows = sorted(
        zip(result.revisions, result.manifest["revisions"], strict=True),
        key=lambda pair: (pair[1]["record"]["revision_id"], repr(pair[1]["scope"])),
    )
    for revision, (scoped, _) in zip(source["revisions"], rows, strict=True):
        revision["receipt"] = window._receipt(scoped.revision)
    return source


def _read_provenance(
    capability: str, provider: str, result: PreflightResult, cache: Mapping[Any, Any]
) -> dict[str, Any]:
    if isinstance(cache, _AdmissionCache) and capability in cache.windows:
        return _window_provenance(capability, provider, result, cache.windows[capability])
    return _provenance(capability, provider, result)


class _CatalogCells:
    """Keep the provider's coverage cell alongside the payload through a verified stream."""

    def __init__(self, provider: Any) -> None:
        self.provider = provider

    def iter_events_scoped(
        self, revision: AdmittedRevision, capability: str, *, cells: frozenset[CoverageCell]
    ) -> Generator[tuple[CoverageCell, datetime, tuple[CoverageCell, Any]], None, None]:
        legacy = object()
        scoped = getattr(self.provider, "iter_events_scoped", legacy)
        if scoped is legacy:
            events = iter(self.provider.iter_events(revision, capability))
        else:
            if not callable(scoped):
                raise TypeError("iter_events_scoped must be callable")
            events = iter(scoped(revision, capability, cells=cells))
        try:
            for cell, timestamp, row in events:
                yield cell, timestamp, (cell, row)
        finally:
            close = getattr(events, "close", None)
            if close is not None:
                close()


def _catalog_observation_superset(window: _WindowAdmission) -> set[CoverageCell]:
    """Project all symbols in retained verified catalog scopes without choosing a pick."""
    if window.capability != "contract-catalog":
        raise BatchError("observation projection requires a catalog admission")
    cells: set[CoverageCell] = set()
    for _, result, _ in window.candidates:
        for scoped in result.revisions:
            with closing(
                open_stream((scoped,), "contract-catalog", _CatalogCells(scoped.provider))
            ) as stream:
                while stream.peek() is not None:
                    cell, row = stream.next()
                    if not isinstance(row, Mapping):
                        raise BatchError("invalid catalog row in window admission")
                    symbol = row.get("symbol")
                    if (
                        not isinstance(symbol, str)
                        or not symbol
                        or row.get("product") != cell.symbol
                    ):
                        raise BatchError("invalid catalog row in window admission")
                    cells.add(CoverageCell("contract-observation", cell.day, symbol))
    return cells


def _validate_window_authority(
    authority: AdmittedRevision, sources: Iterable[PreflightResult], *, lineage_path: str
) -> dict[str, Any]:
    """Validate the actual selected source revisions and return the unpinned receipt."""
    from joseph_dal.republication import validate_authority

    revisions = [item.revision for result in sources for item in result.revisions]
    if not revisions:
        raise BatchError("invalid contract authority: no selected source revisions")
    try:
        validate_authority(authority, revisions, path=lineage_path)
    except Exception as exc:
        raise BatchError(f"invalid contract authority: {_admission_error_message(exc)}") from exc
    return {
        "capability": "contract-authority",
        "receipt": authority.record.model_dump(mode="json"),
        "pinned": False,
    }


_GOVERNED = frozenset(
    {CONTRACT_DAY, CONTRACT_BARS, "index-bars-5m", "contract-catalog", "contract-observation"}
)


def _prepare_window_admissions(
    config: BatchConfig,
    instances: Sequence[_PlannedStrategy],
    providers: Mapping[str, Any],
    universe_plugins: Mapping[str, Any],
    admission_cache: _AdmissionCache,
    *,
    work_dir: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    """Prepare file-only windows and bind retained fragments to one authority."""
    from joseph_dal.universe_filter import require_filter

    demands: dict[str, set[CoverageCell]] = {}
    for instance in instances:
        strategy = instance.strategy
        days = tuple(getattr(strategy, "sessions", ()))
        history = tuple(getattr(strategy, "warmup_dates", ())) + days
        for capability, cells in instance.demands.items():
            if capability in _GOVERNED:
                demands.setdefault(capability, set()).update(cells)
        if instance.uses_selector:
            previous = [history[history.index(day) - 1] for day in days if history.index(day) > 0]
            demands.setdefault("contract-catalog", set()).update(
                CoverageCell("contract-catalog", day, product)
                for day in previous
                for product in _fixed_catalog_products(strategy)
            )
            for selector in filter(_is_selector, _instruments(strategy)):
                plugin = require_filter(dict(universe_plugins), selector)
                name = next(key for key, value in universe_plugins.items() if value is plugin)
                options = config.filters.filters.get(name, {}) if config.filters else {}
                demands.setdefault("contract-catalog", set()).update(
                    plugin.expand([selector], previous, options).items
                )
            demands.setdefault(CONTRACT_BARS, set()).update(
                CoverageCell(CONTRACT_BARS, day, product)
                for day in days
                for product in strategy.products  # type: ignore[attr-defined]
            )

    authority = admission_cache.authority
    assert authority is not None

    def admit_window(capability: str, cells: set[CoverageCell]) -> None:
        if not cells:
            return
        priority = config.dal.sources.get(capability)
        if not priority or any(providers[name].transports != ("file",) for name in priority):
            raise BatchError(f"window admission requires file-only providers for {capability}")
        admission_cache.windows[capability] = _WindowAdmission(
            capability,
            cells,
            priority,
            providers,
            work_dir=work_dir / capability,
            cache_dir=cache_dir,
        )

    for capability, cells in sorted(demands.items()):
        admit_window(capability, cells)
    if catalog := admission_cache.windows.get("contract-catalog"):
        selected_catalog = [result for _, result, _ in catalog.candidates if result.revisions]
        if selected_catalog:
            _validate_window_authority(
                authority.revision, selected_catalog, lineage_path="lineage.json"
            )
        observations = _catalog_observation_superset(catalog)
        admit_window("contract-observation", observations)
    sources = [
        result
        for window in admission_cache.windows.values()
        for _, result, _ in window.candidates
        if result.revisions
    ]
    _validate_window_authority(authority.revision, sources, lineage_path="lineage.json")
    admission_cache.window_mode = True
    return authority.provenance()


def _admit_pinned(
    config: BatchConfig,
    capability: str,
    cells: Iterable[CoverageCell],
    *,
    required: Iterable[CoverageCell],
    providers: Mapping[str, Any],
    work_dir: Path,
    base_dir: Path,
) -> _PinnedWindow:
    """Admit a capability's exact pins once, for every cell the run can request of it."""
    demand = frozenset(cells)
    revisions = tuple(base_dir / path for path in config.dal.revisions[capability])
    expected_record = None
    if pin := config.dal.expected_records.get(capability):
        try:
            expected_record = read_expected_record(
                base_dir / pin, revisions, config.dal.sources[capability], providers
            )
        except (OSError, ValueError, KeyError) as exc:
            raise BatchError(f"invalid expected record for {capability}") from exc

    def admit(requested: frozenset[CoverageCell], directory: Path) -> tuple[str, PreflightResult]:
        return _admit(
            config,
            capability,
            requested,
            providers,
            work_dir=directory,
            cache=None,
            manifests={},
            revisions=revisions,
            expected_record=expected_record,
        )

    try:
        provider, admitted = admit(demand, work_dir)
        gaps: frozenset[CoverageCell] = frozenset()
    except BatchError as error:
        gap = error.__cause__
        # A strategy's declared cells must be covered before the first session. A cell only
        # a later session can need stays a gap until that session requires it.
        if not isinstance(gap, GapError) or gap.gaps & set(required):
            raise
        gaps = gap.gaps
        if not (covered := demand - gaps):
            # Nothing is covered: each session still reports the cells it requires.
            return _PinnedWindow(
                capability, demand, "", PreflightResult((), [], {"revisions": []}), gaps
            )
        provider, admitted = admit(covered, work_dir.with_name(f"{work_dir.name}-covered"))
    return _PinnedWindow(capability, demand, provider, admitted, gaps)


def _prepare_pinned_calendar(
    config: BatchConfig,
    validated: Sequence[tuple[str, Strategy, _WeightDecisionDeclaration | None, _DecisionSettings]],
    providers: Mapping[str, Any],
    admission_cache: _AdmissionCache,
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
    admission_cache.pinned[CALENDAR] = _admit_pinned(
        config,
        CALENDAR,
        _calendar_cells(first, last),
        required=(),
        providers=providers,
        work_dir=work_dir / CALENDAR,
        base_dir=base_dir,
    )


def _pinned_observation_superset(admitted: PreflightResult) -> set[CoverageCell]:
    """Project every admitted catalog row's contract as a cell a session can observe."""
    cells: set[CoverageCell] = set()
    for scoped in admitted.revisions:
        # One verifying read per revision binds each row by its own day and product.
        with closing(
            _merged_events("contract-catalog", PreflightResult((scoped,), [], {}))
        ) as stream:
            for _, row in stream:
                if not isinstance(row, Mapping):
                    raise BatchError("invalid catalog row in window admission")
                symbol, product = row.get("symbol"), row.get("product")
                try:
                    cell = CoverageCell("contract-catalog", _record_date(row.get("day")), product)
                except (TypeError, ValueError):
                    raise BatchError("invalid catalog row in window admission") from None
                if not isinstance(symbol, str) or not symbol or cell not in scoped.scope:
                    raise BatchError("invalid catalog row in window admission")
                cells.add(CoverageCell("contract-observation", cell.day, symbol))
    return cells


def _prepare_pinned_admissions(
    config: BatchConfig,
    instances: Sequence[_PlannedStrategy],
    providers: Mapping[str, Any],
    universe_plugins: Mapping[str, Any],
    admission_cache: _AdmissionCache,
    *,
    work_dir: Path,
    base_dir: Path,
) -> None:
    """Admit each remaining exact-pinned capability once, before the first replay session."""
    from joseph_dal.universe_filter import require_filter

    start, end = _window(config)
    declared: dict[str, set[CoverageCell]] = {}
    sessions: dict[str, set[CoverageCell]] = {}
    for instance in instances:
        for capability, cells in instance.demands.items():
            if capability in config.dal.revisions:
                declared.setdefault(capability, set()).update(cells)
        if instance.uses_selector:
            strategy = instance.strategy
            days = tuple(getattr(strategy, "sessions", ()))
            history = (*getattr(strategy, "warmup_dates", ()), *days)
            previous = [history[history.index(day) - 1] for day in days if history.index(day) > 0]
            if "contract-catalog" in config.dal.revisions:
                sessions.setdefault("contract-catalog", set()).update(
                    CoverageCell("contract-catalog", day, product)
                    for day in previous
                    for product in _fixed_catalog_products(strategy)
                )
            for selector in filter(_is_selector, _instruments(strategy)):
                try:
                    plugin = require_filter(dict(universe_plugins), selector)
                except ValueError:
                    continue
                name = next(key for key, value in universe_plugins.items() if value is plugin)
                options = config.filters.filters.get(name, {}) if config.filters else {}
                if "contract-catalog" in config.dal.revisions:
                    sessions.setdefault("contract-catalog", set()).update(
                        plugin.expand([selector], previous, options).items
                    )
            if CONTRACT_BARS in config.dal.revisions:
                sessions.setdefault(CONTRACT_BARS, set()).update(
                    CoverageCell(CONTRACT_BARS, day, product)
                    for day in days
                    for product in strategy.products  # type: ignore[attr-defined]
                )
    if "execution-costs" in config.dal.revisions:
        for instance in instances:
            declared.setdefault("execution-costs", set()).update(
                _execution_cost_cells(instance.strategy, start, end)
            )

    def admit(capability: str, cells: set[CoverageCell]) -> _PinnedWindow | None:
        if not cells:
            return None
        window = _admit_pinned(
            config,
            capability,
            cells,
            required=declared.get(capability, ()),
            providers=providers,
            work_dir=work_dir / capability,
            base_dir=base_dir,
        )
        if admission_cache.authority and capability in _GOVERNED and window.admitted.revisions:
            _validate_window_authority(
                admission_cache.authority.revision, [window.admitted], lineage_path="lineage.json"
            )
        return window

    # Observation cells are read from the admitted catalog, so they follow that admission.
    for capability in sorted((declared.keys() | sessions.keys()) - {"contract-observation"}):
        cells = declared.get(capability, set()) | sessions.get(capability, set())
        if window := admit(capability, cells):
            admission_cache.pinned[capability] = window
    catalog = admission_cache.pinned.get("contract-catalog")
    if catalog is None or "contract-observation" not in config.dal.revisions:
        return
    try:
        observations = _pinned_observation_superset(catalog.admitted)
    except BatchError:
        # A row the projection cannot bind is left to the session that reads it.
        return
    if window := admit(
        "contract-observation", observations | declared.get("contract-observation", set())
    ):
        admission_cache.pinned["contract-observation"] = window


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


def _execution_cost_cells(strategy: Strategy, start: date, end: date) -> set[CoverageCell]:
    """The execution-cost cells one strategy's replay sessions need."""
    days = tuple(getattr(strategy, "sessions", ())) or tuple(
        {cell.day for cell in strategy.demands(start, end) if cell.day is not None}
    )
    return {CoverageCell("execution-costs", day, None) for day in days}


def _execution_cost_inputs(
    config: BatchConfig,
    strategy: Strategy,
    start: date,
    end: date,
    providers: Mapping[str, Any],
    admission_cache: dict[tuple[str, frozenset[CoverageCell]], tuple[str, PreflightResult]],
    *,
    work_dir: Path,
    cache_dir: Path | None,
    manifests: Mapping[str, Mapping[str, Any]],
    base_dir: Path,
    provenance: list[dict[str, Any]],
) -> CostInputs:
    from joseph_dal.execution_costs import ExecutionCostInputs

    if isinstance(strategy, DailySecurity) and not config.dal.sources.get("execution-costs"):
        from joseph_mini.daily_securities import DailyCommission

        return DailyCommission(float(config.trading_gateway.params["commission_bp"]))
    provider, admitted = _admit_cached(
        config,
        "execution-costs",
        _execution_cost_cells(strategy, start, end),
        providers,
        admission_cache,
        work_dir=work_dir / "execution-costs",
        cache_dir=cache_dir,
        manifests=manifests,
        revisions=tuple(
            base_dir / path for path in config.dal.revisions.get("execution-costs", ())
        ),
    )
    provenance.append(_provenance("execution-costs", provider, admitted))
    inputs = tuple(
        ExecutionCostInputs(scoped.revision)
        for scoped in admitted.revisions
        if scoped.revision.record.capability_id == "execution-costs"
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
    admission_cache: _AdmissionCache,
    expiry_schedule: dict[date, tuple[bool, datetime | None]],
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
            return window.scoped(requested)
        return _admit(
            config,
            CALENDAR,
            requested,
            providers,
            work_dir=work_dir,
            cache=cache,
            manifests=manifests,
            revisions=revisions,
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
    if callable(plan):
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
    """Validate registrations, plan sessions, resolve demands, then replay and publish a batch.

    A configuration with in-memory providers returns its complete result and writes nothing;
    naming an output directory for it is refused before any plugin or provider is consulted.
    Every other configuration publishes to ``output`` and returns None.
    """
    memory = config.dal.memory is not None
    if memory and output is not None:
        raise BatchError(
            "dal.memory providers serve rows in memory only and cannot publish "
            "to an output directory"
        )
    if not memory and output is None:
        raise BatchError("output directory is required")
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
    if config.filters is not None:
        try:
            from joseph_dal.universe_filter import activate_filters

            universe_plugins = activate_filters(config.filters.plugins)
        except Exception as exc:
            raise BatchError("cannot activate Universe plugins") from exc
    providers = cast(Any, discover_batch_providers)(
        modules,
        offline_config=dict(runtime.values) if runtime is not None else None,
        provider_ids={
            provider for priority in config.dal.sources.values() for provider in priority
        },
    )
    for priority in config.dal.sources.values():
        if any(provider not in providers for provider in priority):
            raise BatchError("source priority references an unregistered provider")

        for provider in priority:
            if (getattr(providers[provider], "memory_batch", False) is True) != memory:
                raise BatchError("source registration must match dal.memory for every provider")

    pinned = bool((config.dal.revisions.keys() - {AUTHORITY}) or config.dal.replay_manifests)
    override = base_dir / config.dal.cache_dir if config.dal.cache_dir is not None else None
    cache = None if pinned or memory else resolve_cache_root(override)
    if (
        output is not None
        and cache is not None
        and (cache.is_relative_to(output.resolve()) or output.resolve().is_relative_to(cache))
    ):
        raise BatchError("cache and output directories must be disjoint")

    validated: list[tuple[str, Strategy, _WeightDecisionDeclaration | None, _DecisionSettings]] = []
    for entry in config.strategies:
        factory = registered_factory(registrations, entry.klass) if not hosts else None
        if not hosts and factory is None:
            raise BatchError("unregistered strategy class")
        try:
            strategy = factory(**entry.params) if factory is not None else hosts[entry.id]
            if attach is not None:
                attach(strategy, entry)
            if hasattr(strategy, "initial_capital") or hasattr(strategy, "commission_config"):
                raise TypeError("strategy must not declare capital or commission")
            strategy = adapt_daily(strategy, config, providers)
            if getattr(strategy, "clock", None) == "research-decision-clock":
                from joseph_mini.daily_futures import bind_research_inputs

                bind_research_inputs(config, strategy, providers, modules, base_dir)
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
            if isinstance(strategy, DailySecurity) or (
                weights and getattr(strategy, "clock", None) == "futures_bars"
            ):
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
            if declaration is not None or isinstance(strategy, DailySecurity)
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
    admission_cache = _AdmissionCache()
    try:
        authority = resolve_authority(
            config, providers, base_dir, cache or resolve_cache_root(), _GOVERNED
        )
    except (ValueError, RuntimeError, OSError, DalHostError) as exc:
        detail = str(exc) if type(exc) is ValueError else _admission_error_message(exc)
        raise BatchError(f"invalid contract authority: {detail}") from exc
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
                    )
                except BatchError:
                    raise
                except Exception as exc:
                    raise BatchError(f"calendar planning failed for {klass}") from exc
            try:
                demands: dict[str, set[CoverageCell]] = {}
                for cell in strategy.demands(start, end):
                    if not isinstance(cell, CoverageCell) or cell.day is None:
                        raise ValueError("expected dated coverage cells")
                    demands.setdefault(cell.capability_id, set()).add(cell)
                strategy_cells = {capability: set(cells) for capability, cells in demands.items()}
                uses_selector = declaration is not None and (
                    any(map(_is_selector, _instruments(strategy)))
                    or bool(_fixed_catalog_products(strategy))
                )
                execution = None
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
                    products = _weight_products(strategy, config)
                    sessions = tuple(getattr(strategy, "sessions", ()))
                    history = (*getattr(strategy, "warmup_dates", ()), *sessions)
                    daily = declaration.clock == "futures_bars" and settings.timing != "same_close"
                    if daily:
                        from joseph_mini.daily_futures import plan_execution_inputs

                        plan_execution_inputs(
                            config, strategy, products, sessions, uses_selector, demands
                        )
                    for product in products:
                        for cell in _framework_cells(
                            history, () if uses_selector or daily else sessions, product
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
                )
            )

        weight_sessions: dict[str | None, tuple[date, ...]] = {}
        for account_id, instance in zip(bindings, instances, strict=True):
            if instance.declaration is not None:
                sessions = tuple(sorted(set(getattr(instance.strategy, "sessions", ()))))
                if weight_sessions.setdefault(account_id, sessions) != sessions:
                    raise BatchError(
                        "weight strategies sharing an account require the same trading sessions"
                    )

        report(progress, "admission", 0, len(instances))
        if authority is not None:
            authority_days = {
                day
                for instance in instances
                for field_name in ("warmup_dates", "sessions")
                for day in getattr(instance.strategy, field_name, ())
            }
            if not authority_days:
                authority_days.update(
                    start + timedelta(days=i) for i in range((end - start).days + 1)
                )
            _, selected = _admit(
                config,
                AUTHORITY,
                {CoverageCell(AUTHORITY, day, None) for day in authority_days},
                providers,
                work_dir=pinned_work / "authority",
                cache=None,
                manifests={},
                revisions=(authority.root,),
            )
            if (
                len(selected.revisions) != 1
                or selected.revisions[0].revision.record != authority.revision.record
            ):
                raise BatchError("contract authority changed during admission")
            _enter_replay_verification(replay_scope, [authority.revision])
        if config.dal.revisions.keys() - {AUTHORITY}:
            _prepare_pinned_admissions(
                config,
                instances,
                providers,
                universe_plugins,
                admission_cache,
                work_dir=pinned_work,
                base_dir=base_dir,
            )
            _enter_replay_verification(
                replay_scope,
                (
                    scoped.revision
                    for window in admission_cache.pinned.values()
                    for scoped in window.admitted.revisions
                ),
            )
        authority_provenance = authority.provenance() if authority else None
        if not pinned and AUTHORITY in config.dal.sources:
            assert cache is not None
            authority_provenance = _prepare_window_admissions(
                config,
                instances,
                providers,
                universe_plugins,
                admission_cache,
                work_dir=Path(temp) / "window",
                cache_dir=cache,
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
                provider, admitted = _admit_cached(
                    config,
                    capability,
                    cells,
                    providers,
                    admission_cache,
                    work_dir=Path(temp) / "replay" / instance_id / str(demand_index),
                    cache_dir=cache,
                    manifests=manifests,
                    revisions=tuple(base_dir / p for p in config.dal.revisions.get(capability, ())),
                    allow_manifest_subset=instance.uses_selector and capability == CONTRACT_BARS,
                )
                if isinstance(strategy, DailySecurity) and capability == "daily_bars":
                    source = _provenance(capability, provider, admitted)
                    with closing(stream := _merged_events(capability, admitted)):
                        events[capability] = [
                            strategy.at_close(arrival, row) for arrival, row in stream
                        ]
                elif declaration is None:
                    decoded, source = _decode(capability, provider, admitted)
                    with closing(decoded):
                        events[capability] = list(decoded)
                else:
                    source = _read_provenance(capability, provider, admitted, admission_cache)
                    admitted_inputs[capability] = admitted
                    if capability == CONTRACT_DAY:
                        with closing(stream := _merged_events(capability, admitted)):
                            events[capability] = [row for _, row in stream]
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
                    for _, admitted, _ in window.candidates
                    for scoped in admitted.revisions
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
            progress, (len(getattr(i.strategy, "sessions", ())) for i in instances)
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
                    )
                    if CONTRACT_DAY in admission_cache.windows:
                        with closing(
                            stream := _weight_events(
                                weight_inputs,
                                CONTRACT_DAY,
                                instance.demands[CONTRACT_DAY],
                                optional=True,
                            )
                        ):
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
            describe = getattr(strategy, "describe", None)
            published.append(
                BatchInstanceResult(
                    instance_id,
                    klass,
                    days,
                    provenance,
                    instance.settings.timing,
                    planning=instance.planning,
                    sessions=tuple(getattr(strategy, "sessions", ())),
                    warmup_dates=tuple(getattr(strategy, "warmup_dates", ())),
                    identity=describe() if callable(describe) else {},
                    decisions=list(strategy.decisions) if hasattr(strategy, "decisions") else [],
                    decisions_recorded=hasattr(strategy, "decisions"),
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
                    decisions=list(strategy.decisions) if hasattr(strategy, "decisions") else [],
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


def _instruments(strategy: Strategy) -> tuple[str, ...]:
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
    if len(set(values)) != len(values):
        raise BatchError("instrument declarations must be unique")
    if additional and not callable(getattr(strategy, "decide_composite", None)):
        raise BatchError("additional instruments require a composite strategy")
    return values


def _fixed_catalog_products(strategy: Strategy) -> tuple[str, ...]:
    """Use only explicitly declared catalog scopes for fixed composite legs."""
    if not callable(getattr(strategy, "decide_composite", None)):
        return ()
    instruments = _instruments(strategy)
    if all(map(_is_selector, instruments)):
        return ()
    scopes = getattr(strategy, "catalog_products", None)
    if scopes is None:
        if any(map(_is_selector, instruments)):
            return ()  # The declared dynamic selectors supply the catalog scope.
        scopes = getattr(strategy, "products", None)
    if (
        not isinstance(scopes, tuple)
        or not scopes
        or any(not isinstance(item, str) or not item or item.strip() != item for item in scopes)
        or len(set(scopes)) != len(scopes)
    ):
        raise BatchError("catalog_products must be a unique nonempty tuple")
    return scopes


def _is_selector(value: str) -> bool:
    return any(marker in value for marker in "%@$*")


def _weight_products(strategy: Strategy, config: BatchConfig) -> tuple[str, ...]:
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
    if not isinstance(strategy, TargetBuilder) or not callable(strategy.build_targets):
        raise BatchError("a weight strategy builds its targets through build_targets")
    return products


def _framework_cells(
    history: Sequence[date], sessions: Sequence[date], product: str
) -> list[CoverageCell]:
    """Contract-day rows for every planned trading day and bars for the replay sessions."""
    cells = [CoverageCell(CONTRACT_DAY, day, product) for day in history]
    cells.extend(CoverageCell(CONTRACT_BARS, day, product) for day in sessions)
    return cells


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
                    cell = CoverageCell(
                        capability, _trading_day(row.get("day"), capability), row["subject"]
                    )
                    if cell not in selected:
                        raise ValueError("subject does not match an admitted cell")
        cache[day] = _ParsedWindow(events, window)
    view = _decision_view(
        cache[day].view_at(stamp, dated_capabilities={CONTRACT_DAY}, verified_clock=verified_clock)
    )
    if selection_history is not None:
        object.__setattr__(view, "_selection_history", tuple(selection_history))
    decision = _call_weight_decision(strategy, stamp, view)
    if views is not None:
        if stamp in views:
            raise BatchError(f"duplicate decision view at {stamp}")
        views[stamp] = view
    return decision


def _coalesce_scoped_revisions(
    revisions: Sequence[ScopedRevision[AdmittedRevision]],
) -> tuple[ScopedRevision[AdmittedRevision], ...]:
    entries: list[tuple[AdmittedRevision, set[CoverageCell], Any]] = []
    first_index: dict[tuple[int, int], int] = {}
    for scoped in revisions:
        key = (id(scoped.revision), id(scoped.provider))
        index = first_index.get(key)
        if index is not None and not entries[index][1] & scoped.scope:
            entries[index][1].update(scoped.scope)
        else:
            first_index.setdefault(key, len(entries))
            entries.append((scoped.revision, set(scoped.scope), scoped.provider))
    return tuple(
        ScopedRevision(revision, frozenset(scope), provider)
        for revision, scope, provider in entries
    )


def _ordered_weight_days(
    strategy: _WeightStrategy,
    declaration: _WeightDecisionDeclaration,
    inputs: _WeightInputs,
    days: tuple[date, ...],
    calendar: tuple[date, ...],
    keep_views: bool = False,
    selection_history: list[Any] | None = None,
) -> Generator[datetime | tuple[list[WeightDecision], dict[datetime, AsOfView]] | None, None, None]:
    """Deliver each trading day's decisions to the settled-day engine in session order."""
    clock = declaration.clock
    cells = inputs.strategy_cells[clock]
    admitted = inputs.admitted.get(clock)
    shared = isinstance(strategy, FuturesHost)
    verified_clock = None
    history = None
    window_clock_provenance: list[dict[str, Any]] = []
    clock_request = getattr(strategy, "incremental_clock_request", None)
    if clock_request is not None and selection_history is None:
        from joseph_mini._clock_admission import _admit_incremental_clock

        try:
            request = clock_request()
            if request is not None:
                grid, fields = request
                if set(grid) != cells:
                    raise ValueError("incremental clock grid must cover all declared clock cells")
                if admitted is None:
                    window = inputs.windows[clock]
                    revisions = []
                    for day in sorted({cell.day for cell in cells}, key=str):
                        provider, result = window.select(
                            {cell for cell in cells if cell.day == day}
                        )
                        revisions.extend(result.revisions)
                        window_clock_provenance.append(
                            _window_provenance(clock, provider, result, window)
                        )
                    admitted = PreflightResult(
                        _coalesce_scoped_revisions(revisions), [], {"revisions": []}
                    )
                from joseph_dal import verify as dal_verify

                covers = getattr(dal_verify, "replay_verification_covers", None)
                keep_history = (
                    set(inputs.strategy_cells) == {clock}
                    and covers is not None
                    and covers(scoped.revision for scoped in admitted.revisions)
                )
                proof = _admit_incremental_clock(
                    clock, admitted, grid, fields, keep_history=keep_history
                )
                verified_clock, history = proof.capability, proof.history
                if history is not None and window_clock_provenance:
                    inputs.provenance.extend(window_clock_provenance)
                del request, grid
        except (TypeError, ValueError) as exc:
            raise BatchError(f"incremental clock admission failed: {exc}") from exc
    if history is not None:
        for day in days:
            first_day = _window_days(day, calendar, declaration.lookback_sessions)[0]
            start, _ = history.window(first_day, day)
            first_index, stop = history.window(day, day)
            yield history.timestamps[first_index] if first_index < stop else None
            day_decisions: list[WeightDecision] = []
            day_views: dict[datetime, AsOfView] = {}
            view = None
            try:
                for index in range(first_index, stop):
                    stamp = history.timestamps[index]
                    if index > first_index and history.timestamps[index - 1] == stamp and shared:
                        continue
                    view = _decision_view(history.view(clock, stamp, start, stop))
                    decision = _call_weight_decision(strategy, stamp, view)
                    if keep_views:
                        if stamp in day_views:
                            raise BatchError(f"duplicate decision view at {stamp}")
                        day_views[stamp] = view
                    day_decisions.append(decision)
            except BaseException:
                day_views.clear()
                view = None
                raise
            view = None
            yield day_decisions, day_views
        return

    cache: dict[date, _ParsedWindow] = {}
    for day in days:
        decisions: list[WeightDecision] = []
        day_views = {}
        with closing(stream := _weight_events(inputs, clock, _cells_on(cells, (day,)))):
            day_events = (
                (stamp, row) for stamp, row in stream if _trading_day(row.get("day"), clock) == day
            )
            first = next(day_events, None)
            yield first[0] if first is not None else None
            try:
                for stamp, _ in chain((first,) if first is not None else (), day_events):
                    if shared and decisions and decisions[-1].as_of == stamp:
                        continue
                    decisions.append(
                        _weight_decisions(
                            strategy,
                            declaration,
                            inputs,
                            day,
                            calendar,
                            stamp,
                            cache,
                            verified_clock,
                            day_views if keep_views else None,
                            selection_history,
                        )
                    )
            except BaseException:
                day_views.clear()
                raise
        yield decisions, day_views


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
    admission_cache: dict[tuple[str, frozenset[CoverageCell]], tuple[str, PreflightResult]],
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
    days = tuple(sorted(set(getattr(strategy, "sessions", ()))))
    if not days or days[0] < start or days[-1] > end:
        raise BatchError(
            "a weight strategy needs planned replay days within the configured interval"
        )
    calendar = tuple(sorted({*getattr(strategy, "warmup_dates", ()), *days}))
    daily_open = declaration.clock == "futures_bars" and decision_timing == "next_open"
    daily_close = decision_timing == "next_close"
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
        strategy.products,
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
                provider, admitted = _admit_cached(
                    config,
                    "contract-catalog",
                    demand.items,
                    providers,
                    admission_cache,
                    work_dir=work_dir / day.isoformat() / "catalog",
                    cache_dir=cache,
                    manifests=manifests,
                    revisions=tuple(
                        base_dir / p for p in config.dal.revisions.get("contract-catalog", ())
                    ),
                    allow_manifest_subset=True,
                )
                provenance.append(
                    _read_provenance("contract-catalog", provider, admitted, admission_cache)
                )
                for cell in demand.items:
                    if cell in gathered:
                        continue
                    gathered[cell] = (
                        _selector_manifest_scope("contract-catalog", provider, admitted, {cell})
                        if "contract-catalog" in manifests
                        else admitted
                    )
            for product in _fixed_catalog_products(strategy):
                cell = CoverageCell("contract-catalog", previous_day, product)
                if cell in gathered:
                    continue
                provider, admitted = _admit_cached(
                    config,
                    "contract-catalog",
                    {cell},
                    providers,
                    admission_cache,
                    work_dir=work_dir / day.isoformat() / "catalog",
                    cache_dir=cache,
                    manifests=manifests,
                    revisions=tuple(
                        base_dir / p for p in config.dal.revisions.get("contract-catalog", ())
                    ),
                    allow_manifest_subset=True,
                )
                provenance.append(
                    _read_provenance("contract-catalog", provider, admitted, admission_cache)
                )
                gathered[cell] = (
                    _selector_manifest_scope("contract-catalog", provider, admitted, {cell})
                    if "contract-catalog" in manifests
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
                    capability = "contract-catalog"
                    provider, catalog = _admit_cached(
                        config,
                        capability,
                        catalog_demand.items,
                        providers,
                        admission_cache,
                        work_dir=work_dir / day.isoformat() / "catalog",
                        cache_dir=cache,
                        manifests=manifests,
                        revisions=tuple(
                            base_dir / p for p in config.dal.revisions.get(capability, ())
                        ),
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
                        capability = "contract-observation"
                        provider, observations = _admit_cached(
                            config,
                            capability,
                            demand.items,
                            providers,
                            admission_cache,
                            work_dir=work_dir / day.isoformat() / "observations",
                            cache_dir=cache,
                            manifests=manifests,
                            revisions=tuple(
                                base_dir / p for p in config.dal.revisions.get(capability, ())
                            ),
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
                    raise BatchError("fixed composite contract-catalog admission failed") from exc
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
        cells = {CoverageCell(CONTRACT_BARS, day, product) for product in products}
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
                provider, admitted = _admit_cached(
                    config,
                    CONTRACT_BARS,
                    missing_cells,
                    providers,
                    admission_cache,
                    work_dir=work_dir / day.isoformat() / "execution-bars",
                    cache_dir=cache,
                    manifests=manifests,
                    revisions=tuple(
                        base_dir / p for p in config.dal.revisions.get(CONTRACT_BARS, ())
                    ),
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

        validate_history_clock(inputs.strategy_cells["futures_bars"], calendar)
    ordered = _ordered_weight_days(
        strategy,
        declaration,
        inputs,
        days,
        calendar,
        keep_views=bool(execution.capabilities),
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
                from joseph_mini.daily_futures import fixed_execution_points

                symbol = _instruments(strategy)[0]
                stamped = fixed_execution_points(inputs, day, symbol, daily_close)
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
            if session_cutoff is not None:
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
            if uses_selector and snapshot is not None:
                required = carried | {
                    item.contract for item in current_snapshots[day] if item.contract is not None
                }
                if required:
                    if daily_open:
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
                item.contract is not None for item in current_snapshots[day]
            )
            allocation = yield SessionCapital(
                eligible, results[-1][1].capital if results else 0.0, bool(positions or unfinished)
            )
            assert isinstance(allocation, tuple)
            count, transfer = allocation
            if eligible:
                replay.share = policy.share(count)
            value = next(ordered)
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

                last_resize: datetime | None = None

                def resize_target(
                    index: int,
                    symbol: str,
                    quantity: float,
                    active: bool,
                    pending: bool,
                    *,
                    session: date = day,
                    current_plan: ReplayDay = plan,
                    current_policy: EpisodeSizing = runtime_policy,
                    sizing_inputs: dict[
                        str, tuple[str, float, float, float]
                    ] = runtime_sizing_inputs,
                ) -> float:
                    nonlocal last_resize
                    sizing = replay.opportunity_sizing.get((session, index))
                    if sizing is None:
                        return quantity
                    product, weight, price, contract_multiplier = sizing
                    _, _, managed, bars = current_plan.opportunities[index]
                    stamp = bars[symbol].timestamp
                    # Simultaneous legs see the same pre-trade balances. Start the
                    # episode once, before sizing the first leg of a flat account.
                    if (
                        stamp != last_resize
                        and not active
                        and not pending
                        and instance_id in current_policy._episode_shares
                    ):
                        current_policy.release(instance_id)
                        sizing_inputs.clear()
                    last_resize = stamp
                    for old in managed - {symbol}:
                        current_policy.sizings.pop((instance_id, old), None)
                        sizing_inputs.pop(old, None)
                    if symbol not in sizing_inputs or sizing_inputs[symbol][1] != weight:
                        sizing_inputs[symbol] = (symbol, weight, price, contract_multiplier)
                    quantity = current_policy.target(
                        product, symbol, weight, price, contract_multiplier, instance=instance_id
                    )
                    share = current_policy.episode_share(product, instance_id)
                    replay.context[(session, index)].update(
                        share=share, notional=share * abs(weight)
                    )
                    return quantity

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
                    funding_timestamp=(replay._local(session_cutoff) if session_cutoff else None),
                    resize_target=resize_target,
                )
            finally:
                engine._liquidation_timestamp = None
                engine._feed._liquidation_bar_visible = None
                engine._strict_session_order = False
                engine.set_decision_views({})
                views.clear()
                day_views.clear()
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
