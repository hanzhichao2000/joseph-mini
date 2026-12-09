"""Plan and replay configured strategies through the settled-day engine."""

import json
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import ExitStack, closing
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta
from difflib import get_close_matches
from hashlib import sha256
from heapq import merge
from importlib import import_module
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType, ModuleType
from typing import Any, Protocol, cast, runtime_checkable
from zoneinfo import ZoneInfo

import joseph_trading_gw
from joseph_dal import (
    CoverageCell,
    discover_batch_providers,
    select_preflight,
)
from joseph_dal.exceptions import DalHostError
from joseph_dal.preflight import GapError, PreflightResult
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
from joseph_mini.batch_config import BatchConfig
from joseph_mini.batch_results import BatchInstanceResult, reserve_output, write_results
from joseph_mini.portfolio import EqualNotionalAllocation, SessionCapital, SessionFunding
from joseph_mini.runtime import RuntimeContext
from joseph_mini.trading.day_engine import CostInputs, DayResult, TradingDayEngine
from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.models import Bar, Position
from joseph_mini.weights import (
    CONTRACT_BARS,
    CONTRACT_DAY,
    DailySnapshot,
    WeightDecision,
    WeightReplay,
    WeightStrategyError,
    _SharedContractRows,
)

CALENDAR = "trading_calendar"


class BatchError(ValueError):
    """An error with a diagnostic safe to show at the CLI boundary."""


def _validate_capabilities(
    names: Iterable[str], providers: Mapping[str, Any], *, context: str
) -> None:
    registered = {name for provider in providers.values() for name in provider.capabilities}
    for name in sorted(names):
        if name not in registered:
            closest = get_close_matches(name, sorted(registered), n=1, cutoff=0)
            suggestion = f"; closest registered capability: {closest[0]}" if closest else ""
            raise BatchError(f"unknown capability {name!r} for {context}{suggestion}")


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


@dataclass
class _WeightInputs:
    admitted: Mapping[str, PreflightResult]
    strategy_cells: Mapping[str, set[CoverageCell]]
    cells: Mapping[str, set[CoverageCell]]
    contract_day: Sequence[Mapping[str, Any]]


@dataclass(frozen=True, eq=False)
class _ResultKey:
    """Identity key that retains the admitted result for the life of the cache."""

    result: PreflightResult

    def __hash__(self) -> int:
        return id(self.result)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ResultKey) and self.result is other.result


class _AdmissionCache(dict[tuple[str, frozenset[CoverageCell]], tuple[str, PreflightResult]]):
    """Per-run manifest demand and revision-scope indexes."""

    def __init__(self) -> None:
        super().__init__()
        self.demands: dict[str, frozenset[CoverageCell]] = {}
        self.scopes: dict[_ResultKey, dict[CoverageCell, list[int]]] = {}
        self.provenance: dict[tuple[str, str, _ResultKey], dict[str, Any]] = {}
        self.scoped_provenance: dict[
            tuple[str, str, _ResultKey, frozenset[CoverageCell]], dict[str, Any]
        ] = {}
        self.prepared: dict[str, dict[str, Any]] | None = None
        self.prepared_results: dict[str, tuple[str, PreflightResult]] = {}
        self.prepared_providers: dict[str, str] = {}


def _index_admitted(cache: _AdmissionCache, result: PreflightResult) -> None:
    identity = _ResultKey(result)
    if identity not in cache.scopes:
        index: dict[CoverageCell, list[int]] = {}
        for position, revision in enumerate(result.revisions):
            for cell in revision.scope:
                index.setdefault(cell, []).append(position)
        cache.scopes[identity] = index


def _daily_admitted(
    cache: _AdmissionCache, result: PreflightResult, cells: Iterable[CoverageCell]
) -> PreflightResult:
    """Restrict a validated result before downstream per-revision checks."""
    requested = frozenset(cells)
    if cache.prepared is not None:
        # Preparation returns short-lived, already scoped admissions. Do not
        # retain them in the run-wide index.
        revisions = tuple(
            ScopedRevision(item.revision, scope, item.provider)
            for item in result.revisions
            if (scope := item.scope & requested)
        )
        return PreflightResult(revisions, result.journal, result.manifest)
    _index_admitted(cache, result)
    identity = _ResultKey(result)
    positions = sorted({i for cell in requested for i in cache.scopes[identity].get(cell, ())})
    revisions = tuple(
        ScopedRevision(item.revision, item.scope & requested, item.provider)
        for i in positions
        for item in (result.revisions[i],)
    )
    return PreflightResult(revisions, result.journal, result.manifest)


def _stamped_events(stream: Stream[AdmittedRevision, Any]) -> Iterable[tuple[datetime, Any]]:
    while (stamp := stream.peek()) is not None:
        yield stamp, stream.next()


def _merged_events(
    capability: str, result: PreflightResult, cells: set[CoverageCell] | None = None
) -> Generator[tuple[datetime, Any], None, None]:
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


def _payloads(
    events: Generator[tuple[datetime, Any], None, None],
) -> Generator[Any, None, None]:
    with closing(events):
        for _, event in events:
            yield event


def _decode(
    capability: str, provider: str, result: PreflightResult, cells: set[CoverageCell] | None = None
) -> tuple[Generator[Any, None, None], dict[str, Any]]:
    """Return provenance and a lazy stream; consumers must close the stream."""
    return _payloads(_merged_events(capability, result, cells)), _provenance(
        capability, provider, result
    )


def _provenance(capability: str, provider: str, result: PreflightResult) -> dict[str, Any]:
    revisions: list[dict[str, Any]] = []
    for row in sorted(
        result.manifest["revisions"],
        key=lambda row: (row["record"]["revision_id"], repr(row["scope"])),
    ):
        record = row["record"]
        revisions.append(
            {
                "source": record["source"],
                "revision_id": record["revision_id"],
                "content_digest": record["content_digest"],
                "scope": row["scope"],
            }
        )
    return {
        "capability": capability,
        "provider": provider,
        "revisions": revisions,
    }


def _cached_provenance(
    cache: _AdmissionCache,
    capability: str,
    provider: str,
    result: PreflightResult,
    manifests: Mapping[str, Mapping[str, Any]],
    cells: Iterable[CoverageCell] | None = None,
) -> dict[str, Any]:
    if capability not in manifests:
        return _provenance(capability, provider, result)
    key = (capability, provider, _ResultKey(result))
    if key not in cache.provenance:
        cache.provenance[key] = _provenance(capability, provider, result)
    if cells is not None:
        requested = frozenset(cells)
        scoped_key = (*key, requested)
        if scoped_key not in cache.scoped_provenance:
            base = cache.provenance[key]
            revisions = []
            for revision in base["revisions"]:
                scope = [
                    row
                    for row in revision["scope"]
                    if CoverageCell(
                        row["capability_id"],
                        date.fromisoformat(row["day"]) if row["day"] else None,
                        row["symbol"],
                    )
                    in requested
                ]
                if scope:
                    revisions.append({**revision, "scope": scope})
            cache.scoped_provenance[scoped_key] = {**base, "revisions": revisions}
        return dict(cache.scoped_provenance[scoped_key])
    # The nested revision data is owned by the admission and only read until
    # serialization; each instance receives its own top-level record.
    return dict(cache.provenance[key])


def _replay(
    config: BatchConfig,
    strategy: _DirectStrategy,
    events: Mapping[str, Sequence[Any]],
    initial_capital: float,
    cost_inputs: CostInputs,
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
        gateway=joseph_trading_gw.open_session(config.gateway, feed=feed, cost_inputs=cost_inputs),
        feed=feed,
    )
    results: list[tuple[date, DayResult]] = []
    positions: tuple[Position, ...] = ()
    for day in days:
        plan = plans[day](positions)
        multiplier.update(plan.multiplier)
        margin_rates.update(plan.margin_rates)
        result = engine.replay_target_day(
            trading_date=day,
            opportunities=plan.opportunities,
            contract_bars=plan.bars,
            settlement_price=plan.settlement_price,
            margin_rates=plan.margin_rates,
            settlement_timestamp=plan.settlement_timestamp,
            finalize=day == days[-1],
        )
        results.append((day, result))
        positions = result.positions
    if hasattr(strategy, "decisions"):
        records = list(strategy.decisions)
        for day, result in results:
            recorded = sum(1 for record in records if _record_date(record["trading_date"]) == day)
            if recorded != len(result.allocations):
                raise BatchError(f"recorded decisions do not match opportunities on {day}")
    return tuple(results)


def _load_plugins(names: Sequence[str]) -> tuple[list[ModuleType], dict[str, type[Any]]]:
    modules: list[ModuleType] = []
    strategies: dict[str, type[Any]] = {}
    for name in names:
        try:
            module = import_module(name)
        except Exception as exc:
            raise BatchError(f"cannot import plugin {name}") from exc
        exports = vars(module)
        if "STRATEGIES" not in exports and "DAL_PROVIDERS" not in exports:
            raise BatchError(f"plugin {name} declares neither strategies nor providers")
        registrations = exports.get("STRATEGIES", {})
        if not isinstance(registrations, Mapping):
            raise BatchError(f"invalid strategy registrations in plugin {name}")
        for key, strategy in registrations.items():
            if not isinstance(key, str) or not key or not isinstance(strategy, type):
                raise BatchError(f"invalid strategy registration in plugin {name}")
            if key in strategies:
                raise BatchError(f"duplicate strategy registration in plugin {name}")
            strategies[key] = strategy
        modules.append(module)
    return modules, strategies


def _record_date(value: Any) -> date:
    return value if type(value) is date else date.fromisoformat(str(value)[:10])


def _window(config: BatchConfig) -> tuple[date, date]:
    if config.start is None or config.end is None:
        raise BatchError("start and end dates are required")
    return config.start, config.end


_DAL_LAYER_ROOTS = frozenset(
    {"joseph_dal", "joseph_dal_tsl", "joseph_dal_universe_futures", "joseph_api"}
)
# DAL reports designed, command-boundary-safe diagnostics as DalHostError or
# ValueError (for example "cache overlap conflict ..."); anything else may
# carry paths or provider-internal detail.
_DESIGNED_DIAGNOSTICS = (DalHostError, ValueError)


def _raised_in_dal_layer(exc: BaseException) -> bool:
    trace = exc.__traceback__
    while trace is not None and trace.tb_next is not None:
        trace = trace.tb_next
    module = trace.tb_frame.f_globals.get("__name__", "") if trace is not None else ""
    return module.split(".")[0] in _DAL_LAYER_ROOTS


def _admission_error_message(exc: Exception) -> str:
    """Expose messages the DAL layer designs for the command boundary; type only otherwise.

    First-party exception classes are shown as designed wherever they are
    raised, and designed ValueError/DalHostError diagnostics are shown when
    raised inside the DAL layer; such messages may name local files (the
    user's own paths, as DAL's receipt errors do). Anything else is reduced to
    its exception type so provider-internal detail cannot leak. These checks
    are a presentation policy, not a security boundary against in-process
    plugins, which can spoof module metadata.
    """
    if type(exc).__module__.split(".")[0] in _DAL_LAYER_ROOTS:
        return str(exc)
    if isinstance(exc, _DESIGNED_DIAGNOSTICS) and _raised_in_dal_layer(exc):
        return str(exc)
    return type(exc).__name__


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
    validated_demand: frozenset[CoverageCell] | None = None,
    provider_ids: Sequence[str] | None = None,
) -> tuple[str, PreflightResult]:
    """Select and preflight revisions once for a capability's combined demand."""
    if capability not in config.dal.sources:
        raise BatchError(f"configure a source for {capability}")
    requested = frozenset(cells)
    manifest = manifests.get(capability)
    if manifest is not None:
        manifest_cells = (
            validated_demand
            if validated_demand is not None
            else _manifest_demand(capability, manifest)
        )
        if missing := requested - manifest_cells:
            raise BatchError(_replay_gap_message(capability, missing))
    try:
        provider_id, result = select_preflight(
            requested,
            provider_ids if provider_ids is not None else config.dal.sources[capability],
            providers,
            work_dir=work_dir,
            cache_dir=cache,
            revisions=revisions,
            manifest=manifests.get(capability),
        )
    except GapError as exc:
        if manifest is not None:
            raise BatchError(_replay_gap_message(capability, exc.gaps)) from exc
        missing_days = sorted({cell.day.isoformat() for cell in exc.gaps if cell.day})
        dates = ", ".join(missing_days[:5])
        if len(missing_days) > 5:
            dates += ", …"
        raise BatchError(
            f"insufficient coverage for {capability}: {len(exc.gaps)} missing cells"
            + (f" on {dates}" if dates else "")
        ) from exc
    except Exception as exc:
        raise BatchError(
            f"data access failed for {capability}: {_admission_error_message(exc)}"
        ) from exc
    return provider_id, result


def _replay_gap_message(capability: str, cells: Iterable[CoverageCell]) -> str:
    ordered = sorted(
        cells, key=lambda c: (c.capability_id, c.day.isoformat() if c.day else "", c.symbol or "")
    )
    details = ", ".join(
        f"({c.capability_id}, {c.day.isoformat() if c.day else 'None'}, {c.symbol!r})"
        for c in ordered
    )
    return (
        f"insufficient coverage for {capability} in replay manifest: "
        f"{len(ordered)} missing cells: {details}"
    )


def _manifest_demand(capability: str, manifest: Mapping[str, Any]) -> frozenset[CoverageCell]:
    try:
        if (
            manifest.get("status") != "success"
            or manifest.get("capability_id") != capability
            or not isinstance(manifest.get("revisions"), list)
            or not isinstance(manifest.get("source"), str)
            or not isinstance(manifest.get("schema_version"), str)
        ):
            raise ValueError("invalid manifest identity")
        rows = manifest["demand"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("invalid demand")
        parsed = []
        for row in rows:
            if (
                not isinstance(row, dict)
                or set(row) != {"capability_id", "day", "symbol"}
                or row["capability_id"] != capability
                or (row["day"] is not None and not isinstance(row["day"], str))
                or (row["symbol"] is not None and not isinstance(row["symbol"], str))
            ):
                raise ValueError("invalid demand cell")
            day = date.fromisoformat(row["day"]) if row["day"] is not None else None
            if day is not None and day.isoformat() != row["day"]:
                raise ValueError("invalid day")
            parsed.append(CoverageCell(capability, day, row["symbol"]))
        manifest_cells = frozenset(parsed)
        if len(manifest_cells) != len(parsed) or parsed != sorted(
            parsed,
            key=lambda c: (c.capability_id, c.day.isoformat() if c.day else "", c.symbol or ""),
        ):
            raise ValueError("invalid demand order or duplicates")
        return manifest_cells
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise BatchError(f"invalid DAL replay manifest for {capability}") from exc


def _prepare_admit(
    config: BatchConfig,
    capability: str,
    requested: frozenset[CoverageCell],
    providers: Mapping[str, Any],
    cache: _AdmissionCache,
    *,
    work_dir: Path,
    cache_dir: Path | None,
) -> tuple[str, PreflightResult]:
    """Extend verified pinned inputs using automatic preparation only for new cells."""
    assert cache.prepared is not None
    current = cache.prepared.get(capability)
    existing = _manifest_demand(capability, current) if current is not None else frozenset()
    missing = requested - existing
    if missing:
        pinned_provider = cache.prepared_providers.get(capability)
        if current is not None and pinned_provider is None:
            raise BatchError(f"missing prepared provider for {capability}")
        provider, added = _admit(
            config,
            capability,
            missing,
            providers,
            work_dir=work_dir / "new",
            cache=cache_dir,
            manifests={},
            provider_ids=[pinned_provider] if pinned_provider is not None else None,
        )
        new_manifest = added.manifest
        if current is None:
            combined = deepcopy(new_manifest)
        else:
            if (
                new_manifest["source"],
                new_manifest["schema_version"],
                new_manifest["capability_id"],
            ) != (current["source"], current["schema_version"], current["capability_id"]):
                raise BatchError(f"new input identity differs for {capability}")
            combined = deepcopy(current)
            combined["revisions"].extend(deepcopy(new_manifest["revisions"]))
            combined["demand"] = sorted(
                [*current["demand"], *new_manifest["demand"]],
                key=lambda c: (c["capability_id"], c["day"] or "", c["symbol"] or ""),
            )
        # Verify every original pin and each new scope before publishing or using the union.
        checked_provider, checked = _admit(
            config,
            capability,
            existing | missing,
            providers,
            work_dir=work_dir / "verify",
            cache=None,
            manifests={capability: combined},
            provider_ids=[provider],
        )
        if checked_provider != provider:
            raise BatchError(f"new input provider differs for {capability}")
        cache.prepared[capability] = combined
        cache.prepared_results[capability] = (checked_provider, checked)
        cache.prepared_providers[capability] = provider
    provider, full = cache.prepared_results[capability]
    selected = []
    rows = []
    for scoped, row in zip(full.revisions, full.manifest["revisions"], strict=True):
        scope = scoped.scope & requested
        if scope:
            selected.append(ScopedRevision(scoped.revision, scope, scoped.provider))
            allowed = {c for c in scope}
            row_scope = [
                item
                for item in row["scope"]
                if CoverageCell(
                    item["capability_id"],
                    date.fromisoformat(item["day"]) if item["day"] else None,
                    item["symbol"],
                )
                in allowed
            ]
            rows.append({**row, "scope": row_scope})
    return provider, PreflightResult(
        tuple(selected), full.journal, {**full.manifest, "revisions": rows}
    )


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
    if isinstance(cache, _AdmissionCache) and cache.prepared is not None:
        return _prepare_admit(
            config, capability, requested, providers, cache, work_dir=work_dir, cache_dir=cache_dir
        )
    manifest = manifests.get(capability)
    manifest_cells = None
    if allow_manifest_subset and manifest is not None:
        # DAL validates a replay manifest against its exact demand. Keep that
        # validation and let the caller read only its requested cells.
        if isinstance(cache, _AdmissionCache) and capability in cache.demands:
            manifest_cells = cache.demands[capability]
        else:
            manifest_cells = _manifest_demand(capability, manifest)
            if isinstance(cache, _AdmissionCache):
                cache.demands[capability] = manifest_cells
        if missing := requested - manifest_cells:
            if capability == CALENDAR:
                raise BatchError(_replay_gap_message(capability, missing)) from GapError(missing)
            raise BatchError(_replay_gap_message(capability, missing))
        requested = manifest_cells
    key = (capability, requested)
    if key not in cache:
        cache[key] = _admit(
            config,
            capability,
            key[1],
            providers,
            work_dir=work_dir,
            cache=cache_dir,
            manifests=manifests,
            revisions=revisions,
            validated_demand=manifest_cells,
        )
        if isinstance(cache, _AdmissionCache) and capability in {
            "contract-catalog",
            "contract-observation",
        }:
            _index_admitted(cache, cache[key][1])
    return cache[key]


class _ScopedExecutionCostInputs:
    def __init__(self, inputs: Any, days: frozenset[date]) -> None:
        self._inputs = inputs
        self._days = days

    @property
    def receipt(self) -> Any:
        return self._inputs.receipt

    def cost(self, symbol: str, trading_day: date, at: datetime) -> Any:
        if trading_day not in self._days:
            raise ValueError("execution costs outside revision scope")
        return self._inputs.cost(symbol, trading_day, at)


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
    def __init__(self, inputs: CostInputs, timezone: str, *, allowed_days: set[date] | None = None):
        self._inputs: Any = inputs
        self._zone = ZoneInfo(timezone)
        self._allowed_days = allowed_days

    @property
    def receipt(self) -> Any:
        return self._inputs.receipt

    def cost(self, symbol: str, trading_day: date, at: datetime) -> Any:
        if self._allowed_days is not None and trading_day not in self._allowed_days:
            raise ValueError("execution costs outside requested scope")
        if at.utcoffset() is None:
            at = at.replace(tzinfo=self._zone)
        return self._inputs.cost(symbol, trading_day, at)


def _execution_cost_inputs(
    config: BatchConfig,
    strategy: Strategy,
    start: date,
    end: date,
    providers: Mapping[str, Any],
    admission_cache: _AdmissionCache,
    *,
    work_dir: Path,
    cache_dir: Path | None,
    manifests: Mapping[str, Mapping[str, Any]],
    base_dir: Path,
    provenance: list[dict[str, Any]],
) -> CostInputs:
    from joseph_dal.execution_costs import ExecutionCostInputs

    days = tuple(getattr(strategy, "sessions", ())) or tuple(
        {cell.day for cell in strategy.demands(start, end) if cell.day is not None}
    )
    cells = {CoverageCell("execution-costs", day, None) for day in days}
    provider, admitted = _admit_cached(
        config,
        "execution-costs",
        cells,
        providers,
        admission_cache,
        work_dir=work_dir / "execution-costs",
        cache_dir=cache_dir,
        manifests=manifests,
        revisions=tuple(
            base_dir / path for path in config.dal.revisions.get("execution-costs", ())
        ),
        allow_manifest_subset=True,
    )
    provenance.append(
        _cached_provenance(admission_cache, "execution-costs", provider, admitted, manifests, cells)
    )
    scoped_costs = "execution-costs" in manifests or admission_cache.prepared is not None
    scoped_admitted = (
        _daily_admitted(admission_cache, admitted, cells) if scoped_costs else admitted
    )
    inputs = tuple(
        _ScopedExecutionCostInputs(
            ExecutionCostInputs(scoped.revision),
            frozenset(cell.day for cell in scoped.scope if cell.day is not None),
        )
        if scoped_costs
        else ExecutionCostInputs(scoped.revision)
        for scoped in scoped_admitted.revisions
        if scoped.revision.record.capability_id == "execution-costs"
    )
    if not inputs:
        raise BatchError("missing admitted execution costs")
    combined = inputs[0] if len(inputs) == 1 else _CombinedExecutionCostInputs(inputs)
    return _ZonedCostInputs(
        combined,
        getattr(strategy, "timezone", "Asia/Shanghai"),
        allowed_days=set(days) if scoped_costs else None,
    )


def _calendar_days(events: Iterable[Any]) -> set[date]:
    days = set()
    for row in events:
        if not row.get("is_trading", True):
            continue
        days.add(_record_date(row.get("trade_date", row.get("day"))))
    return days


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
) -> list[dict[str, Any]]:
    """Derive sessions and warm-up from the admitted calendar before data demands exist."""
    count = getattr(strategy, "warmup_sessions", None)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise BatchError("invalid warm-up session count")
    start, end = _window(config)
    first = start - timedelta(days=max(21, 3 * count)) if count else start
    cells = {
        CoverageCell(CALENDAR, first + timedelta(days=offset), None)
        for offset in range((end - first).days + 1)
    }

    def admit_calendar(requested: set[CoverageCell]) -> tuple[str, PreflightResult]:
        if CALENDAR in manifests or admission_cache.prepared is not None:
            return _admit_cached(
                config,
                CALENDAR,
                requested,
                providers,
                admission_cache,
                work_dir=work_dir,
                cache_dir=cache,
                manifests=manifests,
                revisions=revisions,
                allow_manifest_subset=True,
            )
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
    effective_cells = cells
    try:
        provider, result = admit_calendar(cells)
    except BatchError as error:
        gap = error.__cause__
        # The requested prefix is an estimate. Older missing dates can be dropped
        # only at the edge, and the admitted suffix must still supply every warm-up session.
        if not count or not isinstance(gap, GapError) or not gap.gaps:
            raise
        suffix = cells - gap.gaps
        suffix_days = sorted(cell.day for cell in suffix if cell.day is not None)
        if (
            not suffix_days
            or suffix_days[0] > start
            or ((end - suffix_days[0]).days + 1 != len(suffix_days))
        ):
            raise
        missing_prefix = error
        effective_cells = suffix
        provider, result = admit_calendar(suffix)
    events = _payloads(_merged_events(CALENDAR, result, effective_cells))
    source = _cached_provenance(
        admission_cache, CALENDAR, provider, result, manifests, effective_cells
    )
    with closing(events):
        days = _calendar_days(events)
    sessions = sorted(day for day in days if start <= day <= end)
    warmup = sorted(day for day in days if day < start)[-count:] if count else []
    if not sessions:
        raise BatchError(f"calendar has no sessions between {start} and {end}")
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
    output: Path,
    date_source: str = "config",
    runtime: RuntimeContext | None = None,
    prepare: bool = False,
    base_inputs: Path | None = None,
) -> None:
    """Validate registrations, plan sessions, resolve demands, then replay and publish a batch."""
    start, end = _window(config)
    account = config.portfolio.accounts[0]
    share = EqualNotionalAllocation(account.initial_capital).share(len(config.strategies))
    modules, registrations = _load_plugins(config.plugins)
    universe_plugins: dict[str, Any] = {}
    if config.universe is not None:
        try:
            from joseph_dal.universe_filter import activate_filters

            universe_plugins = activate_filters(config.universe.plugins)
        except Exception as exc:
            raise BatchError("cannot activate Universe plugins") from exc
    providers = cast(Any, discover_batch_providers)(
        modules, offline_config=dict(runtime.values) if runtime is not None else None
    )
    _validate_capabilities(config.dal.sources, providers, context="dal.sources")
    for priority in config.dal.sources.values():
        if any(provider not in providers for provider in priority):
            raise BatchError("source priority references an unregistered provider")

    pinned = bool(config.dal.revisions or config.dal.replay_manifests)
    if base_inputs is not None and not prepare:
        raise BatchError("base inputs require explicit preparation")
    if prepare and pinned:
        raise BatchError("preparation requires automatic sources, not replay pins")
    cache = (
        None if pinned else (base_dir / (config.dal.cache_dir or ".joseph-batch-cache")).resolve()
    )
    if cache is not None and (
        cache.is_relative_to(output.resolve()) or output.resolve().is_relative_to(cache)
    ):
        raise BatchError("cache and output directories must be disjoint")

    validated: list[tuple[str, Strategy, _WeightDecisionDeclaration | None]] = []
    for entry in config.strategies:
        if entry.klass not in registrations:
            raise BatchError("unregistered strategy class")
        try:
            strategy = registrations[entry.klass](**entry.params)
            if hasattr(strategy, "initial_capital") or hasattr(strategy, "commission_config"):
                raise TypeError("strategy must not declare capital or commission")
            weights = getattr(strategy, "target_kind", None) == "weights"
            allowed = ("same_close", "next_open") if weights else ("same_close",)
            if not isinstance(strategy, Strategy) or strategy.decision_timing not in allowed:
                raise TypeError("invalid precomputed target strategy")
            if not isinstance(strategy.session_admission, bool) or not callable(strategy.demands):
                raise TypeError("invalid strategy inputs")
            if not weights and not callable(getattr(strategy, "prepare", None)):
                raise TypeError("invalid strategy preparation")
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
        validated.append((entry.klass, strategy, declaration))

    manifests: dict[str, Mapping[str, Any]] = {}
    for capability, path in config.dal.replay_manifests.items():
        try:
            manifest = json.loads((base_dir / path).read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise TypeError("expected manifest object")
            manifests[capability] = manifest
        except (OSError, TypeError, ValueError) as exc:
            raise BatchError(f"invalid DAL replay manifest for {capability}") from exc
    if output.exists() and (output.is_symlink() or any(output.iterdir())):
        raise BatchError("output directory must be new or empty")

    for _, strategy, declaration in validated:
        if declaration is None:
            bind = getattr(strategy, "bind_account", None)
            if bind is not None:
                bind(share)

    instances: list[_PlannedStrategy] = []
    admission_cache = _AdmissionCache()
    with TemporaryDirectory(prefix="joseph-batch-") as temp:
        if prepare:
            admission_cache.prepared = {}
            if base_inputs is not None:
                if not base_inputs.is_dir() or base_inputs.is_symlink():
                    raise BatchError("base inputs must be a real directory")
                try:
                    index_path = base_inputs / "_index.json"
                    if index_path.is_symlink():
                        raise ValueError("invalid input index")
                    index = json.loads(index_path.read_text(encoding="utf-8"))
                    if (
                        not isinstance(index, dict)
                        or set(index) != {"format_version", "manifests"}
                        or type(index["format_version"]) is not int
                        or index["format_version"] not in (1, 2)
                        or not isinstance(index["manifests"], dict)
                        or not index["manifests"]
                    ):
                        raise ValueError("invalid input index")
                    indexed = {}
                    for cap, item in index["manifests"].items():
                        if cap not in config.dal.sources:
                            raise ValueError("invalid input index")
                        if index["format_version"] == 1:
                            if not isinstance(item, str) or len(config.dal.sources[cap]) != 1:
                                raise ValueError("legacy input index needs one configured provider")
                            digest, provider_id = item, config.dal.sources[cap][0]
                        else:
                            if not isinstance(item, dict) or set(item) != {"sha256", "provider"}:
                                raise ValueError("invalid input index")
                            digest, provider_id = item["sha256"], item["provider"]
                        if (
                            not isinstance(digest, str)
                            or not isinstance(provider_id, str)
                            or provider_id not in config.dal.sources[cap]
                        ):
                            raise ValueError("invalid input provider")
                        indexed[cap] = {"sha256": digest, "provider": provider_id}
                    paths = sorted(base_inputs / f"{cap}.json" for cap in indexed)
                    permitted = {"_index.json", *(p.name for p in paths)}
                    if index["format_version"] == 2:
                        permitted.add("_routing.json")
                    if {p.name for p in base_inputs.glob("*.json")} != permitted:
                        raise ValueError("input manifest set mismatch")
                except (OSError, TypeError, ValueError) as exc:
                    raise BatchError("invalid base input index") from exc
                for path in paths:
                    capability = path.stem
                    if capability not in config.dal.sources or path.is_symlink():
                        raise BatchError("base inputs contain an unconfigured capability")
                    try:
                        content = path.read_bytes()
                        if sha256(content).hexdigest() != indexed[capability]["sha256"]:
                            raise ValueError("input manifest digest mismatch")
                        document = json.loads(content)
                        if not isinstance(document, dict):
                            raise TypeError("expected manifest object")
                        demand = _manifest_demand(capability, document)
                        provider, admitted = _admit(
                            config,
                            capability,
                            demand,
                            providers,
                            work_dir=Path(temp) / "base" / capability,
                            cache=None,
                            manifests={capability: document},
                            provider_ids=[indexed[capability]["provider"]],
                        )
                    except BatchError:
                        raise
                    except (OSError, TypeError, ValueError) as exc:
                        raise BatchError(f"invalid base input for {capability}") from exc
                    admission_cache.prepared[capability] = document
                    admission_cache.prepared_results[capability] = (provider, admitted)
                    admission_cache.prepared_providers[capability] = provider
        for klass, strategy, declaration in validated:
            planning: list[dict[str, Any]] = []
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
                _validate_capabilities(
                    demands, providers, context=f"strategy-{len(instances) + 1} ({klass})"
                )
                strategy_cells = {capability: set(cells) for capability, cells in demands.items()}
                primary = getattr(strategy, "primary_instrument", None)
                uses_selector = (
                    declaration is not None
                    and isinstance(primary, str)
                    and any(marker in primary for marker in "%@$*")
                )
                if declaration is not None:
                    declaration.require_clock_demand(strategy_cells.keys())
                    products = _weight_products(strategy, config)
                    sessions = tuple(getattr(strategy, "sessions", ()))
                    history = (*getattr(strategy, "warmup_dates", ()), *sessions)
                    for product in products:
                        for cell in _framework_cells(
                            history, () if uses_selector else sessions, product
                        ):
                            demands.setdefault(cell.capability_id, set()).add(cell)
            except _WeightDeclarationError as exc:
                raise BatchError(str(exc)) from exc
            except BatchError:
                raise
            except Exception as exc:
                raise BatchError(f"invalid strategy or parameters for {klass}") from exc
            _validate_capabilities(
                demands, providers, context=f"strategy-{len(instances) + 1} ({klass})"
            )
            if not demands or demands.keys() - config.dal.sources.keys():
                raise BatchError(f"configure sources for each demand of {klass}")
            instances.append(
                _PlannedStrategy(
                    klass, strategy, declaration, strategy_cells, demands, planning, uses_selector
                )
            )

        if prepare:
            from joseph_dal.universe_filter import require_filter

            catalog_cells: set[CoverageCell] = set()
            for instance in instances:
                if not instance.uses_selector:
                    continue
                primary = instance.strategy.primary_instrument  # type: ignore[attr-defined]
                plugin = require_filter(universe_plugins, primary)
                name = next(key for key, value in universe_plugins.items() if value is plugin)
                options = config.universe.filters.get(name, {}) if config.universe else {}
                sessions = tuple(sorted(set(getattr(instance.strategy, "sessions", ()))))
                calendar = tuple(
                    sorted({*getattr(instance.strategy, "warmup_dates", ()), *sessions})
                )
                previous = []
                for day in sessions:
                    position = calendar.index(day)
                    if position == 0:
                        raise BatchError("a weight strategy requires a previous trading session")
                    previous.append(calendar[position - 1])
                catalog_cells.update(plugin.expand([primary], previous, options).items)
            if catalog_cells:
                _admit_cached(
                    config,
                    "contract-catalog",
                    catalog_cells,
                    providers,
                    admission_cache,
                    work_dir=Path(temp) / "prepare-catalog",
                    cache_dir=cache,
                    manifests=manifests,
                    allow_manifest_subset=True,
                )

        weight_sessions = {
            tuple(sorted(set(getattr(instance.strategy, "sessions", ()))))
            for instance in instances
            if instance.declaration is not None
        }
        if len(weight_sessions) > 1:
            raise BatchError(
                "weight strategies sharing an account require the same trading sessions"
            )

        try:
            reserve_output(output)
        except (FileExistsError, ValueError) as exc:
            raise BatchError("output directory must be new or empty") from exc
        published: list[BatchInstanceResult] = []
        pending_weights: list[tuple[int, Any, Any]] = []
        weight_capital = share * sum(instance.declaration is not None for instance in instances)
        contract_rows_cache: dict[
            tuple[str, int, frozenset[CoverageCell]], _SharedContractRows
        ] = {}
        for index, instance in enumerate(instances, start=1):
            klass, strategy = instance.klass, instance.strategy
            declaration = instance.declaration
            instance_id = f"strategy-{index}"
            events: dict[str, Sequence[Any]] = {}
            admitted_inputs: dict[str, PreflightResult] = {}
            provenance = list(instance.planning)
            for demand_index, (capability, cells) in enumerate(sorted(instance.demands.items())):
                provider, admitted = _admit_cached(
                    config,
                    capability,
                    cells,
                    providers,
                    admission_cache,
                    work_dir=Path(temp) / instance_id / str(demand_index),
                    cache_dir=cache,
                    manifests=manifests,
                    revisions=tuple(base_dir / p for p in config.dal.revisions.get(capability, ())),
                    allow_manifest_subset=True,
                )
                if declaration is None:
                    decoded = _payloads(_merged_events(capability, admitted, cells))
                    with closing(decoded):
                        events[capability] = list(decoded)
                else:
                    admitted_inputs[capability] = admitted
                    if capability == CONTRACT_DAY:
                        key = (provider, id(admitted), frozenset(cells))
                        if key not in contract_rows_cache:
                            with closing(stream := _merged_events(capability, admitted, cells)):
                                contract_rows_cache[key] = _SharedContractRows(
                                    row for _, row in stream
                                )
                        events[capability] = contract_rows_cache[key]
                provenance.append(
                    _cached_provenance(
                        admission_cache, capability, provider, admitted, manifests, cells
                    )
                )
            cost_inputs = _execution_cost_inputs(
                config,
                strategy,
                start,
                end,
                providers,
                admission_cache,
                work_dir=Path(temp) / instance_id / "cost-inputs",
                cache_dir=cache,
                manifests=manifests,
                base_dir=base_dir,
                provenance=provenance,
            )
            extra: dict[str, Any] = {}
            days: tuple[tuple[date, DayResult], ...]
            try:
                if declaration is not None:
                    worker = _replay_weights(
                        config,
                        cast(_WeightStrategy, strategy),
                        declaration,
                        _WeightInputs(
                            admitted_inputs,
                            instance.strategy_cells,
                            instance.demands,
                            events.get(CONTRACT_DAY, ()),
                        ),
                        share,
                        cost_inputs,
                        provenance,
                        instance_id,
                        universe_plugins,
                        providers,
                        Path(temp) / instance_id / "universe",
                        cache,
                        manifests,
                        base_dir,
                        admission_cache,
                        weight_capital,
                        uses_selector=instance.uses_selector,
                    )
                    pending_weights.append((len(published), worker, strategy))
                    days = ()
                else:
                    days = _replay(
                        config, cast(_DirectStrategy, strategy), events, share, cost_inputs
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
                    strategy.decision_timing,
                    planning=instance.planning,
                    sessions=tuple(getattr(strategy, "sessions", ())),
                    warmup_dates=tuple(getattr(strategy, "warmup_dates", ())),
                    identity=describe() if callable(describe) else {},
                    decisions=list(strategy.decisions) if hasattr(strategy, "decisions") else [],
                    decisions_recorded=hasattr(strategy, "decisions"),
                    **extra,
                )
            )
        funding = SessionFunding(weight_capital)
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
                raise BatchError(f"replay failed for strategy-{index + 1}") from exc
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
                            raise BatchError(f"replay failed for strategy-{index + 1}") from exc
                cutoff = min(
                    (stamp for stamp in cutoffs.values() if stamp is not None), default=None
                )
                states = {}
                for index in cutoffs:
                    worker, _ = workers[index]
                    try:
                        states[index] = worker.send(cutoff)
                    except BatchError:
                        raise
                    except Exception as exc:
                        raise BatchError(f"replay failed for strategy-{index + 1}") from exc
                count, changes = funding.allocate(states)
                for index in states:
                    worker, strategy = workers[index]
                    advance(index, worker, strategy, (count, changes.get(index, 0.0)))
        finally:
            for worker, _ in workers.values():
                worker.close()
    write_results(
        output,
        start,
        end,
        published,
        date_source=date_source,
        configuration=config,
        base_dir=base_dir,
        runtime_config=runtime.redacted_config() if runtime is not None else None,
        prepared_inputs=admission_cache.prepared if prepare else None,
        prepared_providers=admission_cache.prepared_providers if prepare else None,
        replay_inputs=manifests if manifests else None,
    )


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
                    self._visible[cap][index] = row
        self._last_cutoff = cutoff
        self._dated = dated
        result = object.__new__(AsOfView)
        object.__setattr__(result, "as_of", stamp)
        object.__setattr__(result, "verified_clock", verified_clock)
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


def _weight_decisions(
    strategy: _WeightStrategy,
    declaration: _WeightDecisionDeclaration,
    inputs: _WeightInputs,
    day: date,
    calendar: tuple[date, ...],
    stamp: datetime,
    cache: dict[date, _ParsedWindow],
    verified_clock: str | None = None,
) -> WeightDecision:
    window = _window_days(day, calendar, declaration.lookback_sessions)
    if day not in cache:
        cache.clear()
        events: dict[str, list[tuple[datetime, Any]]] = {}
        for capability, cells in inputs.strategy_cells.items():
            with closing(
                stream := _merged_events(
                    capability, inputs.admitted[capability], _cells_on(cells, window)
                )
            ):
                events[capability] = list(stream)
        cache[day] = _ParsedWindow(events, window)
    view = cache[day].view_at(
        stamp, dated_capabilities={CONTRACT_DAY}, verified_clock=verified_clock
    )
    try:
        weights = tuple(strategy.decide(stamp, view))
    except Exception as exc:
        raise BatchError("weight strategy decision failed") from exc
    return WeightDecision(stamp, weights)


def _ordered_weight_days(
    strategy: _WeightStrategy,
    declaration: _WeightDecisionDeclaration,
    inputs: _WeightInputs,
    days: tuple[date, ...],
    calendar: tuple[date, ...],
) -> Generator[datetime | list[WeightDecision] | None, None, None]:
    """Deliver each trading day's decisions to the settled-day engine in session order."""
    clock = declaration.clock
    cells = inputs.strategy_cells[clock]
    admitted = inputs.admitted[clock]
    verified_clock = None
    clock_request = getattr(strategy, "incremental_clock_request", None)
    if clock_request is not None:
        from joseph_mini._clock_admission import _admit_incremental_clock

        try:
            request = clock_request()
            if request is not None:
                grid, fields = request
                if set(grid) != cells:
                    raise ValueError("incremental clock grid must cover all declared clock cells")
                verified_clock = _admit_incremental_clock(clock, admitted, grid, fields).capability
                del request, grid
        except (TypeError, ValueError) as exc:
            raise BatchError(f"incremental clock admission failed: {exc}") from exc
    cache: dict[date, _ParsedWindow] = {}
    for day in days:
        decisions: list[WeightDecision] = []
        with closing(stream := _merged_events(clock, admitted, _cells_on(cells, (day,)))):
            day_events = (
                (stamp, row) for stamp, row in stream if _trading_day(row.get("day"), clock) == day
            )
            first = next(day_events, None)
            yield first[0] if first is not None else None
            for stamp, _ in chain((first,) if first is not None else (), day_events):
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
                    )
                )
        yield decisions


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
    admission_cache: _AdmissionCache,
    weight_capital: float,
    *,
    uses_selector: bool,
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
    policy = EqualNotionalAllocation(weight_capital)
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
        None,
        policy,
        share,
        identity,
        strategy,
        instance=instance_id,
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
        gateway=joseph_trading_gw.open_session(config.gateway, feed=feed, cost_inputs=cost_inputs),
        feed=feed,
    )
    results: list[tuple[date, DayResult]] = []
    positions: tuple[Position, ...] = ()
    previous = None
    dynamic_provenance: dict[str, tuple[str, PreflightResult, set[CoverageCell], int]] = {}

    def record_provenance(
        capability: str, provider: str, admitted: PreflightResult, cells: Iterable[CoverageCell]
    ) -> None:
        if capability not in manifests:
            provenance.append(_provenance(capability, provider, admitted))
            return
        if capability not in dynamic_provenance:
            existing = next(
                (i for i, entry in enumerate(provenance) if entry.get("capability") == capability),
                None,
            )
            initial = set(inputs.cells.get(capability, ())) if existing is not None else set()
            if existing is None:
                existing = len(provenance)
                provenance.append({})
            dynamic_provenance[capability] = (provider, admitted, initial, existing)
        dynamic_provenance[capability][2].update(cells)

    def before_day(day: date, cutoff: datetime) -> DailySnapshot:
        primary = getattr(strategy, "primary_instrument", None)
        if not isinstance(primary, str) or not primary:
            raise BatchError("a primary_instrument is required")
        index = calendar.index(day)
        if index == 0:
            raise BatchError("a weight strategy requires a previous trading session")
        previous_day = calendar[index - 1]
        plugin = None
        admitted_inputs: dict[str, Any] = {}
        pending_provenance: list[tuple[str, str, PreflightResult, Iterable[CoverageCell]]] = []
        options: dict[str, Any] = {}
        if uses_selector:
            from joseph_dal.universe_filter import require_filter

            try:
                plugin = require_filter(universe_plugins, primary)
            except ValueError as exc:
                raise BatchError(
                    f"invalid or unregistered Universe selector {primary!r} for {instance_id}"
                ) from exc
            try:
                name = next(key for key, value in universe_plugins.items() if value is plugin)
                options = config.universe.filters.get(name, {}) if config.universe else {}
                catalog_demand = plugin.expand([primary], [previous_day], options)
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
                    revisions=tuple(base_dir / p for p in config.dal.revisions.get(capability, ())),
                    allow_manifest_subset=True,
                )
                pending_provenance.append((capability, provider, catalog, catalog_demand.items))
                daily_catalog = _daily_admitted(admission_cache, catalog, catalog_demand.items)
                admitted_inputs["catalog"] = daily_catalog
                demand = plugin.observation_demand(
                    day, previous_day, daily_catalog, cutoff, primary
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
                    pending_provenance.append((capability, provider, observations, demand.items))
                    admitted_inputs["observations"] = _daily_admitted(
                        admission_cache, observations, demand.items
                    )
            except BatchError:
                raise
            except Exception as exc:
                raise BatchError(
                    f"Universe catalog or observation admission failed for "
                    f"{instance_id} on {day} ({primary})"
                ) from exc
        try:
            snapshot = replay.prepare_snapshot(
                day, previous_day, cutoff, primary, plugin, admitted_inputs, options
            )
            for capability, provider, admitted, cells in pending_provenance:
                record_provenance(capability, provider, admitted, cells)
            return snapshot
        except WeightStrategyError as exc:
            raise BatchError(str(exc)) from exc

    def execution_bars(
        day: date, contracts: set[str], stamped: list[tuple[datetime, Any]], *, market_loaded: bool
    ) -> None:
        # DAL coverage is by product/day. Check the actual contracts in the
        # decoded rows as well, since a sibling can cover the same cell.
        cells = {CoverageCell(CONTRACT_BARS, day, product) for product in strategy.products}
        missing_cells = cells - inputs.cells.get(CONTRACT_BARS, set())
        if missing_cells and not market_loaded:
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
            record_provenance(CONTRACT_BARS, provider, admitted, missing_cells)
            with closing(stream := _merged_events(CONTRACT_BARS, admitted, missing_cells)):
                stamped.extend(stream)
        present = {row["symbol"] for _, row in stamped if WeightReplay._row_day(row) == day}
        if missing := contracts - present:
            names = ", ".join(sorted(missing))
            raise BatchError(f"missing {CONTRACT_BARS} for {names} on {day}")

    ordered = _ordered_weight_days(strategy, declaration, inputs, days, calendar)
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
            if admitted_bars is not None:
                with closing(
                    stream := _merged_events(
                        CONTRACT_BARS,
                        admitted_bars,
                        _cells_on(inputs.cells[CONTRACT_BARS], new_window),
                    )
                ):
                    stamped = list(stream)
            unfinished = engine.unfinished_contracts
            carried = {position.symbol for position in positions} | set(unfinished)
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
                required = carried | ({snapshot.contract} if snapshot.contract else set())
                if required:
                    execution_bars(day, required, stamped, market_loaded=market_loaded)
                    if session_cutoff is None:
                        session_cutoff = min(
                            stamp for stamp, row in stamped if WeightReplay._row_day(row) == day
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
            eligible = snapshot is None or snapshot.contract is not None
            allocation = yield SessionCapital(
                eligible, results[-1][1].capital if results else 0.0, bool(positions or unfinished)
            )
            assert isinstance(allocation, tuple)
            count, transfer = allocation
            if eligible:
                replay.share = policy.share(count)
            decisions = next(ordered)
            assert isinstance(decisions, list)
            runtime_policy = deepcopy(policy)
            runtime_sizing_inputs = replay._sizing_inputs.copy()
            try:
                replay.retain_bar_window(day, declaration.lookback_sessions, calendar, bar_rows)
                plan, previous = replay.plan(
                    day, decisions, positions, previous, unfinished_contracts=unfinished
                )
            except WeightStrategyError as exc:
                raise BatchError(str(exc)) from exc
            multiplier.update(plan.multiplier)
            margin_rates.update(plan.fill_margin_rates)

            def resize_target(
                index: int,
                symbol: str,
                quantity: float,
                active: bool,
                pending: bool,
                *,
                session: date = day,
                current_policy: EqualNotionalAllocation = runtime_policy,
                sizing_inputs: dict[str, tuple[str, float, float, float]] = runtime_sizing_inputs,
            ) -> float:
                sizing = replay.opportunity_sizing.get((session, index))
                if sizing is None:
                    return quantity
                product, weight, price, contract_multiplier = sizing
                if not active and not pending and instance_id in current_policy._episode_shares:
                    current_policy.release(instance_id)
                    sizing_inputs.pop(product, None)
                if product not in sizing_inputs or sizing_inputs[product][:2] != (symbol, weight):
                    sizing_inputs[product] = (symbol, weight, price, contract_multiplier)
                quantity = current_policy.target(
                    product, symbol, weight, price, contract_multiplier, instance=instance_id
                )
                share = current_policy.episode_share(product, instance_id)
                replay.context[(session, index)].update(share=share, notional=share * abs(weight))
                return quantity

            result = engine.replay_target_day(
                trading_date=day,
                opportunities=plan.opportunities,
                contract_bars=plan.bars,
                economic_updates=plan.economic_updates,
                settlement_price=plan.settlement_price,
                margin_rates=plan.margin_rates,
                settlement_timestamp=plan.settlement_timestamp,
                finalize=day == days[-1],
                next_open=strategy.decision_timing == "next_open",
                portfolio_transfer=transfer,
                funding_timestamp=(replay._local(session_cutoff) if session_cutoff else None),
                resize_target=resize_target,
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
            positions = result.positions
    finally:
        ordered.close()
    if hasattr(strategy, "decisions"):
        records = list(strategy.decisions)
        for day, _ in results:
            recorded = sum(1 for record in records if _record_date(record["trading_date"]) == day)
            if recorded != replay.target_counts[day]:
                raise BatchError(f"recorded decisions do not match targets on {day}")
    for capability, (provider, admitted, cells, position) in dynamic_provenance.items():
        provenance[position] = _cached_provenance(
            admission_cache, capability, provider, admitted, manifests, cells
        )
    return tuple(results), replay
