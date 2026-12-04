"""Run configured precomputed targets through the settled-day engine."""

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from importlib import import_module
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any, Protocol, runtime_checkable

from joseph_dal import (
    CoverageCell,
    discover_batch_providers,
    select_preflight,
)
from joseph_dal.preflight import GapError, PreflightResult
from joseph_dal.streaming import Stream, open_stream
from joseph_dal.verify import AdmittedRevision

from joseph_mini.batch_config import BatchConfig
from joseph_mini.batch_results import BatchInstanceResult, reserve_output, write_results
from joseph_mini.trading.day_engine import DayResult, TradingDayEngine
from joseph_mini.trading.economics import ProductCommissionConfig
from joseph_mini.trading.models import Bar, Position

CALENDAR = "trading_calendar"


class BatchError(ValueError):
    """An error with a diagnostic safe to show at the CLI boundary."""


@dataclass(frozen=True)
class ReplayDay:
    opportunities: Sequence[tuple[str, float, set[str], Mapping[str, Bar]]]
    settlement_price: Mapping[str, float]
    margin_rates: Mapping[str, float]
    multiplier: Mapping[str, float]
    settlement_timestamp: datetime


@runtime_checkable
class Strategy(Protocol):
    initial_capital: float
    commission_config: ProductCommissionConfig
    session_admission: bool
    decision_timing: str

    def demands(self, start: date, end: date) -> Iterable[CoverageCell]: ...

    def prepare(
        self, start: date, end: date, events: Mapping[str, Sequence[Any]]
    ) -> Mapping[date, Callable[[tuple[Position, ...]], ReplayDay]]: ...


def _decode(
    capability: str, provider: str, result: PreflightResult
) -> tuple[list[Any], dict[str, Any]]:
    # A verified gap can be older than an already cached revision. Each revision
    # is ordered by DAL, and the small precomputed window is ordered as a whole here.
    events: list[tuple[datetime, Any]] = []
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
    for revision in sorted(result.revisions, key=lambda item: item.revision.record.revision_id):
        stream: Stream[AdmittedRevision, Any] = open_stream((revision,), capability)
        try:
            while (stamp := stream.peek()) is not None:
                events.append((stamp, stream.next()))
        finally:
            stream.close()
    events.sort(key=lambda item: item[0])
    return [event for _, event in events], {
        "capability": capability,
        "provider": provider,
        "revisions": revisions,
    }


def _replay(
    config: BatchConfig, strategy: Strategy, events: Mapping[str, Sequence[Any]]
) -> tuple[tuple[date, DayResult], ...]:
    start, end = _window(config)
    plans = strategy.prepare(start, end, events)
    days = sorted(plans)
    if not days or days[0] < start or days[-1] > end:
        raise BatchError("strategy must prepare replay days within the configured interval")
    multiplier: dict[str, float] = {}
    margin_rates: dict[str, float] = {}
    engine = TradingDayEngine(
        initial_capital=strategy.initial_capital,
        multiplier=multiplier,
        margin_rate=margin_rates,
        commission_config=strategy.commission_config,
        session_admission=strategy.session_admission,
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
) -> tuple[list[Any], dict[str, Any]]:
    """Resolve one capability demand through DAL preflight and decode its admitted events."""
    if capability not in config.dal.sources:
        raise BatchError(f"configure a source for {capability}")
    try:
        provider_id, result = select_preflight(
            cells,
            config.dal.sources[capability],
            providers,
            work_dir=work_dir,
            cache_dir=cache,
            revisions=revisions,
            manifest=manifests.get(capability),
        )
    except GapError as exc:
        missing_days = sorted({cell.day.isoformat() for cell in exc.gaps if cell.day})
        dates = ", ".join(missing_days[:5])
        if len(missing_days) > 5:
            dates += ", …"
        raise BatchError(
            f"insufficient coverage for {capability}: {len(exc.gaps)} missing cells"
            + (f" on {dates}" if dates else "")
        ) from exc
    except Exception as exc:
        raise BatchError(f"data access failed for {capability}") from exc
    events, source = _decode(capability, provider_id, result)
    return events, source


def _calendar_days(events: Sequence[Any]) -> set[date]:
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
    events, source = _admit(
        config,
        CALENDAR,
        cells,
        providers,
        work_dir=work_dir,
        cache=cache,
        manifests=manifests,
        revisions=revisions,
    )
    days = _calendar_days(events)
    sessions = sorted(day for day in days if start <= day <= end)
    warmup = sorted(day for day in days if day < start)[-count:] if count else []
    if not sessions:
        raise BatchError(f"calendar has no sessions between {start} and {end}")
    if len(warmup) < count:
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
    config: BatchConfig, *, base_dir: Path, output: Path, date_source: str = "config"
) -> None:
    """Validate registrations, plan sessions, resolve demands, then replay and publish a batch."""
    start, end = _window(config)
    modules, registrations = _load_plugins(config.plugins)
    providers = discover_batch_providers(modules)
    for priority in config.dal.sources.values():
        if any(provider not in providers for provider in priority):
            raise BatchError("source priority references an unregistered provider")

    pinned = bool(config.dal.revisions or config.dal.replay_manifests)
    cache = (
        None if pinned else (base_dir / (config.dal.cache_dir or ".joseph-batch-cache")).resolve()
    )
    if cache is not None and (
        cache.is_relative_to(output.resolve()) or output.resolve().is_relative_to(cache)
    ):
        raise BatchError("cache and output directories must be disjoint")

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

    instances: list[tuple[str, Strategy, dict[str, set[CoverageCell]], list[dict[str, Any]]]] = []
    with TemporaryDirectory(prefix="joseph-batch-") as temp:
        for entry in config.strategies:
            if entry.klass not in registrations:
                raise BatchError("unregistered strategy class")
            try:
                strategy = registrations[entry.klass](**entry.params)
                if not isinstance(strategy, Strategy) or strategy.decision_timing != "same_close":
                    raise TypeError("invalid precomputed target strategy")
                if (
                    isinstance(strategy.initial_capital, bool)
                    or not isfinite(strategy.initial_capital)
                    or strategy.initial_capital < 0
                    or not isinstance(strategy.commission_config, ProductCommissionConfig)
                    or not isinstance(strategy.session_admission, bool)
                    or not callable(strategy.prepare)
                ):
                    raise TypeError("invalid strategy economics or preparation")
            except Exception as exc:
                raise BatchError(f"invalid strategy or parameters for {entry.klass}") from exc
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
                    )
                except BatchError:
                    raise
                except Exception as exc:
                    raise BatchError(f"calendar planning failed for {entry.klass}") from exc
            try:
                demands: dict[str, set[CoverageCell]] = {}
                for cell in strategy.demands(start, end):
                    if not isinstance(cell, CoverageCell) or cell.day is None:
                        raise ValueError("expected dated coverage cells")
                    demands.setdefault(cell.capability_id, set()).add(cell)
            except Exception as exc:
                raise BatchError(f"invalid strategy or parameters for {entry.klass}") from exc
            if not demands or demands.keys() - config.dal.sources.keys():
                raise BatchError(f"configure sources for each demand of {entry.klass}")
            instances.append((entry.klass, strategy, demands, planning))

        try:
            reserve_output(output)
        except (FileExistsError, ValueError) as exc:
            raise BatchError("output directory must be new or empty") from exc
        published: list[BatchInstanceResult] = []
        for index, (klass, strategy, demands, planning) in enumerate(instances, start=1):
            instance_id = f"strategy-{index}"
            events: dict[str, Sequence[Any]] = {}
            provenance: list[dict[str, Any]] = list(planning)
            for demand_index, (capability, cells) in enumerate(sorted(demands.items())):
                events[capability], source = _admit(
                    config,
                    capability,
                    cells,
                    providers,
                    work_dir=Path(temp) / instance_id / str(demand_index),
                    cache=cache,
                    manifests=manifests,
                    revisions=tuple(base_dir / p for p in config.dal.revisions.get(capability, ())),
                )
                provenance.append(source)
            try:
                days = _replay(config, strategy, events)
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
                    planning=planning,
                    sessions=tuple(getattr(strategy, "sessions", ())),
                    warmup_dates=tuple(getattr(strategy, "warmup_dates", ())),
                    identity=describe() if callable(describe) else {},
                    decisions=list(strategy.decisions) if hasattr(strategy, "decisions") else [],
                    decisions_recorded=hasattr(strategy, "decisions"),
                )
            )
    write_results(
        output,
        start,
        end,
        published,
        date_source=date_source,
        configuration=config,
        base_dir=base_dir,
    )
