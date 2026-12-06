"""Run configured precomputed targets through the settled-day engine."""

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any, Protocol, runtime_checkable

import joseph_trading_gw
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
from joseph_mini.portfolio import EqualNotionalAllocation
from joseph_mini.trading.day_engine import DayResult, TradingDayEngine
from joseph_mini.trading.economics import ProductCommissionConfig
from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.models import Bar, Position
from joseph_mini.weights import (
    CONTRACT_BARS,
    CONTRACT_DAY,
    WeightReplay,
    WeightStrategyError,
    WeightTarget,
)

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
    bars: Sequence[Mapping[str, Bar]] = ()


@runtime_checkable
class TargetBuilder(Protocol):
    """A strategy that turns a decision's weights into targets through the host's context."""

    def build_targets(
        self, as_of: datetime, weights: Sequence[tuple[str, float]], context: Any
    ) -> Sequence[Any]: ...


@runtime_checkable
class Strategy(Protocol):
    """A precomputed target strategy. One that sizes its own targets may define
    `bind_account(share)`: the batch calls it right after validation, before planning or data
    admission, with the strategy's capital share, so it sizes against the account it runs on. A
    weight strategy is never bound, and neither the account nor the commission schedule is handed
    to any strategy."""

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
    config: BatchConfig,
    strategy: Strategy,
    events: Mapping[str, Sequence[Any]],
    initial_capital: float,
    commission: ProductCommissionConfig,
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
        commission_config=commission,
        session_admission=strategy.session_admission,
        gateway=joseph_trading_gw.open_session(config.gateway, feed=feed),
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
    account = config.portfolio.accounts[0]
    share = EqualNotionalAllocation(account.initial_capital).share(len(config.strategies))
    commission = ProductCommissionConfig(**account.commission.model_dump())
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

    validated: list[tuple[str, Strategy]] = []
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
            if not isinstance(strategy.session_admission, bool) or not callable(strategy.prepare):
                raise TypeError("invalid strategy preparation")
        except Exception as exc:
            raise BatchError(f"invalid strategy or parameters for {entry.klass}") from exc
        if not weights:
            # A strategy that sizes its own targets is bound to its share before anything else.
            # A weight strategy never is: its sizing stays under the injected allocation, and the
            # account's commission schedule is the host's and is never handed to a strategy.
            bind = getattr(strategy, "bind_account", None)
            if bind is not None:
                bind(share)
        validated.append((entry.klass, strategy))

    instances: list[tuple[str, Strategy, dict[str, set[CoverageCell]], list[dict[str, Any]]]] = []
    with TemporaryDirectory(prefix="joseph-batch-") as temp:
        for klass, strategy in validated:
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
                    raise BatchError(f"calendar planning failed for {klass}") from exc
            try:
                demands: dict[str, set[CoverageCell]] = {}
                for cell in strategy.demands(start, end):
                    if not isinstance(cell, CoverageCell) or cell.day is None:
                        raise ValueError("expected dated coverage cells")
                    demands.setdefault(cell.capability_id, set()).add(cell)
                products = _weight_strategy(strategy, config)
                if products is not None:
                    history = tuple(getattr(strategy, "warmup_dates", ())) + tuple(
                        getattr(strategy, "sessions", ())
                    )
                    for product in products:
                        for cell in _framework_cells(
                            history, getattr(strategy, "sessions", ()), product
                        ):
                            demands.setdefault(cell.capability_id, set()).add(cell)
            except BatchError:
                raise
            except Exception as exc:
                raise BatchError(f"invalid strategy or parameters for {klass}") from exc
            if not demands or demands.keys() - config.dal.sources.keys():
                raise BatchError(f"configure sources for each demand of {klass}")
            instances.append((klass, strategy, demands, planning))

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
            extra: dict[str, Any] = {}
            try:
                if getattr(strategy, "target_kind", None) == "weights":
                    days, replay = _replay_weights(
                        config, strategy, events, share, commission, provenance
                    )
                    extra = {
                        "universe": replay.universe,
                        "allocation_context": replay.context,
                        "universe_gaps": replay.gaps,
                    }
                else:
                    days = _replay(config, strategy, events, share, commission)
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
                    **extra,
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


def _weight_strategy(strategy: Strategy, config: BatchConfig) -> tuple[str, ...] | None:
    """Validate a weight strategy and return its products."""
    if getattr(strategy, "target_kind", None) != "weights":
        return None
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
    if config.universe is None:
        raise BatchError("a weight strategy needs a universe rule in the configuration")
    if not isinstance(strategy, TargetBuilder):
        raise BatchError("a weight strategy builds its targets through build_targets")
    return products


def _framework_cells(
    history: Sequence[date], sessions: Sequence[date], product: str
) -> list[CoverageCell]:
    """Contract-day rows for every planned trading day and bars for the replay sessions."""
    cells = [CoverageCell(CONTRACT_DAY, day, product) for day in history]
    cells.extend(CoverageCell(CONTRACT_BARS, day, product) for day in sessions)
    return cells


def _replay_weights(
    config: BatchConfig,
    strategy: Strategy,
    events: Mapping[str, Sequence[Any]],
    share: float,
    commission: ProductCommissionConfig,
    provenance: list[dict[str, Any]],
) -> tuple[tuple[tuple[date, DayResult], ...], WeightReplay]:
    """Replay a weight strategy: targets become engine days resolved as of each decision time."""
    from datetime import date as _date

    from joseph_dal.universe import Rule

    from joseph_mini.portfolio import EqualNotionalAllocation

    start, end = _window(config)
    weight_strategy: Any = strategy
    if config.universe is None:
        raise BatchError("a weight strategy needs a universe rule in the configuration")
    rule = Rule(**config.universe.rule.model_dump())
    products = weight_strategy.products
    calendar = tuple(getattr(strategy, "warmup_dates", ())) + tuple(
        getattr(strategy, "sessions", ())
    )
    if not calendar:
        raise BatchError("a weight strategy needs planned sessions")
    policy = EqualNotionalAllocation(config.portfolio.accounts[0].initial_capital)
    policy.share(len(config.strategies))
    identity = ",".join(
        str(revision.get("revision_id"))
        for entry in provenance
        if entry.get("capability") == CONTRACT_DAY
        for revision in entry.get("revisions", ())
    )
    from joseph_dal.universe import RolloverState

    state = tuple(
        RolloverState(product, contract, ())
        for product, contract in config.universe.initial.items()
    )
    replay = WeightReplay(
        products, weight_strategy.timezone, rule, policy, share, identity, weight_strategy, state
    )
    replay.load(events, calendar)
    try:
        plans = weight_strategy.prepare(start, end, events)
        targets = {
            day: [
                WeightTarget(*target) if not isinstance(target, WeightTarget) else target
                for target in plans[day]
            ]
            for day in plans
        }
    except WeightStrategyError as exc:
        raise BatchError(str(exc)) from exc
    except Exception as exc:
        raise BatchError(
            "a weight strategy must yield ordered timestamp, product, weight targets"
        ) from exc
    days = sorted(targets)
    if not days or days[0] < start or days[-1] > end:
        raise BatchError("strategy must prepare replay days within the configured interval")
    multiplier: dict[str, float] = {}
    margin_rates: dict[str, float] = {}
    feed = GatewayFeed()
    engine = TradingDayEngine(
        initial_capital=share,
        multiplier=multiplier,
        margin_rate=margin_rates,
        commission_config=commission,
        session_admission=strategy.session_admission,
        gateway=joseph_trading_gw.open_session(config.gateway, feed=feed),
        feed=feed,
    )
    results: list[tuple[_date, DayResult]] = []
    positions: tuple[Position, ...] = ()
    previous = replay.prior(days[0])
    for day in days:
        try:
            plan, previous = replay.plan(day, targets[day], positions, previous)
        except WeightStrategyError as exc:
            raise BatchError(str(exc)) from exc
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
            next_open=weight_strategy.decision_timing == "next_open",
        )
        results.append((day, result))
        positions = result.positions
    if hasattr(strategy, "decisions"):
        records = list(strategy.decisions)
        for day, _ in results:
            recorded = sum(1 for record in records if _record_date(record["trading_date"]) == day)
            if recorded != replay.target_counts[day]:
                raise BatchError(f"recorded decisions do not match targets on {day}")
    return tuple(results), replay
