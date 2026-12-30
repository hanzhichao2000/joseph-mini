"""Validate provider declarations and present safe Batch admission diagnostics."""

from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import date, datetime
from types import ModuleType
from typing import Any
from zoneinfo import ZoneInfo

from joseph_api.env import Declaration
from joseph_dal import CoverageCell, capability_descriptor
from joseph_dal.cache_policy import check_uncached_features, resolve_cache_policy
from joseph_dal.exceptions import DalHostError
from joseph_dal.streaming import ScopedRevision
from joseph_dal.verify import AdmittedRevision

from joseph_mini.batch_config import BatchConfig
from joseph_mini.batch_signals import _demand_cells
from joseph_mini.capabilities import (
    EXECUTION_COSTS,
    EXECUTION_TERMS,
    FUTURE_BAR,
    FUTURE_CONTRACT_CATALOG,
    TRADING_CALENDAR,
    provider_declarations,
    provider_policy_flags,
)


class BatchError(ValueError):
    """An error with a diagnostic safe to show at the CLI boundary."""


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
    def __init__(self, inputs: Any, timezone: str):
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


def _execution_cost_cells(strategy: Any, start: date, end: date) -> set[CoverageCell]:
    """The execution-cost cells one strategy's replay sessions need."""
    days = (
        {cell.day for cell in _demand_cells(strategy, start, end) if cell.day is not None}
        if not getattr(strategy, "sessions", ())
        else set(strategy.sessions)
    )
    days.update(getattr(strategy, "review_days", None) or ())
    return {CoverageCell(EXECUTION_COSTS, day, None) for day in days}


def coalesce_scoped_revisions(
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


_DAL_LAYER_ROOTS = frozenset(
    {
        "joseph_dal",
        "joseph_dal_tiingo",
        "joseph_api",
    }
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
    if type(exc) in _DESIGNED_DIAGNOSTICS and _raised_in_dal_layer(exc):
        return str(exc)
    return type(exc).__name__


def _insufficient_coverage(capability: str, gaps: Iterable[CoverageCell]) -> BatchError:
    """Name the cells no selected revision covers."""
    missing = frozenset(gaps)
    missing_days = sorted({cell.day.isoformat() for cell in missing if cell.day})
    dates = ", ".join(missing_days[:5])
    if len(missing_days) > 5:
        dates += ", …"
    cells = sorted((str(cell.symbol), str(cell.day)) for cell in missing)
    detail = ", ".join(f"{symbol} on {day}" for symbol, day in cells[:5])
    if len(cells) > 5:
        detail += ", …"
    return BatchError(
        f"insufficient coverage for {capability}: {len(missing)} missing cells"
        + (f" on {dates}" if dates else "")
        + (f" ({detail})" if detail else "")
    )


def offline_settings(
    config: BatchConfig, modules: list[ModuleType]
) -> tuple[list[Declaration], list[tuple[str, str]]]:
    declarations: list[Declaration] = []
    reservations: set[tuple[str, str]] = set()
    selected = {provider for sources in config.dal.sources.values() for provider in sources}
    for module in modules:
        for provider_id, provider in getattr(module, "DAL_PROVIDERS", {}).items():
            if provider_id not in selected:
                continue
            settings = getattr(provider, "offline_declarations", ())
            if not isinstance(settings, tuple) or any(
                not isinstance(item, Declaration)
                or not isinstance(item.owner, str)
                or not isinstance(item.name, str)
                or not isinstance(item.allowed_sources, frozenset)
                or any(not isinstance(source, str) for source in item.allowed_sources)
                or any(
                    type(value) is not bool
                    for value in (
                        item.is_shared,
                        item.sensitive,
                        item.controlled_allow_environment,
                        item.controlled_allow_override,
                        item.required,
                    )
                )
                for item in settings
            ):
                raise ValueError("invalid offline declarations")
            for declaration in settings:
                declarations.append(declaration)
                reservations.add((declaration.owner, f"JOSEPH_{declaration.owner.upper()}_"))
    return declarations, sorted(reservations)


def has_uncached_source(config: BatchConfig, providers: dict[str, Any]) -> bool:
    dal = config.dal
    declared = provider_declarations(providers)
    try:
        modes: set[bool] = set()
        for capability, priority in dal.sources.items():
            descriptor = capability_descriptor(capability, declared=declared)
            for name in priority:
                registration = providers[name]
                policy = resolve_cache_policy(registration, dal.providers)
                flags = descriptor.provider_flags.merged(provider_policy_flags(registration))
                corporate = bool(
                    dal.corporate_actions is not None
                    and flags.enabled("corporate_action_verification")
                )
                check_uncached_features(
                    name,
                    policy,
                    expected_record=dal.expected_records.get(capability),
                    pinned_revisions=capability in dal.revisions
                    or capability in dal.replay_manifests,
                    corporate_actions=corporate,
                    contract_authority=flags.enabled("authority_receipt"),
                )
                if policy.effective and (
                    getattr(registration, "memory_batch", False)
                    or getattr(registration.provider, "memory_batch", False)
                ):
                    raise BatchError(f"provider {name!r} serves data in memory only")
                if not policy.effective and flags.enabled("requires_published_revision"):
                    raise BatchError(f"source {name!r} requires a published {capability} revision")
                if dal.memory_future_bars and policy.effective == (capability == FUTURE_BAR):
                    raise BatchError("only future-bar must be uncached with memory_future_bars")
                modes.add(policy.effective)
    except (DalHostError, ValueError) as exc:
        raise BatchError(str(exc)) from None
    if dal.memory_future_bars:
        if (
            not dal.sources.get(FUTURE_BAR)
            or not dal.sources.get(TRADING_CALENDAR)
            or not dal.sources.get(FUTURE_CONTRACT_CATALOG)
            or not dal.sources.get(EXECUTION_TERMS)
            or len(dal.sources) != 4
            or dal.revisions
            or dal.replay_manifests
            or dal.manifest
            or dal.future_bar_roles
            or dal.expected_records
            or dal.cache_dir is not None
            or config.universe is not None
        ):
            raise BatchError("memory_future_bars requires separate unpinned fixed futures inputs")
        return True
    if len(modes) > 1:
        raise BatchError("cannot mix cached and uncached sources in one batch")
    if False in modes and dal.cache_dir is not None:
        raise BatchError("uncached sources cannot use dal.cache_dir")
    return False in modes
