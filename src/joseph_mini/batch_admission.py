"""Generic DAL capability admission orchestration for Mini batch runs.

Mini owns planning, strategy demands and replay; DAL owns capability identity,
configuration boundaries, expected-record resolution, authority lineage, provider
policy and opt-in projection. This module only translates Mini's grouped demands and
contexts into DAL admission requests and preserves Mini's diagnostics/provenance shape.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Generator, Iterable, Mapping
from contextlib import ExitStack, closing
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from heapq import merge
from inspect import signature
from pathlib import Path
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

import joseph_dal
from joseph_dal import (
    RETIRED_CAPABILITY_IDS,
    AdmissionContext,
    AdmissionError,
    AdmissionRequest,
    AdmissionResult,
    AdmittedWindow,
    AuthorityContext,
    ContractBinding,
    CoverageCell,
    is_selector,
    validate_capability_id,
)
from joseph_dal import verify as dal_verify
from joseph_dal.exceptions import DalHostError
from joseph_dal.lake_admission import provider_evidence_type
from joseph_dal.manifest_replay import BundleManifestPlan, load_bundle_plan
from joseph_dal.preflight import GapError, PreflightResult
from joseph_dal.streaming import ScopedRevision, Stream, open_stream
from joseph_dal.verify import AdmittedRevision

from joseph_mini.batch_config import (
    BatchConfig,
    canonical_physical_product,
    is_canonical_product_symbol,
)
from joseph_mini.batch_pin import _provenance
from joseph_mini.batch_providers import (
    BatchError,
    _admission_error_message,
    _insufficient_coverage,
)
from joseph_mini.batch_results import _WindowReceipt
from joseph_mini.batch_universe import (
    execution_cost_cells,
    future_bar_minute_cells,
    has_selector_evidence,
    selector_catalog_cells,
)
from joseph_mini.batch_weight_decisions import _cells_by_day, _WeightInputs
from joseph_mini.capabilities import (
    CONTRACT_OBSERVATION,
    EXECUTION_COSTS,
    EXECUTION_TERMS,
    FUTURE_BAR,
    FUTURE_BAR_MINUTE,
    FUTURE_BAR_MINUTE_INTERVAL,
    FUTURE_CONTRACT_AUTHORITY,
    FUTURE_CONTRACT_CATALOG,
    SPOT_BAR,
    SPOT_BAR_MINUTE,
    provider_declarations,
)
from joseph_mini.capabilities import (
    capability_descriptor as descriptor,
)
from joseph_mini.daily_futures import _research_daily_cutoff, _stamped_events
from joseph_mini.weight_types import CONTRACT_DAY, DailySnapshot

_UNSET = object()


def _catalog_physical(symbol: str, product: str) -> str:
    """Use DAL identity validation, including historical catalog aliases."""
    if "." not in symbol:
        # Historical short names inherit the exchange only from the admitted product.
        symbol = f"{product.partition('.')[0]}.{symbol}"
    return joseph_dal.canonical_futures_contract(product, symbol)


def _member_day(
    capability: str, cells: frozenset[CoverageCell], context: AdmissionContext
) -> date | None:
    days = {cell.day for cell in cells}
    if len(days) != 1 or not context.session_days:
        return None
    day = days.pop()
    if day is None or day not in context.session_days:
        return None
    for cell in cells:
        if cell.capability_id != capability or not cell.interval or not cell.symbol:
            return None
        product = canonical_physical_product(cell.symbol)
        if not product:
            return None
        try:
            if joseph_dal.canonical_futures_contract(product, cell.symbol) != cell.symbol:
                return None
        except ValueError:
            return None
    return day


def _minute_hit(admitted: tuple[str, PreflightResult]) -> tuple[str, PreflightResult]:
    return admitted


def _context_key(context: AdmissionContext | None) -> Any:
    if context is None:
        return None
    binding = context.contract_binding
    binding_key = (
        None
        if binding is None
        else (
            tuple(sorted(binding.by_product_day.items())),
            tuple(sorted(binding.by_day.items())),
        )
    )
    return (
        context.instrument_kind,
        context.authority_binding,
        context.corporate_actions,
        context.project_catalog_to_observation,
        context.project_catalog_to_future_bar,
        context.session_days,
        tuple(
            sorted(
                (key, frozenset(days)) for key, days in (context.derived_session_days or {}).items()
            )
        ),
        tuple(sorted(context.provider_policy_flags.items())),
        context.selector,
        context.previous_session,
        context.cutoff,
        context.scope,
        context.catalog_products,
        binding_key,
    )


def scope_rows(cells: Any) -> list[dict[str, str | int | None]]:
    """Write scope cells in the order DAL writes them into a receipt manifest."""
    return [
        {
            "capability_id": cell.capability_id,
            "day": cell.day.isoformat() if cell.day else None,
            "symbol": cell.symbol,
            **({"interval": cell.interval} if cell.interval is not None else {}),
        }
        for cell in sorted(
            cells,
            key=lambda cell: (
                cell.capability_id,
                cell.day.isoformat() if cell.day else "",
                cell.symbol or "",
                cell.interval or 0,
            ),
        )
    ]


def _describe_gap(capability: str, gap: GapError) -> str:
    message = str(_insufficient_coverage(capability, gap.gaps))
    for entry in gap.payload.get("field_gaps", ()) or ():
        if not isinstance(entry, Mapping):
            continue
        fields = entry.get("missing_fields")
        if not isinstance(fields, list) or not fields:
            continue
        return f"{message}: {entry.get('contract') or entry.get('symbol')} on {entry.get('day')} missing {', '.join(map(str, fields))}"
    return message


def _gap_cause(exc: BaseException) -> GapError | None:
    if isinstance(exc, GapError):
        return exc
    cause = exc.__cause__
    if isinstance(cause, GapError):
        return cause
    return None


def _manifest_capability(manifest: Any) -> str | None:
    if not isinstance(manifest, Mapping):
        return None
    capability = manifest.get("capability_id")
    return capability if isinstance(capability, str) and capability else None


def _manifest_source_counters(manifest: Any) -> dict[str, Any] | None:
    if not isinstance(manifest, Mapping):
        return None
    summary = manifest.get("source_counters")
    if isinstance(summary, Mapping) and summary:
        return dict(summary)
    return None


def _manifest_dispatched(manifest: Any) -> bool:
    if not isinstance(manifest, Mapping):
        return False
    host = manifest.get("host_counters")
    return (
        isinstance(host, Mapping)
        and isinstance(host.get("dispatch_attempts"), int)
        and host["dispatch_attempts"] > 0
    )


def _unmeasured_summary() -> dict[str, Any]:
    return {
        "attempts": 0,
        "by_outcome": {"ok": 0, "failed": 0},
        "by_endpoint": {},
        "pages": 0,
        "retries": 0,
        "initial": 0,
        "batch_sizes": {"min": 0, "max": 0, "sum": 0},
        "live_client_constructions": 0,
        "dispatches": 0,
        "observed_dispatches": 0,
        "measured": False,
    }


def _gap_capability(gaps: frozenset[CoverageCell] | Any, fallback: str | None = None) -> str:
    names = {cell.capability_id for cell in gaps}
    if len(names) == 1:
        return next(iter(names))
    return fallback or "capability"


def _safe_message(exc: BaseException) -> str:
    if isinstance(exc, AdmissionError) and exc.__cause__ is not None:
        cause = exc.__cause__
        if not isinstance(cause, GapError):
            shown = _admission_error_message(cause) if isinstance(cause, Exception) else None
            if shown is not None and shown != str(cause):
                return shown
    if isinstance(exc, Exception):
        return _admission_error_message(exc)
    return type(exc).__name__


def selector_manifest_scope(
    capability: str,
    provider: str,
    admitted: PreflightResult,
    cells: Any,
) -> PreflightResult:
    """Expose requested cells from an already fully verified replay manifest."""
    requested = frozenset(cells)
    if not requested:
        raise BatchError(f"invalid scoped demand for {capability}")
    revisions = []
    rows = []
    for scoped, row in zip(
        admitted.revisions, admitted.manifest.get("revisions", ()), strict=False
    ):
        scope = scoped.scope & requested
        if not scope:
            continue
        revisions.append(ScopedRevision(scoped.revision, frozenset(scope), scoped.provider))
        rows.append(
            {
                "root": row.get("root"),
                "record": row["record"],
                "scope": scope_rows(scope),
            }
        )
    manifest = dict(admitted.manifest)
    manifest["demand"] = scope_rows(requested)
    manifest["revisions"] = rows
    return PreflightResult(tuple(revisions), [], manifest)


def _selector_revisions(
    result: PreflightResult, capability: str, cells: Any
) -> list[ScopedRevision[Any]]:
    requested = frozenset(cells)
    return [
        ScopedRevision(item.revision, item.scope & requested, item.provider)
        for item in result.revisions
        if item.scope & requested
    ]


@dataclass(frozen=True, kw_only=True)
class _DailyProductBars(PreflightResult):
    """Retain the admitted active contracts independently of decoded clock rows."""

    members: Mapping[CoverageCell, frozenset[CoverageCell]]


def _daily_members(
    window: AdmittedWindow, cells: set[CoverageCell]
) -> dict[CoverageCell, frozenset[CoverageCell]]:
    # Match DAL's first covering candidate, including fallback across gaps.
    remaining = {cell for cell in cells if is_canonical_product_symbol(cell.symbol)}
    members = {}
    for candidate in window.candidates:
        if not remaining:
            break
        selected = remaining & candidate.scope
        if candidate.daily_views is not None:
            for cell in selected:
                members[cell] = candidate.daily_views.members[cell]
        remaining -= selected
    return members


class TrackedWindow:
    """Forward a DAL admitted window while sharing replay-verification receipts."""

    def __init__(self, state: AdmissionState, capability: str, window: AdmittedWindow) -> None:
        self._state = state
        self._window = window
        self.capability = capability

    def __getattr__(self, name: str) -> Any:
        return getattr(self._window, name)

    @property
    def cells(self) -> frozenset[CoverageCell]:
        return self._window.demand

    def select(self, cells: Any) -> tuple[str, PreflightResult]:
        return self._state._scope_window(self.capability, self._window, cells)

    def scoped(self, cells: Any) -> tuple[str, PreflightResult]:
        return self._state._scope_window(self.capability, self._window, cells)

    def open_stream(self, cells: Any = None, *, cutoff: Any = None) -> Any:
        return self._window.open_stream(cells, cutoff=cutoff)

    def provenance_for_result(self, provider: str, result: PreflightResult) -> dict[str, Any]:
        return self._state.window_provenance(self.capability, provider, result)


@dataclass
class AdmissionState:
    """One run's DAL admission context plus pinned/window/default admitted results."""

    config: BatchConfig
    providers: Any
    base_dir: Path
    cache_dir: Path | None
    manifests: Any
    authority: AuthorityContext | None = None
    pinned: dict[str, AdmittedWindow] = field(default_factory=dict)
    windows: dict[str, Any] = field(default_factory=dict)
    window_mode: bool = False
    single: dict[tuple[Any, ...], tuple[str, PreflightResult]] = field(default_factory=dict)
    receipts: dict[str, _WindowReceipt] = field(default_factory=dict)
    declared: dict[str, Any] = field(default_factory=dict)
    admitted_results: list[tuple[str, str, PreflightResult]] = field(default_factory=list)
    failed_source_counters: list[tuple[str | None, dict[str, Any]]] = field(default_factory=list)
    prepare_only: bool = False
    _announced: set[tuple[str, str]] = field(default_factory=set, init=False)

    calendar_sessions: set[date] = field(default_factory=set)
    minute_bindings: dict[str, dict[date, DailySnapshot]] = field(default_factory=dict)
    _clock_windows: dict[tuple[Any, ...], AdmittedWindow] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.declared:
            self.declared = provider_declarations(self.providers)

    def _descriptor(self, capability: str) -> Any:
        return descriptor(capability, declared=self.declared)

    def _authority_binding(self, sources: Any = None) -> str | None:
        configured = self.config.dal.sources if sources is None else sources
        governed = any(
            self._descriptor(capability).policy.authority_governed for capability in configured
        )
        return "futures" if self.authority is not None and governed else None

    def _default_context(self, sources: Any) -> AdmissionContext:
        return AdmissionContext(
            authority_binding=self._authority_binding(sources),
            corporate_actions=self.config.dal.corporate_actions is not None,
        )

    def context_for(
        self, session_days: Iterable[date] | None = None, **overrides: Any
    ) -> AdmissionContext:
        base = self._default_context(self.config.dal.sources)
        if session_days is not None and "session_days" not in overrides:
            overrides["session_days"] = frozenset(session_days)
        return replace(base, **overrides)

    def bar_context(
        self, cells: Iterable[CoverageCell], session_days: Iterable[date]
    ) -> AdmissionContext:
        cell_list = tuple(cells)
        days = {*session_days, *(cell.day for cell in cell_list if cell.day is not None)}
        catalog_available = (
            FUTURE_CONTRACT_CATALOG in self.config.dal.sources
            or FUTURE_CONTRACT_CATALOG in self.pinned
            or FUTURE_CONTRACT_CATALOG in self.config.dal.revisions
            or FUTURE_CONTRACT_CATALOG in self.manifests
        )
        if not catalog_available and any(
            is_canonical_product_symbol(cell.symbol) for cell in cell_list
        ):
            return self.context_for(days, contract_binding=ContractBinding())
        return self.context_for(days)

    def catalog_roster(
        self,
        day: date,
        products: Iterable[str],
        *,
        work_dir: Path,
        cache_dir: Any = _UNSET,
        cutoff: datetime | None = None,
    ) -> dict[str, set[str]]:
        """Physical contracts listed by the T-dated catalog, by product."""
        products = tuple(products)
        cells = {CoverageCell(FUTURE_CONTRACT_CATALOG, day, product) for product in products}
        _, admitted = self.admit_cached(
            FUTURE_CONTRACT_CATALOG,
            cells,
            work_dir=work_dir,
            cache_dir=cache_dir,
            allow_manifest_subset=True,
            context=(
                self.context_for({day}, instrument_kind="futures", cutoff=cutoff)
                if cutoff is not None
                else None
            ),
        )
        roster: dict[str, set[str]] = {product: set() for product in products}
        try:
            with closing(stream := _merged_events(FUTURE_CONTRACT_CATALOG, admitted, cells)):
                for _, row in stream:
                    if not isinstance(row, Mapping):
                        continue
                    row_product, row_symbol = row.get("product"), row.get("symbol")
                    if isinstance(row_product, str) and isinstance(row_symbol, str):
                        roster.setdefault(row_product, set()).add(
                            _catalog_physical(row_symbol, row_product)
                        )
        except Exception as exc:
            raise BatchError(f"catalog stream decoding failed on {day}") from exc
        return roster

    def _catalog_available(self) -> bool:
        return (
            FUTURE_CONTRACT_CATALOG in self.config.dal.sources
            or FUTURE_CONTRACT_CATALOG in self.pinned
            or FUTURE_CONTRACT_CATALOG in self.config.dal.revisions
            or FUTURE_CONTRACT_CATALOG in self.manifests
        )

    def _fixed_contract_binding(
        self,
        instruments: tuple[str, ...],
        days: Iterable[date],
        *,
        work_dir: Path,
        cache_dir: Any,
    ) -> ContractBinding:
        """Bind fixed contracts per cost day after checking each T-dated catalog listing."""
        by_product: dict[str, tuple[str, ...]] = {}
        for contract in instruments:
            product = canonical_physical_product(contract)
            if product is None:
                raise BatchError(f"cannot derive a canonical product for contract {contract}")
            by_product[product] = (*by_product.get(product, ()), contract)
        binding: dict[tuple[str, date], tuple[str, ...]] = {}
        for day in sorted(set(days)):
            roster = self.catalog_roster(
                day,
                sorted(by_product),
                work_dir=work_dir / day.isoformat() / "t-catalog",
                cache_dir=cache_dir,
            )
            for product, contracts in by_product.items():
                for contract in contracts:
                    if contract not in roster.get(product, set()):
                        raise BatchError(
                            f"fixed contract {contract} on {day} is not listed in the "
                            f"T-dated {FUTURE_CONTRACT_CATALOG}"
                        )
                binding[(product, day)] = contracts
        return ContractBinding(by_product_day=binding)

    def cost_context(
        self,
        strategy: Any,
        cells: Iterable[CoverageCell],
        *,
        work_dir: Path | None = None,
        cache_dir: Any = _UNSET,
    ) -> AdmissionContext:
        cell_list = tuple(cells)
        history = {
            *getattr(strategy, "warmup_dates", ()),
            *getattr(strategy, "sessions", ()),
            *(cell.day for cell in cell_list if cell.day is not None),
        }
        primary = getattr(strategy, "primary_instrument", None)
        additional = getattr(strategy, "additional_instruments", ())
        instruments = (
            *((primary,) if isinstance(primary, str) else ()),
            *(tuple(additional) if isinstance(additional, (list, tuple)) else ()),
        )
        has_selector = any(is_selector(item) for item in instruments)
        products = tuple(getattr(strategy, "products", ()) or ())
        catalog_available = self._catalog_available()
        day_only = bool(cell_list) and all(
            cell.symbol is None and cell.day is not None for cell in cell_list
        )
        if (
            day_only
            and has_selector
            and catalog_available
            and products
            and all(is_canonical_product_symbol(product) for product in products)
        ):
            return self.context_for(history, catalog_products=frozenset(products))
        # Pinned, replay-manifest and window catalogs plan only T-1 catalog cells for fixed
        # legs; their T-dated listing check is not planned, so they keep the unbound context.
        direct_catalog = (
            self.config.dal.manifest is None
            and FUTURE_CONTRACT_CATALOG in self.config.dal.sources
            and FUTURE_CONTRACT_CATALOG not in self.config.dal.revisions
            and FUTURE_CONTRACT_CATALOG not in self.manifests
            and FUTURE_CONTRACT_CATALOG not in self.pinned
            and not self.window_mode
        )
        if (
            day_only
            and direct_catalog
            and instruments
            and not has_selector
            and all(canonical_physical_product(item) is not None for item in instruments)
        ):
            binding = self._fixed_contract_binding(
                instruments,
                (cell.day for cell in cell_list if cell.day is not None),
                work_dir=(self.base_dir if work_dir is None else work_dir) / "fixed-contract",
                cache_dir=cache_dir,
            )
            return self.context_for(history, contract_binding=binding)
        return self.context_for(history, contract_binding=ContractBinding())

    @staticmethod
    def _revision_paths(value: Any) -> tuple[Path, ...]:
        if isinstance(value, (str, Path)):
            return (Path(value),)
        return tuple(Path(item) for item in value)

    def _expected_subset(self, capabilities: Any, derived: Any = ()) -> dict[str, Any]:
        names = set(capabilities) | set(derived)
        return {
            capability: path
            for capability, path in self.config.dal.expected_records.items()
            if capability in names
        }

    def _request(
        self,
        demands: dict[str, Any],
        work_dir: Path,
        *,
        allow_partial: bool,
        required_demands: dict[str, Any] | None,
        context: AdmissionContext | None,
        capability_contexts: dict[str, AdmissionContext] | None,
        cache_dir: Any,
        expected_records: dict[str, Any],
        revisions: Any = _UNSET,
        replay_manifests: Any = _UNSET,
        physical_member_demands: tuple[Any, ...] = (),
    ) -> AdmissionRequest:
        all_sources = self.config.dal.sources
        all_revisions = self.config.dal.revisions if revisions is _UNSET else revisions
        all_manifests = self.manifests if replay_manifests is _UNSET else replay_manifests
        sources = all_sources
        rev_pins = all_revisions
        man_pins = all_manifests
        bundle = getattr(self.config.dal, "manifest", None)
        if len(demands) == 1 and bundle is None:
            target = next(iter(demands))
            keep = {target, FUTURE_CONTRACT_AUTHORITY, *expected_records}
            rev_pins = {c: v for c, v in all_revisions.items() if c in keep}
            man_pins = {c: v for c, v in all_manifests.items() if c in keep}
            cells = tuple(demands[target])
            has_explicit_binding = context is not None and context.contract_binding is not None
            needs_binding = (
                (target == FUTURE_BAR or target == FUTURE_BAR_MINUTE)
                and not has_explicit_binding
                and any(is_canonical_product_symbol(cell.symbol) for cell in cells)
            )
            if needs_binding and FUTURE_CONTRACT_CATALOG in all_sources:
                if FUTURE_CONTRACT_CATALOG in all_revisions:
                    rev_pins[FUTURE_CONTRACT_CATALOG] = all_revisions[FUTURE_CONTRACT_CATALOG]
                if FUTURE_CONTRACT_CATALOG in all_manifests:
                    man_pins[FUTURE_CONTRACT_CATALOG] = all_manifests[FUTURE_CONTRACT_CATALOG]
            sources = {
                c: v
                for c, v in all_sources.items()
                if c in keep or (c == FUTURE_CONTRACT_CATALOG and needs_binding)
            }
        if getattr(self.config.dal, "memory_future_bars", False):
            # Keep published terms/catalog in a different DAL admission. Only
            # reference inputs may use the per-request temporary revision store.
            if FUTURE_BAR in demands:
                if len(demands) != 1 or set(sources) != {FUTURE_BAR}:
                    raise AdmissionError("memory future-bar requires isolated physical demands")
                cache_dir = None
            else:
                sources = {k: v for k, v in sources.items() if k != FUTURE_BAR}
                cache_dir = Path(work_dir) / "reference-cache"
        read_policy: Literal["local_first", "strict_local"] = (
            "strict_local" if bundle is not None else "local_first"
        )
        member_options: dict[str, Any] = (
            {"physical_member_demands": physical_member_demands} if physical_member_demands else {}
        )
        product_bar_binding = any(
            capability == FUTURE_BAR
            and any(is_canonical_product_symbol(cell.symbol) for cell in cells)
            for capability, cells in demands.items()
        )
        if getattr(self.config.dal, "research_futures_catalog", False) and (
            FUTURE_CONTRACT_CATALOG in demands or physical_member_demands or product_bar_binding
        ):
            if bundle is None or read_policy != "strict_local":
                raise AdmissionError("research futures catalog requires a fixed manifest")
            if context is None or context.instrument_kind != "futures":
                raise AdmissionError("research futures catalog requires a futures decision context")
            cutoff = (
                min(member.cutoff for member in physical_member_demands)
                if physical_member_demands
                else context.cutoff
            )
            if cutoff is None or cutoff.utcoffset() is None:
                raise AdmissionError(
                    "research futures catalog requires a timezone-aware decision clock"
                )
            if "research_catalog_cutoff" not in signature(AdmissionRequest).parameters:
                raise AdmissionError(
                    "installed DAL does not support research futures catalog admission"
                )
            member_options["research_catalog_cutoff"] = cutoff
        return AdmissionRequest(
            manifest=bundle.reference() if bundle is not None else None,
            demands=demands,
            sources=sources,
            providers=self.providers,
            work_dir=Path(work_dir),
            base_dir=self.base_dir,
            cache_dir=self.cache_dir if cache_dir is _UNSET else cache_dir,
            revisions=rev_pins,
            replay_manifests=man_pins,
            expected_records=expected_records,
            provider_settings=self.config.dal.providers,
            authority=self.authority,
            context=context if context is not None else self._default_context(sources),
            capability_contexts=capability_contexts or {},
            read_policy=read_policy,
            allow_partial=allow_partial,
            required_demands=required_demands,
            persist_manifest=False,
            **member_options,
        )

    def _bundle_plan(self, work_dir: Path, label: str) -> BundleManifestPlan:
        request = self._request(
            {},
            work_dir,
            allow_partial=False,
            required_demands=None,
            context=None,
            capability_contexts=None,
            cache_dir=None,
            expected_records={},
        )
        sources = {cap: tuple(ids) for cap, ids in self.config.dal.sources.items()}
        try:
            registry = joseph_dal.default_capability_registry(declared=self.declared)
            return load_bundle_plan(request, registry, sources)
        except Exception as exc:
            raise BatchError(f"data access failed for {label}: {_safe_message(exc)}") from exc

    def bundle_disallows_cache(self) -> bool:
        """Check the archive policy only against roles in a verified fixed bundle."""
        if self.config.dal.manifest is None:
            return False
        archive_sources = {
            cap
            for cap in self.config.dal.sources
            if getattr(self._descriptor(cap).policy, "exact_archive_replay", False)
        }
        if not archive_sources:
            return False
        plan = self._bundle_plan(self.base_dir, "manifest bundle")
        return not archive_sources.isdisjoint(plan.roles)

    def bundle_start(self, capability: str, work_dir: Path) -> date | None:
        """Read the authenticated lower bound without assuming contiguous coverage."""
        role = self._bundle_plan(work_dir, capability).roles.get(capability)
        if role is None:
            return None
        return min((cell.day for cell in role.covered if cell.day is not None), default=None)

    def admit_group(
        self,
        demands: dict[str, Any],
        work_dir: Path,
        *,
        cache_dir: Any = _UNSET,
        context: AdmissionContext | None = None,
    ) -> dict[str, tuple[str, PreflightResult]]:
        """Admit related capabilities in one DAL request, e.g. a catalog and its terms."""
        requested = demands
        capability_contexts = None
        if FUTURE_CONTRACT_CATALOG in demands and FUTURE_CONTRACT_CATALOG in self.manifests:
            try:
                raw = self.manifests[FUTURE_CONTRACT_CATALOG]["demand"]
                full = frozenset(
                    CoverageCell(
                        row["capability_id"], date.fromisoformat(row["day"]), row["symbol"]
                    )
                    for row in raw
                )
                if len(full) != len(raw) or not set(demands[FUTURE_CONTRACT_CATALOG]) <= full:
                    raise ValueError("catalog manifest does not cover requested scope")
            except (KeyError, TypeError, ValueError) as exc:
                raise BatchError(f"invalid catalog replay manifest: {exc}") from exc
            demands = {**demands, FUTURE_CONTRACT_CATALOG: full}
            if context is not None:
                capability_contexts = {FUTURE_CONTRACT_CATALOG: replace(context, cutoff=None)}
        if (
            EXECUTION_TERMS in demands
            and getattr(self.config.dal, "research_inputs", None) is not None
            and context is not None
        ):
            capability_contexts = dict(capability_contexts or {})
            capability_contexts[EXECUTION_TERMS] = replace(context, cutoff=None)
        try:
            result = self._admit_raw(
                demands,
                work_dir,
                cache_dir=cache_dir,
                context=context,
                capability_contexts=capability_contexts,
            )
        except BatchError:
            raise
        except Exception as exc:
            gap = _gap_cause(exc)
            if gap is not None:
                capability = _gap_capability(gap.gaps)
                raise BatchError(_describe_gap(capability, gap)) from exc
            names = ", ".join(sorted(demands))
            raise BatchError(f"data access failed for {names}: {_safe_message(exc)}") from exc
        admitted = {}
        for capability in demands:
            window = result.window(capability)
            selected = window.result
            if capability == FUTURE_CONTRACT_CATALOG and capability in self.manifests:
                selected = selector_manifest_scope(
                    capability, window.provider_id, selected, requested[capability]
                )
            admitted[capability] = (window.provider_id, selected)
        return admitted

    def _admit_raw(
        self,
        demands: dict[str, Any],
        work_dir: Path,
        *,
        allow_partial: bool = False,
        required_demands: dict[str, Any] | None = None,
        context: AdmissionContext | None = None,
        capability_contexts: dict[str, AdmissionContext] | None = None,
        cache_dir: Any = _UNSET,
        expected_records: dict[str, Any] | None = None,
        revisions: Any = _UNSET,
        replay_manifests: Any = _UNSET,
        physical_member_demands: tuple[Any, ...] = (),
    ) -> AdmissionResult:
        normalized: dict[str, tuple[Any, ...]] = {}
        for capability, cells in demands.items():
            values = tuple(cells)
            if values:
                normalized[capability] = values
        if not normalized:
            raise BatchError("admission requires grouped capability demands")
        if expected_records is None:
            contexts = (
                context if context is not None else self._default_context(self.config.dal.sources),
                *(capability_contexts or {}).values(),
            )
            corporate_actions = any(
                item.corporate_actions
                or any(
                    item.provider_policy_flags.get(name, False)
                    for name in ("corporate_actions", "corporate_action_verification")
                )
                for item in contexts
            )
            binding_catalog = (
                not corporate_actions
                and (context is None or context.contract_binding is None)
                and any(
                    (capability == FUTURE_BAR or capability == FUTURE_BAR_MINUTE)
                    and any(is_canonical_product_symbol(cell.symbol) for cell in cells)
                    for capability, cells in normalized.items()
                )
                and FUTURE_CONTRACT_CATALOG in self.config.dal.sources
            )
            expected_records = self._expected_subset(
                self.config.dal.sources if corporate_actions else normalized,
                (FUTURE_CONTRACT_CATALOG,) if binding_catalog else (),
            )
            if corporate_actions and SPOT_BAR not in expected_records:
                raise AdmissionError(
                    "corporate actions require one pinned spot-bar expected record"
                )
        request = self._request(
            normalized,
            work_dir,
            allow_partial=allow_partial,
            required_demands=required_demands,
            context=context,
            capability_contexts=capability_contexts,
            cache_dir=cache_dir,
            expected_records=expected_records,
            revisions=revisions,
            replay_manifests=replay_manifests,
            physical_member_demands=physical_member_demands,
        )
        if self.prepare_only and request.read_policy == "local_first" and not request.manifest:
            for capability, names in sorted(request.sources.items()):
                if capability in request.revisions or capability in request.replay_manifests:
                    continue
                for name in names:
                    registration = request.providers.get(name)
                    if registration is None or (name, capability) in self._announced:
                        continue
                    spec = getattr(registration.provider, "row_spec", None)
                    if provider_evidence_type(registration, spec) == "snapshot":
                        continue
                    self._announced.add((name, capability))
                    print(
                        f"WARNING: Preflight provider={name} capability={capability} "
                        "checks the cache first when configured; DAL may request missing data "
                        "only when configuration and authorization permit.",
                        file=sys.stderr,
                        flush=True,
                    )
        try:
            result = joseph_dal.admit_capabilities(request)
        except Exception as exc:
            self._record_failed_source_counters(exc, normalized)
            raise
        for capability in result.windows:
            window = result.window(capability)
            self.admitted_results.append((capability, window.provider_id, window.result))
        return result

    def _record_failed_source_counters(self, exc: Exception, normalized: Mapping[str, Any]) -> None:
        outer_manifest = getattr(exc, "manifest", None)
        summary = _manifest_source_counters(outer_manifest)
        summary_manifest = outer_manifest
        if summary is None and isinstance(exc, (AdmissionError, DalHostError)):
            inner = exc.__cause__ if exc.__cause__ is not None else exc.__context__
            inner_manifest = getattr(inner, "manifest", None) if inner is not None else None
            summary = _manifest_source_counters(inner_manifest)
            if summary is not None:
                summary_manifest = inner_manifest
            elif _manifest_dispatched(inner_manifest) or _manifest_dispatched(outer_manifest):
                summary = _unmeasured_summary()
                summary_manifest = (
                    inner_manifest if isinstance(inner_manifest, Mapping) else outer_manifest
                )
        if summary is None and _manifest_dispatched(outer_manifest):
            summary = _unmeasured_summary()
        if summary is None:
            return

        name = _manifest_capability(summary_manifest)
        if name is None:
            name = _manifest_capability(outer_manifest)
        if name is None and len(normalized) == 1:
            name = next(iter(normalized))
        if name is None:
            gaps = getattr(exc, "gaps", None) or ()
            gap_capabilities = {
                cell.capability_id
                for cell in gaps
                if isinstance(getattr(cell, "capability_id", None), str)
            }
            if len(gap_capabilities) == 1:
                name = next(iter(gap_capabilities))
        self.failed_source_counters.append((name, summary))

    def admit_single(
        self,
        capability: str,
        cells: Any,
        work_dir: Path,
        *,
        cache_dir: Any = _UNSET,
        context: AdmissionContext | None = None,
        _clock_key: tuple[Any, ...] | None = None,
    ) -> tuple[str, PreflightResult]:
        """Admit one capability's exact demand through the DAL generic entry."""
        if capability not in self.config.dal.sources:
            raise BatchError(f"configure a source for {capability}")
        try:
            result = self._admit_raw(
                {capability: cells},
                work_dir,
                cache_dir=cache_dir,
                context=context,
            )
        except GapError as exc:
            raise BatchError(_describe_gap(capability, exc)) from exc
        except Exception as exc:
            gap = _gap_cause(exc)
            if gap is not None:
                raise BatchError(_describe_gap(capability, gap)) from exc
            raise BatchError(f"data access failed for {capability}: {_safe_message(exc)}") from exc
        window = result.window(capability)
        selected = window.result
        if capability == FUTURE_BAR and isinstance(window, AdmittedWindow):
            members = _daily_members(window, set(window.demand))
            if members:
                selected = _DailyProductBars(
                    selected.revisions,
                    selected.journal,
                    selected.manifest,
                    selected.gaps,
                    members=members,
                )
        admitted = window.provider_id, selected
        if (
            _clock_key is not None
            and window.mode == "revision"
            and window.context == context
            and not window.gaps
        ):
            self._clock_windows[_clock_key] = window
        return admitted

    def pinned_one(
        self,
        capability: str,
        cells: Any,
        required: Any,
        work_dir: Path,
    ) -> AdmittedWindow:
        """Admit one pinned capability once for the whole run."""
        if capability not in self.config.dal.sources:
            raise BatchError(f"configure a source for {capability}")
        required_demands = {capability: tuple(required)} if required else None
        try:
            result = self._admit_raw(
                {capability: cells},
                work_dir,
                allow_partial=True,
                required_demands=required_demands,
            )
        except Exception as exc:
            gap = _gap_cause(exc)
            if gap is not None:
                raise BatchError(_describe_gap(capability, gap)) from exc
            raise BatchError(f"data access failed for {capability}: {_safe_message(exc)}") from exc
        window = result.window(capability)
        if capability in self.config.dal.revisions or capability in self.manifests:
            self.pinned[capability] = window
        return window

    def _scope_pinned(
        self, capability: str, window: AdmittedWindow, cells: Any
    ) -> tuple[str, PreflightResult]:
        try:
            return window.scoped(cells)
        except AdmissionError as exc:
            gap = _gap_cause(exc)
            if gap is not None:
                raise BatchError(_describe_gap(capability, gap)) from gap
            if str(exc).startswith("invalid scoped demand for capability"):
                raise BatchError(f"invalid scoped demand for {capability}") from exc
            raise BatchError(f"data access failed for {capability}: {_safe_message(exc)}") from exc
        except GapError as exc:
            raise BatchError(_describe_gap(capability, exc)) from exc

    def _scope_window(
        self, capability: str, window: AdmittedWindow, cells: Any
    ) -> tuple[str, PreflightResult]:
        try:
            return window.scoped(cells)
        except AdmissionError as exc:
            gap = _gap_cause(exc)
            if gap is not None or str(exc).startswith("insufficient coverage for capability"):
                raise BatchError(
                    f"insufficient coverage for {capability}: required cells missing"
                ) from exc
            if str(exc).startswith("invalid scoped demand for capability"):
                raise BatchError(f"invalid scoped demand for {capability}") from exc
            raise BatchError(f"data access failed for {capability}: {_safe_message(exc)}") from exc
        except GapError as exc:
            raise BatchError(
                f"insufficient coverage for {capability}: required cells missing"
            ) from exc

    def scope_pinned(self, capability: str, cells: Any) -> tuple[str, PreflightResult]:
        return self._scope_pinned(capability, self.pinned[capability], cells)

    def scope_window(self, capability: str, cells: Any) -> tuple[str, PreflightResult]:
        return self._scope_window(capability, self.windows[capability], cells)

    def admit_cached(
        self,
        capability: str,
        cells: Any,
        *,
        work_dir: Path,
        cache_dir: Any = _UNSET,
        allow_manifest_subset: bool = False,
        context: AdmissionContext | None = None,
        member_minutes: tuple[Literal["execute", "opening"], int, datetime] | None = None,
        strategy_clock: tuple[Literal["plan", "cutoff"], int] | None = None,
    ) -> tuple[str, PreflightResult]:
        """Serve a demand from its pinned/window admission or admit and cache it once."""
        requested = frozenset(cells)
        if capability in self.pinned:
            return self._scope_pinned(capability, self.pinned[capability], requested)
        if self.window_mode and capability in self.windows:
            return self._scope_window(capability, self.windows[capability], requested)
        if self.window_mode and self._descriptor(capability).policy.authority_governed:
            raise BatchError(f"insufficient coverage for {capability}: required cells missing")
        manifest = self.manifests.get(capability)
        if allow_manifest_subset and manifest is not None:
            try:
                manifest_cells = frozenset(
                    CoverageCell(
                        row["capability_id"],
                        date.fromisoformat(row["day"]),
                        row["symbol"],
                        row.get("interval"),
                    )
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
        key = (capability, requested, _context_key(context))
        member_key = None
        if (
            member_minutes is not None
            and member_minutes[2].utcoffset() is not None
            and capability == FUTURE_BAR_MINUTE
            and context is not None
            and manifest is None
            and not self.window_mode
            and self.config.dal.manifest is not None
            and self.config.dal.research_futures_catalog
            and not dal_verify._full_verification()
            and (day := _member_day(capability, requested, context)) is not None
        ):
            # Only admitted execution bars may seed this alias. Preserve the original
            # DAL context for admission and all fields except extra session days
            # for lookup, including cutoff, binding and provider policy.
            local = replace(context, session_days=frozenset({day}))
            member_key = (
                "member-minute",
                member_minutes[1:],  # Same planned instance and actual decision clock.
                self.config.dal.manifest.sha256,
                requested,
                _context_key(local),
            )
            if member_minutes[0] == "opening" and member_key in self.single:
                return _minute_hit(self.single[member_key])
        if key in self.single:
            return self.single[key]
        # Only the strategy's original clock admission can seed daily cutoff reads.
        # Leave provider selection and ordering to DAL and count only real admissions.
        clock_options: dict[str, tuple[Any, ...]] = {}
        if (
            strategy_clock is not None
            and capability == SPOT_BAR_MINUTE
            and manifest is None
            and not self.window_mode
            and (bundle := self.config.dal.manifest) is not None
            and self.config.dal.research_futures_catalog
            and (settings := getattr(dal_verify, "verification_settings", None)) is not None
            and (policy := settings()).personal
            and not policy.full
        ):
            identity = (
                strategy_clock[1],
                capability,
                bundle.sha256,
                tuple(self.config.dal.sources[capability]),
                self.cache_dir if cache_dir is _UNSET else cache_dir,
                policy,
            )
            if strategy_clock[0] == "plan":
                clock_options["_clock_key"] = identity
            elif (
                (window := self._clock_windows.get(identity)) is not None
                and window.context == context
                and requested <= window.demand
            ):
                return self._scope_pinned(capability, window, requested)
        admitted = self.admit_single(
            capability,
            requested,
            work_dir,
            cache_dir=cache_dir,
            context=context,
            **clock_options,
        )
        self.single[key] = admitted
        if member_key is not None and member_minutes is not None and member_minutes[0] == "execute":
            self.single[member_key] = admitted
        return admitted

    def receive(self, record: Any) -> _WindowReceipt:
        key = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        receipt = self.receipts.get(key)
        if receipt is None:
            receipt = _WindowReceipt(dict(record))
            self.receipts[key] = receipt
        return receipt

    def window_provenance(
        self, capability: str, provider: str, result: PreflightResult
    ) -> dict[str, Any]:
        source = _provenance(capability, provider, result)
        rows = sorted(
            zip(result.revisions, result.manifest["revisions"], strict=True),
            key=lambda pair: (pair[1]["record"]["revision_id"], repr(pair[1]["scope"])),
        )
        for revision, (_, row) in zip(source["revisions"], rows, strict=True):
            revision["receipt"] = self.receive(row["record"])
        return source

    def read_provenance(
        self, capability: str, provider: str, result: PreflightResult
    ) -> dict[str, Any]:
        if capability in self.windows:
            return self.window_provenance(capability, provider, result)
        return _provenance(capability, provider, result)


def _window(config: BatchConfig) -> tuple[date, date]:
    if config.start is None or config.end is None:
        raise BatchError("start and end dates are required")
    return config.start, config.end


def _reject_retired_capability(capability: Any) -> None:
    if not isinstance(capability, str):
        return
    if capability in RETIRED_CAPABILITY_IDS:
        raise BatchError(f"retired capability {capability} is unsupported")
    try:
        validate_capability_id(capability)
    except ValueError as exc:
        if "retired capability" in str(exc):
            raise BatchError(str(exc)) from None


def _bar_demand_context(
    admission_cache: Any,
    cells: Iterable[CoverageCell],
    planning_history: Iterable[date],
    timezone_name: str,
) -> Any:
    from zoneinfo import ZoneInfo

    context = admission_cache.bar_context(cells, planning_history)
    days = [
        cell.day for cell in cells if cell.capability_id == CONTRACT_DAY and cell.day is not None
    ]
    cutoff = context.cutoff or (
        datetime.combine(max(days), datetime.max.time(), tzinfo=ZoneInfo(timezone_name))
        if days
        else None
    )
    return context if context.cutoff is not None else replace(context, cutoff=cutoff)


def _merged_events(
    capability: str, result: PreflightResult, cells: set[CoverageCell] | None = None
) -> Generator[tuple[datetime, Any], None, None]:
    def validate_event(event: tuple[datetime, Any]) -> tuple[datetime, Any]:
        _, row = event
        if (
            capability == FUTURE_BAR_MINUTE
            and isinstance(row, Mapping)
            and row.get("_point_observation")
        ):
            raise BatchError("invalid execution bar source")
        return event

    if result.manifest.get("mode") == "memory":
        # Rows stay in this process; the source's ordered events replace revision streams.
        from joseph_mini.daily_futures import memory_daily_row, physical_bar_cell

        physical = (
            cells is not None
            and capability == FUTURE_BAR
            and all(canonical_physical_product(cell.symbol) is not None for cell in cells)
        )
        for event in cast(Any, result).events():
            if physical and cells is not None and physical_bar_cell(event[1]) not in cells:
                continue
            if capability == FUTURE_BAR:
                event = event[0], memory_daily_row(event[1])
            yield validate_event(event)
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
            streams.append(
                _stamped_events(stack.enter_context(closing(stream)), revision.scope, capability)
            )
        # The stable merge uses revision ID order to break ties, like the former stable sort.
        for event in merge(*streams, key=lambda item: item[0]):
            yield validate_event(event)


def _window_provenance(
    capability: str, provider: str, result: PreflightResult, window: Any
) -> dict[str, Any]:
    method = getattr(window, "provenance_for_result", None)
    if callable(method):
        return cast(dict[str, Any], method(provider, result))
    return _provenance(capability, provider, result)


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


def _read_provenance(
    capability: str, provider: str, result: PreflightResult, cache: Any
) -> dict[str, Any]:
    if hasattr(cache, "read_provenance"):
        return cast(dict[str, Any], cast(Any, cache).read_provenance(capability, provider, result))
    return _provenance(capability, provider, result)


def _research_roster_cutoff(
    clocks: Mapping[date, datetime], day: date, enabled: bool
) -> datetime | None:
    cutoff = clocks.get(day)
    if enabled and cutoff is None:
        raise BatchError(f"missing decision clock for research catalog on {day}")
    return cutoff


def _verify_manifest_catalog_binding(
    admission_cache: AdmissionState,
    manifest: Mapping[str, Any],
    calendar: tuple[date, ...],
    work_dir: Path,
    cache: Path | None,
) -> None:
    """Verify the original entire catalog binding before exposing any daily product view."""
    original = manifest.get("catalog_binding")
    if not isinstance(original, Mapping):
        raise BatchError("daily replay catalog binding missing")
    try:
        declared = original["catalog"]["demand"]
        cells = frozenset(
            CoverageCell(row["capability_id"], date.fromisoformat(row["day"]), row["symbol"])
            for row in declared
        )
        if not cells or len(cells) != len(declared) or scope_rows(cells) != declared:
            raise ValueError("invalid catalog demand")
        if any(cell.capability_id != FUTURE_CONTRACT_CATALOG for cell in cells):
            raise ValueError("invalid catalog capability")
        provider, result = admission_cache.admit_cached(
            FUTURE_CONTRACT_CATALOG,
            cells,
            work_dir=work_dir,
            cache_dir=cache,
            allow_manifest_subset=True,
            context=admission_cache.context_for(calendar, instrument_kind="futures"),
        )
        if FUTURE_CONTRACT_CATALOG in admission_cache.manifests:
            result = selector_manifest_scope(FUTURE_CONTRACT_CATALOG, provider, result, cells)
        buckets: dict[tuple[str, date], set[str]] = {}
        for cell in cells:
            if not isinstance(cell.symbol, str) or type(cell.day) is not date:
                raise ValueError("invalid catalog binding cell")
            buckets[(cell.symbol, cell.day)] = set()
        with closing(stream := _merged_events(FUTURE_CONTRACT_CATALOG, result, set(cells))):
            for _, row in stream:
                day = row.get("day")
                day = date.fromisoformat(day) if isinstance(day, str) else day
                product, symbol = row.get("product"), row.get("symbol")
                key = (product, day)
                if key not in buckets or not isinstance(symbol, str):
                    raise ValueError("catalog row outside original binding")
                buckets[key].add(_catalog_physical(symbol, product))
        binding = ContractBinding(
            by_product_day={key: tuple(sorted(values)) for key, values in buckets.items()}
        )
        entries = []
        for row in result.manifest.get("revisions", ()):
            record = row["record"]
            entries.append(
                {
                    name: record.get(name)
                    for name in ("revision_id", "source", "schema_version", "content_digest")
                }
                | {"scope": row["scope"]}
            )
        entries.sort(
            key=lambda row: (str(row["revision_id"] or ""), str(row["content_digest"] or ""))
        )
        if original["binding"] != binding.summary() or original["catalog"]["revisions"] != entries:
            raise ValueError("daily replay catalog binding mismatch")
    except (KeyError, TypeError, ValueError) as exc:
        raise BatchError(f"daily replay catalog binding mismatch: {exc}") from exc


def _manifest_product_bars(
    admission_cache: AdmissionState,
    products: set[CoverageCell],
    calendar: tuple[date, ...],
    cutoff: datetime,
    work_dir: Path,
    cache: Path | None,
) -> tuple[str, _DailyProductBars, list[dict[str, Any]]]:
    """Verify the complete physical manifest, then bind its views per product/day."""
    from joseph_dal.daily_selection import DailyBars, DailyViews
    from joseph_dal.universe_filter import DataDemand

    manifest = admission_cache.manifests[FUTURE_BAR]
    _verify_manifest_catalog_binding(
        admission_cache, manifest, calendar, work_dir / "binding", cache
    )
    declared_catalog = manifest["catalog_binding"]["catalog"]["demand"]
    if any(
        {
            "capability_id": FUTURE_CONTRACT_CATALOG,
            "day": cell.day.isoformat() if cell.day is not None else None,
            "symbol": cell.symbol,
        }
        not in declared_catalog
        for cell in products
    ):
        raise BatchError("daily replay catalog binding does not cover requested product")
    try:
        raw = manifest["demand"]
        physical = frozenset(
            CoverageCell(
                row["capability_id"],
                date.fromisoformat(row["day"]),
                row["symbol"],
                row.get("interval"),
            )
            for row in raw
        )
        if not physical or len(physical) != len(raw) or scope_rows(physical) != raw:
            raise ValueError("invalid manifest demand")
        if any(
            cell.capability_id != FUTURE_BAR or canonical_physical_product(cell.symbol) is None
            for cell in physical
        ):
            raise ValueError("manifest requires physical daily bars")
    except (KeyError, TypeError, ValueError) as exc:
        raise BatchError("invalid physical future-bar replay manifest") from exc
    provider, admitted = admission_cache.admit_cached(
        FUTURE_BAR,
        physical,
        work_dir=work_dir / "verified-manifest",
        cache_dir=cache,
        context=admission_cache.bar_context(physical, calendar),
    )
    revisions: list[ScopedRevision[Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    roster = {}
    provenance = [_provenance(FUTURE_BAR, provider, admitted)]
    provenance[0]["catalog_binding_role"] = "original physical replay manifest"
    for product in sorted(products, key=lambda cell: (str(cell.day), str(cell.symbol))):
        catalog_cell = CoverageCell(FUTURE_CONTRACT_CATALOG, product.day, product.symbol)
        catalog_provider, catalog = admission_cache.admit_cached(
            FUTURE_CONTRACT_CATALOG,
            {catalog_cell},
            work_dir=work_dir / "catalog" / str(product.symbol),
            cache_dir=cache,
            allow_manifest_subset=True,
            context=admission_cache.context_for(
                calendar,
                cutoff=None if FUTURE_CONTRACT_CATALOG in admission_cache.manifests else cutoff,
                instrument_kind="futures",
            ),
        )
        provenance.append(_provenance(FUTURE_CONTRACT_CATALOG, catalog_provider, catalog))
        visible_catalog = (
            selector_manifest_scope(
                FUTURE_CONTRACT_CATALOG, catalog_provider, catalog, {catalog_cell}
            )
            if FUTURE_CONTRACT_CATALOG in admission_cache.manifests
            else catalog
        )
        bars = DailyBars(visible_catalog, catalog_cell, cutoff, admitted.manifest["source"])

        def use_manifest(needed: frozenset[CoverageCell]) -> PreflightResult:
            if not needed <= physical:
                raise BatchError("insufficient coverage for physical future-bar replay manifest")
            return admitted

        coverage = bars.prepare(DataDemand(frozenset({product})), use_manifest, cutoff=cutoff)
        facts = coverage.rows.get(product, ())
        if coverage.gaps or not facts:
            raise BatchError(
                f"insufficient visible daily bars for {product.symbol} on {product.day}"
            )
        members = frozenset(fact.cell for fact in facts)
        roster[product] = members
        views = DailyViews({product: members}, {}, {product: bars})
        for scoped, row in zip(admitted.revisions, admitted.manifest["revisions"], strict=True):
            view = views.scoped(scoped, frozenset({product}))
            if view.scope:
                revisions.append(view)
                manifest_rows.append({**row, "scope": scope_rows(view.scope)})
    return (
        provider,
        _DailyProductBars(tuple(revisions), [], {"revisions": manifest_rows}, members=roster),
        provenance,
    )


def _bundle_product_bars(
    admission_cache: AdmissionState,
    products: set[CoverageCell],
    calendar: tuple[date, ...],
    cutoff: datetime,
    work_dir: Path,
    cache: Path | None,
) -> tuple[str, _DailyProductBars, list[dict[str, Any]]]:
    """Expand a product only through the bundle's authenticated daily catalog."""
    from joseph_dal.daily_selection import DailyPlan

    catalog_cells = {
        CoverageCell(FUTURE_CONTRACT_CATALOG, cell.day, cell.symbol) for cell in products
    }
    context = admission_cache.context_for(calendar, cutoff=cutoff, instrument_kind="futures")
    cat_provider, catalog = admission_cache.admit_cached(
        FUTURE_CONTRACT_CATALOG,
        catalog_cells,
        work_dir=work_dir / "catalog",
        cache_dir=cache,
        context=context,
    )
    try:
        plan = DailyPlan(catalog, frozenset(products), cutoff)
        provider, physical = admission_cache.admit_cached(
            FUTURE_BAR,
            plan.physical,
            work_dir=work_dir / "physical",
            cache_dir=cache,
            context=context,
        )
        views = plan.views(physical, physical.manifest["source"])
        if views.gaps:
            raise BatchError("insufficient physical future-bar bundle coverage")
        revisions = tuple(views.scoped(item, frozenset(products)) for item in physical.revisions)
        rows = [
            {**row, "scope": scope_rows(view.scope)}
            for view, row in zip(revisions, physical.manifest["revisions"], strict=True)
            if view.scope
        ]
        revisions = tuple(view for view in revisions if view.scope)
        return (
            provider,
            _DailyProductBars(revisions, [], {"revisions": rows}, members=views.members),
            [
                _provenance(FUTURE_CONTRACT_CATALOG, cat_provider, catalog),
                _provenance(FUTURE_BAR, provider, physical),
            ],
        )
    except BatchError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise BatchError(f"daily product bundle binding failed: {exc}") from exc


def _admit_daily_product_bars(
    admission_cache: AdmissionState,
    cells: Iterable[CoverageCell],
    history: Iterable[date],
    timezone_name: str,
    work_dir: Path,
    cache: Path | None,
) -> tuple[str, PreflightResult, list[dict[str, Any]]]:
    """Admit product-clock bars at each cell day's own decision cutoff."""
    requested = frozenset(cells)
    calendar = tuple(history)
    cutoffs = admission_cache.config.decision_cutoffs or {}
    revisions: list[ScopedRevision[Any]] = []
    rows: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    members: dict[CoverageCell, frozenset[CoverageCell]] = {}
    provider: str | None = None
    by_day = _cells_by_day(requested)
    for day in sorted(day for day in by_day if day is not None):
        daily = by_day.pop(day)
        requires_cutoff = any(is_canonical_product_symbol(cell.symbol) for cell in daily)
        cutoff = cutoffs.get(day)
        assumption = None
        if (
            admission_cache.config.dal.research_inputs is not None
            and timezone_name == "Asia/Shanghai"
        ):
            start = admission_cache.config.start
            explicit = cutoff
            cutoff = _research_daily_cutoff(day, explicit, warmup=start is not None and day < start)
            if cutoff != explicit:
                assumption = (
                    "research daily availability at 18:00 Asia/Shanghai"
                    if explicit is None
                    else "research daily availability capped at 18:00 Asia/Shanghai"
                )
        if (requires_cutoff and cutoff is None) or (
            cutoff is not None
            and (
                cutoff.utcoffset() is None
                or cutoff.astimezone(ZoneInfo(timezone_name)).date() != day
            )
        ):
            raise BatchError(f"missing or invalid explicit decision cutoff on {day}")
        products = {cell for cell in daily if is_canonical_product_symbol(cell.symbol)}
        # A carried physical leg can disappear from today's active roster and still
        # needs its own execution data. Do not bind it to the new product roster.
        for label, group in (("product", products), ("physical", daily - products)):
            if not group:
                continue
            bundle = getattr(admission_cache.config.dal, "manifest", None)
            if label == "product" and (
                bundle is not None or FUTURE_BAR in admission_cache.manifests
            ):
                assert cutoff is not None
                project = _bundle_product_bars if bundle is not None else _manifest_product_bars
                current, projected, sources = project(
                    admission_cache, group, calendar, cutoff, work_dir / day.isoformat(), cache
                )
                if provider is not None and current != provider:
                    raise BatchError("daily product bar source changed across sessions")
                provider = current
                members.update(projected.members)
                revisions.extend(projected.revisions)
                rows.extend(projected.manifest["revisions"])
                provenance.extend(sources)
                continue
            context = replace(admission_cache.bar_context(group, calendar), cutoff=cutoff)
            if label == "product" and getattr(
                admission_cache.config.dal, "research_futures_catalog", False
            ):
                context = replace(context, instrument_kind="futures")
            if label == "physical" and FUTURE_BAR in admission_cache.manifests:
                current, full = admission_cache.admit_cached(
                    FUTURE_BAR,
                    group,
                    work_dir=work_dir / day.isoformat() / label,
                    cache_dir=cache,
                    allow_manifest_subset=True,
                    context=admission_cache.bar_context(group, calendar),
                )
                result = selector_manifest_scope(FUTURE_BAR, current, full, group)
            else:
                current, result = admission_cache.admit_single(
                    FUTURE_BAR,
                    group,
                    work_dir / day.isoformat() / label,
                    cache_dir=cache,
                    context=context,
                )
            if provider is not None and current != provider:
                raise BatchError("daily product bar source changed across sessions")
            provider = current
            if isinstance(result, _DailyProductBars):
                members.update(result.members)
            revisions.extend(result.revisions)
            rows.extend(result.manifest["revisions"])
            entry = _provenance(FUTURE_BAR, current, result)
            if cutoff is not None:
                entry["admission_cutoff"] = cutoff.isoformat()
            if assumption is not None:
                entry["admission_cutoff_assumption"] = assumption
            provenance.append(entry)
    if provider is None:
        raise BatchError("daily product bar demand is empty")
    return (
        provider,
        _DailyProductBars(tuple(revisions), [], {"revisions": rows}, members=members),
        provenance,
    )


def _previous_sessions(history: tuple[date, ...], days: tuple[date, ...]) -> list[date]:
    """Return each session's predecessor using its first occurrence in history."""
    first: dict[date, int] = {}
    for index, day in enumerate(history):
        first.setdefault(day, index)

    previous = []
    for day in days:
        position = first.get(day)
        if position is None:
            position = history.index(day)  # Preserve tuple.index's missing-day error.
        if position > 0:
            previous.append(history[position - 1])
    return previous


def prepare_pinned_admissions(
    state: AdmissionState,
    instances: Any,
    universe_plugins: Any,
    *,
    work_dir: Path,
) -> None:
    """Admit each remaining exact-pinned capability once, before the first replay session."""
    config = state.config
    start, end = (config.start, config.end)
    if start is None or end is None:
        raise BatchError("start and end dates are required")
    declared: dict[str, set[CoverageCell]] = {}
    sessions: dict[str, set[CoverageCell]] = {}
    for index, instance in enumerate(instances):
        clock = getattr(getattr(instance, "declaration", None), "clock", None)
        daily_product_clock = (
            clock == FUTURE_BAR
            and getattr(getattr(instance, "settings", None), "timing", None) == "next_open"
            and getattr(instance, "daily_clock", False)
            and any(
                is_canonical_product_symbol(cell.symbol)
                for cell in getattr(instance, "strategy_cells", {}).get(FUTURE_BAR, ())
            )
        )
        if daily_product_clock and FUTURE_CONTRACT_CATALOG in config.dal.revisions:
            sessions.setdefault(FUTURE_CONTRACT_CATALOG, set()).update(
                CoverageCell(FUTURE_CONTRACT_CATALOG, cell.day, cell.symbol)
                for cell in instance.strategy_cells.get(FUTURE_BAR, ())
                if is_canonical_product_symbol(cell.symbol)
            )
        for capability, cells in instance.demands.items():
            if capability in config.dal.revisions:
                accepted = (
                    {cell for cell in cells if not is_canonical_product_symbol(cell.symbol)}
                    if daily_product_clock and capability == FUTURE_BAR
                    else cells
                )
                declared.setdefault(capability, set()).update(accepted)
        if instance.uses_selector and not has_selector_evidence(instance.strategy):
            strategy = instance.strategy
            days = tuple(getattr(strategy, "sessions", ()))
            history = (*getattr(strategy, "warmup_dates", ()), *days)
            previous = _previous_sessions(history, days)
            bound = (
                state.minute_bindings.get(config.strategies[index].id)
                if state.minute_bindings
                else None
            )
            if FUTURE_CONTRACT_CATALOG in config.dal.revisions:
                sessions.setdefault(FUTURE_CONTRACT_CATALOG, set()).update(
                    selector_catalog_cells(
                        strategy,
                        config,
                        universe_plugins,
                        history if bound else previous,
                        ignore_missing=True,
                    )
                )
            if FUTURE_BAR_MINUTE in config.dal.revisions:
                optional = sessions.setdefault(FUTURE_BAR_MINUTE, set())
                interval = getattr(instance, "minute_interval", FUTURE_BAR_MINUTE_INTERVAL)
                if bound:
                    # Only replay sessions can leave positions behind. Allow a later
                    # exit without making the old leg a required signal or clock.
                    earlier: set[str] = set(config.strategies[index].prepare_coverage)
                    for day in sorted(days):
                        snapshot = bound.get(day)
                        current = snapshot.contract if snapshot else None
                        optional.update(
                            CoverageCell(FUTURE_BAR_MINUTE, day, symbol, interval)
                            for symbol in earlier
                            if symbol != current
                        )
                        if current is not None:
                            earlier.add(current)
                else:
                    optional.update(future_bar_minute_cells(strategy, days, interval=interval))
    if EXECUTION_COSTS in config.dal.revisions:
        for instance in instances:
            declared.setdefault(EXECUTION_COSTS, set()).update(
                execution_cost_cells(instance.strategy, start, end)
            )
    demands = {
        capability: declared.get(capability, set()) | sessions.get(capability, set())
        for capability in sorted(declared.keys() | sessions.keys())
    }
    demands = {capability: cells for capability, cells in demands.items() if cells}
    if not demands:
        return
    native_sessions = {
        day
        for instance in instances
        if instance.uses_selector and has_selector_evidence(instance.strategy)
        for day in getattr(instance.strategy, "sessions", ())
    }
    needs_observations = any(
        instance.uses_selector and not has_selector_evidence(instance.strategy)
        for instance in instances
    )
    catalog_pinned = FUTURE_CONTRACT_CATALOG in demands
    project_observations = (
        bool(needs_observations)
        and catalog_pinned
        and CONTRACT_OBSERVATION in config.dal.revisions
        and CONTRACT_OBSERVATION in config.dal.sources
    )
    project_future = (
        bool(native_sessions)
        and catalog_pinned
        and FUTURE_BAR in config.dal.revisions
        and FUTURE_BAR in config.dal.sources
    )
    session_days = (
        frozenset(native_sessions) if native_sessions and not needs_observations else None
    )
    derived_session_days = {FUTURE_BAR: frozenset(native_sessions)} if native_sessions else None
    context = AdmissionContext(
        corporate_actions=config.dal.corporate_actions is not None,
        authority_binding=state._authority_binding(),
        project_catalog_to_observation=project_observations,
        project_catalog_to_future_bar=project_future,
        session_days=session_days,
        derived_session_days=derived_session_days,
    )
    derived: set[str] = set()
    if project_observations:
        derived.add(CONTRACT_OBSERVATION)
    if project_future:
        derived.add(FUTURE_BAR)
    expected = state._expected_subset(demands, derived)
    required = {
        capability: tuple(cells)
        for capability, cells in declared.items()
        if capability in demands and cells
    }
    try:
        result = state._admit_raw(
            demands,
            work_dir,
            allow_partial=True,
            required_demands=required or None,
            context=context,
            expected_records=expected,
        )
    except Exception as exc:
        gap = _gap_cause(exc)
        if gap is not None:
            capability = _gap_capability(gap.gaps)
            raise BatchError(_describe_gap(capability, gap)) from exc
        raise BatchError(_safe_message(exc)) from exc
    for capability in result.windows:
        state.pinned[capability] = result.window(capability)


def prepare_window_admissions(
    state: AdmissionState,
    instances: Any,
    universe_plugins: Any,
    *,
    work_dir: Path,
) -> None:
    """Admit file-only windows once and bind retained fragments to one authority."""
    config = state.config
    if state.authority is None:
        raise BatchError(f"window admission requires {FUTURE_CONTRACT_AUTHORITY}")
    demands: dict[str, set[CoverageCell]] = {}
    for instance in instances:
        strategy = instance.strategy
        days = tuple(getattr(strategy, "sessions", ()))
        history = (*getattr(strategy, "warmup_dates", ()), *days)
        for capability, cells in instance.demands.items():
            if state._descriptor(capability).policy.authority_governed:
                demands.setdefault(capability, set()).update(cells)
        if instance.uses_selector and not has_selector_evidence(strategy):
            previous = _previous_sessions(history, days)
            demands.setdefault(FUTURE_CONTRACT_CATALOG, set()).update(
                selector_catalog_cells(strategy, config, universe_plugins, previous)
            )
            demands.setdefault(FUTURE_BAR_MINUTE, set()).update(
                future_bar_minute_cells(
                    strategy,
                    days,
                    interval=getattr(instance, "minute_interval", FUTURE_BAR_MINUTE_INTERVAL),
                )
            )
    demands = {capability: cells for capability, cells in demands.items() if cells}
    if not demands:
        state.window_mode = True
        return
    for capability in demands:
        priority = config.dal.sources.get(capability)
        if not priority or any(
            getattr(state.providers[name], "transports", None) != ("file",) for name in priority
        ):
            raise BatchError(f"window admission requires file-only providers for {capability}")
    native_sessions = {
        day
        for instance in instances
        if instance.uses_selector and has_selector_evidence(instance.strategy)
        for day in getattr(instance.strategy, "sessions", ())
    }
    needs_observations = any(
        instance.uses_selector and not has_selector_evidence(instance.strategy)
        for instance in instances
    )
    catalog_present = bool(demands.get(FUTURE_CONTRACT_CATALOG))
    project_observations = bool(needs_observations) and catalog_present
    project_future = bool(native_sessions) and catalog_present
    context = AdmissionContext(
        corporate_actions=config.dal.corporate_actions is not None,
        authority_binding=state._authority_binding(),
        project_catalog_to_observation=project_observations,
        project_catalog_to_future_bar=project_future,
        session_days=(
            frozenset(native_sessions) if native_sessions and not needs_observations else None
        ),
        derived_session_days=(
            {FUTURE_BAR: frozenset(native_sessions)} if native_sessions else None
        ),
    )
    derived: set[str] = set()
    if project_observations:
        derived.add(CONTRACT_OBSERVATION)
    if project_future:
        derived.add(FUTURE_BAR)
    expected = state._expected_subset(demands, derived)
    try:
        result = state._admit_raw(
            demands,
            work_dir,
            allow_partial=True,
            context=context,
            expected_records=expected,
        )
    except Exception as exc:
        detail = _safe_message(exc)
        if "partial preflight requires one automatic local-first file provider" in detail:
            if project_observations and CONTRACT_OBSERVATION in detail:
                raise BatchError(
                    f"window admission requires file-only providers for {CONTRACT_OBSERVATION}"
                ) from exc
            if project_future and FUTURE_BAR in detail:
                raise BatchError(
                    f"window admission requires file-only providers for {FUTURE_BAR}"
                ) from exc
        gap = _gap_cause(exc)
        if gap is not None:
            capability = _gap_capability(gap.gaps)
            raise BatchError(_describe_gap(capability, gap)) from exc
        raise BatchError(detail) from exc
    unadmitted_derived = sorted(set(getattr(result, "derived_demands", {})) - set(result.windows))
    if unadmitted_derived:
        raise BatchError(
            f"window admission requires file-only providers for {unadmitted_derived[0]}"
        )
    for capability in result.windows:
        state.windows[capability] = TrackedWindow(state, capability, result.window(capability))
    state.window_mode = True


def resolve_authority_context(
    config: BatchConfig,
    providers: Any,
    base_dir: Path,
    cache_dir: Path | None,
) -> AuthorityContext | None:
    """Resolve Mini's configured authority through DAL's generic entry."""
    declared = provider_declarations(providers)
    governed = frozenset(
        capability
        for capability in config.dal.sources
        if descriptor(capability, declared=declared).policy.authority_governed
    )
    try:
        return joseph_dal.resolve_authority(
            sources=config.dal.sources,
            providers=providers,
            revisions=config.dal.revisions,
            expected_records=config.dal.expected_records,
            base_dir=base_dir,
            cache_dir=cache_dir,
            provider_settings=config.dal.providers,
            governed_capabilities=governed,
        )
    except (DalHostError, ValueError, OSError, RuntimeError) as exc:
        detail = _admission_error_message(exc) if isinstance(exc, Exception) else str(exc)
        raise BatchError(f"invalid contract authority: {detail}") from exc


def _merge_source_counters(summaries: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    total: dict[str, Any] = {
        "attempts": 0,
        "by_outcome": {"ok": 0, "failed": 0},
        "by_endpoint": {},
        "pages": 0,
        "retries": 0,
        "initial": 0,
        "batch_sizes": {"min": 0, "max": 0, "sum": 0},
        "live_client_constructions": 0,
        "dispatches": 0,
        "observed_dispatches": 0,
        "measured": True,
    }
    minimums: list[int] = []
    measured_all = True
    for summary in summaries:
        measured_all = measured_all and bool(summary.get("measured", True))
        for key in (
            "attempts",
            "pages",
            "retries",
            "initial",
            "live_client_constructions",
            "dispatches",
            "observed_dispatches",
        ):
            total[key] += int(summary.get(key, 0))
        outcome = summary.get("by_outcome") or {}
        total["by_outcome"]["ok"] += int(outcome.get("ok", 0))
        total["by_outcome"]["failed"] += int(outcome.get("failed", 0))
        for endpoint, count in (summary.get("by_endpoint") or {}).items():
            by_endpoint = total["by_endpoint"]
            by_endpoint[endpoint] = by_endpoint.get(endpoint, 0) + int(count)
        sizes = summary.get("batch_sizes") or {}
        total["batch_sizes"]["sum"] += int(sizes.get("sum", 0))
        if int(summary.get("attempts", 0)) > 0:
            minimums.append(int(sizes.get("min", 0)))
        maximum = int(sizes.get("max", 0))
        total["batch_sizes"]["max"] = max(total["batch_sizes"]["max"], maximum)
    if minimums:
        total["batch_sizes"]["min"] = min(minimums)
    total["measured"] = measured_all and total["observed_dispatches"] == total["dispatches"]
    return total
