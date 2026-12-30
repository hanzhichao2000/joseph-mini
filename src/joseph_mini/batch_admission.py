"""Generic DAL capability admission orchestration for Mini batch runs.

Mini owns planning, strategy demands and replay; DAL owns capability identity,
configuration boundaries, expected-record resolution, authority lineage, provider
policy and opt-in projection. This module only translates Mini's grouped demands and
contexts into DAL admission requests and preserves Mini's diagnostics/provenance shape.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from inspect import signature
from pathlib import Path
from typing import Any, Literal

import joseph_dal
from joseph_dal import (
    AdmissionContext,
    AdmissionError,
    AdmissionRequest,
    AdmissionResult,
    AdmittedWindow,
    AuthorityContext,
    ContractBinding,
    CoverageCell,
    is_selector,
)
from joseph_dal.exceptions import DalHostError
from joseph_dal.manifest_replay import load_bundle_plan
from joseph_dal.preflight import GapError, PreflightResult
from joseph_dal.streaming import ScopedRevision

from joseph_mini.batch_config import (
    BatchConfig,
    ManifestConfig,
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
from joseph_mini.capabilities import (
    CONTRACT_OBSERVATION,
    EXECUTION_COSTS,
    FUTURE_BAR,
    FUTURE_BAR_MINUTE,
    FUTURE_BAR_MINUTE_INTERVAL,
    FUTURE_CONTRACT_AUTHORITY,
    FUTURE_CONTRACT_CATALOG,
    SPOT_BAR,
    provider_declarations,
)
from joseph_mini.capabilities import (
    capability_descriptor as descriptor,
)

_UNSET = object()


def _catalog_physical(symbol: str, product: str) -> str:
    """Use DAL identity validation, including historical catalog aliases."""
    if "." not in symbol:
        # Historical short names inherit the exchange only from the admitted product.
        symbol = f"{product.partition('.')[0]}.{symbol}"
    return joseph_dal.canonical_futures_contract(product, symbol)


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
    selector_windows: dict[str, tuple[ManifestConfig, AdmittedWindow]] = field(default_factory=dict)
    receipts: dict[str, _WindowReceipt] = field(default_factory=dict)
    declared: dict[str, Any] = field(default_factory=dict)
    admitted_results: list[tuple[str, str, PreflightResult]] = field(default_factory=list)
    failed_source_counters: list[tuple[str | None, dict[str, Any]]] = field(default_factory=list)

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
        from joseph_mini.batch import _merged_events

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
            target_pinned = target in rev_pins or target in man_pins
            cells = tuple(demands[target])
            has_explicit_binding = context is not None and context.contract_binding is not None
            needs_binding = (
                (target == FUTURE_BAR or target == FUTURE_BAR_MINUTE)
                and not target_pinned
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
        if getattr(self.config.dal, "research_futures_catalog", False) and (
            FUTURE_CONTRACT_CATALOG in demands or physical_member_demands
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

    def bundle_start(self, capability: str, work_dir: Path) -> date | None:
        """Read the authenticated lower bound without assuming contiguous coverage."""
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
            plan = load_bundle_plan(request, registry, sources)
        except Exception as exc:
            raise BatchError(f"data access failed for {capability}: {_safe_message(exc)}") from exc
        role = plan.roles.get(capability)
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
        try:
            result = self._admit_raw(demands, work_dir, cache_dir=cache_dir, context=context)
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
            admitted[capability] = (window.provider_id, window.result)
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
            expected_records = self._expected_subset(
                self.config.dal.sources if corporate_actions else normalized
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
        selector_instance: str | None = None,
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
        if (
            selector_instance is not None
            and self.config.dal.manifest is not None
            and window.lake_snapshot
            and window.mode == "revision"
            and len(window.candidates) == 1
        ):
            self.selector_windows[selector_instance] = (self.config.dal.manifest, window)
        return window.provider_id, window.result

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

    def _can_plan_selector_daily(self, capability: str, cells: frozenset[CoverageCell]) -> bool:
        """Only plan physical futures cells of a fixed research bundle."""
        return (
            capability == FUTURE_BAR
            and self.config.dal.research_futures_catalog
            and self.config.dal.manifest is not None
            and all(canonical_physical_product(cell.symbol) is not None for cell in cells)
        )

    def admit_cached(
        self,
        capability: str,
        cells: Any,
        *,
        work_dir: Path,
        cache_dir: Any = _UNSET,
        allow_manifest_subset: bool = False,
        context: AdmissionContext | None = None,
        selector_instance: str | None = None,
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
        options: dict[str, Any] = {}
        if (
            selector_instance is not None
            and context is not None
            and context.cutoff is not None
            and context.instrument_kind is None
            and self._can_plan_selector_daily(capability, requested)
        ):
            # The framework consumes these physical cells only as futures.
            context = replace(context, instrument_kind="futures")
            options["selector_instance"] = selector_instance
        key = (capability, requested, _context_key(context))
        if key in self.single:
            return self.single[key]
        admitted = self.admit_single(
            capability,
            requested,
            work_dir,
            cache_dir=cache_dir,
            context=context,
            **options,
        )
        self.single[key] = admitted
        return admitted

    def selector_daily(
        self, instance_id: str, cells: set[CoverageCell], context: AdmissionContext
    ) -> tuple[str, PreflightResult] | None:
        """Narrow the instance's fixed daily snapshot after today's catalog admission."""
        from joseph_mini.as_of import _instant
        from joseph_mini.daily_futures import physical_bar_cell

        plan = self.selector_windows.get(instance_id)
        if plan is None:
            return None
        manifest, window = plan
        cutoff = context.cutoff
        if (
            not self.config.dal.research_futures_catalog
            or self.config.dal.manifest != manifest
            or self.config.dal.sources.get(FUTURE_BAR) != [window.provider_id]
            or not cells <= window.demand
            or len({cell.day for cell in cells}) != 1
            or cutoff is None
            or window.context is None
            or window.context.cutoff is None
            or cutoff > window.context.cutoff
            or replace(window.context, cutoff=cutoff) != context
        ):
            return None

        # scoped() narrows coverage, not availability. Require DAL to validate the
        # actual consumer cutoff first. A snapshot admission also checks clocks
        # beyond schema fields. Defer unusual or incomplete rows to exact admission.
        visible: set[CoverageCell] = set()
        try:
            with closing(window.open_stream(cells, cutoff=cutoff)) as stream:
                while (stamp := stream.peek()) is not None:
                    row = stream.next()
                    cell = physical_bar_cell(row)
                    if stamp > cutoff or cell not in cells or cell in visible:
                        return None
                    for key in ("field_known_at", "availability"):
                        for value in row.get(key, {}).values():
                            clock = _instant(value)
                            if clock is None or clock > cutoff:
                                return None
                    visible.add(cell)
        except (ValueError, TypeError):
            return None
        if visible != cells:
            return None
        return window.scoped(cells)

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
    for instance in instances:
        for capability, cells in instance.demands.items():
            if capability in config.dal.revisions:
                declared.setdefault(capability, set()).update(cells)
        if instance.uses_selector and not has_selector_evidence(instance.strategy):
            strategy = instance.strategy
            days = tuple(getattr(strategy, "sessions", ()))
            history = (*getattr(strategy, "warmup_dates", ()), *days)
            previous = [history[history.index(day) - 1] for day in days if history.index(day) > 0]
            if FUTURE_CONTRACT_CATALOG in config.dal.revisions:
                sessions.setdefault(FUTURE_CONTRACT_CATALOG, set()).update(
                    selector_catalog_cells(
                        strategy,
                        config,
                        universe_plugins,
                        previous,
                        ignore_missing=True,
                    )
                )
            if FUTURE_BAR_MINUTE in config.dal.revisions:
                sessions.setdefault(FUTURE_BAR_MINUTE, set()).update(
                    future_bar_minute_cells(
                        strategy,
                        days,
                        interval=getattr(instance, "minute_interval", FUTURE_BAR_MINUTE_INTERVAL),
                    )
                )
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
            previous = [history[history.index(day) - 1] for day in days if history.index(day) > 0]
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
