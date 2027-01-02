"""Use admitted session catalogs and directional execution terms in Batch."""

from collections.abc import Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from joseph_dal import ContractBinding, CoverageCell, is_selector, parse_selector
from joseph_dal import verify as dal_verify
from joseph_dal.preflight import PreflightResult

from joseph_mini.batch_admission import AdmissionState
from joseph_mini.batch_config import (
    CONTRACT_OBSERVATION_MIGRATION_ERROR,
    FUTURES_COSTS_MIGRATION_ERROR,
    BatchConfig,
    canonical_physical_product,
)
from joseph_mini.batch_providers import BatchError
from joseph_mini.batch_universe import instruments
from joseph_mini.capabilities import (
    CONTRACT_OBSERVATION,
    EXECUTION_TERMS,
    FUTURE_BAR,
    FUTURE_BAR_MINUTE,
    FUTURE_CONTRACT_CATALOG,
    FUTURES_OPEN,
)
from joseph_mini.daily_futures import _opening_time
from joseph_mini.futures_terms import FuturesTerms, next_open_bar_end


def validate_strategy(config: BatchConfig, strategy: Any, declaration: Any, timing: str) -> None:
    from joseph_mini.futures_host import FuturesHost

    if declaration is None or timing not in ("same_close", "next_open", "next_close"):
        raise BatchError(
            "futures execution supports same_close, intraday next_open, or daily next_close weight strategies"
        )
    names = instruments(strategy)
    is_host = isinstance(strategy, FuturesHost)
    if getattr(config.dal, "future_bar_roles", None) is not None and (
        not is_host or timing != "next_close" or not all(map(is_selector, names))
    ):
        raise BatchError("dual-source future-bar requires a selector futures host at next_close")
    if (
        not names
        or any(canonical_physical_product(name) is None and not is_selector(name) for name in names)
        or (
            not is_host
            and (len(names) != 1 or callable(getattr(strategy, "decide_composite", None)))
            and not (
                timing == "next_open"
                and declaration.clock == FUTURE_BAR
                and callable(getattr(strategy, "build_composite_targets", None))
            )
        )
    ):
        raise BatchError(
            "futures execution requires a single fixed physical futures contract or selector"
        )
    if timing == "next_close":
        if (
            declaration.clock != FUTURE_BAR
            or config.trading_gateway.params.get("bar_class") != "daily"
        ):
            raise BatchError("daily next_close requires future-bar and an explicit daily gateway")
    elif declaration.clock == FUTURE_BAR:
        if timing != "next_open":
            raise BatchError("futures execution requires an intraday decision clock")
        if any(
            getattr(config, name, None) is None
            for name in ("decision_cutoffs", "settlement_cutoffs", "session_close")
        ):
            raise BatchError("daily next_open requires explicit clocks")
        if not config.dal.sources.get(FUTURES_OPEN):
            raise BatchError(f"configure sources for {FUTURES_OPEN}")
    if CONTRACT_OBSERVATION in config.dal.sources:
        raise BatchError(
            "futures execution uses future-bar instead of contract-observation; "
            f"{CONTRACT_OBSERVATION_MIGRATION_ERROR}"
        )
    if EXECUTION_TERMS not in config.dal.sources:
        raise BatchError(
            f"futures execution requires a source for {EXECUTION_TERMS}; {FUTURES_COSTS_MIGRATION_ERROR}"
        )


@dataclass(frozen=True)
class _ExecutionMinutes:
    """One completed physical read, borrowed only until this day's member admission."""

    planned: Any
    decision: datetime
    cells: set[CoverageCell]
    admission: tuple[str, PreflightResult]
    rows: list[tuple[datetime, Any]]


def _host_opening_cutoffs(
    planned: Any,
    state: AdmissionState,
    work_dir: Path,
    cache_dir: Path | None,
    days: set[date],
    physical: Mapping[date, set[str]],
    decisions: Mapping[date, datetime] | None = None,
    *,
    execution: _ExecutionMinutes | None = None,
) -> dict[tuple[date, str], datetime]:
    """Bound every possible host leg by an admitted physical opening bar.

    With ``decisions`` (each day's first necessary decision point) every leg must carry
    a complete bar by that point. A bar opening exactly at
    the decision point is the next bar and cannot stand in for a missing first bar, so
    the day's first visible bar is never assumed to be the right one. Night sessions and
    asynchronous opens keep their own earlier first bar; no clock time is invented.
    """
    from joseph_mini.batch import _merged_events

    if planned.settings.timing != "next_open" or not days:
        return {}
    cells = {
        CoverageCell(FUTURE_BAR_MINUTE, day, name, planned.minute_interval)
        for day in days
        for name in physical[day]
    }
    if not cells:
        return {}
    decision = decisions.get(next(iter(days))) if decisions and len(days) == 1 else None
    admission = state.admit_cached(
        FUTURE_BAR_MINUTE,
        cells,
        work_dir=work_dir / "opening-bars",
        member_minutes=("opening", id(planned), decision) if decision is not None else None,
        cache_dir=cache_dir,
        allow_manifest_subset=True,
        context=state.bar_context(cells, (*getattr(planned.strategy, "warmup_dates", ()), *days)),
    )
    # Let AdmissionState decide whether both requests share the same binding and
    # revision. Only skip the second stream, never the per-leg opening checks.
    if (
        execution is not None
        and execution.admission is admission
        and execution.planned is planned
        and execution.decision == decision
        and execution.cells == cells
        and not dal_verify._full_verification()
    ):
        return _minute_openings(execution.rows, cells, planned.minute_interval, decisions)
    _, admitted = admission
    with closing(_merged_events(FUTURE_BAR_MINUTE, admitted, cells)) as stream:
        return _minute_openings(stream, cells, planned.minute_interval, decisions)


def _minute_openings(
    stream: Iterable[tuple[datetime, Any]],
    cells: set[CoverageCell],
    minute_interval: int,
    decisions: Mapping[date, datetime] | None,
) -> dict[tuple[date, str], datetime]:
    """Check only the requested legs, using each one's own complete opening bar."""
    opens: dict[tuple[date, str], datetime] = {}
    seen: set[CoverageCell] = set()
    for _, row in stream:
        day = date.fromisoformat(str(row["day"]))
        symbol = str(row.get("symbol") or "")
        cell = CoverageCell(FUTURE_BAR_MINUTE, day, symbol, minute_interval)
        if cell not in cells:
            continue
        try:
            stamp = next_open_bar_end(row)
        except ValueError as exc:
            raise BatchError(str(exc)) from exc
        interval = row.get("interval", minute_interval)
        if (
            type(interval) is not int
            or interval != minute_interval
            or interval <= 0
            or row.get("_point_observation")
        ):
            raise BatchError(f"invalid opening bar for {symbol} on {day}")
        start = stamp - timedelta(minutes=interval)
        key = (day, symbol)
        opens[key] = min(opens.get(key, start), start)
        if decisions is None or day not in decisions or stamp <= decisions[day]:
            seen.add(cell)
    if missing := cells - seen:
        cell = min(missing, key=lambda item: (item.day, item.symbol))
        raise BatchError(f"missing opening bar for {cell.symbol} on {cell.day}")
    return opens


def _daily_opening_cutoffs(
    planned: Any,
    state: AdmissionState,
    work_dir: Path,
    cache_dir: Path | None,
    physical: Mapping[date, set[str]],
) -> dict[tuple[date, str], datetime]:
    """Use the independent opening observation for each physical execution leg."""
    from joseph_mini.batch import _merged_events

    cells = {
        CoverageCell(FUTURES_OPEN, day, symbol)
        for day, symbols in physical.items()
        for symbol in symbols
    }
    if not cells:
        return {}
    _, admitted = state.admit_cached(
        FUTURES_OPEN,
        cells,
        work_dir=work_dir / "opening-points",
        cache_dir=cache_dir,
        allow_manifest_subset=True,
    )
    opens: dict[tuple[date, str], datetime] = {}
    with closing(_merged_events(FUTURES_OPEN, admitted, cells)) as stream:
        for emitted, row in stream:
            try:
                day = date.fromisoformat(str(row["day"]))
                symbol = row["symbol"]
                stamp = _opening_time(row["timestamp"], settled_open=True)
                known = _opening_time(row["known_at"], settled_open=True)
                session_open = _opening_time(row["session_open"], settled_open=True)
                if (
                    CoverageCell(FUTURES_OPEN, day, symbol) not in cells
                    or row.get("subject") != symbol
                    or stamp.utcoffset() != timedelta(0)
                    or known.utcoffset() != timedelta(0)
                    or session_open.utcoffset() != timedelta(0)
                    or emitted != stamp
                    or session_open != stamp
                    or known > stamp
                    or (day, symbol) in opens
                ):
                    raise ValueError
            except (KeyError, TypeError, ValueError) as exc:
                raise BatchError("invalid independent opening clock") from exc
            opens[(day, symbol)] = stamp
    expected = {(day, symbol) for day, symbols in physical.items() for symbol in symbols}
    if missing := expected - opens.keys():
        day, symbol = min(missing)
        raise BatchError(f"missing independent opening clock for {symbol} on {day}")
    return opens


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
    cells = set(planned.demands.get(FUTURE_BAR_MINUTE, set()))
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


class _HostMemberTerms(FuturesTerms):
    """Admit only the selected and actually obligated contracts of each session."""

    def __init__(
        self,
        planned: Any,
        margin_class: str,
        state: AdmissionState,
        work_dir: Path,
        cache_dir: Path | None,
        provenance: list[dict[str, Any]],
    ) -> None:
        super().__init__(
            [],
            [],
            margin_class,
            timezone=planned.strategy.timezone,
        )
        if (
            getattr(getattr(getattr(state, "config", None), "dal", None), "research_inputs", None)
            is not None
        ):
            self._bind_research_terms(getattr(planned, "warnings", []))
        self.planned, self.state, self.work_dir = planned, state, work_dir
        self.cache_dir, self.provenance = cache_dir, provenance
        self._prepared_maturities: dict[str, tuple[date, date]] = {}

    def prepare_candidates(self, day: date) -> set[str]:
        return {
            symbol
            for symbol, (first, maturity) in self._prepared_maturities.items()
            if first < day <= maturity
        }

    def admit_day(
        self,
        day: date,
        symbols: set[str],
        cutoff: datetime,
        *,
        opening_symbols: set[str] | None = None,
        execution: _ExecutionMinutes | None = None,
    ) -> None:
        from joseph_dal import PhysicalMemberDemand

        if not symbols:
            return
        if cutoff.utcoffset() is None:
            raise BatchError(f"missing decision clock for futures terms on {day}")
        if opening_symbols is not None and not opening_symbols <= symbols:
            raise BatchError("opening obligations must be included in admitted symbols")
        opening_required = symbols if opening_symbols is None else opening_symbols
        opens = (
            _daily_opening_cutoffs(
                self.planned,
                self.state,
                self.work_dir / day.isoformat(),
                self.cache_dir,
                {day: opening_required},
            )
            if opening_required
            and getattr(self.planned, "daily_clock", False)
            and self.planned.settings.timing == "next_open"
            else {}
            if getattr(self.planned, "daily_clock", False)
            else _host_opening_cutoffs(
                self.planned,
                self.state,
                self.work_dir / day.isoformat(),
                self.cache_dir,
                {day},
                {day: symbols},
                decisions={day: cutoff},
                execution=execution,
            )
        )
        if opening_symbols is not None and getattr(self.planned, "daily_clock", False):
            missing = {(day, symbol) for symbol in opening_symbols} - opens.keys()
            if missing:
                _, symbol = min(missing)
                raise BatchError(f"missing independent opening clock for {symbol} on {day}")
        if any(stamp > cutoff for stamp in opens.values()):
            raise BatchError(f"opening bar is later than the decision clock on {day}")
        members = []
        for symbol in sorted(symbols):
            product = canonical_physical_product(symbol)
            if product is None:
                raise BatchError(f"invalid physical contract {symbol}")
            effective = min(cutoff, opens.get((day, symbol), cutoff))
            members.append(PhysicalMemberDemand(day, product, symbol, effective))
        request_cutoff = max(member.cutoff for member in members)
        previous = None
        if (
            self._research_terms_clock
            and getattr(self.planned, "daily_clock", False)
            and (opens or cutoff.date() < day)
        ):
            previous = max(
                (d for d in getattr(self.state, "calendar_sessions", ()) if d < day), default=None
            )
        cells = {CoverageCell(EXECUTION_TERMS, day, None)}
        try:
            admitted = self.state._admit_raw(
                {EXECUTION_TERMS: cells},
                self.work_dir / day.isoformat() / "terms",
                cache_dir=self.cache_dir,
                context=self.state.context_for(
                    {day},
                    instrument_kind="futures",
                    cutoff=request_cutoff,
                    previous_session=previous,
                ),
                physical_member_demands=tuple(members),
            )
            window = admitted.window(EXECUTION_TERMS)
            self.provenance.append(
                self.state.read_provenance(EXECUTION_TERMS, window.provider_id, window.result)
            )
            terms_rows = list(window.events())
            for member in members:
                proof = admitted.physical_member_proofs[
                    (day, member.product, member.symbol, member.cutoff)
                ]
                self._member_proofs.pop((day, member.symbol), None)
                if getattr(proof, "research_membership", False):
                    self._member_proofs[(day, member.symbol)] = proof
                previous = self._prepared_maturities.get(member.symbol)
                self._prepared_maturities[member.symbol] = (
                    min(day, previous[0]) if previous else day,
                    proof.maturity_date,
                )
                row = {
                    name: getattr(proof, name)
                    for name in (
                        "day",
                        "product",
                        "symbol",
                        "listing_date",
                        "maturity_date",
                        "multiplier",
                        "tick_size",
                    )
                }
                self.provenance.append(
                    {
                        "capability": FUTURE_CONTRACT_CATALOG,
                        "physical_member": {
                            "day": day.isoformat(),
                            "product": member.product,
                            "symbol": member.symbol,
                            "cutoff": member.cutoff.isoformat(),
                            "source": proof.source,
                            "revision_id": proof.revision_id,
                            "content_digest": proof.content_digest,
                            "research_membership": getattr(proof, "research_membership", False),
                            "known_at": (
                                proof.known_at.isoformat() if proof.known_at is not None else None
                            ),
                            "field_clocks": {
                                k: v.isoformat() for k, v in proof.field_clocks.items()
                            },
                        },
                    }
                )
                row["field_known_at"] = dict(proof.field_clocks)
                if proof.known_at is not None:
                    row["known_at"] = proof.known_at
                self._catalog[(day, member.symbol)] = [row]
                self._terms[(day, member.symbol)] = [
                    r for r in terms_rows if r.get("symbol") == member.symbol
                ]
            self.bind_opening_cutoffs(opens)
            for member in members:
                self.validate(day, member.symbol, member.cutoff)
        except BatchError:
            raise
        except Exception as exc:
            raise BatchError(f"physical execution terms admission failed on {day}: {exc}") from exc


def _group_rows(
    state: AdmissionState,
    work_dir: Path,
    cache_dir: Path | None,
    provenance: list[dict[str, Any]],
    days: set[date],
    products: set[str],
    cutoffs: Mapping[date, datetime | None],
    opens: Mapping[Any, datetime],
    is_host: bool,
    physical: Mapping[date, tuple[str, ...]] | None = None,
) -> dict[str, list[Any]]:
    from joseph_mini.batch import _merged_events

    groups = [{day} for day in sorted(days)] if is_host else [days]
    rows: dict[str, list[Any]] = {FUTURE_CONTRACT_CATALOG: []}
    rows[EXECUTION_TERMS] = []
    for group in groups:
        demands = {
            FUTURE_CONTRACT_CATALOG: {
                CoverageCell(FUTURE_CONTRACT_CATALOG, day, product)
                for product in products
                for day in group
            }
        }
        demands[EXECUTION_TERMS] = {CoverageCell(EXECUTION_TERMS, day, None) for day in group}
        context_options: dict[str, Any] = {
            "instrument_kind": "futures",
            "catalog_products": frozenset(products),
        }
        if physical is not None:
            # Day-only terms use this binding. Product catalog cells keep their full roster.
            context_options["contract_binding"] = ContractBinding(by_day=dict(physical))
        path = work_dir / EXECUTION_TERMS
        if is_host:
            (day,) = group
            cutoff = cutoffs.get(day)
            if cutoff is None or cutoff.utcoffset() is None:
                raise BatchError(f"missing decision clock for futures terms on {day}")
            context_options["cutoff"] = min(
                [cutoff, *(at for (session, _), at in opens.items() if session == day)]
            )
        if is_host or physical is not None:
            path /= next(iter(group)).isoformat()
        admitted = state.admit_group(
            demands, path, cache_dir=cache_dir, context=state.context_for(group, **context_options)
        )
        for capability, cells in demands.items():
            provider, preflight = admitted[capability]
            provenance.append(state.read_provenance(capability, provider, preflight))
            with closing(_merged_events(capability, preflight, cells)) as stream:
                rows[capability].extend(row for _, row in stream)
    return rows


class _SessionGroupTerms(FuturesTerms):
    """Bind day-only terms after selection while retaining product catalog coverage."""

    def __init__(
        self,
        planned: Any,
        margin_class: str,
        state: AdmissionState,
        work_dir: Path,
        cache_dir: Path | None,
        provenance: list[dict[str, Any]],
        cutoffs: Mapping[date, datetime | None],
    ) -> None:
        from joseph_mini.futures_host import FuturesHost

        super().__init__([], [], margin_class, timezone=planned.strategy.timezone)
        self.state, self.work_dir, self.cache_dir = state, work_dir, cache_dir
        self.provenance, self.cutoffs = provenance, cutoffs
        self.is_host = isinstance(planned.strategy, FuturesHost)

    def admit_session(
        self, day: date, symbols: set[str], openings: Mapping[tuple[date, str], datetime]
    ) -> None:
        from joseph_mini.futures_terms import _index

        products: set[str] = set()
        for symbol in symbols:
            product = canonical_physical_product(symbol)
            if product is None:
                raise BatchError(f"invalid physical contract {symbol}")
            products.add(product)
        rows = _group_rows(
            self.state,
            self.work_dir,
            self.cache_dir,
            self.provenance,
            {day},
            products,
            self.cutoffs,
            openings,
            self.is_host,
            {day: tuple(sorted(symbols))},
        )
        self._catalog.update(_index(rows[FUTURE_CONTRACT_CATALOG]))
        self._terms.update(_index(rows[EXECUTION_TERMS]))
        self.bind_opening_cutoffs(openings)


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
    from joseph_mini.futures_host import FuturesHost

    days = {cell.day for cell in cost_cells if cell.day is not None}
    if (
        (
            isinstance(planned.strategy, FuturesHost)
            or getattr(state.config.dal, "research_futures_catalog", False)
        )
        and state.config.dal.manifest is not None
        and any(is_selector(name) for name in instruments(planned.strategy))
    ):
        return _HostMemberTerms(planned, margin_class, state, work_dir, cache_dir, provenance)
    strategy = planned.strategy
    is_host = isinstance(strategy, FuturesHost)
    daily = getattr(planned, "daily_clock", False)
    opens: dict[Any, datetime] = {}
    if planned.declaration is None:
        primary = getattr(strategy, "primary_instrument", None)
        symbols = tuple(
            sorted(
                {
                    symbol
                    for symbol in (
                        primary,
                        *(cell.symbol for cells in planned.demands.values() for cell in cells),
                    )
                    if isinstance(symbol, str) and canonical_physical_product(symbol) is not None
                }
            )
        )
    else:
        symbols = instruments(strategy)
    if planned.declaration is None:
        opens = {day: at for day, at in cutoffs.items() if at is not None}
    elif planned.settings.timing == "next_open":
        fixed = {name for name in symbols if not is_selector(name)}
        if daily:
            opens = _daily_opening_cutoffs(
                planned, state, work_dir, cache_dir, {day: fixed for day in days}
            )
        elif len(fixed) != len(symbols):
            # Selector openings depend on the day's actual physical obligations.
            if state.config.dal.manifest is None:
                return _SessionGroupTerms(
                    planned, margin_class, state, work_dir, cache_dir, provenance, cutoffs
                )
        elif is_host:
            opens = _host_opening_cutoffs(
                planned, state, work_dir, cache_dir, days, {day: fixed for day in days}
            )
        else:
            opens = _overnight_opens(planned, state, work_dir, cache_dir, days)
    products: set[str] = set()
    for symbol in symbols:
        product = (
            parse_selector(symbol)[0] if is_selector(symbol) else canonical_physical_product(symbol)
        )
        if product is None:
            raise BatchError("futures execution requires physical futures contracts or selectors")
        products.add(product)
    if (
        getattr(state.config.dal, "research_futures_catalog", False)
        and symbols
        and all(not is_selector(symbol) for symbol in symbols)
    ):
        member_terms = _HostMemberTerms(
            planned, margin_class, state, work_dir, cache_dir, provenance
        )
        for day in sorted(days):
            cutoff = cutoffs.get(day)
            if cutoff is None or cutoff.utcoffset() is None:
                raise BatchError(f"missing decision clock for futures terms on {day}")
            member_terms.admit_day(day, set(symbols), cutoff)
        return member_terms
    rows = _group_rows(
        state, work_dir, cache_dir, provenance, days, products, cutoffs, opens, is_host
    )
    try:
        terms = FuturesTerms(
            rows[FUTURE_CONTRACT_CATALOG],
            rows[EXECUTION_TERMS],
            margin_class,
            timezone=strategy.timezone,
            opening_cutoffs=opens,
        )
        if getattr(state.config.dal, "research_inputs", None) is not None:
            terms._bind_research_terms(getattr(planned, "warnings", []))
        physical_symbols = tuple(symbol for symbol in symbols if not is_selector(symbol))
        if physical_symbols:
            for day in sorted(days):
                cutoff = cutoffs.get(day)
                if cutoff is None:
                    raise BatchError(f"missing decision clock for futures terms on {day}")
                for symbol in physical_symbols:
                    terms.validate(day, symbol, cutoff)
        return terms
    except ValueError as exc:
        raise BatchError(str(exc)) from exc
