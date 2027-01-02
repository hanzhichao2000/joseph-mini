"""Synchronous futures strategies share a registered portfolio and one physical account."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from datetime import date, datetime
from types import ModuleType
from typing import Any
from zoneinfo import ZoneInfo

from joseph_dal import CoverageCell, UniverseSymbolsConfig, parse_selector

from joseph_mini.as_of import _instant, _trading_day
from joseph_mini.batch_config import (
    BatchConfig,
    ConfigError,
    bind_universe_symbols,
)
from joseph_mini.capabilities import FUTURE_CONTRACT_CATALOG
from joseph_mini.decision_host import PARITY_CAPTURE, decision_registries, registered_factory

_ClockGrid = tuple[Mapping[CoverageCell, Iterable[datetime]], dict[date, list[CoverageCell]]]


def _read_selection_evidence(strategy: Any, stamp: datetime, view: Any) -> Any:
    """Call the optional hook without allowing it to change strategy state."""
    state = deepcopy(vars(strategy), {id(view): view})
    result = strategy.selection_evidence(stamp, view)
    if vars(strategy) != state:
        vars(strategy).clear()
        vars(strategy).update(state)
        raise ValueError("selection evidence mutated the strategy")
    return result


def _record_selection_evidence(strategy: Any, start: int, evidence: Any) -> None:
    for record in getattr(strategy, "decisions", ())[start:]:
        inputs = record.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            raise TypeError("invalid recorded decision inputs")
        record["inputs"] = dict(inputs, selection_evidence=deepcopy(evidence))


class SelectorEvidenceError(ValueError):
    """A published selector has no usable mapping evidence."""


class _Subject:
    def __init__(
        self,
        view: Any,
        products: tuple[str, ...],
        clock_subjects: frozenset[str],
        session_day: date | None = None,
    ):
        self.view = view
        self.products = frozenset(products) | clock_subjects
        self.verified_clock = view.verified_clock
        self.session_day = (
            session_day if session_day is not None else getattr(view, "session_day", None)
        )

    def rows(self, clock: str) -> tuple[Any, ...]:
        return tuple(
            row
            for row in self.view.rows(clock)
            if (row.get("subject") or row.get("symbol") or row.get("instrument")) in self.products
        )

    def rows_after(self, clock: str, after: datetime) -> tuple[Any, ...]:
        return tuple(
            row
            for row in self.view.rows_after(clock, after)
            if (row.get("subject") or row.get("symbol") or row.get("instrument")) in self.products
        )


class FuturesHost:
    target_kind = "weights"
    planning = "calendar"
    session_admission = False
    _settled_clocks: dict[tuple[date, datetime], dict[str, datetime]] | None = None

    def __init__(
        self, children: dict[str, Any], portfolio: Any, *, allow_duplicate_products: bool = False
    ):
        self.children = children
        self.portfolio = portfolio
        first = next(iter(children.values()))
        self.clock = first.clock
        self.timezone = first.timezone
        self.decision_timing = first.decision_timing
        self.lookback_sessions = first.lookback_sessions
        self.warmup_sessions = first.warmup_sessions
        self.build_targets = first.build_targets
        self.build_composite_targets = first.build_composite_targets
        pairs: dict[str, str] = {}
        for child in children.values():
            instruments = (child.primary_instrument, *getattr(child, "additional_instruments", ()))
            if (
                not child.products
                or len(child.products) != len(instruments)
                or hasattr(child, "initial_capital")
                or hasattr(child, "commission_config")
                or not callable(getattr(child, "publish", None))
                or any(
                    getattr(child, k) != getattr(self, k)
                    for k in (
                        "clock",
                        "timezone",
                        "decision_timing",
                        "lookback_sessions",
                        "warmup_sessions",
                        "planning",
                        "session_admission",
                        "target_kind",
                    )
                )
            ):
                raise ConfigError(
                    "shared futures strategies require one synchronous clock and matched products"
                )
            for product, instrument in zip(child.products, instruments, strict=True):
                if pairs.setdefault(instrument, product) != product:
                    raise ConfigError("ambiguous futures product mapping")
        self.universe = tuple(pairs)
        self.products = tuple(pairs.values())
        if not allow_duplicate_products and len(set(self.products)) != len(self.products):
            raise ConfigError("ambiguous futures product mapping")
        self.primary_instrument = self.universe[0]
        self.additional_instruments = self.universe[1:]
        self._budget_from: dict[str, date | None] = {}
        for child in children.values():
            start = getattr(child, "budget_from", None)
            if start is not None and type(start) is not date:
                raise ConfigError("budget_from requires a date")
            for instrument in (
                child.primary_instrument,
                *getattr(child, "additional_instruments", ()),
            ):
                if self._budget_from.setdefault(instrument, start) != start:
                    raise ConfigError("conflicting budget_from dates")
        self._tradable = self._budget = self.universe
        self._bound_day: date | None = None
        self.decisions: list[dict[str, Any]] = []
        self.latest: dict[str, Any] = {}
        # Strategy claims are retained for the replay to verify against admitted inputs.
        self.selector_evidence: dict[str, Any] = {}
        self.held_selectors: set[str] = set()
        self._clock_grids: dict[str, _ClockGrid] = {}

    @property
    def has_listing_budget(self) -> bool:
        return any(value is not None for value in self._budget_from.values())

    def describe(self) -> dict[str, Any]:
        return {
            "name": "shared futures",
            "parameters": {key: c.describe() for key, c in self.children.items()},
        }

    def plan(self, sessions: list[date], warmup_sessions: list[date]) -> None:
        self.sessions = sessions
        self.warmup_dates = warmup_sessions
        self._day: date | None = None
        self._index = 0
        self.decisions.clear()
        self.latest.clear()
        self._bound_day = None
        self._tradable = self._budget = self.universe
        self.selector_evidence.clear()
        self.held_selectors.clear()
        self._clock_grids.clear()
        self._settled_clocks = None
        for c in self.children.values():
            c.plan(sessions, warmup_sessions)

    def bind_members(self, resolved: tuple[Any, ...], catalogs: dict[str, Any]) -> Any:
        """Reserve a listed leg's slice even when it has no previous-day rank."""
        from joseph_dal.universe_filter import admitted_catalog

        from joseph_mini.batch_providers import BatchError

        tradable = tuple(s.selector for s in resolved if s.contract is not None)
        if (
            not tradable
            or tuple(s.selector for s in resolved) != self.universe
            or any(s.day != resolved[0].day for s in resolved)
        ):
            raise BatchError("missing composite instrument resolution")
        budget = []
        for snap in resolved:
            start = self._budget_from[snap.selector]
            if snap.contract is not None:
                if start is not None and snap.day <= start:
                    raise BatchError("ranked contract conflicts with listing date")
                budget.append(snap.selector)
                continue
            if (
                snap.receipt is None
                or snap.receipt.plugin != "futures"
                or snap.reason != "no eligible contracts"
                or snap.selector not in catalogs
                or start is None
                or snap.day > start
            ):
                raise BatchError("missing composite instrument resolution")
            catalog, cells = catalogs[snap.selector]
            try:
                (cell,) = cells
                rows, identities = admitted_catalog(catalog, cell, snap.cutoff)
                if not identities or not set(identities) <= set(snap.receipt.input_identities):
                    raise ValueError
                product = cell.symbol
                if (
                    cell.capability_id != FUTURE_CONTRACT_CATALOG
                    or cell.day != snap.previous_day
                    or not isinstance(product, str)
                    or parse_selector(snap.selector)[0] != product
                ):
                    raise ValueError
                for row in rows:
                    listing, maturity = row["listing_date"], row["maturity_date"]
                    clocks = row["field_known_at"]
                    known = row["known_at"]
                    if (
                        row["product"] != product
                        or not isinstance(row["symbol"], str)
                        or not row["symbol"]
                        or type(listing) is not date
                        or type(maturity) is not date
                        or listing < start
                        or maturity < listing
                        or not isinstance(known, datetime)
                        or known.utcoffset() is None
                        or known > snap.cutoff
                        or not isinstance(clocks, dict)
                        or any(
                            not isinstance(clocks.get(field), datetime)
                            or clocks[field].utcoffset() is None
                            or clocks[field] > snap.cutoff
                            for field in ("symbol", "product", "listing_date", "maturity_date")
                        )
                    ):
                        raise ValueError
                if snap.day == start:
                    budget.append(snap.selector)
            except (KeyError, TypeError, ValueError) as exc:
                raise BatchError("missing composite instrument resolution") from exc
        capture = PARITY_CAPTURE.get()
        if capture is not None:
            capture.append(
                {
                    "kind": "futures_selection",
                    "day": resolved[0].day,
                    "selection": {snap.selector: snap.contract for snap in resolved},
                }
            )
        self._bound_day = resolved[0].day
        self._tradable = tradable
        self._budget = tuple(budget)
        return next(s for s in resolved if s.contract is not None)

    def demands(self, start: date, end: date) -> list[Any]:
        return list(
            dict.fromkeys(cell for c in self.children.values() for cell in c.demands(start, end))
        )

    def incremental_clock_request(self) -> tuple[dict[Any, Any], set[str]] | None:
        if any(
            not callable(getattr(child, "incremental_clock_request", None))
            for child in self.children.values()
        ):
            return None
        grid: dict[Any, Any] = {}
        fields: set[str] = set()
        subscriptions = {}
        for key, c in self.children.items():
            requested, required = c.incremental_clock_request()
            by_day: dict[date, list[CoverageCell]] = {}
            if {cell.day for cell in requested} != {*self.warmup_dates, *self.sessions}:
                raise ValueError("incomplete futures clock days")
            for cell, stamps in requested.items():
                if (
                    cell.day is None
                    or any(not isinstance(t, datetime) or t.utcoffset() is None for t in stamps)
                    or cell.capability_id != self.clock
                    or not isinstance(cell.symbol, str)
                    or not cell.symbol
                    or (cell in grid and grid[cell] != stamps)
                ):
                    raise ValueError("futures clocks do not align")
                grid[cell] = stamps
                by_day.setdefault(cell.day, []).append(cell)
            # Only declared cells can trigger this child. Read their current times at publication.
            subscriptions[key] = requested, by_day
            fields.update(required)
        self._settled_clocks = None
        self._clock_grids = subscriptions
        return grid, fields

    def decide(self, as_of: datetime, view: Any) -> Any:
        raise ValueError("shared portfolios require composite targets")

    def decide_composite(self, as_of: datetime, view: Any) -> list[dict[str, Any]]:
        if view.verified_clock != self.clock:
            raise ValueError("shared portfolio requires verified clock")
        instant = _instant(as_of)
        if instant is None:
            raise ValueError("shared portfolio requires timezone-aware decision time")
        local = as_of.astimezone(ZoneInfo(self.timezone)).replace(tzinfo=None)
        sessions = getattr(self, "sessions", ())
        session_day = getattr(view, "session_day", None)
        if session_day is None and sessions:
            raise ValueError("shared portfolio requires a verified session day")
        day = local.date() if session_day is None else session_day
        if type(day) is not date or (sessions and day not in sessions):
            raise ValueError("shared portfolio requires a verified session day")
        if any(self._budget_from.values()) and self._bound_day != day:
            raise ValueError("missing current listing evidence")
        updates = {}
        evidence: dict[str, Any] = {}

        def merge_evidence(supplied: Any) -> None:
            for selector in evidence.keys() & supplied.keys():
                old, new = evidence[selector], supplied[selector]
                if (
                    not isinstance(old, dict)
                    or not isinstance(new, dict)
                    or any(
                        old.get(field) != new.get(field)
                        for field in ("selector", "product", "physical_symbol")
                    )
                ):
                    raise SelectorEvidenceError(
                        f"conflicting selection evidence for selector {selector}"
                    )
            evidence.update(supplied)

        def read_evidence(c: Any, subject: Any, snap: Any) -> Any:
            get_evidence = getattr(c, "selection_evidence", None)
            if not callable(get_evidence):
                raise ValueError("selector strategy requires selection evidence")  # noqa: TRY004
            original = deepcopy(snap)
            state = deepcopy(vars(c), {id(subject): subject, id(view): view})
            supplied = get_evidence(as_of, subject)
            if snap != original or vars(c) != state:
                vars(c).clear()
                vars(c).update(state)
                raise ValueError("selection evidence mutated the published snapshot or strategy")
            if not isinstance(supplied, dict):
                selector = (
                    snap.intents[0].asset
                    if snap is not None and snap.intents
                    else c.primary_instrument
                )
                raise SelectorEvidenceError(f"missing selection evidence for selector {selector}")
            missing_intents = (
                [item.asset for item in snap.intents if item.asset not in supplied]
                if snap is not None
                else []
            )
            if missing_intents:
                raise SelectorEvidenceError(
                    f"missing selection evidence for selector {missing_intents[0]}"
                )
            return supplied

        def publications() -> Any:
            if not callable(getattr(view, "rows", None)):
                for key, child in self.children.items():
                    fallback_subject = _Subject(view, child.products, frozenset(), day)
                    yield (
                        key,
                        child,
                        fallback_subject,
                        child.publish(as_of, fallback_subject, strategy_id=key),
                    )
                return
            try:
                clock_rows = view.rows(self.clock)
            except (KeyError, ValueError) as exc:
                raise ValueError("verified clock rows are missing") from exc
            # A verified daily close can drive its explicit post-settlement
            # decision. Both the row and this child's subscription must match.
            clocks = (self._settled_clocks or {}).get((day, as_of), {})
            visible = set()
            for row in clock_rows:
                if not isinstance(row, Mapping):
                    raise TypeError("invalid verified clock row")
                stamp = _instant(row.get("timestamp"))
                subject = row.get("subject") or row.get("symbol") or row.get("instrument")
                if stamp is None or not isinstance(subject, str) or not subject:
                    continue
                if _trading_day(row.get("day"), self.clock) == day and stamp == clocks.get(
                    subject, instant
                ):
                    visible.add(subject)
            for key, child in self.children.items():
                subscription = self._clock_grids.get(key)
                if subscription is not None:
                    requested, by_day = subscription
                    symbols = {
                        cell.symbol
                        for cell in by_day.get(day, ())
                        if clocks.get(cell.symbol or "", instant)
                        in {_instant(stamp) for stamp in requested.get(cell, ())}
                    }
                else:
                    demands = getattr(child, "demands", None)
                    if not callable(demands):
                        continue
                    symbols = {
                        cell.symbol
                        for cell in demands(day, day)
                        if cell.capability_id == self.clock and cell.day == day
                    }
                subjects = frozenset(symbol for symbol in symbols if isinstance(symbol, str))
                if not subjects.intersection(visible):
                    continue
                subject = _Subject(view, child.products, subjects, day)
                yield key, child, subject, child.publish(as_of, subject, strategy_id=key)

        entries = list(publications())
        if not entries:
            return []
        touched = {
            instrument
            for _, child, _, _ in entries
            for instrument in (
                child.primary_instrument,
                *getattr(child, "additional_instruments", ()),
            )
        }
        has_evidence = any(
            callable(getattr(child, "selection_evidence", None)) for child in self.children.values()
        )
        if (
            has_evidence
            and any(item[3] is None for item in entries)
            and any(item[3] is not None for item in entries)
        ):
            raise ValueError("selector strategies require synchronized updates")
        for key, c, subject, snap in entries:
            instruments = (c.primary_instrument, *getattr(c, "additional_instruments", ()))
            if snap is None:
                if has_evidence and self.held_selectors.intersection(instruments):
                    merge_evidence(read_evidence(c, subject, snap))
                continue
            if (
                snap.source != key
                or snap.as_of != as_of
                or any(i.asset not in instruments for i in snap.intents)
            ):
                raise ValueError("invalid strategy snapshot")
            # Keep each index stream warm before its first executable contract.
            if c.primary_instrument not in self._tradable:
                continue
            if has_evidence:
                merge_evidence(read_evidence(c, subject, snap))
            updates[key] = snap
        if has_evidence and self._day == day:
            for selector, prior in self.selector_evidence.items():
                if selector not in touched and selector not in evidence:
                    evidence[selector] = deepcopy(prior)
        if not updates:
            if has_evidence:
                missing = (self.held_selectors & touched) - evidence.keys()
                if missing:
                    raise SelectorEvidenceError(
                        f"missing selection evidence for selector {min(missing)}"
                    )
            self.selector_evidence = evidence
            return []
        current = (self.latest if getattr(self, "_day", None) == day else {}) | updates
        result = self.portfolio.compose(current, as_of=as_of, universe=self._budget)
        targets = {item.asset: item for item in result.targets}
        if (
            len(targets) != len(result.targets)
            or not targets.keys() <= set(self._tradable)
            or result.as_of != as_of
            or any(target.weight != 0 and not target.contributions for target in result.targets)
            or any(
                tuple(
                    (item.source, item.rank, item.direction, item.strength)
                    for item in target.contributions
                )
                != tuple(
                    (source, intent.rank, intent.direction, intent.strength)
                    for source in sorted(current)
                    for intent in current[source].intents
                    if intent.asset == target.asset
                )
                for target in result.targets
            )
        ):
            raise ValueError("invalid portfolio output")
        rows = []
        records = []
        if has_evidence:
            missing = ((set(targets) | self.held_selectors) & touched) - evidence.keys()
            if missing:
                raise SelectorEvidenceError(
                    f"missing selection evidence for selector {min(missing)}"
                )
        index = self._index if getattr(self, "_day", None) == day else 0
        for product, selector in zip(self.products, self.universe, strict=True):
            if selector not in touched:
                continue
            if selector not in self._tradable:
                continue
            if has_evidence and selector not in targets and selector not in self.held_selectors:
                continue
            target = targets.get(selector)
            sources = [
                k
                for k, c in self.children.items()
                if selector in (c.primary_instrument, *getattr(c, "additional_instruments", ()))
            ]
            weight = target.weight if target else 0.0
            records.append(
                {
                    "decision_id": f"{day}#{index}",
                    "trading_date": day,
                    "timestamp": local,
                    "symbol": product,
                    "weight": weight,
                    "inputs": {
                        "selector": selector,
                        "rank": target.rank if target else None,
                        "sources": sources,
                        "contributions": [vars(i) for i in target.contributions] if target else [],
                    },
                }
            )
            index += 1
            rows.append(
                {
                    "signal": ",".join(sources),
                    "as_of": as_of,
                    "selector": selector,
                    "weight": weight,
                }
            )
        self.latest = current
        self.selector_evidence = evidence
        self.decisions.extend(records)
        self._day = day
        self._index = index
        return rows


def bind_futures(
    config: BatchConfig, modules: list[ModuleType], registrations: dict[str, Any]
) -> tuple[BatchConfig, dict[str, Any]]:
    if config.decision_path or not any("." in p.klass for p in config.portfolios):
        return config, {}
    portfolios = decision_registries(modules)["PORTFOLIOS"]
    hosts: dict[str, Any] = {}
    entries = []
    for p in config.portfolios:
        group = [s for s in config.strategies if s.portfolio == p.id]
        factory = registered_factory(portfolios, p.klass)
        if not group or factory is None or len({s.account for s in group}) != 1:
            raise ConfigError("expected one registered portfolio per physical account")
        children = {}
        for s in group:
            if s.signals or s.instruments or s.schedule or s.subscriptions or s.auxiliary_signals:
                raise ConfigError(
                    "synchronous futures use the strategy clock and primary instrument"
                )
            strategy = registered_factory(registrations, s.klass)
            if strategy is None:
                raise ConfigError("unregistered strategy class")
            strategy = strategy(**s.params)
            bind_universe_symbols(strategy, config)
            children[s.id] = strategy
        hosts[p.id] = FuturesHost(
            children,
            factory(**p.params),
            allow_duplicate_products=isinstance(config.universe, UniverseSymbolsConfig)
            and config.universe.allow_duplicate_products,
        )
        entries.append(
            group[0].model_copy(
                update={
                    "id": p.id,
                    "klass": __name__ + ".FuturesHost",
                    "prepare_coverage": list(
                        dict.fromkeys(name for s in group for name in s.prepare_coverage)
                    ),
                    "params": {"sources": [s.model_dump(mode="json") for s in group]},
                }
            )
        )
    return config.model_copy(update={"strategies": entries}), hosts
