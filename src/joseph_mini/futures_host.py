"""Synchronous futures strategies share a registered portfolio and one physical account."""

from __future__ import annotations

import re
from datetime import date, datetime
from types import ModuleType
from typing import Any
from zoneinfo import ZoneInfo

from joseph_mini.batch_config import BatchConfig, ConfigError
from joseph_mini.decision_host import decision_registries, registered_factory


class _Subject:
    def __init__(self, view: Any, products: tuple[str, ...]):
        self.view = view
        self.products = frozenset(products)
        self.verified_clock = view.verified_clock

    def rows(self, clock: str) -> tuple[Any, ...]:
        return tuple(
            r
            for r in self.view.rows(clock)
            if r["subject"] in self.products
            or (clock == "research-decision-clock" and r["subject"] is None)
        )

    def rows_after(self, clock: str, after: datetime) -> tuple[Any, ...]:
        return tuple(
            r
            for r in self.view.rows_after(clock, after)
            if r["subject"] in self.products
            or (clock == "research-decision-clock" and r["subject"] is None)
        )


class FuturesHost:
    target_kind = "weights"
    planning = "calendar"
    session_admission = False

    def __init__(self, children: dict[str, Any], portfolio: Any):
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
                or (len(child.products) != 1 and child.clock != "research-decision-clock")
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
                    "shared futures strategies require one synchronous clock and one product each"
                )
            for product, instrument in zip(child.products, instruments, strict=True):
                if product in pairs and pairs[product] != instrument:
                    raise ConfigError("ambiguous futures product mapping")
                pairs[product] = instrument
        self.products = tuple(pairs)
        self.universe = tuple(pairs.values())
        if len(set(self.universe)) != len(self.universe):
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
        self.research_evidence: dict[str, Any] = {}
        self.research_held_selectors: set[str] = set()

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
        self.research_evidence.clear()
        self.research_held_selectors.clear()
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
                    cell.capability_id != "contract-catalog"
                    or cell.day != snap.previous_day
                    or not isinstance(product, str)
                    or re.fullmatch(re.escape(product) + r"[%@$*][1-9][0-9]*", snap.selector)
                    is None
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
        self._bound_day = resolved[0].day
        self._tradable = tradable
        self._budget = tuple(budget)
        return next(s for s in resolved if s.contract is not None)

    def demands(self, start: date, end: date) -> list[Any]:
        return list(
            dict.fromkeys(cell for c in self.children.values() for cell in c.demands(start, end))
        )

    def incremental_clock_request(self) -> tuple[dict[Any, Any], set[str]] | None:
        if self.clock == "research-decision-clock":
            return None
        grid: dict[Any, Any] = {}
        fields: set[str] = set()
        dates: dict[date, Any] = {}
        for c in self.children.values():
            requested, required = c.incremental_clock_request()
            if {cell.day for cell in requested} != {*self.warmup_dates, *self.sessions}:
                raise ValueError("incomplete futures clock days")
            for cell, stamps in requested.items():
                if (
                    cell.day is None
                    or any(t.astimezone(ZoneInfo(self.timezone)).date() != cell.day for t in stamps)
                    or cell.symbol != c.products[0]
                    or dates.setdefault(cell.day, stamps) != stamps
                ):
                    raise ValueError("futures clocks do not align")
                grid[cell] = stamps
            fields.update(required)
        return grid, fields

    def decide(self, as_of: datetime, view: Any) -> Any:
        raise ValueError("shared portfolios require composite targets")

    def decide_composite(self, as_of: datetime, view: Any) -> list[dict[str, Any]]:
        if view.verified_clock != self.clock:
            raise ValueError("shared portfolio requires verified clock")
        local = as_of.astimezone(ZoneInfo(self.timezone)).replace(tzinfo=None)
        day = local.date()
        if any(self._budget_from.values()) and self._bound_day != day:
            raise ValueError("missing current listing evidence")
        updates = {}
        evidence: dict[str, Any] = {}

        def publications() -> Any:
            for key, child in self.children.items():
                subject = _Subject(view, child.products)
                yield key, child, subject, child.publish(as_of, subject, strategy_id=key)

        published = publications()
        if self.clock == "research-decision-clock":
            entries = list(published)
            if any(item[3] is None for item in entries) and any(
                item[3] is not None for item in entries
            ):
                raise ValueError("research strategies require synchronized updates")
            published = iter(entries)
        for key, c, subject, snap in published:
            if snap is None:
                continue
            if (
                snap.source != key
                or snap.as_of != as_of
                or any(
                    i.asset not in (c.primary_instrument, *getattr(c, "additional_instruments", ()))
                    for i in snap.intents
                )
            ):
                raise ValueError("invalid strategy snapshot")
            # Keep each index stream warm before its first executable contract.
            if c.primary_instrument not in self._tradable:
                continue
            if self.clock == "research-decision-clock":
                get_evidence = getattr(c, "selection_evidence", None)
                if not callable(get_evidence):
                    raise ValueError("research strategy requires selection evidence")
                supplied = get_evidence(as_of, subject)
                if not isinstance(supplied, dict) or any(
                    item.asset not in supplied for item in snap.intents
                ):
                    raise ValueError("research strategy omitted selection evidence")
                if evidence.keys() & supplied.keys():
                    raise ValueError("conflicting research selection evidence")
                evidence.update(supplied)
            updates[key] = snap
        if not updates:
            return []
        current = self.latest | updates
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
        execution_day = None
        if self.clock == "research-decision-clock":
            clocks = [row for row in view.rows(self.clock) if row["day"] == day.isoformat()]
            if len(clocks) != 1 or clocks[0].get("is_decision_day") is not True:
                raise ValueError("research update requires an admitted decision session")
            try:
                execution_day = date.fromisoformat(clocks[0]["next_trading_day"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("research update requires the next trading session") from exc
            if execution_day <= day:
                raise ValueError("research execution session must follow the decision")
            if not self.research_held_selectors <= set(self._tradable):
                raise ValueError("held research product is not tradable")
            if not (set(targets) | self.research_held_selectors) <= evidence.keys():
                raise ValueError("missing research evidence for a target or held product")
        index = self._index if getattr(self, "_day", None) == day else 0
        for product, selector in zip(self.products, self.universe, strict=True):
            if selector not in self._tradable:
                continue
            if (
                self.clock == "research-decision-clock"
                and selector not in targets
                and selector not in self.research_held_selectors
            ):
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
                    **({"execution_date": execution_day} if execution_day is not None else {}),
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
        self.research_evidence = evidence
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
            children[s.id] = strategy(**s.params)
        hosts[p.id] = FuturesHost(children, factory(**p.params))
        entries.append(
            group[0].model_copy(
                update={
                    "id": p.id,
                    "klass": __name__ + ".FuturesHost",
                    "params": {"sources": [s.model_dump(mode="json") for s in group]},
                }
            )
        )
    return config.model_copy(update={"strategies": entries}), hosts
