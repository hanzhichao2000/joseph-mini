"""Synchronous futures strategies share a registered portfolio and one physical account."""

from __future__ import annotations

from datetime import date, datetime
from types import ModuleType
from typing import Any
from zoneinfo import ZoneInfo

from joseph_mini.batch_config import BatchConfig, ConfigError
from joseph_mini.decision_host import decision_registries, registered_factory


class _Subject:
    def __init__(self, view: Any, product: str):
        self.view = view
        self.product = product
        self.verified_clock = view.verified_clock

    def rows(self, clock: str) -> tuple[Any, ...]:
        return tuple(r for r in self.view.rows(clock) if r["subject"] == self.product)

    def rows_after(self, clock: str, after: datetime) -> tuple[Any, ...]:
        return tuple(r for r in self.view.rows_after(clock, after) if r["subject"] == self.product)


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
        for child in children.values():
            if (
                len(child.products) != 1
                or bool(getattr(child, "additional_instruments", ()))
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
        self.products = tuple(dict.fromkeys(c.products[0] for c in children.values()))
        self.universe = tuple(dict.fromkeys(c.primary_instrument for c in children.values()))
        if len(self.products) != len(self.universe) or len(
            {(c.primary_instrument, c.products[0]) for c in children.values()}
        ) != len(self.products):
            raise ConfigError("ambiguous futures product mapping")
        self.primary_instrument = self.universe[0]
        self.additional_instruments = self.universe[1:]
        self.decisions: list[dict[str, Any]] = []
        self.latest: dict[str, Any] = {}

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
        for c in self.children.values():
            c.plan(sessions, warmup_sessions)

    def demands(self, start: date, end: date) -> list[Any]:
        return list(
            dict.fromkeys(cell for c in self.children.values() for cell in c.demands(start, end))
        )

    def incremental_clock_request(self) -> tuple[dict[Any, Any], set[str]]:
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
        updates = {}
        for key, c in self.children.items():
            snap = c.publish(as_of, _Subject(view, c.products[0]), strategy_id=key)
            if snap is None:
                continue
            if (
                snap.source != key
                or snap.as_of != as_of
                or any(i.asset != c.primary_instrument for i in snap.intents)
            ):
                raise ValueError("invalid strategy snapshot")
            updates[key] = snap
        if not updates:
            return []
        current = self.latest | updates
        result = self.portfolio.compose(current, as_of=as_of, universe=self.universe)
        targets = {item.asset: item for item in result.targets}
        if (
            len(targets) != len(result.targets)
            or not targets.keys() <= set(self.universe)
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
        self.latest = current
        rows = []
        local = as_of.astimezone(ZoneInfo(self.timezone)).replace(tzinfo=None)
        day = local.date()
        if getattr(self, "_day", None) != day:
            self._day = day
            self._index = 0
        for product, selector in zip(self.products, self.universe, strict=True):
            target = targets.get(selector)
            sources = [k for k, c in self.children.items() if c.primary_instrument == selector]
            weight = target.weight if target else 0.0
            self.decisions.append(
                {
                    "decision_id": f"{day}#{self._index}",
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
            self._index += 1
            rows.append(
                {
                    "signal": ",".join(sources),
                    "as_of": as_of,
                    "selector": selector,
                    "weight": weight,
                }
            )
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
