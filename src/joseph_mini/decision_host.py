"""Schedule configured Factor, Signal, Strategy and Portfolio roles once per declared clock.

The host moves admitted observations between role methods and orders the targets they
produce. Ranking, weighting, direction and gross exposure belong to the registered roles.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from importlib import import_module
from inspect import Parameter, signature
from math import isfinite
from types import ModuleType
from typing import Any
from zoneinfo import ZoneInfo

from joseph_dal import CoverageCell

from joseph_mini.as_of import AsOfView
from joseph_mini.batch_config import BatchConfig, ConfigError, StrategyConfig
from joseph_mini.batch_signals import register

_LOG = logging.getLogger(__name__)

ROLES = ("FACTORS", "SIGNAL_GENERATORS", "STRATEGIES", "PORTFOLIOS")
METHODS = {
    "FACTORS": "compute",
    "SIGNAL_GENERATORS": "generate",
    "STRATEGIES": "publish",
    "PORTFOLIOS": "compose",
}
BUILTIN_ROLES = "joseph_alpha.components"


def decision_registries(modules: Sequence[ModuleType]) -> dict[str, dict[str, Any]]:
    """Merge the built-in roles and every plugin's roles by role and class name."""
    registries: dict[str, dict[str, Any]] = {kind: {} for kind in ROLES}
    for name, module in (
        (BUILTIN_ROLES, import_module(BUILTIN_ROLES)),
        *((module.__name__, module) for module in modules),
    ):
        register(registries, name, module)
    return registries


def _factory(registries: Mapping[str, Mapping[str, Any]], kind: str, name: str) -> Any:
    """Resolve a registry name or the registered factory's actual public module path."""
    if "." not in name:
        return registries[kind].get(name)
    module, _, member = name.rpartition(".")
    factory = registries[kind].get(member)
    if factory is None or getattr(factory, "__module__", None) != module:
        return None
    if getattr(factory, "__name__", None) != member:
        return None
    return factory


def _create(
    registries: Mapping[str, Mapping[str, Any]], kind: str, spec: Any, params: dict[str, Any]
) -> Any:
    factory = _factory(registries, kind, spec.klass)
    if not callable(factory):
        raise ConfigError(f"no registered {kind} class {spec.klass!r} for {spec.id!r}")
    try:
        instance = factory(**params)
    except (TypeError, ValueError):
        raise ConfigError(f"invalid {kind} parameters for {spec.id!r}") from None
    if not callable(getattr(instance, METHODS[kind], None)):
        raise ConfigError(f"{kind} class {spec.klass!r} for {spec.id!r} lacks {METHODS[kind]}")
    return instance


def _bound_params(factory: Any, params: dict[str, Any], **owned: Any) -> dict[str, Any]:
    """Hand host-owned bindings to constructors that accept them; explicit values must agree."""
    try:
        accepted: Mapping[str, Parameter] = signature(factory).parameters
    except (TypeError, ValueError):
        accepted = {}
    keywords = any(item.kind is Parameter.VAR_KEYWORD for item in accepted.values())
    bound = dict(params)
    for key, value in owned.items():
        if key not in accepted and not keywords:
            continue
        if key in bound and bound[key] != value:
            raise ConfigError(f"strategy parameter {key!r} must equal its declared value")
        bound[key] = value
    return bound


def _declared_roles(
    config: BatchConfig, registries: Mapping[str, Mapping[str, Any]]
) -> tuple[dict[str, tuple[Any, int]], dict[str, Any], dict[str, Any]]:
    """Construct every declared role once so an unbound class or parameter fails before data."""
    factor_specs = {factor.id: factor for factor in config.factors}
    factors: dict[str, tuple[Any, int]] = {}
    for factor in config.factors:
        instance = _create(registries, "FACTORS", factor, dict(factor.params))
        lookback = getattr(instance, "lookback", None)
        if type(lookback) is not int or lookback < 1:
            raise ConfigError(f"factor {factor.id!r} does not declare a positive integer lookback")
        factors[factor.id] = (instance, lookback)
    generators = {
        spec.id: _create(registries, "SIGNAL_GENERATORS", spec, dict(spec.params))
        for spec in config.signal_generators
    }
    portfolios: dict[str, Any] = {}
    for spec in config.portfolios:
        instance = _create(registries, "PORTFOLIOS", spec, dict(spec.params))
        risk = getattr(instance, "factor", None)
        if risk is not None and (not isinstance(risk, str) or risk not in factor_specs):
            raise ConfigError(f"portfolio {spec.id!r} names an undeclared risk factor")
        portfolios[spec.id] = instance
    return factors, generators, portfolios


def build_decision_hosts(
    config: BatchConfig, registries: Mapping[str, Mapping[str, Any]]
) -> dict[str, ComposedDecision]:
    """Bind every strategy to its own host and its own role instances.

    Each account runs its roles alone, so a stateful registered role can never carry
    one account's calls into another.
    """
    return {entry.id: build_decision_host(config, entry, registries) for entry in config.strategies}


def build_decision_host(
    config: BatchConfig, entry: StrategyConfig, registries: Mapping[str, Mapping[str, Any]]
) -> ComposedDecision:
    """Construct the declared roles and bind one strategy, for callers outside a batch."""
    factors, generators, portfolios = _declared_roles(config, registries)
    return _bind(config, entry, registries, factors, generators, portfolios)


def _bind(
    config: BatchConfig,
    entry: StrategyConfig,
    registries: Mapping[str, Mapping[str, Any]],
    factors: dict[str, tuple[Any, int]],
    generators: dict[str, Any],
    portfolios: dict[str, Any],
) -> ComposedDecision:
    factor_specs = {factor.id: factor for factor in config.factors}
    signal_spec = next(
        (
            signal
            for signal in config.signal_generators
            if entry.signals and signal.id == entry.signals[0]
        ),
        None,
    )
    source = signal_spec.factors[0] if signal_spec is not None else None
    portfolio = portfolios[entry.portfolio]
    risk = getattr(portfolio, "factor", None)
    clock = entry.clock_subscription()
    interval = clock.every_sessions
    assert interval is not None
    once = clock.once_when_ready
    assert once is not None
    strategy = _create(
        registries,
        "STRATEGIES",
        entry,
        _bound_params(
            _factory(registries, "STRATEGIES", entry.klass),
            dict(entry.params),
            factor=source,
            rebalance_interval=interval,
        ),
    )
    if signal_spec is None and getattr(type(strategy), "accepts_no_signal", False) is not True:
        raise ConfigError("strategy requires a signal unless it declares accepts_no_signal = True")
    declared = config.universe
    assert isinstance(declared, list)
    account = next(item for item in config.accounts if item.id == entry.accounts[0])
    if account.lot_size is None:
        raise ConfigError("a composed strategy requires an account lot_size")
    universe = tuple(
        dict.fromkeys(
            instrument
            for other in config.strategies
            if other.portfolio == entry.portfolio
            for instrument in other.instruments
        )
    )
    if risk is not None and not set(universe) <= set(factor_specs[risk].instruments):
        raise ConfigError("the portfolio risk factor does not cover the mounted instruments")
    return ComposedDecision(
        entry,
        strategy=strategy,
        generator=generators[signal_spec.id] if signal_spec is not None else None,
        portfolio=portfolio,
        factors={key: factors[key] for key in (source, risk) if key is not None},
        columns={
            key: tuple(factor_specs[key].instruments) for key in (source, risk) if key is not None
        },
        inputs={
            key: (factor_specs[key].inputs or ["adj_close"])[0]
            for key in (source, risk)
            if key is not None
        },
        signal_source=source,
        risk=risk,
        instruments=tuple(entry.instruments),
        universe=universe,
        demanded=tuple(item.symbol for item in declared),
        interval=interval,
        once_when_ready=once,
        timezone=config.timezone or "UTC",
        lot_size=account.lot_size,
    )


class ComposedDecision:
    """Weight strategy whose every review is one Factor, Signal, Strategy and Portfolio pass."""

    target_kind = "weights"
    clock = "daily_bars"
    decision_timing = "next_close"
    planning = "calendar"
    session_admission = False

    def __init__(
        self,
        entry: StrategyConfig,
        *,
        strategy: Any,
        generator: Any,
        portfolio: Any,
        factors: dict[str, tuple[Any, int]],
        columns: dict[str, tuple[str, ...]],
        inputs: dict[str, str],
        signal_source: str | None,
        risk: str | None,
        instruments: tuple[str, ...],
        universe: tuple[str, ...],
        demanded: tuple[str, ...],
        interval: int,
        once_when_ready: bool,
        timezone: str,
        lot_size: int,
    ) -> None:
        self.strategy_id = entry.id
        self.primary_instrument = instruments[0]
        self.timezone = timezone
        self.lot_size = lot_size
        self.lookback_sessions = max((lookback for _, lookback in factors.values()), default=0)
        # The first decision forms at the last warm-up session and needs that close plus
        # lookback preceding ones, so warm-up reaches one session further back.
        self.warmup_sessions = self.lookback_sessions + 1 if factors else 0
        # Dated listing dates and suspended cells bound by the executor. They filter the
        # raw demand grid only: no role, snapshot or trace ever sees them.
        self._listings: dict[str, date] = {}
        self._suspended: frozenset[tuple[date, str]] = frozenset()
        self.review_days: tuple[date, ...] = ()
        self._strategy = strategy
        self._generator = generator
        self._portfolio = portfolio
        self._factors = factors
        self._columns = columns
        fields = set(inputs.values())
        if len(fields) > 1:
            raise ValueError("mixed factor input fields are unsupported")
        self._price_field = next(iter(fields), "adj_close")
        self._signal_source = signal_source
        self._risk = risk
        self._instruments = instruments
        self._universe = universe
        self._demanded = demanded
        self._interval = interval
        self._once = once_when_ready
        self._sessions: tuple[date, ...] = ()
        self._warmup: tuple[date, ...] = ()
        self._calendar: tuple[date, ...] = ()
        self._fired = False
        self._snapshots: dict[str, Any] = {}
        self._held: dict[str, float] = {}
        self.trace: list[dict[str, Any]] = []
        self.missing_reviews: list[dict[str, Any]] = []

    def plan(self, sessions: Sequence[date], warmup: Sequence[date]) -> None:
        self._sessions = tuple(sessions)
        self._warmup = tuple(warmup)
        self._calendar = (*self._warmup, *self._sessions)
        # The clock starts at the last warm-up session, whose decision is the first one
        # executed. The final session has no next execution boundary: it values and
        # settles only, so it never starts a decision.
        anchor = len(self._warmup) - 1 if self._warmup else 0
        self.review_days = tuple(
            self._calendar[index]
            for index in range(anchor, len(self._calendar) - 1, self._interval)
        )

    def bind_daily_eligibility(
        self, listings: Mapping[str, date], suspended: frozenset[tuple[date, str]]
    ) -> None:
        """Take the executor's validated listing dates and suspended cells.

        The executor calls this before planning. The terms only remove cells from the
        raw demand grid; the full dated event map stays with the executor.
        """
        if not isinstance(listings, Mapping) or any(
            not isinstance(symbol, str) or type(listed) is not date
            for symbol, listed in listings.items()
        ):
            raise ValueError("daily listings require symbol keys and date values")
        if not isinstance(suspended, (frozenset, set)) or any(
            not isinstance(cell, tuple)
            or len(cell) != 2
            or type(cell[0]) is not date
            or not isinstance(cell[1], str)
            for cell in suspended
        ):
            raise ValueError("suspended cells must be (date, symbol) tuples")
        self._listings = dict(listings)
        self._suspended = frozenset(suspended)

    def needs_review(self, day: date) -> bool:
        """True on a review close that has a next execution boundary."""
        return day in self.review_days

    def demands(self, start: date, end: date) -> set[CoverageCell]:
        """The raw grid: the whole declared pool on every calendar session, less
        pre-listing and suspended cells. Every instance, single-instrument benchmarks
        included, demands the full configured pool."""
        return {
            CoverageCell(self.clock, day, symbol)
            for day in self._calendar
            for symbol in self._demanded
            if day >= self._listings.get(symbol, date.min) and (day, symbol) not in self._suspended
        }

    def _factor_values(
        self,
        series: Mapping[str, list[tuple[date, float]]],
        unavailable: set[tuple[date, str]],
        day: date,
    ) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, str]]]:
        values: dict[str, dict[str, float]] = {}
        missing: dict[str, dict[str, str]] = {}
        for factor_id, (instance, lookback) in self._factors.items():
            columns: dict[str, float] = {}
            gaps: dict[str, str] = {}
            sessions = [session for session in self._calendar if session <= day][-(lookback + 1) :]
            for asset in self._columns[factor_id]:
                window = series.get(asset, [])[-(lookback + 1) :]
                if len(window) != lookback + 1 or [day for day, _ in window] != sessions:
                    observed = {observed for observed, _ in window}
                    listed = self._listings.get(asset)
                    # Only a known listing date can explain a missing prefix as warm-up.
                    # A suspended or absent required observation is not an exit or a score.
                    missing_required = any(
                        (session, asset) in unavailable
                        or (session not in observed and (listed is None or session >= listed))
                        for session in sessions
                    )
                    gaps[asset] = (
                        "adjusted close unavailable"
                        if missing_required
                        else "insufficient visible window"
                    )
                    continue
                try:
                    value = instance.compute([close for _, close in window])
                except (TypeError, ValueError):
                    gaps[asset] = "factor rejected the visible window"
                    continue
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not isfinite(value)
                ):
                    gaps[asset] = "factor returned no finite value"
                    continue
                columns[asset] = value
            values[factor_id] = columns
            missing[factor_id] = gaps
        return values, missing

    def decide(self, as_of: datetime, view: AsOfView) -> list[tuple[str, float]] | None:
        """Run every role once at this review close; None publishes no plan.

        The executor calls this on a review day at its close and executes the result
        at the next session, so the boundary is the local date of `as_of`. Factor
        windows read adjusted closes only: a row without one leaves its cell missing
        instead of falling back to the raw close, which is for execution only. None
        keeps the previous plan (an unfired or already fired once-when-ready clock);
        an empty list is an explicit selection that retires every holding.
        """
        boundary = as_of.astimezone(ZoneInfo(self.timezone)).date()
        # After a once-when-ready clock fired, later review closes run no role, publish
        # nothing and append no trace; the executor reads the trace only for a review
        # that appended one and checks its boundary.
        if boundary not in self.review_days or self._fired:
            return None
        series: dict[str, list[tuple[date, float]]] = {}
        unavailable: set[tuple[date, str]] = set()
        for row in view.rows(self.clock):
            day = date.fromisoformat(str(row["day"])[:10])
            if day > boundary:
                continue
            symbol = str(row["symbol"])
            adjusted = row.get(self._price_field)
            if (
                isinstance(adjusted, bool)
                or not isinstance(adjusted, (int, float))
                or not isfinite(adjusted)
            ):
                unavailable.add((day, symbol))
                continue
            series.setdefault(symbol, []).append((day, adjusted))
        for closes in series.values():
            closes.sort()
        values, missing = self._factor_values(series, unavailable, boundary)
        eligible = tuple(
            asset for asset in self._instruments if boundary >= self._listings.get(asset, date.min)
        )
        if self._signal_source is not None:
            gaps = missing[self._signal_source]
            if any(
                gaps.get(asset) not in (None, "insufficient visible window") for asset in eligible
            ) or (eligible and all(asset in gaps for asset in eligible)):
                self.missing_reviews.append({"as_of": as_of, "missing": dict(gaps)})
                return None
            signal = self._generator.generate(
                values[self._signal_source], as_of=as_of, source=self._signal_source
            )
            if signal.source != self._signal_source:
                raise ValueError("signal source does not match its declared factor")
            if signal.as_of != as_of:
                raise ValueError("signal as_of does not match the review time")
            snapshot = self._strategy.publish(
                signal, universe=eligible, strategy_id=self.strategy_id, granularity="asset"
            )
        else:
            signal = None
            snapshot = self._strategy.publish(
                None,
                as_of=as_of,
                universe=eligible,
                strategy_id=self.strategy_id,
                granularity="asset",
            )
        if any(intent.asset not in eligible for intent in snapshot.intents):
            raise ValueError("strategy selected an instrument outside the eligible scope")
        if snapshot.source != self.strategy_id:
            raise ValueError("a strategy published a snapshot under another source")
        retained = self._snapshots.get(snapshot.source)
        content = lambda item: (item.asset, item.rank, item.direction, item.strength)
        if retained is not None and snapshot.as_of < retained.as_of:
            raise ValueError("a strategy published a snapshot older than the retained one")
        if (
            retained is not None
            and snapshot.as_of == retained.as_of
            and tuple(map(content, snapshot.intents)) != tuple(map(content, retained.intents))
        ):
            raise ValueError("a strategy published a different snapshot at the same instant")
        if snapshot.as_of != as_of:
            raise ValueError("snapshot as_of does not match the review time")
        snapshots = {**self._snapshots, snapshot.source: snapshot}
        risk = None if self._risk is None else values[self._risk]
        if risk is not None:
            selected = {
                intent.asset
                for current in snapshots.values()
                for intent in current.intents
                if intent.asset in self._universe
            }
            if any(
                isinstance(risk.get(asset), bool)
                or not isinstance(risk.get(asset), (int, float))
                or not isfinite(risk[asset])
                for asset in selected
            ):
                raise ValueError("the risk factor has no visible value for a selected instrument")
        decision = self._portfolio.compose(
            snapshots, as_of=as_of, universe=self._universe, risk=risk
        )
        ranked = [(target.asset, float(target.weight)) for target in decision.targets]
        if [target.rank for target in decision.targets] != list(range(1, len(ranked) + 1)) or len(
            {asset for asset, _ in ranked}
        ) != len(ranked):
            raise ValueError("the portfolio must rank unique targets from one")
        self._snapshots = snapshots
        # A once-when-ready clock fires on the first review whose snapshot selects
        # anything; an empty snapshot keeps the trigger and publishes no plan.
        fired = self._once and bool(snapshot.intents)
        self._fired = self._fired or fired
        current = dict(ranked)
        if self._once and not fired:
            targets = None
        else:
            targets = [(asset, 0.0) for asset in self._held if asset not in current] + ranked
            self._held = current
        self.trace.append(
            {
                "review": len(self.trace),
                "boundary": boundary,
                "as_of": as_of,
                "factors": {
                    factor_id: {"values": values[factor_id], "missing": missing[factor_id]}
                    for factor_id in self._factors
                },
                "signal": None
                if signal is None
                else {
                    "source": signal.source,
                    "unit": signal.unit,
                    "values": dict(signal.values),
                },
                "snapshots": {
                    source: [
                        (intent.asset, intent.rank, intent.direction, intent.strength)
                        for intent in current.intents
                    ]
                    for source, current in self._snapshots.items()
                },
                "portfolio": {
                    "as_of": decision.as_of,
                    "gross": decision.gross,
                    "targets": [
                        (target.rank, target.asset, target.weight) for target in decision.targets
                    ],
                },
                "targets": targets,
            }
        )
        _LOG.info(
            "Composed review %d of %s at %s produced %s",
            len(self.trace),
            self.strategy_id,
            as_of.isoformat(),
            "no plan" if targets is None else f"{len(targets)} targets",
        )
        return targets
