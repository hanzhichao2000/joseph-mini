"""Schedule configured Factor, Signal, Strategy and Portfolio roles once per declared clock.

The host moves admitted observations between role methods and orders the targets they
produce. Ranking, weighting, direction and gross exposure belong to the registered roles.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from datetime import date, datetime
from importlib import import_module
from inspect import Parameter, signature
from itertools import pairwise
from math import fsum, isfinite
from types import ModuleType
from typing import Any
from zoneinfo import ZoneInfo

from joseph_dal import CoverageCell

from joseph_mini.as_of import AsOfView
from joseph_mini.batch_config import BatchConfig, ConfigError, StrategyConfig
from joseph_mini.batch_signals import register
from joseph_mini.capabilities import SPOT_BAR

_LOG = logging.getLogger(__name__)

# Opt-in, context-local capture for experimental parity diagnostics.
PARITY_CAPTURE: ContextVar[list[dict[str, Any]] | None] = ContextVar("parity_capture", default=None)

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


def registered_factory(registry: Mapping[str, Any], name: str) -> Any:
    """Resolve a registry name or the registered factory's actual public module path."""
    if "." not in name:
        return registry.get(name)
    module, _, member = name.rpartition(".")
    factory = registry.get(member)
    if factory is None or getattr(factory, "__module__", None) != module:
        return None
    if getattr(factory, "__name__", None) != member:
        return None
    return factory


def _create(
    registries: Mapping[str, Mapping[str, Any]], kind: str, spec: Any, params: dict[str, Any]
) -> Any:
    factory = registered_factory(registries[kind], spec.klass)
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


def _bound_gross(spec: Any, instance: Any) -> float:
    """The budget the host enforces: the declared parameter, else the constructed default.

    The value is read once before any review and must be a positive finite number, so
    a portfolio that cannot be bound fails before any data and a plugin's later
    attribute is no authority.
    """
    value = spec.params["gross"] if "gross" in spec.params else getattr(instance, "gross", None)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value <= 0
    ):
        raise ConfigError(f"portfolio {spec.id!r} must declare a positive finite gross")
    return float(value)


def _declared_roles(
    config: BatchConfig, registries: Mapping[str, Mapping[str, Any]]
) -> tuple[dict[str, tuple[Any, int]], dict[str, Any], dict[str, Any], dict[str, float]]:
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
    gross: dict[str, float] = {}
    for spec in config.portfolios:
        instance = _create(registries, "PORTFOLIOS", spec, dict(spec.params))
        risk = getattr(instance, "factor", None)
        if risk is not None and (not isinstance(risk, str) or risk not in factor_specs):
            raise ConfigError(f"portfolio {spec.id!r} names an undeclared risk factor")
        gross[spec.id] = _bound_gross(spec, instance)
        portfolios[spec.id] = instance
    return factors, generators, portfolios, gross


# A 31-day month holds at most 23 five-day-week sessions. The product only sizes the
# calendar admission before the admitted sessions are known; planning is exact.
_MAX_SESSIONS_PER_MONTH = 23


def complete_month_ends(calendar: Sequence[date]) -> tuple[date, ...]:
    """Sessions that the next session, in a later month, confirms as their month's last.

    The final session of a calendar never closes a month, so a truncated calendar or
    replay window cannot turn an ordinary session into a month-end.
    """
    return tuple(
        day
        for day, following in pairwise(calendar)
        if (following.year, following.month) != (day.year, day.month)
    )


def _bound_auxiliary(strategy: Any, entry: StrategyConfig) -> tuple[str, ...]:
    """Bind the read-only columns the class declares to the declared auxiliary signals."""
    reads = getattr(strategy, "auxiliary_instruments", ())
    if callable(reads) or not isinstance(reads, (tuple, list)):
        raise ConfigError(f"strategy class {entry.klass!r} declares invalid auxiliary_instruments")
    reads = tuple(reads)
    if any(not isinstance(item, str) or not item for item in reads) or len(set(reads)) != len(
        reads
    ):
        raise ConfigError(f"strategy class {entry.klass!r} declares invalid auxiliary_instruments")
    declared = {
        column for columns in (entry.auxiliary_signals or {}).values() for column in columns
    }
    if set(reads) != declared:
        raise ConfigError(
            f"strategy {entry.id!r} reads exactly the instruments declared in auxiliary_signals"
        )
    return reads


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
    factors, generators, portfolios, gross = _declared_roles(config, registries)
    return _bind(config, entry, registries, factors, generators, portfolios, gross)


def _bind(
    config: BatchConfig,
    entry: StrategyConfig,
    registries: Mapping[str, Mapping[str, Any]],
    factors: dict[str, tuple[Any, int]],
    generators: dict[str, Any],
    portfolios: dict[str, Any],
    gross: Mapping[str, float],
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
    month_last_close = clock.schedule == "month_last_close"
    interval = 1 if month_last_close else clock.every_sessions
    assert interval is not None
    once = clock.once_when_ready
    assert once is not None
    strategy = _create(
        registries,
        "STRATEGIES",
        entry,
        _bound_params(
            registered_factory(registries["STRATEGIES"], entry.klass),
            dict(entry.params),
            factor=source,
            rebalance_interval=interval,
        ),
    )
    if signal_spec is None and getattr(type(strategy), "accepts_no_signal", False) is not True:
        raise ConfigError("strategy requires a signal unless it declares accepts_no_signal = True")
    auxiliary = _bound_auxiliary(strategy, entry)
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
    month_end = frozenset(
        factor_specs[key].id for key in (source, risk) if key and factor_specs[key].sampling
    )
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
        month_end=month_end,
        month_last_close=month_last_close,
        auxiliary=auxiliary,
        gross=gross[entry.portfolio],
    )


def admit_portfolio_decision(
    decision: Any,
    snapshots: Mapping[str, Any],
    *,
    as_of: datetime,
    universe: Sequence[str],
    gross: float,
) -> list[tuple[str, float]]:
    """Bind a portfolio's ranked targets to the published intents before any state changes.

    Ranking, weighting and direction stay with the portfolio. The host only refuses an
    output that no published intent can account for: another instant, an instrument
    outside the authorized scope or selected by no strategy, a citation of a source
    that published no such intent, a reversed direction, a gross other than the one
    bound when the portfolio was constructed or a weight outside it, or a zero
    weight: only the host issues zero targets, as exits.
    """
    if decision.as_of != as_of:
        raise ValueError("portfolio as_of does not match the review time")
    declared = getattr(decision, "gross", None)
    if (
        isinstance(declared, bool)
        or not isinstance(declared, (int, float))
        or not isfinite(declared)
        or declared <= 0
    ):
        raise ValueError("the portfolio must declare a positive finite gross")
    scope = set(universe)
    intents: dict[str, list[Any]] = {}
    for current in snapshots.values():
        for intent in current.intents:
            if intent.asset in scope:
                intents.setdefault(intent.asset, []).append(intent)
    ranked: list[tuple[str, float]] = []
    for rank, target in enumerate(decision.targets, 1):
        weight = target.weight
        if target.rank != rank or any(target.asset == asset for asset, _ in ranked):
            raise ValueError("the portfolio must rank unique targets from one")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not isfinite(weight):
            raise ValueError(f"the portfolio weight for {target.asset} must be finite")
        if weight == 0:
            raise ValueError("a ranked portfolio target must carry a nonzero weight")
        if target.asset not in scope:
            raise ValueError(f"the portfolio targeted {target.asset} outside the authorized scope")
        selected = intents.get(target.asset)
        if not selected:
            raise ValueError(f"the portfolio targeted {target.asset}, which no strategy selected")
        if any(intent.direction != (1 if weight > 0 else -1) for intent in selected):
            raise ValueError(f"the portfolio reversed the strategy direction for {target.asset}")
        for contribution in getattr(target, "contributions", ()):
            source = snapshots.get(contribution.source)
            if source is None or not any(
                intent.asset == target.asset and intent.direction == contribution.direction
                for intent in source.intents
            ):
                raise ValueError(
                    f"a portfolio target cites {contribution.source}, "
                    "which published no such intent"
                )
        ranked.append((target.asset, float(weight)))
    # `gross` is the budget bound when the portfolio was constructed: the decision
    # must report exactly that gross and spend within it.
    if abs(declared - gross) > 1e-9 * gross:
        raise ValueError("the portfolio changed its declared gross exposure")
    if fsum(abs(weight) for _, weight in ranked) > gross * (1 + 1e-9):
        raise ValueError("the portfolio exceeded its declared gross exposure")
    return ranked


class ComposedDecision:
    """Weight strategy whose every review is one Factor, Signal, Strategy and Portfolio pass."""

    target_kind = "weights"
    clock = SPOT_BAR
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
        month_end: frozenset[str] = frozenset(),
        month_last_close: bool = False,
        auxiliary: tuple[str, ...] = (),
        gross: float,
    ) -> None:
        self.strategy_id = entry.id
        self.primary_instrument = instruments[0]
        self._gross = gross
        self.timezone = timezone
        self.lot_size = lot_size
        self._month_end = month_end
        self._month_last_close = month_last_close
        self._auxiliary = auxiliary
        session_lookbacks = [
            lookback for key, (_, lookback) in factors.items() if key not in month_end
        ]
        month_lookback = max(
            (lookback for key, (_, lookback) in factors.items() if key in month_end), default=-1
        )
        # Session factors read lookback + 1 consecutive closes. A month-end factor reads
        # lookback + 1 complete month-ends, so until the calendar is known its window is
        # estimated from the most sessions a month can hold; plan() replaces the estimate.
        self.lookback_sessions = max(
            max(session_lookbacks, default=0), (month_lookback + 1) * _MAX_SESSIONS_PER_MONTH
        )
        self._session_warmup = max(session_lookbacks, default=-1) + 1
        # The first decision forms at the last warm-up session and needs that close plus
        # lookback preceding ones, so warm-up reaches one session further back.
        self.warmup_sessions = self.lookback_sessions + 1 if factors else 0
        # Month-end factors narrow the executor's warm-up to the oldest month-end the
        # first review needs once the admitted sessions are known.
        self.warmup_days: Callable[[Sequence[date], date], list[date]] | None = (
            self._month_end_warmup if month_end else None
        )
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
        self._month_ends: tuple[date, ...] = ()
        self._fired = False
        self._snapshots: dict[str, Any] = {}
        self._held: dict[str, float] = {}
        self.trace: list[dict[str, Any]] = []
        self.missing_reviews: list[dict[str, Any]] = []

    @property
    def auxiliary_instruments(self) -> tuple[str, ...]:
        """Read-only signal columns the strategy consumes outside its trading scope."""
        return self._auxiliary

    def plan(self, sessions: Sequence[date], warmup: Sequence[date]) -> None:
        self._sessions = tuple(sessions)
        self._warmup = tuple(warmup)
        self._calendar = (*self._warmup, *self._sessions)
        self._month_ends = complete_month_ends(self._calendar)
        # The clock starts at the last warm-up session, whose decision is the first one
        # executed. The final session has no next execution boundary: it values and
        # settles only, so it never starts a decision. A month-end clock reviews only
        # at complete month-ends from that anchor on.
        anchor = len(self._warmup) - 1 if self._warmup else 0
        if self._month_last_close:
            self.review_days = tuple(
                day
                for day in self._month_ends
                if self._calendar[anchor] <= day < self._calendar[-1]
            )
            if not self.review_days:
                raise ConfigError(
                    f"no complete month-end review between {self._calendar[anchor]} "
                    f"and {self._calendar[-1]}"
                )
        else:
            self.review_days = tuple(
                self._calendar[index]
                for index in range(anchor, len(self._calendar) - 1, self._interval)
            )
        self.lookback_sessions = self._visible_window()

    def _visible_window(self) -> int:
        """Sessions from the oldest sampled close of any review through that review."""
        position = {day: index for index, day in enumerate(self._calendar)}
        span = max(
            (
                lookback
                for key, (_, lookback) in self._factors.items()
                if key not in self._month_end
            ),
            default=0,
        )
        for review in self.review_days:
            ends = [day for day in self._month_ends if day <= review]
            for factor_id in self._month_end:
                lookback = self._factors[factor_id][1]
                if len(ends) < lookback + 1:
                    raise ConfigError(
                        f"the calendar supplies {len(ends)} of {lookback + 1} month-ends "
                        f"before the review on {review}"
                    )
                span = max(span, position[review] - position[ends[-(lookback + 1)]])
        return span

    def _month_end_warmup(self, days: Sequence[date], start: date) -> list[date]:
        """The sessions before `start` from the oldest close the first review reads."""
        calendar = sorted(days)
        ends = [day for day in complete_month_ends(calendar) if day < start]
        needed = max(self._factors[key][1] for key in self._month_end) + 1
        if len(ends) < needed:
            raise ConfigError(
                f"the calendar supplies {len(ends)} of {needed} month-ends before {start}"
            )
        first = ends[-needed]
        before = [day for day in calendar if day < start]
        if self._session_warmup:
            if len(before) < self._session_warmup:
                raise ConfigError(
                    f"the calendar supplies {len(before)} of {self._session_warmup} "
                    f"warm-up sessions before {start}"
                )
            first = min(first, before[-self._session_warmup])
        return [day for day in before if day >= first]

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
            month_end = factor_id in self._month_end
            # A month-end factor samples the calendar's complete month-ends at or before
            # the review instead of every session; the window length is unchanged.
            if month_end:
                sessions = [end for end in self._month_ends if end <= day][-(lookback + 1) :]
            else:
                sessions = [session for session in self._calendar if session <= day][
                    -(lookback + 1) :
                ]
            sampled = frozenset(sessions)
            for asset in self._columns[factor_id]:
                closes = series.get(asset, [])
                if month_end:
                    closes = [close for close in closes if close[0] in sampled]
                window = closes[-(lookback + 1) :]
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
        an empty list is an explicit selection that retires every holding. The portfolio's
        output is admitted only when every target traces to a published intent at this
        instant; a refusal changes no snapshot, holding or trace.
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
            # A read-only auxiliary column never waits on its own: without a complete
            # window the strategy cannot read the signal it declared, so nothing publishes.
            if (
                any(
                    gaps.get(asset) not in (None, "insufficient visible window")
                    for asset in eligible
                )
                or any(asset in gaps for asset in self._auxiliary)
                or (eligible and all(asset in gaps for asset in eligible))
            ):
                self.missing_reviews.append({"as_of": as_of, "missing": dict(gaps)})
                capture = PARITY_CAPTURE.get()
                if capture is not None:
                    capture.append(
                        {
                            "strategy_id": self.strategy_id,
                            "inputs": tuple(view.rows(self.clock)),
                            "selection": eligible,
                            "trace": {
                                "boundary": boundary,
                                "as_of": as_of,
                                "factors": {
                                    factor_id: {
                                        "values": values[factor_id],
                                        "missing": missing[factor_id],
                                    }
                                    for factor_id in self._factors
                                },
                                "signal": None,
                                "snapshots": {},
                                "missing_review": dict(gaps),
                            },
                        }
                    )
                return None
            signal = self._generator.generate(
                values[self._signal_source], as_of=as_of, source=self._signal_source
            )
            if signal.source != self._signal_source:
                raise ValueError("signal source does not match its declared factor")
            if signal.as_of != as_of:
                raise ValueError("signal as_of does not match the review time")
            if any(asset not in signal.values for asset in self._auxiliary):
                raise ValueError("the signal generator dropped a declared auxiliary instrument")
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
        if any(intent.asset in self._auxiliary for intent in snapshot.intents):
            raise ValueError("a strategy cannot publish an auxiliary instrument")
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
        ranked = admit_portfolio_decision(
            decision,
            snapshots,
            as_of=as_of,
            universe=self._universe,
            gross=self._gross,
        )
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
                "auxiliary": {asset: signal.values[asset] for asset in self._auxiliary}
                if signal is not None
                else {},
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
        capture = PARITY_CAPTURE.get()
        if capture is not None:
            capture.append(
                {
                    "strategy_id": self.strategy_id,
                    "inputs": tuple(view.rows(self.clock)),
                    "selection": eligible,
                    "trace": dict(self.trace[-1]),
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
