"""Generic daily replay scheduling and the single engine day-call entry."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Protocol, cast

import joseph_trading_gw

from joseph_mini.batch_config import AccountConfig, BatchConfig, GatewayConfig
from joseph_mini.batch_progress import ReplayProgress
from joseph_mini.trading._settled import _SettledDecision
from joseph_mini.trading.day_engine import (
    CostInputs,
    DayResult,
    SettledAccount,
    TargetCallback,
    TradingDayEngine,
)
from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.models import Bar, Position
from joseph_mini.trading.position import MarginRate
from joseph_mini.trading.sizing import PositionSizer
from joseph_mini.trading.target_execution import UnsupportedSpotExecutionError


def _record_date(value: Any) -> date:
    return value if type(value) is date else date.fromisoformat(str(value)[:10])


ResizeTarget = Callable[[int, str, float, bool, bool], float]
PostSettlementResizeTarget = Callable[[int, str, float, bool, bool, float], float]


@dataclass(frozen=True)
class ReplayDay:
    opportunities: Sequence[tuple[str, float, set[str], Mapping[str, Bar]]]
    settlement_price: Mapping[str, float]
    margin_rates: Mapping[str, MarginRate]
    multiplier: Mapping[str, float]
    settlement_timestamp: datetime
    bars: Sequence[Mapping[str, Bar]] = ()
    economic_updates: Mapping[datetime, Mapping[str, float]] = field(default_factory=dict)
    fill_margin_rates: Mapping[str, MarginRate] = field(default_factory=dict)
    decision_times: Sequence[datetime] = ()
    post_settlement_margin_rates: Mapping[str, MarginRate] = field(default_factory=dict)
    security_actions: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    lot_size: int | None = None
    suspended: tuple[str, ...] = ()
    recorded_targets: tuple[tuple[str, float], ...] = ()
    submissions: Sequence[tuple[datetime, datetime]] = ()
    arrivals: Mapping[tuple[str, datetime], datetime] = field(default_factory=dict)


@dataclass(frozen=True)
class _DecisionSettings:
    timing: str | None
    callback: TargetCallback | None


class Engine(Protocol):
    """The day-atomic replay contract consumed by the scheduler."""

    def replay_batch_day(
        self,
        *,
        trading_date: date,
        symbol: str | None = None,
        target_quantity: float | None = None,
        managed_symbols: set[str] | None = None,
        bars: Sequence[Mapping[str, Bar]] | None = None,
        opportunities: Sequence[tuple[str, float, set[str], Mapping[str, Bar]]] | None = None,
        settlement_price: float | Mapping[str, float],
        settlement_timestamp: datetime,
        margin_rates: Mapping[str, MarginRate] | None = None,
        finalize: bool = False,
        next_open: bool = True,
        next_close: bool = False,
        funded: bool = False,
        security_actions: Mapping[str, Mapping[str, Any]] | None = None,
        decision_bars_to_feed: bool = True,
        admission_day: date | None = None,
        remaining_margin_rate: Callable[[str], MarginRate] | None = None,
        post_settlement_decision_times: Sequence[datetime] | None = None,
        on_settled: Callable[[SettledAccount], None] | None = None,
        post_settlement_margin_rates: Mapping[str, MarginRate] | None = None,
        contract_bars: Sequence[Mapping[str, Bar]] | None = None,
        economic_updates: Mapping[datetime, Mapping[str, float]] | None = None,
        portfolio_transfer: float = 0.0,
        funding_timestamp: datetime | None = None,
        on_opportunity: TargetCallback | None = None,
        resize_target: ResizeTarget | None = None,
        post_settlement_resize_target: PostSettlementResizeTarget | None = None,
        sizer: PositionSizer | None = None,
        lot_size: int | None = None,
        submissions: Sequence[tuple[datetime, datetime]] | None = None,
        arrivals: Mapping[tuple[str, datetime], datetime] | None = None,
    ) -> DayResult: ...

    def set_decision_views(self, views: Mapping[datetime, Any]) -> None: ...

    @property
    def unfinished_contracts(self) -> frozenset[str]: ...


@dataclass(frozen=True, slots=True)
class EngineDay:
    """One engine day request produced from an asset plan and scheduler settings."""

    trading_date: date
    plan: ReplayDay
    finalize: bool
    next_open: bool = True
    next_close: bool = False
    funded: bool = False
    decision_bars_to_feed: bool = True
    portfolio_transfer: float = 0.0
    sizer: PositionSizer | None = None
    on_opportunity: TargetCallback | None = None
    resize_target: ResizeTarget | None = None
    post_settlement_resize_target: PostSettlementResizeTarget | None = None
    funding_timestamp: datetime | None = None
    admission_day: date | None = None
    remaining_margin_rate: Callable[[str], MarginRate] | None = None
    post_settlement_decision_times: Sequence[datetime] | None = None
    on_settled: Callable[[SettledAccount], None] | None = None
    post_settlement_margin_rates: Mapping[str, MarginRate] | None = None
    contract_bars: Sequence[Mapping[str, Bar]] | None = None
    margin_rates_update: Mapping[str, MarginRate] | None = None
    decision_views: Mapping[datetime, Any] | None = None
    strict_session_order: bool | None = None
    liquidation_timestamp: datetime | None = None
    liquidation_bar_visible: Callable[[str, datetime], bool] | None = None


def gateway_execution_params(
    config: BatchConfig, bar_class: str | None, *, required: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Validate independently observed execution class without exposing plugin errors."""
    from joseph_mini.batch_providers import BatchError

    validate = getattr(joseph_trading_gw, "validate_gateway_execution", None)
    if not callable(validate):
        raise BatchError("trading gateway execution validation unavailable")
    try:
        params = dict(config.trading_gateway.params)
        opening = bar_class == "opening_point"
        if required and not set(required) <= set(config.dal.sources):
            raise ValueError("missing execution inputs")
        if opening:
            from joseph_mini.capabilities import EXECUTION_TERMS, FUTURES_OPEN

            if not config.dal.sources.get(FUTURES_OPEN) or not config.dal.sources.get(
                EXECUTION_TERMS
            ):
                raise ValueError("missing opening inputs")
        effective: dict[str, Any] = {}
        factory = (
            joseph_trading_gw.discover_gateways().get(config.gateway)
            if bar_class is not None and "fill_timing" in params
            else None
        )
        if bar_class is not None and factory is not None:
            from joseph_mini.trading.execution_capability import resolve_execution

            resolved, effective = resolve_execution(
                factory, params, "daily" if opening else bar_class, "open" if opening else None
            )
        elif opening:
            raise ValueError("missing opening gateway")
        else:
            resolved = validate(config.gateway, params, bar_class=bar_class)
        if isinstance(config.trading_gateway, GatewayConfig):
            config.trading_gateway.record_execution(opening, effective)
        return resolved
    except Exception:  # noqa: BLE001 - untrusted plugin boundary
        if bar_class == "opening_point":
            raise BatchError("gateway requires explicit opening capacity support") from None
        raise BatchError("invalid trading gateway execution") from None


def create_replay_engine(
    *,
    initial_capital: float,
    cost_inputs: CostInputs,
    config: BatchConfig,
    account: AccountConfig,
    session_admission: bool,
    execution: Any | None = None,
    route: bool = True,
    execution_bar_class: str | None = None,
    funded_security: bool = False,
    schedule: Mapping[date, tuple[bool, datetime | None]] | None = None,
) -> tuple[TradingDayEngine, dict[str, float], dict[str, MarginRate]]:
    """Create the engine and the economics maps its scheduler updates per day."""
    multiplier: dict[str, float] = {}
    margin_rates: dict[str, MarginRate] = {}
    feed = GatewayFeed()
    params = gateway_execution_params(config, execution_bar_class)
    policy = getattr(account, "funding_policy", None)
    cash_next_open = funded_security and params.get("fill_timing") == "next_open"
    if cash_next_open and execution_bar_class != "daily" and policy != "sell_and_buy":
        from joseph_mini.batch_providers import BatchError

        raise BatchError("sell_then_buy requires a verified daily execution class")
    is_daily_open = cash_next_open and execution_bar_class == "daily"
    is_daily_close = (
        funded_security
        and execution_bar_class == "daily"
        and params.get("fill_timing") == "next_close"
    )
    daily_cash = is_daily_open or is_daily_close
    if policy == "sell_then_buy" and not daily_cash:
        from joseph_mini.batch_providers import BatchError

        raise BatchError("sell_then_buy requires daily next_open or next_close cash execution")
    linked_open = is_daily_open and policy != "sell_and_buy"
    linked_close = is_daily_close and policy == "sell_then_buy"
    resize = daily_cash and account.resize_cash_buys
    if (
        not daily_cash
        and "resize_cash_buys" in getattr(account, "model_fields_set", ())
        and account.resize_cash_buys
    ):
        from joseph_mini.batch_providers import BatchError

        raise BatchError("resize_cash_buys requires daily next_open or next_close cash execution")
    resolve_sessions = None
    if session_admission and config.trading_sessions is not None:
        from joseph_mini.batch_providers import BatchError
        from joseph_mini.trading.session_clock import PhysicalSession, physical_sessions

        if not schedule:
            raise BatchError("session admission requires an admitted calendar")
        template = config.trading_sessions.template()

        def resolve_sessions(day: date) -> tuple[PhysicalSession, ...]:
            return physical_sessions(template, schedule, day, day)

    session = joseph_trading_gw.open_session(
        config.gateway,
        feed=feed,
        cost_inputs=cost_inputs,
        **params,
    )
    if linked_open:
        from joseph_mini.batch_providers import BatchError
        from joseph_mini.trading.execution_capability import (
            supports_linked_open,
            supports_opening_fee,
        )

        try:
            supported = supports_linked_open(session)
            review = supported and supports_opening_fee(session)
        except Exception:  # noqa: BLE001 - untrusted plugin boundary
            raise BatchError("sell_then_buy gateway capability check failed") from None
        if not supported:
            raise BatchError("sell_then_buy requires linked-open gateway support")
        if config.order_owner != "mini-reference" or not review:
            raise BatchError("sell_then_buy requires order-owner integration and purchase review")
    if resize or linked_close:
        from joseph_mini.batch_providers import BatchError

        supports_budget = getattr(session, "supports_purchase_budget", None)
        supports_review = getattr(session, "supports_purchase_review", None)
        if not (
            config.order_owner == "mini-reference"
            and callable(supports_budget)
            and supports_budget() is True
            and callable(supports_review)
            and supports_review() is True
        ):
            raise BatchError(
                "daily cash resizing requires gateway purchase budget and review support"
            )
    engine = TradingDayEngine(
        account_id=getattr(account, "id", None),
        initial_capital=initial_capital,
        multiplier=multiplier,
        margin_rate=margin_rates,
        cost_inputs=cost_inputs,
        session_admission=session_admission,
        session_windows=resolve_sessions,
        order_owner=config.order_owner,
        integer_lots=not account.fractional_diagnostic,
        leverage_limit=account.leverage_limit,
        gateway=session,
        feed=feed,
        execution=execution,
        route=route,
    )
    bind_account = getattr(getattr(engine, "order_owner", None), "bind_account", None)
    if callable(bind_account):
        bind_account(account.id)
    if linked_open or linked_close:
        configure = getattr(engine.order_owner, "enable_linked_cash", None)
        if not callable(configure):
            raise BatchError("sell_then_buy requires a linked order owner")
        configure(account.id)
    if resize:
        resize_buys = getattr(engine.order_owner, "enable_cash_resize", None)
        if not callable(resize_buys):
            from joseph_mini.batch_providers import BatchError

            raise BatchError("resize_cash_buys requires purchase budget support")
        resize_buys()
    return engine, multiplier, margin_rates


class ExecutionInputGuard:
    """Keep a session attached to the execution inputs validated at construction."""

    def __init__(
        self,
        binding: tuple[Any, ...],
        *,
        validate_class: Callable[[str], None] | None = None,
    ) -> None:
        self._binding = binding
        self._validate_class = validate_class

    def check(self, binding: tuple[Any, ...]) -> None:
        if self._binding[0] is None and binding[0] is not None and self._validate_class:
            self._validate_class(binding[0])
        if self._binding[0] is not None and binding != self._binding:
            from joseph_mini.batch_providers import BatchError

            raise BatchError("execution input binding changed")


class ReplayScheduler:
    """Apply one ``EngineDay`` and invoke the engine day replay exactly once."""

    def __init__(
        self,
        engine: Engine,
        multiplier: dict[str, float],
        margin_rates: dict[str, MarginRate],
    ) -> None:
        self._engine = engine
        self.multiplier = multiplier
        self.margin_rates = margin_rates

    @property
    def unfinished_contracts(self) -> frozenset[str]:
        """Read-only carried-order state needed by the funding-aware driver."""
        return self._engine.unfinished_contracts

    def run_day(self, day: EngineDay) -> DayResult:
        plan = day.plan
        saved = (
            (self.multiplier.copy(), self.margin_rates.copy())
            if isinstance(day.on_settled, _SettledDecision)
            else None
        )
        self.multiplier.update(plan.multiplier)
        self.margin_rates.update(
            day.margin_rates_update if day.margin_rates_update is not None else plan.margin_rates
        )
        configured_views = day.decision_views is not None
        configured_context = day.strict_session_order is not None
        engine = cast(Any, self._engine)
        try:
            if configured_views:
                self._engine.set_decision_views(day.decision_views or {})
            if configured_context:
                engine._strict_session_order = day.strict_session_order
                engine._liquidation_timestamp = day.liquidation_timestamp
                engine._feed._liquidation_bar_visible = day.liquidation_bar_visible
            return self._engine.replay_batch_day(
                trading_date=day.trading_date,
                opportunities=plan.opportunities,
                contract_bars=day.contract_bars if day.contract_bars is not None else plan.bars,
                settlement_price=plan.settlement_price,
                margin_rates=plan.margin_rates,
                settlement_timestamp=plan.settlement_timestamp,
                finalize=day.finalize,
                next_open=day.next_open,
                next_close=day.next_close,
                funded=day.funded,
                security_actions=plan.security_actions or None,
                decision_bars_to_feed=day.decision_bars_to_feed,
                admission_day=day.admission_day,
                remaining_margin_rate=day.remaining_margin_rate,
                post_settlement_decision_times=day.post_settlement_decision_times,
                on_settled=day.on_settled,
                post_settlement_margin_rates=day.post_settlement_margin_rates,
                economic_updates=plan.economic_updates,
                portfolio_transfer=day.portfolio_transfer,
                funding_timestamp=day.funding_timestamp,
                on_opportunity=day.on_opportunity,
                resize_target=day.resize_target,
                post_settlement_resize_target=day.post_settlement_resize_target,
                sizer=day.sizer,
                lot_size=plan.lot_size,
                submissions=plan.submissions or None,
                arrivals=(plan.arrivals or None) if plan.submissions else None,
            )
        except BaseException:
            if saved is not None:
                self.multiplier.clear()
                self.multiplier.update(saved[0])
                self.margin_rates.clear()
                self.margin_rates.update(saved[1])
            raise
        finally:
            if configured_views:
                self._engine.set_decision_views({})
            if configured_context:
                engine._strict_session_order = False
                engine._liquidation_timestamp = None
                engine._feed._liquidation_bar_visible = None


def run_direct_days(
    engine: Engine,
    strategy: Any,
    days: Sequence[date],
    plans: Mapping[date, Callable[[tuple[Position, ...]], ReplayDay]],
    multiplier: dict[str, float],
    margin_rates: dict[str, MarginRate],
    settings: _DecisionSettings,
    progress: ReplayProgress | None = None,
    *,
    capture_days: Callable[[object], None] | None = None,
) -> tuple[tuple[date, DayResult], ...]:
    """Run prepared direct-strategy days through the shared scheduler."""
    from joseph_mini.batch_providers import BatchError

    scheduler = ReplayScheduler(engine, multiplier, margin_rates)
    results: list[tuple[date, DayResult]] = []
    positions: tuple[Position, ...] = ()
    for day in days:
        plan = plans[day](positions)
        try:
            result = scheduler.run_day(
                EngineDay(
                    trading_date=day,
                    plan=plan,
                    finalize=day == days[-1],
                    next_open=settings.timing == "next_open",
                    on_opportunity=settings.callback,
                )
            )
        except UnsupportedSpotExecutionError as exc:
            raise BatchError(f"{day.isoformat()}: {exc}") from exc
        results.append((day, result))
        if progress is not None:
            progress.advance()
        positions = result.positions
    if hasattr(strategy, "decisions"):
        records = list(strategy.decisions)
        recorded = Counter(
            _record_date(record.get("execution_date", record["trading_date"])) for record in records
        )
        for day, result in results:
            if recorded[day] != len(result.allocations):
                raise BatchError(f"recorded decisions do not match opportunities on {day}")
    completed = tuple(results)
    if capture_days is not None:
        capture_days(completed)
    return completed


_run_direct_days = run_direct_days
