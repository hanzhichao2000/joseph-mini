from datetime import datetime
from importlib import import_module

import pytest
from test_daily_securities import BASKET, DAYS, EQUAL, basket  # noqa: F401

from joseph_mini.oms import open_order_owner
from joseph_mini.oms.protocols import WeightAdmission, WeightTarget
from joseph_mini.oms.vectors import _RecordingSession
from joseph_mini.trading.models import Order, PhysicalAccount

AT = datetime(2025, 1, 2, 15)


class PurchaseCosts:
    def __init__(self, fee=0.0):
        self.fee = fee

    def purchase_cost(self, symbol, mark, quantity, at):
        return mark * quantity + self.fee


def target(index, symbol, quantity):
    return WeightTarget(index, symbol, quantity, (symbol,))


def funded_admit(policy, targets, *, cash, marks, economics=None):
    return policy.admit_targets(
        targets,
        funded=True,
        cash=cash,
        positions=(),
        waiting_symbols=frozenset(),
        marks=marks,
        lot_size=1,
        economics=economics or PurchaseCosts(),
        at=AT,
    )


def test_public_module_reuses_policy_and_margin_checker():
    module = import_module("joseph_mini.experimental.hard_risk")
    order = Order(
        order_id="opening",
        timestamp=AT,
        symbol="CFFEX.IF2506",
        side="BUY",
        offset="OPEN",
        quantity=2,
        price=100,
    )
    result = module.SimpleMarginChecker().check_margin(
        order, PhysicalAccount(balance=120), 10, 0.06
    )
    assert isinstance(result, module.MarginCheckResult)
    assert result.approved
    assert isinstance(module.DefaultHardRiskPolicy(), module.HardRiskPolicy)


def test_default_policy_trims_in_upstream_order_with_deterministic_inputs():
    module = import_module("joseph_mini.experimental.hard_risk")
    policy = module.DefaultHardRiskPolicy()
    targets = (target(0, "SSE.A", 6), target(1, "SSE.B", 6))
    marks = {"SSE.A": 10.0, "SSE.B": 10.0}

    first = funded_admit(policy, targets, cash=100, marks=marks)
    second = funded_admit(policy, targets, cash=100, marks=marks)

    assert (
        first
        == second
        == (
            WeightAdmission(0, 6.0),
            WeightAdmission(1, 4.0, "insufficient cash"),
        )
    )
    assert targets == (target(0, "SSE.A", 6), target(1, "SSE.B", 6))
    assert marks == {"SSE.A": 10.0, "SSE.B": 10.0}


def test_default_policy_admits_the_exact_fee_boundary():
    module = import_module("joseph_mini.experimental.hard_risk")
    policy = module.DefaultHardRiskPolicy()

    result = funded_admit(
        policy,
        (target(0, "SSE.A", 1),),
        cash=10.01,
        marks={"SSE.A": 10.0},
        economics=PurchaseCosts(fee=0.01),
    )

    assert result == (WeightAdmission(0, 1.0),)


def test_registered_owner_uses_default_or_explicit_policy():
    module = import_module("joseph_mini.experimental.hard_risk")
    custom = module.DefaultHardRiskPolicy()

    default_owner = open_order_owner("mini-reference", session=_RecordingSession())
    custom_owner = open_order_owner("mini-reference", session=_RecordingSession(), hard_risk=custom)

    assert isinstance(default_owner._hard_risk, module.DefaultHardRiskPolicy)
    assert custom_owner._hard_risk is custom


class Economics(PurchaseCosts):
    def __init__(self, *, multiplier=1, margin_rate=0, fee=0, integer_lots=True):
        super().__init__(fee)
        self.multiplier_value = multiplier
        self.margin_rate_value = margin_rate
        self.integer_lots = integer_lots
        self.leverage_limit = None
        self.margin_basis = "gross"

    def multiplier(self, symbol):
        return self.multiplier_value

    def margin_rate(self, symbol, direction):
        return self.margin_rate_value

    def estimate_price(self, side, mark):
        return mark

    def cost(self, symbol, at):
        from types import SimpleNamespace

        return SimpleNamespace(
            symbol=symbol,
            trading_date=at.date(),
            multiplier=self.multiplier_value,
            rate=0.0,
            fixed_per_lot=self.fee,
        )

    def estimate_fee(self, config, at, price, quantity):
        return self.fee * quantity


def test_default_policy_preserves_opening_margin_and_fee_boundary():
    module = import_module("joseph_mini.experimental.hard_risk")
    policy = module.DefaultHardRiskPolicy()
    order = Order(
        order_id="opening",
        timestamp=AT,
        symbol="CFFEX.IF2506",
        side="BUY",
        offset="OPEN",
        quantity=2,
        price=100,
    )

    accepted, accepted_record = policy.admit_opening(
        order,
        decision_price=100,
        price=100,
        estimated_price=100,
        estimated_decision_price=100,
        account=PhysicalAccount(balance=120),
        headroom=float("inf"),
        positions=(),
        long_hold=0,
        short_hold=0,
        multiplier=10,
        margin_rate=0.06,
        margin_basis="gross",
        leverage_limit=None,
        fee=0,
    )
    rejected, _ = policy.admit_opening(
        order,
        decision_price=100,
        price=100,
        estimated_price=100,
        estimated_decision_price=100,
        account=PhysicalAccount(balance=120),
        headroom=float("inf"),
        positions=(),
        long_hold=0,
        short_hold=0,
        multiplier=10,
        margin_rate=0.06,
        margin_basis="gross",
        leverage_limit=None,
        fee=1,
    )

    assert accepted is None
    assert accepted_record.required_margin == 120
    assert rejected == "Insufficient funds for opening fee"


def test_default_policy_trims_margin_targets_to_affordable_whole_lots():
    module = import_module("joseph_mini.experimental.hard_risk")
    policy = module.DefaultHardRiskPolicy()

    result = policy.admit_targets(
        (target(0, "CFFEX.IF2506", 2),),
        funded=False,
        cash=0,
        balance=100,
        headroom=float("inf"),
        long_margin=0,
        short_margin=0,
        positions=(),
        waiting_symbols=frozenset(),
        marks={"CFFEX.IF2506": 100.0},
        lot_size=None,
        economics=Economics(multiplier=10, margin_rate=0.1),
        at=AT,
    )

    assert result == (WeightAdmission(0, 1.0, "capital, fee or margin allocation"),)


def test_default_policy_execution_review_cancels_or_keeps_whole_order():
    module = import_module("joseph_mini.experimental.hard_risk")
    policy = module.DefaultHardRiskPolicy()
    order = Order(
        order_id="pending",
        timestamp=AT,
        symbol="SSE.A",
        side="BUY",
        offset="OPEN",
        quantity=4,
    )

    cancelled = policy.review_execution(
        order,
        funded=True,
        cash=100,
        remaining=4,
        latest_price=30,
        economics=PurchaseCosts(),
        at=AT,
    )
    kept = policy.review_execution(
        order,
        funded=True,
        cash=100,
        remaining=4,
        latest_price=10,
        economics=PurchaseCosts(),
        at=AT,
    )

    assert cancelled.action == "cancel"
    assert cancelled.reason == "insufficient cash at execution"
    assert kept.action == "keep"
    assert kept.cash_hold == 40


def test_default_policy_leverage_headroom_consumes_estimated_fees():
    module = import_module("joseph_mini.experimental.hard_risk")
    policy = module.DefaultHardRiskPolicy()
    economics = Economics(multiplier=1, margin_rate=0.1, fee=10, integer_lots=False)
    economics.leverage_limit = 2

    result = policy.admit_targets(
        (target(0, "SSE.A", 1), target(1, "SSE.B", 1)),
        funded=False,
        cash=0,
        balance=1000,
        headroom=120,
        long_margin=0,
        short_margin=0,
        positions=(),
        waiting_symbols=frozenset(),
        marks={"SSE.A": 100.0, "SSE.B": 10.0},
        lot_size=None,
        economics=economics,
        at=AT,
    )

    assert result == (
        WeightAdmission(0, 1.0),
        WeightAdmission(1, 0.0, "capital, fee or margin allocation"),
    )


def test_owner_delegates_target_and_opening_admission_to_custom_policy():
    module = import_module("joseph_mini.experimental.hard_risk")
    from cost_stub import Costs
    from gateway_stub import bar_session
    from test_gateway_pricing import funded_day, replay

    from joseph_mini.trading.day_engine import TradingDayEngine

    class RecordingPolicy(module.DefaultHardRiskPolicy):
        def __init__(self):
            self.calls = []

        def admit_targets(self, *args, **kwargs):
            self.calls.append("targets")
            if not args[0]:
                return super().admit_targets(*args, **kwargs)
            economics = kwargs["economics"]
            at = kwargs["at"]
            config = economics.cost(args[0][0].symbol, at)
            first_fee = economics.estimate_fee(config, at, 10, 2)
            second_fee = economics.estimate_fee(config, at, 10, 2)
            assert first_fee == second_fee
            assert not {"_owner", "_day", "session"}.intersection(vars(economics))
            with pytest.raises(TypeError):
                kwargs["marks"][args[0][0].symbol] = 999
            return super().admit_targets(*args, **kwargs)

        def admit_opening(self, *args, **kwargs):
            self.calls.append("opening")
            return super().admit_opening(*args, **kwargs)

    def host_for(policy, *, funded):
        costs = Costs(multiplier=1 if funded else 10)
        session, feed = bar_session(cost_inputs=costs, bar_class="daily", participation=1)
        host = TradingDayEngine(
            initial_capital=1000,
            multiplier=1 if funded else 10,
            margin_rate=0 if funded else 0.1,
            cost_inputs=costs,
            gateway=session,
            feed=feed,
            order_owner="mini-reference",
            integer_lots=True,
        )
        host.order_owner._hard_risk = policy
        return host

    funded_policy = RecordingPolicy()
    funded_day(host_for(funded_policy, funded=True), 2, 10, 1.0)
    margin_policy = RecordingPolicy()
    replay(host_for(margin_policy, funded=False), {"CFFEX.IF2503": 1})

    class RefusePolicy(RecordingPolicy):
        def admit_opening(self, *args, **kwargs):
            _, record = super().admit_opening(*args, **kwargs)
            return "custom opening refusal", record

    refusal_policy = RefusePolicy()
    refusal_host = host_for(refusal_policy, funded=False)
    refusal = replay(refusal_host, {"CFFEX.IF2503": 1})

    assert funded_policy.calls and set(funded_policy.calls) == {"targets"}
    assert margin_policy.calls == ["targets", "opening"]
    assert refusal.orders[0].status == "REJECTED"
    assert refusal.orders[0].reason == "custom opening refusal"
    assert refusal_host._session_counter.calls == 0


def test_owner_publishes_custom_execution_review_reason():
    module = import_module("joseph_mini.experimental.hard_risk")
    from datetime import date
    from types import SimpleNamespace

    from cost_stub import Costs
    from test_margin_release_points import A, engine_bar

    class CancelPolicy(module.DefaultHardRiskPolicy):
        def __init__(self):
            self.calls = []

        def review_execution(self, *args, **kwargs):
            self.calls.append("review")
            return module.ExecutionReview(
                "cancel", "custom execution risk", required_margin=0, available_margin=100
            )

    policy = CancelPolicy()
    owner = module.ExperimentalMiniReferenceOrderOwner(
        session=_recording_session_with_estimates(Costs(multiplier=1)), hard_risk=policy
    )
    order = Order(
        order_id="pending-custom-risk",
        timestamp=AT,
        symbol=A,
        side="BUY",
        offset="OPEN",
        order_type="MARKET",
        quantity=4,
    )
    owner._oms.submit(order)
    owner._oms.accept(order.order_id)
    owner._known_orders[order.order_id] = order
    owner._cash_holds[order.order_id] = 40.0
    owner._held_orders[order.order_id] = (
        order,
        engine_bar(2, "15:00", A, 10),
        (date(2025, 1, 2), 0),
    )
    day = SimpleNamespace(
        trading_date=date(2025, 1, 3),
        ledger=SimpleNamespace(balance=lambda: 100.0),
        latest_bars={A: engine_bar(3, "15:00", A, 10)},
        multipliers={A: 1.0},
        fill_rates={A: 0.0},
        integer_lots=True,
        leverage_limit=None,
        margin_basis="gross",
        cost_inputs=Costs(multiplier=1),
        cost=lambda symbol, at: Costs(multiplier=1).cost(symbol, at.date(), at),
        actions=[],
    )

    owner._recheck_funded_orders(day)

    assert policy.calls == ["review"]
    assert owner.session.cancelled == [order.order_id]
    assert owner._cancel_reasons == {order.order_id: "custom execution risk"}
    assert [action.reason for action in day.actions] == ["custom execution risk"]


def test_legacy_hard_risk_imports_are_retired():
    with pytest.raises(ModuleNotFoundError):
        import_module("joseph_mini.trading.hard_risk")
    day_engine = import_module("joseph_mini.trading.day_engine")
    assert not hasattr(day_engine, "SimpleMarginChecker")


def test_suspended_basket_skips_policy_admission(basket, monkeypatch):  # noqa: F811
    module = import_module("joseph_mini.experimental.hard_risk")
    calls = 0
    original = module.DefaultHardRiskPolicy.admit_targets

    def count_call(*args, **kwargs):
        nonlocal calls
        if kwargs["at"].date() == DAYS[1]:
            calls += 1
            raise AssertionError("a suspended basket reached hard-risk admission")
        return original(*args, **kwargs)

    monkeypatch.setattr(module.DefaultHardRiskPolicy, "admit_targets", count_call)
    prices = {(day, symbol): 10 for day in DAYS for symbol in BASKET}
    suspended = {(DAYS[1], BASKET[1]): {"tradable": False}}

    rc, result, captured = basket(EQUAL, prices, events=suspended, fill_timing="same_close")

    assert rc == 0
    assert calls == 0
    assert captured[1][1].sizing == ()
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    assert not any(str(row["trading_date"]) == DAYS[1] for row in fills)


def test_economics_snapshot_detaches_unseen_parameters_and_refreshes():
    from types import SimpleNamespace

    from joseph_dal.execution_costs import CostRecord
    from joseph_trading_gw_bar import BarGateway

    from joseph_mini.trading.reference_owner import _OwnerRiskEconomics

    class ChangingCosts:
        def __init__(self):
            self.fixed = 1.0

        def cost(self, symbol, trading_day, at):
            return CostRecord(symbol, trading_day, at, 0, self.fixed, 1)

    costs = ChangingCosts()
    gateway = BarGateway(object(), cost_inputs=costs, fill_timing="same_close")
    owner = SimpleNamespace(session=SimpleNamespace(snapshot_estimates=gateway.snapshot_estimates))
    day = SimpleNamespace(
        trading_date=AT.date(),
        integer_lots=True,
        leverage_limit=None,
        margin_basis="gross",
        multipliers={"SSE.A": 1.0},
        fill_rates={"SSE.A": 0.0},
    )

    snapshot = _OwnerRiskEconomics(owner, day, AT)
    config = snapshot.cost("SSE.A", AT)
    assert snapshot.purchase_cost("SSE.A", 10, 0.5, AT) == 5.5
    assert snapshot.estimate_fee(config, AT, 10, 0.25) == 0.25

    costs.fixed = 9.0
    assert snapshot.purchase_cost("SSE.A", 10, 0.5, AT) == 5.5
    assert snapshot.estimate_fee(config, AT, 10, 0.25) == 0.25
    assert all(getattr(value, "__self__", None) is None for value in vars(snapshot).values())

    refreshed = _OwnerRiskEconomics(owner, day, AT)
    assert refreshed.estimate_fee(refreshed.cost("SSE.A", AT), AT, 10, 0.25) == 2.25


def _margin_owner_with_policy(policy):
    from cost_stub import Costs
    from test_margin_release_points import engine_bar

    from joseph_mini.trading.accounting import FuturesFillAccounting
    from joseph_mini.trading.day_context import MiniDayContext
    from joseph_mini.trading.ledger import LedgerStore
    from joseph_mini.trading.position import PositionManager

    module = import_module("joseph_mini.experimental.hard_risk")
    symbol = "CFFEX.IF2506"
    owner = module.ExperimentalMiniReferenceOrderOwner(
        session=_RecordingSession(), hard_risk=policy
    )
    ledger = LedgerStore(1000, init_timestamp=AT)
    positions = PositionManager()
    context = MiniDayContext(
        AT.date(),
        ledger,
        positions,
        FuturesFillAccounting(ledger=ledger, position_manager=positions, margin_basis="gross"),
        {symbol: 10},
        {symbol: 0.1},
        Costs(multiplier=10),
        False,
        False,
        True,
        integer_lots=True,
        margin_basis="gross",
    )
    context.latest_bars[symbol] = engine_bar(2, "15:00", symbol, 100)
    owner.begin_day(context)
    return owner, context


@pytest.mark.parametrize(
    "change",
    [
        {"order_id": "wrong-order"},
        {"required_margin": -1},
        {"reserved_margin": -1},
        {"required_margin": float("nan")},
        {"reserved_margin": float("inf")},
        {"available_margin": float("nan")},
    ],
)
def test_invalid_custom_opening_records_fail_before_order_or_accounting(change):
    module = import_module("joseph_mini.experimental.hard_risk")
    from dataclasses import replace

    from joseph_api.execution import PhysicalOrder

    from joseph_mini.oms import OrderOwnerError

    class InvalidPolicy(module.DefaultHardRiskPolicy):
        def admit_opening(self, *args, **kwargs):
            _, record = super().admit_opening(*args, **kwargs)
            return None, replace(record, **change)

    owner, context = _margin_owner_with_policy(InvalidPolicy())
    order = PhysicalOrder.model_validate(
        {
            "order_id": "invalid-risk-record",
            "symbol": "CFFEX.IF2506",
            "side": "BUY",
            "offset": "OPEN",
            "type": "MARKET",
            "quantity": 1,
            "as_of": AT,
        }
    )

    ledger_before = context.ledger.entries()
    with pytest.raises(OrderOwnerError):
        owner.submit_physical(order, marks={order.symbol: 100}, at=AT)
    assert not owner.session.submitted
    assert not owner._known_orders
    assert not owner._reserved_margins
    assert order.order_id not in owner._oms._orders
    assert context.ledger.entries() == ledger_before


@pytest.mark.parametrize("cash_hold", [-1, float("nan"), float("inf")])
def test_invalid_custom_cash_hold_is_refused_without_mutation(cash_hold):
    module = import_module("joseph_mini.experimental.hard_risk")
    from datetime import date
    from types import SimpleNamespace

    from cost_stub import Costs
    from test_margin_release_points import A, engine_bar

    from joseph_mini.oms import OrderOwnerError

    class InvalidPolicy(module.DefaultHardRiskPolicy):
        def review_execution(self, *args, **kwargs):
            return module.ExecutionReview("keep", cash_hold=cash_hold)

    owner = module.ExperimentalMiniReferenceOrderOwner(
        session=_recording_session_with_estimates(Costs(multiplier=1)), hard_risk=InvalidPolicy()
    )
    order = Order(
        order_id="pending-cash-hold",
        timestamp=AT,
        symbol=A,
        side="BUY",
        offset="OPEN",
        order_type="MARKET",
        quantity=4,
    )
    owner._oms.submit(order)
    owner._oms.accept(order.order_id)
    owner._known_orders[order.order_id] = order
    owner._cash_holds[order.order_id] = 40.0
    owner._held_orders[order.order_id] = (
        order,
        engine_bar(2, "15:00", A, 10),
        (date(2025, 1, 2), 0),
    )
    day = SimpleNamespace(
        trading_date=date(2025, 1, 3),
        ledger=SimpleNamespace(balance=lambda: 100.0),
        latest_bars={A: engine_bar(3, "15:00", A, 10)},
        multipliers={A: 1.0},
        fill_rates={A: 0.0},
        integer_lots=True,
        leverage_limit=None,
        margin_basis="gross",
        cost_inputs=Costs(multiplier=1),
        cost=lambda symbol, at: Costs(multiplier=1).cost(symbol, at.date(), at),
        actions=[],
    )

    with pytest.raises(OrderOwnerError):
        owner._recheck_funded_orders(day)
    assert owner._cash_holds == {order.order_id: 40.0}
    assert day.actions == []
    assert owner.session.cancelled == []


def _recording_session_with_estimates(costs):
    from joseph_trading_gw_bar import BarGateway

    session = _RecordingSession()
    gateway = BarGateway(object(), cost_inputs=costs, fill_timing="same_close")
    session.snapshot_estimates = gateway.snapshot_estimates
    return session


def test_counting_session_forwards_estimation_without_order_side_effects():
    from cost_stub import Costs
    from gateway_stub import bar_session

    from joseph_mini.trading.day_engine import TradingDayEngine

    session, feed = bar_session(cost_inputs=Costs(multiplier=1), bar_class="daily")
    host = TradingDayEngine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0,
        cost_inputs=Costs(multiplier=1),
        gateway=session,
        feed=feed,
        order_owner="mini-reference",
        integer_lots=True,
    )

    snapshot = host.order_owner.session.snapshot_estimates(
        symbols=frozenset({"SSE.A"}), trading_day=AT.date(), at=AT
    )

    assert snapshot.cost("SSE.A", AT).multiplier == 1
    assert host._session_counter.calls == 0
    assert host._session_counter.reports_seen == 0
    assert list(session.reports()) == []


def _snapshot_owner(costs):
    from types import SimpleNamespace

    from joseph_trading_gw_bar import BarGateway

    gateway = BarGateway(object(), cost_inputs=costs, fill_timing="same_close")
    owner = SimpleNamespace(session=SimpleNamespace(snapshot_estimates=gateway.snapshot_estimates))
    day = SimpleNamespace(
        trading_date=AT.date(),
        integer_lots=True,
        leverage_limit=None,
        margin_basis="gross",
        multipliers={"SSE.A": 1.0},
        fill_rates={"SSE.A": 0.0},
        cost=lambda symbol, at: None,
    )
    return owner, day


@pytest.mark.parametrize("return_none", [False, True])
def test_live_only_custom_session_cannot_silently_use_raw_estimates(return_none):
    from types import SimpleNamespace

    from joseph_mini.oms import OrderOwnerError
    from joseph_mini.trading.reference_owner import _OwnerRiskEconomics

    session = SimpleNamespace(
        estimate_execution_price=lambda **kwargs: 99.0,
        estimate_opening_fee=lambda **kwargs: 9.0,
    )
    if return_none:
        session.snapshot_estimates = lambda **kwargs: None
    owner, day = _snapshot_owner(SimpleNamespace())
    owner.session = session

    with pytest.raises(OrderOwnerError, match="snapshot"):
        _OwnerRiskEconomics(owner, day, AT)


def test_purchase_cost_uses_the_snapshots_decimal_context():
    from decimal import Inexact, getcontext

    from joseph_dal.execution_costs import CostRecord

    from joseph_mini.trading.reference_owner import _OwnerRiskEconomics

    class Costs:
        def cost(self, symbol, trading_day, at):
            return CostRecord(symbol, trading_day, at, 0.001, 2, 1)

    owner, day = _snapshot_owner(Costs())
    context = getcontext()
    original = context.prec, context.rounding, dict(context.traps)
    try:
        context.prec = 28
        snapshot = _OwnerRiskEconomics(owner, day, AT)
        expected = snapshot.purchase_cost("SSE.A", 106.05, 0.987654321, AT)
        context.prec = 6
        context.traps[Inexact] = True

        assert snapshot.purchase_cost("SSE.A", 106.05, 0.987654321, AT) == expected
    finally:
        context.prec, context.rounding = original[:2]
        context.traps.update(original[2])


def test_raw_snapshot_cost_is_detached_from_caller_mutation():
    from dataclasses import replace
    from types import SimpleNamespace

    from joseph_mini.trading.reference_owner import _RawEstimationSnapshot

    record = SimpleNamespace(
        symbol="SSE.A",
        trading_date=AT.date(),
        known_at=AT,
        rate=0.001,
        fixed_per_lot=2,
        multiplier=1,
        close_rate=None,
        close_today_rate=None,
        close_fixed_per_lot=None,
        close_today_fixed_per_lot=None,
    )
    day = SimpleNamespace(
        trading_date=AT.date(), multipliers={"SSE.A": 1}, cost=lambda symbol, at: record
    )
    snapshot = _RawEstimationSnapshot(day, AT)
    config = snapshot.cost("SSE.A", AT)
    with pytest.raises((AttributeError, TypeError)):
        config.fixed_per_lot = 999

    assert snapshot.cost("SSE.A", AT).fixed_per_lot == 2
    with pytest.raises(ValueError, match="scope"):
        snapshot.estimate_fee(replace(config, fixed_per_lot=999), AT, 10, 1)


def test_actual_purchase_review_preserves_other_reservations():
    from datetime import date
    from types import SimpleNamespace

    from cost_stub import Costs
    from test_margin_release_points import A, engine_bar

    module = import_module("joseph_mini.experimental.hard_risk")
    owner = module.ExperimentalMiniReferenceOrderOwner(
        session=_recording_session_with_estimates(Costs(multiplier=1))
    )
    day = SimpleNamespace(
        funded=True,
        trading_date=date(2025, 1, 3),
        ledger=SimpleNamespace(balance=lambda: 100.0),
        multipliers={A: 1.0},
        fill_rates={A: 0.0},
        integer_lots=True,
        leverage_limit=None,
        margin_basis="gross",
        cost_inputs=Costs(multiplier=1),
        cost=lambda symbol, at: Costs(multiplier=1).cost(symbol, at.date(), at),
        actions=[],
    )
    owner._day = day
    for index in range(2):
        order = Order(
            order_id=str(index),
            timestamp=AT,
            symbol=A,
            side="BUY",
            offset="OPEN",
            order_type="MARKET",
            quantity=4,
        )
        owner._known_orders[order.order_id] = order
        owner._cash_holds[order.order_id] = 40.0
        owner._held_orders[order.order_id] = (
            order,
            engine_bar(2, "15:00", A, 10),
            (date(2025, 1, 2), index),
        )
    assert owner.review_purchase(order_id="0", at=AT, price=12.5, quantity=4, fee=0) is None
    assert owner.review_purchase(order_id="0", at=AT, price=15, quantity=4, fee=1) == (
        "insufficient cash at execution"
    )
    assert day.actions[-1].reason == "insufficient cash at execution"


def test_streamed_fill_releases_hold_before_next_review(monkeypatch):
    from datetime import date

    from joseph_api.execution import ExecutionReportKind
    from test_gateway_pricing import WholeLots, engine_bar, funded_engine

    a, b = "SSE.510050", "SSE.512100"
    host = funded_engine(100, fill_timing="next_close")
    session = host._session_counter._session
    original_bind = session.bind_fill_economics
    original_reports = session.reports
    native_review = getattr(session, "supports_purchase_review", lambda: False)() is True
    current = {}
    seen = []

    def bind(resolver):
        current["resolver"] = resolver
        return original_bind(resolver)

    def reports():
        for report in original_reports():
            if report.kind is ExecutionReportKind.FILL:
                owner = host.order_owner
                seen.append((owner._day.ledger.balance(), dict(owner._cash_holds)))
                if not native_review:
                    assert (
                        current["resolver"].review_purchase(
                            order_id=report.order_id,
                            at=report.venue_clock,
                            price=report.price,
                            quantity=report.quantity,
                            fee=report.fee,
                        )
                        is None
                    )
                # Deliberately inject a duplicate fill report.
                yield report
            yield report

    monkeypatch.setattr(session, "bind_fill_economics", bind)
    monkeypatch.setattr(session, "supports_purchase_review", lambda: True, raising=False)
    monkeypatch.setattr(session, "reports", reports)

    def run(day, price, targets):
        prices = {a: price, b: price}
        bars = {symbol: engine_bar(day, "15:00", symbol, price) for symbol in prices}
        return host.replay_batch_day(
            trading_date=date(2025, 1, day),
            settlement_timestamp=datetime(2025, 1, day, 15),
            settlement_price=prices,
            margin_rates=dict.fromkeys(prices, 0),
            opportunities=[
                (symbol, weight, {symbol}, {symbol: bars[symbol]}) for symbol, weight in targets
            ],
            contract_bars=[bars],
            next_open=False,
            next_close=True,
            funded=True,
            sizer=WholeLots(),
            lot_size=1,
        )

    run(2, 10, [(a, 0.4), (b, 0.4)])
    result = run(3, 12.5, [])
    assert [cash for cash, _ in seen] == [100, 50]
    assert [list(holds.values()) for _, holds in seen] == [[40, 40], [40]]
    assert len(result.fills) == 2
    assert result.cash == 0
    assert not host.order_owner._cash_holds
