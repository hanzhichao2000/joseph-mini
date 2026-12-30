from datetime import timedelta

import pytest
from joseph_dal.execution_costs import CostRecord
from test_intraday_driver import (
    START,
    SYMBOL,
    CheckedOwner,
    FrozenTickCosts,
    TickSessionFactory,
    declare_owner,
    make_engine,
    terms,
)

from joseph_mini.oms import host
from joseph_mini.trading import day_engine
from joseph_mini.trading.frozen_fees import FrozenFeeBinding
from joseph_mini.trading.gateway_feed import GatewayFeed


def binding():
    costs = FrozenTickCosts()
    costs.window_end = START + timedelta(seconds=2)
    factory = TickSessionFactory(costs)
    bound = FrozenFeeBinding(factory, costs, start=START, end=START + timedelta(seconds=2))
    return bound, costs, factory


def test_frozen_window_and_records_are_checked_without_opening_factory():
    bound, costs, factory = binding()
    assert factory.created == []
    item = costs.cost(SYMBOL, START.date(), START)
    bound.verify_record(SYMBOL, START.date(), START, item)
    tomorrow = START + timedelta(days=1)
    bound.verify_record(SYMBOL, tomorrow.date(), START, costs.cost(SYMBOL, tomorrow.date(), START))
    assert factory.created == []
    costs.revision = "different"
    with pytest.raises(ValueError, match="revision"):
        bound.verify(START)


@pytest.mark.parametrize(
    "field,value",
    [
        ("known_at", START + timedelta(seconds=1)),
        ("rate", 0.001),
        ("close_rate", None),
        ("close_today_rate", 0.1),
        ("fixed_per_lot", 0.001),
        ("close_fixed_per_lot", -1),
        ("close_today_fixed_per_lot", None),
        ("multiplier", 0),
    ],
)
def test_invalid_fee_fields_fail_closed(field, value):
    bound, costs, _ = binding()
    item = costs.cost(SYMBOL, START.date(), START)
    changed = {name: getattr(item, name) for name in item.__dataclass_fields__}
    changed[field] = value
    with pytest.raises(ValueError):
        bound.verify_record(SYMBOL, START.date(), START, CostRecord(**changed))


def test_fees_and_multiplier_must_match_across_days():
    bound, costs, _ = binding()
    item = costs.cost(SYMBOL, START.date(), START)
    bound.verify_record(SYMBOL, START.date(), START, item)
    tomorrow = START + timedelta(days=1)
    changed = CostRecord(
        SYMBOL,
        tomorrow.date(),
        costs.window_start,
        0,
        3,
        1,
        close_rate=0,
        close_today_rate=0,
        close_fixed_per_lot=2,
        close_today_fixed_per_lot=2,
    )
    with pytest.raises(ValueError, match="changed"):
        bound.verify_record(SYMBOL, tomorrow.date(), START, changed)


def test_factory_and_inputs_identity_are_checked_before_opening():
    costs = FrozenTickCosts()
    factory = TickSessionFactory(FrozenTickCosts())
    with pytest.raises(ValueError, match="identity"):
        FrozenFeeBinding(factory, costs, start=START, end=START + timedelta(seconds=1))
    assert factory.created == []
    factory = TickSessionFactory(costs)
    with pytest.raises(ValueError, match="window"):
        FrozenFeeBinding(factory, costs, start=START, end=costs.window_end + timedelta(seconds=1))
    assert factory.created == []


def test_missing_cost_method_is_rejected_before_opening():
    costs = FrozenTickCosts()
    costs.cost = None
    factory = TickSessionFactory(costs)
    with pytest.raises(ValueError, match="window"):
        FrozenFeeBinding(factory, costs, start=START, end=START + timedelta(seconds=1))
    assert factory.created == []


def test_fee_revision_and_window_are_in_projection(monkeypatch):
    engine, _ = make_engine(monkeypatch)
    end = START + timedelta(seconds=1)
    projections = []

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(SYMBOL, 100, source_time=START, at=end)
        port.advance(until=end)
        port.reconcile(end)
        projections.append(engine.order_owner.view.risk_projection(end))
        port.step(end)
        port.finish(end)

    engine.replay_day(
        trading_date=START.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=end,
        margin_rates={SYMBOL: 0.1},
        intraday_driver=driver,
        intraday_start=START,
        intraday_symbols=(SYMBOL,),
        intraday_final_window=True,
    )
    assert projections[0].fee_revision == "fee-r1"
    assert projections[0].fee_window_start == engine._cost_inputs.window_start
    assert projections[0].fee_window_end == engine._cost_inputs.window_end


def test_fee_revision_change_blocks_advance_and_poison_day(monkeypatch):
    engine, gateway = make_engine(monkeypatch)
    end = START + timedelta(seconds=1)

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(SYMBOL, 100, source_time=START, at=end)
        engine._cost_inputs.revision = "changed"
        port.advance(until=end)

    with pytest.raises(ValueError, match="revision"):
        engine.replay_day(
            trading_date=START.date(),
            events=[],
            settlement_price={SYMBOL: 100},
            settlement_timestamp=end,
            margin_rates={SYMBOL: 0.1},
            intraday_driver=driver,
            intraday_start=START,
            intraday_symbols=(SYMBOL,),
            intraday_final_window=True,
        )
    assert gateway.calls == []
    assert engine._failed and engine._session_counter._risk_failed


def test_factory_fee_source_swap_blocks_advance(monkeypatch):
    engine, gateway = make_engine(monkeypatch)
    end = START + timedelta(seconds=1)

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(SYMBOL, 100, source_time=START, at=end)
        engine._session_counter._fee_binding._factory.cost_inputs = FrozenTickCosts()
        port.advance(until=end)

    with pytest.raises(ValueError, match="identity"):
        engine.replay_day(
            trading_date=START.date(),
            events=[],
            settlement_price={SYMBOL: 100},
            settlement_timestamp=end,
            margin_rates={SYMBOL: 0.1},
            intraday_driver=driver,
            intraday_start=START,
            intraday_symbols=(SYMBOL,),
            intraday_final_window=True,
        )
    assert gateway.calls == []
    assert engine._failed and engine._session_counter._risk_failed


def test_owner_preflight_rejects_before_checked_source_opens(monkeypatch):
    declare_owner(monkeypatch)
    costs = FrozenTickCosts()
    factory = TickSessionFactory(costs)
    monkeypatch.setattr(CheckedOwner, "admitted_gateways", ("other",))
    with pytest.raises(host.OrderOwnerRefused, match="capability or gateway"):
        day_engine.TradingDayEngine(
            initial_capital=1000,
            multiplier=1,
            margin_rate=0.1,
            cost_inputs=costs,
            checked_session_factory=factory,
            checked_window_start=START,
            checked_window_end=START + timedelta(seconds=1),
            checked_gateway_id="synthetic-checked",
            feed=GatewayFeed(),
            route=False,
            account_id="account",
            order_owner="synthetic-checked-owner",
            owner_policy={"coherent_risk_terms": terms()},
        )
    assert factory.created == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("owner_id", "other"),
        ("features", ("bar",)),
        ("batch_features", ()),
        ("batch_features", ("direct-quantity",)),
        ("batch_features", ("tick",)),
        ("coherent_risk", False),
        ("dispatch_guard", None),
        ("reconcile_reports", None),
        ("checkpoint", None),
    ],
)
def test_missing_owner_declarations_refuse_before_source(monkeypatch, field, value):
    declare_owner(monkeypatch)
    costs = FrozenTickCosts()
    factory = TickSessionFactory(costs)
    monkeypatch.setattr(CheckedOwner, field, value)
    with pytest.raises((host.OrderOwnerError, host.OrderOwnerRefused)):
        day_engine.TradingDayEngine(
            initial_capital=1000,
            multiplier=1,
            margin_rate=0.1,
            cost_inputs=costs,
            checked_session_factory=factory,
            checked_window_start=START,
            checked_window_end=START + timedelta(seconds=1),
            checked_gateway_id="synthetic-checked",
            feed=GatewayFeed(),
            route=False,
            account_id="account",
            order_owner="synthetic-checked-owner",
            owner_policy={"coherent_risk_terms": terms()},
        )
    assert factory.created == []


def test_preflight_factory_is_fixed_for_owner_construction(monkeypatch):
    class FactoryOwner(CheckedOwner):
        def __init__(self, *, session, planner, policy):
            super().__init__(session)
            assert policy["coherent_risk_terms"]["account_id"] == "account"

    calls = []

    def discover():
        calls.append("discovered")
        return {"synthetic-checked-owner": FactoryOwner} if len(calls) == 1 else {}

    monkeypatch.setattr(host, "discover_order_owners", discover)
    costs = FrozenTickCosts()
    factory = TickSessionFactory(costs)
    engine = day_engine.TradingDayEngine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=costs,
        checked_session_factory=factory,
        checked_window_start=START,
        checked_window_end=START + timedelta(seconds=1),
        checked_gateway_id="synthetic-checked",
        feed=GatewayFeed(),
        route=False,
        account_id="account",
        order_owner="synthetic-checked-owner",
        owner_policy={"coherent_risk_terms": terms()},
    )
    assert isinstance(engine.order_owner, FactoryOwner)
    assert calls == ["discovered"]
    assert len(factory.created) == 1


def test_fractional_cent_rejected_even_with_low_decimal_precision():
    from dataclasses import replace
    from decimal import localcontext

    bound, costs, _ = binding()
    record = replace(costs.cost(SYMBOL, START.date(), START), fixed_per_lot=2.001)
    with localcontext() as context:
        context.prec = 2
        with pytest.raises(ValueError, match="whole cents"):
            bound.verify_record(SYMBOL, START.date(), START, record)


def test_shorter_host_window_is_refused_before_factory(monkeypatch):
    declare_owner(monkeypatch)
    costs = FrozenTickCosts()
    factory = TickSessionFactory(costs)
    with pytest.raises(ValueError, match="identity or window"):
        day_engine.TradingDayEngine(
            initial_capital=1000,
            multiplier=1,
            margin_rate=0.1,
            cost_inputs=costs,
            checked_session_factory=factory,
            checked_window_start=START,
            checked_window_end=START,
            checked_gateway_id="synthetic-checked",
            feed=GatewayFeed(),
            route=False,
            account_id="account",
            order_owner="synthetic-checked-owner",
            owner_policy={"coherent_risk_terms": terms()},
        )
    assert factory.created == []


def test_owner_mutates_factory_declaration_before_source_opens(monkeypatch):
    class MutatingOwner(CheckedOwner):
        def __init__(self, *, session, planner, policy):
            super().__init__(session)
            type(self).admitted_gateways = ("foreign",)

    monkeypatch.setattr(
        host, "discover_order_owners", lambda: {MutatingOwner.owner_id: MutatingOwner}
    )
    costs = FrozenTickCosts()
    factory = TickSessionFactory(costs)
    with pytest.raises(host.OrderOwnerRefused, match="differs"):
        day_engine.TradingDayEngine(
            initial_capital=1000,
            multiplier=1,
            margin_rate=0.1,
            cost_inputs=costs,
            checked_session_factory=factory,
            checked_window_start=START,
            checked_window_end=START + timedelta(seconds=1),
            checked_gateway_id="synthetic-checked",
            feed=GatewayFeed(),
            route=False,
            account_id="account",
            order_owner=MutatingOwner.owner_id,
            owner_policy={"coherent_risk_terms": terms()},
        )
    assert factory.created == []
