"""Exercise post-settlement margin changes against a real engine and gateway."""

from datetime import date, datetime
from types import SimpleNamespace

import pytest
from cost_stub import Costs
from gateway_stub import gateway_engine
from test_margin_release_points import engine_bar

from joseph_mini.batch_replay import EngineDay, ReplayDay, ReplayScheduler
from joseph_mini.batch_results import _account_results
from joseph_mini.trading import day_engine

LONG = "CFFEX.IF2502"
SHORT = "CFFEX.IC2502"
COMMODITY = "SHFE.rb2502"


@pytest.mark.parametrize(
    "case", ["index", "late_mixed_deficit", "early_mixed_deficit", "mixed_funded"]
)
def test_settled_account_and_post_publication_margin(case, monkeypatch):
    # The seed orders really fill before this test reaches the decision day.
    from joseph_mini.trading._settled import _SettledDecision

    early_mixed = case == "early_mixed_deficit"
    initial_capital = 150 if case in {"early_mixed_deficit", "mixed_funded"} else 90
    host = gateway_engine(
        initial_capital=initial_capital,
        multiplier=1,
        margin_rate=1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={"fill_timing": "next_open", "commission_bp": 0},
    )
    symbols = (LONG, SHORT, COMMODITY) if early_mixed else (LONG, SHORT)
    prices = {LONG: 60, SHORT: 60, COMMODITY: 1}
    decision = {s: engine_bar(2, "10:00", s, prices[s]) for s in symbols}
    opening = {s: engine_bar(2, "11:00", s, prices[s]) for s in symbols}
    targets = [(LONG, 1, {LONG}, decision), (SHORT, -1, {SHORT}, decision)]
    if early_mixed:
        targets.append((COMMODITY, 1, {COMMODITY}, decision))
    seed = host.replay_target_day(
        trading_date=date(2025, 1, 2),
        opportunities=targets,
        contract_bars=[opening],
        settlement_price={s: prices[s] for s in symbols},
        margin_rates=dict.fromkeys(symbols, 1),
        settlement_timestamp=datetime(2025, 1, 2, 17),
        next_open=True,
    )
    assert {fill.symbol for fill in seed.fills} == set(symbols)
    if not early_mixed:
        assert seed.margin_basis == "cffex_index_larger_side" and seed.account_margin == 60

    events = []
    original = day_engine.settle_day

    def settle(*args, **kwargs):
        result = original(*args, **kwargs)
        events.append("settled")
        return result

    monkeypatch.setattr(day_engine, "settle_day", settle)
    stamp = datetime(2025, 1, 3, 18)
    mark = engine_bar(3, "15:00", COMMODITY, 1)

    def resolve(account):
        events.append("publish")
        assert account.net_equity == (150 if case == "mixed_funded" else 90)
        assert account.occupied_margin == 60
        if case == "index":
            return ReplayDay([], {}, {}, {}, datetime(2025, 1, 3, 17))
        return ReplayDay(
            [(COMMODITY, 1, {COMMODITY}, {COMMODITY: mark})],
            {COMMODITY: 1},
            {COMMODITY: 1},
            {COMMODITY: 1},
            datetime(2025, 1, 3, 17),
            decision_times=(stamp,),
            post_settlement_margin_rates={COMMODITY: 1},
        )

    callback = _SettledDecision(resolve)
    base = ReplayDay(
        [],
        {s: prices[s] for s in symbols},
        dict.fromkeys(symbols, 1),
        dict.fromkeys(symbols, 1),
        datetime(2025, 1, 3, 17),
    )
    scheduler = ReplayScheduler(host, dict.fromkeys(symbols, 1), dict.fromkeys(symbols, 1))
    request = EngineDay(
        date(2025, 1, 3),
        base,
        False,
        next_open=True,
        decision_bars_to_feed=False,
        admission_day=date(2025, 1, 6),
        remaining_margin_rate=lambda symbol: 1,
        post_settlement_decision_times=(stamp,),
        on_settled=callback,
        portfolio_transfer=-60 if early_mixed else 0,
    )
    if case in {"late_mixed_deficit", "early_mixed_deficit"}:
        with pytest.raises(ValueError, match="deficit"):
            scheduler.run_day(request)
        assert "publish" not in events if early_mixed else events == ["settled", "publish"]
        assert not host.unfinished_contracts
        return
    admission_available = []
    available = host.order_owner.settled_available_funds

    def track_available(at):
        value = available(at)
        admission_available.append(value)
        return value

    monkeypatch.setattr(host.order_owner, "settled_available_funds", track_available)
    result = scheduler.run_day(request)
    assert events == ["settled", "publish"]
    assert result.fills == ()
    if case == "index":
        assert result.account_margin == 60 and not host.unfinished_contracts
        return
    assert result.margin_basis == "cffex_index_larger_side"
    assert result.account_margin == 60
    assert 30 in admission_available  # T uses 120 collateral against equity 150.
    config = SimpleNamespace(
        accounts=[SimpleNamespace(id="main", initial_capital=150)],
        strategies=[SimpleNamespace(id="s", account="main")],
    )
    daily = {
        "s": [
            {
                "trading_date": date(2025, 1, 3),
                "settlement_timestamp": result.settlement_timestamp,
                "funded": 150,
                "equity": result.capital,
                "account_margin": result.account_margin,
                "available_cash": result.available_cash,
                "fees": 0,
                "fill_count": 0,
                "margin_basis": result.margin_basis,
            }
        ]
    }
    account = _account_results(config, daily)["account_daily"][0]
    assert account["margin"] == 60 and account["available"] == 90
    assert host.unfinished_contracts == {COMMODITY}
    next_day = host.replay_batch_day(
        trading_date=date(2025, 1, 6),
        opportunities=[],
        contract_bars=[{COMMODITY: engine_bar(6, "09:30", COMMODITY, 1)}],
        settlement_price={LONG: 60, SHORT: 60, COMMODITY: 1},
        margin_rates={LONG: 1, SHORT: 1, COMMODITY: 1},
        settlement_timestamp=datetime(2025, 1, 6, 17),
        next_open=True,
        decision_bars_to_feed=False,
    )
    assert any(fill.symbol == COMMODITY and fill.fill_quantity == 1 for fill in next_day.fills)
    assert next_day.margin_basis == "gross" and next_day.account_margin == 121


def test_no_update_retains_working_order_and_frozen_margin():
    from joseph_mini.trading._settled import _SettledDecision

    host = gateway_engine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={"fill_timing": "next_open", "participation": 1},
    )
    mark = engine_bar(2, "15:00", LONG, 100)
    host.replay_batch_day(
        trading_date=date(2025, 1, 2),
        opportunities=[(LONG, 2, {LONG}, {LONG: mark})],
        contract_bars=[],
        settlement_price={LONG: 100},
        margin_rates={LONG: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 17),
        next_open=True,
        decision_bars_to_feed=False,
        post_settlement_decision_times=[datetime(2025, 1, 2, 18)],
    )
    order_id = host.order_owner.working_orders()[0].order_id
    snapshots = []

    def resolve(account):
        snapshots.append(account)
        return ReplayDay([], {}, {}, {}, datetime(2025, 1, 3, 17))

    plan = ReplayDay([], {LONG: 100}, {LONG: 0.1}, {LONG: 1}, datetime(2025, 1, 3, 17))
    result = ReplayScheduler(host, {LONG: 1}, {LONG: 0.1}).run_day(
        EngineDay(
            date(2025, 1, 3),
            plan,
            False,
            next_open=True,
            decision_bars_to_feed=False,
            admission_day=date(2025, 1, 6),
            remaining_margin_rate=lambda symbol: 0.1,
            post_settlement_decision_times=(datetime(2025, 1, 3, 18),),
            on_settled=_SettledDecision(resolve),
            contract_bars=[],
        )
    )
    assert len(snapshots) == 1
    account = snapshots[0]
    assert account.pending_orders[0].order_id == order_id
    assert account.pending_orders[0].filled_quantity == 0
    assert account.frozen_margin == 20 and account.available_funds == 980
    assert [order.order_id for order in host.order_owner.working_orders()] == [order_id]
    assert result.fills == () and result.positions == ()


@pytest.mark.parametrize("capital,pending_cancel", [(100, False), (30, False), (30, True)])
def test_next_open_revalues_working_order_before_publication(capital, pending_cancel, monkeypatch):
    from joseph_mini.trading._settled import _SettledDecision

    host = gateway_engine(
        initial_capital=capital,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={"fill_timing": "next_open", "participation": 1},
    )
    mark = engine_bar(2, "15:00", LONG, 100)
    first = host.replay_batch_day(
        trading_date=date(2025, 1, 2),
        opportunities=[(LONG, 2, {LONG}, {LONG: mark})],
        contract_bars=[],
        settlement_price={LONG: 100},
        margin_rates={LONG: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 17),
        next_open=True,
        decision_bars_to_feed=False,
        post_settlement_decision_times=[datetime(2025, 1, 2, 18)],
    )
    assert first.account_margin == 0
    order_id = host.order_owner.working_orders()[0].order_id
    if pending_cancel:
        # The venue has not confirmed the cancellation, so the hold remains live.
        monkeypatch.setattr(host.order_owner.session, "cancel", lambda order_id: None)
        host.order_owner.cancel_order(order_id, reason="test", at=datetime(2025, 1, 3, 16))
        assert order_id in host.order_owner.pending_cancellations()
    snapshots = []

    def resolve(account):
        snapshots.append(account)
        return ReplayDay([], {}, {}, {}, datetime(2025, 1, 3, 17))

    plan = ReplayDay([], {LONG: 100}, {LONG: 0.1}, {LONG: 1}, datetime(2025, 1, 3, 17))
    request = EngineDay(
        date(2025, 1, 3),
        plan,
        False,
        next_open=True,
        decision_bars_to_feed=False,
        admission_day=date(2025, 1, 6),
        remaining_margin_rate=lambda symbol: 0.2,
        post_settlement_decision_times=(datetime(2025, 1, 3, 18),),
        on_settled=_SettledDecision(resolve),
        contract_bars=[],
    )
    scheduler = ReplayScheduler(host, {LONG: 1}, {LONG: 0.1})
    if capital == 30 and not pending_cancel:
        with pytest.raises(ValueError, match="deficit"):
            scheduler.run_day(request)
        assert snapshots == []
        return
    result = scheduler.run_day(request)
    assert result.account_margin == 0 and result.fills == ()
    assert len(snapshots) == 1
    assert snapshots[0].frozen_margin == (20 if pending_cancel else 40)
    assert snapshots[0].available_funds == (10 if pending_cancel else 60)
    if pending_cancel:
        assert snapshots[0].pending_cancellations == (order_id,)
    assert snapshots[0].pending_orders[0].order_id == order_id
    next_day = host.replay_batch_day(
        trading_date=date(2025, 1, 6),
        opportunities=[],
        contract_bars=[] if pending_cancel else [{LONG: engine_bar(6, "09:30", LONG, 100)}],
        settlement_price={LONG: 100},
        margin_rates={LONG: 0.2},
        settlement_timestamp=datetime(2025, 1, 6, 17),
        next_open=True,
        decision_bars_to_feed=False,
    )
    assert sum(fill.fill_quantity for fill in next_day.fills) == (0 if pending_cancel else 2)
    assert next_day.account_margin == (0 if pending_cancel else 40)
