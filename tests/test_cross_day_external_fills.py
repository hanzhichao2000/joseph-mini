from copy import deepcopy
from datetime import datetime

import joseph_exec
import pytest
from joseph_api.execution import ExecutionReport
from oms_test_owner import ContractTestOwner
from test_batch_next_open import engine_bar
from test_execution_routing import make_recording_engine

from joseph_mini.oms.protocols import OrderPlacement, StepResult
from joseph_mini.trading import day_engine


@pytest.fixture
def carried_engine(monkeypatch):
    symbol = "CFFEX.IF2502"
    processed = []

    class Split:
        algo_id = "overnight"
        capabilities = ()
        features = ("split",)
        owner_needs = ("stepping",)

        def on_order(self, order, context):
            c = order.command
            context.sink.submit(
                joseph_exec.ChildOrder(
                    symbol=c.symbol,
                    side=c.side,
                    offset=c.offset,
                    type="LIMIT",
                    quantity=5,
                    price=1,
                    timing=c.timing,
                    as_of=c.as_of,
                    after=c.after,
                    order_id="carried",
                    logical_order_id=c.order_id,
                )
            )

    class Owner(ContractTestOwner):
        def step(self, *, at, marks, window_end=False):
            if "carried" in self.physical and at.day not in getattr(self, "filled_days", set()):
                self.filled_days = getattr(self, "filled_days", set()) | {at.day}
                quantity, price = (2, 100) if at.day == 2 else (3, 110)
                fill_days = getattr(self, "fill_days", {2, 3})
                placement_days = getattr(self, "placement_days", {2})
                report = None
                if at.day in fill_days:
                    processed.append((at.day, quantity))
                    self.physical["carried"].filled += quantity
                    self.positions[symbol] = {
                        "long": float(2 if at.day == 2 else 5),
                        "short": 0.0,
                    }
                    report = ExecutionReport(
                        report_id=f"fill-{at.day}",
                        order_id="carried",
                        kind="fill",
                        gateway_id="NaiveBarGateway",
                        venue_clock=at,
                        trading_day=at.date(),
                        quantity=quantity,
                        price=price,
                        fee=0,
                    )
                placements = (OrderPlacement("carried", at),) if at.day in placement_days else ()
                return StepResult(
                    (), (), () if report is None else (report,), self.snapshot(), placed=placements
                )
            return StepResult(snapshot=self.snapshot())

    monkeypatch.setattr(
        day_engine,
        "open_order_owner",
        lambda name, **kwargs: Owner(
            **kwargs, policy={"margin_per_lot": 1}, features=("bar", "stepping")
        ),
    )
    engine, _ = make_recording_engine(joseph_exec.Execution(Split()))
    return engine, symbol, processed


def replay_target(engine, symbol, bar):
    return engine.replay_target_day(
        trading_date=bar.trading_date,
        opportunities=[(symbol, 5, {symbol}, {symbol: bar})],
        contract_bars=[{symbol: bar}],
        settlement_price={symbol: 100},
        margin_rates={symbol: 1},
        settlement_timestamp=datetime(2025, 1, bar.trading_date.day, 15),
        next_open=True,
    )


def test_external_order_accumulates_fills_across_days(carried_engine):
    engine, symbol, _ = carried_engine
    first, second = engine_bar(2, "10:00", symbol), engine_bar(3, "10:00", symbol)

    first_result = replay_target(engine, symbol, first)
    second_result = replay_target(engine, symbol, second)
    first_order = next(o for o in first_result.orders if o.order_id == "carried")
    order = next(o for o in second_result.orders if o.order_id == "carried")
    assert (first_order.quantity, first_order.filled_quantity, first_order.status) == (
        5,
        2,
        "PARTIAL",
    )
    assert (order.quantity, order.filled_quantity, order.status) == (5, 5, "FILLED")
    assert order.average_fill_price == 106
    assert order.submitted_at == first.timestamp
    assert first_order.placed_at == first.timestamp
    assert order.placed_at == first.timestamp
    assert "carried" not in engine._planner.orders


def test_placement_only_order_preserves_first_day_clock(carried_engine):
    engine, symbol, _ = carried_engine
    engine.order_owner.fill_days = {3}
    first, second = engine_bar(2, "10:00", symbol), engine_bar(3, "10:00", symbol)

    first_result = replay_target(engine, symbol, first)
    second_result = replay_target(engine, symbol, second)

    first_order = next(o for o in first_result.orders if o.order_id == "carried")
    second_order = next(o for o in second_result.orders if o.order_id == "carried")
    assert not first_result.fills
    assert first_order.placed_at == first.timestamp
    assert second_order.placed_at == first.timestamp
    assert (second_order.status, second_order.filled_quantity) == ("PARTIAL", 3)


def test_placement_validation_and_rollback(carried_engine, monkeypatch):
    engine, symbol, _ = carried_engine
    owner = engine.order_owner
    first = engine_bar(2, "10:00", symbol)
    second = engine_bar(3, "10:00", symbol)

    def step_with_placements(placements):
        repeated = StepResult(snapshot=owner.snapshot(), placed=placements)
        responses = iter((StepResult(snapshot=owner.snapshot()), repeated))
        return lambda **kwargs: next(responses, repeated)

    monkeypatch.setattr(
        owner,
        "step",
        step_with_placements(
            (OrderPlacement("carried", first.timestamp), OrderPlacement("carried", first.timestamp))
        ),
    )
    result = replay_target(engine, symbol, first)
    assert next(o for o in result.orders if o.order_id == "carried").placed_at == first.timestamp
    history_before = deepcopy(engine._fill_history)
    owner_before = owner.checkpoint()

    monkeypatch.setattr(
        owner,
        "step",
        step_with_placements((OrderPlacement("carried", second.timestamp),)),
    )
    with pytest.raises(ValueError, match="conflicting placement clock"):
        replay_target(engine, symbol, second)
    assert engine._fill_history == history_before
    assert owner.checkpoint() == owner_before


def test_unknown_placement_is_rejected(carried_engine, monkeypatch):
    engine, symbol, _ = carried_engine
    owner = engine.order_owner
    bar = engine_bar(2, "10:00", symbol)
    monkeypatch.setattr(
        owner,
        "step",
        lambda **kwargs: StepResult(
            snapshot=owner.snapshot(), placed=(OrderPlacement("unknown", bar.timestamp),)
        ),
    )
    with pytest.raises(ValueError, match="without an external order"):
        replay_target(engine, symbol, bar)


@pytest.mark.parametrize("direct", [False, True], ids=["target", "direct"])
def test_failed_day_restores_carried_fill_history(carried_engine, monkeypatch, direct):
    from joseph_mini.trading.models import Order

    engine, symbol, processed = carried_engine
    first, second = engine_bar(2, "10:00", symbol), engine_bar(3, "10:00", symbol)
    replay_target(engine, symbol, first)
    history_before = deepcopy(engine._fill_history)
    planner_before = dict(engine._planner.orders)
    owner_before = engine.order_owner.checkpoint()
    assert history_before["carried"].filled_quantity == 2
    assert "carried" in planner_before

    def fail_settlement(*args, **kwargs):
        assert (3, 3) in processed
        raise RuntimeError("settlement failed")

    monkeypatch.setattr(day_engine, "settle_day", fail_settlement)
    with pytest.raises(RuntimeError, match="settlement failed"):
        if direct:
            order = Order(
                order_id="other",
                timestamp=second.timestamp,
                symbol=symbol,
                side="BUY",
                offset="OPEN",
                quantity=1,
            )
            engine.replay_day(
                trading_date=second.trading_date,
                events=[(order, second)],
                settlement_price={symbol: 100},
                margin_rates={symbol: 1},
                settlement_timestamp=datetime(2025, 1, 3, 15),
            )
        else:
            replay_target(engine, symbol, second)
    assert engine._fill_history == history_before
    assert engine._planner.orders == planner_before
    assert engine.order_owner.checkpoint() == owner_before
