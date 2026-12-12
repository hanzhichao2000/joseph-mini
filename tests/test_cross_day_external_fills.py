from datetime import datetime

import joseph_exec
from joseph_api.execution import ExecutionReport
from oms_test_owner import ContractTestOwner
from test_batch_next_open import engine_bar
from test_execution_routing import make_recording_engine

from joseph_mini.oms.protocols import StepResult
from joseph_mini.trading import day_engine


def test_external_order_accumulates_fills_across_days(monkeypatch):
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
                self.physical["carried"].filled += quantity
                self.positions[symbol] = {"long": float(2 if at.day == 2 else 5), "short": 0.0}
                report = ExecutionReport(
                    report_id=f"fill-{at.day}",
                    order_id="carried",
                    kind="fill",
                    gateway_id="gw-bar",
                    venue_clock=at,
                    trading_day=at.date(),
                    quantity=quantity,
                    price=price,
                    fee=0,
                )
                return StepResult((), (), (report,), self.snapshot())
            return StepResult(snapshot=self.snapshot())

    monkeypatch.setattr(
        day_engine,
        "open_order_owner",
        lambda name, **kwargs: Owner(
            **kwargs, policy={"margin_per_lot": 1}, features=("bar", "stepping")
        ),
    )
    engine, _ = make_recording_engine(joseph_exec.Execution(Split()))
    symbol = "CFFEX.IF2502"
    first, second = engine_bar(2, "10:00", symbol), engine_bar(3, "10:00", symbol)

    def replay(bar):
        return engine.replay_target_day(
            trading_date=bar.trading_date,
            opportunities=[(symbol, 5, {symbol}, {symbol: bar})],
            contract_bars=[{symbol: bar}],
            settlement_price={symbol: 100},
            margin_rates={symbol: 1},
            settlement_timestamp=datetime(2025, 1, bar.trading_date.day, 15),
            next_open=True,
        )

    first_result, second_result = replay(first), replay(second)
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
    assert "carried" not in engine._planner.orders
