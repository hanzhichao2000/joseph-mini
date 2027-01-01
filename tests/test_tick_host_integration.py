"""Optional integration checks for the separately delivered intraday host."""

from dataclasses import replace
from datetime import timedelta
from inspect import signature

import pytest

pytest.importorskip("joseph_mini.trading.intraday_driver")
upstream = pytest.importorskip("test_intraday_driver")

from joseph_api.execution import PhysicalOrder

from joseph_mini.batch_tick_day import drive_tick_day
from joseph_mini.oms.run_clock import RunClockQueue

pytestmark = pytest.mark.skipif(
    "after_ticks" not in signature(RunClockQueue.drain).parameters,
    reason="requires watermarked tick group hooks",
)


def queue_for(*clocks, end):
    queue = RunClockQueue(watermarked=True)
    for sequence, at in enumerate(clocks):
        queue.push(at, "tick", sequence, upstream.SYMBOL)
    queue.advance_watermark(end)
    return queue


def order(order_id, at):
    return PhysicalOrder(
        order_id=order_id,
        symbol=upstream.SYMBOL,
        side="BUY",
        offset="OPEN",
        type="MARKET",
        quantity=1,
        as_of=at,
        logical_order_id=None,
        deadline=None,
    )


def engine_with_costs(monkeypatch, *, window_end):
    return upstream.research_engine(monkeypatch, window_end=window_end)


IM_A, IM_B = "CFFEX.IM2602", "CFFEX.IM2603"


def im_days():
    """Keep the two admitted day fixtures' event order with research contracts."""
    from test_batch_tick_memory import A
    from test_batch_tick_window import plans

    def remap(cell, row):
        symbol = IM_A if row["symbol"] == A else IM_B
        return replace(cell, symbol=symbol), {**row, "symbol": symbol}

    for plan, pin in zip(
        plans(),
        (
            "ab818b2068582e6f4d926347af92792b427f95f4102490401421ffebce9532f9",
            "6e17b058b54da75501414522bdb76d860e8f91c5a0fb5d7efcc6f9498368c940",
        ),
        strict=True,
    ):
        plan.source.mutate = remap
        yield replace(
            plan,
            identity=replace(plan.identity, symbols=frozenset((IM_A, IM_B)), revision=pin),
        )


def declare_synthetic_owner(monkeypatch):
    from joseph_mini.oms import host

    class SyntheticOwner(upstream.CheckedOwner):
        admitted_gateways = ("synthetic",)

        def __init__(self, *, session, planner=None, policy=None):
            super().__init__(session)

    monkeypatch.setattr(
        host, "discover_order_owners", lambda: {"synthetic-checked-owner": SyntheticOwner}
    )


def replay(engine, queue, *, start, end, final, decide):
    def driver(port):
        drive_tick_day(
            queue,
            port=port,
            start=start,
            end=end,
            final_window=final,
            mark_for=lambda event: (event.payload, 100.0, event.clock, "100/1"),
            decide=decide,
        )

    return engine.replay_day(
        trading_date=start.date(),
        events=[],
        settlement_price={upstream.SYMBOL: 100},
        settlement_timestamp=end,
        margin_rates={upstream.SYMBOL: 0.1},
        intraday_driver=driver,
        intraday_start=start,
        intraday_symbols=(upstream.SYMBOL,),
        intraday_final_window=final,
    )


@pytest.mark.parametrize("count", [0, 1, 2])
def test_real_host_reconciles_each_intent_and_steps_empty_end(monkeypatch, count):
    start = upstream.START
    end = start + timedelta(seconds=1)
    engine, gateway = engine_with_costs(monkeypatch, window_end=end)
    queue = queue_for(start, end=end)
    seen = []

    def decide(event):
        seen.append(tuple(engine.order_owner.fills))
        return [order(f"order-{i}", event.clock) for i in range(count)]

    result = replay(engine, queue, start=start, end=end, final=True, decide=decide)
    assert seen == [()]
    assert [call[0] for call in gateway.calls] == ["advance"] + ["submit"] * count + [
        "advance",
        "finish",
    ]
    assert engine.order_owner.steps == [start, end]
    assert [fill.fee for fill in result.fills] == ([2] if count else [])


def test_real_host_uses_same_session_across_days(monkeypatch):
    start = upstream.START
    first_end = start + timedelta(seconds=1)
    engine, gateway = engine_with_costs(
        monkeypatch, window_end=start + timedelta(days=1, seconds=1)
    )
    replay(
        engine,
        queue_for(start, end=first_end),
        start=start,
        end=first_end,
        final=False,
        decide=lambda event: [order("order", event.clock)],
    )
    session_id = engine.order_owner.identity
    assert [call[0] for call in gateway.calls].count("finish") == 0
    next_start = start + timedelta(days=1)
    next_end = next_start + timedelta(seconds=1)
    second = replay(
        engine,
        queue_for(end=next_end),
        start=next_start,
        end=next_end,
        final=True,
        decide=lambda event: pytest.fail("empty day invoked strategy"),
    )
    assert engine.order_owner.identity == session_id
    assert second.fills == ()
    assert [call[0] for call in gateway.calls].count("finish") == 1


def test_real_host_rolls_back_day_after_booked_fill_and_later_callback_failure(monkeypatch):
    start = upstream.START
    second = start + timedelta(seconds=1)
    failure = start + timedelta(seconds=2)
    end = start + timedelta(seconds=3)
    engine, gateway = engine_with_costs(monkeypatch, window_end=end)
    seen = []

    def decide(event):
        seen.append(tuple(engine.order_owner.fills))
        if event.clock == start:
            return [order("order", event.clock)]
        if event.clock == failure:
            raise RuntimeError("decision failure")
        return []

    with pytest.raises(RuntimeError, match="decision failure"):
        replay(
            engine,
            queue_for(start, second, failure, end=end),
            start=start,
            end=end,
            final=True,
            decide=decide,
        )
    assert seen == [(), (), ("fill",)]
    assert engine._ledger is None and engine.order_owner.fills == ()
    assert not any(call[0] == "finish" for call in gateway.calls)
    with pytest.raises(ValueError, match="failed day reached"):
        replay(
            engine, queue_for(end=end), start=start, end=end, final=True, decide=lambda event: []
        )


def test_real_host_checked_gateway_and_admitted_memory(monkeypatch):
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from joseph_api.execution import ExecutionReport
    from test_batch_tick_memory import T, encode, trading_day_at

    from joseph_mini.batch_tick_costs import CheckedTickSessionFactory
    from joseph_mini.batch_tick_memory import admit_tick_memory
    from joseph_mini.trading import day_engine
    from joseph_mini.trading.gateway_feed import GatewayFeed

    A, B = IM_A, IM_B
    first = next(im_days())
    admitted = admit_tick_memory(
        first.identity, first.source, encode=encode, trading_day_at=trading_day_at
    )
    queue = admitted.schedule()
    queue.close_input()
    end = T + timedelta(seconds=1)

    class Plugin:
        gateway_id = "synthetic"

        def __init__(self):
            self.pending = []

        def submit_checked(self, command, *, submitted_at):
            pass

        def cancel_checked(self, order_id, *, reason, cancelled_at):
            self.pending.append(
                ExecutionReport(
                    report_id="cancel",
                    order_id=order_id,
                    gateway_id=self.gateway_id,
                    kind="cancel",
                    venue_clock=cancelled_at,
                    reason=reason,
                )
            )

        def activation_at(self, order_id):
            return T

        def match_group(self, group, *, eligible):
            if "order" in eligible:
                row = group.ticks[-1]
                self.pending.append(
                    ExecutionReport(
                        report_id="fill",
                        order_id="order",
                        gateway_id=self.gateway_id,
                        kind="fill",
                        venue_clock=row.visible_at,
                        quantity=1,
                        price=100,
                        fee=2,
                        trading_day=T.date(),
                    )
                )

        def drain_reports(self):
            pending, self.pending = self.pending, []
            return iter(pending)

    plugin = Plugin()

    def gateway_factory(**kwargs):
        return plugin

    gateway_factory.checked_tick_v1 = True
    monkeypatch.setattr(checked, "discover_gateways", lambda: {"synthetic": gateway_factory})
    declare_synthetic_owner(monkeypatch)
    frozen = upstream.research_costs(
        end,
        window_start=T,
        symbols=(A, B),
        pin="181efb2c331277d75602891bc2e4b64d6bf2fb3a0783d27efdba69eacec4f928",
    )
    session_factory = CheckedTickSessionFactory(
        gateway="synthetic",
        config=checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", T, end),
        source_factory=admitted,
        cost_inputs=frozen,
        symbols=(A, B),
        trading_day_at=trading_day_at,
    )

    policy = {
        "account_id": "account",
        "revision": "synthetic-v1",
        "contracts": {
            symbol: {
                "valid_from": T - timedelta(days=1),
                "valid_until": T + timedelta(days=2),
                "allowed": (("BUY", "OPEN"),),
                "max_long": 2,
                "max_short": 0,
            }
            for symbol in (A, B)
        },
    }
    engine = day_engine.TradingDayEngine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=frozen,
        checked_session_factory=session_factory,
        checked_window_start=T,
        checked_window_end=end,
        checked_gateway_id="synthetic",
        order_owner="synthetic-checked-owner",
        feed=GatewayFeed(),
        route=False,
        account_id="account",
        owner_policy={"coherent_risk_terms": policy},
    )
    seen = []

    def decide(event):
        seen.append((event.source_sequence, tuple(engine.order_owner.fills)))
        if event.source_sequence == 1:
            return [
                PhysicalOrder(
                    order_id="order",
                    symbol=B,
                    side="BUY",
                    offset="OPEN",
                    type="MARKET",
                    quantity=1,
                    as_of=T,
                    logical_order_id=None,
                    deadline=None,
                )
            ]
        return []

    def driver(port):
        drive_tick_day(
            queue,
            port=port,
            start=T,
            end=end,
            final_window=True,
            mark_for=lambda event: (event.payload.symbol, 100.0, event.payload.event_at, "100/1"),
            decide=decide,
        )

    result = engine.replay_day(
        trading_date=T.date(),
        events=[],
        settlement_price={A: 100, B: 100},
        settlement_timestamp=end,
        margin_rates={A: 0.1, B: 0.1},
        intraday_driver=driver,
        intraday_start=T,
        intraday_symbols=(A, B),
        intraday_final_window=True,
    )
    assert seen == [(0, ()), (1, ()), (2, ()), (3, ())]
    assert [(fill.fill_id, fill.fee) for fill in result.fills] == [("fill", 2)]
    assert engine.order_owner.steps == [T, end]


def test_real_host_two_pinned_days_one_checked_session_and_frozen_costs(monkeypatch):
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from joseph_api.execution import ExecutionReport
    from test_batch_tick_memory import T, encode
    from test_batch_tick_window import calendar

    from joseph_mini.batch_tick_costs import CheckedTickSessionFactory
    from joseph_mini.batch_tick_memory import admit_tick_window
    from joseph_mini.trading import day_engine
    from joseph_mini.trading.gateway_feed import GatewayFeed

    end1, start2 = T + timedelta(seconds=1), T + timedelta(days=1)
    end2 = start2 + timedelta(seconds=1)
    A, B = IM_A, IM_B
    admitted = admit_tick_window(
        tuple(im_days()),
        expected_days=(T.date(), start2.date()),
        encode=encode,
        trading_day_at=calendar,
    )
    queue = admitted.schedule()
    frozen = upstream.research_costs(
        end2,
        window_start=T,
        symbols=(A, B),
        multiplier=10,
        pin="19201548fbc73a297c7ac97795b2e606dea8c06b57887782aa0ad5a9405ef4a4",
    )
    calls = []

    class Plugin:
        gateway_id = "synthetic"

        def __init__(self, *, symbols, cost_inputs, trading_day_at):
            assert cost_inputs is frozen and tuple(symbols) == (A, B)
            self.costs, self.pending = cost_inputs, []

        def submit_checked(self, command, *, submitted_at):
            calls.append(("submit", submitted_at))

        def cancel_checked(self, order_id, *, reason, cancelled_at):
            calls.append(("cancel", cancelled_at, reason))
            self.pending.append(
                ExecutionReport(
                    report_id="cancel",
                    order_id=order_id,
                    gateway_id=self.gateway_id,
                    kind="cancel",
                    venue_clock=cancelled_at,
                    reason=reason,
                )
            )

        def activation_at(self, order_id):
            return T

        def match_group(self, group, *, eligible):
            if "order" in eligible:
                row = next(t for t in reversed(group.ticks) if t.symbol == B)
                cost = self.costs.cost(B, row.event_at.date(), row.visible_at)
                self.pending.append(
                    ExecutionReport(
                        report_id=f"fill-{row.visible_at.isoformat()}",
                        order_id="order",
                        gateway_id=self.gateway_id,
                        kind="fill",
                        venue_clock=row.visible_at,
                        quantity=1,
                        price=100,
                        fee=cost.fixed_per_lot,
                        trading_day=row.event_at.date(),
                    )
                )

        def drain_reports(self):
            pending, self.pending = self.pending, []
            return iter(pending)

    Plugin.checked_tick_v1 = True
    monkeypatch.setattr(checked, "discover_gateways", lambda: {"synthetic": Plugin})
    declare_synthetic_owner(monkeypatch)
    config = checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", T, end2)
    factory = CheckedTickSessionFactory(
        gateway="synthetic",
        config=config,
        source_factory=admitted,
        cost_inputs=frozen,
        symbols=(A, B),
        trading_day_at=calendar,
    )
    policy = {
        "account_id": "account",
        "revision": "v1",
        "contracts": {
            symbol: {
                "valid_from": T - timedelta(days=1),
                "valid_until": end2 + timedelta(days=1),
                "allowed": (("BUY", "OPEN"),),
                "max_long": 4,
                "max_short": 0,
            }
            for symbol in (A, B)
        },
    }
    engine = day_engine.TradingDayEngine(
        initial_capital=1000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=frozen,
        checked_session_factory=factory,
        checked_window_start=T,
        checked_window_end=end2,
        checked_gateway_id="synthetic",
        order_owner="synthetic-checked-owner",
        feed=GatewayFeed(),
        route=False,
        account_id="account",
        owner_policy={"coherent_risk_terms": policy},
    )
    seen = []

    def first_decide(event):
        seen.append((event.clock, event.source_sequence, tuple(engine.order_owner.fills)))
        if event.source_sequence == 1 and event.clock == T:
            return [
                PhysicalOrder(
                    order_id="order",
                    symbol=B,
                    side="BUY",
                    offset="OPEN",
                    type="MARKET",
                    quantity=4,
                    as_of=T,
                    logical_order_id=None,
                    deadline=None,
                )
            ]
        return []

    def second_decide(event):
        seen.append((event.clock, event.source_sequence, tuple(engine.order_owner.fills)))
        return []

    def run(start, end, final, decide):
        queue.advance_watermark(end)

        def driver(port):
            drive_tick_day(
                queue,
                port=port,
                start=start,
                end=end,
                final_window=final,
                mark_for=lambda event: (
                    event.payload.symbol,
                    100.0,
                    event.payload.event_at,
                    "100/1",
                ),
                decide=decide,
            )

        return engine.replay_day(
            trading_date=start.date(),
            events=[],
            settlement_price={A: 100, B: 100},
            settlement_timestamp=end,
            margin_rates={A: 0.1, B: 0.1},
            intraday_driver=driver,
            intraday_start=start,
            intraday_symbols=(A, B),
            intraday_final_window=final,
        )

    first = run(T, end1, False, first_decide)
    old_identity = engine.order_owner.identity
    second = run(start2, end2, True, second_decide)
    assert engine.order_owner.identity == old_identity
    assert [x.fee for x in first.fills] == [2]
    assert [x.fee for x in second.fills] == [2, 2]
    assert first.capital == 998 and second.capital == 994
    assert [(p.symbol, p.quantity, p.yd_quantity) for p in second.positions] == [(B, 3, 3)]
    assert len(engine.order_owner.prefix) == 4 and len(engine.order_owner.fills) == 3
    assert calls == [("submit", T), ("cancel", end2, "window end")]
    assert [item[1] for item in seen] == [0, 1, 2, 3, 0, 1, 2, 3]


def test_real_host_preserves_named_refusal_and_sends_next_intent(monkeypatch):
    from joseph_mini.oms import AdmissionResult, PhysicalRefusal

    start = upstream.START
    event_at = start + timedelta(seconds=1)
    end = start + timedelta(seconds=2)
    engine, gateway = engine_with_costs(monkeypatch, window_end=end)
    owner = engine.order_owner
    original = owner.submit_physical

    def submit(item, *, marks, at):
        if item.order_id == "refused":
            return AdmissionResult((), (PhysicalRefusal("refused", "insufficient funds"),))
        return original(item, marks=marks, at=at)

    owner.submit_physical = submit
    result = replay(
        engine,
        queue_for(event_at, end=end),
        start=start,
        end=end,
        final=True,
        decide=lambda event: [order("refused", event.clock), order("accepted", event.clock)],
    )
    by_id = {item.order_id: item for item in result.orders}
    assert by_id["refused"].status == "REJECTED"
    assert by_id["refused"].reason == "insufficient funds"
    assert by_id["refused"].submitted_at is None
    assert len([call for call in gateway.calls if call[0] == "submit"]) == 1
    assert [item.fill_id for item in result.fills] == ["fill"]


@pytest.mark.parametrize("mode", ["gateway", "owner"])
def test_host_preflight_refuses_before_factory_source_or_gateway(monkeypatch, mode):
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from test_batch_tick_costs import costs
    from test_batch_tick_memory import A, B, T
    from test_batch_tick_window import admit, calendar

    from joseph_mini.batch_tick_costs import CheckedTickSessionFactory
    from joseph_mini.oms import OrderOwnerRefused, host
    from joseph_mini.trading import day_engine
    from joseph_mini.trading.gateway_feed import GatewayFeed

    end = T + timedelta(days=1, seconds=1)
    admitted = admit()
    queue = admitted.schedule()
    frozen = costs()
    calls = []
    monkeypatch.setattr(checked, "discover_gateways", lambda: calls.append("gateway") or {})
    factory = CheckedTickSessionFactory(
        gateway="synthetic",
        config=checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", T, end),
        source_factory=admitted,
        cost_inputs=frozen,
        symbols=(A, B),
        trading_day_at=calendar,
    )

    class Unsupported:
        owner_id = "unsupported"
        features = ("tick",)
        batch_features = ("direct-quantity",)
        admitted_gateways = ("synthetic",)
        coherent_risk = False

    monkeypatch.setattr(host, "discover_order_owners", lambda: {"unsupported": Unsupported})
    with pytest.raises((ValueError, OrderOwnerRefused)):
        day_engine.TradingDayEngine(
            initial_capital=1000,
            multiplier=10,
            margin_rate=0.1,
            cost_inputs=frozen,
            checked_session_factory=factory,
            checked_window_start=T,
            checked_window_end=end,
            checked_gateway_id="different" if mode == "gateway" else "synthetic",
            order_owner="unsupported",
            feed=GatewayFeed(),
            route=False,
            account_id="account",
            owner_policy={"coherent_risk_terms": upstream.terms()},
        )
    assert calls == [] and not admitted._opened and not factory._used
    assert queue.peek() is not None
