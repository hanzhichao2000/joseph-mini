"""What the owner enforces because the gateway session does not: a report is applied once, a fill
stays within the order's quantity, and a fill is applied or refused by its place among the reports
of a cancellation."""

from datetime import date, datetime

import pytest
from joseph_api.execution import ExecutionReport, ExecutionReportKind

from joseph_mini.trading.day_engine import TradingDayEngine, replay_day
from joseph_mini.trading.economics import ProductCommissionConfig
from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.models import Bar, Order

SYMBOL = "CFFEX.IF2502"
DAY = date(2025, 1, 2)


def bar(clock, price=100.0):
    stamp = datetime.fromisoformat(f"2025-01-02T{clock}:00")
    return Bar(
        timestamp=stamp,
        open_time=stamp,
        trading_date=stamp.date(),
        symbol=SYMBOL,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=1000,
    )


def received(command):
    return ExecutionReport(
        report_id=f"{command.order_id}_RECEIVED",
        order_id=command.order_id,
        kind=ExecutionReportKind.RECEIVED,
        gateway_id="scripted",
        venue_clock=command.as_of,
    )


def fill(order_id, quantity, clock, report_id=None):
    return ExecutionReport(
        report_id=report_id or f"{order_id}_FILL",
        order_id=order_id,
        kind=ExecutionReportKind.FILL,
        gateway_id="scripted",
        venue_clock=clock,
        price=100.0,
        quantity=quantity,
        trading_day=DAY,
    )


def cancelled(order_id, clock):
    return ExecutionReport(
        report_id=f"{order_id}_CANCEL",
        order_id=order_id,
        kind=ExecutionReportKind.CANCEL,
        gateway_id="scripted",
        venue_clock=clock,
        reason="cancelled by the order owner",
    )


class ScriptedSession:
    """A gateway session whose reports are scripted: on submission and on a cancellation."""

    def __init__(self, on_submit=None, on_cancel=None):
        self.on_submit = on_submit or (lambda command: [])
        self.on_cancel = on_cancel or (lambda order_id: [])
        self.commands = []
        self.cancellations = []
        self.pending = []

    def submit(self, command):
        self.commands.append(command)
        self.pending.extend([received(command), *self.on_submit(command)])

    def cancel(self, order_id):
        self.cancellations.append(order_id)
        self.pending.extend(self.on_cancel(order_id))

    def reports(self):
        while self.pending:
            yield self.pending.pop(0)


def replay_immediately(session, quantity=2):
    event = bar("10:00")
    return replay_day(
        trading_date=DAY,
        events=[
            (
                Order(
                    order_id="o1",
                    timestamp=event.timestamp,
                    symbol=SYMBOL,
                    side="BUY",
                    offset="OPEN",
                    quantity=quantity,
                ),
                event,
            )
        ],
        initial_capital=1000,
        multiplier=1,
        margin_rate=1,
        commission_config=ProductCommissionConfig(rate=0),
        settlement_price={SYMBOL: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 1},
        _gateway=session,
        _feed=GatewayFeed(),
    )


def test_the_same_fill_report_twice_fills_once():
    once = fill("o1", 2, datetime(2025, 1, 2, 10))
    session = ScriptedSession(on_submit=lambda command: [once, once])
    result = replay_immediately(session)
    assert len(result.fills) == 1
    assert [(o.status, o.filled_quantity) for o in result.orders] == [("FILLED", 2.0)]
    single = replay_immediately(
        ScriptedSession(on_submit=lambda command: [fill("o1", 2, datetime(2025, 1, 2, 10))])
    )
    assert [e.model_dump() for e in result.entries] == [e.model_dump() for e in single.entries]


def test_a_fill_beyond_the_order_quantity_fails_the_run():
    session = ScriptedSession(on_submit=lambda command: [fill("o1", 3, datetime(2025, 1, 2, 10))])
    with pytest.raises(ValueError, match="exceeds remaining quantity"):
        replay_immediately(session)


def held_order_engine(session):
    """An opening order admitted at 100 and held; the day's last mark is 300, which the account,
    funded with exactly the order's margin, can no longer fund."""
    engine = TradingDayEngine(
        initial_capital=100,
        multiplier=1,
        margin_rate=1,
        commission_config=ProductCommissionConfig(rate=0),
        gateway=session,
        feed=GatewayFeed(),
    )
    return engine.replay_target_day(
        trading_date=DAY,
        opportunities=[
            (SYMBOL, 1, {SYMBOL}, {SYMBOL: bar("10:00", 100.0)}),
            (SYMBOL, 1, {SYMBOL}, {SYMBOL: bar("11:00", 300.0)}),
        ],
        settlement_price={SYMBOL: 100},
        margin_rates={SYMBOL: 1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=True,
    )


def test_a_risk_cancellation_is_published_with_the_owners_reason():
    session = ScriptedSession(
        on_cancel=lambda order_id: [cancelled(order_id, datetime(2025, 1, 2, 15))]
    )
    result = held_order_engine(session)
    assert session.cancellations == ["target-2025-01-02-0-0"]
    assert [(o.status, o.reason) for o in result.orders] == [
        ("CANCELLED", result.actions[0].reason)
    ]
    assert result.actions[0].action == "cancel"
    assert result.actions[0].reason != "cancelled by the order owner"
    assert not result.fills


def test_a_fill_before_the_cancellation_confirmation_is_applied():
    clock = datetime(2025, 1, 2, 11)
    session = ScriptedSession(
        on_cancel=lambda order_id: [fill(order_id, 1, clock), cancelled(order_id, clock)]
    )
    result = held_order_engine(session)
    assert [(o.status, o.reason, o.filled_quantity) for o in result.orders] == [
        ("FILLED", None, 1.0)
    ]
    assert [(p.symbol, p.direction, p.quantity) for p in result.positions] == [
        (SYMBOL, "LONG", 1.0)
    ]
    assert [a.action for a in result.actions] == ["cancel"]


def test_a_fill_after_the_cancellation_confirmation_fails_the_day():
    clock = datetime(2025, 1, 2, 11)
    session = ScriptedSession(
        on_cancel=lambda order_id: [cancelled(order_id, clock), fill(order_id, 1, clock)]
    )
    with pytest.raises(ValueError, match="cannot receive fills"):
        held_order_engine(session)


def test_an_engine_without_a_session_uses_the_bar_gateway():
    engine = TradingDayEngine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=1,
        commission_config=ProductCommissionConfig(rate=0),
    )
    result = engine.replay_target_day(
        trading_date=DAY,
        opportunities=[(SYMBOL, 1, {SYMBOL}, {SYMBOL: bar("10:00")})],
        settlement_price={SYMBOL: 100},
        margin_rates={SYMBOL: 1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=True,
        contract_bars=[{SYMBOL: bar("11:00")}],
    )
    assert [(o.status, o.filled_at.isoformat()) for o in result.orders] == [
        ("FILLED", "2025-01-02T11:00:00")
    ]
