from datetime import date, datetime
from types import SimpleNamespace

import joseph_trading_gw
import pytest
from joseph_api.execution import ExecutionReport, ExecutionReportKind

from joseph_mini.trading.accounting import FuturesFillAccounting
from joseph_mini.trading.day_engine import replay_day
from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.ledger import EntryType, LedgerStore
from joseph_mini.trading.models import Bar, Fill, Order
from joseph_mini.trading.position import PositionManager


def fill(fill_id: str, fee: float | None) -> Fill:
    return Fill(
        fill_id=fill_id,
        order_id="order",
        timestamp=datetime(2025, 1, 2, 10),
        trading_date=date(2025, 1, 2),
        symbol="CFFEX.IF2503",
        side="BUY",
        offset="OPEN",
        fill_price=100,
        fill_quantity=1,
        fee=fee,
    )


def test_unique_partial_fill_fees_are_booked_once() -> None:
    ledger = LedgerStore(10000)
    positions = PositionManager()
    accounting = FuturesFillAccounting(ledger=ledger, position_manager=positions)
    for item in (fill("one", 1.25), fill("one", 1.25), fill("two", 2.75)):
        accounting.apply(item, multiplier=10, margin_rate=0.1)
    assert ledger.balance() == 9996
    assert positions.get_all_positions()[0].quantity == 2
    assert [
        entry.amount for entry in ledger.entries() if entry.entry_type == EntryType.COMMISSION
    ] == [
        -1.25,
        -2.75,
    ]


def test_missing_fee_does_not_mutate_accounting() -> None:
    ledger = LedgerStore(10000)
    positions = PositionManager()
    accounting = FuturesFillAccounting(ledger=ledger, position_manager=positions)
    with pytest.raises(ValueError, match="fee"):
        accounting.apply(fill("one", None), multiplier=10, margin_rate=0.1)
    assert ledger.balance() == 10000
    assert positions.get_all_positions() == []


class Costs:
    def cost(self, symbol, trading_day, at):
        return SimpleNamespace(
            symbol=symbol,
            trading_date=trading_day,
            known_at=at,
            rate=0.01,
            fixed_per_lot=1.0,
            multiplier=10.0,
            close_rate=None,
            close_fixed_per_lot=None,
            close_today_rate=None,
            close_today_fixed_per_lot=None,
        )


class Session:
    def __init__(self, fees):
        self.fees = fees
        self.pending = []

    def submit(self, command):
        for index, fee in enumerate(self.fees):
            self.pending.append(
                ExecutionReport.model_validate(
                    {
                        "report_id": str(index),
                        "order_id": command.order_id,
                        "kind": ExecutionReportKind.FILL,
                        "gateway_id": "test",
                        "venue_clock": command.as_of,
                        "price": 100,
                        "quantity": 1,
                        "trading_day": command.as_of.date(),
                        "fee": fee,
                    }
                )
            )

    def reports(self):
        while self.pending:
            yield self.pending.pop(0)

    def cancel(self, order_id):
        pass


def run_session(fees, session=None, feed=None):
    stamp = datetime(2025, 1, 2, 10)
    bar = Bar(
        timestamp=stamp,
        open_time=stamp,
        trading_date=stamp.date(),
        symbol="CFFEX.IF2503",
        open=100,
        high=100,
        low=100,
        close=100,
        volume=10,
    )
    order = Order(
        order_id="order", timestamp=stamp, symbol=bar.symbol, side="BUY", offset="OPEN", quantity=2
    )
    return replay_day(
        trading_date=stamp.date(),
        events=[(order, bar)],
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={bar.symbol: 0.1},
        _gateway=session or Session(fees),
        _feed=feed or GatewayFeed(),
    )


def test_reports_preserve_actual_partial_fees():
    result = run_session([1.25, 2.75])
    assert [fill.fee for fill in result.fills] == [1.25, 2.75]
    assert result.capital == 9996


def test_missing_report_fee_fails_closed():
    with pytest.raises(ValueError, match="fee"):
        run_session([None])


def test_real_bar_gateway_books_rate_and_fixed_fee():
    feed = GatewayFeed()
    gateway = joseph_trading_gw.open_session(
        "NaiveBarGateway", feed=feed, cost_inputs=Costs(), fill_timing="same_close"
    )
    result = run_session([], gateway, feed)
    assert [fill.fee for fill in result.fills] == [22.0]
    assert result.capital == 9978


def test_duplicate_report_with_conflicting_fee_fails_closed():
    class ConflictingSession(Session):
        def submit(self, command):
            super().submit(command)
            self.pending.append(self.pending[0].model_copy(update={"fee": 3.0}))

    with pytest.raises(ValueError, match="conflicting fill"):
        run_session([], ConflictingSession([1.0]))
