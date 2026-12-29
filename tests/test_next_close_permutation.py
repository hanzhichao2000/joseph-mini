from datetime import date, datetime

import pytest
from test_gateway_pricing import engine_bar, funded_engine


class Fixed:
    def size(self, targets, **kwargs):
        return tuple(5.0 if target.weight else 0.0 for target in targets)


@pytest.mark.parametrize("reverse_bars", [False, True])
@pytest.mark.parametrize("reverse_orders", [False, True])
@pytest.mark.parametrize("commission_bp", [0, 10])
@pytest.mark.parametrize("execution_price", [12.5, 15])
def test_same_batch_competing_buys_follow_original_order(
    reverse_bars, reverse_orders, commission_bp, execution_price
):
    a, b = "SSE.510050", "SSE.512100"
    capital = 90.1 if commission_bp else 90
    host = funded_engine(
        capital, fill_timing="next_close", commission_bp=commission_bp, round_fees=False
    )

    class FourLots:
        def size(self, targets, **kwargs):
            return tuple(4.0 for _ in targets)

    def day(n, price, targets, symbols):
        bars = {symbol: engine_bar(n, "15:00", symbol, price) for symbol in symbols}
        return host.replay_batch_day(
            trading_date=date(2025, 1, n),
            settlement_timestamp=datetime(2025, 1, n, 15),
            settlement_price={a: price, b: price},
            margin_rates={a: 0, b: 0},
            opportunities=[(symbol, 0.4, {symbol}, {symbol: bars[symbol]}) for symbol in targets],
            contract_bars=[bars],
            next_open=False,
            next_close=True,
            funded=True,
            sizer=FourLots(),
            lot_size=1,
        )

    targets = [b, a] if reverse_orders else [a, b]
    day(2, 10, targets, [a, b])
    result = day(3, execution_price, [], [b, a] if reverse_bars else [a, b])
    by_symbol = {order.symbol: order for order in result.orders}
    assert by_symbol[targets[0]].status == "FILLED"
    assert by_symbol[targets[0]].quantity == by_symbol[targets[0]].filled_quantity == 4
    assert by_symbol[targets[1]].status == "CANCELLED"
    assert by_symbol[targets[1]].quantity == 4
    assert by_symbol[targets[1]].filled_quantity == 0
    payable = 4 * execution_price
    assert result.cash == pytest.approx(capital - payable - payable * commission_bp / 10000)
    assert [(fill.symbol, fill.fee) for fill in result.fills] == [
        (targets[0], pytest.approx(payable * commission_bp / 10000))
    ]


def replay(price, reverse, *, sale_volume=1000, duplicate=False, later=False):
    a, b = "SSE.510050", "SSE.512100"
    host = funded_engine(200, fill_timing="next_close", commission_bp=10, round_fees=False)
    owner = host.order_owner
    reviews, pushes = [], []
    original_review = owner.review_purchase
    original_push = host._feed.push
    session = host._session_counter._session
    original_reports = session.reports

    def reports():
        from joseph_api.execution import ExecutionReportKind

        for report in original_reports():
            yield report
            if duplicate and report.kind is ExecutionReportKind.FILL:
                yield report

    session.reports = reports

    def review(**kwargs):
        cash = owner._day.ledger.balance()
        opening = owner._day.next_open
        answer = original_review(**kwargs)
        reviews.append(
            {
                "at": str(kwargs["at"]),
                "cash": cash,
                "fee": kwargs["fee"],
                "quantity": kwargs["quantity"],
                "opening": opening,
                "result": answer,
            }
        )
        return answer

    def push(bar):
        pushes.append((str(bar.timestamp), bar.symbol))
        return original_push(bar)

    owner.review_purchase = review
    host._feed.push = push

    def run(n, price_b, targets):
        prices = {a: 10, b: price_b}
        order = (b, a) if n == 5 and reverse else (a, b)
        bars = {s: engine_bar(n, "15:00", s, prices[s]) for s in order}
        if n == 5:
            bars[a] = bars[a].model_copy(update={"volume": sale_volume})
        return host.replay_batch_day(
            trading_date=date(2025, 1, n),
            settlement_timestamp=datetime(2025, 1, n, 15),
            settlement_price=prices,
            margin_rates={a: 0, b: 0},
            opportunities=[(s, w, {s}, {s: bars[s]}) for s, w in targets],
            contract_bars=[bars],
            next_open=False,
            next_close=True,
            funded=True,
            sizer=Fixed(),
            lot_size=1,
        )

    run(2, 10, [(a, 1.0)])
    first = run(3, 10, [])
    run(4, 10, [(a, 0.0), (b, 1.0)])
    result = run(5, price, [])
    subsequent = None
    if later:
        run(6, price, [(b, 1.0)])
        subsequent = run(7, price, [])
    return {
        "price": price,
        "reverse": reverse,
        "before": first.cash,
        "pushes": [s for stamp, s in pushes if stamp == "2025-01-05 15:00:00"],
        "reviews": [r for r in reviews if r["at"] == "2025-01-05 15:00:00"],
        "orders": [
            {
                "id": x.order_id,
                "side": x.side,
                "quantity": x.quantity,
                "status": x.status,
                "filled": x.filled_quantity,
                "reason": x.reason,
                "submitted": str(x.submitted_at),
            }
            for x in result.orders
        ],
        "fills": [
            {
                "id": x.order_id,
                "side": x.side,
                "quantity": x.fill_quantity,
                "price": x.fill_price,
                "fee": x.fee,
            }
            for x in result.fills
        ],
        "entries": [
            {
                "type": x.entry_type.value,
                "amount": x.amount,
                "balance": x.balance_after,
                "source": x.source_id,
            }
            for x in result.entries
        ],
        "cash": result.cash,
        "subsequent": None
        if subsequent is None
        else {
            "orders": [
                (x.side, x.quantity, x.status, x.filled_quantity) for x in subsequent.orders
            ],
            "cash": subsequent.cash,
            "fills": [(x.side, x.fill_quantity, x.fee) for x in subsequent.fills],
        },
    }


@pytest.mark.parametrize("price", [20, 29.99, 31, 39.98])
def test_same_time_permutation(price):
    forward, backward = replay(price, False), replay(price, True)
    assert forward["pushes"] == ["SSE.510050", "SSE.512100"]
    assert backward["pushes"] == ["SSE.512100", "SSE.510050"]
    assert forward["before"] == backward["before"] == pytest.approx(149.95)
    assert sorted((x["id"], x["quantity"], x["submitted"]) for x in forward["orders"]) == sorted(
        (x["id"], x["quantity"], x["submitted"]) for x in backward["orders"]
    )
    buy_forward = next(x for x in forward["orders"] if x["side"] == "BUY")
    buy_backward = next(x for x in backward["orders"] if x["side"] == "BUY")
    if price == 31:
        assert buy_forward["status"] == "CANCELLED"
        assert buy_backward["status"] == "CANCELLED"
        assert forward["cash"] == pytest.approx(199.9)
        assert backward["cash"] == pytest.approx(199.9)
    else:
        assert buy_forward["status"] == buy_backward["status"]
    if price == 20:
        assert buy_forward["status"] == "FILLED"
        assert forward["cash"] == backward["cash"] == pytest.approx(99.8)
        for result in (forward, backward):
            assert sorted((x["side"], x["fee"]) for x in result["fills"]) == [
                ("BUY", 0.1),
                ("SELL", 0.05),
            ]
    if price == 29.99:
        assert 5 * price == pytest.approx(149.95)
        assert buy_forward["status"] == buy_backward["status"] == "CANCELLED"
        assert forward["cash"] == backward["cash"] == pytest.approx(199.9)


@pytest.mark.parametrize("reverse", [False, True])
def test_unfilled_sale_does_not_fund_a_buy(reverse):
    result = replay(31, reverse, sale_volume=0)
    buy = next(x for x in result["orders"] if x["side"] == "BUY")
    assert buy["status"] == "CANCELLED"
    assert buy["filled"] == 0
    assert result["fills"] == []
    assert result["cash"] == pytest.approx(149.95)


@pytest.mark.parametrize("reverse", [False, True])
def test_duplicate_reports_are_idempotent_and_later_decision_uses_sale(reverse):
    result = replay(31, reverse, duplicate=True, later=True)
    assert result["cash"] == pytest.approx(199.9)
    assert [(x["side"], x["quantity"], x["fee"]) for x in result["fills"]] == [("SELL", 5, 0.05)]
    assert result["subsequent"]["orders"] == [("BUY", 5, "FILLED", 5)]
    assert result["subsequent"]["fills"] == [("BUY", 5, 0.155)]
    assert result["subsequent"]["cash"] == pytest.approx(44.745)


def test_next_close_requires_actual_purchase_review(monkeypatch):
    host = funded_engine(200, fill_timing="next_close")
    session = host._session_counter._session
    monkeypatch.setattr(session, "supports_purchase_review", lambda: False)
    symbol = "SSE.510050"
    bar = engine_bar(2, "15:00", symbol, 10)
    with pytest.raises(ValueError, match="next_close requires bound purchase review"):
        host.replay_batch_day(
            trading_date=date(2025, 1, 2),
            settlement_timestamp=bar.timestamp,
            settlement_price={symbol: 10},
            margin_rates={symbol: 0},
            opportunities=[(symbol, 1.0, {symbol}, {symbol: bar})],
            contract_bars=[{symbol: bar}],
            next_open=False,
            next_close=True,
            funded=True,
            sizer=Fixed(),
            lot_size=1,
        )
    assert host._session_counter.calls == 0


def test_interleaved_pending_symbols_are_rejected_before_gateway_matching(monkeypatch):
    host = funded_engine(200, fill_timing="next_close")
    a, b = "SSE.510050", "SSE.512100"
    monkeypatch.setattr(host.order_owner, "pending_funded_buy_symbols", lambda: (a, b, a))
    bars = {symbol: engine_bar(2, "15:00", symbol, 10) for symbol in (a, b)}
    with pytest.raises(ValueError, match="interleaved purchase symbols"):
        host.replay_batch_day(
            trading_date=date(2025, 1, 2),
            settlement_timestamp=datetime(2025, 1, 2, 15),
            settlement_price={a: 10, b: 10},
            margin_rates={a: 0, b: 0},
            opportunities=[],
            contract_bars=[bars],
            next_open=False,
            next_close=True,
            funded=True,
            sizer=Fixed(),
            lot_size=1,
        )
    assert host._session_counter.calls == 0
