import doctest
import json
from datetime import date, datetime

import pytest
from joseph_api.enums import Exchange
from pydantic import ValidationError

from joseph_mini.trading.models import Bar, BarData, Order


def test_bar_data_documented_example_runs_without_core():
    parser = doctest.DocTestParser()
    example = parser.get_doctest(BarData.__doc__, {"BarData": BarData}, "BarData", None, None)
    result = doctest.DocTestRunner().run(example)
    assert result.failed == 0


@pytest.mark.parametrize("symbol", ["IF2506", "BAD.IF2506", "CFFEX.CFFEX.IF2506", ""])
def test_invalid_symbols_are_rejected(symbol):
    with pytest.raises(ValidationError):
        Order(
            timestamp=datetime(2025, 1, 2),
            symbol=symbol,
            side="BUY",
            offset="OPEN",
            order_id="1",
            quantity=1,
        )


@pytest.mark.parametrize(
    "symbol, exchange, bare",
    [
        ("CFFEX.IF2506", "CFFEX", "IF2506"),
        ("SHFE.ag2501", "SHFE", "ag2501"),
        ("CFFEX.", "CFFEX", ""),
    ],
)
def test_frozen_symbol_contract_and_serialization(symbol, exchange, bare):
    order = Order(
        timestamp=datetime(2025, 1, 2),
        symbol=symbol,
        side="BUY",
        offset="OPEN",
        order_id="1",
        quantity=1,
    )
    assert order.exchange.value == exchange
    assert order.exchange_symbol == bare
    payload = order.model_dump(mode="json")
    assert payload["symbol"] == symbol
    assert "exchange" not in payload and "exchange_symbol" not in payload
    assert json.loads(order.model_dump_json()) == payload
    assert Order.model_validate_json(order.model_dump_json()).model_dump(mode="json") == payload


def test_bar_data_bare_symbol_and_exchange_roundtrip():
    data = BarData(
        timestamp=datetime(2025, 1, 2, 15),
        symbol="IF2506",
        exchange=Exchange.CFFEX,
        open_time=datetime(2025, 1, 2, 9),
        trading_date=date(2025, 1, 2),
        open=100,
        high=110,
        low=90,
        close=105,
        volume=2,
    )
    for bar in (data.to_pydantic(), Bar.from_dataclass(data)):
        assert bar.symbol == "CFFEX.IF2506"
        assert bar.exchange.value == "CFFEX"
        assert bar.to_dataclass().exchange == Exchange.CFFEX
        assert Bar.model_validate_json(bar.model_dump_json()) == bar


def test_frozen_exchange_values():
    assert {item.value for item in Exchange} == {
        "UNKNOWN",
        "CFFEX",
        "SHFE",
        "DCE",
        "CZCE",
        "INE",
        "GFEX",
        "SSE",
        "SZSE",
        "HKEX",
        "NYSE",
        "NYSE_ARCA",
        "NASDAQ",
        "BINANCE",
    }
    assert Exchange("CFFEX").value == "CFFEX"
    with pytest.raises(ValueError):
        Exchange("cffex")
