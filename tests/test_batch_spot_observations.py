from datetime import UTC, datetime, timedelta

import pytest
from cost_stub import Costs
from pydantic import ValidationError

from joseph_mini.trading.day_engine import TradingDayEngine
from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.ledger import EntryType
from joseph_mini.trading.models import Bar
from joseph_mini.trading.target_execution import UnsupportedSpotExecutionError

MIDNIGHT = datetime(2025, 1, 5, tzinfo=UTC)
MINUTE = timedelta(minutes=1)


@pytest.fixture
def crypto():
    return pytest.importorskip("joseph_api.crypto_market", reason="requires API spot records")


def minute(crypto, base, opened, *, closed=True):
    start_ms = int(opened.timestamp()) * 1_000
    digest = "a" * 64
    return crypto.SpotClosedMinute.model_validate(
        {
            "instrument": {
                "symbol": f"BINANCE.SPOT:{base}USDT",
                "product": "SPOT",
                "base_asset": base,
                "quote_asset": "USDT",
                "exchange_symbol": f"{base}USDT",
            },
            "source": {
                "source": "synthetic",
                "dataset": "spot-minute",
                "source_revision": digest,
                "locator": {
                    "kind": "archive",
                    "partition": "fixture",
                    "file_sha256": digest,
                    "row": 3,
                },
            },
            "clocks": {},
            "interval": {"value": 1, "unit": "m"},
            "window": {
                "start": {"value": start_ms, "unit": "ms"},
                "end": {"value": start_ms + 59_999, "unit": "ms"},
                "end_inclusive": True,
            },
            "closed": closed,
            "open": "100",
            "high": "102",
            "low": "99",
            "close": "101",
            "base_volume": "1.25",
            "quote_volume": "126",
            "trade_count": 4,
            "taker_buy_base_volume": "0.25",
            "taker_buy_quote_volume": "25",
        }
    )


def test_projection_requires_the_typed_closed_spot_role(crypto):
    record = minute(crypto, "BTC", MIDNIGHT)
    data = record.model_dump(
        exclude={
            "kind",
            "quote_volume",
            "trade_count",
            "taker_buy_base_volume",
            "taker_buy_quote_volume",
        }
    )
    update = crypto.SpotCandleUpdate.model_validate(data)
    perp = crypto.PerpetualPriceCandle.model_validate(
        {
            **{key: value for key, value in data.items() if key != "closed"},
            "role": "trade",
            "instrument": {
                **data["instrument"],
                "symbol": "BINANCE.LINEAR_PERP:BTCUSDT:USDT",
                "product": "LINEAR_PERP",
                "settlement_asset": "USDT",
            },
        }
    )
    for unexpected in (data, update, perp):
        with pytest.raises(ValueError, match="expected a joseph_api.SpotClosedMinute"):
            Bar.from_spot_minute(unexpected)
    with pytest.raises(ValueError, match="confirmed closed"):
        Bar.from_spot_minute(minute(crypto, "BTC", MIDNIGHT, closed=None))


@pytest.mark.parametrize(
    "symbol", ["BTCUSDT", "BINANCE.SPOT:ETHUSDT", "BINANCE.LINEAR_PERP:BTCUSDT:USDT"]
)
def test_projection_revalidates_the_qualified_identity(crypto, symbol):
    record = minute(crypto, "BTC", MIDNIGHT)
    mismatched = record.instrument.model_copy(update={"symbol": symbol})
    with pytest.raises(ValidationError, match="symbol disagrees"):
        Bar.from_spot_minute(record.model_copy(update={"instrument": mismatched}))


def engine(feed):
    return TradingDayEngine(
        initial_capital=1000,
        multiplier={},
        margin_rate={},
        cost_inputs=Costs(),
        feed=feed,
        route=False,
        fill_timing="same_close",
    )


def test_dual_asset_observations_cross_utc_midnight_without_orders(crypto):
    feed = GatewayFeed()
    subject = engine(feed)
    seen = []

    def decide(context):
        seen.append((context.symbol, context.trading_date, context.as_of, context.close))
        return 0.0

    for opened in (MIDNIGHT - MINUTE, MIDNIGHT):
        bars = [Bar.from_spot_minute(minute(crypto, base, opened)) for base in ("BTC", "ETH")]
        for bar in bars:
            assert bar.instrument.symbol == bar.symbol
            assert bar.open_time == opened and bar.timestamp == opened + MINUTE
            assert bar.trading_date == opened.date() and bar.source_sequence_id == "3"
        result = subject.replay_batch_day(
            trading_date=opened.date(),
            opportunities=[(bar.symbol, 0, {bar.symbol}, {bar.symbol: bar}) for bar in bars],
            settlement_price={},
            settlement_timestamp=opened + MINUTE,
            next_open=False,
            on_opportunity=decide,
        )
        assert not (result.orders or result.fills or result.positions or result.actions)
        assert result.capital == 1000 and result.account_margin == 0
        assert {entry.entry_type for entry in result.entries} <= {EntryType.INIT}
        assert [
            (row.opportunity_index, row.symbol, row.requested_quantity, row.reason)
            for row in result.allocations
        ] == [(index, bar.symbol, 0, "spot observation only") for index, bar in enumerate(bars)]
    assert feed.pushed == 0
    assert seen == [
        (f"BINANCE.SPOT:{base}USDT", opened.date(), opened + MINUTE, 101)
        for opened in (MIDNIGHT - MINUTE, MIDNIGHT)
        for base in ("BTC", "ETH")
    ]


@pytest.mark.parametrize(
    ("earlier_minute", "error"),
    [
        (0, "day must follow previous settlement"),
        (1, "day must follow previous settlement"),
        (2, "events must be ordered before settlement"),
    ],
    ids=["before-previous-settlement", "at-previous-settlement", "out-of-order"],
)
def test_spot_day_rejects_invalid_observation_order(crypto, earlier_minute, error):
    subject = engine(GatewayFeed())
    seen = []

    def decide(context):
        seen.append(context.as_of)
        return 0

    def replay(*opens, settled_at):
        bars = [Bar.from_spot_minute(minute(crypto, "BTC", opened)) for opened in opens]
        return subject.replay_batch_day(
            trading_date=bars[0].trading_date,
            opportunities=[(bar.symbol, 0, {bar.symbol}, {bar.symbol: bar}) for bar in bars],
            settlement_price={},
            settlement_timestamp=settled_at,
            next_open=False,
            on_opportunity=decide,
        )

    settled_at = MIDNIGHT + 2 * MINUTE
    replay(MIDNIGHT - MINUTE, settled_at=settled_at)
    first_open = MIDNIGHT + 3 * MINUTE
    next_settlement = MIDNIGHT + 5 * MINUTE
    with pytest.raises(ValueError, match=error):
        replay(first_open, MIDNIGHT + earlier_minute * MINUTE, settled_at=next_settlement)
    assert seen == [MIDNIGHT]

    replay(first_open, settled_at=next_settlement)
    assert seen == [MIDNIGHT, first_open + MINUTE]


@pytest.mark.parametrize("callback", [False, True])
def test_positive_spot_intent_is_rejected_before_execution_or_ledger_changes(crypto, callback):
    feed = GatewayFeed()
    subject = engine(feed)
    bar = Bar.from_spot_minute(minute(crypto, "BTC", MIDNIGHT))
    quantity = 100 / bar.close
    with pytest.raises(UnsupportedSpotExecutionError, match=rf"{bar.symbol} .*{quantity}"):
        subject.replay_batch_day(
            trading_date=bar.trading_date,
            opportunities=[
                (bar.symbol, 0 if callback else quantity, {bar.symbol}, {bar.symbol: bar})
            ],
            settlement_price={},
            settlement_timestamp=bar.timestamp,
            next_open=False,
            on_opportunity=(lambda _: quantity) if callback else None,
        )
    assert feed.pushed == 0
    assert subject._ledger is None and not subject._positions.get_all_positions()
    assert not subject._order_ids
