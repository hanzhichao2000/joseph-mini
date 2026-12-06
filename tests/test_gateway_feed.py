from datetime import date, datetime

import pytest

from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.models import Bar


def test_feed_preserves_bars_and_ends_after_close_and_drain() -> None:
    feed = GatewayFeed()
    bar = Bar(
        symbol="CFFEX.IF2503",
        timestamp=datetime(2025, 1, 2, 10),
        open_time=datetime(2025, 1, 2, 9),
        trading_date=date(2025, 1, 2),
        open=100,
        high=100,
        low=100,
        close=100,
        volume=10,
    )
    assert feed.fetch() is None
    assert not feed.ended
    feed.push(bar)
    feed.close()
    assert not feed.ended
    assert feed.fetch() is bar
    assert feed.ended
    assert feed.fetch() is None
    with pytest.raises(ValueError, match="closed"):
        feed.push(bar)
