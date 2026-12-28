from datetime import UTC, date, datetime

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


def test_memory_minute_stream_rejects_provider_opening_point_flag():
    from datetime import datetime
    from types import SimpleNamespace

    import pytest

    from joseph_mini.batch import _merged_events
    from joseph_mini.batch_providers import BatchError
    from joseph_mini.capabilities import FUTURE_BAR_MINUTE

    stamp = datetime(2025, 1, 2, tzinfo=UTC)

    def result(flag):
        return SimpleNamespace(
            manifest={"mode": "memory"},
            events=lambda: iter([(stamp, {"_point_observation": flag})]),
        )

    with pytest.raises(BatchError, match="invalid execution bar source"):
        list(_merged_events(FUTURE_BAR_MINUTE, result(True)))
    assert list(_merged_events(FUTURE_BAR_MINUTE, result(False))) == [
        (stamp, {"_point_observation": False})
    ]
