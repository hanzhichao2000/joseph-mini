"""The bar gateway as the batch opens it, for tests that drive the engine directly."""

import joseph_trading_gw

from joseph_mini.trading.day_engine import DayResult, TradingDayEngine, replay_day
from joseph_mini.trading.gateway_feed import GatewayFeed


def bar_session():
    """A fresh session on the bar gateway and the feed its bars are pushed into."""
    feed = GatewayFeed()
    return joseph_trading_gw.open_session("gw-bar", feed=feed), feed


def gateway_replay(**kwargs) -> DayResult:
    """`replay_day` with a fresh bar gateway session and its feed."""
    session, feed = bar_session()
    return replay_day(_gateway=session, _feed=feed, **kwargs)


def gateway_engine(**kwargs) -> TradingDayEngine:
    """`TradingDayEngine` with a fresh bar gateway session and its feed."""
    session, feed = bar_session()
    return TradingDayEngine(gateway=session, feed=feed, **kwargs)
