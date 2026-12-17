"""The bar gateway as the batch opens it, for tests that drive the engine directly."""

import joseph_trading_gw

from joseph_mini.trading.day_engine import DayResult, TradingDayEngine, replay_day
from joseph_mini.trading.gateway_feed import GatewayFeed


def bar_session(**gateway_inputs):
    """A fresh session on the bar gateway and the feed its bars are pushed into."""
    feed = GatewayFeed()
    return joseph_trading_gw.open_session("NaiveBarGateway", feed=feed, **gateway_inputs), feed


def gateway_replay(gateway_inputs=None, **kwargs) -> DayResult:
    """`replay_day` with a fresh bar gateway session and its feed."""
    inputs = dict(gateway_inputs or {})
    if "cost_inputs" in kwargs:
        inputs.setdefault("cost_inputs", kwargs["cost_inputs"])
    session, feed = bar_session(**inputs)
    return replay_day(_gateway=session, _feed=feed, **kwargs)


def gateway_engine(gateway_inputs=None, **kwargs) -> TradingDayEngine:
    """`TradingDayEngine` with a fresh bar gateway session and its feed."""
    inputs = dict(gateway_inputs or {})
    if "cost_inputs" in kwargs:
        inputs.setdefault("cost_inputs", kwargs["cost_inputs"])
    session, feed = bar_session(**inputs)
    return TradingDayEngine(gateway=session, feed=feed, **kwargs)
