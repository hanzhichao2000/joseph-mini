"""A pure-timer direct-quantity strategy over admitted one-minute bars."""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from joseph_dal import CoverageCell
from minute_interval_stub import IntervalProvider

from joseph_mini.batch import ReplayDay
from joseph_mini.oms import InputRequirement, TimerDecision, TimerSubscription
from joseph_mini.trading.models import Bar

ZONE = ZoneInfo("Asia/Shanghai")
DAY = date(2025, 1, 2)
CONTRACTS = ("CFFEX.IF2503", "CFFEX.IH2503", "CFFEX.IC2503", "CFFEX.IM2503", "CFFEX.IF2506")


class TimerStub:
    session_admission = False
    decision_timing = "next_open"
    planning = "calendar"
    warmup_sessions = 0

    def __init__(self, *, on_missing_input="fail"):
        hourly = TimerSubscription(
            "hourly",
            "periodic",
            every=timedelta(hours=1),
            requires=tuple(InputRequirement(s, timedelta(minutes=1)) for s in CONTRACTS),
            on_missing_input=on_missing_input,
            expires_at=datetime.combine(DAY, time(14), tzinfo=ZONE),
        )
        late = TimerSubscription(
            "late", "once", at=datetime.combine(DAY, time(14, 30), tzinfo=ZONE)
        )
        self.timer_subscriptions = (hourly, late)
        self.views = {}

    def demands(self, start, end):
        return [
            CoverageCell("future-bar-minute", day, s, 1) for day in self.sessions for s in CONTRACTS
        ]

    def decide_timer(self, invocation, view):
        self.views[invocation.identity] = view
        if invocation.subscription_id == "late":
            return TimerDecision(targets={CONTRACTS[0]: 0.0})
        hour = invocation.boundary.hour
        return {symbol: float(hour - 9 + index) for index, symbol in enumerate(CONTRACTS)}

    def prepare(self, start, end, events):
        bars = []
        for row in events["future-bar-minute"]:
            stamp = datetime.fromisoformat(row["timestamp"])
            bars.append(
                Bar(
                    symbol=row["symbol"],
                    timestamp=stamp,
                    open_time=stamp - timedelta(minutes=1),
                    trading_date=date.fromisoformat(row["day"]),
                    open=row["open"],
                    high=max(row["open"], row["close"]),
                    low=min(row["open"], row["close"]),
                    close=row["close"],
                    volume=100,
                )
            )
        bars.sort(key=lambda bar: (bar.timestamp, bar.symbol))
        last = {bar.symbol: bar for bar in bars}
        plan = ReplayDay(
            opportunities=[],
            settlement_price={s: bar.close for s, bar in last.items()},
            margin_rates=dict.fromkeys(last, 0.1),
            multiplier=dict.fromkeys(last, 10),
            settlement_timestamp=max(bar.timestamp for bar in bars),
            bars=[{bar.symbol: bar} for bar in bars],
        )
        return {DAY: lambda positions: plan}


STRATEGIES = {"TimerStub": TimerStub}
DAL_PROVIDERS = {"fixture": IntervalProvider}
