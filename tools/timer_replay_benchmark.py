"""Report-only comparison of the Bar-only and timer batch replay paths on synthetic bars.

Not a CI gate and not research evidence. Both paths replay the same seeded one-minute bars
through the host replay seam (``batch._replay``) with identical targets at every 30-minute
boundary from 10:00 to 14:30; DAL admission and result publication are excluded. Run from
the repository root with its development environment::

    python tools/timer_replay_benchmark.py --days 5 --days 20

JSON goes to stdout. Wall time comes from an untraced run; peak memory from a second
``tracemalloc`` run. Boundary counts are checked against an independently computed grid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time as clock
import tracemalloc
from collections import Counter
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from cost_stub import Costs

from joseph_mini.batch import _replay
from joseph_mini.batch_config import BatchConfig
from joseph_mini.batch_replay import ReplayDay, _DecisionSettings
from joseph_mini.batch_timers import TimerHost
from joseph_mini.oms import TimerSubscription
from joseph_mini.trading.models import Bar

ZONE = ZoneInfo("Asia/Shanghai")
CONTRACTS = ("CFFEX.IF2503", "CFFEX.IH2503", "CFFEX.IC2503", "CFFEX.IM2503", "CFFEX.IF2506")
WINDOWS = ((time(9, 30), time(11, 30)), (time(13, 0), time(15, 0)))
EVERY = timedelta(minutes=30)
LAST_DECISION = time(14, 30)
CAPITAL = 100_000_000.0


def trading_days(count: int) -> list[date]:
    days, day = [], date(2025, 1, 6)
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def synthetic_rows(days: list[date], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    price = {symbol: 3000.0 + 500 * index for index, symbol in enumerate(CONTRACTS)}
    rows = []
    for day in days:
        for start, end in WINDOWS:
            stamp = datetime.combine(day, start, tzinfo=ZONE)
            close = datetime.combine(day, end, tzinfo=ZONE)
            while stamp < close:
                stamp += timedelta(minutes=1)
                for symbol in CONTRACTS:
                    opened = price[symbol]
                    price[symbol] = round(opened * (1 + rng.gauss(0, 0.0005)), 1)
                    rows.append(
                        {
                            "symbol": symbol,
                            "interval": 1,
                            "timestamp": stamp,
                            "open": opened,
                            "close": price[symbol],
                        }
                    )
    return rows


def expected_boundaries(days: list[date]) -> tuple[set[datetime], set[datetime]]:
    """Valid (fired) and excluded-open boundaries of a 30-minute grid from each session open."""
    valid, opens = set(), set()
    for day in days:
        first = datetime.combine(day, WINDOWS[0][0], tzinfo=ZONE)
        last = datetime.combine(day, WINDOWS[-1][1], tzinfo=ZONE)
        stamp = first
        while stamp <= last:
            for start, end in WINDOWS:
                lo = datetime.combine(day, start, tzinfo=ZONE)
                hi = datetime.combine(day, end, tzinfo=ZONE)
                if stamp == lo:
                    opens.add(stamp)
                elif lo < stamp <= hi:
                    valid.add(stamp)
            stamp += EVERY
    return valid, opens


def target(stamp: datetime, symbol: str) -> float:
    return float((stamp.hour * 60 + stamp.minute + CONTRACTS.index(symbol)) % 4)


class _Synthetic:
    session_admission = False
    decision_timing = "next_open"
    planning = "calendar"
    warmup_sessions = 0

    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows

    def _bars(self) -> dict[date, list[Bar]]:
        by_day: dict[date, list[Bar]] = {}
        for row in self.rows:
            stamp = row["timestamp"]
            by_day.setdefault(stamp.date(), []).append(
                Bar(
                    symbol=row["symbol"],
                    timestamp=stamp,
                    open_time=stamp - timedelta(minutes=1),
                    trading_date=stamp.date(),
                    open=row["open"],
                    high=max(row["open"], row["close"]),
                    low=min(row["open"], row["close"]),
                    close=row["close"],
                    volume=1000,
                )
            )
        return by_day

    def opportunities(self, bars: list[Bar]) -> list[tuple[str, float, set[str], dict[str, Bar]]]:
        return []

    def prepare(self, start: date, end: date, events: Any) -> dict[date, Any]:
        plans = {}
        for day, bars in self._bars().items():
            last = {bar.symbol: bar for bar in bars}
            plan = ReplayDay(
                opportunities=self.opportunities(bars),
                settlement_price={s: bar.close for s, bar in last.items()},
                margin_rates=dict.fromkeys(last, 0.1),
                multiplier=dict.fromkeys(last, 10),
                settlement_timestamp=max(bar.timestamp for bar in bars),
                bars=[{bar.symbol: bar} for bar in bars],
            )
            plans[day] = lambda positions, plan=plan: plan
        return plans


class LegacyBarStrategy(_Synthetic):
    """Bar-only: one next-open opportunity per contract at each 30-minute bar."""

    def opportunities(self, bars: list[Bar]) -> list[tuple[str, float, set[str], dict[str, Bar]]]:
        return [
            (bar.symbol, target(bar.timestamp, bar.symbol), {bar.symbol}, {bar.symbol: bar})
            for bar in bars
            if bar.timestamp.minute % 30 == 0 and bar.timestamp.time() <= LAST_DECISION
        ]


class TimerStrategy(_Synthetic):
    """The same targets from a host-scheduled 30-minute periodic timer."""

    timer_subscriptions = (TimerSubscription("every-30m", "periodic", every=EVERY),)

    def __init__(self, rows: list[dict[str, Any]]):
        super().__init__(rows)
        self.invocations: list[str] = []

    def decide_timer(self, invocation: Any, view: Any) -> dict[str, float]:
        self.invocations.append(invocation.identity)
        stamp = invocation.boundary.astimezone(ZONE)
        if stamp.time() > LAST_DECISION:
            return {}
        return {symbol: target(stamp, symbol) for symbol in CONTRACTS}


def config(days: list[date]) -> BatchConfig:
    return BatchConfig.model_validate(
        {
            "start": days[0],
            "end": days[-1],
            "portfolios": [{"id": "p", "klass": "ActiveEqualNotional"}],
            "accounts": [{"id": "a", "initial_capital": CAPITAL}],
            "strategies": [{"id": "s", "portfolio": "p", "accounts": ["a"], "klass": "S"}],
            "dal": {"sources": {"future-bar-minute": ["synthetic"]}},
            "trading_gateway": {"params": {"fill_timing": "next_open"}},
            "trading_sessions": {
                "timezone": "Asia/Shanghai",
                "windows": [
                    {"start": start.isoformat("minutes"), "end": end.isoformat("minutes")}
                    for start, end in WINDOWS
                ],
            },
        }
    )


def replay(path: str, rows: list[dict[str, Any]], days: list[date]) -> dict[str, Any]:
    cfg = config(days)
    strategy: Any
    timers = None
    if path == "timer":
        strategy = TimerStrategy(rows)
        assert cfg.trading_sessions is not None
        calendar = {days[0] - timedelta(days=n): (False, None) for n in range(1, 15)} | {
            days[0] + timedelta(days=n): (days[0] + timedelta(days=n) in days, None)
            for n in range((days[-1] - days[0]).days + 1)
        }
        timers = TimerHost(
            strategy,
            strategy.timer_subscriptions,
            cfg.trading_sessions.template(),
            calendar,
            rows,
            {1},
        )
    else:
        strategy = LegacyBarStrategy(rows)
    results = _replay(
        cfg,
        strategy,
        {},
        CAPITAL,
        Costs(rate=0.0001),
        _DecisionSettings("next_open", None),
        cfg.accounts[0],
        None,
        timers,
    )
    fills = [
        (fill.symbol, fill.timestamp.isoformat(), fill.fill_quantity, fill.fill_price)
        for _, result in results
        for fill in result.fills
    ]
    report: dict[str, Any] = {
        "days_replayed": len(results),
        "fills": len(fills),
        "fills_digest": hashlib.sha256(json.dumps(fills).encode()).hexdigest()[:16],
        "terminal_capital": round(results[-1][1].capital, 6),
    }
    if timers is not None:
        report["timer"] = strategy.invocations, timers.not_executed, timers.decisions
    return report


def measure(path: str, rows: list[dict[str, Any]], days: list[date]) -> dict[str, Any]:
    began = clock.perf_counter()
    report = replay(path, rows, days)
    report["wall_seconds"] = round(clock.perf_counter() - began, 3)
    tracemalloc.start()
    replay(path, rows, days)
    report["peak_traced_mib"] = round(tracemalloc.get_traced_memory()[1] / 2**20, 2)
    tracemalloc.stop()
    return report


def boundary_counts(timer: Any, days: list[date]) -> dict[str, Any]:
    invocations, not_executed, decisions = timer
    valid, opens = expected_boundaries(days)
    fired = Counter(datetime.fromisoformat(item.split("@", 1)[1]) for item in invocations)
    skipped = Counter(
        (datetime.fromisoformat(item["boundary"]), item["status"], item["reason"])
        for item in not_executed
    )
    return {
        "expected_valid": len(valid),
        "fired": sum(fired.values()),
        "duplicate_fired": sum(count - 1 for count in fired.values()),
        "missed_valid": len(valid - fired.keys()),
        "fired_outside_grid": len(fired.keys() - valid),
        "not_executed": dict(Counter(f"{s}: {r}" for _, s, r in skipped.elements())),
        "excluded_opens_expected": len(opens),
        "excluded_opens_unrecorded": len(opens - {stamp for stamp, _, _ in skipped}),
        "target_rows": len(decisions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, action="append", help="trading days per size")
    parser.add_argument("--seed", type=int, default=20250106)
    args = parser.parse_args()
    sizes = []
    for count in args.days or [5, 20]:
        days = trading_days(count)
        rows = synthetic_rows(days, args.seed)
        legacy = measure("legacy", rows, days)
        timer = measure("timer", rows, days)
        counts = boundary_counts(timer.pop("timer"), days)
        sizes.append(
            {
                "contracts": len(CONTRACTS),
                "days": count,
                "minute_bars": len(rows),
                "legacy_bar_only": legacy,
                "timer": timer,
                "boundaries": counts,
                "same_fills_and_capital": all(
                    legacy[key] == timer[key]
                    for key in ("fills", "fills_digest", "terminal_capital")
                ),
            }
        )
    print(
        json.dumps({"seed": args.seed, "python": sys.version.split()[0], "sizes": sizes}, indent=2)
    )


if __name__ == "__main__":
    main()
