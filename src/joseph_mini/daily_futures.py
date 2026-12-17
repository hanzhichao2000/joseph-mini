"""Decode admitted native futures daily bars for the Batch decision clock."""

from collections.abc import Generator
from contextlib import ExitStack, closing
from datetime import datetime, timedelta
from heapq import merge
from typing import Any
from zoneinfo import ZoneInfo

from joseph_api import Bar
from joseph_dal import CoverageCell
from joseph_dal.preflight import PreflightResult
from joseph_dal.streaming import ScopedRevision, Stream, open_stream
from joseph_dal.verify import AdmittedRevision

CAPABILITY = "futures_bars"
_MARKET_ZONE = ZoneInfo("Asia/Shanghai")
_FUTURES_VENUES = {"CFFEX", "SHFE", "DCE", "CZCE", "INE", "GFEX"}


def _cell_events(scoped: Any, cell: CoverageCell) -> Generator[tuple[datetime, Any], None, None]:
    """Retain the DAL cell identity, which is not included in Stream.next()."""
    if cell.day is None or not cell.symbol:
        raise ValueError("daily futures require a dated physical contract cell")
    revision = ScopedRevision(scoped.revision, frozenset({cell}), scoped.provider)
    stream: Stream[AdmittedRevision, Any] = open_stream((revision,), CAPABILITY)
    with closing(stream):
        stamp = stream.peek()
        if stamp is None:
            raise ValueError("missing admitted daily futures bar")
        bar = stream.next()
        if (
            not isinstance(bar, Bar)
            or bar.symbol != cell.symbol
            or bar.exchange not in _FUTURES_VENUES
            or not bar.symbol.startswith(f"{bar.exchange.value}.")
            or bar.freq != "1d"
            or bar.start.utcoffset() != timedelta(0)
            or bar.end.utcoffset() != timedelta(0)
            or bar.start >= bar.end
            or stamp != bar.end
            # The close defines the local trading date. A commodity night
            # session can begin on an earlier date, even before a weekend.
            or bar.end.astimezone(_MARKET_ZONE).date() != cell.day
            or (bar.exchange == "CFFEX" and bar.start.astimezone(_MARKET_ZONE).date() != cell.day)
        ):
            raise ValueError("invalid daily futures identity or clock")
        if stream.peek() is not None:
            raise ValueError("duplicate daily futures bar")
    yield (
        stamp,
        {
            "day": cell.day.isoformat(),
            "subject": cell.symbol,
            "symbol": bar.symbol,
            "timestamp": stamp.isoformat(),
            "known_at": stamp.isoformat(),
            "start": bar.start.isoformat(),
            "open": bar.open,
            "high": bar.high,
            "low": bar.low,
            "close": bar.close,
            "volume": bar.volume,
            "open_interest": bar.open_interest,
            "extra": dict(bar.extra),
        },
    )


def daily_events(
    result: PreflightResult, cells: set[CoverageCell] | None
) -> Generator[tuple[datetime, Any], None, None]:
    """Stream native bars only at their supplied end time and within admitted scopes."""
    with ExitStack() as stack:
        streams: list[Generator[tuple[datetime, Any], None, None]] = []
        for scoped in sorted(result.revisions, key=lambda item: item.revision.record.revision_id):
            selected = scoped.scope if cells is None else scoped.scope & cells
            streams.extend(
                stack.enter_context(closing(_cell_events(scoped, cell)))
                for cell in sorted(selected, key=str)
            )
        yield from merge(*streams, key=lambda item: item[0])


OPEN_CAPABILITY = "futures_open"


def execution_points(
    day: Any, symbol: str, daily: list[Any], opens: list[tuple[datetime, Any]]
) -> list[dict[str, Any]]:
    """Validate an independently admitted opening observation and a daily close."""
    from math import isfinite

    if len(daily) != 1 or len(opens) != 1:
        raise ValueError(f"missing or duplicate daily opening inputs for {symbol} on {day}")
    closed = daily[0]
    emitted, observation = opens[0]
    if not isinstance(observation, dict) or closed.get("symbol") != symbol:
        raise ValueError("invalid opening observation")
    try:
        start = datetime.fromisoformat(closed["start"])
        end = datetime.fromisoformat(closed["timestamp"])
        stamp = datetime.fromisoformat(observation["timestamp"])
        known = datetime.fromisoformat(observation["known_at"])
        session_open = datetime.fromisoformat(observation["session_open"])
        price, capacity = observation["price"], observation["capacity"]
        if (
            observation["symbol"] != symbol
            or observation["subject"] != symbol
            or observation["day"] != day.isoformat()
            or stamp.utcoffset() != timedelta(0)
            or known.utcoffset() != timedelta(0)
            or session_open.utcoffset() != timedelta(0)
            or emitted != stamp
            or stamp != start
            or session_open != start
            or known > stamp
            or start >= end
            or observation["tradable"] is not True
            or isinstance(price, bool)
            or not isinstance(price, (int, float))
            or not isfinite(price)
            or price <= 0
            or isinstance(capacity, bool)
            or not isinstance(capacity, (int, float))
            or not isfinite(capacity)
            or capacity <= 0
        ):
            raise ValueError("invalid independent opening observation")
        close = closed["close"]
        if (
            isinstance(close, bool)
            or not isinstance(close, (int, float))
            or not isfinite(close)
            or close <= 0
        ):
            raise ValueError("invalid daily close")
    except (KeyError, TypeError) as exc:
        raise ValueError("missing independent opening observation fields") from exc

    def point(at: datetime, value: float, volume: float) -> dict[str, Any]:
        return {
            "day": day.isoformat(),
            "subject": symbol,
            "symbol": symbol,
            "timestamp": at.isoformat(),
            "known_at": at.isoformat(),
            "open": value,
            "high": value,
            "low": value,
            "close": value,
            "volume": volume,
            "_point_observation": True,
        }

    return [point(stamp, float(price), float(capacity)), point(end, float(close), 0.0)]


def validate_fixed_contract(symbol: str, product: str) -> None:
    """Reject product aliases and symbols outside the declared product."""
    from joseph_api.symbol_utils import extract_variety_and_date, validate_symbol_contract

    exchange, exchange_symbol = validate_symbol_contract(symbol)
    variety, month = extract_variety_and_date(exchange_symbol)
    if not 1 <= int(month[-2:]) <= 12 or product not in (variety, f"{exchange.value}.{variety}"):
        raise ValueError("daily next_open requires a physical contract of the declared product")
