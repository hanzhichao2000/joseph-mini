"""Diagnostic adapter from unverified capture bytes to the miniature day engine."""

import json
import math
import re
from datetime import date, datetime, time, timedelta
from io import BytesIO

import pandas as pd
from cost_stub import Costs

from joseph_mini.trading.day_engine import TradingDayEngine
from joseph_mini.trading.models import Bar


def select_bar(bars, timestamp, symbol):
    try:
        return bars[(timestamp, symbol)]
    except KeyError as exc:
        raise ValueError(f"missing physical bar: {timestamp} {symbol}") from exc


def coordinate(rows, day, symbol, field):
    matches = [
        row
        for row in rows
        if str(row["trading_date"])[:10] == day.isoformat() and row["symbol"] == symbol
    ]
    if len(matches) != 1:
        raise ValueError(f"missing or duplicate {field} coordinate: {day} {symbol}")
    return float(matches[0][field])


def replay_capture_days(
    capture,
    *,
    days,
    notional_basis,
    projected_targets=None,
    expected_decisions=None,
    finalize=False,
):
    if projected_targets is None:
        raise ValueError("explicit projected targets are required; captured decisions are weights")
    margin_manifest = json.loads(capture.margin)
    schema = margin_manifest.get("schema_version")
    full_margin = f"{capture.namespace}-full-margin/v1"
    if (
        schema == full_margin
        and margin_manifest.get("selection_policy", "legacy-prior-session") != "trading-date"
    ):
        raise ValueError("legacy margin policy requires wire reprojection")
    if schema not in {full_margin, f"{capture.namespace}-margin-rules/v1"}:
        raise ValueError("unsupported margin schema")
    decisions = pd.read_parquet(BytesIO(capture.decisions))
    if (
        not isinstance(decisions.index, pd.DatetimeIndex)
        or decisions.index.tz is not None
        or decisions.index.hasnans
        or decisions.index.has_duplicates
        or not decisions.index.is_monotonic_increasing
    ):
        raise ValueError("decision timestamps must be ordered, unique and Shanghai-local")
    products = set(decisions.columns)
    if decisions.empty or decisions.columns.has_duplicates or not products <= {"IC", "IF", "IM"}:
        raise ValueError("invalid decision products or empty decisions")
    days = tuple(days)
    if expected_decisions is not None:
        expected = pd.DatetimeIndex(expected_decisions)
        selected = decisions.index[[stamp.date() in days for stamp in decisions.index]]
        if not selected.equals(expected):
            raise ValueError("decision calendar coordinates mismatch")
    physical = pd.read_parquet(BytesIO(capture.physical))
    daily = pd.read_parquet(BytesIO(capture.settlement_daily)).to_dict("records")
    rules = json.loads(capture.margin_rules)
    mappings = json.loads(capture.mapping)
    metadata = json.loads(capture.metadata)
    multipliers, fill_rates = {}, {}
    engine = TradingDayEngine(
        initial_capital=notional_basis,
        multiplier=multipliers,
        margin_rate=fill_rates,
        cost_inputs=Costs(rate=0.0001, multiplier=multipliers),
        session_admission=True,
    )
    managed = {}
    results = []
    for day in days:
        mapping = mappings.get(day.isoformat())
        allowed_missing = {"IM"} if day < date(2022, 7, 22) else set()
        if (
            not isinstance(mapping, dict)
            or not mapping
            or products - set(mapping) - allowed_missing
            or set(mapping) - products
            or allowed_missing & set(mapping)
            or any(
                not isinstance(symbol, str)
                or re.fullmatch(rf"CFFEX\.{product}[0-9]{{2}}(?:0[1-9]|1[0-2])", symbol) is None
                for product, symbol in mapping.items()
            )
            or len(set(mapping.values())) != len(mapping)
        ):
            raise ValueError(f"invalid dated product mapping: {day}")
        if not any(stamp.date() == day for stamp in decisions.index):
            raise ValueError(f"missing decision coordinates: {day}")
        bars = {}
        for row in physical.itertuples(index=False):
            timestamp = row.timestamp.tz_convert("Asia/Shanghai").tz_localize(None).to_pydatetime()
            if timestamp.date() != day:
                continue
            key = (timestamp, row.symbol)
            if key in bars:
                raise ValueError("duplicate physical bar")
            bars[key] = Bar(
                timestamp=timestamp,
                open_time=timestamp - timedelta(minutes=5),
                trading_date=day,
                symbol=row.symbol,
                open=row.open,
                high=row.high,
                low=row.low,
                close=row.close,
                volume=row.volume,
            )
        for product, symbol in mapping.items():
            managed.setdefault(product, set()).add(symbol)
            for relevant in managed[product]:
                entries = [
                    entry
                    for entry in metadata[f"{day.isoformat()}:{product}"]
                    if entry["symbol"] == relevant
                ]
                if len(entries) != 1:
                    raise ValueError("contract metadata missing or ambiguous")
                multiplier = float(entries[0]["multiplier"])
                if relevant in multipliers and multipliers[relevant] != multiplier:
                    raise ValueError("contract multiplier changed")
                multipliers[relevant] = multiplier
        symbols = set().union(*managed.values())
        prices = {symbol: coordinate(daily, day, symbol, "settle") for symbol in symbols}
        rates = {symbol: coordinate(rules, day, symbol, "margin_rate") for symbol in symbols}
        fill_rates.update(rates)
        opportunities = []
        for timestamp, weights in decisions.iterrows():
            timestamp = timestamp.to_pydatetime()
            if timestamp.date() != day:
                continue
            if not all(
                math.isfinite(float(weight)) and abs(float(weight)) <= 1 for weight in weights
            ):
                raise ValueError("decision weights must be finite and within signal bounds")
            # The futures producer lists a slice in product order; the engine
            # keeps the order it is given.
            for product, symbol in sorted(mapping.items()):
                try:
                    target = projected_targets[(timestamp, product)]
                except KeyError as exc:
                    raise ValueError("missing projected target") from exc
                if not math.isfinite(float(target)):
                    raise ValueError("projected target must be finite")
                opportunity = {s: select_bar(bars, timestamp, s) for s in managed[product]}
                opportunities.append((symbol, float(target), managed[product].copy(), opportunity))
        result = engine.replay_target_day(
            trading_date=day,
            opportunities=opportunities,
            settlement_price=prices,
            margin_rates=rates,
            settlement_timestamp=datetime.combine(day, time(15)),
            finalize=finalize and day == days[-1],
        )
        results.append(result)
        held = {position.symbol for position in result.positions}
        for product, symbol in mapping.items():
            managed[product].intersection_update(held | {symbol})
    return tuple(results)
