"""Pinned synthetic Tick economics and settlement input for a bounded Batch run."""

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any

from joseph_dal.execution_costs import CostRecord

from joseph_mini.batch_tick_admission import reject_submicrosecond
from joseph_mini.batch_tick_costs import FrozenTickCosts


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate tick terms key")
        result[key] = value
    return result


def _utc(value: Any) -> datetime:
    if type(value) is not str:
        raise ValueError("tick terms require an ISO UTC timestamp")
    reject_submicrosecond(value)
    try:
        result = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError("tick terms require an ISO UTC timestamp") from None
    if result.utcoffset() != timedelta(0):
        raise ValueError("tick terms require a UTC timestamp")
    return result


def _num(value: Any, *, positive: bool = False) -> float:
    if type(value) not in (float, int):
        raise ValueError("invalid tick terms number")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError("invalid tick terms number") from None
    if (
        not isfinite(number)
        or number < 0
        or (positive and number == 0)
        or (type(value) is int and int(number) != value)
    ):
        raise ValueError("invalid tick terms number")
    return number


def _lot(value: Any) -> int:
    if type(value) is not int or value < 0 or int(float(value)) != value:
        raise ValueError("invalid tick risk limit")
    return value


@dataclass(frozen=True)
class TickTerms:
    days: tuple[date, ...]
    costs: FrozenTickCosts
    risk: dict[str, Any]
    settlements: dict[date, dict[str, float]]
    margins: dict[date, dict[str, float]]
    settlement_known: dict[date, dict[str, datetime]]


def load_tick_terms(
    *,
    path: Path,
    expected_sha256: str,
    expected_fee_revision: str,
    window_start: datetime,
    window_end: datetime,
    contracts: tuple[str, ...],
    account_id: str,
) -> TickTerms:
    """Read independently pinned records; no strategy or provider supplies the pin."""
    try:
        content = path.read_bytes()
        if sha256(content).hexdigest() != expected_sha256:
            raise ValueError("tick terms digest mismatch")
        data = json.loads(content, object_pairs_hook=_unique)
        if type(data) is not dict or set(data) != {"schema", "known_at", "risk", "records"}:
            raise ValueError("invalid tick terms document")
        if data["schema"] != "tick-terms-v1" or _utc(data["known_at"]) > window_start:
            raise ValueError("tick terms are not known at window start")
        risk = data["risk"]
        if type(risk) is not dict or set(risk) != {"account_id", "revision", "contracts"}:
            raise ValueError("invalid tick risk terms")
        if (
            risk["account_id"] != account_id
            or type(risk["revision"]) is not str
            or not risk["revision"].strip()
            or type(risk["contracts"]) is not dict
            or set(risk["contracts"]) != set(contracts)
        ):
            raise ValueError("tick risk scope does not match account or contracts")
        specs = {}
        for symbol in contracts:
            spec = risk["contracts"][symbol]
            if type(spec) is not dict or set(spec) != {
                "valid_from",
                "valid_until",
                "allowed",
                "max_long",
                "max_short",
            }:
                raise ValueError("invalid tick contract risk terms")
            start, end = _utc(spec["valid_from"]), _utc(spec["valid_until"])
            allowed = spec["allowed"]
            if (
                start > window_start
                or end <= window_end
                or type(allowed) is not list
                or not allowed
                or any(
                    type(pair) is not list
                    or len(pair) != 2
                    or pair[0] not in ("BUY", "SELL")
                    or pair[1] not in ("OPEN", "CLOSE_TODAY", "CLOSE_YESTERDAY")
                    for pair in allowed
                )
                or len({tuple(pair) for pair in allowed}) != len(allowed)
            ):
                raise ValueError("invalid tick risk validity or permissions")
            specs[symbol] = {
                "valid_from": start,
                "valid_until": end,
                "allowed": tuple(tuple(pair) for pair in allowed),
                "max_long": _lot(spec["max_long"]),
                "max_short": _lot(spec["max_short"]),
            }
        if type(data["records"]) is not list or not data["records"]:
            raise ValueError("tick terms records are missing")
        records = []
        settlements: dict[date, dict[str, float]] = {}
        margins: dict[date, dict[str, float]] = {}
        settlement_known: dict[date, dict[str, datetime]] = {}
        for row in data["records"]:
            fields = {
                "symbol",
                "day",
                "known_at",
                "multiplier",
                "rate",
                "fixed_per_lot",
                "close_rate",
                "close_today_rate",
                "close_fixed_per_lot",
                "close_today_fixed_per_lot",
                "margin_rate",
                "settlement",
                "settlement_known_at",
            }
            if type(row) is not dict or set(row) != fields or row["symbol"] not in contracts:
                raise ValueError("invalid tick contract day terms")
            day = date.fromisoformat(row["day"])
            if type(row["day"]) is not str or day.isoformat() != row["day"]:
                raise ValueError("invalid tick terms day")
            symbol = row["symbol"]
            if symbol in settlements.setdefault(day, {}):
                raise ValueError("duplicate tick contract day terms")
            known = _utc(row["known_at"])
            if known > window_start:
                raise ValueError("tick cost was not known at window start")
            records.append(
                CostRecord(
                    symbol,
                    day,
                    known,
                    _num(row["rate"]),
                    _num(row["fixed_per_lot"]),
                    _num(row["multiplier"], positive=True),
                    _num(row["close_rate"]),
                    _num(row["close_today_rate"]),
                    _num(row["close_fixed_per_lot"]),
                    _num(row["close_today_fixed_per_lot"]),
                )
            )
            margin = _num(row["margin_rate"], positive=True)
            if margin > 1:
                raise ValueError("tick margin exceeds one")
            margins.setdefault(day, {})[symbol] = margin
            settlements[day][symbol] = _num(row["settlement"], positive=True)
            settlement_known.setdefault(day, {})[symbol] = _utc(row["settlement_known_at"])
        days = tuple(sorted(settlements))
        if any(set(settlements[d]) != set(contracts) for d in days):
            raise ValueError("tick terms lack complete contract coverage")
        coverage = frozenset((symbol, day) for day in days for symbol in contracts)
        costs = FrozenTickCosts(
            expected_revision=expected_fee_revision,
            window_start=window_start,
            window_end=window_end,
            records=records,
            coverage=coverage,
        )
        return TickTerms(
            days,
            costs,
            {"account_id": account_id, "revision": risk["revision"], "contracts": specs},
            settlements,
            margins,
            settlement_known,
        )
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise ValueError(f"invalid pinned tick terms: {type(exc).__name__}") from None
