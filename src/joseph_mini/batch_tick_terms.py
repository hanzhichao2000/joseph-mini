"""Pinned synthetic Tick economics and settlement input for a bounded Batch run."""

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
from math import isfinite
from pathlib import Path
from typing import Any, cast

from joseph_dal.execution_costs import CostRecord

from joseph_mini.batch_tick_admission import reject_submicrosecond
from joseph_mini.batch_tick_costs import FrozenTickCosts
from joseph_mini.trading.position import MarginRate, MarginRates


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate tick terms key")
        result[key] = value
    return result


def _utc(value: Any, *, nanosecond: bool = False) -> datetime:
    if type(value) is not str:
        raise ValueError("tick terms require an ISO UTC timestamp")
    if nanosecond:
        try:
            exact = import_module("joseph_api.clock").EpochNanosecond
            try:
                reject_submicrosecond(value)
            except ValueError:
                return cast(datetime, exact.parse(value))
            return cast(datetime, exact.from_datetime(datetime.fromisoformat(value)))
        except (ImportError, ValueError, TypeError):
            raise ValueError("tick terms require an exact ISO UTC timestamp") from None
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
    margins: dict[date, dict[str, MarginRate]]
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
    precision: str = "microsecond",
) -> TickTerms:
    """Read independently pinned records; no strategy or provider supplies the pin."""
    if precision not in ("microsecond", "nanosecond"):
        raise ValueError("unsupported tick terms precision")

    def parse_clock(value: Any) -> datetime:
        return _utc(value, nanosecond=precision == "nanosecond")

    try:
        content = path.read_bytes()
        if sha256(content).hexdigest() != expected_sha256:
            raise ValueError("tick terms digest mismatch")
        data = json.loads(content, object_pairs_hook=_unique)
        if type(data) is not dict or set(data) != {"schema", "known_at", "risk", "records"}:
            raise ValueError("invalid tick terms document")
        expected_schema = "tick-terms-v2-ns" if precision == "nanosecond" else "tick-terms-v1"
        if data["schema"] != expected_schema or parse_clock(data["known_at"]) > window_start:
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
            start, end = parse_clock(spec["valid_from"]), parse_clock(spec["valid_until"])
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
        margins: dict[date, dict[str, MarginRate]] = {}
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
            known = parse_clock(row["known_at"])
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
            settlement_known.setdefault(day, {})[symbol] = parse_clock(row["settlement_known_at"])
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


@dataclass(frozen=True, slots=True)
class ResearchTickRecord:
    """Source-preserving exact daily economics for an explicit research assumption."""

    symbol: str
    day: date
    known_at: datetime
    published_at: datetime | None
    effective_from: datetime
    effective_until: datetime
    research_available_at: datetime
    multiplier: Decimal
    rate: Decimal
    fixed_per_lot: Decimal
    close_rate: Decimal
    close_today_rate: Decimal
    close_fixed_per_lot: Decimal
    close_today_fixed_per_lot: Decimal
    margin_rate_long: Decimal
    margin_rate_short: Decimal
    hedge_margin_rate_long: Decimal
    hedge_margin_rate_short: Decimal
    opening_fee_price_ceiling: Decimal
    settlement: Decimal
    settlement_known_at: datetime
    settlement_published_at: datetime | None
    settlement_research_available_at: datetime
    source_reference: str
    close_fee_price_ceiling: Decimal | None = None
    close_today_fee_price_ceiling: Decimal | None = None

    def _rates(self, hedge_class: str) -> tuple[Decimal, Decimal]:
        if hedge_class == "speculative":
            return self.margin_rate_long, self.margin_rate_short
        elif hedge_class == "hedge":
            return self.hedge_margin_rate_long, self.hedge_margin_rate_short
        else:
            raise ValueError("unknown research account hedge class")

    def margin_rates(self, hedge_class: str) -> MarginRates:
        """Use the same selected daily rates for fills, settlement and risk."""
        long_rate, short_rate = self._rates(hedge_class)
        if any(Decimal(str(float(rate))) != rate for rate in (long_rate, short_rate)):
            raise ValueError("research margin is not representable by the installed host")
        return MarginRates(float(long_rate), float(short_rate))

    def exact_economics(self, hedge_class: str) -> dict[str, str]:
        """Return reduced rationals from source decimals, never from floats."""
        long_rate, short_rate = self._rates(hedge_class)
        amounts = {
            "multiplier_exact": self.multiplier,
            "margin_rate_long_exact": long_rate,
            "margin_rate_short_exact": short_rate,
            "opening_fee_rate_exact": self.rate,
            "opening_fee_fixed_per_lot_exact": self.fixed_per_lot,
            "opening_fee_price_ceiling_exact": self.opening_fee_price_ceiling,
        }
        result = {}
        for name, value in amounts.items():
            exact = Fraction(value)
            result[name] = f"{exact.numerator}/{exact.denominator}"
        return result


@dataclass(frozen=True, slots=True)
class ResearchRiskContract:
    symbol: str
    valid_from: datetime
    valid_until: datetime
    allowed: tuple[tuple[str, str], ...]
    max_long: int
    max_short: int


@dataclass(frozen=True, slots=True)
class ResearchTickTerms:
    """Validated source and assumptions, not a live fee resolver or admission proof."""

    source_revision: str
    known_at: datetime
    assumption_reason: str
    assumption_from: datetime
    assumption_until: datetime
    assumption_fields: tuple[str, ...]
    account_id: str
    hedge_class: str
    risk_revision: str
    risk_contracts: tuple[ResearchRiskContract, ...]
    records: tuple[ResearchTickRecord, ...]
    terms_sha256: str


def load_research_tick_terms(
    *,
    path: Path,
    expected_sha256: str,
    contracts: tuple[str, ...],
    account_id: str,
    precision: str = "microsecond",
) -> ResearchTickTerms:
    """Validate an im-b source without changing its original timestamps.

    The caller must independently establish revision provenance, trading sessions,
    field-level assumptions and all cross-repository capabilities before replay.
    """
    from decimal import Decimal, InvalidOperation
    from zoneinfo import ZoneInfo

    from joseph_mini.batch_config import canonical_physical_product

    if precision not in ("microsecond", "nanosecond"):
        raise ValueError("unsupported research terms precision")

    def clock(value: Any) -> datetime:
        return _utc(value, nanosecond=precision == "nanosecond")

    def optional_clock(value: Any) -> datetime | None:
        return None if value is None else clock(value)

    def decimal(value: Any, *, positive: bool = False, maximum: Decimal | None = None) -> Decimal:
        if type(value) is not str or not value or value.strip() != value:
            raise ValueError("research economics require decimal strings")
        try:
            result = Decimal(value)
        except InvalidOperation:
            raise ValueError("invalid research decimal") from None
        if (
            not result.is_finite()
            or result < 0
            or (positive and not result)
            or (maximum is not None and result > maximum)
        ):
            raise ValueError("invalid research decimal")
        return result

    def nonempty(value: Any) -> str:
        if type(value) is not str or not value.strip() or value != value.strip():
            raise ValueError("missing research provenance")
        return value

    try:
        content = path.read_bytes()
        digest = sha256(content).hexdigest()
        if digest != expected_sha256:
            raise ValueError("research terms digest mismatch")
        data = json.loads(content, object_pairs_hook=_unique)
        if (
            type(data) is not dict
            or set(data)
            != {"schema", "source_revision", "known_at", "research_assumption", "risk", "records"}
            or data["schema"] != "tick-terms-im-b-v1"
        ):
            raise ValueError("invalid research terms schema")
        revision = nonempty(data["source_revision"])
        if len(revision) != 64 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("invalid research source revision")
        known_at = clock(data["known_at"])
        assumption = data["research_assumption"]
        if (
            type(assumption) is not dict
            or set(assumption) != {"id", "reason", "valid_from", "valid_until", "fields"}
            or assumption["id"] != "im-b"
        ):
            raise ValueError("invalid research assumption")
        reason = nonempty(assumption["reason"])
        start, end = clock(assumption["valid_from"]), clock(assumption["valid_until"])
        fields = assumption["fields"]
        permitted_fields = {"terms", "settlement"}
        if (
            start >= end
            or type(fields) is not list
            or not fields
            or any(type(item) is not str or item not in permitted_fields for item in fields)
            or len(set(fields)) != len(fields)
        ):
            raise ValueError("invalid research assumption scope")
        risk = data["risk"]
        if (
            type(risk) is not dict
            or set(risk) != {"account_id", "hedge_class", "revision", "contracts"}
            or risk["account_id"] != account_id
            or risk["hedge_class"] not in ("speculative", "hedge")
        ):
            raise ValueError("invalid research account")
        risk_revision = nonempty(risk["revision"])
        specs = risk["contracts"]
        if (
            type(specs) is not dict
            or set(specs) != set(contracts)
            or not contracts
            or len(set(contracts)) != len(contracts)
            or any(canonical_physical_product(symbol) != "CFFEX.IM" for symbol in contracts)
        ):
            raise ValueError("invalid research contract scope")
        risk_contracts = []
        for symbol in sorted(contracts):
            spec = specs[symbol]
            if type(spec) is not dict or set(spec) != {
                "valid_from",
                "valid_until",
                "allowed",
                "max_long",
                "max_short",
            }:
                raise ValueError("invalid research risk contract")
            risk_start, risk_end = clock(spec["valid_from"]), clock(spec["valid_until"])
            allowed = spec["allowed"]
            if (
                risk_start >= risk_end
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
                raise ValueError("invalid research risk permissions")
            risk_contracts.append(
                ResearchRiskContract(
                    symbol,
                    risk_start,
                    risk_end,
                    tuple(tuple(pair) for pair in allowed),
                    _lot(spec["max_long"]),
                    _lot(spec["max_short"]),
                )
            )
        names = {
            "symbol",
            "day",
            "known_at",
            "published_at",
            "effective_from",
            "effective_until",
            "research_available_at",
            "multiplier",
            "rate",
            "fixed_per_lot",
            "close_rate",
            "close_today_rate",
            "close_fixed_per_lot",
            "close_today_fixed_per_lot",
            "margin_rate_long",
            "margin_rate_short",
            "hedge_margin_rate_long",
            "hedge_margin_rate_short",
            "opening_fee_price_ceiling",
            "settlement",
            "settlement_known_at",
            "settlement_published_at",
            "settlement_research_available_at",
            "source_reference",
        }
        if type(data["records"]) is not list or not data["records"]:
            raise ValueError("research records are missing")
        records = []
        seen = set()
        for row in data["records"]:
            optional = {"close_fee_price_ceiling", "close_today_fee_price_ceiling"}
            if (
                type(row) is not dict
                or not names <= set(row)
                or set(row) - names - optional
                or row["symbol"] not in contracts
            ):
                raise ValueError("invalid research daily terms")
            day = date.fromisoformat(row["day"])
            if type(row["day"]) is not str or row["day"] != day.isoformat():
                raise ValueError("invalid research day")
            key = (row["symbol"], day)
            if key in seen:
                raise ValueError("duplicate research daily terms")
            seen.add(key)
            effective_from, effective_until = (
                clock(row["effective_from"]),
                clock(row["effective_until"]),
            )
            available, published = (
                clock(row["research_available_at"]),
                optional_clock(row["published_at"]),
            )
            settlement_available = clock(row["settlement_research_available_at"])
            settlement_published = optional_clock(row["settlement_published_at"])
            settlement_floor = datetime(
                day.year, day.month, day.day, 17, tzinfo=ZoneInfo("Asia/Shanghai")
            ).astimezone(UTC)
            if (
                effective_from >= effective_until
                or not start <= available < end
                or (published is not None and available < published)
                or settlement_available < settlement_floor
                or (
                    settlement_published is not None and settlement_available < settlement_published
                )
                or not start <= settlement_available < end
                or "terms" not in fields
                or "settlement" not in fields
            ):
                raise ValueError("invalid research availability or effective interval")
            records.append(
                ResearchTickRecord(
                    row["symbol"],
                    day,
                    clock(row["known_at"]),
                    published,
                    effective_from,
                    effective_until,
                    available,
                    decimal(row["multiplier"], positive=True),
                    decimal(row["rate"]),
                    decimal(row["fixed_per_lot"]),
                    decimal(row["close_rate"]),
                    decimal(row["close_today_rate"]),
                    decimal(row["close_fixed_per_lot"]),
                    decimal(row["close_today_fixed_per_lot"]),
                    decimal(row["margin_rate_long"], positive=True, maximum=Decimal(1)),
                    decimal(row["margin_rate_short"], positive=True, maximum=Decimal(1)),
                    decimal(row["hedge_margin_rate_long"], positive=True, maximum=Decimal(1)),
                    decimal(row["hedge_margin_rate_short"], positive=True, maximum=Decimal(1)),
                    decimal(row["opening_fee_price_ceiling"], positive=True),
                    decimal(row["settlement"], positive=True),
                    clock(row["settlement_known_at"]),
                    settlement_published,
                    settlement_available,
                    nonempty(row["source_reference"]),
                    decimal(row["close_fee_price_ceiling"], positive=True)
                    if row.get("close_fee_price_ceiling") is not None
                    else None,
                    decimal(row["close_today_fee_price_ceiling"], positive=True)
                    if row.get("close_today_fee_price_ceiling") is not None
                    else None,
                )
            )
        days = {row.day for row in records}
        if seen != {(symbol, day) for symbol in contracts for day in days}:
            raise ValueError("incomplete daily research contract terms")
        return ResearchTickTerms(
            revision,
            known_at,
            reason,
            start,
            end,
            tuple(fields),
            account_id,
            risk["hedge_class"],
            risk_revision,
            tuple(risk_contracts),
            tuple(sorted(records, key=lambda r: (r.day, r.symbol))),
            digest,
        )
    except (OSError, TypeError, ValueError, KeyError, OverflowError) as exc:
        raise ValueError(f"invalid pinned research tick terms: {type(exc).__name__}") from None
