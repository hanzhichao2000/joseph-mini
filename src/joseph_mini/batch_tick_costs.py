"""Frozen, independently pinned economics for one checked Tick window."""

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from importlib import import_module
from math import isfinite
from threading import Lock
from types import MappingProxyType
from typing import Any

from joseph_dal.execution_costs import CostRecord

from joseph_mini.batch_tick_memory import AdmittedTickMemory


def _number(value: Any, *, cents: bool = False, positive: bool = False) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("invalid tick cost number")  # noqa: TRY004
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("invalid tick cost number") from None
    if (
        not number.is_finite()
        or not isfinite(float(number))
        or number < 0
        or (positive and number <= 0)
    ):
        raise ValueError("invalid tick cost number")
    # Tuple inspection and exact equality do not use the caller's Decimal context.
    parts = number.as_tuple()
    exponent = parts.exponent
    assert isinstance(exponent, int)
    trailing = 0
    for digit in reversed(parts.digits):
        if digit != 0:
            break
        trailing += 1
    if cents and number != 0 and exponent + trailing < -2:
        raise ValueError("tick fixed fee must be whole cents")
    if Decimal(str(float(number))) != number:
        raise ValueError("tick cost cannot be represented without decimal change")
    return number


def _canonical_number(number: Decimal) -> str:
    """Canonical decimal coefficient and exponent without contextual rounding."""
    if number == 0:
        return "0"
    parts = number.as_tuple()
    exponent = parts.exponent
    assert isinstance(exponent, int)
    digits = "".join(str(digit) for digit in parts.digits)
    trimmed = digits.rstrip("0")
    exponent += len(digits) - len(trimmed)
    return f"{'-' if parts.sign else ''}{trimmed}e{exponent}"


def _validated_table(
    start: datetime,
    end: datetime,
    records: Iterable[CostRecord],
    coverage: frozenset[tuple[str, date]],
) -> tuple[Mapping[tuple[str, date], CostRecord], bytes]:
    if (
        not isinstance(start, datetime)
        or not isinstance(end, datetime)
        or start.utcoffset() is None
        or end.utcoffset() is None
        or start.tzinfo != end.tzinfo
        or start > end
    ):
        raise ValueError("invalid tick cost window")
    nanosecond = type(start).__module__ == "joseph_api.clock"
    if nanosecond != (type(end).__module__ == "joseph_api.clock"):
        raise ValueError("tick cost window precision differs")
    if not coverage or any(
        not isinstance(symbol, str) or not symbol or type(day) is not date
        for symbol, day in coverage
    ):
        raise ValueError("invalid tick cost coverage")
    table: dict[tuple[str, date], CostRecord] = {}
    economics: dict[str, tuple[Decimal, ...]] = {}
    payload = []
    for row in records:
        if type(row) is not CostRecord:
            raise ValueError("tick costs require immutable cost records")
        key = (row.symbol, row.trading_date)
        if key not in coverage or key in table:
            raise ValueError("unexpected or duplicate tick cost record")
        if (
            not isinstance(row.known_at, datetime)
            or row.known_at.utcoffset() is None
            or row.known_at.tzinfo != start.tzinfo
            or row.known_at > start
        ):
            raise ValueError("tick cost must be known by the window start")
        if nanosecond and type(row.known_at).__module__ != "joseph_api.clock":
            raise ValueError("nanosecond tick costs require exact known clocks")
        rates = tuple(_number(value) for value in (row.rate, row.close_rate, row.close_today_rate))
        if any(rate != 0 for rate in rates):
            raise ValueError("tick proportional costs must be explicitly zero")
        fees = tuple(
            _number(value, cents=True)
            for value in (row.fixed_per_lot, row.close_fixed_per_lot, row.close_today_fixed_per_lot)
        )
        multiplier = _number(row.multiplier, positive=True)
        terms = (*fees, multiplier)
        if row.symbol in economics and economics[row.symbol] != terms:
            raise ValueError("tick costs must remain constant across the window")
        economics[row.symbol] = terms
        snapshot = CostRecord(
            row.symbol,
            row.trading_date,
            row.known_at,
            0.0,
            float(fees[0]),
            float(multiplier),
            0.0,
            0.0,
            float(fees[1]),
            float(fees[2]),
        )
        table[key] = snapshot
        payload.append(
            {
                "symbol": row.symbol,
                "day": row.trading_date.isoformat(),
                "known_at": row.known_at.astimezone(UTC).isoformat(),
                "fees": [_canonical_number(x) for x in fees],
                "multiplier": _canonical_number(multiplier),
                "rates": ["0", "0", "0"],
            }
        )
    if set(table) != coverage:
        raise ValueError("missing tick cost coverage")
    document = {
        "schema": ("tick-costs-v3-ns" if nanosecond else "tick-costs-v2"),
        "window_start": start.astimezone(UTC).isoformat(),
        "window_end": end.astimezone(UTC).isoformat(),
        "records": sorted(payload, key=lambda row: (row["symbol"], row["day"])),
    }
    return MappingProxyType(table), json.dumps(
        document, sort_keys=True, separators=(",", ":")
    ).encode()


def tick_cost_revision(
    window_start: datetime,
    window_end: datetime,
    records: Iterable[CostRecord],
    coverage: frozenset[tuple[str, date]],
) -> str:
    """Produce a canonical revision for an upstream publisher to pin separately."""
    _, canonical = _validated_table(window_start, window_end, records, coverage)
    return sha256(canonical).hexdigest()


@dataclass(frozen=True, init=False)
class FrozenTickCosts:
    """Cost records frozen for one inclusive run window, checked against a supplied pin."""

    revision: str
    window_start: datetime
    window_end: datetime
    _records: Mapping[tuple[str, date], CostRecord]
    coverage: frozenset[tuple[str, date]]

    def __init__(
        self,
        *,
        expected_revision: str,
        window_start: datetime,
        window_end: datetime,
        records: Iterable[CostRecord],
        coverage: frozenset[tuple[str, date]],
    ) -> None:
        table, canonical = _validated_table(window_start, window_end, records, coverage)
        if (
            not isinstance(expected_revision, str)
            or sha256(canonical).hexdigest() != expected_revision
        ):
            raise ValueError("tick cost revision mismatch")
        object.__setattr__(self, "revision", expected_revision)
        object.__setattr__(self, "window_start", window_start)
        object.__setattr__(self, "window_end", window_end)
        object.__setattr__(self, "_records", table)
        object.__setattr__(self, "coverage", frozenset(coverage))

    def cost(self, symbol: str, trading_day: date, at: datetime) -> CostRecord:
        if (
            not isinstance(at, datetime)
            or at.utcoffset() is None
            or at.tzinfo != self.window_start.tzinfo
            or not self.window_start <= at <= self.window_end
        ):
            raise ValueError("tick cost access is outside the admitted window")
        try:
            return self._records[(symbol, trading_day)]
        except KeyError:
            raise ValueError("tick cost coverage is unavailable") from None


class CheckedTickSessionFactory:
    """Single-use host-owned factory binding the exact frozen costs to the gateway."""

    __slots__ = (
        "_config",
        "_costs",
        "_gateway",
        "_lock",
        "_source",
        "_source_opener",
        "_symbols",
        "_trading_day_at",
        "_used",
    )

    def __setattr__(self, name: str, value: Any) -> None:
        if hasattr(self, name):
            raise AttributeError("checked session factory is immutable")
        object.__setattr__(self, name, value)

    def __init__(
        self,
        *,
        gateway: str,
        config: Any,
        source_factory: AdmittedTickMemory,
        cost_inputs: FrozenTickCosts,
        symbols: tuple[str, ...],
        trading_day_at: Callable[..., date],
    ) -> None:
        if (
            not isinstance(cost_inputs, FrozenTickCosts)
            or type(source_factory) is not AdmittedTickMemory
        ):
            raise ValueError("checked session requires admitted source and frozen costs")
        try:
            CheckedConfig = import_module("joseph_trading_gw.checked").CheckedConfig
        except ImportError:
            raise ValueError("checked tick session is unavailable") from None
        if (
            type(config) is not CheckedConfig
            or not isinstance(gateway, str)
            or not gateway
            or not callable(trading_day_at)
            or not symbols
            or len(set(symbols)) != len(symbols)
            or set(symbols) != {symbol for symbol, _ in cost_inputs._records}
            or getattr(config, "mode", None) != "tick"
            or getattr(config, "fill_policy", None) not in ("current_book", "next_fresh_tick")
            or getattr(config, "resolution", None) not in ("microsecond", "nanosecond")
            or getattr(config, "resolution", None) != source_factory.precision
            or getattr(config, "window_start", None) != cost_inputs.window_start
            or getattr(config, "window_end", None) != cost_inputs.window_end
            or config.window_start.tzinfo != cost_inputs.window_start.tzinfo
            or config.window_end.tzinfo != cost_inputs.window_end.tzinfo
        ):
            raise ValueError("invalid checked tick session factory configuration")
        source_opener = source_factory._reserve_factory()
        try:
            source_coverage = frozenset(
                (symbol, item.day) for item in source_factory.identities for symbol in item.symbols
            )
            if source_coverage != cost_inputs.coverage or any(
                not cost_inputs.window_start <= clock <= cost_inputs.window_end
                for group in source_factory._groups
                for tick in group.ticks
                for clock in (
                    (tick.event_at, tick.available_at, tick.visible_at)
                    if getattr(config, "research_mode", None) == "im-b"
                    else (tick.event_at, tick.received_at, tick.available_at, tick.visible_at)
                )
            ):
                raise ValueError("checked source and cost coverage or window differ")
        except BaseException:
            source_factory._failed = True
            raise
        self._gateway = gateway
        self._config = config
        self._source = source_factory
        self._source_opener = source_opener
        self._costs = cost_inputs
        self._symbols = tuple(symbols)
        self._trading_day_at = trading_day_at
        self._used = False
        self._lock = Lock()

    @property
    def gateway_id(self) -> str:
        """Identity used for host preflight before the factory executes."""
        return self._gateway

    @property
    def precision(self) -> str:
        return str(self._config.resolution)

    @property
    def cost_inputs(self) -> FrozenTickCosts:
        return self._costs

    def __call__(self) -> Any:
        with self._lock:
            if self._used:
                self._source._failed = True
                raise ValueError("checked session factory has already been used")
            object.__setattr__(self, "_used", True)
            try:
                open_checked_session = import_module(
                    "joseph_trading_gw.checked"
                ).open_checked_session

                # Do not hold the input lock while running a plugin constructor.
                # Opening the reserved source is itself an atomic transition.
                with self._source._access_lock:
                    self._source._check()
                return open_checked_session(
                    self._gateway,
                    config=self._config,
                    source_factory=self._source_opener,
                    plugin_params={
                        "symbols": self._symbols,
                        "cost_inputs": self._costs,
                        "trading_day_at": self._trading_day_at,
                    },
                )
            except ImportError:
                self._source._failed = True
                raise ValueError("checked tick session is unavailable") from None
            except BaseException:
                self._source._failed = True
                raise


@dataclass(frozen=True, kw_only=True)
class ResearchCostRecord(CostRecord):
    """A source record with independently recorded research availability."""

    effective_from: datetime
    effective_until: datetime
    research_available_at: datetime
    source_reference: str
    multiplier_exact: str
    margin_rate_long_exact: str
    margin_rate_short_exact: str
    opening_fee_rate_exact: str
    opening_fee_fixed_per_lot_exact: str
    opening_fee_price_ceiling_exact: str
    close_rate_exact: str
    close_today_rate_exact: str
    close_fixed_per_lot_exact: str
    close_today_fixed_per_lot_exact: str
    speculative_long_exact: str
    speculative_short_exact: str
    hedge_long_exact: str
    hedge_short_exact: str
    close_fee_price_ceiling_exact: str | None = None
    close_today_fee_price_ceiling_exact: str | None = None
    research_mode: str = "im-b"
    research_assumption_id: str = "im-b"
    research_availability_validated: bool = False


def _research_cost_table(
    terms: Any, *, window_start: datetime, window_end: datetime
) -> tuple[Mapping[tuple[str, date], ResearchCostRecord], bytes]:
    from fractions import Fraction

    from joseph_mini.batch_tick_terms import ResearchTickTerms

    if not isinstance(terms, ResearchTickTerms):
        raise TypeError("research costs require validated research terms")
    if (
        not isinstance(window_start, datetime)
        or not isinstance(window_end, datetime)
        or window_start.utcoffset() is None
        or window_end.utcoffset() is None
        or window_start.tzinfo != window_end.tzinfo
        or not terms.assumption_from <= window_start <= window_end < terms.assumption_until
    ):
        raise ValueError("invalid research cost window")

    def ratio(value: Decimal) -> str:
        number = Fraction(value)
        return f"{number.numerator}/{number.denominator}"

    table: dict[tuple[str, date], ResearchCostRecord] = {}
    rows = []
    for item in terms.records:
        key = (item.symbol, item.day)
        if key in table:
            raise ValueError("duplicate research cost record")
        nums = (
            item.rate,
            item.fixed_per_lot,
            item.multiplier,
            item.close_rate,
            item.close_today_rate,
            item.close_fixed_per_lot,
            item.close_today_fixed_per_lot,
        )
        # Float fields are compatibility views. Refuse a changed decimal rather than
        # quietly reporting an economics value different from the source.
        values = tuple(float(value) for value in nums)
        if any(
            not isfinite(value) or Decimal(str(value)) != original
            for value, original in zip(values, nums)
        ):
            raise ValueError("research cost is not representable by the installed host")
        exact = item.exact_economics(terms.hedge_class)
        record = ResearchCostRecord(
            item.symbol,
            item.day,
            item.known_at,
            *values,
            effective_from=item.effective_from,
            effective_until=item.effective_until,
            research_available_at=item.research_available_at,
            source_reference=item.source_reference,
            multiplier_exact=exact["multiplier_exact"],
            margin_rate_long_exact=exact["margin_rate_long_exact"],
            margin_rate_short_exact=exact["margin_rate_short_exact"],
            opening_fee_rate_exact=exact["opening_fee_rate_exact"],
            opening_fee_fixed_per_lot_exact=exact["opening_fee_fixed_per_lot_exact"],
            opening_fee_price_ceiling_exact=exact["opening_fee_price_ceiling_exact"],
            close_rate_exact=ratio(item.close_rate),
            close_today_rate_exact=ratio(item.close_today_rate),
            close_fixed_per_lot_exact=ratio(item.close_fixed_per_lot),
            close_today_fixed_per_lot_exact=ratio(item.close_today_fixed_per_lot),
            speculative_long_exact=ratio(item.margin_rate_long),
            speculative_short_exact=ratio(item.margin_rate_short),
            hedge_long_exact=ratio(item.hedge_margin_rate_long),
            hedge_short_exact=ratio(item.hedge_margin_rate_short),
            close_fee_price_ceiling_exact=ratio(item.close_fee_price_ceiling)
            if item.close_fee_price_ceiling is not None
            else None,
            close_today_fee_price_ceiling_exact=ratio(item.close_today_fee_price_ceiling)
            if item.close_today_fee_price_ceiling is not None
            else None,
        )
        table[key] = record
        rows.append(
            {
                "symbol": item.symbol,
                "day": item.day.isoformat(),
                "known_at": item.known_at.isoformat(),
                "published_at": item.published_at.isoformat()
                if item.published_at is not None
                else None,
                "effective_from": item.effective_from.isoformat(),
                "effective_until": item.effective_until.isoformat(),
                "research_available_at": item.research_available_at.isoformat(),
                "source_reference": item.source_reference,
                "values": [_canonical_number(value) for value in nums],
                "selected_economics": exact,
                **(
                    {
                        "close_fee_price_ceilings": [
                            None
                            if item.close_fee_price_ceiling is None
                            else _canonical_number(item.close_fee_price_ceiling),
                            None
                            if item.close_today_fee_price_ceiling is None
                            else _canonical_number(item.close_today_fee_price_ceiling),
                        ]
                    }
                    if item.close_fee_price_ceiling is not None
                    or item.close_today_fee_price_ceiling is not None
                    else {}
                ),
                "all_margin_rates": [
                    _canonical_number(item.margin_rate_long),
                    _canonical_number(item.margin_rate_short),
                    _canonical_number(item.hedge_margin_rate_long),
                    _canonical_number(item.hedge_margin_rate_short),
                ],
            }
        )
    document = {
        "schema": "tick-costs-im-b-v1",
        "terms_sha256": terms.terms_sha256,
        "source_revision": terms.source_revision,
        "hedge_class": terms.hedge_class,
        "assumption_id": "im-b",
        "assumption_reason": terms.assumption_reason,
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
        "records": sorted(rows, key=lambda row: (row["symbol"], row["day"])),
    }
    return MappingProxyType(table), json.dumps(
        document, sort_keys=True, separators=(",", ":")
    ).encode()


def research_tick_cost_revision(terms: Any, *, window_start: datetime, window_end: datetime) -> str:
    """Hash the frozen exact research table for an independently supplied pin."""
    _, canonical = _research_cost_table(terms, window_start=window_start, window_end=window_end)
    return sha256(canonical).hexdigest()


@dataclass(frozen=True, init=False)
class FrozenResearchTickCosts(FrozenTickCosts):
    """Research costs retain source known_at and the separately scoped assumption."""

    research_mode: str
    research_assumption_id: str
    research_availability_validated: bool

    def __init__(
        self,
        *,
        terms: Any,
        expected_revision: str,
        window_start: datetime,
        window_end: datetime,
        evidence_digest: str | None = None,
    ) -> None:
        table, canonical = _research_cost_table(
            terms, window_start=window_start, window_end=window_end
        )
        if expected_revision != sha256(canonical).hexdigest():
            raise ValueError("research tick cost revision mismatch")
        object.__setattr__(self, "revision", expected_revision)
        object.__setattr__(self, "window_start", window_start)
        object.__setattr__(self, "window_end", window_end)
        validated = evidence_digest is not None and evidence_digest == terms.source_revision
        if validated:
            table = MappingProxyType(
                {
                    key: replace(value, research_availability_validated=True)
                    for key, value in table.items()
                }
            )
        object.__setattr__(self, "_records", table)
        object.__setattr__(self, "coverage", frozenset(table))
        object.__setattr__(self, "research_mode", "im-b")
        object.__setattr__(self, "research_assumption_id", "im-b")
        object.__setattr__(
            self,
            "research_availability_validated",
            validated,
        )

    def cost(self, symbol: str, trading_day: date, at: datetime) -> ResearchCostRecord:
        record = super().cost(symbol, trading_day, at)
        if not isinstance(record, ResearchCostRecord):
            raise TypeError("invalid research fee record")
        if (
            not record.effective_from <= at < record.effective_until
            or at < record.research_available_at
        ):
            raise ValueError("research fee is outside its effective availability")
        return record
