"""Admit the explicitly assumed IM research economics from pinned local evidence."""

import json
from collections.abc import Mapping
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from joseph_dal import CoverageCell
from joseph_dal.lake_snapshot import snapshot_inputs

from joseph_mini.batch_config import canonical_physical_product
from joseph_mini.batch_tick_admission import reject_submicrosecond
from joseph_mini.batch_tick_costs import FrozenResearchTickCosts
from joseph_mini.batch_tick_terms import ResearchTickTerms, TickTerms, _unique, _utc
from joseph_mini.capabilities import EXECUTION_TERMS, FUTURE_BAR, FUTURE_CONTRACT_CATALOG
from joseph_mini.trading.position import MarginRate

if TYPE_CHECKING:
    from joseph_mini.batch import _TickCalendarBinding

SHANGHAI = ZoneInfo("Asia/Shanghai")
ECONOMICS = (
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
)


def _read(path: Path, expected: str) -> dict[str, Any]:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("research source evidence digest mismatch")
    result = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(result, dict):
        raise TypeError("research source evidence must be an object")
    return result


def _clock(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        value = value.isoformat()
    if not isinstance(value, str):
        raise TypeError("research source requires a timestamp")
    try:
        reject_submicrosecond(value)
    except ValueError:
        return _utc(value, nanosecond=True)
    clock = datetime.fromisoformat(value)
    if clock.utcoffset() is None:
        raise ValueError("research source clock has no offset")
    return clock


def _cash_decimal(value: object) -> Decimal:
    return Decimal(str(value))


def bind_research_terms(
    terms: ResearchTickTerms,
    *,
    terms_path: Path,
    binding: "_TickCalendarBinding",
    fee_revision: str,
    account_class: str,
) -> TickTerms:
    """Bind declared values to admitted sessions, source snapshots and raw price limits."""
    import pyarrow.parquet as pq

    @lru_cache(maxsize=12)
    def source_rows(root: str, pin: str, cell: CoverageCell) -> tuple[Mapping[str, Any], ...]:
        return tuple(snapshot_inputs(Path(root), pin, frozenset({cell}))[0])

    def one(records: tuple[Mapping[str, Any], ...], day: date, symbol: str) -> Mapping[str, Any]:
        candidates = [row for row in records if row["symbol"] == symbol and row["day"] == day]
        if len(candidates) != 1:
            raise ValueError(f"research source row is not unique for {day} {symbol}")
        return candidates[0]

    if terms.hedge_class != {"speculative": "speculative", "hedging": "hedge"}.get(account_class):
        raise ValueError("research account class does not match the pinned terms")
    references = {item.source_reference for item in terms.records}
    ref = f"file:source-binding.json sha256:{terms.source_revision}"
    if references != {ref} or terms.risk_revision != terms.source_revision:
        raise ValueError("research economics source reference does not match the pinned identity")
    evidence = _read(terms_path.with_name("source-binding.json"), terms.source_revision)
    if (
        set(evidence) != {"schema", "bindings"}
        or evidence["schema"] != "im-b-fixed-source-bindings-v2"
    ):
        raise ValueError("research source evidence requires explicit fixed-contract bindings")
    days = {(date.fromisoformat(row["day"]), row["symbol"]): row for row in evidence["bindings"]}
    if len(days) != len(evidence["bindings"]) or set(days) != {
        (item.day, item.symbol) for item in terms.records
    }:
        raise ValueError("research source evidence does not match the terms scope")

    settlements: dict[date, dict[str, float]] = {}
    margins: dict[date, dict[str, MarginRate]] = {}
    clocks: dict[date, dict[str, datetime]] = {}
    for item in terms.records:
        windows = [window for window in binding.sessions if window.trading_day == item.day]
        sources = days[(item.day, item.symbol)]
        if not windows:
            raise ValueError(f"research contract or session scope differs on {item.day}")
        open_at, close_at = windows[0].start, windows[-1].end
        before_open = datetime.combine(item.day, time(9), SHANGHAI)
        after_close = datetime.combine(item.day, time(17), SHANGHAI)
        product = canonical_physical_product(item.symbol)
        fee = one(
            source_rows(**sources["terms"], cell=CoverageCell(EXECUTION_TERMS, item.day, None)),
            item.day,
            item.symbol,
        )
        for field in ("close_fee_price_ceiling", "close_today_fee_price_ceiling"):
            bound = getattr(item, field)
            if bound is not None and (fee.get(field) is None or _cash_decimal(fee[field]) != bound):
                raise ValueError(f"research fee ceiling is unproven for {item.day} {item.symbol}")
        settle = one(
            source_rows(
                **sources["settlement"], cell=CoverageCell(FUTURE_BAR, item.day, item.symbol)
            ),
            item.day,
            item.symbol,
        )
        physical = one(
            source_rows(
                **sources["contract_catalog"],
                cell=CoverageCell(FUTURE_CONTRACT_CATALOG, item.day, product),
            ),
            item.day,
            item.symbol,
        )
        if (
            physical["product"] != product
            or type(physical["listing_date"]) is not date
            or type(physical["maturity_date"]) is not date
            or not physical["listing_date"] <= item.day <= physical["maturity_date"]
            or _cash_decimal(physical["multiplier"]) != item.multiplier
            or any(_cash_decimal(fee[name]) != getattr(item, name) for name in ECONOMICS)
            or _clock(fee["known_at"]) != item.known_at
            or _clock(fee.get("historical_known_at")) != item.published_at
            or not fee["effective_from"] <= item.day <= fee["effective_to"]
            or datetime.combine(fee["effective_from"], time.min, SHANGHAI) != item.effective_from
            or datetime.combine(fee["effective_to"] + timedelta(days=1), time.min, SHANGHAI)
            != item.effective_until
            or _cash_decimal(settle["settle"]) != item.settlement
            or _clock(settle["source_field_known_at"]["settle"]) != item.settlement_known_at
            or _clock(settle.get("historical_known_at")) != item.settlement_published_at
            or item.research_available_at
            != max(before_open, item.published_at or before_open, item.effective_from)
            or item.settlement_research_available_at
            != max(after_close, item.settlement_published_at or after_close)
            or not item.effective_from <= item.research_available_at <= open_at <= close_at
            or not close_at < item.settlement_research_available_at <= binding.window_end
            or item.settlement_research_available_at >= item.effective_until
        ):
            raise ValueError(f"research economic evidence or availability differs on {item.day}")

        receipt = _read(Path(sources["market_receipt"]), sources["market_receipt_sha256"])
        extract = Path(sources["market_extract"])
        expected = sources["market_extract_sha256"]
        with extract.open("rb") as stream:
            if (
                file_digest(stream, "sha256").hexdigest() != expected
                or receipt["slice"]["sha256"] != expected
                or receipt["slice"]["symbol"] != item.symbol.split(".")[-1]
                or receipt["day"] != item.day.isoformat()
                or receipt["reader"]["revision_verified"] is not True
                or receipt["reader"]["actual_reads_verified"] is not True
            ):
                raise ValueError(f"research market source identity differs on {item.day}")
            stream.seek(0)
            limits = pq.read_table(stream, columns=["upper_limit"])["upper_limit"].unique()
        if limits.to_pylist() != [item.opening_fee_price_ceiling]:
            raise ValueError(f"research opening fee ceiling differs on {item.day}")
        settlements.setdefault(item.day, {})[item.symbol] = float(item.settlement)
        margins.setdefault(item.day, {})[item.symbol] = item.margin_rates(terms.hedge_class)
        clocks.setdefault(item.day, {})[item.symbol] = item.settlement_research_available_at

    risk = {
        "account_id": terms.account_id,
        "revision": terms.risk_revision,
        "contracts": {
            item.symbol: {
                "valid_from": item.valid_from,
                "valid_until": item.valid_until,
                "allowed": item.allowed,
                "max_long": item.max_long,
                "max_short": item.max_short,
            }
            for item in terms.risk_contracts
        },
    }
    if any(
        item.valid_from > binding.window_start or item.valid_until <= binding.window_end
        for item in terms.risk_contracts
    ):
        raise ValueError("research risk scope does not cover the admitted window")

    return TickTerms(
        binding.days,
        FrozenResearchTickCosts(
            terms=terms,
            expected_revision=fee_revision,
            window_start=binding.window_start,
            window_end=binding.window_end,
            evidence_digest=terms.source_revision,
        ),
        risk,
        settlements,
        margins,
        clocks,
    )
