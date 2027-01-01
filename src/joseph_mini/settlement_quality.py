"""Consume DAL-verified settlement estimates and retain per-instance provenance."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date, datetime
from importlib import import_module
from math import isfinite
from typing import TYPE_CHECKING, Any

from joseph_mini.as_of import _field_clocks
from joseph_mini.weight_types import WeightStrategyError, aware_clock

if TYPE_CHECKING:
    from joseph_mini.batch_config import BatchConfig


def enter_settlement_reads(stack: ExitStack, config: BatchConfig) -> None:
    """Enable verified estimates only for the lifetime of this admission and replay."""
    from joseph_mini.batch_providers import BatchError

    receipt = config.dal.research_settlement
    if receipt is None:
        return
    manifest = config.dal.manifest
    if manifest is None or config.dal.research_inputs is None:
        raise BatchError("missing research settlement manifest")
    try:
        guard = import_module("joseph_dal.research_read_guard")
        stack.enter_context(
            guard.research_close_context(
                bundle=manifest.path,
                bundle_sha256=manifest.sha256.lower(),
                sidecar=receipt.path,
                sidecar_sha256=receipt.sha256.lower(),
            )
        )
    except ImportError as exc:
        raise BatchError("installed DAL does not support research settlement") from exc
    except (KeyError, OSError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise BatchError("invalid research settlement evidence") from exc


@dataclass(frozen=True)
class SettlementQuality:
    """The independently pinned evidence and the current instance's audit trail."""

    sidecar_sha256: str
    warnings: list[dict[str, Any]]

    @classmethod
    def from_config(
        cls, config: BatchConfig, warnings: list[dict[str, Any]] | None
    ) -> SettlementQuality | None:
        receipt = config.dal.research_settlement
        if receipt is None:
            return None
        return cls(receipt.sha256.lower(), warnings if warnings is not None else [])


def settlement_prices(
    day_rows: Iterable[Mapping[str, Any]],
    required: set[str],
    day: date,
    cutoff: datetime,
    *,
    settled_open: bool,
    explicit_cutoff: bool,
    quality: SettlementQuality | None,
) -> dict[str, float]:
    """Use only already-admitted values. Never derive a price from another field."""
    visible: dict[str, tuple[datetime, float, str | None]] = {}
    observations: dict[tuple[str, datetime], tuple[float, str | None]] = {}
    for row in day_rows:
        symbol = row["symbol"]
        evidence = row.get("settlement_evidence")
        marked = (
            row.get("settlement_estimated") is not None
            or row.get("settlement_basis") is not None
            or evidence is not None
            or str(row.get("availability_basis", "")).startswith("research-close-v1")
        )
        if marked and (
            quality is None
            or row.get("settlement_estimated") is not True
            or row.get("settlement_basis") != "close"
            or not isinstance(evidence, str)
            or len(evidence) != 64
        ):
            raise WeightStrategyError(f"unauthorized settlement estimate for {symbol} on {day}")
        if symbol not in required:
            continue
        try:
            clocks = _field_clocks(row)
        except ValueError as exc:
            raise WeightStrategyError(
                f"inconsistent settlement clock for {symbol} on {day}"
            ) from exc
        if explicit_cutoff and not (settled_open or marked):
            availability = row.get("availability")
            if not isinstance(availability, Mapping) or "settle" not in availability:
                continue
        if isinstance(clocks, Mapping):
            published = aware_clock(clocks.get("settle"))
        elif explicit_cutoff or settled_open or "availability" in row or marked:
            continue
        else:
            published = aware_clock(row.get("known_at", row.get("timestamp")))
        observed = aware_clock(row.get("timestamp"))
        if (
            explicit_cutoff
            and published is not None
            and observed is not None
            and published < observed
        ):
            raise WeightStrategyError(f"inconsistent settlement clock for {symbol} on {day}")
        if published is None or published > cutoff:
            continue
        known = aware_clock(row.get("known_at"))
        if (observed is not None and observed > cutoff) or (known is not None and known > cutoff):
            continue
        if (explicit_cutoff or quality is not None) and (known is None or observed is None):
            continue
        raw_price = row.get("settle")
        if raw_price is None or isinstance(raw_price, bool):
            continue
        try:
            price = float(raw_price)
        except (TypeError, ValueError, OverflowError):
            continue
        if not isfinite(price) or price <= 0:
            continue
        prior = observations.setdefault((symbol, published), (price, evidence))
        if prior != (price, evidence):
            raise WeightStrategyError(f"conflicting settlement prices for {symbol} on {day}")
        if symbol not in visible or published > visible[symbol][0]:
            visible[symbol] = (published, price, evidence)
    if missing := required - visible.keys():
        contracts = ", ".join(sorted(missing))
        raise WeightStrategyError(
            f"settlement gap on {day} at {cutoff.isoformat()}: missing visible price for {contracts}"
        )
    if quality is not None:
        for symbol in sorted(required):
            published, price, identity = visible[symbol]
            if identity is not None:
                quality.warnings.append(
                    {
                        "code": "settlement_estimated",
                        "trading_date": day.isoformat(),
                        "symbol": symbol,
                        "settlement_estimated": True,
                        "settlement_basis": "close",
                        "settlement_evidence": identity,
                        "sidecar_sha256": quality.sidecar_sha256,
                        "price": price,
                        "visible_at": published.isoformat(),
                        "cutoff": cutoff.isoformat(),
                    }
                )
    return {symbol: price for symbol, (_, price, _) in visible.items()}
