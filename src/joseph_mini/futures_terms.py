"""Point-in-time physical futures economics shared by preparation, sizing and fills."""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from datetime import date, datetime
from importlib import import_module
from inspect import signature
from typing import Any
from zoneinfo import ZoneInfo

from joseph_dal.execution_costs import CostRecord

Row = Mapping[str, Any]


def next_open_bar_end(row: Row) -> datetime:
    """The intraday gateway cannot replay a delayed next-open bar at its historical open."""

    def aware(value: Any) -> datetime:
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        if not isinstance(value, datetime) or value.utcoffset() is None:
            raise ValueError("expected a timezone-aware bar clock")
        return value

    try:
        stamp = aware(row.get("timestamp"))
        end = aware(row.get("bar_timestamp", stamp))
    except ValueError as exc:
        raise ValueError(f"invalid timestamp or bar_timestamp for {row.get('symbol')}") from exc
    if end != stamp:
        raise ValueError(
            f"futures next_open requires bar_timestamp equal to timestamp "
            f"for {row.get('symbol')} on {row.get('day')}"
        )
    return end


def _index(rows: Iterable[Row]) -> dict[tuple[date, str], list[Row]]:
    result: dict[tuple[date, str], list[Row]] = {}
    for row in rows:
        day = row.get("day")
        if isinstance(day, str):
            day = date.fromisoformat(day)
        symbol = row.get("symbol")
        if type(day) is not date or not isinstance(symbol, str) or not symbol:
            raise ValueError("futures inputs require a session date and physical symbol")
        result.setdefault((day, symbol), []).append(deepcopy(dict(row)))
    return result


def _known_at(rows: tuple[Row, Row], fields: dict[str, Any]) -> datetime:
    clocks = []
    for row in rows:
        values = [row.get("known_at")]
        for name in fields.keys() & row.keys():
            values.append(
                row.get("availability", {}).get(name, row.get("field_known_at", {}).get(name))
            )
        for stamp in values:
            if stamp is not None:
                clocks.append(datetime.fromisoformat(stamp) if isinstance(stamp, str) else stamp)
    return max(clocks)


def _assumed_terms(row: Row, cutoff: datetime) -> Row:
    """Validate recorded clocks before projecting only the effective schedule for pricing."""

    def clock(value: Any) -> datetime:
        stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
        if not isinstance(stamp, datetime) or stamp.utcoffset() is None:
            raise ValueError("invalid execution terms clock")
        return stamp

    available = row.get("availability", {})
    recorded = row.get("field_known_at", {})
    if not isinstance(available, Mapping) or not isinstance(recorded, Mapping):
        raise TypeError("invalid execution terms field clocks")
    for key in available.keys() & recorded.keys():
        if clock(available[key]) != clock(recorded[key]):
            raise ValueError(f"contradictory execution terms clocks for {key}")
    projected = dict(row)
    if row.get("known_at") is not None and clock(row["known_at"]) > cutoff:
        projected["known_at"] = cutoff
    for label, mapping in (("availability", available), ("field_known_at", recorded)):
        if mapping:
            projected[label] = {
                key: cutoff if clock(value) > cutoff else value for key, value in mapping.items()
            }
    return projected


class FuturesTerms:
    """Resolve each held or selected contract against its own session's admitted rows."""

    def __init__(
        self,
        catalog_rows: Iterable[Row],
        terms_rows: Iterable[Row],
        margin_class: str,
        *,
        timezone: str = "Asia/Shanghai",
        opening_cutoffs: Mapping[Any, datetime] | None = None,
    ) -> None:
        try:
            self._lookup = import_module("joseph_dal.futures_schema").trading_inputs
        except (ImportError, AttributeError) as exc:
            raise ValueError(
                "futures execution requires DAL futures_schema.trading_inputs"
            ) from exc
        if margin_class not in ("speculative", "hedging"):
            raise ValueError(f"invalid futures margin class {margin_class!r}")
        self.margin_class = margin_class
        self._account = "hedge" if margin_class == "hedging" else "speculative"
        self._zone = ZoneInfo(timezone)
        self._opening_cutoffs = dict(opening_cutoffs or {})
        self._catalog = _index(catalog_rows)
        self._terms = _index(terms_rows)
        self._member_proofs: dict[tuple[date, str], Any] = {}
        self._research_terms_clock = False
        self._research_warnings: list[dict[str, Any]] = []

    def _bind_research_terms(self, warnings: list[dict[str, Any]]) -> None:
        self._research_terms_clock = True
        self._research_warnings = warnings

    def bind_opening_cutoffs(self, openings: Mapping[tuple[date, str], datetime]) -> None:
        for key, stamp in openings.items():
            if stamp.utcoffset() is None or self._opening_cutoffs.get(key, stamp) != stamp:
                raise ValueError(f"invalid or conflicting opening clock for {key}")
        self._opening_cutoffs.update(openings)

    def _resolve(self, day: date, symbol: str, cutoff: datetime) -> tuple[dict[str, Any], datetime]:
        # Session terms must already be known at the first possible overnight fill,
        # even when a gateway reports the fill using the bar close timestamp.
        opening = self._opening_cutoffs.get((day, symbol), self._opening_cutoffs.get(day))
        if opening is not None:
            cutoff = min(cutoff, opening)
        catalogs = self._catalog.get((day, symbol), [])
        original_terms = self._terms.get((day, symbol), [])
        terms = original_terms
        if self._research_terms_clock:
            terms = [_assumed_terms(row, cutoff) for row in original_terms]
        kwargs = {"symbol": symbol, "day": day, "cutoff": cutoff, "account": self._account}
        proof = self._member_proofs.get((day, symbol))
        if proof is not None:
            if "member_proof" not in signature(self._lookup).parameters:
                raise ValueError("installed DAL does not support research member proof validation")
            fields: dict[str, Any] = self._lookup((), terms, member_proof=proof, **kwargs)
        else:
            fields = self._lookup(catalogs, terms, **kwargs)
        # DAL returns the values only. Identify the same unique pair for its original
        # availability clocks when later revisions are present.
        for catalog in catalogs:
            for index, term in enumerate(terms):
                if len(catalogs) > 1 or len(terms) > 1:
                    try:
                        if proof is not None:
                            self._lookup((), [term], member_proof=proof, **kwargs)
                        else:
                            self._lookup([catalog], [term], **kwargs)
                    except ValueError:
                        continue
                original = original_terms[index]
                adjusted = original != term
                known_at = _known_at((catalog, original), fields)
                if adjusted:
                    original_clock = original.get("known_at")
                    warning = {
                        "code": "research_execution_terms_clock_assumed",
                        "symbol": symbol,
                        "day": day.isoformat(),
                        "assumed_cutoff": cutoff.isoformat(),
                        "original_known_at": known_at.isoformat(),
                        "original_terms_known_at": (
                            original_clock.isoformat()
                            if isinstance(original_clock, datetime)
                            else original_clock
                        ),
                        "original_field_clocks": {
                            name: value.isoformat() if isinstance(value, datetime) else value
                            for name, value in (original.get("field_known_at") or {}).items()
                        },
                        "original_availability": {
                            name: value.isoformat() if isinstance(value, datetime) else value
                            for name, value in (original.get("availability") or {}).items()
                        },
                        "assumption": "historical execution terms available at decision or opening",
                    }
                    if warning not in self._research_warnings:
                        self._research_warnings.append(warning)
                return fields, min(known_at, cutoff) if adjusted else known_at
        raise ValueError(f"no eligible trading inputs for {symbol} on {day}")

    def validate(self, day: date, symbol: str, cutoff: datetime) -> dict[str, Any]:
        """Check the entire parameter set before submitting any orders."""
        return self._resolve(day, symbol, cutoff)[0]

    def maturity_at_open(self, day: date, symbol: str) -> date:
        """Use the current session's admitted terms, never tomorrow's membership."""
        opening = self._opening_cutoffs.get((day, symbol), self._opening_cutoffs.get(day))
        if opening is None:
            raise ValueError(f"missing opening clock for {symbol} on {day}")
        maturity = self.validate(day, symbol, opening)["maturity_date"]
        return maturity if type(maturity) is date else date.fromisoformat(maturity)

    def cost(self, symbol: str, trading_day: date, at: datetime) -> CostRecord:
        """The gateway's naive clock is expressed in the strategy's venue zone."""
        if at.utcoffset() is None:
            at = at.replace(tzinfo=self._zone)
        values, known_at = self._resolve(trading_day, symbol, at)
        return CostRecord(
            symbol=symbol,
            trading_date=trading_day,
            known_at=known_at.astimezone(self._zone),
            rate=values["rate"],
            fixed_per_lot=values["fixed_per_lot"],
            multiplier=values["multiplier"],
            close_rate=values["close_rate"],
            close_fixed_per_lot=values["close_fixed_per_lot"],
            close_today_rate=values["close_today_rate"],
            close_today_fixed_per_lot=values["close_today_fixed_per_lot"],
        )
