import json
import threading
from dataclasses import asdict, dataclass
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
from math import isfinite
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from joseph_mini.oms.protocols import (
    BatchAccountSnapshot,
    BatchContractEconomics,
    BatchPosition,
    BatchRiskLeg,
    BatchRiskMark,
    BatchRiskProjection,
)
from joseph_mini.trading.day_context import MiniDayContext
from joseph_mini.trading.ledger import LedgerEntry, checked_floor_float, checked_fraction_text
from joseph_mini.trading.position import leg_margin_rate

if TYPE_CHECKING:
    from joseph_mini.tick_strategy import TickMarginUsage


@dataclass(frozen=True, slots=True)
class _ResearchEconomics(BatchContractEconomics):
    research_assumption_id: str = "im-b"
    research_availability_validated: bool = True
    speculative_long_exact: str = ""
    speculative_short_exact: str = ""
    hedge_long_exact: str = ""
    hedge_short_exact: str = ""


@dataclass(frozen=True, slots=True)
class _ProjectionProgress:
    session_id: str
    thread_id: int | None
    checked_tick: bool
    booked_fill_ids: tuple[str, ...]
    watermark: tuple[tuple[str, str], ...] | None
    fee_revision: str | None = None
    fee_window_start: datetime | None = None
    fee_window_end: datetime | None = None


class MiniBatchAccountView:
    def __init__(self, context: MiniDayContext, *, account_id: str | None = None) -> None:
        self._context = context
        self._account_id = account_id
        self._binding_generation = uuid4().hex
        self._progress: _ProjectionProgress | None = None
        self._active = True
        self._ledger_key: tuple[object, ...] | None = None
        self._ledger_revision = ""
        self._ledger_latest: datetime | None = None

    def risk_projection(
        self, at: datetime, *, symbols: tuple[str, ...] = ()
    ) -> BatchRiskProjection:
        """Project host facts and a confirmed watermark when one is available."""
        if not isinstance(self._account_id, str) or not self._account_id.strip():
            raise ValueError("account identity is unavailable")
        if not self._active:
            raise ValueError("account binding is no longer active")
        if self._progress is not None and threading.get_ident() != self._progress.thread_id:
            raise ValueError("cross-thread account projection")
        if self._progress is not None and self._progress.checked_tick:
            progress = self._progress
            if (
                not isinstance(at, datetime)
                or at.utcoffset() is None
                or not progress.fee_revision
                or progress.fee_window_start is None
                or progress.fee_window_end is None
                or at.tzinfo != progress.fee_window_start.tzinfo
                or not progress.fee_window_start <= at <= progress.fee_window_end
            ):
                raise ValueError("account projection is outside its checked fee window")
        context = self._context
        if context.margin_basis not in ("gross", "cffex_index_larger_side"):
            raise ValueError("unsupported margin basis")
        positions = context.positions.get_all_positions()
        needed = set(symbols) | {position.symbol for position in positions}
        if self._progress is not None and self._progress.checked_tick:
            needed.update(context.intraday_marks)
        economics: dict[str, BatchContractEconomics] = {}
        marks: dict[str, BatchRiskMark] = {}
        for symbol in sorted(needed):
            bar = context.latest_bars.get(symbol)
            intraday = context.intraday_marks.get(symbol)
            if intraday is not None and intraday[1] > at:
                raise ValueError(f"mark is not yet visible for {symbol}")
            mark = intraday[0] if intraday is not None else None
            if mark is None and bar is not None:
                mark = BatchRiskMark(bar.close, bar.timestamp)
            if mark is None or mark.source_time > at or not isfinite(mark.price) or mark.price <= 0:
                raise ValueError(f"missing valid mark for {symbol}")
            marks[symbol] = mark
            if context.margin_basis == "cffex_index_larger_side":
                from joseph_mini.trading.economics import _cffex_index_product

                _cffex_index_product(symbol)
                group = "cffex_index"
            else:
                group = symbol
            try:
                multiplier = context.multipliers[symbol]
                rate = context.fill_rates[symbol]
                cost = context.cost(symbol, at)
                values = (
                    multiplier,
                    leg_margin_rate(rate, "LONG"),
                    leg_margin_rate(rate, "SHORT"),
                    cost.rate,
                    cost.fixed_per_lot,
                )
            except (KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"missing economics for {symbol}") from exc
            if any(not isfinite(value) for value in values) or multiplier <= 0:
                raise ValueError(f"invalid economics for {symbol}")
            if any(value < 0 for value in values[1:]) or any(value > 1 for value in values[1:3]):
                raise ValueError(f"invalid economics for {symbol}")
            known_at = getattr(cost, "known_at", None)
            research = (
                self._progress is not None
                and self._progress.checked_tick
                and getattr(context.cost_inputs, "research_mode", None) == "im-b"
            )
            if (
                self._progress is not None
                and self._progress.checked_tick
                and (
                    not isinstance(known_at, datetime)
                    or known_at.utcoffset() is None
                    or known_at.tzinfo != at.tzinfo
                    or (not research and known_at > at)
                )
            ):
                raise ValueError(f"missing or future economics timestamp for {symbol}")
            if research:
                from joseph_mini.batch_tick_costs import FrozenResearchTickCosts, ResearchCostRecord

                if (
                    type(context.cost_inputs) is not FrozenResearchTickCosts
                    or context.cost_inputs.research_availability_validated is not True
                    or type(cost) is not ResearchCostRecord
                    or context.cost_inputs._records.get((symbol, context.trading_date)) is not cost
                ):
                    raise ValueError("unverified research economics")
                values = (
                    cost.multiplier,
                    float(Fraction(cost.margin_rate_long_exact)),
                    float(Fraction(cost.margin_rate_short_exact)),
                    cost.rate,
                    cost.fixed_per_lot,
                )
                if mark.price_exact is None or float(Fraction(mark.price_exact)) != mark.price:
                    raise ValueError("missing or inconsistent exact research mark")
                economics[symbol] = _ResearchEconomics(
                    *values,
                    margin_group=group,
                    known_at=known_at,
                    multiplier_exact=cost.multiplier_exact,
                    margin_rate_long_exact=cost.margin_rate_long_exact,
                    margin_rate_short_exact=cost.margin_rate_short_exact,
                    opening_fee_rate_exact=cost.opening_fee_rate_exact,
                    opening_fee_fixed_per_lot_exact=cost.opening_fee_fixed_per_lot_exact,
                    opening_fee_price_ceiling_exact=cost.opening_fee_price_ceiling_exact,
                    close_rate_exact=getattr(cost, "close_rate_exact", None),
                    close_fixed_per_lot_exact=getattr(cost, "close_fixed_per_lot_exact", None),
                    close_fee_price_ceiling_exact=getattr(
                        cost, "close_fee_price_ceiling_exact", None
                    ),
                    close_today_rate_exact=getattr(cost, "close_today_rate_exact", None),
                    close_today_fixed_per_lot_exact=getattr(
                        cost, "close_today_fixed_per_lot_exact", None
                    ),
                    close_today_fee_price_ceiling_exact=getattr(
                        cost, "close_today_fee_price_ceiling_exact", None
                    ),
                    research_mode="im-b",
                    research_available_at=cost.research_available_at,
                    speculative_long_exact=cost.speculative_long_exact,
                    speculative_short_exact=cost.speculative_short_exact,
                    hedge_long_exact=cost.hedge_long_exact,
                    hedge_short_exact=cost.hedge_short_exact,
                )
            else:
                economics[symbol] = BatchContractEconomics(
                    *values, margin_group=group, known_at=known_at
                )
        legs: list[BatchRiskLeg] = []
        for position in sorted(positions, key=lambda p: (p.symbol, p.direction)):
            mark = marks[position.symbol]
            item = economics[position.symbol]
            selected_rate = (
                item.margin_rate_long if position.direction == "LONG" else item.margin_rate_short
            )
            exact_pnl_text = None
            if self._progress is not None and self._progress.checked_tick:
                quantity = Fraction(str(position.quantity))
                exact_multiplier = (
                    Fraction(item.multiplier_exact)
                    if item.multiplier_exact
                    else Fraction(str(item.multiplier))
                )
                price = (
                    Fraction(mark.price_exact) if mark.price_exact else Fraction(str(mark.price))
                )
                checked_price = getattr(context.positions, "checked_price", None)
                if not callable(checked_price):
                    raise ValueError("checked position precision is unavailable")
                average = checked_price(position)
                if not isinstance(average, Fraction):
                    raise ValueError("invalid checked position precision")
                rate_exact = (
                    item.margin_rate_long_exact
                    if position.direction == "LONG"
                    else item.margin_rate_short_exact
                )
                current = float(
                    price
                    * quantity
                    * exact_multiplier
                    * (Fraction(rate_exact) if rate_exact else Fraction(str(selected_rate)))
                )
                direction = -1 if position.direction == "SHORT" else 1
                exact_pnl = (price - average) * quantity * exact_multiplier * direction
                exact_pnl_text = checked_fraction_text(exact_pnl)
                pnl = checked_floor_float(exact_pnl)
            else:
                current = mark.price * position.quantity * item.multiplier * selected_rate
                pnl = (mark.price - position.avg_price) * position.quantity * item.multiplier
            if position.direction == "SHORT" and not (
                self._progress is not None and self._progress.checked_tick
            ):
                pnl = -pnl
            numbers = (
                position.quantity,
                position.td_quantity,
                position.yd_quantity,
                position.avg_price,
                position.margin,
                current,
                pnl,
            )
            if (
                any(not isfinite(value) for value in numbers)
                or position.quantity <= 0
                or position.margin < 0
                or position.avg_price <= 0
                or position.td_quantity < 0
                or position.yd_quantity < 0
                or abs(position.quantity - position.td_quantity - position.yd_quantity) > 1e-9
            ):
                raise ValueError(f"invalid held position for {position.symbol}")
            legs.append(
                BatchRiskLeg(
                    position.symbol,
                    position.direction,
                    position.quantity,
                    position.td_quantity,
                    position.yd_quantity,
                    position.avg_price,
                    mark.price,
                    mark.source_time,
                    position.margin,
                    current,
                    pnl,
                    item.margin_group or "",
                    exact_pnl_text,
                )
            )
        cash = context.ledger.balance()
        exact_cash = (
            checked_fraction_text(context.ledger.checked_balance())
            if self._progress is not None and self._progress.checked_tick
            else None
        )
        if not isfinite(cash):
            raise ValueError("invalid cash balance")
        entries = context.ledger.entries()

        def digest(value: object) -> str:
            return sha256(
                json.dumps(
                    value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
                ).encode()
            ).hexdigest()

        def ledger_entry(entry: LedgerEntry) -> object:
            data = entry.model_dump(mode="json")
            stamp = entry.timestamp
            if type(stamp).__module__ == "joseph_api.clock":
                data["timestamp"] = {
                    "type": "epoch_ns_v1",
                    "epoch_ns": str(cast(Any, stamp).epoch_ns),
                }
            return data

        fill_ids = tuple(fill.fill_id for fill in context.fills)
        inventory = tuple(
            (
                leg.symbol,
                leg.direction,
                leg.quantity,
                leg.today_quantity,
                leg.yesterday_quantity,
                leg.average_price,
                leg.booked_margin,
            )
            for leg in legs
        )
        ledger_key = cash, exact_cash, tuple(entries), fill_ids, inventory
        if ledger_key != self._ledger_key:
            ledger_items: list[object] = [
                cash,
                [ledger_entry(entry) for entry in entries],
                fill_ids,
                inventory,
            ]
            if exact_cash is not None:
                ledger_items.append(exact_cash)
            self._ledger_revision = digest(ledger_items)
            self._ledger_key = ledger_key
            self._ledger_latest = max((entry.timestamp for entry in entries), default=None)
        if self._ledger_latest is not None and self._ledger_latest > at:
            raise ValueError("ledger is newer than cutoff")
        leg_values = [asdict(leg) for leg in legs]
        if exact_cash is None:
            for value in leg_values:
                value.pop("unrealized_pnl_exact")
        valuation_items: list[object] = [
            at.isoformat(),
            context.margin_basis,
            (
                self._progress.fee_revision,
                self._progress.fee_window_start,
                self._progress.fee_window_end,
            )
            if self._progress is not None
            else None,
            leg_values,
            {key: asdict(value) for key, value in economics.items()},
            {key: asdict(value) for key, value in marks.items()},
            {
                key: context.intraday_marks[key][1]
                for key in needed
                if key in context.intraday_marks
            },
        ]
        if exact_cash is not None:
            valuation_items.append(exact_cash)
        valuation_revision = digest(valuation_items)
        return BatchRiskProjection(
            1,
            self._account_id,
            self._progress.session_id if self._progress is not None else None,
            self._progress.fee_revision if self._progress is not None else None,
            self._progress.fee_window_start if self._progress is not None else None,
            self._progress.fee_window_end if self._progress is not None else None,
            self._binding_generation,
            at,
            self._ledger_revision,
            valuation_revision,
            self._progress.booked_fill_ids
            if self._progress is not None
            else tuple(fill.fill_id for fill in context.fills),
            self._progress.watermark if self._progress is not None else None,
            cash,
            context.margin_basis,
            tuple(legs),
            economics,
            marks,
            exact_cash,
        )

    def verify_research_margins(self, at: datetime) -> None:
        """Check daily accounting rates against frozen risk inputs before the first event."""
        context = self._context
        if getattr(context.cost_inputs, "research_mode", None) != "im-b":
            return
        from joseph_mini.batch_tick_costs import FrozenResearchTickCosts

        if type(context.cost_inputs) is not FrozenResearchTickCosts:
            raise ValueError("unverified research economics")
        for symbol, rate in context.fill_rates.items():
            cost = context.cost(symbol, at)
            if Fraction(str(leg_margin_rate(rate, "LONG"))) != Fraction(
                cost.margin_rate_long_exact
            ) or Fraction(str(leg_margin_rate(rate, "SHORT"))) != Fraction(
                cost.margin_rate_short_exact
            ):
                raise ValueError("daily margin rates differ from frozen research terms")

    def margin_usage(self, owner: Any, projection: BatchRiskProjection) -> "TickMarginUsage | None":
        """Join the research owner's exact readback to this account projection."""
        at = projection.cutoff
        if getattr(self._context.cost_inputs, "research_mode", None) == "im-b":
            from joseph_mini.tick_strategy import TickMarginUsage

            if (
                getattr(self._context.cost_inputs, "research_availability_validated", None)
                is not True
            ):
                raise ValueError("research availability has not been validated")
            readback = getattr(owner, "risk_readback", None)
            if not callable(readback):
                raise ValueError("research owner lacks exact risk readback")
            raw = readback(at=at)
            if not isinstance(raw, dict):
                raise ValueError("invalid exact risk readback")

            def rational(value: Any) -> Fraction:
                if not isinstance(value, str):
                    raise ValueError("invalid exact risk amount")  # noqa: TRY004
                try:
                    amount = Fraction(value)
                except (ValueError, ZeroDivisionError):
                    raise ValueError("invalid exact risk amount") from None
                if checked_fraction_text(amount) != value:
                    raise ValueError("noncanonical exact risk amount")
                return amount

            try:
                margin_usage = TickMarginUsage(
                    raw["cutoff"],
                    raw["account_id"],
                    raw["binding_generation"],
                    raw["ledger_revision"],
                    raw["valuation_revision"],
                    raw["report_watermark"],
                    raw["processed_fill_ids"],
                    raw["reservation_revision"],
                    rational(raw["risk_capital_exact"]),
                    rational(raw["margin_max_exact"]),
                )
                available = rational(raw["available_exact"])
                ratio = raw["utilization_exact"]
                if (
                    margin_usage.as_of != at
                    or margin_usage.account_id != projection.account_id
                    or margin_usage.binding_generation != projection.binding_generation
                    or margin_usage.ledger_revision != projection.ledger_revision
                    or margin_usage.valuation_revision != projection.valuation_revision
                    or margin_usage.report_watermark != projection.report_watermark
                    or margin_usage.processed_fill_ids != projection.processed_fill_ids
                    or available != margin_usage.risk_funds - margin_usage.margin_max
                    or (None if ratio is None else rational(ratio)) != margin_usage.ratio
                    or raw["denominator_nonpositive"] is not margin_usage.risk_funds_nonpositive
                    or raw["severity"] != (margin_usage.level or "OK")
                ):
                    raise ValueError("inconsistent exact risk readback")
            except (KeyError, TypeError):
                raise ValueError("incomplete exact risk readback") from None
            return margin_usage
        return None

    def snapshot(self, at: datetime) -> BatchAccountSnapshot:
        quantities: dict[str, list[float]] = {}
        for position in self._context.positions.get_all_positions():
            current = quantities.setdefault(position.symbol, [0.0, 0.0])
            index = 0 if position.direction == "LONG" else 1
            current[index] += position.quantity
        economics = {
            symbol: BatchContractEconomics(
                multiplier=multiplier,
                margin_rate_long=leg_margin_rate(self._context.fill_rates[symbol], "LONG"),
                margin_rate_short=leg_margin_rate(self._context.fill_rates[symbol], "SHORT"),
                opening_fee_rate=cost.rate,
                opening_fee_fixed_per_lot=cost.fixed_per_lot,
            )
            for symbol, multiplier in self._context.multipliers.items()
            for cost in (self._context.cost(symbol, at),)
        }
        return BatchAccountSnapshot(
            cash_balance=self._context.ledger.balance(),
            positions=tuple(
                BatchPosition(symbol, values[0], values[1])
                for symbol, values in sorted(quantities.items())
            ),
            economics=economics,
        )
