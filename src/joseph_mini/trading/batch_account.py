import json
import threading
from dataclasses import asdict, dataclass
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
from math import isfinite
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
from joseph_mini.trading.ledger import checked_floor_float, checked_fraction_text
from joseph_mini.trading.position import leg_margin_rate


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
            if (
                self._progress is not None
                and self._progress.checked_tick
                and (
                    not isinstance(known_at, datetime)
                    or known_at.utcoffset() is None
                    or known_at.tzinfo != at.tzinfo
                    or known_at > at
                )
            ):
                raise ValueError(f"missing or future economics timestamp for {symbol}")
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
                exact_multiplier = Fraction(str(item.multiplier))
                price = Fraction(str(mark.price))
                checked_price = getattr(context.positions, "checked_price", None)
                if not callable(checked_price):
                    raise ValueError("checked position precision is unavailable")
                average = checked_price(position)
                if not isinstance(average, Fraction):
                    raise ValueError("invalid checked position precision")
                current = float(price * quantity * exact_multiplier * Fraction(str(selected_rate)))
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
        if any(entry.timestamp > at for entry in entries):
            raise ValueError("ledger is newer than cutoff")

        def digest(value: object) -> str:
            return sha256(
                json.dumps(
                    value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
                ).encode()
            ).hexdigest()

        ledger_items: list[object] = [
            cash,
            [entry.model_dump(mode="json") for entry in entries],
            [fill.fill_id for fill in context.fills],
            [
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
            ],
        ]
        leg_values = [asdict(leg) for leg in legs]
        if exact_cash is not None:
            ledger_items.append(exact_cash)
        else:
            for value in leg_values:
                value.pop("unrealized_pnl_exact")
        ledger_revision = digest(ledger_items)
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
            ledger_revision,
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
