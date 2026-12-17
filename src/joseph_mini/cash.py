"""Single-position cash settlement for offline simulations."""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation
from math import isfinite


@dataclass(frozen=True)
class Settlement:
    cash: float
    symbol: str
    shares: int
    dividend: float
    sold: int
    bought: int
    sale: float
    purchase: float
    fee: float
    slippage: float
    nav: float


def _amount(value: float) -> Decimal:
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Expected a number") from exc
    if not amount.is_finite() or amount < 0:
        raise ValueError("Expected a nonnegative finite amount")
    return amount


def settle(
    cash: float,
    symbol: str,
    shares: int,
    target: str,
    prices: Mapping[str, float],
    dividends: Mapping[str, float],
    splits: Mapping[str, float],
    fee_bp: float,
    slip_bp: float = 0,
    *,
    split_rounding: str | None = None,
) -> Settlement:
    """Settle a previously selected target at today's unadjusted close.

    Empty symbols represent cash. Credit dividends per opening share, then
    apply a split. Fractional ratios require explicit up/down rounding. An unchanged target holds without trading.
    Charge both costs on gross turnover and mark closing holdings at raw prices.
    """
    if not isinstance(symbol, str) or not isinstance(target, str):
        raise TypeError("Use a symbol or an empty string for cash")
    if type(shares) is not int or shares < 0 or bool(symbol) != bool(shares):
        raise ValueError("Expected whole shares consistent with the opening symbol")
    balance = _amount(cash)
    fee_rate = _amount(fee_bp) / 10000
    slip_rate = _amount(slip_bp) / 10000
    rate = fee_rate + slip_rate
    if rate >= 1:
        raise ValueError("Combined costs must be below 10000 bp")

    def close(key: str) -> Decimal:
        if not key:
            return Decimal(0)
        price = _amount(prices.get(key, 0))
        if not price:
            raise ValueError(f"Missing or zero close for {key}")
        return price

    opening_price, closing_price = close(symbol), close(target)
    dividend = Decimal(0)
    if symbol:
        if symbol not in dividends or symbol not in splits:
            raise ValueError(f"Missing actions for {symbol}, supply explicit dividend and split")
        dividend = _amount(dividends[symbol]) * shares
        ratio = _amount(splits[symbol])
        if split_rounding is None:
            if ratio < 1 or ratio != int(ratio):
                raise ValueError("Expected a positive integer split multiplier")
            shares *= int(ratio)
        else:
            if ratio <= 0 or split_rounding not in ("up", "down"):
                raise ValueError("Expected a positive ratio and up or down rounding")
            rounding = ROUND_CEILING if split_rounding == "up" else ROUND_FLOOR
            shares = int((shares * ratio).to_integral_value(rounding=rounding))
        balance += dividend

    sold = bought = 0
    sale = purchase = Decimal(0)
    if symbol != target:
        sold = shares
        sale = opening_price * sold
        balance += sale * (1 - rate)
        if target:
            bought = int(balance // (closing_price * (1 + rate)))
            purchase = closing_price * bought
            balance -= purchase * (1 + rate)
        shares = bought

    turnover = sale + purchase
    nav = balance + shares * closing_price
    if balance < 0 or not isfinite(float(nav)) or not isfinite(float(turnover)):
        raise ValueError("Settlement exceeds supported range")
    return Settlement(
        cash=float(balance),
        symbol=target if shares else "",
        shares=shares,
        dividend=float(dividend),
        sold=sold,
        bought=bought,
        sale=float(sale),
        purchase=float(purchase),
        fee=float(turnover * fee_rate),
        slippage=float(turnover * slip_rate),
        nav=float(nav),
    )
