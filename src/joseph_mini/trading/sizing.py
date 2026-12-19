"""The one conversion from physical nominal targets to absolute quantities.

A sizer is a pure function of its inputs. The caller decides when it runs and
therefore which reference prices, budget and fees it sees: the decision close, or
the execution clock once earlier orders have been confirmed. Nothing here reads a
ledger, a later bar or a default trading unit.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from math import isfinite
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class SizingTarget:
    """A physical nominal target: the long weight of one symbol and what is held."""

    symbol: str
    weight: float
    held: float = 0.0

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("a sizing target requires a symbol")
        for name, value in (("weight", self.weight), ("held", self.held)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):
                raise ValueError(f"{name} of {self.symbol} must be finite")
        if self.held < 0:
            raise ValueError(f"held quantity of {self.symbol} must be non-negative")


@runtime_checkable
class PositionSizer(Protocol):
    """Convert one batch of nominal targets into absolute quantities under one budget."""

    def size(
        self,
        targets: Sequence[SizingTarget],
        *,
        budget: float,
        prices: Mapping[str, float],
        lot_sizes: Mapping[str, int],
        multipliers: Mapping[str, float],
        fee: Callable[[str, float], float],
    ) -> tuple[float, ...]:
        """Return one absolute target per input, in the input order.

        `fee(symbol, quantity)` estimates the fee of a trade: positive for a buy,
        negative for a sell.
        """
        ...


def _terms(symbol: str, prices: Mapping[str, float], multipliers: Mapping[str, float]) -> Decimal:
    for name, values in (("price", prices), ("multiplier", multipliers)):
        try:
            value = values[symbol]
        except KeyError:
            raise ValueError(f"missing {name} evidence for {symbol}") from None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{name} of {symbol} must be finite")
        if value <= 0:
            raise ValueError(f"{name} of {symbol} must be positive")
    return Decimal(str(prices[symbol])) * Decimal(str(multipliers[symbol]))


def _budget(budget: float) -> None:
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not isfinite(budget):
        raise ValueError("sizing budget must be finite")


def _fee(fee: Callable[[str, float], float], symbol: str, quantity: Decimal) -> Decimal:
    if not quantity:
        return Decimal(0)
    value = fee(symbol, float(quantity))
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(f"fee estimate for {symbol} must be finite and non-negative")
    return Decimal(str(value))


class FractionalContracts:
    """Spend the budget by weight without rounding; admission floors to whole lots."""

    def size(
        self,
        targets: Sequence[SizingTarget],
        *,
        budget: float,
        prices: Mapping[str, float],
        lot_sizes: Mapping[str, int],
        multipliers: Mapping[str, float],
        fee: Callable[[str, float], float],
    ) -> tuple[float, ...]:
        _budget(budget)
        sized = []
        for target in targets:
            if target.weight == 0:
                sized.append(0.0)
                continue
            unit = _terms(target.symbol, prices, multipliers)
            sized.append(float(Decimal(str(budget)) * Decimal(str(target.weight)) / unit))
        return tuple(sized)


class WholeLots:
    """Share one long budget across a batch by weight, floored to the declared unit.

    The largest budget whose targets, including fees on the net trade against what
    is held, leave non-negative cash is used. Every member is scaled by the same
    budget, so no rank or code order biases who receives the last unit.
    """

    def size(
        self,
        targets: Sequence[SizingTarget],
        *,
        budget: float,
        prices: Mapping[str, float],
        lot_sizes: Mapping[str, int],
        multipliers: Mapping[str, float],
        fee: Callable[[str, float], float],
    ) -> tuple[float, ...]:
        _budget(budget)
        if budget < 0:
            raise ValueError("sizing budget must be non-negative")
        if len({target.symbol for target in targets}) != len(targets):
            raise ValueError("a sizing batch must name each symbol once")
        units: dict[str, tuple[Decimal, int]] = {}
        for target in targets:
            if target.weight < 0:
                raise ValueError(f"whole-lot sizing supports long targets only: {target.symbol}")
            try:
                lot = lot_sizes[target.symbol]
            except KeyError:
                raise ValueError(f"missing trading unit evidence for {target.symbol}") from None
            if isinstance(lot, bool) or type(lot) is not int or lot <= 0:
                raise ValueError(f"trading unit of {target.symbol} must be a positive integer")
            units[target.symbol] = (_terms(target.symbol, prices, multipliers), lot)
        if not any(target.weight > 0 for target in targets):
            return tuple(0.0 for _ in targets)
        wealth = Decimal(str(budget))
        weights = {target.symbol: Decimal(str(target.weight)) for target in targets}
        held = {target.symbol: Decimal(str(target.held)) for target in targets}

        def cost(allowance: Decimal) -> tuple[dict[str, Decimal], Decimal]:
            quantities: dict[str, Decimal] = {}
            spent = Decimal(0)
            for target in targets:
                unit, lot = units[target.symbol]
                quantities[target.symbol] = (
                    (allowance * weights[target.symbol] / (unit * lot)).to_integral_value(
                        rounding=ROUND_FLOOR
                    )
                    if target.weight
                    else Decimal(0)
                )
                quantity = quantities[target.symbol] * lot
                spent += quantity * unit
                spent += _fee(fee, target.symbol, quantity - held[target.symbol])
            return quantities, wealth - spent

        reachable, cash = cost(wealth)
        if cash >= 0:
            return self._absolute(targets, reachable, units)
        quantities = dict.fromkeys(units, Decimal(0))
        ceiling, floor = wealth, Decimal(0)
        for _ in range(64):
            allowance = (floor + ceiling) / 2
            candidate, cash = cost(allowance)
            if cash < 0:
                ceiling = allowance
                continue
            floor = allowance
            quantities = candidate
            if candidate == reachable:
                break
        return self._absolute(targets, quantities, units)

    @staticmethod
    def _absolute(
        targets: Sequence[SizingTarget],
        quantities: Mapping[str, Decimal],
        units: Mapping[str, tuple[Decimal, int]],
    ) -> tuple[float, ...]:
        return tuple(
            float(quantities[target.symbol] * units[target.symbol][1]) for target in targets
        )
