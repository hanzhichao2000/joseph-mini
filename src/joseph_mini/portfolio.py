"""Account funding and physical sizing for an open position episode."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from fractions import Fraction
from math import fsum, isfinite
from typing import Any, Protocol

from joseph_mini.trading.sizing import FractionalContracts, PositionSizer, SizingTarget
from joseph_mini.weight_types import WeightStrategyError


def _validate_multiplier(multiplier: float) -> None:
    if (
        isinstance(multiplier, bool)
        or not isinstance(multiplier, (int, float))
        or not isfinite(multiplier)
        or multiplier <= 0
    ):
        raise ValueError(f"multiplier must be positive and finite: {multiplier!r}")


def episode_resize_callback(
    replay: Any, plan: Any, policy: Any, day: date, instance: str, sizing_inputs: Any
) -> Any:
    """Preserve a shared episode's existing per-contract sizing behavior."""
    last_resize: datetime | None = None

    def resize(index: int, symbol: str, quantity: float, active: bool, pending: bool) -> float:
        nonlocal last_resize
        sizing = replay.opportunity_sizing.get((day, index))
        if sizing is None:
            return quantity
        product, weight, price, multiplier = sizing
        _, _, managed, bars = plan.opportunities[index]
        stamp = bars[symbol].timestamp
        if (
            stamp != last_resize
            and not active
            and not pending
            and instance in policy._episode_shares
        ):
            policy.release(instance)
            sizing_inputs.clear()
        last_resize = stamp
        for old in managed - {symbol}:
            policy.sizings.pop((instance, old), None)
            sizing_inputs.pop(old, None)
        if symbol not in sizing_inputs or sizing_inputs[symbol][1] != weight:
            sizing_inputs[symbol] = (symbol, weight, price, multiplier)
        quantity = policy.target(product, symbol, weight, price, multiplier, instance=instance)
        share = policy.episode_share(product, instance)
        replay.context[(day, index)].update(share=share, notional=share * abs(weight))
        return float(quantity)

    return resize


@dataclass(frozen=True)
class Sizing:
    contract: str
    weight: float
    target_quantity: float


@dataclass(frozen=True, slots=True)
class SettledLots:
    """One immutable final target for a settled futures decision leg."""

    product: str
    contract: str
    weight: float
    net_weight: Fraction
    price: float
    multiplier: float
    equity: float
    quantity: int


class SettledSizing:
    """Size each decision leg once from its funded account, without episode memory."""

    def __init__(self) -> None:
        self._results: dict[int, SettledLots] = {}

    def decide(
        self,
        index: int,
        product: str,
        contract: str,
        weight: float,
        price: float,
        multiplier: float,
        equity: float,
        *,
        contributions: tuple[float, ...] | None = None,
    ) -> SettledLots:
        values = (weight, price, multiplier, equity)
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v)
            for v in values
        ):
            raise ValueError("settled sizing requires finite numeric inputs")
        if price <= 0 or multiplier <= 0 or equity < 0:
            raise ValueError("settled sizing requires nonnegative equity and positive terms")
        if index in self._results:
            raise ValueError("settled decision leg was already sized")
        members = (weight,) if contributions is None else contributions
        if (
            not members
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v)
                for v in members
            )
            or fsum(members) != weight
        ):
            raise ValueError("settled contributions differ from the resolved weight")
        net_weight = sum((Fraction(Decimal(str(value))) for value in members), Fraction())
        ratio = (
            Fraction(Decimal(str(equity)))
            * abs(net_weight)
            / (Fraction(Decimal(str(price))) * Fraction(Decimal(str(multiplier))))
        )
        lots = ratio.numerator // ratio.denominator
        result = SettledLots(
            product,
            contract,
            weight,
            net_weight,
            price,
            multiplier,
            equity,
            -lots if net_weight < 0 else lots,
        )
        self._results[index] = result
        return result

    def result(self, index: int) -> SettledLots:
        try:
            return self._results[index]
        except KeyError as exc:
            raise ValueError("settled decision leg has not been sized") from exc


def settled_resize_callback(replay: Any, plan: Any, day: date, sizing: SettledSizing) -> Any:
    """Submit exactly the result already used by the target builder."""

    def resize(
        index: int, symbol: str, quantity: float, active: bool, pending: bool, equity: float
    ) -> float:
        result = sizing.result(index)
        if (
            symbol != result.contract
            or symbol != plan.opportunities[index][0]
            or equity != result.equity
        ):
            raise ValueError("settled submission differs from Portfolio result")
        replay.context[(day, index)].update(
            share=result.equity, notional=result.equity * abs(float(result.net_weight))
        )
        return result.quantity

    return resize


class Allocation(Protocol):
    def share(self, instance_count: int) -> float: ...

    def target(
        self,
        product: str,
        contract: str,
        weight: float,
        price: float,
        multiplier: float,
        *,
        instance: str | None = None,
    ) -> float: ...

    def sized(
        self,
        product: str,
        contract: str,
        weight: float,
        price: float,
        multiplier: float,
        *,
        instance: str | None = None,
    ) -> float: ...

    def episode_share(self, product: str, instance: str | None = None) -> float: ...


@dataclass(frozen=True)
class SessionCapital:
    eligible: bool
    balance: float
    committed: bool


@dataclass
class SessionFunding:
    """Assign cash from one portfolio budget without moving committed collateral."""

    capital: float
    _assigned: dict[int, float] = field(default_factory=dict, init=False)
    _reserve: float = field(init=False)

    def __post_init__(self) -> None:
        self._reserve = self.capital

    def allocate(self, states: dict[int, SessionCapital]) -> tuple[int, dict[int, float]]:
        count = sum(state.eligible for state in states.values())
        share = self.capital / count if count else 0.0
        changes: dict[int, float] = {}
        needs: dict[int, float] = {}
        for index, state in states.items():
            assigned = self._assigned.get(index, 0.0)
            desired = share if state.eligible else 0.0
            if not state.committed:
                debit = min(max(0.0, assigned - desired), max(0.0, state.balance))
                self._reserve += debit
                self._assigned[index] = assigned - debit
                changes[index] = -debit
            if desired > assigned:
                needs[index] = desired - assigned
        total = sum(needs.values())
        budget = min(total, self._reserve)
        for index, need in needs.items():
            credit = budget * (need / total)
            self._assigned[index] = self._assigned.get(index, 0.0) + credit
            changes[index] = credit
        self._reserve -= budget
        return count, changes


@dataclass
class EpisodeSizing:
    account_capital: float
    sizer: PositionSizer = field(default_factory=FractionalContracts)
    _share: float | None = field(default=None, init=False)
    _equity: float | None = field(default=None, init=False)
    sizings: dict[tuple[str, str], Sizing] = field(default_factory=dict, init=False)
    _episode_shares: dict[str, float] = field(default_factory=dict, init=False)

    def at_equity(self, equity: float) -> None:
        self._equity = equity

    def share(self, instance_count: int) -> float:
        if instance_count <= 0:
            raise ValueError("instance count must be positive")
        share = (self.account_capital if self._equity is None else self._equity) / instance_count
        self._share = share
        return share

    def target(
        self,
        product: str,
        contract: str,
        weight: float,
        price: float,
        multiplier: float,
        *,
        instance: str | None = None,
    ) -> float:
        _validate_multiplier(multiplier)
        key = instance if instance is not None else product
        # One budget per instance, one sticky quantity per physical leg.
        # Standalone product sizing keeps its original single-contract behavior.
        leg = (key, contract if instance is not None else product)
        if weight == 0:
            self.sizings.pop(leg, None)
            return 0.0
        previous = self.sizings.get(leg)
        if previous is not None and (previous.contract, previous.weight) == (contract, weight):
            return previous.target_quantity
        if self._share is None:
            raise ValueError("instance share must be configured before sizing")
        share = self._episode_shares.setdefault(key, self._share)
        quantity = self.sizer.size(
            [SizingTarget(contract, weight)],
            budget=share,
            prices={contract: price},
            lot_sizes={contract: 1},
            multipliers={contract: multiplier},
            fee=lambda symbol, quantity: 0.0,
        )[0]
        self.sizings[leg] = Sizing(contract, weight, quantity)
        return quantity

    def sized(
        self,
        product: str,
        contract: str,
        weight: float,
        price: float,
        multiplier: float,
        *,
        instance: str | None = None,
    ) -> float:
        """One conversion through the same sizer, without the sticky per-leg memory."""
        _validate_multiplier(multiplier)
        return self._size(
            contract, weight, price, multiplier, self.episode_share(product, instance)
        )

    def sized_at_equity(
        self, contract: str, weight: float, price: float, multiplier: float
    ) -> float:
        _validate_multiplier(multiplier)
        if self._share is None:
            raise ValueError("instance share must be configured before sizing")
        return self._size(contract, weight, price, multiplier, self._share)

    def _size(
        self, contract: str, weight: float, price: float, multiplier: float, budget: float
    ) -> float:
        _validate_multiplier(multiplier)
        return self.sizer.size(
            [SizingTarget(contract, weight)],
            budget=budget,
            prices={contract: price},
            lot_sizes={contract: 1},
            multipliers={contract: multiplier},
            fee=lambda symbol, quantity: 0.0,
        )[0]

    def episode_share(self, product: str, instance: str | None = None) -> float:
        key = instance if instance is not None else product
        share = self._episode_shares.get(key, self._share)
        if share is None:
            raise ValueError("instance share must be configured before sizing")
        return share

    def release(self, instance: str) -> None:
        self._episode_shares.pop(instance, None)
        for leg in tuple(self.sizings):
            if leg[0] == instance:
                del self.sizings[leg]


class InstanceAllocation:
    def __init__(
        self,
        policy: Allocation,
        instance: str | None,
        settled: Mapping[str, SettledLots] | None = None,
    ) -> None:
        self._policy = policy
        self._instance = instance
        self._settled = settled

    def share(self, instance_count: int) -> float:
        if self._settled is not None:
            if instance_count != 1 or not self._settled:
                raise WeightStrategyError("settled allocation requires one funded account")
            return next(iter(self._settled.values())).equity
        return self._policy.share(instance_count)

    def target(
        self,
        product: str,
        contract: str,
        weight: float,
        price: float,
        multiplier: float,
    ) -> float:
        if self._settled is not None:
            result = self._settled.get(contract)
            if result is None or (product, weight, price, multiplier) != (
                result.product,
                result.weight,
                result.price,
                result.multiplier,
            ):
                raise WeightStrategyError("settled allocation inputs differ from Portfolio result")
            return result.quantity
        return self._policy.target(
            product, contract, weight, price, multiplier, instance=self._instance
        )

    def episode_share(self, product: str, instance: str | None = None) -> float:
        if self._settled is not None:
            return self.share(1)
        return self._policy.episode_share(
            product, instance if instance is not None else self._instance
        )
