"""Account funding and physical sizing for an open position episode."""

from dataclasses import dataclass, field
from datetime import date, datetime
from math import isfinite
from typing import Any, Protocol

from joseph_mini.trading.sizing import FractionalContracts, PositionSizer, SizingTarget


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
