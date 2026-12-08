"""Account capital and fixed-share allocation policies."""

from dataclasses import dataclass, field
from typing import Literal, Protocol


@dataclass(frozen=True)
class Account:
    initial_capital: float
    kind: Literal["virtual", "physical"] = "virtual"


@dataclass(frozen=True)
class Portfolio:
    account: Account
    allocation: Literal["equal_notional"]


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

    def episode_share(self, product: str, instance: str | None = None) -> float: ...


@dataclass
class EqualNotionalAllocation:
    account_capital: float
    _share: float | None = field(default=None, init=False)
    sizings: dict[str, Sizing] = field(default_factory=dict, init=False)
    _episode_shares: dict[str, float] = field(default_factory=dict, init=False)

    def share(self, instance_count: int) -> float:
        if instance_count <= 0:
            raise ValueError("instance count must be positive")
        share = self.account_capital / instance_count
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
        key = instance if instance is not None else product
        if weight == 0:
            self.sizings.pop(key, None)
            return 0.0
        previous = self.sizings.get(key)
        if previous is not None and (previous.contract, previous.weight) == (contract, weight):
            return previous.target_quantity
        if self._share is None:
            raise ValueError("instance share must be configured before sizing")
        share = self._episode_shares.setdefault(key, self._share)
        quantity = share * weight / (price * multiplier)
        self.sizings[key] = Sizing(contract, weight, quantity)
        return quantity

    def episode_share(self, product: str, instance: str | None = None) -> float:
        key = instance if instance is not None else product
        share = self._episode_shares.get(key, self._share)
        if share is None:
            raise ValueError("instance share must be configured before sizing")
        return share

    def release(self, instance: str) -> None:
        self._episode_shares.pop(instance, None)
        self.sizings.pop(instance, None)
