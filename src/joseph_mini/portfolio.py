"""Account capital and fixed-share allocation policies."""

from dataclasses import dataclass, field
from typing import Literal, Protocol

from joseph_mini.trading.economics import ProductCommissionConfig


@dataclass(frozen=True)
class Account:
    initial_capital: float
    commission: ProductCommissionConfig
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
        self, product: str, contract: str, weight: float, price: float, multiplier: float
    ) -> float: ...


@dataclass
class EqualNotionalAllocation:
    account_capital: float
    _share: float | None = field(default=None, init=False)
    sizings: dict[str, Sizing] = field(default_factory=dict, init=False)

    def share(self, instance_count: int) -> float:
        if instance_count <= 0:
            raise ValueError("instance count must be positive")
        share = self.account_capital / instance_count
        if self._share is not None and self._share != share:
            raise ValueError("instance count cannot change during a run")
        self._share = share
        return share

    def target(
        self, product: str, contract: str, weight: float, price: float, multiplier: float
    ) -> float:
        previous = self.sizings.get(product)
        if previous is not None and (previous.contract, previous.weight) == (contract, weight):
            return previous.target_quantity
        if self._share is None:
            raise ValueError("instance share must be configured before sizing")
        quantity = self._share * weight / (price * multiplier)
        self.sizings[product] = Sizing(contract, weight, quantity)
        return quantity
