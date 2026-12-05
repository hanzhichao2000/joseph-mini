"""The fill seam: the engine submits an order to a fill policy and applies the reports.

The engine imports no concrete simulator. The package registers the default policy (close
price) at import; the batch injects one per run, and the trading gateway will carry the
contract and the simulators out unchanged.
"""

from typing import Protocol, runtime_checkable

from joseph_mini.trading.models import Bar, BarData, Fill, Order


@runtime_checkable
class FillPolicy(Protocol):
    def simulate(
        self, order: Order, current_bar: Bar | BarData, next_bar: Bar | BarData | None = None
    ) -> list[Fill]: ...


_default: FillPolicy | None = None


def set_default_fill_policy(policy: FillPolicy) -> None:
    global _default
    _default = policy


def default_fill_policy() -> FillPolicy:
    if _default is None:
        raise RuntimeError("no fill policy registered; construct the engine with fill_policy")
    return _default
