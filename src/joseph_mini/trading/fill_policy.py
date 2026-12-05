"""The fill seam: the engine submits an order to a fill policy and applies the reports.

This is Mini's internal, bar-driven interim seam: it carries no commands, reports or venue
clock and is not the gateway contract. The host injects a policy; the default is a pure
factory with no import-time registration.
"""

from typing import Protocol, runtime_checkable

from joseph_mini.trading.models import Bar, BarData, Fill, Order


@runtime_checkable
class FillPolicy(Protocol):
    def simulate(
        self, order: Order, current_bar: Bar | BarData, next_bar: Bar | BarData | None = None
    ) -> list[Fill]: ...


def default_fill_policy() -> FillPolicy:
    """A fresh close-price policy; importing the package registers nothing."""
    from joseph_mini.trading.simulator import ClosePriceFillSimulator

    return ClosePriceFillSimulator()
