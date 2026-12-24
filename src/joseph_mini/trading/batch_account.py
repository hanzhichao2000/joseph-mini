from datetime import datetime

from joseph_mini.oms.protocols import (
    BatchAccountSnapshot,
    BatchContractEconomics,
    BatchPosition,
)
from joseph_mini.trading.day_context import MiniDayContext
from joseph_mini.trading.position import leg_margin_rate


class MiniBatchAccountView:
    def __init__(self, context: MiniDayContext) -> None:
        self._context = context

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
