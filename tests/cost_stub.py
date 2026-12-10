from collections.abc import Mapping

from joseph_dal.execution_costs import CostRecord


class Costs:
    def __init__(self, rate=0, fixed_per_lot=0, multiplier=10, **rates):
        self.rate = rate
        self.fixed_per_lot = fixed_per_lot
        self.multiplier = multiplier
        self.rates = rates

    def cost(self, symbol, trading_day, at):
        multiplier = (
            self.multiplier[symbol] if isinstance(self.multiplier, Mapping) else self.multiplier
        )
        return CostRecord(
            symbol, trading_day, at, self.rate, self.fixed_per_lot, multiplier, **self.rates
        )


class SymbolCosts:
    def __init__(self, costs):
        self.costs = costs

    def cost(self, symbol, trading_day, at):
        try:
            costs = self.costs[symbol]
        except KeyError as exc:
            raise ValueError(f"missing cost for {symbol}") from exc
        return costs.cost(symbol, trading_day, at)


class ZeroCosts:
    def cost(self, symbol, trading_day, at):
        return CostRecord(symbol, trading_day, at, 0, 0, 1)
