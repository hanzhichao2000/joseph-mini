"""Notebook presentation of published Batch account results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from joseph_mini.experimental.analytics import evaluate_nav

if TYPE_CHECKING:
    from joseph_mini.batch_results import PublishedBatch


class _DisplayTable:
    """Render all rows and columns without changing global pandas options."""

    def __init__(self, frame: Any) -> None:
        self._frame = frame

    def __repr__(self) -> str:
        return str(self._frame.to_string())

    def _repr_html_(self) -> str:
        return str(self._frame.to_html())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._frame, name)


@dataclass(frozen=True)
class Performance:
    net: Any
    summary: Any
    annual_returns: Any
    values: Any
    drawdowns: Any

    def plot(self, *, strategies: list[str]) -> None:
        import matplotlib.pyplot as plt  # type: ignore

        if not strategies or len(set(strategies)) != len(strategies):
            raise ValueError("strategies must be unique and nonempty")
        if not set(strategies) <= set(self.values.columns):
            raise ValueError("unknown strategy")
        _, (top, bottom) = plt.subplots(
            2,
            1,
            figsize=(12, 7),
            sharex=True,
            layout="constrained",
            gridspec_kw={"height_ratios": [2, 1]},
        )
        for name in self.values.columns:
            if name not in strategies:
                top.plot(self.values.index, self.values[name], label=name, lw=1, alpha=0.65)
        for name in strategies:
            (line,) = top.plot(self.values.index, self.values[name], label=name, lw=1.8)
            bottom.plot(
                self.drawdowns.index,
                100 * self.drawdowns[name],
                label=name,
                lw=1.45,
                color=line.get_color(),
            )
        top.set(ylabel="Unit NAV", title="Growth of one unit of capital after fees")
        bottom.set(ylabel="Drawdown (%)", xlabel="Trading year")
        for axis in (top, bottom):
            axis.legend(ncol=4, frameon=False, fontsize=9)
            axis.grid(axis="y", alpha=0.2)
            axis.spines[["top", "right"]].set_visible(False)
        plt.show()


def performance(results: PublishedBatch) -> Performance:
    import pandas as pd  # type: ignore[import-untyped]

    if results.run is None:
        raise ValueError("run record is missing")
    records = results.run.get("strategies", [])
    budgets = {row["instance_id"]: row.get("budget") for row in records}
    if len(records) != len(budgets) or set(budgets) != set(results.instances):
        raise ValueError("strategy budgets are incomplete")
    if any(
        not isinstance(v, (int, float)) or isinstance(v, bool) or not 0 < v < float("inf")
        for v in budgets.values()
    ):
        raise ValueError("strategy budgets must be positive and finite")
    values = pd.DataFrame(
        {
            name: pd.Series(
                instance.tables["daily"].column("equity").to_pylist(),
                index=pd.to_datetime(instance.tables["daily"].column("trading_date").to_pylist()),
            )
            / budgets[name]
            for name, instance in results.instances.items()
        }
    )
    if values.empty or values.isna().any().any():
        raise ValueError("daily account records are incomplete")
    reports = {
        name: evaluate_nav(values.index.date.tolist(), values[name].to_numpy()) for name in values
    }
    fees = {name: instance.summary["total_fees"] for name, instance in results.instances.items()}
    capital = pd.Series(budgets)
    net = pd.DataFrame(
        {"Net P&L": values.iloc[-1] * capital - capital, "Fees": pd.Series(fees)}
    ).round(2)
    summary = (
        pd.DataFrame({name: report.metrics for name, report in reports.items()})
        .loc[["total", "cagr", "vol", "max_drawdown", "sharpe", "calmar"]]
        .copy()
    )
    summary.iloc[:4] *= 100
    summary.index = [
        "Total return (%)",
        "CAGR (%)",
        "Volatility (%)",
        "Max drawdown (%)",
        "Sharpe",
        "Calmar",
    ]
    annual = pd.DataFrame({name: report.annual for name, report in reports.items()})
    annual.index.name = "Calendar year (%)"
    annual = (100 * annual).round(2).astype(object).fillna("—")
    drawdowns = pd.DataFrame(
        {name: report.drawdown for name, report in reports.items()}, index=values.index
    )
    return Performance(
        _DisplayTable(net),
        _DisplayTable(summary.round(4)),
        _DisplayTable(annual),
        values,
        drawdowns,
    )
