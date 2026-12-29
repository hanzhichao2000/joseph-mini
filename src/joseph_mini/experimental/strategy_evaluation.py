"""Pure numpy/stdlib NAV metrics and Mini ledger reconciliation."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

_ALLOWED_ENTRIES = frozenset({"INIT", "FILL_PNL", "COMMISSION", "SETTLEMENT", "PORTFOLIO_TRANSFER"})


@dataclass(frozen=True)
class StrategyEvaluation:
    metrics: list[dict[str, Any]]
    annual: list[dict[str, Any]]
    curves: list[dict[str, Any]]
    excluded_instances: tuple[str, ...] = ()
    fractional_fills: int | None = None


def _day(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raise ValueError(f"Expected trading dates, got {value!r}")


def _dates(values: Sequence[Any]) -> list[date]:
    days = [_day(v) for v in values]
    if not days or len(set(days)) != len(days) or any(a >= b for a, b in pairwise(days)):
        raise ValueError("Expected nonempty, unique, increasing trading dates")
    return days


def _is_nan(value: Any) -> bool:
    return isinstance(value, (float, np.floating)) and math.isnan(float(value))


def _close(left: float, right: float, atol: float) -> bool:
    if not (math.isfinite(left) and math.isfinite(right)):
        return False
    return math.isclose(left, right, rel_tol=0.0, abs_tol=atol)


def evaluate_series(
    values: Sequence[float],
    dates: Sequence[Any],
    *,
    years: float | None = None,
    name: str = "Portfolio",
    mode: str = "as_booked",
    capital: float | None = None,
    fees_booked: float | None = None,
    fills: float | None = None,
) -> StrategyEvaluation:
    """Evaluate daily closes after a virtual starting NAV of 1.0."""
    norm_dates = _dates(dates)
    nav = np.asarray([float(v) for v in values], dtype=float)
    if len(nav) != len(norm_dates):
        raise ValueError("NAV length disagrees with trading dates")
    all_values = np.r_[1.0, nav]
    if not np.isfinite(all_values).all() or (all_values <= 0).any():
        raise ValueError("NAV must be finite and positive")
    span = years
    if span is None:
        span = ((norm_dates[-1] - norm_dates[0]).days + 1) / 365.2425
    span = float(span)
    if not math.isfinite(span) or span <= 0:
        raise ValueError("years must be finite and positive")

    returns = np.diff(all_values) / all_values[:-1]
    cagr = float(all_values[-1]) ** (1.0 / span) - 1.0
    vol = float(returns.std(ddof=1)) * math.sqrt(252) if len(returns) > 1 else float("nan")
    if vol < 1e-12:
        vol = 0.0
    downside = math.sqrt(252.0 * float(np.mean(np.minimum(returns, 0.0) ** 2)))
    running_peak = np.maximum.accumulate(all_values)
    drawdowns = all_values / running_peak - 1.0
    worst = float(drawdowns.min())
    peaks = np.flatnonzero(drawdowns == 0)
    duration = int(np.diff(np.r_[peaks, len(all_values)]).max()) - 1
    metrics = [
        {
            "name": name,
            "mode": mode,
            "days": len(nav),
            "years": span,
            "capital": capital,
            "fees_booked": fees_booked,
            "fills": fills,
            "total": float(all_values[-1]) - 1.0,
            "cagr": cagr,
            "vol": vol,
            "sharpe": float(returns.mean()) * 252.0 / vol if vol > 0 else float("nan"),
            "sortino": (float(returns.mean()) * 252.0 / downside if downside > 0 else float("nan")),
            "max_drawdown": worst,
            "max_drawdown_days": duration,
            "calmar": cagr / -worst if worst < 0 else float("nan"),
        }
    ]
    year_ends: dict[int, float] = {}
    for day, value in zip(norm_dates, nav, strict=True):
        year_ends[day.year] = float(value)
    annual: list[dict[str, Any]] = []
    prev = 1.0
    for year in sorted(year_ends):
        end_value = year_ends[year]
        annual.append({"name": name, "mode": mode, "year": year, "total": end_value / prev - 1.0})
        prev = end_value
    curves = [
        {"name": name, "mode": mode, "date": day, "nav": float(value)}
        for day, value in zip(norm_dates, nav, strict=True)
    ]
    return StrategyEvaluation(metrics=metrics, annual=annual, curves=curves)


def evaluate_nav(
    nav: Mapping[Any, float] | Sequence[float],
    *,
    years: float | None = None,
    name: str = "Portfolio",
    dates: Sequence[Any] | None = None,
) -> StrategyEvaluation:
    """Evaluate a positive finite daily NAV series (mapping or values plus dates)."""
    if isinstance(nav, Mapping):
        items = list(nav.items())
        return evaluate_series([v for _, v in items], [k for k, _ in items], years=years, name=name)
    if dates is None:
        raise ValueError("Expected trading dates")
    return evaluate_series(nav, dates, years=years, name=name)


def _records(table: Any) -> list[dict[str, Any]]:
    if hasattr(table, "to_pylist"):
        return [dict(r) for r in table.to_pylist()]
    return [dict(r) for r in table]


def _commission_and_fill_checks(
    ledger: Sequence[Mapping[str, Any]],
    fills: Sequence[Mapping[str, Any]],
) -> None:
    keys: list[tuple[Any, Any, Any]] = []
    fees: dict[tuple[Any, Any, Any], float] = {}
    for row in fills:
        day = _day(row["trading_date"])
        key = (day, row.get("symbol"), row.get("fill_id"))
        if any(v is None or _is_nan(v) for v in key):
            raise ValueError("Missing fill identity or duplicate fill_id")
        keys.append(key)
        fees[key] = float(row["fee"])
    if len({k[2] for k in keys}) != len(keys):
        raise ValueError("Missing fill identity or duplicate fill_id")

    comm: dict[tuple[Any, Any, Any], float] = {}
    realized: list[tuple[Any, Any, Any]] = []
    for row in ledger:
        kind = row.get("entry_type")
        if kind == "COMMISSION":
            ckey = (_day(row["trading_date"]), row.get("symbol"), row.get("source_id"))
            if ckey in comm:
                raise ValueError("Ledger COMMISSION or FILL_PNL disagrees with individual fills")
            comm[ckey] = float(row["amount"])
        elif kind == "FILL_PNL":
            realized.append((_day(row["trading_date"]), row.get("symbol"), row.get("source_id")))
    fee_keys = set(fees)
    if (
        len(comm) != len(fees)
        or any(k not in comm or not _close(-comm[k], fees[k], 1e-7) for k in fees)
        or any(k not in fee_keys for k in realized)
    ):
        raise ValueError("Ledger COMMISSION or FILL_PNL disagrees with individual fills")


def reconcile_ledger(
    ledger: Sequence[Mapping[str, Any]],
    fills: Sequence[Mapping[str, Any]],
    daily_dates: Sequence[Any],
    daily_equity: Sequence[float],
) -> None:
    """Verify per-fill commissions and daily closing balances for one sleeve."""
    norm_daily_dates = _dates(daily_dates)
    daily_set = set(norm_daily_dates)
    days = [_day(r["trading_date"]) for r in ledger]
    if (
        not ledger
        or ledger[0].get("entry_type") != "INIT"
        or any(r.get("entry_type") == "INIT" for r in ledger[1:])
        or days[0] > norm_daily_dates[0]
        or any(a > b for a, b in pairwise(days))
        or any(d not in daily_set for d in days[1:])
    ):
        raise ValueError("Invalid ledger sequence or date")
    amounts = [float(r["amount"]) for r in ledger]
    balances = [float(r["balance_after"]) for r in ledger]
    if (
        not all(math.isfinite(v) for v in (*amounts, *balances))
        or amounts[0] < 0
        or balances[0] < 0
        or not _close(amounts[0], balances[0], 1e-6)
    ):
        raise ValueError("Invalid ledger balance or opening amount")
    _commission_and_fill_checks(ledger, fills)
    running = amounts[0]
    closing_by_day: dict[date, float] = {}
    for day, amount, balance in zip(days[1:], amounts[1:], balances[1:], strict=True):
        running += amount
        if not _close(running, balance, 1e-6):
            raise ValueError("Invalid ledger balance or opening amount")
        closing_by_day[day] = balance
    last = balances[0]
    for day, equity in zip(norm_daily_dates, daily_equity, strict=True):
        if day in closing_by_day:
            last = closing_by_day[day]
        if not _close(last, float(equity), 1e-6):
            raise ValueError("Daily equity disagrees with ledger closing balance")


def _funded_balances(
    daily: list[dict[str, Any]], ledger: list[dict[str, Any]], fills: list[dict[str, Any]]
) -> list[float]:
    """Reconcile cash movements separately from the marked value of a funded account."""
    trades = {}
    changes: dict[date, list[tuple[str, float]]] = defaultdict(list)
    holdings: dict[str, float] = defaultdict(float)
    for fill in fills:
        if fill.get("side") not in ("BUY", "SELL") or fill.get("fill_price") is None:
            raise ValueError("Invalid funded fill")
        sign = -1 if fill["side"] == "BUY" else 1
        key = (_day(fill["trading_date"]), fill["symbol"], fill["fill_id"])
        changes[key[0]].append((key[1], -sign * float(fill["fill_quantity"])))
        trades[key] = sign * float(fill["fill_quantity"]) * float(fill["fill_price"])
    payments: Counter[tuple[date, str, float]] = Counter()
    pending: Counter[tuple[date, str, float]] = Counter()
    balances = []
    for row in daily:
        if any(row.get(k) is None for k in ("cash", "positions_value", "receivable")):
            raise ValueError("Incomplete funded daily balances")
        cash = float(row["cash"])
        marked = cash + float(row["positions_value"]) + float(row["receivable"])
        if not _close(marked, float(row["equity"]), 1e-6):
            raise ValueError("Funded equity disagrees with cash, positions and receivables")
        balances.append(cash)
        day = _day(row["trading_date"])
        accrued = set()
        converted = set()
        for action in json.loads(row.get("corporate_actions") or "[]"):
            if action["action"] == "conversion":
                symbol = action["symbol"]
                ratio = float(action["ratio"])
                units = float(action["new_units"])
                if (
                    symbol in converted
                    or holdings[symbol] <= 0
                    or not _close(holdings[symbol], float(action["units"]), 1e-6)
                    or not math.isfinite(ratio)
                    or ratio <= 0
                ):
                    raise ValueError("Conversion disagrees with opening holdings")
                exact = Decimal(str(holdings[symbol])) * Decimal(str(ratio))
                if units not in (math.floor(exact), math.ceil(exact)):
                    raise ValueError("Conversion quantity disagrees with ratio")
                converted.add(symbol)
                holdings[symbol] = units
                continue
            if action["action"] not in ("dividend_accrued", "dividend_paid"):
                continue
            due = date.fromisoformat(action["payment_date"])
            symbol, amount = action["symbol"], float(action["amount"])
            entitlement = (due, symbol, amount)
            if action["action"] == "dividend_accrued":
                if (
                    symbol in accrued
                    or symbol in converted
                    or holdings[symbol] <= 0
                    or not _close(holdings[symbol], float(action["units"]), 1e-6)
                    or due < day
                    or not _close(
                        amount, float(action["units"]) * float(action["cash_per_unit"]), 1e-6
                    )
                ):
                    raise ValueError("Invalid dividend accrual")
                accrued.add(symbol)
                pending[entitlement] += 1
            else:
                if due > day or not pending[entitlement]:
                    raise ValueError("Early or unmatched dividend payment")
                pending[entitlement] -= 1
                payments[(day, symbol, amount)] += 1
        # Corporate actions precede fills on the same trading day.
        for symbol, delta in changes[day]:
            holdings[symbol] += delta
        outstanding = math.fsum(key[2] * count for key, count in pending.items())
        if not _close(outstanding, float(row["receivable"]), 1e-6):
            raise ValueError("Dividend accruals disagree with receivable")
    for entry in ledger:
        kind = entry["entry_type"]
        day = _day(entry["trading_date"])
        if kind == "TRADE_VALUE":
            expected = trades.pop((day, entry.get("symbol"), entry.get("source_id")), None)
            if expected is None or not _close(expected, float(entry["amount"]), 1e-6):
                raise ValueError("Trade value disagrees with fill")
        elif kind == "DIVIDEND":
            payments[(day, entry["symbol"], float(entry["amount"]))] -= 1
    if trades or any(payments.values()):
        raise ValueError("Unmatched trade or dividend payment")
    return balances


def _read_instance(
    instance: Any,
) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]], int]:
    tables = instance.tables
    summary = instance.summary
    raw_daily = _records(tables["daily"])
    daily_dates = _dates([r["trading_date"] for r in raw_daily])
    daily = [
        {
            "trading_date": day,
            "equity": float(r["equity"]),
            "fees": float(r["fees"]),
            "fill_count": r["fill_count"],
        }
        for day, r in zip(daily_dates, raw_daily, strict=True)
    ]
    if not all(
        math.isfinite(r["equity"])
        and math.isfinite(r["fees"])
        and math.isfinite(float(r["fill_count"]))
        for r in daily
    ) or not _close(daily[-1]["equity"], float(summary["terminal_equity"]), 1e-6):
        raise ValueError("Invalid daily records or inconsistent terminal equity")

    fills = _records(tables["fills"])
    if not all(math.isfinite(float(r["fee"])) for r in fills):
        raise ValueError("Daily fees or fill counts disagree with fills")
    fee_sum_by_day: dict[date, float] = {}
    count_by_day: dict[date, int] = {}
    for r in fills:
        day = _day(r["trading_date"])
        fee_sum_by_day[day] = fee_sum_by_day.get(day, 0.0) + float(r["fee"])
        count_by_day[day] = count_by_day.get(day, 0) + 1
    booked_counts = [count_by_day.get(r["trading_date"], 0) for r in daily]
    booked_fees = [fee_sum_by_day.get(r["trading_date"], 0.0) for r in daily]
    if (
        len(fills) != summary["fill_count"]
        or sum(booked_counts) != len(fills)
        or booked_counts != [r["fill_count"] for r in daily]
        or not all(
            _close(bf, float(r["fees"]), 1e-7) for bf, r in zip(booked_fees, daily, strict=True)
        )
    ):
        raise ValueError("Daily fees or fill counts disagree with fills")
    if not _close(math.fsum(r["fees"] for r in daily), float(summary["total_fees"]), 1e-7):
        raise ValueError("Daily fees disagree with total_fees")

    quantities = [float(r["fill_quantity"]) for r in fills]
    if not all(math.isfinite(q) and q > 0 for q in quantities):
        raise ValueError("Invalid fill quantity")
    fractional = int(sum(1 for q in quantities if abs(q - round(q)) > 1e-9))

    ledger = _records(tables["ledger"])
    funded = any(
        r.get(k) is not None for r in raw_daily for k in ("cash", "positions_value", "receivable")
    )
    allowed = _ALLOWED_ENTRIES
    balances = [r["equity"] for r in daily]
    if funded:
        allowed = frozenset({"INIT", "TRADE_VALUE", "COMMISSION", "DIVIDEND", "PORTFOLIO_TRANSFER"})
        balances = _funded_balances(raw_daily, ledger, fills)
    reconcile_ledger(
        ledger,
        fills,
        [r["trading_date"] for r in daily],
        balances,
    )
    init_amounts = [float(r["amount"]) for r in ledger if r.get("entry_type") == "INIT"]
    if (
        len(init_amounts) != 1
        or not math.isfinite(init_amounts[0])
        or init_amounts[0] < 0
        or not all(r.get("entry_type") in allowed for r in ledger)
    ):
        raise ValueError("Invalid capital or unsupported ledger entries")
    transfers = [r for r in ledger if r.get("entry_type") == "PORTFOLIO_TRANSFER"]
    return init_amounts[0], daily, transfers, fractional


def _read_account_config(batch: Any) -> float:
    if batch.run is None:
        raise ValueError("Mini v1 lacks run configuration needed to verify initial capital")
    configuration = batch.run.get("configuration") if isinstance(batch.run, dict) else None
    if not isinstance(configuration, dict):
        raise ValueError("Missing or invalid run configuration")  # noqa: TRY004
    portfolio = configuration.get("portfolio")
    if portfolio is not None and not isinstance(portfolio, dict):
        raise ValueError("Invalid portfolio configuration")
    if "accounts" in configuration and isinstance(portfolio, dict) and "accounts" in portfolio:
        raise ValueError("ambiguous account representations")
    accounts = (
        configuration.get("accounts")
        if "accounts" in configuration
        else (portfolio.get("accounts") if isinstance(portfolio, dict) else None)
    )
    if (
        not isinstance(accounts, list)
        or len(accounts) != 1
        or not batch.instances
        or "Portfolio" in batch.instances
    ):
        raise ValueError("Expected a single account with distinct strategy names")
    account = accounts[0]
    cap = account.get("initial_capital") if isinstance(account, dict) else None
    if (
        isinstance(cap, bool)
        or not isinstance(cap, (int, float))
        or not math.isfinite(cap)
        or cap <= 0
    ):
        raise ValueError("Invalid or missing initial capital")
    return float(cap)


def _fixed_openings(batch: Any, configured_capital: float) -> dict[str, float]:
    """Use recorded budgets only when configuration proves an independent fixed share."""
    run = batch.run
    config = run.get("configuration", {})
    accounts = config.get("accounts")
    if accounts is None and isinstance(config.get("portfolio"), dict):
        accounts = config["portfolio"].get("accounts")
    strategies = config.get("strategies")
    portfolios = config.get("portfolios")
    records = run.get("strategies")
    if not (
        isinstance(accounts, list)
        and isinstance(strategies, list)
        and isinstance(portfolios, list)
        and isinstance(records, list)
    ):
        return {}
    account_id = accounts[0].get("id") if isinstance(accounts[0], dict) else None
    if not isinstance(account_id, str):
        return {}
    result: dict[str, float] = {}
    for name in batch.instances:
        declarations = [r for r in strategies if isinstance(r, dict) and r.get("id") == name]
        evidence = [r for r in records if isinstance(r, dict) and r.get("instance_id") == name]
        if not declarations or not evidence:
            continue
        declaration = declarations[0]
        portfolio_id = declaration.get("portfolio")
        policies = [p for p in portfolios if isinstance(p, dict) and p.get("id") == portfolio_id]
        if len(policies) != 1 or policies[0].get("klass") not in (
            "EqualNotional",
            "joseph_alpha.components.EqualWeight",
        ):
            continue
        if len(declarations) != 1 or len(evidence) != 1:
            raise ValueError("Duplicate fixed allocation evidence")
        record = evidence[0]
        if record.get("execution_scope") != "independent_subledger":
            continue
        if (
            declaration.get("accounts") != [account_id]
            or record.get("account") != account_id
            or record.get("portfolio") != portfolio_id
        ):
            raise ValueError("Conflicting fixed allocation binding")
        bound = [r for r in strategies if isinstance(r, dict) and r.get("accounts") == [account_id]]
        if not bound:
            raise ValueError("Invalid fixed allocation binding")
        expected = configured_capital / len(bound)
        budget = record.get("budget")
        if (
            isinstance(budget, bool)
            or not isinstance(budget, (int, float))
            or not _close(float(budget), expected, 1e-6)
        ):
            raise ValueError("Conflicting fixed allocation budget")
        result[name] = expected
    return result


def evaluate_batch(batch: Any) -> StrategyEvaluation:
    """Reconcile single-account Mini sleeves and evaluate booked and fee-added NAV."""
    configured_capital = _read_account_config(batch)
    fixed_openings = _fixed_openings(batch, configured_capital)
    fractional_fills = 0
    capital = 0.0
    combined: list[dict[str, Any]] | None = None
    transfers: list[dict[str, Any]] = []
    excluded: list[str] = []
    series: dict[str, tuple[float, list[dict[str, Any]]]] = {}
    for name, instance in batch.instances.items():
        initial, daily, movements, fractional = _read_instance(instance)
        if name in fixed_openings and not _close(initial, fixed_openings[name], 1e-6):
            raise ValueError("Sleeve initial capital disagrees with fixed allocation")
        fractional_fills += fractional
        if combined is not None:
            if [r["trading_date"] for r in combined] != [r["trading_date"] for r in daily]:
                raise ValueError("Instance trading dates disagree")
            combined = [
                {
                    "trading_date": c["trading_date"],
                    "equity": c["equity"] + d["equity"],
                    "fees": c["fees"] + d["fees"],
                    "fill_count": c["fill_count"] + d["fill_count"],
                }
                for c, d in zip(combined, daily, strict=True)
            ]
        else:
            combined = [dict(r) for r in daily]
        capital += initial
        if movements:
            transfers.extend(movements)
        if initial == 0 or movements:
            excluded.append(name)
        else:
            series[name] = (initial, daily)
    assert combined is not None
    if capital <= 0 or not _close(capital, configured_capital, 1e-6):
        raise ValueError("Initial capital does not reconcile")
    if transfers:
        sums: dict[Any, float] = {}
        for row in transfers:
            day = _day(row["trading_date"])
            sums[day] = sums.get(day, 0.0) + float(row["amount"])
        if not all(math.isfinite(v) and abs(v) <= 1e-6 for v in sums.values()):
            raise ValueError("Portfolio transfers do not balance by day")
    series["Portfolio"] = (capital, combined)

    metrics: list[dict[str, Any]] = []
    annual: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    for name, (initial, daily) in series.items():
        nav = [r["equity"] / initial for r in daily]
        costs: dict[str, Any] = {
            "capital": initial,
            "fees_booked": math.fsum(r["fees"] for r in daily),
            "fills": sum(r["fill_count"] for r in daily),
        }
        days = [r["trading_date"] for r in daily]
        booked = evaluate_series(nav, days, name=name, mode="as_booked", **costs)
        cum_fee = 0.0
        adjusted = []
        for r, value in zip(daily, nav, strict=True):
            cum_fee += r["fees"]
            adjusted.append(value + cum_fee / initial)
        added = evaluate_series(adjusted, days, name=name, mode="add_back_fees", **costs)
        for report in (booked, added):
            metrics.extend(report.metrics)
            annual.extend(report.annual)
            curves.extend(report.curves)
    return StrategyEvaluation(
        metrics=metrics,
        annual=annual,
        curves=curves,
        excluded_instances=tuple(excluded),
        fractional_fills=fractional_fills,
    )


def evaluate_batch_result(result_dir: str | Path) -> StrategyEvaluation:
    """Read published Mini batch results lazily and evaluate reconciled NAV."""
    from joseph_mini.batch_results import read_results

    return evaluate_batch(read_results(Path(result_dir)))
