"""Offline research on aligned arrays. Rows are periods, columns are assets."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .fixed_stats import _ranks


def evaluate_factor(scores: ArrayLike, forward_returns: ArrayLike) -> NDArray[np.float64]:
    """Cross-sectional Rank IC per review. NaN scores exclude unavailable assets."""
    x, y = np.asarray(scores, dtype=float), np.asarray(forward_returns, dtype=float)
    if x.ndim != 2 or x.shape != y.shape or not x.size:
        raise ValueError("Expected aligned score and return matrices")
    if np.isinf(x).any() or not np.isfinite(y[~np.isnan(x)]).all():
        raise ValueError("Every eligible asset needs a finite score and forward return")
    ic = np.full(len(x), np.nan)
    for i, row in enumerate(x):
        mask = ~np.isnan(row)
        if mask.sum() < 2:
            continue
        a, b = _ranks(row[mask]), _ranks(y[i, mask])
        if np.ptp(a) and np.ptp(b):
            ic[i] = np.corrcoef(a, b)[0, 1]
    return ic


def evaluate_portfolio(weights: ArrayLike, returns: ArrayLike) -> NDArray[np.float64]:
    """Frictionless unit NAV from long-only closing weights and close-to-close returns.

    Start in cash. Row t weights earn row t+1 returns. Supply weights on every
    close. Unallocated capital earns zero and unheld returns may be missing.
    """
    w, r = np.asarray(weights, dtype=float), np.asarray(returns, dtype=float)
    if w.ndim != 2 or w.shape != r.shape or not w.size:
        raise ValueError("Expected aligned weight and return matrices")
    if not np.isfinite(w).all() or (w < 0).any() or (w.sum(axis=1) > 1 + 1e-12).any():
        raise ValueError("Expected finite long-only weights with total at most one")
    held = w[:-1]
    earned = np.where(held > 0, r[1:], 0.0)
    if not np.isfinite(earned).all() or (earned < -1).any():
        raise ValueError("Missing or invalid return on a holding")
    return np.cumprod(np.r_[1.0, 1 + (held * earned).sum(axis=1)])


@dataclass(frozen=True)
class NavReport:
    metrics: dict[str, float]
    annual: dict[int, float]
    drawdown: NDArray[np.float64]


def evaluate_nav(dates: Sequence[date], unit_nav: ArrayLike) -> NavReport:
    """Daily unit NAV after a starting value of one, including any entry costs.

    Use inclusive calendar days for CAGR, 252 sessions for sample volatility
    and a zero risk-free rate. Undefined ratios are NaN.
    """
    nav = np.asarray(unit_nav, dtype=float)
    if (
        nav.shape != (len(dates),)
        or not len(dates)
        or not np.isfinite(nav).all()
        or (nav <= 0).any()
    ):
        raise ValueError("Expected positive finite daily NAV aligned to dates")
    if any(b <= a for a, b in pairwise(dates)):
        raise ValueError("Expected increasing dates")
    values = np.r_[1.0, nav]
    daily = np.diff(values) / values[:-1]
    span = (dates[-1] - dates[0]).days + 1
    cagr = float(nav[-1] ** (365.2425 / span) - 1)
    vol = float(daily.std(ddof=1) * np.sqrt(252)) if len(nav) > 1 else np.nan
    if vol < 1e-12:
        vol = 0.0
    drawdown = (values / np.maximum.accumulate(values) - 1)[1:]
    worst = float(drawdown.min())
    metrics = {
        "total": float(nav[-1] - 1),
        "cagr": cagr,
        "vol": vol,
        "max_drawdown": worst,
        "sharpe": float(daily.mean() * 252 / vol) if vol > 0 else np.nan,
        "calmar": cagr / -worst if worst < 0 else np.nan,
    }
    annual: dict[int, float] = {}
    for day, change in zip(dates, daily, strict=True):
        annual[day.year] = annual.get(day.year, 1.0) * (1 + change)
    return NavReport(metrics, {year: growth - 1 for year, growth in annual.items()}, drawdown)


def evaluate_equal_weight(eligible: ArrayLike, levels: ArrayLike) -> NDArray[np.float64]:
    """Frictionless unit NAV. Reset at nonempty rows, drift between reviews.

    Rows represent closing sessions. Mark eligible assets only at a rebalance
    close. Use total-return levels, including one mark for each held asset.
    """
    pool = np.asarray(eligible)
    prices = np.asarray(levels, dtype=float)
    if pool.dtype != bool or pool.ndim != 2 or pool.shape != prices.shape or not pool.size:
        raise ValueError("Expected aligned boolean membership and level matrices")
    nav = np.ones(len(prices))
    units = np.zeros(prices.shape[1])
    for i, (members, row) in enumerate(zip(pool, prices, strict=True)):
        held = units > 0
        required = row[held | members]
        if not np.isfinite(required).all() or (required <= 0).any():
            raise ValueError("Missing mark for an eligible or held asset")
        if held.any():
            nav[i] = units[held] @ row[held]
        if members.any():
            units.fill(0)
            units[members] = nav[i] / members.sum() / row[members]
    return nav
