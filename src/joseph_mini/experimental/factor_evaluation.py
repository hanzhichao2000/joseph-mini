"""Pure numpy/stdlib three-mode factor evaluator."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from joseph_mini.experimental.fixed_stats import _ranks
from joseph_mini.experimental.signal_evaluation import icir

_SHANGHAI = ZoneInfo("Asia/Shanghai")
_MODES = ("cross_sectional", "time_series", "event_strength")


@dataclass(frozen=True)
class FactorEvaluation:
    summary: dict[str, Any]
    periods: list[dict[str, Any]]
    non_finite_dropped: int


def _is_null(value: Any) -> bool:
    if value is None or type(value).__name__ == "NaTType":
        return True
    return isinstance(value, (float, np.floating)) and math.isnan(float(value))


def _local_timestamp(value: Any) -> datetime:
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError("missing timestamps")
        value = value.astype("datetime64[us]").item()
    elif _is_null(value):
        raise ValueError("missing timestamps")
    if isinstance(value, str):
        if not value:
            raise ValueError("missing timestamps")
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"invalid timestamp: {value!r}") from exc
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day)
    else:
        raise TypeError(f"invalid timestamp: {value!r}")
    if dt.tzinfo is not None and dt.utcoffset() is not None:
        return dt.astimezone(_SHANGHAI).replace(tzinfo=None)
    return dt


def _as_float(value: Any) -> float:
    if _is_null(value):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"expected numeric value, got {value!r}") from exc


def _tie_bounds(values: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    order = np.argsort(values, kind="stable")
    rmin = np.empty(len(values), dtype=np.int64)
    rmax = np.empty(len(values), dtype=np.int64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        rmin[order[start:end]] = start + 1
        rmax[order[start:end]] = end
        start = end
    return rmin, rmax


def _period_record(
    period: Any,
    score: NDArray[np.float64],
    actual: NDArray[np.float64],
    signed: NDArray[np.float64],
) -> dict[str, Any]:
    n = len(score)
    ic = float("nan")
    spread = float("nan")
    if n >= 2:
        ra, rb = _ranks(score), _ranks(actual)
        ca, cb = ra - ra.mean(), rb - rb.mean()
        denom = float(np.sqrt(np.sum(ca * ca) * np.sum(cb * cb)))
        if denom > 0.0 and math.isfinite(denom):
            ic = float(np.sum(ca * cb)) / denom
    rmin, rmax = _tie_bounds(score)
    midpoint = (n + 1) / 2
    low = actual[rmax < midpoint]
    high = actual[rmin > midpoint]
    if len(low) and len(high):
        spread = float(high.mean() - low.mean()) * 10000.0
    return {
        "period": period,
        "events": n,
        "directional_bps": float(signed.mean()) * 10000.0,
        "rank_ic": ic,
        "spread_bps": spread,
    }


def _extract_samples(samples: Any) -> tuple[list[dict[str, Any]], list[str] | None]:
    if hasattr(samples, "columns") and hasattr(samples, "to_dict"):
        cols = list(samples.columns)
        if len(cols) != len(set(cols)):
            raise ValueError("expected unique field names")
        return [dict(r) for r in samples.to_dict("records")], cols
    if isinstance(samples, Mapping):
        cols = list(samples.keys())
        arrays = [list(samples[k]) for k in cols]
        lengths = {len(a) for a in arrays}
        if len(lengths) > 1:
            raise ValueError("expected aligned sample columns")
        n = len(arrays[0]) if arrays else 0
        return [{c: arrays[j][i] for j, c in enumerate(cols)} for i in range(n)], cols
    rows = [dict(r) for r in samples]
    if not rows:
        return [], None
    cols = list(rows[0].keys())
    for row in rows:
        if set(row) != set(cols):
            raise ValueError("expected consistent sample record fields")
    return rows, cols


def evaluate_factor(samples: Any, *, mode: str) -> FactorEvaluation:
    """Evaluate one of cross_sectional, time_series or event_strength modes."""
    if mode not in _MODES:
        raise ValueError("unknown factor mode")
    cross = mode == "cross_sectional"
    event = mode == "event_strength"
    required = {"timestamp", "score", "forward_return"}
    if cross:
        required.add("symbol")
    if event:
        required.add("direction")

    rows, columns = _extract_samples(samples)
    if columns is not None and not required.issubset(columns):
        raise ValueError(f"expected columns {sorted(required)}")
    if rows and any(not required.issubset(row) for row in rows):
        raise ValueError(f"expected columns {sorted(required)}")

    timestamps = [_local_timestamp(r["timestamp"]) for r in rows]
    symbols_present = (
        columns is not None and "symbol" in columns or any("symbol" in r for r in rows)
    )
    symbols: list[Any] = [r.get("symbol") for r in rows] if symbols_present else []
    if symbols_present and (
        any(_is_null(s) for s in symbols) or (not cross and len(set(symbols)) > 1)
    ):
        raise ValueError("expected known symbols and one symbol per series")

    keys = list(zip(timestamps, symbols, strict=True)) if cross else list(timestamps)
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate observation")

    raw_score = np.asarray([_as_float(r["score"]) for r in rows], dtype=float)
    raw_actual = np.asarray([_as_float(r["forward_return"]) for r in rows], dtype=float)
    if event:
        directions = [r["direction"] for r in rows]
        if not all((not isinstance(d, bool) or d in (1, -1)) and d in (-1, 1) for d in directions):
            raise ValueError("expected direction +1 or -1")
        score = np.abs(raw_score)
        actual = raw_actual * np.asarray([float(d) for d in directions], dtype=float)
        signed = actual
    else:
        score = raw_score
        actual = raw_actual
        signed = np.sign(score) * actual

    finite = np.isfinite(score) & np.isfinite(actual)
    non_finite_dropped = int(np.sum(~finite))

    period_values: list[Any] = timestamps if cross else [t.strftime("%Y-%m") for t in timestamps]
    grouped: dict[Any, list[int]] = {}
    for idx, is_fin in enumerate(finite):
        if is_fin:
            grouped.setdefault(period_values[idx], []).append(idx)

    periods = [
        _period_record(
            period,
            score[idxs],
            actual[idxs],
            signed[idxs],
        )
        for period, idxs in sorted(grouped.items(), key=lambda item: item[0])
    ]
    ics = np.asarray([p["rank_ic"] for p in periods if math.isfinite(p["rank_ic"])], dtype=float)
    spreads = np.asarray(
        [p["spread_bps"] for p in periods if math.isfinite(p["spread_bps"])], dtype=float
    )
    all_signed = signed[finite]
    summary = {
        "events": int(np.sum(finite)),
        "valid_periods": len(ics),
        "rank_ic": float(ics.mean()) if len(ics) else float("nan"),
        "icir": icir(ics),
        "spread_bps": float(spreads.mean()) if len(spreads) else float("nan"),
        "directional_bps": (
            float(all_signed.mean()) * 10000.0 if len(all_signed) else float("nan")
        ),
    }
    return FactorEvaluation(summary=summary, periods=periods, non_finite_dropped=non_finite_dropped)
