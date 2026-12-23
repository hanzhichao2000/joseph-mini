"""Pure numpy/stdlib paired signal evaluation over records or CSV paths."""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from joseph_mini.experimental.stats import _ranks

SERIES_COLUMNS = ["symbol", "horizon"]
SIGNAL_COLUMNS = [
    "date",
    "available_at",
    "symbol",
    "score",
    "horizon",
    "model_id",
    "fold",
]
LABEL_BASE_COLUMNS = ["date", "entry", "exit", "actual"]
PROVENANCE_COLUMNS = ["return_definition", "label_version"]
COVERAGE_COLUMNS = [
    "symbol",
    "horizon",
    "model_id",
    "n_signals",
    "n_labels",
    "n_paired",
    "missing_label",
    "missing_signal",
    "unpaired",
    "excluded_months",
]
EXCLUSION_COLUMNS = ["symbol", "horizon", "date", "model_id", "reason"]
METRIC_COLUMNS = [
    "symbol",
    "horizon",
    "model_id",
    "n",
    "known_times",
    "diagnostic",
    "mae",
    "hits",
    "hit_rate",
    "valid_months",
    "rank_ic",
    "monthly_ic",
    "icir",
    "low_return",
    "high_return",
    "factor_return",
]
GROUP_COLUMNS = ["symbol", "horizon", "model_id", "group", "n", "mean_return"]
TABLE_COLUMNS = {
    "metrics": METRIC_COLUMNS,
    "groups": GROUP_COLUMNS,
    "signals": SIGNAL_COLUMNS,
    "labels": LABEL_BASE_COLUMNS + ["symbol", "horizon"],
    "coverage": COVERAGE_COLUMNS,
    "exclusions": EXCLUSION_COLUMNS,
    "trades": [],
    "equity": [],
    "summary": [],
    "annual": [],
}

_TIME_RE = re.compile(r".+[T ][0-9]{2}:[0-9]{2}.*(?:Z|[+-][0-9]{2}:?[0-9]{2})")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_HORIZON_RE = re.compile(r"[1-9][0-9]*")


def icir(monthly: Mapping[str, float] | Iterable[float]) -> float:
    """Unannualized mean divided by sample std (ddof=1), with 1e-12 noise floor."""
    raw = monthly.values() if isinstance(monthly, Mapping) else monthly
    values = np.asarray(
        [float(v) for v in raw if v is not None and math.isfinite(float(v))], dtype=float
    )
    if len(values) < 2:
        return float("nan")
    vol = float(np.std(values, ddof=1))
    return float(np.mean(values)) / vol if vol > 1e-12 else float("nan")


def _rank_ic(score: Sequence[float], actual: Sequence[float]) -> float:
    a = np.asarray(score, dtype=float)
    b = np.asarray(actual, dtype=float)
    if len(a) < 2:
        return float("nan")
    ra, rb = _ranks(a), _ranks(b)
    ca, cb = ra - ra.mean(), rb - rb.mean()
    denom = float(np.sqrt(np.sum(ca * ca) * np.sum(cb * cb)))
    if denom <= 0.0 or not math.isfinite(denom):
        return float("nan")
    return float(np.sum(ca * cb)) / denom


def _min_max_ranks(values: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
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


def _halves(
    scores: Sequence[float], actuals: Sequence[float]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    arr_s = np.asarray(scores, dtype=float)
    arr_a = np.asarray(actuals, dtype=float)
    if len(arr_s) == 0:
        empty = np.asarray([], dtype=float)
        return empty, empty
    rmin, rmax = _min_max_ranks(arr_s)
    midpoint = (len(arr_s) + 1) / 2
    return arr_a[rmax < midpoint], arr_a[rmin > midpoint]


def _is_null(value: Any) -> bool:
    if value is None or type(value).__name__ == "NaTType":
        return True
    return isinstance(value, (float, np.floating)) and math.isnan(float(value))


def _parse_day(value: Any, field: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        if not _DATE_RE.fullmatch(value):
            raise ValueError(f"expected YYYY-MM-DD for {field}: {value!r}")
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"invalid calendar date for {field}: {value!r}") from exc
    raise ValueError(f"expected YYYY-MM-DD for {field}: {value!r}")


def _parse_horizon(value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError(f"expected positive integer horizon: {value!r}")
    if isinstance(value, int):
        if value > 0:
            return value
        raise ValueError(f"expected positive integer horizon: {value!r}")
    if isinstance(value, str) and _HORIZON_RE.fullmatch(value):
        return int(value)
    raise ValueError(f"expected positive integer horizon: {value!r}")


def _parse_float(value: Any, field: str) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("nan")
    if isinstance(value, bool) or not isinstance(value, (int, float, str, np.floating, np.integer)):
        raise TypeError(f"expected numeric {field}: {value!r}")
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"expected numeric {field}: {value!r}") from exc


def _check_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or not value.isprintable():
        raise ValueError(f"expected nonempty printable {field} without surrounding whitespace")
    return value


def _parse_available(value: Any) -> datetime | None:
    if value is None or value == "" or _is_null(value):
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str) and _TIME_RE.fullmatch(value):
        try:
            dt = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"invalid available_at timestamp: {value!r}") from exc
    else:
        raise ValueError("available_at requires ISO timestamps with a timezone or blank")
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("available_at requires ISO timestamps with a timezone or blank")
    return dt.astimezone(UTC)


def _rows_from(data: Any, kind: str) -> tuple[list[dict[str, Any]], list[str]]:
    if isinstance(data, (str, Path)):
        try:
            with Path(data).open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream, strict=True)
                header = next(reader, [])
                raw = list(reader)
        except (OSError, csv.Error) as exc:
            raise ValueError(f"malformed CSV: {exc}") from exc
        if (
            not header
            or not raw
            or len(header) != len(set(header))
            or any(len(r) != len(header) for r in raw)
        ):
            raise ValueError("expected nonempty CSV with distinct columns and consistent row width")
        return [dict(zip(header, row, strict=True)) for row in raw], header
    if hasattr(data, "columns") and hasattr(data, "to_dict"):
        columns = list(data.columns)
        if len(columns) != len(set(columns)):
            raise ValueError(f"expected distinct {kind} columns")
        return [dict(r) for r in data.to_dict("records")], columns
    rows = [dict(r) for r in data]
    columns = list(rows[0].keys()) if rows else []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    if rows and any(set(row) != set(columns) for row in rows):
        raise ValueError(f"inconsistent {kind} record fields")
    return rows, columns


def _normalize_signals(data: Any) -> list[dict[str, Any]]:
    rows, columns = _rows_from(data, "signals")
    if not rows or set(columns) != set(SIGNAL_COLUMNS):
        raise ValueError(f"expected columns {SIGNAL_COLUMNS}")
    normalized = []
    seen: set[tuple[str, int, date, str]] = set()
    for row in rows:
        symbol = _check_text(row["symbol"], "symbol")
        model_id = _check_text(row["model_id"], "model_id")
        _check_text(row["fold"], "fold")
        horizon = _parse_horizon(row["horizon"])
        day = _parse_day(row["date"], "date")
        available = _parse_available(row["available_at"])
        score = _parse_float(row["score"], "score")
        key = (symbol, horizon, day, model_id)
        if key in seen:
            raise ValueError(f"duplicate score keys: {key!r}")
        seen.add(key)
        normalized.append(
            {
                "date": day,
                "available_at": available,
                "symbol": symbol,
                "score": score,
                "horizon": horizon,
                "model_id": model_id,
                "fold": row["fold"],
            }
        )
    normalized.sort(key=lambda r: (r["symbol"], r["horizon"], r["date"], r["model_id"]))
    return normalized


def _normalize_labels(data: Any, signal_pairs: set[tuple[str, int]]) -> list[dict[str, Any]]:
    rows, columns = _rows_from(data, "labels")
    if not rows:
        raise ValueError("expected nonempty labels")
    base = set(LABEL_BASE_COLUMNS)
    prov = ("return_definition" in columns) or ("label_version" in columns)
    if prov and not all(p in columns for p in PROVENANCE_COLUMNS):
        raise ValueError("return_definition and label_version must appear together")
    full_cols = base | set(SERIES_COLUMNS) | (set(PROVENANCE_COLUMNS) if prov else set())
    bare_cols = base | (set(PROVENANCE_COLUMNS) if prov else set())
    if set(columns) == bare_cols and len(signal_pairs) == 1:
        symbol, horizon = next(iter(signal_pairs))
        rows = [dict(r, symbol=symbol, horizon=horizon) for r in rows]
        columns = list(full_cols)
    if set(columns) != full_cols:
        raise ValueError(f"expected columns {sorted(full_cols)}")
    has_prov = all(p in columns for p in PROVENANCE_COLUMNS)
    normalized = []
    seen: set[tuple[str, int, date]] = set()
    for row in rows:
        symbol = _check_text(row["symbol"], "symbol")
        horizon = _parse_horizon(row["horizon"])
        day = _parse_day(row["date"], "date")
        entry = _parse_day(row["entry"], "entry")
        exit_ = _parse_day(row["exit"], "exit")
        if not (day < entry < exit_):
            raise ValueError(f"expected date < entry < exit for {symbol} horizon {horizon}")
        actual = _parse_float(row["actual"], "actual")
        key = (symbol, horizon, day)
        if key in seen:
            raise ValueError(f"duplicate actual keys: {key!r}")
        seen.add(key)
        item: dict[str, Any] = {
            "date": day,
            "entry": entry,
            "exit": exit_,
            "actual": actual,
            "symbol": symbol,
            "horizon": horizon,
        }
        if has_prov:
            item["return_definition"] = _check_text(row["return_definition"], "return_definition")
            item["label_version"] = _check_text(row["label_version"], "label_version")
        normalized.append(item)
    normalized.sort(key=lambda r: (r["symbol"], r["horizon"], r["date"]))
    series: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in normalized:
        series.setdefault((row["symbol"], row["horizon"]), []).append(row)
    for (symbol, horizon), rows_in_series in series.items():
        if (
            has_prov
            and len({(r["return_definition"], r["label_version"]) for r in rows_in_series}) > 1
        ):
            raise ValueError(
                f"inconsistent return_definition or label_version in {symbol} {horizon}"
            )
        for prev, cur in pairwise(rows_in_series):
            if cur["entry"] <= prev["entry"] or cur["exit"] <= prev["exit"]:
                raise ValueError(f"out-of-order label entry or exit in {symbol} {horizon}")
    return normalized


def _grouping_pair(
    scores: Sequence[float],
    actuals: Sequence[float],
    months: Sequence[str],
    valid_set: set[str],
    grouping: str,
) -> tuple[float, float, int, int]:
    if grouping == "equal_month":
        by_month: dict[str, list[int]] = {}
        for idx, month in enumerate(months):
            if month in valid_set:
                by_month.setdefault(month, []).append(idx)
        low_means: list[float] = []
        high_means: list[float] = []
        n_low = 0
        n_high = 0
        for month in sorted(by_month):
            idxs = by_month[month]
            low, high = _halves([scores[i] for i in idxs], [actuals[i] for i in idxs])
            if len(low) and len(high):
                low_means.append(float(low.mean()))
                high_means.append(float(high.mean()))
                n_low += len(low)
                n_high += len(high)
        low_return = float(np.mean(low_means)) if low_means else float("nan")
        high_return = float(np.mean(high_means)) if high_means else float("nan")
        return low_return, high_return, n_low, n_high
    low, high = _halves(scores, actuals)
    low_return = float(low.mean()) if len(low) else float("nan")
    high_return = float(high.mean()) if len(high) else float("nan")
    return low_return, high_return, len(low), len(high)


def evaluate_signals(
    signals: Any,
    labels: Any,
    *,
    grouping: str = "equal_month",
) -> dict[str, list[dict[str, Any]]]:
    """Evaluate paired signals/labels supplied as records, tables, or CSV paths.

    Returns plain record lists for metrics, groups, signals, labels, coverage and
    exclusions plus empty trades, equity, summary and annual tables. Dates in the
    record tables are datetime.date objects and available_at values are UTC
    datetimes (or None); callers adapt these to DataFrames without core pandas use.
    """
    if grouping not in ("equal_month", "pooled"):
        raise ValueError(f"unknown grouping option: {grouping!r}")
    sig_rows = _normalize_signals(signals)
    signal_pairs = {(r["symbol"], r["horizon"]) for r in sig_rows}
    lab_rows = _normalize_labels(labels, signal_pairs)

    labels_by_series: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in lab_rows:
        labels_by_series.setdefault((row["symbol"], row["horizon"]), []).append(row)
    signals_by_series: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in sig_rows:
        signals_by_series.setdefault((row["symbol"], row["horizon"]), []).append(row)

    metrics: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []

    for pair in sorted(set(labels_by_series) | set(signals_by_series)):
        symbol, horizon = pair
        target_rows = labels_by_series.get(pair, [])
        target_dates = [r["date"] for r in target_rows]
        finite_target_dates = {r["date"] for r in target_rows if math.isfinite(r["actual"])}
        target_map = {r["date"]: r for r in target_rows}
        series_signals = signals_by_series.get(pair, [])
        models = sorted({r["model_id"] for r in series_signals})
        model_rows: dict[str, list[dict[str, Any]]] = {
            m: [r for r in series_signals if r["model_id"] == m] for m in models
        }
        model_dates: dict[str, set[date]] = {}
        model_avail: dict[str, dict[date, datetime | None]] = {}
        for model in models:
            finite_rows = [r for r in model_rows[model] if math.isfinite(r["score"])]
            model_dates[model] = {r["date"] for r in finite_rows}
            model_avail[model] = {r["date"]: r["available_at"] for r in finite_rows}

        common_set = set(finite_target_dates)
        for model in models:
            common_set &= model_dates[model]
        common = sorted(common_set)

        samples: dict[str, list[date]] = {}
        score_maps: dict[str, dict[date, float]] = {}
        model_cov_rows: dict[str, dict[str, Any]] = {}
        deferred_nonfinite: list[dict[str, Any]] = []
        for model in models:
            dates = model_dates[model]
            score_map = {
                r["date"]: r["score"] for r in model_rows[model] if math.isfinite(r["score"])
            }
            score_maps[model] = score_map
            nonfinite_dates = {
                r["date"] for r in model_rows[model] if not math.isfinite(r["score"])
            } | {
                r["date"]
                for r in model_rows[model]
                if r["date"] in target_map and not math.isfinite(target_map[r["date"]]["actual"])
            }
            missing = sorted(dates - set(target_dates) - nonfinite_dates)
            absent = sorted(set(target_dates) - dates - nonfinite_dates)
            unpaired = sorted((dates & set(target_dates) - set(common)) - nonfinite_dates)
            key = {"symbol": symbol, "horizon": horizon, "model_id": model}
            for reason, gaps in (
                ("missing_label", missing),
                ("missing_signal", absent),
                ("unpaired", unpaired),
            ):
                exclusions.extend(dict(key, date=day, reason=reason) for day in gaps)
            cov = dict(
                key,
                n_signals=len(model_rows[model]),
                n_labels=len(target_rows),
                n_paired=len(common),
                missing_label=len(missing),
                missing_signal=len(absent),
                unpaired=len(unpaired),
                excluded_months=0,
            )
            coverage.append(cov)
            model_cov_rows[model] = cov
            if common:
                samples[model] = common
            deferred_nonfinite.extend(
                dict(key, date=day, reason="non_finite_pair") for day in sorted(nonfinite_dates)
            )
        exclusions.extend(deferred_nonfinite)

        by_month: dict[str, list[date]] = {}
        for day in next(iter(samples.values()), []):
            by_month.setdefault(day.strftime("%Y-%m"), []).append(day)
        raw_ic: dict[str, dict[str, float]] = {}
        for model in samples:
            model_ic: dict[str, float] = {}
            for month, mdays in sorted(by_month.items()):
                sc = [score_maps[model][d] for d in mdays]
                ac = [target_map[d]["actual"] for d in mdays]
                model_ic[month] = _rank_ic(sc, ac)
            raw_ic[model] = model_ic

        valid_months = [
            month
            for month in sorted(by_month)
            if all(not math.isnan(raw_ic[model][month]) for model in samples)
        ]
        valid_set = set(valid_months)
        multi_model = len(samples) > 1
        monthly_by_model: dict[str, dict[str, float]] = {}
        for model in samples:
            model_ic = {month: raw_ic[model][month] for month in valid_months}
            monthly_by_model[model] = model_ic
            model_cov_rows[model]["excluded_months"] = len(by_month) - len(model_ic)
            for month, mdays in sorted(by_month.items()):
                if month in valid_set:
                    continue
                sc = [score_maps[model][d] for d in mdays]
                ac = [target_map[d]["actual"] for d in mdays]
                if len(mdays) < 2:
                    reason = "insufficient_samples"
                elif len(set(ac)) < 2:
                    reason = "constant_label"
                elif not multi_model and len(set(sc)) < 2:
                    reason = "constant_score"
                else:
                    reason = "peer_constant_score"
                exclusions.append(
                    {
                        "symbol": symbol,
                        "horizon": horizon,
                        "date": mdays[0],
                        "model_id": model,
                        "reason": reason,
                    }
                )

        for model, common_days in samples.items():
            scores = [score_maps[model][d] for d in common_days]
            actuals = [target_map[d]["actual"] for d in common_days]
            months = [d.strftime("%Y-%m") for d in common_days]
            monthly_ic = monthly_by_model[model]
            low_return, high_return, n_low, n_high = _grouping_pair(
                scores, actuals, months, set(monthly_ic), grouping
            )
            known_times = sum(1 for d in common_days if model_avail[model].get(d) is not None)
            hits = sum(1 for s, a in zip(scores, actuals, strict=True) if (s > 0) == (a > 0))
            key = {"symbol": symbol, "horizon": horizon, "model_id": model}
            metrics.append(
                dict(
                    key,
                    n=len(actuals),
                    known_times=known_times,
                    diagnostic=True,
                    mae=float(np.mean(np.abs(np.asarray(scores) - np.asarray(actuals)))),
                    hits=hits,
                    hit_rate=hits / len(actuals),
                    valid_months=len(monthly_ic),
                    rank_ic=(
                        float(np.mean(list(monthly_ic.values()))) if monthly_ic else float("nan")
                    ),
                    monthly_ic=monthly_ic,
                    icir=icir(monthly_ic),
                    low_return=low_return,
                    high_return=high_return,
                    factor_return=high_return - low_return,
                )
            )
            groups.append(dict(key, group="low", n=n_low, mean_return=low_return))
            groups.append(dict(key, group="high", n=n_high, mean_return=high_return))

    for (symbol, horizon), target_rows in sorted(labels_by_series.items()):
        if (symbol, horizon) not in signals_by_series:
            exclusions.extend(
                {
                    "symbol": symbol,
                    "horizon": horizon,
                    "model_id": "",
                    "date": r["date"],
                    "reason": "no_signal_series",
                }
                for r in target_rows
            )

    if not metrics:
        raise ValueError("no matching labels on common model dates; check date, symbol and horizon")
    return {
        "metrics": metrics,
        "groups": groups,
        "signals": sig_rows,
        "labels": lab_rows,
        "coverage": coverage,
        "exclusions": exclusions,
        "trades": [],
        "equity": [],
        "summary": [],
        "annual": [],
    }


run = evaluate_signals
