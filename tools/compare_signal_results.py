"""Item-by-item parity comparator for signal-evaluation result tables."""

from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_RTOL = 1e-12
DEFAULT_ATOL = 1e-15
KEY_COLUMNS = ("model_id", "symbol", "horizon", "group", "date")
PROJECTED_TABLES = ("metrics", "coverage")


def _is_float_like(value: Any) -> bool:
    return isinstance(value, float) and not isinstance(value, bool)


def _same_value(left: Any, right: Any, *, rtol: float, atol: float) -> bool:
    if pd.isna(left) or pd.isna(right):
        try:
            return bool(pd.isna(left) and pd.isna(right))
        except (TypeError, ValueError):
            return False
    if isinstance(left, bool) or isinstance(right, bool):
        return bool(left == right and isinstance(right, type(left)))
    if _is_float_like(left) or _is_float_like(right):
        try:
            lval, rval = float(left), float(right)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(lval) or not math.isfinite(rval):
            return lval == rval
        return math.isclose(lval, rval, rel_tol=rtol, abs_tol=atol)
    if isinstance(left, (int,)) and isinstance(right, (int,)):
        return int(left) == int(right)
    return bool(left == right)


def _monthly_map(value: Any) -> dict[str, Any]:
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, Mapping):
        raise TypeError(f"monthly_ic must be a JSON object or mapping, got {type(parsed)!r}")
    return dict(parsed)


def _compare_monthly(
    table: str,
    row: int,
    left: Any,
    right: Any,
    mismatches: list[str],
    *,
    rtol: float,
    atol: float,
) -> None:
    try:
        lmap, rmap = _monthly_map(left), _monthly_map(right)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        mismatches.append(f"{table}[{row}].monthly_ic: unparseable ({exc})")
        return
    if set(lmap) != set(rmap):
        mismatches.append(
            f"{table}[{row}].monthly_ic keys: baseline={sorted(lmap)} candidate={sorted(rmap)}"
        )
        return
    for month in sorted(lmap):
        if not _same_value(lmap[month], rmap[month], rtol=rtol, atol=atol):
            mismatches.append(
                f"{table}[{row}].monthly_ic[{month!r}]: baseline={lmap[month]!r} "
                f"candidate={rmap[month]!r}"
            )


def compare_signal_results(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> list[str]:
    """Return cell-level mismatch descriptions; an empty list means parity."""
    mismatches: list[str] = []
    if set(baseline) != set(candidate):
        mismatches.append(
            f"table keys differ: missing={sorted(set(baseline) - set(candidate))} "
            f"extra={sorted(set(candidate) - set(baseline))}"
        )
    for table in sorted(set(baseline) & set(candidate)):
        bdf, cdf = baseline[table], candidate[table]
        if len(bdf) != len(cdf):
            mismatches.append(f"{table}: row count baseline={len(bdf)} candidate={len(cdf)}")
            continue
        bcols = list(bdf.columns)
        ccols = list(cdf.columns)
        extra = [c for c in ccols if c not in bcols]
        missing = [c for c in bcols if c not in ccols]
        if missing:
            mismatches.append(f"{table}: missing columns {missing}")
        if extra and table not in PROJECTED_TABLES:
            mismatches.append(f"{table}: unexpected extra columns {extra}")
        if extra and table in PROJECTED_TABLES:
            for col in extra:
                for idx, val in enumerate(cdf[col].tolist()):
                    nonzero_bool = isinstance(val, bool) and val
                    nonzero_num = not isinstance(val, bool) and val != 0
                    if pd.isna(val) or nonzero_bool or nonzero_num:
                        mismatches.append(
                            f"{table}[{idx}].{col} new audit column not zero: {val!r}"
                        )
        for col in bcols:
            if col not in ccols:
                continue
            bser, cser = bdf[col].tolist(), cdf[col].tolist()
            for idx, (left, right) in enumerate(zip(bser, cser, strict=True)):
                if col == "monthly_ic":
                    _compare_monthly(table, idx, left, right, mismatches, rtol=rtol, atol=atol)
                elif not _same_value(left, right, rtol=rtol, atol=atol):
                    mismatches.append(
                        f"{table}[{idx}].{col}: baseline={left!r} candidate={right!r}"
                    )
    return mismatches


def _self_test_fixture() -> dict[str, Any]:
    return {
        "metrics": pd.DataFrame(
            [
                {
                    "symbol": "AU",
                    "horizon": 5,
                    "model_id": "model.alpha",
                    "n": 4,
                    "hit_rate": 0.75,
                    "icir": 1.25,
                    "monthly_ic": json.dumps({"2025-01": 0.5, "2025-02": -0.25}),
                }
            ]
        ),
        "groups": pd.DataFrame(
            [
                {
                    "symbol": "AU",
                    "horizon": 5,
                    "model_id": "model.alpha",
                    "group": "low",
                    "mean_return": 0.01,
                }
            ]
        ),
        "coverage": pd.DataFrame(
            [{"symbol": "AU", "horizon": 5, "model_id": "model.alpha", "n_paired": 4}]
        ),
        "exclusions": pd.DataFrame(columns=["symbol", "horizon", "date", "model_id", "reason"]),
        "trades": pd.DataFrame(),
    }


def _load_result(path: Path) -> dict[str, Any]:
    if path.is_dir():
        return {p.stem: pickle.loads(p.read_bytes()) for p in sorted(path.glob("*.pkl"))}
    data = pickle.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise TypeError(f"expected a result mapping in {path}")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "baseline", nargs="?", type=Path, help="baseline result pickle or table dir"
    )
    parser.add_argument(
        "candidate", nargs="?", type=Path, help="candidate result pickle or table dir"
    )
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--self-test", action="store_true", help="run built-in comparator checks")
    parser.add_argument(
        "--perturb",
        action="store_true",
        help="with --self-test, run the comparison on a planted +1e-6 perturbation (exits 1)",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        base = _self_test_fixture()
        cand = copy.deepcopy(base)
        clean = compare_signal_results(base, cand, rtol=args.rtol, atol=args.atol)
        if clean:
            for item in clean:
                print(item)
            print("self-test clean comparison unexpectedly reported mismatches", file=sys.stderr)
            return 2
        with_new_zero = copy.deepcopy(cand)
        with_new_zero["metrics"]["non_finite_count"] = [0]
        if compare_signal_results(base, with_new_zero, rtol=args.rtol, atol=args.atol):
            print("zero-valued new audit column was not accepted", file=sys.stderr)
            return 2
        if args.perturb:
            perturbed = copy.deepcopy(cand)
            perturbed["metrics"].loc[0, "hit_rate"] += 1e-6
            diffs = compare_signal_results(base, perturbed, rtol=args.rtol, atol=args.atol)
            for item in diffs:
                print(item)
            return 1 if diffs else 0
        perturbed = copy.deepcopy(cand)
        perturbed["metrics"].loc[0, "hit_rate"] += 1e-6
        detected = compare_signal_results(base, perturbed, rtol=args.rtol, atol=args.atol)
        if not detected or not any("hit_rate" in line for line in detected):
            print("planted +1e-6 perturbation was not detected at cell level", file=sys.stderr)
            return 2
        print("self-test OK: identical inputs matched; +1e-6 perturbation produced cell diff")
        return 0

    if args.baseline is None or args.candidate is None:
        parser.error("baseline and candidate are required unless --self-test is given")
    diffs = compare_signal_results(
        _load_result(args.baseline),
        _load_result(args.candidate),
        rtol=args.rtol,
        atol=args.atol,
    )
    for item in diffs:
        print(item)
    if not diffs:
        print("parity OK: all compared tables match")
    return 1 if diffs else 0


if __name__ == "__main__":
    raise SystemExit(main())
