"""Diagnostic replay of a frozen capture with reconstructed fixed-notional targets.

This is not an acceptance or provenance check. Run from the repository root with
its development environment. Inputs are supplied as arguments rather than embedded
local paths. The capture must remain unchanged during the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Iterable, Iterator
from datetime import date
from io import BytesIO
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.fixtures.frozen_capture import read_capture
from tests.fixtures.frozen_replay import replay_capture_days


def project_quantities(
    rows: Iterable[tuple[str, str, float, float, float]], basis: float
) -> Iterator[float]:
    """Reproduce fixed-notional projection; unchanged weights retain quantity."""
    state: dict[str, tuple[str, float, float]] = {}
    for product, symbol, weight, close, multiplier in rows:
        if not all(math.isfinite(x) for x in (weight, close, multiplier, basis)):
            raise ValueError("non-finite projection input")
        if close <= 0 or multiplier <= 0 or basis <= 0:
            raise ValueError("invalid projection economics")
        previous = state.get(product)
        if previous is None or previous[:2] != (symbol, weight):
            state[product] = (symbol, weight, basis * weight / (close * multiplier))
        yield state[product][2]


def reconstruct(capture: object, basis: float) -> tuple[dict, pd.DataFrame]:
    decisions = pd.read_parquet(BytesIO(capture.decisions))
    physical = pd.read_parquet(BytesIO(capture.physical))
    physical["timestamp"] = (
        physical["timestamp"].dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    )
    physical = physical.set_index(["timestamp", "symbol"])
    if not physical.index.is_unique:
        raise ValueError("duplicate physical bar coordinate")
    mapping = json.loads(capture.mapping)
    metadata = json.loads(capture.metadata)
    rows = []
    keys = []
    for timestamp, weights in decisions.iterrows():
        day = timestamp.date().isoformat()
        if not "2025-01-02" <= day <= "2025-02-06":
            continue
        for product, weight in weights.items():
            symbol = mapping[day][product]
            entries = [entry for entry in metadata[f"{day}:{product}"] if entry["symbol"] == symbol]
            if len(entries) != 1:
                raise ValueError(f"ambiguous metadata: {day} {symbol}")
            close = float(physical.loc[(timestamp, symbol), "close"])
            rows.append((product, symbol, float(weight), close, float(entries[0]["multiplier"])))
            keys.append((timestamp.to_pydatetime(), product))
    values = list(project_quantities(rows, basis))
    return dict(zip(keys, values, strict=True)), decisions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="absolute frozen capture demand directory")
    parser.add_argument("reference", type=Path, help="baseline output/default directory")
    parser.add_argument("--output", type=Path, default=Path("/tmp/cp3-20d"))
    args = parser.parse_args()
    hashes = {
        "trades.csv": "7797e67e697e4abf85a2d1e49a65593de326a70561a19eb950feb693211404c5",
        "equity_curve.csv": "5cdc5a3eea33abaacb86f95ca61b7bb02082bf524595117c1da2cf31aef1dd18",
        "per-fill.csv": "484452564e7cd3a047a473e45fbca266cfdbbfdcf9c5c555726dddda0c110120",
    }
    for name, expected in hashes.items():
        if hashlib.sha256((args.reference / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"baseline hash mismatch: {name}")
    capture = read_capture(args.capture)
    if capture is None:
        raise ValueError("capture is empty")
    targets, decisions = reconstruct(capture, 10_000_000.0)
    days = sorted(
        {x.date() for x in decisions.index if date(2025, 1, 2) <= x.date() <= date(2025, 2, 6)}
    )
    if len(days) != 20:
        raise ValueError(f"expected 20 trading days, found {len(days)}")
    results = replay_capture_days(
        capture, days=days, notional_basis=10_000_000.0, projected_targets=targets
    )
    args.output.mkdir(parents=True, exist_ok=True)
    fills = []
    seen_entries = set()
    for result in results:
        fees = {}
        for entry in result.entries:
            if entry.entry_id in seen_entries:
                continue
            seen_entries.add(entry.entry_id)
            if entry.entry_type == "COMMISSION" and entry.source_id is not None:
                fees[entry.source_id] = -entry.amount
        for fill in result.fills:
            row = fill.model_dump(mode="json")
            if fill.fill_id not in fees:
                raise ValueError(f"missing commission for fill {fill.fill_id}")
            row["fee"] = fees[fill.fill_id]
            fills.append(row)
    mini = pd.DataFrame(fills)
    mini["timestamp"] = pd.to_datetime(mini["timestamp"])
    baseline = pd.read_csv(args.reference / "per-fill.csv")
    baseline["timestamp"] = (
        pd.to_datetime(baseline["timestamp"], utc=True)
        .dt.tz_convert("Asia/Shanghai")
        .dt.tz_localize(None)
    )
    keys = ["timestamp", "symbol"]
    for frame in (mini, baseline):
        frame["ordinal"] = frame.groupby(keys).cumcount()
    comparison = baseline.merge(
        mini, on=[*keys, "ordinal"], how="outer", suffixes=("_core", "_mini"), indicator=True
    )
    for column in ("fill_price", "fill_quantity", "fee"):
        comparison[f"{column}_delta"] = comparison[f"{column}_mini"] - comparison[f"{column}_core"]
    comparison.to_csv(args.output / "per-fill.csv", index=False, float_format="%.15g")
    snapshots = []
    for line in (args.reference / "traces" / "traces.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("trace_type") != "equity_snapshot":
            continue
        row["mini_cash"] = row["mini_margin"] = row["mini_unrealized_pnl"] = row["mini_equity"] = (
            None
        )
        if row["snapshot_kind"] == "day_end":
            result = results[days.index(date.fromisoformat(row["trading_date"]))]
            row["mini_cash"] = result.capital
            row["mini_margin"] = result.account_margin
            row["mini_unrealized_pnl"] = 0.0
            row["mini_equity"] = result.capital
        snapshots.append(row)
    snapshot_frame = pd.DataFrame(snapshots)
    for mini_col, core_col in (
        ("mini_cash", "capital"),
        ("mini_margin", "margin_occupied"),
        ("mini_unrealized_pnl", "unrealized_pnl"),
        ("mini_equity", "equity"),
    ):
        snapshot_frame[f"{mini_col}_delta"] = snapshot_frame[mini_col] - snapshot_frame[core_col]
    snapshot_frame.to_csv(args.output / "per-snapshot.csv", index=False, float_format="%.15g")
    final = results[-1]
    counts = comparison["_merge"].value_counts().to_dict()
    core_only = comparison[comparison["_merge"] == "left_only"].sort_values(["symbol", "timestamp"])
    mini_only = comparison[comparison["_merge"] == "right_only"].sort_values(
        ["symbol", "timestamp"]
    )
    pairs = []
    gross_total = fee_total = 0.0
    if len(core_only) != len(mini_only):
        raise ValueError("unmatched fill counts differ")
    for (_, core), (_, other) in zip(core_only.iterrows(), mini_only.iterrows(), strict=True):
        if (
            core["symbol"] != other["symbol"]
            or core["side_core"] != "SELL"
            or other["side_mini"] != "SELL"
            or core["offset_core"] != "CLOSE"
            or other["offset_mini"] != "CLOSE"
            or not math.isclose(
                core["fill_quantity_core"], other["fill_quantity_mini"], abs_tol=1e-10
            )
        ):
            raise ValueError("unmatched fills cannot be paired as equal-quantity closes")
        product = core["symbol"].split(".")[1][:2]
        multiplier = {"IF": 300, "IC": 200, "IM": 200}[product]
        gross = (
            (other["fill_price_mini"] - core["fill_price_core"])
            * core["fill_quantity_core"]
            * multiplier
        )
        fee = other["fee_mini"] - core["fee_core"]
        gross_total += gross
        fee_total += fee
        pairs.append(
            f"| {core['symbol']} | {other['timestamp']} | {core['timestamp']} | {core['fill_quantity_core']:.12f} | {other['fill_price_mini']:.2f} | {core['fill_price_core']:.2f} | {other['fee_mini']:.6f} | {core['fee_core']:.6f} | {gross - fee:.6f} |"
        )
    day_end = snapshot_frame[snapshot_frame["snapshot_kind"] == "day_end"]
    if len(day_end) != len(days) or any(
        position.unrealized_pnl != 0 for result in results for position in result.positions
    ):
        raise ValueError("invalid day-end snapshots or nonzero settled unrealized P&L")
    baseline_final = float(day_end.iloc[-1]["capital"])
    gap = final.capital - baseline_final
    paired = comparison[comparison["_merge"] == "both"]
    maxima = {
        col: paired[f"{col}_delta"].abs().max() for col in ("fill_price", "fill_quantity", "fee")
    }
    (args.output / "summary.md").write_text(
        f"# Diagnostic only: frozen 20-day replay\n\n"
        f"Fills: core {len(baseline)}, mini {len(fills)}; exact timestamp/symbol matches {counts}. "
        f"Paired maximum absolute price, quantity, fee differences: {maxima}. "
        f"Final capital: core {baseline_final:.12f}, mini {final.capital:.12f}, gap {gap:.12f}; "
        f"mini final positions {len(final.positions)}.\n\n"
        f"Nine equal-quantity SELL CLOSE pairs differ in execution time and price (pairing by symbol and chronological order). "
        f"Gross price effect {gross_total:.12f}, extra mini fees {fee_total:.12f}, net {gross_total - fee_total:.12f}; "
        f"residual versus capital gap {gap - (gross_total - fee_total):.12f}. "
        "This arithmetic explains the final gap under these pairings, not the underlying cause of the timing difference.\n\n"
        "| Symbol | Mini time | Core time | Quantity | Mini price | Core price | Mini fee | Core fee | Net effect |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|\n" + "\n".join(pairs) + "\n\n"
        f"Snapshots: {len(day_end)} day-end comparisons; maximum absolute cash, margin, unrealized P&L, equity differences: "
        f"{day_end[['mini_cash_delta', 'mini_margin_delta', 'mini_unrealized_pnl_delta', 'mini_equity_delta']].abs().max().to_dict()}. "
        f"The {len(snapshots) - len(day_end)} other baseline snapshots have no mini counterpart; intraday parity is deferred. "
        "Mini day-end unrealized P&L is zero after settlement and is checked against positions.\n\n"
        "Three baseline CSV hashes are checked; the trace has no independently verified hash. Capture receipt hashes do not establish external provenance. "
        "Targets are reconstructed from captured weights, physical close and multiplier; input signal equality and reference-price equivalence are not independently established. "
        "Fill pairing uses timestamp/symbol/occurrence; inspect per-fill.csv and per-snapshot.csv for full detail.\n"
    )


if __name__ == "__main__":
    main()
