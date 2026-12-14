"""Diagnostic replay of a frozen capture with reconstructed fixed-notional targets.

This is not an acceptance or provenance check. Run from the repository root with
its development environment. Inputs are supplied as arguments rather than embedded
local paths. The capture must remain unchanged during the run. Mini's account is
also rebuilt at every baseline snapshot time and compared with the baseline.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from collections.abc import Callable, Iterable, Iterator
from datetime import date, datetime, time
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

from fixtures.frozen_replay import coordinate, replay_capture_days

from joseph_mini.trading.economics import account_collateral_margin
from joseph_mini.trading.position import PositionManager
from joseph_mini.trading.settlement import settle_day
from tests.fixtures.frozen_capture import capture_namespace, read_capture

SNAPSHOT_FIELDS = ("capital", "margin_occupied", "unrealized_pnl", "equity", "position_count")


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


class _Cash:
    """Balance-only ledger stand-in for the diagnostic rebuild."""

    def __init__(self, value: float) -> None:
        self.value = value

    def balance(self) -> float:
        return self.value

    def append(self, *args: object, **kwargs: object) -> None:
        self.value += float(kwargs.get("amount", args[1] if len(args) > 1 else 0.0))


def _settle(
    book: PositionManager,
    cash: _Cash,
    result: Any,
    day: date,
    marks: dict[str, float],
    *,
    multipliers: dict[str, float],
    margin_rate: Callable[[date, str], float],
    settle_price: Callable[[date, str], float],
) -> None:
    """Settle one day with Mini's own code after checking the rebuild against the engine."""
    positions = book.get_all_positions()
    ledger_cash = [
        entry.balance_after for entry in result.entries if entry.entry_type != "SETTLEMENT"
    ][-1]
    if abs(cash.value - ledger_cash) > 1e-6:
        raise ValueError(f"rebuilt cash disagrees with the ledger on {day}")
    cash.value = ledger_cash
    settle_day(
        book,
        cash,
        {p.symbol: settle_price(day, p.symbol) for p in positions},
        multipliers,
        datetime.combine(day, time(15)),
        margin_rates={p.symbol: margin_rate(day, p.symbol) for p in positions},
    )
    for symbol in marks:
        marks[symbol] = 0.0
    rebuilt = sorted(
        (p.symbol, p.direction, p.quantity, p.avg_price, p.margin) for p in book.get_all_positions()
    )
    engine = sorted(
        (p.symbol, p.direction, p.quantity, p.avg_price, p.margin) for p in result.positions
    )
    if len(rebuilt) != len(engine) or any(
        left[:2] != right[:2]
        or not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-9) for a, b in zip(left[2:], right[2:]))
        for left, right in zip(rebuilt, engine)
    ):
        raise ValueError(f"rebuilt positions disagree with the engine on {day}")


def intraday_parity(
    results: tuple[Any, ...],
    days: list[date],
    reference: Path,
    *,
    closes: dict[tuple[datetime, str], float],
    multipliers: dict[str, float],
    margin_rate: Callable[[date, str], float],
    settle_price: Callable[[date, str], float],
    fee_delta: dict[str, float],
) -> tuple[pd.DataFrame, list[str]]:
    """Rebuild Mini's account at each baseline snapshot in the baseline's event order.

    A snapshot that follows a baseline position row is taken after the next baseline
    fill of the same symbol and time; every other snapshot only marks its symbol at
    that bar's close. Fills of one timestamp are applied in the baseline's order, so
    a different Mini order is reported, not hidden.
    """
    events: dict[date, list[dict[str, Any]]] = {}
    for line in (reference / "traces" / "traces.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("trace_type") in {"equity_snapshot", "fill", "position", "settlement"}:
            events.setdefault(date.fromisoformat(row["trading_date"]), []).append(row)
    book = PositionManager()
    cash = _Cash(results[0].entries[0].balance_after)
    marks: dict[str, float] = {}
    rounding = 0.0
    rows: list[dict[str, Any]] = []
    notes: list[str] = []
    for day, result in zip(days, results, strict=True):
        ordered = sorted(events[day], key=lambda row: row["event_sequence"])
        post_fill = {
            (row["event_sequence"] + 1, row["symbol"])
            for row in ordered
            if row["trace_type"] == "position"
        }
        settle_after = min(
            (row["event_sequence"] for row in ordered if row["trace_type"] == "settlement"),
            default=None,
        )
        groups: dict[tuple[datetime, str], list[Any]] = {}
        for fill in result.fills:
            groups.setdefault((fill.timestamp, fill.symbol), []).append(fill)
        paired: dict[int, Any] = {}
        for core in (row for row in ordered if row["trace_type"] == "fill"):
            stamp = datetime.fromisoformat(core["timestamp"]).replace(tzinfo=None)
            group = groups.get((stamp, core["symbol"]), [])
            if not group:
                raise ValueError(f"baseline fill without Mini counterpart: {core['fill_id']}")
            paired[core["event_sequence"]] = group.pop(0)
        if any(groups.values()):
            raise ValueError("Mini fill without baseline counterpart")
        for stamps in {fill.timestamp for fill in result.fills}:
            mine = [(f.symbol, f.offset) for f in result.fills if f.timestamp == stamps]
            theirs = [
                (paired[key].symbol, paired[key].offset)
                for key in sorted(paired)
                if paired[key].timestamp == stamps
            ]
            if len(mine) > 1 and mine != theirs:
                notes.append(f"{stamps:%Y-%m-%d %H:%M} baseline {theirs}, Mini {mine}")
        settled = False

        for snapshot in (row for row in ordered if row["trace_type"] == "equity_snapshot"):
            sequence = snapshot["event_sequence"]
            if not settled and settle_after is not None and sequence > settle_after:
                _settle(
                    book,
                    cash,
                    result,
                    day,
                    marks,
                    multipliers=multipliers,
                    margin_rate=margin_rate,
                    settle_price=settle_price,
                )
                settled = True
            stamp = datetime.fromisoformat(snapshot["timestamp"]).replace(tzinfo=None)
            symbol = snapshot["symbol"]
            if symbol and (sequence, symbol) in post_fill:
                following = [
                    key
                    for key in sorted(paired)
                    if key > sequence
                    and paired[key].symbol == symbol
                    and paired[key].timestamp == stamp
                ]
                if not following:
                    raise ValueError(f"no fill follows the post-fill snapshot {sequence}")
                fill = paired.pop(following[0])
                if fill.fee is None:
                    raise ValueError("fill fee is required")
                realized = book.daily_realized_pnl
                position = book.update(
                    fill, multipliers[fill.symbol], fill.fee, margin_rate(day, symbol)
                )
                cash.value += book.daily_realized_pnl - realized - fill.fee
                rounding += fee_delta.get(fill.fill_id, 0.0)
                marks[symbol] = position.unrealized_pnl if position.quantity > 0 else 0.0
            held = [p for p in book.get_all_positions() if p.symbol == symbol]
            if len(held) > 1:
                raise ValueError(f"hedged position is outside this diagnostic: {symbol}")
            if held:
                price = closes.get((stamp, symbol))
                if price is None:
                    raise ValueError(f"no bar to mark {symbol} at {stamp}")
                marked = copy.copy(held[0])
                marked.update_pnl(price, multipliers[symbol])
                marks[symbol] = marked.unrealized_pnl
            elif symbol:
                marks[symbol] = 0.0
            positions = book.get_all_positions()
            upl = math.fsum(marks.values())
            values = {
                "capital": cash.value,
                "margin_occupied": account_collateral_margin(
                    positions, margin_basis="cffex_index_larger_side"
                ),
                "unrealized_pnl": upl,
                "equity": cash.value + upl,
                "position_count": float(len(positions)),
            }
            row: dict[str, Any] = {
                key: snapshot[key]
                for key in (
                    "event_sequence",
                    "trading_date",
                    "timestamp",
                    "symbol",
                    "snapshot_kind",
                )
            }
            for field, value in values.items():
                row[f"core_{field}"] = snapshot[field]
                row[f"mini_{field}"] = value
                row[f"{field}_delta"] = value - snapshot[field]
            row["fee_rounding_delta"] = rounding
            # A fee Mini does not pay stays in cash, so the two differences add to zero.
            row["capital_unexplained"] = row["capital_delta"] + rounding
            rows.append(row)
        if not settled:
            _settle(
                book,
                cash,
                result,
                day,
                marks,
                multipliers=multipliers,
                margin_rate=margin_rate,
                settle_price=settle_price,
            )
    return pd.DataFrame(rows), notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="absolute frozen capture demand directory")
    parser.add_argument("reference", type=Path, help="baseline output/default directory")
    parser.add_argument("--output", type=Path, default=Path("/tmp/cp3-20d"))
    parser.add_argument(
        "--capture-namespace",
        type=capture_namespace,
        default="example",
        help="exact namespace from a trusted capture specification (default: example)",
    )
    args = parser.parse_args()
    hashes = {
        "trades.csv": "7797e67e697e4abf85a2d1e49a65593de326a70561a19eb950feb693211404c5",
        "equity_curve.csv": "5cdc5a3eea33abaacb86f95ca61b7bb02082bf524595117c1da2cf31aef1dd18",
        "per-fill.csv": "484452564e7cd3a047a473e45fbca266cfdbbfdcf9c5c555726dddda0c110120",
    }
    for name, expected in hashes.items():
        if hashlib.sha256((args.reference / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"baseline hash mismatch: {name}")
    capture = read_capture(args.capture, namespace=args.capture_namespace)
    if capture is None:
        raise ValueError("capture is empty")
    targets, decisions = reconstruct(capture, 10_000_000.0)
    days = sorted(
        {x.date() for x in decisions.index if date(2025, 1, 2) <= x.date() <= date(2025, 2, 6)}
    )
    if len(days) != 20:
        raise ValueError(f"expected 20 trading days, found {len(days)}")
    results = replay_capture_days(
        capture, days=days, notional_basis=10_000_000.0, projected_targets=targets, finalize=True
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
    physical = pd.read_parquet(BytesIO(capture.physical))
    local = physical["timestamp"].dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    closes = {
        (stamp.to_pydatetime(), symbol): float(close)
        for stamp, symbol, close in zip(local, physical["symbol"], physical["close"], strict=True)
    }
    metadata = json.loads(capture.metadata)
    multipliers = {
        entry["symbol"]: float(entry["multiplier"])
        for entries in metadata.values()
        for entry in entries
    }
    rules = json.loads(capture.margin_rules)
    daily = pd.read_parquet(BytesIO(capture.settlement_daily)).to_dict("records")
    paired_fills = comparison[comparison["_merge"] == "both"]
    intraday, order_notes = intraday_parity(
        results,
        days,
        args.reference,
        closes=closes,
        multipliers=multipliers,
        margin_rate=lambda day, symbol: coordinate(rules, day, symbol, "margin_rate"),
        settle_price=lambda day, symbol: coordinate(daily, day, symbol, "settle"),
        fee_delta=dict(zip(paired_fills["fill_id_mini"], paired_fills["fee_delta"], strict=True)),
    )
    intraday.to_csv(args.output / "per-intraday.csv", index=False, float_format="%.15g")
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
    for (_, core), (_, other) in zip(core_only.iterrows(), mini_only.iterrows()):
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
    intraday_max = {
        field: float(intraday[f"{field}_delta"].abs().max()) for field in SNAPSHOT_FIELDS
    }
    rounded = paired_fills[paired_fills["fee_delta"].abs() > 1e-9]
    (args.output / "summary.md").write_text(
        f"# Diagnostic only: frozen 20-day replay\n\n"
        f"Fills: core {len(baseline)}, mini {len(fills)}; exact timestamp/symbol matches {counts}. "
        f"Paired maximum absolute price, quantity, fee differences: {maxima}. "
        f"Final capital: core {baseline_final:.12f}, mini {final.capital:.12f}, gap {gap:.12f}; "
        f"mini final positions {len(final.positions)}.\n\n"
        f"{len(pairs)} equal-quantity SELL CLOSE pairs differ in execution time and price (pairing by symbol and chronological order; unmatched totals {len(core_only)} core, {len(mini_only)} mini). "
        f"Gross price effect {gross_total:.12f}, extra mini fees {fee_total:.12f}, net {gross_total - fee_total:.12f}; "
        f"residual versus capital gap {gap - (gross_total - fee_total):.12f}. "
        "Unpaired fills and settlement can contribute to the residual; the arithmetic does not establish causation.\n\n"
        "| Symbol | Mini time | Core time | Quantity | Mini price | Core price | Mini fee | Core fee | Net effect |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|\n" + "\n".join(pairs) + "\n\n"
        f"Snapshots: {len(day_end)} day-end comparisons; maximum absolute cash, margin, unrealized P&L, equity differences: "
        f"{day_end[['mini_cash_delta', 'mini_margin_delta', 'mini_unrealized_pnl_delta', 'mini_equity_delta']].abs().max().to_dict()}. "
        "Mini day-end unrealized P&L is zero after settlement and is checked against positions.\n\n"
        f"Intraday: {len(intraday)} baseline snapshots compared in the baseline's event order ({intraday['snapshot_kind'].value_counts().to_dict()}); "
        f"maximum absolute differences {intraday_max}. "
        f"Cash and equity differences are the cumulative per-fill fee difference (largest unexplained residual {intraday['capital_unexplained'].abs().max():.12g}): "
        f"the bar gateway rounds each fee to 0.01 and the baseline does not; {len(rounded)} of {len(paired_fills)} fills differ "
        f"by at most {rounded['fee_delta'].abs().max():.6f} each, {paired_fills['fee_delta'].sum():.6f} in total. "
        f"Execution order inside one timestamp differs at {len(order_notes)} timestamps: {'; '.join(order_notes) or 'none'}. "
        "Mini's state is rebuilt from its fills with its own position, margin and settlement code, marked at the bar close of the snapshot time, "
        "and checked every day against the engine's ledger and settled positions; see per-intraday.csv.\n\n"
        "Three baseline CSV hashes are checked; the trace has no independently verified hash. Capture receipt hashes do not establish external provenance. "
        "Targets are reconstructed from captured weights, physical close and multiplier; input signal equality and reference-price equivalence are not independently established. "
        "Fill pairing uses timestamp/symbol/occurrence; inspect per-fill.csv and per-snapshot.csv for full detail.\n"
    )


if __name__ == "__main__":
    main()
