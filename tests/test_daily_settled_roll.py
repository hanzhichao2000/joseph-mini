"""Cross-month daily futures decisions through the real Batch entry point."""

import json
from datetime import date, timedelta

import pytest
import yaml
from joseph_dal import CoverageCell
from joseph_dal.row_provider import RowFetchResult
from test_batch_futures_v2 import BAR, CAT, TERMS, sample_row, sample_spec, stamped
from test_batch_weights import shanghai
from test_daily_settled_batch import (
    CONTRACTS,
    MULTI_DAYS,
    PRODUCTS,
    FourProductStrategy,
    multi_batch_fixture,
)
from weight_stub import WeightStub

OLD = CONTRACTS[0]
NEW = "CFFEX.IF2503"
SELECTOR = "CFFEX.IF%1"


class RollingFour(FourProductStrategy):
    catalog_products = PRODUCTS[1:]

    def decide_composite(self, as_of, view):
        rows = super().decide_composite(as_of, view)
        rows[0]["selector"] = SELECTOR
        return rows


class RollingSelectors(FourProductStrategy):
    additional_instruments = tuple(product + "%1" for product in PRODUCTS[1:])

    def decide_composite(self, as_of, view):
        rows = super().decide_composite(as_of, view)
        for row, product in zip(rows, PRODUCTS, strict=True):
            row["selector"] = product + "%1"
        return rows


class RollingOne(WeightStub):
    clock = "future-bar"
    decision_timing = "next_open"

    def demands(self, start, end):
        return [CoverageCell(self.clock, day, OLD) for day in self.sessions]

    def decide(self, as_of, view):
        from weight_stub import ZONE

        stamp = as_of.astimezone(ZONE).replace(tzinfo=None)
        self.decisions.append(
            {
                "decision_id": f"{stamp.date()}#0",
                "trading_date": stamp.date(),
                "timestamp": stamp,
                "symbol": PRODUCTS[0],
                "weight": 0.6,
                "inputs": {},
            }
        )
        return [(PRODUCTS[0], 0.6)]


def roll_fixture(tmp_path, monkeypatch, *, omit_old_open=False, single=False, all_selectors=False):
    replay = multi_batch_fixture(tmp_path, monkeypatch)
    import weight_stub

    strategy = RollingOne if single else RollingSelectors if all_selectors else RollingFour
    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", strategy)
    doc_path = tmp_path / "config.yaml"
    doc = yaml.safe_load(doc_path.read_text())
    doc["strategies"][0]["params"]["primary_instrument"] = SELECTOR
    if single:
        doc["strategies"][0]["params"]["products"] = [PRODUCTS[0]]
    doc["universe"] = {
        "plugins": ["futures"],
        "filters": {"futures": {"min_volume": 0}},
    }
    data_path = tmp_path / "rows.json"
    data = json.loads(data_path.read_text())
    # The new month is listed but neither selected nor carried on day one.
    for day in MULTI_DAYS[1:]:
        for symbol in tuple(product + "2503" for product in PRODUCTS) if all_selectors else (NEW,):
            data["futures_open"].append(
                {
                    "day": day,
                    "subject": symbol,
                    "symbol": symbol,
                    "timestamp": shanghai(day, "09:30"),
                    "session_open": shanghai(day, "09:30"),
                    "known_at": shanghai(day, "09:30"),
                    "tradable": True,
                    "capacity": 100,
                    "price": 3050.0,
                }
            )
    for row in data["futures_open"]:
        if row["symbol"] == OLD and row["day"] == MULTI_DAYS[-1]:
            row["price"] = 3100.0
    if omit_old_open:
        data["futures_open"] = [
            r
            for r in data["futures_open"]
            if not (r["symbol"] == OLD and r["day"] == MULTI_DAYS[-1])
        ]
    data_path.write_text(json.dumps(data))

    def registration(cap):
        def key(row):
            return CoverageCell(cap, date.fromisoformat(str(row["day"])), row["subject"])

        def fetch(cells):
            out, completeness = [], {}
            for cell in cells:
                if cap == CAT:
                    symbols = (
                        (cell.symbol + "2502", cell.symbol + "2503")
                        if all_selectors or cell.symbol == PRODUCTS[0]
                        else (cell.symbol + "2502",)
                    )
                elif cap == TERMS and cell.symbol is None:
                    symbols = (
                        (*CONTRACTS, *(product + "2503" for product in PRODUCTS))
                        if all_selectors
                        else (OLD, NEW)
                        if single
                        else (*CONTRACTS, NEW)
                    )
                else:
                    symbols = (cell.symbol,)
                for symbol in symbols:
                    row, stamp = sample_row(cap, cell.day, symbol)
                    if cap in (CAT, TERMS):
                        stamp -= timedelta(days=4)
                    if cap == CAT:
                        row.update(product=symbol[:-4], multiplier=300.0, tick_size=0.2)
                        completeness[cell] = stamp
                    elif cap == BAR:
                        # T-1 interest changes the active month after the first fill.
                        interest = (
                            4000
                            if (cell.day.isoformat() >= MULTI_DAYS[0])
                            == (symbol.endswith("2503") if all_selectors else symbol == NEW)
                            else 1000
                        )
                        row.update(product=symbol[:-4], open_interest=interest)
                    out.append(stamped(row, cell.day, symbol, cell.symbol, stamp))
            return RowFetchResult(out, completeness=completeness)

        return sample_spec("roll-" + cap, cap, key, fetch)

    for cap in (BAR, CAT, TERMS):
        spec = registration(cap)
        weight_stub.DAL_PROVIDERS[spec.provider_id] = spec
        doc["dal"]["sources"][cap] = [spec.provider_id]
    doc_path.write_text(yaml.safe_dump(doc))
    return replay


def test_four_product_roll_and_gap_reconcile_fixed_and_feedback(tmp_path, monkeypatch):
    replay = roll_fixture(tmp_path, monkeypatch)
    fixed = replay("roll-fixed")
    snapshots = []

    def feedback(self, as_of, view, account):
        snapshots.append(account)
        return [(product, 0.6) for product in PRODUCTS]

    monkeypatch.setattr(RollingFour, "decide_after_settlement", feedback, raising=False)
    adaptive = replay("roll-feedback")
    run = json.loads((tmp_path / "roll-feedback-out" / "run.json").read_text())
    for entry in run["strategies"][0]["universe"]:
        contract = entry["contract"]
        assert entry["receipt"]["selector"] == (
            SELECTOR if contract.startswith(PRODUCTS[0]) else contract
        )
    for table in ("daily", "decisions", "allocations", "orders", "fills", "positions", "ledger"):
        assert fixed[table].to_pylist() == adaptive[table].to_pylist(), table
    assert len(snapshots) == 2
    fills = fixed["fills"].to_pylist()
    closing = [r for r in fills if r["symbol"] == OLD and r["offset"] == "CLOSE"]
    opening = [r for r in fills if r["symbol"] == NEW and r["offset"] == "OPEN"]
    assert closing and opening
    assert closing[0]["fill_price"] == 3100 and opening[0]["fill_price"] == 3050
    assert closing[0]["filled_at"] <= opening[0]["filled_at"]
    ledger = fixed["ledger"].to_pylist()
    assert sum(r["amount"] for r in ledger if r["entry_type"] == "FILL_PNL") == 60_000
    assert fixed["daily"].to_pylist()[-1]["settlement_pnl"] == -15_000
    # Two opening lots at 3000 x 300 per product, at 1 bp for IF and 9 bp for the rest.
    first_fees = 2 * 3000 * 300 * (0.0001 + 3 * 0.0009)
    assert fixed["daily"].to_pylist()[1]["fees"] == pytest.approx(first_fees)
    assert fixed["daily"].to_pylist()[-1]["equity"] == pytest.approx(
        3_000_000 - first_fees + 60_000 - 823.5 - 15_000
    )


@pytest.mark.parametrize("capacity", [100, 2])
def test_next_session_terms_only_for_remaining_old_legs(tmp_path, monkeypatch, capacity):
    import test_daily_settled_batch as batch_fixture

    from joseph_mini.batch import BatchError

    days = (*MULTI_DAYS, "2025-01-07")
    monkeypatch.setattr(batch_fixture, "MULTI_DAYS", days)
    monkeypatch.setitem(globals(), "MULTI_DAYS", days)
    original = sample_row

    def late_old_terms(cap, day, symbol):
        row, stamp = original(cap, day, symbol)
        if cap == TERMS and day.isoformat() == days[-1] and symbol == OLD:
            stamp += timedelta(days=4)
        return row, stamp

    monkeypatch.setitem(globals(), "sample_row", late_old_terms)
    replay = roll_fixture(tmp_path, monkeypatch, single=True)
    data_path = tmp_path / "rows.json"
    data = json.loads(data_path.read_text())
    for row in data["futures_open"]:
        if row["symbol"] == OLD and row["day"] == days[2]:
            row["capacity"] = capacity
    data_path.write_text(json.dumps(data))
    if capacity == 2:
        with pytest.raises(BatchError, match="IF2502.*2025-01-07"):
            replay("partial")
    else:
        tables = replay("complete")
        assert len(tables["daily"]) == 4
        assert any(
            r["symbol"] == OLD and r["offset"] == "CLOSE" and r["fill_quantity"] == 2
            for r in tables["fills"].to_pylist()
        )


def test_roll_rejects_missing_old_open(tmp_path, monkeypatch):
    from joseph_mini.batch import BatchError

    replay = roll_fixture(tmp_path, monkeypatch, omit_old_open=True, single=True)
    with pytest.raises(BatchError, match="(?i)(open|missing|coverage)"):
        replay("missing-old-open")


def test_single_selector_roll_and_gap_reconcile(tmp_path, monkeypatch):
    replay = roll_fixture(tmp_path, monkeypatch, single=True)
    fixed = replay("single-roll-fixed")
    snapshots = []

    def feedback(self, as_of, view, account):
        snapshots.append(account)
        return [(PRODUCTS[0], 0.6)]

    monkeypatch.setattr(RollingOne, "decide_after_settlement", feedback, raising=False)
    adaptive = replay("single-roll-feedback")
    run = json.loads((tmp_path / "single-roll-feedback-out" / "run.json").read_text())
    assert all(
        entry["receipt"]["selector"] == SELECTOR for entry in run["strategies"][0]["universe"]
    )
    for table in ("daily", "decisions", "allocations", "orders", "fills", "positions", "ledger"):
        assert fixed[table].to_pylist() == adaptive[table].to_pylist(), table
    fills = fixed["fills"].to_pylist()
    closing = [r for r in fills if r["symbol"] == OLD and r["offset"] == "CLOSE"]
    opening = [r for r in fills if r["symbol"] == NEW and r["offset"] == "OPEN"]
    assert closing and opening
    assert closing[0]["fill_price"] == 3100 and opening[0]["fill_price"] == 3050
    assert closing[0]["filled_at"] <= opening[0]["filled_at"]
    assert len(snapshots) == 2
    ledger = fixed["ledger"].to_pylist()
    assert sum(r["amount"] for r in ledger if r["entry_type"] == "FILL_PNL") == 60_000
    assert fixed["daily"].to_pylist()[-1]["settlement_pnl"] == -15_000
    assert fixed["daily"].to_pylist()[-1]["equity"] == pytest.approx(
        3_000_000 - 180 + 60_000 - 823.5 - 15_000
    )


def test_four_selectors_publish_receipt_for_each_physical_target(tmp_path, monkeypatch):
    replay = roll_fixture(tmp_path, monkeypatch, all_selectors=True)
    replay("selectors-fixed")
    monkeypatch.setattr(
        RollingSelectors,
        "decide_after_settlement",
        lambda self, as_of, view, account: [(product, 0.6) for product in PRODUCTS],
        raising=False,
    )
    replay("selectors-feedback")

    evidence = []
    for name in ("selectors-fixed", "selectors-feedback"):
        run = json.loads((tmp_path / f"{name}-out" / "run.json").read_text())
        entries = run["strategies"][0]["universe"]
        assert len(entries) == 8
        by_target = {}
        for entry in entries:
            contract = entry["contract"]
            receipts = entry.get("receipts") or [entry["receipt"]]
            assert len(receipts) == 1
            receipt = receipts[0]
            assert receipt["selector"] == contract[:-4] + "%1"
            assert receipt["day"] == entry["day"]
            by_target[(entry["day"], contract)] = receipt
        evidence.append(by_target)
    assert evidence[0] == evidence[1]


def test_receipt_binding_rejects_missing_and_ambiguous_snapshots():
    from dataclasses import replace

    from test_composite_multiselector import DAY, STAMP, prepared

    from joseph_mini.futures_targets import TargetContext
    from joseph_mini.weight_types import WeightStrategyError

    replay = prepared({"CFFEX.IF*1": OLD, "CFFEX.IF@1": OLD})
    replay.inputs.settled_open = True
    context = TargetContext(replay.inputs, DAY, STAMP, replay.inputs._daily_snapshots[DAY], {})
    with pytest.raises(WeightStrategyError, match="ambiguous selection evidence"):
        context.snapshot_for_target("IF", OLD, STAMP)
    with pytest.raises(WeightStrategyError, match="missing or ambiguous selection evidence"):
        context.snapshot_for_target("IF", NEW, STAMP)
    del replay.inputs._selector_snapshots[(DAY, "CFFEX.IF@1")]
    key = (DAY, "CFFEX.IF*1")
    replay.inputs._selector_snapshots[key] = replace(
        replay.inputs._selector_snapshots[key],
        cutoff=replay.inputs._selector_snapshots[key].cutoff - timedelta(minutes=1),
    )
    with pytest.raises(WeightStrategyError, match="invalid session"):
        context.snapshot_for_target("IF", OLD, STAMP)


def test_settlement_conflict_depends_on_the_day_of_the_roll(tmp_path, monkeypatch):
    from joseph_mini.batch import BatchError
    from joseph_mini.futures_inputs import FuturesInputs

    monkeypatch.setattr(
        RollingOne,
        "demands",
        lambda self, start, end: [CoverageCell(self.clock, day, NEW) for day in self.sessions],
    )
    replay = roll_fixture(tmp_path, monkeypatch, single=True)
    baseline = replay("baseline")
    day_rows = FuturesInputs._day_rows
    conflict_day = MULTI_DAYS[0]

    # The provider rejects duplicate daily rows. Isolate the planner after admission.
    def with_conflict(self, day):
        rows = list(day_rows(self, day))
        yield from rows
        if day.isoformat() == conflict_day:
            new_leg = next(row for row in rows if row["symbol"] == NEW)
            yield dict(new_leg, settle=new_leg["settle"] + 1)

    monkeypatch.setattr(FuturesInputs, "_day_rows", with_conflict)
    unused = replay("unused")
    for table in baseline:
        assert baseline[table].equals(unused[table]), table

    conflict_day = MULTI_DAYS[1]
    with pytest.raises(BatchError, match="conflicting settlement prices"):
        replay("required")
    assert not (tmp_path / "required-out" / "run.json").exists()
