"""End-to-end daily settled futures decisions through the Batch entry point."""

from datetime import timedelta

import yaml
from joseph_dal import CapabilityDeclaration, CoverageCell
from test_batch_futures_v2 import configure
from test_batch_weights import env_builder, shanghai
from weight_stub import WeightStub

from joseph_mini.batch import run_batch
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results

DAYS = ("2025-01-02", "2025-01-03")
CONTRACT = "CFFEX.IF2502"


def _assert_target_view(context, as_of, contract):
    import pytest

    assert {name for name in dir(context) if not name.startswith("_")} == {
        "main",
        "price",
        "multiplier",
        "allocation",
    }
    assert {name for name in dir(context.allocation) if not name.startswith("_")} == {"target"}
    later = as_of + timedelta(seconds=1)
    for lookup, key in (
        (context.main, "IF"),
        (context.price, contract),
        (context.multiplier, contract),
    ):
        with pytest.raises(ValueError, match="decision cutoff"):
            lookup(key, later)


class SettledStrategy(WeightStub):
    clock = "future-bar"
    decision_timing = "next_open"

    def demands(self, start, end):
        return [CoverageCell(self.clock, day, CONTRACT) for day in self.sessions]

    def decide(self, as_of, view):
        from weight_stub import ZONE

        stamp = as_of.astimezone(ZONE).replace(tzinfo=None)
        self.decisions.append(
            {
                "decision_id": f"{stamp.date()}#0",
                "trading_date": stamp.date(),
                "timestamp": stamp,
                "symbol": "IF",
                "weight": self.weight,
                "inputs": {},
            }
        )
        return [("IF", self.weight)]


def test_batch_daily_settled_fixed_and_callback_agree(tmp_path, monkeypatch):
    env_builder(tmp_path, monkeypatch)
    import batch_fixture
    import weight_stub

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", SettledStrategy)
    monkeypatch.setattr(
        batch_fixture.FixtureProvider,
        "capabilities",
        (
            *batch_fixture.FixtureProvider.capabilities,
            CapabilityDeclaration(
                capability_id="futures_open",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    import test_batch_futures_v2 as v2

    sample = v2.sample_row

    def published(cap, day, symbol=CONTRACT):
        row, stamp = sample(cap, day, symbol)
        if cap in (v2.CAT, v2.TERMS):
            stamp -= timedelta(days=1)
        return row, stamp

    monkeypatch.setattr(v2, "sample_row", published)
    path, _ = configure(tmp_path, monkeypatch)
    import json

    rows_path = tmp_path / "rows.json"
    data = json.loads(rows_path.read_text())
    data["futures_open"] = [
        {
            "day": day,
            "subject": CONTRACT,
            "symbol": CONTRACT,
            "timestamp": shanghai(day, "09:30"),
            "session_open": shanghai(day, "09:30"),
            "known_at": shanghai(day, "09:30"),
            "tradable": True,
            "capacity": 100,
            "price": 3000.0,
        }
        for day in DAYS
    ]
    rows_path.write_text(json.dumps(data))
    doc = yaml.safe_load(path.read_text())
    doc["dal"]["sources"]["futures_open"] = ["fixture"]
    doc["trading_sessions"] = {
        "timezone": "Asia/Shanghai",
        "windows": [{"start": "09:30", "end": "11:30"}, {"start": "13:00", "end": "15:00"}],
    }
    doc["accounts"][0]["fractional_diagnostic"] = False
    doc["trading_gateway"] = {
        "klass": "NaiveBarGateway",
        "params": {"fill_timing": "next_open", "participation": 1.0, "post_close_time": "15:00"},
    }
    for name in ("decision_cutoffs", "settlement_cutoffs", "session_close"):
        clock = "15:00" if name == "session_close" else "17:00"
        doc[name] = {day: shanghai(day, clock) for day in DAYS}
    path.write_text(yaml.safe_dump(doc))

    def replay(name):
        run_batch(
            load_config(path, start=DAYS[0], end=DAYS[-1]),
            base_dir=tmp_path / name,
            output=tmp_path / (name + "-out"),
            date_source="cli",
        )
        effective = json.loads((tmp_path / (name + "-out") / "run.json").read_text())[
            "effective_gateway_params"
        ]
        assert effective["bar_class"] == "opening_point"
        assert effective["accepts_opening_capacity"] is True
        return read_results(tmp_path / (name + "-out")).instances["strategy-1"].tables

    builds = []
    original = WeightStub.build_targets

    def build(self, as_of, weights, context):
        _assert_target_view(context, as_of, CONTRACT)
        builds.append(context.main("IF", as_of))
        return original(self, as_of, weights, context)

    monkeypatch.setattr(SettledStrategy, "build_targets", build)
    fixed = replay("fixed")
    assert builds == [CONTRACT]
    calls = []

    def decide_after_settlement(self, as_of, view, account):
        calls.append((as_of, account))
        return [("IF", self.weight)]

    monkeypatch.setattr(
        SettledStrategy, "decide_after_settlement", decide_after_settlement, raising=False
    )
    adaptive = replay("adaptive")
    assert builds == [CONTRACT, CONTRACT]
    assert len(calls) == 1
    for table in ("orders", "fills", "positions"):
        assert fixed[table].to_pylist() == adaptive[table].to_pylist()
    assert fixed["fills"].num_rows > 0


PRODUCTS = ("CFFEX.IF", "CFFEX.IH", "CFFEX.IC", "CFFEX.IM")
CONTRACTS = tuple(f"{product}2502" for product in PRODUCTS)
MULTI_DAYS = (*DAYS, "2025-01-06")


class FourProductStrategy(WeightStub):
    clock = "future-bar"
    decision_timing = "next_open"
    additional_instruments = CONTRACTS[1:]

    def demands(self, start, end):
        return [
            CoverageCell(self.clock, day, symbol) for day in self.sessions for symbol in CONTRACTS
        ]

    def decide_composite(self, as_of, view):
        from weight_stub import ZONE

        stamp = as_of.astimezone(ZONE).replace(tzinfo=None)
        self.decisions.extend(
            {
                "decision_id": f"{stamp.date()}#{index}",
                "trading_date": stamp.date(),
                "timestamp": stamp,
                "symbol": product,
                "weight": 0.6,
                "inputs": {},
            }
            for index, product in enumerate(PRODUCTS)
        )
        return [
            {"signal": product, "as_of": as_of, "selector": contract, "weight": 0.6}
            for product, contract in zip(PRODUCTS, CONTRACTS, strict=True)
        ]

    def build_composite_targets(self, as_of, resolved, product_map, context):
        from types import SimpleNamespace

        from joseph_alpha.identity import compose_targets

        _assert_target_view(context, as_of, CONTRACTS[0])
        targets = []
        for combined in compose_targets(resolved):
            product = product_map[combined.contract]
            quantity = context.allocation.target(
                product,
                combined.contract,
                combined.weight,
                context.price(combined.contract, as_of),
                context.multiplier(combined.contract, as_of),
            )
            targets.append(
                (
                    SimpleNamespace(
                        as_of=as_of,
                        product=product,
                        contract=combined.contract,
                        weight=combined.weight,
                        quantity=quantity,
                    ),
                    combined,
                )
            )
        return targets


def multi_batch_fixture(tmp_path, monkeypatch, *, capacity=100, late=False):
    import json
    from datetime import date, timedelta

    env_builder(tmp_path, monkeypatch)
    import batch_fixture
    import test_batch_futures_v2 as v2
    import weight_stub
    from joseph_dal.row_provider import RowFetchResult

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", FourProductStrategy)
    monkeypatch.setattr(
        batch_fixture.FixtureProvider,
        "capabilities",
        (
            *batch_fixture.FixtureProvider.capabilities,
            CapabilityDeclaration(
                capability_id="futures_open",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    path, _ = configure(tmp_path, monkeypatch)
    data_path = tmp_path / "rows.json"
    data = json.loads(data_path.read_text())
    data["trading-calendar"] += [
        {
            "day": day,
            "subject": None,
            "timestamp": shanghai(day, "00:00"),
            "is_trading": day in MULTI_DAYS,
        }
        for day in ("2025-01-04", "2025-01-05", *MULTI_DAYS[2:])
    ]
    data["futures_open"] = [
        {
            "day": day,
            "subject": symbol,
            "symbol": symbol,
            "timestamp": shanghai(day, "09:30"),
            "session_open": shanghai(day, "09:30"),
            "known_at": shanghai(day, "09:31" if late and day == DAYS[1] else "09:30"),
            "tradable": True,
            "capacity": capacity,
            "price": 3000.0,
        }
        for day in MULTI_DAYS
        for symbol in CONTRACTS
    ]
    data_path.write_text(json.dumps(data))

    def registration(cap):
        def key(row):
            return CoverageCell(cap, date.fromisoformat(str(row["day"])), row["subject"])

        def fetch(cells):
            output, completeness = [], {}
            for cell in cells:
                symbols = (
                    CONTRACTS
                    if cap == v2.TERMS and cell.symbol is None
                    else ((f"{cell.symbol}2502",) if cap == v2.CAT else (cell.symbol,))
                )
                for symbol in symbols:
                    product = symbol[:-4]
                    row, stamp = v2.sample_row(cap, cell.day, symbol)
                    if cap in (v2.CAT, v2.TERMS):
                        stamp -= timedelta(days=4)
                    if cap == v2.CAT:
                        row.update(product=product, multiplier=300.0, tick_size=0.2)
                        completeness[cell] = stamp
                    if cap == v2.BAR:
                        row.update(product=product, settle=3000.0, close=3000.0)
                    if cap == v2.BAR:
                        row["availability"] = {"close": stamp}
                    output.append(v2.stamped(row, cell.day, symbol, cell.symbol, stamp))
            return RowFetchResult(output, completeness=completeness)

        return v2.sample_spec("multi-" + cap, cap, key, fetch)

    doc = yaml.safe_load(path.read_text())
    for cap in (v2.BAR, v2.CAT, v2.TERMS):
        spec = registration(cap)
        weight_stub.DAL_PROVIDERS[spec.provider_id] = spec
        doc["dal"]["sources"][cap] = [spec.provider_id]
    doc["dal"]["sources"]["futures_open"] = ["fixture"]
    doc["strategies"][0]["params"]["products"] = list(PRODUCTS)
    doc["accounts"][0]["fractional_diagnostic"] = False
    doc["trading_sessions"] = {
        "timezone": "Asia/Shanghai",
        "windows": [{"start": "09:30", "end": "11:30"}, {"start": "13:00", "end": "15:00"}],
    }
    doc["trading_gateway"] = {
        "klass": "NaiveBarGateway",
        "params": {"fill_timing": "next_open", "participation": 0.5, "post_close_time": "15:00"},
    }
    for name in ("decision_cutoffs", "settlement_cutoffs", "session_close"):
        doc[name] = {
            day: shanghai(day, "15:00" if name == "session_close" else "17:00")
            for day in MULTI_DAYS
        }
    path.write_text(yaml.safe_dump(doc))

    def replay(name):
        run_batch(
            load_config(path, start=MULTI_DAYS[0], end=MULTI_DAYS[-1]),
            base_dir=tmp_path / name,
            output=tmp_path / (name + "-out"),
            date_source="cli",
        )
        return read_results(tmp_path / (name + "-out")).instances["strategy-1"].tables

    return replay


def test_four_product_settled_batch_reconciles(tmp_path, monkeypatch):
    import math
    from itertools import pairwise

    import pytest

    replay = multi_batch_fixture(tmp_path, monkeypatch)
    fixed = replay("fixed-four")
    snapshots = []

    def feedback(self, as_of, view, account):
        snapshots.append(account)
        return [(product, 0.6) for product in PRODUCTS]

    monkeypatch.setattr(FourProductStrategy, "decide_after_settlement", feedback, raising=False)
    adaptive = replay("feedback-four")
    assert len(snapshots) == 2
    for table in ("daily", "decisions", "allocations", "orders", "fills", "positions", "ledger"):
        assert fixed[table].to_pylist() == adaptive[table].to_pylist(), table
    daily = fixed["daily"].to_pylist()
    assert len(daily) == 3
    assert [row["equity"] for row in daily] == pytest.approx([3_000_000, 2_994_960, 2_994_960])
    assert [row["fees"] for row in daily] == pytest.approx([0, 5040, 0])
    assert all(row["equity"] > 0 for row in daily)
    equity = [3_000_000.0, *(row["equity"] for row in daily)]
    assert sum(math.log(b / a) for a, b in pairwise(equity)) == pytest.approx(
        math.log(equity[-1] / equity[0]), abs=1e-10
    )
    assert all(
        not row["submitted_at"].startswith(MULTI_DAYS[-1]) for row in fixed["orders"].to_pylist()
    )
    assert {row["symbol"] for row in fixed["fills"].to_pylist()} == set(CONTRACTS)
    assert sum(row["fee"] for row in fixed["fills"].to_pylist()) == pytest.approx(
        sum(row["fees"] for row in daily)
    )


def test_settled_sizing_reacts_to_fees_without_replaying_strategy(tmp_path, monkeypatch):
    import pytest
    import test_batch_futures_v2 as v2

    sample = v2.sample_row

    def priced(cap, day, symbol=CONTRACT):
        row, stamp = sample(cap, day, symbol)
        if cap == v2.TERMS and day.isoformat() == DAYS[1]:
            row["rate"] = 0.0002
        return row, stamp

    monkeypatch.setattr(v2, "sample_row", priced)
    replay = multi_batch_fixture(tmp_path, monkeypatch)
    seen = []
    built = []

    def feedback(self, as_of, view, account):
        seen.append(account)
        return [(product, 0.6) for product in PRODUCTS]

    def build(self, as_of, weights, context):
        built.append(tuple(weights))
        return WeightStub.build_targets(self, as_of, weights, context)

    monkeypatch.setattr(FourProductStrategy, "decide_after_settlement", feedback, raising=False)
    monkeypatch.setattr(FourProductStrategy, "build_targets", build)
    result = replay("fees")
    assert built == [tuple((product, 0.6) for product in PRODUCTS)] * 2
    assert [s.net_equity for s in seen] == pytest.approx([3_000_000, 2_998_560])
    assert len(seen[1].fills) == 4
    assert all(fill.fee == pytest.approx(360) for fill in seen[1].fills)
    assert {p.symbol: p.quantity for p in seen[1].positions} == dict.fromkeys(CONTRACTS, 2)
    # The same 60% target falls below the two-lot threshold after opening fees.
    exits = [row for row in result["orders"].to_pylist() if row["submitted_at"].startswith(DAYS[1])]
    assert {row["symbol"]: row["quantity"] for row in exits} == dict.fromkeys(CONTRACTS, 1)


def test_four_product_open_capacity_limits_fills(tmp_path, monkeypatch):
    replay = multi_batch_fixture(tmp_path, monkeypatch, capacity=2)
    tables = replay("capacity-four")
    fills = [r for r in tables["fills"].to_pylist() if r["trading_date"].isoformat() == DAYS[1]]
    orders = [r for r in tables["orders"].to_pylist() if r["submitted_at"].startswith(DAYS[0])]
    assert {r["symbol"] for r in fills} == set(CONTRACTS)
    assert all(r["fill_quantity"] == 1 for r in fills)
    assert len(orders) == 4 and all(r["quantity"] == 2 for r in orders)


def test_four_product_rejects_late_open(tmp_path, monkeypatch):
    import pytest

    from joseph_mini.batch import BatchError

    replay = multi_batch_fixture(tmp_path, monkeypatch, late=True)
    with pytest.raises(BatchError, match="(?i)(late|opening|open|known)"):
        replay("late-four")


def _boundary_batch(tmp_path, monkeypatch, capital, weight, *, instances=1):
    """Run fixed and feedback strategies against identical physical opening data."""
    import json

    env_builder(tmp_path, monkeypatch)
    import batch_fixture
    import test_batch_futures_v2 as v2
    import weight_stub

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", SettledStrategy)
    monkeypatch.setattr(
        batch_fixture.FixtureProvider,
        "capabilities",
        (
            *batch_fixture.FixtureProvider.capabilities,
            CapabilityDeclaration(
                capability_id="futures_open",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    sample = v2.sample_row

    def published(cap, day, symbol=CONTRACT):
        row, stamp = sample(cap, day, symbol)
        if cap in (v2.CAT, v2.TERMS):
            stamp -= timedelta(days=1)
        return row, stamp

    monkeypatch.setattr(v2, "sample_row", published)
    path, _ = configure(tmp_path, monkeypatch)
    rows_path = tmp_path / "rows.json"
    data = json.loads(rows_path.read_text())
    data["futures_open"] = [
        {
            "day": day,
            "subject": CONTRACT,
            "symbol": CONTRACT,
            "timestamp": shanghai(day, "09:30"),
            "session_open": shanghai(day, "09:30"),
            "known_at": shanghai(day, "09:30"),
            "tradable": True,
            "capacity": 100,
            "price": 3000.0,
        }
        for day in DAYS
    ]
    rows_path.write_text(json.dumps(data))
    doc = yaml.safe_load(path.read_text())
    doc["accounts"][0].update(initial_capital=capital, fractional_diagnostic=False)
    doc["strategies"][0]["params"]["weight"] = weight
    if instances == 2:
        import copy

        second = copy.deepcopy(doc["strategies"][0])
        second["id"] = "strategy-2"
        doc["strategies"].append(second)
    doc["dal"]["sources"]["futures_open"] = ["fixture"]
    doc["trading_sessions"] = {
        "timezone": "Asia/Shanghai",
        "windows": [{"start": "09:30", "end": "11:30"}, {"start": "13:00", "end": "15:00"}],
    }
    doc["trading_gateway"] = {
        "klass": "NaiveBarGateway",
        "params": {"fill_timing": "next_open", "participation": 1.0, "post_close_time": "15:00"},
    }
    for name in ("decision_cutoffs", "settlement_cutoffs", "session_close"):
        doc[name] = {
            day: shanghai(day, "15:00" if name == "session_close" else "17:00") for day in DAYS
        }
    path.write_text(yaml.safe_dump(doc))

    def replay(name):
        output = tmp_path / (name + "-boundary-out")
        run_batch(
            load_config(path, start=DAYS[0], end=DAYS[-1]),
            base_dir=tmp_path / name,
            output=output,
            date_source="cli",
        )
        return read_results(output).instances

    fixed = replay("fixed")
    seen = []

    def feedback(self, as_of, view, account):
        seen.append(account.net_equity)
        return [("IF", self.weight)]

    monkeypatch.setattr(SettledStrategy, "decide_after_settlement", feedback, raising=False)
    adaptive = replay("feedback")
    return fixed, adaptive, seen


def _assert_boundary_lots(instances, quantity, side):
    for instance in instances.values():
        tables = instance.tables
        allocations = tables["allocations"].to_pylist()
        orders = tables["orders"].to_pylist()
        fills = tables["fills"].to_pylist()
        assert len(allocations) == len(orders) == len(fills) == 1
        assert allocations[0]["requested_quantity"] == quantity
        assert allocations[0]["admitted_quantity"] == quantity
        assert orders[0]["quantity"] == abs(quantity)
        assert orders[0]["side"] == side
        assert fills[0]["fill_quantity"] == abs(quantity)
        assert fills[0]["side"] == side


import pytest


@pytest.mark.parametrize("capital,lots", [(89_999_999, 34), (90_000_000, 35), (90_000_001, 35)])
@pytest.mark.parametrize("direction", [1, -1], ids=["long", "short"])
def test_settled_decimal_boundary_through_batch(tmp_path, monkeypatch, capital, lots, direction):
    fixed, feedback, equities = _boundary_batch(tmp_path, monkeypatch, capital, direction * 0.35)
    assert equities == [capital]
    for result in (fixed, feedback):
        _assert_boundary_lots(result, direction * lots, "BUY" if direction > 0 else "SELL")
    for table in ("decisions", "allocations", "orders", "fills"):
        assert (
            fixed["strategy-1"].tables[table].to_pylist()
            == feedback["strategy-1"].tables[table].to_pylist()
        )


def test_settled_two_instances_size_funded_equity_once(tmp_path, monkeypatch):
    fixed, feedback, equities = _boundary_batch(
        tmp_path, monkeypatch, 90_000_000, 0.36, instances=2
    )
    assert equities == [45_000_000, 45_000_000]
    assert set(fixed) == set(feedback) == {"strategy-1", "strategy-2"}
    for result in (fixed, feedback):
        _assert_boundary_lots(result, 18, "BUY")
    for instance in fixed:
        for table in ("decisions", "allocations", "orders", "fills"):
            assert (
                fixed[instance].tables[table].to_pylist()
                == feedback[instance].tables[table].to_pylist()
            )


def test_session_funding_keeps_committed_capital_until_released():
    """Exercise funding and settled sizing across changing eligibility and exposure."""
    from joseph_mini.portfolio import SessionCapital, SessionFunding, SettledSizing

    funding = SessionFunding(90_000_000)
    balances = {0: 0.0, 1: 0.0}

    def session(eligible, committed, expected_transfers, expected_balances, expected_lots):
        states = {
            index: SessionCapital(eligible[index], balances[index], committed[index])
            for index in balances
        }
        count, transfers = funding.allocate(states)
        assert count == sum(eligible)
        assert {index: transfers.get(index, 0.0) for index in balances} == expected_transfers
        for index in balances:
            balances[index] += transfers.get(index, 0.0)
        assert balances == expected_balances
        assert sum(balances.values()) == 90_000_000
        # Each session is a fresh decision: unchanged weights use funded equity, not an old target.
        sizing = SettledSizing()
        lots = {
            index: sizing.decide(index, "IF", CONTRACT, 0.36, 3000.0, 300.0, balance).quantity
            for index, balance in balances.items()
            if eligible[index]
        }
        assert lots == expected_lots

    session(
        (True, True),
        (False, False),
        {0: 45_000_000, 1: 45_000_000},
        {0: 45_000_000, 1: 45_000_000},
        {0: 18, 1: 18},
    )
    # A loses eligibility while holding a position; its capital stays put.
    session((False, True), (True, False), {0: 0, 1: 0}, {0: 45_000_000, 1: 45_000_000}, {1: 18})
    # Once A is flat, its capital can be transferred to the eligible account.
    session(
        (False, True),
        (False, False),
        {0: -45_000_000, 1: 45_000_000},
        {0: 0, 1: 90_000_000},
        {1: 36},
    )
    # Re-eligibility does not pull funds from B while B has a position.
    session((True, True), (False, True), {0: 0, 1: 0}, {0: 0, 1: 90_000_000}, {0: 0, 1: 36})
    # A receives its share only after B has become flat.
    session(
        (True, True),
        (False, False),
        {0: 45_000_000, 1: -45_000_000},
        {0: 45_000_000, 1: 45_000_000},
        {0: 18, 1: 18},
    )
