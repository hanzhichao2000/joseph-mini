"""Real Batch regression for shared daily futures settlement ordering."""

import sys
from datetime import datetime
from types import ModuleType
from zoneinfo import ZoneInfo

import pytest
import yaml
from canonical_fixture import OTHER, PRIMARY, canonical_sources, install_env, make_data
from joseph_alpha._composite_strategy import CompositeWeightStrategy
from joseph_alpha.signals import StrategyIntent, StrategySnapshot
from joseph_dal import CoverageCell
from test_batch_weights import shanghai
from weight_stub import WeightStub

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results
from joseph_mini.trading import day_engine

DAYS = ("2025-01-02", "2025-01-03", "2025-01-06")


def _run(tmp_path, monkeypatch, *, hour, selector, mode="target", fail=False):
    events = []

    class Child(WeightStub):
        clock = "future-bar"
        decision_timing = "next_open"
        build_composite_targets = CompositeWeightStrategy.build_composite_targets

        def describe(self):
            return {}

        def demands(self, start, end):
            return [
                CoverageCell(self.clock, day, "CFFEX.IF")
                for day in (*self.warmup_dates, *self.sessions)
            ] + [CoverageCell("example-bars", day, "CFFEX.IF") for day in self.sessions]

        def incremental_clock_request(self):
            return (
                {
                    cell: {datetime.fromisoformat(shanghai(cell.day.isoformat(), "15:00"))}
                    for cell in self.demands(None, None)
                    if cell.capability_id == self.clock
                },
                {"close"},
            )

        def publish(self, as_of, view, *, strategy_id):
            rows = view.rows(self.clock)
            optional = view.rows("example-bars")
            assert optional
            assert all(("late" in row) == (hour == 18) for row in optional)
            events.append(
                (
                    "publish",
                    as_of.astimezone(ZoneInfo("Asia/Shanghai")),
                    {row["symbol"] for row in rows},
                )
            )
            if mode == "empty":
                return None
            if mode == "two_selectors" and as_of.date().isoformat() == DAYS[0]:
                return None
            if mode in {"two", "two_selectors"}:
                first, second = ("CFFEX.IF%1", "CFFEX.IF%2") if selector else (PRIMARY, OTHER)
                return StrategySnapshot(
                    strategy_id,
                    as_of,
                    (
                        StrategyIntent(strategy_id, first, 1, 1, 1, as_of),
                        StrategyIntent(strategy_id, second, 2, -1, 1, as_of),
                    ),
                )
            if mode in {"none", "pending"} and as_of.date().isoformat() == DAYS[1]:
                return None
            if mode == "zero" and as_of.date().isoformat() == DAYS[1]:
                return StrategySnapshot(strategy_id, as_of, ())
            return StrategySnapshot(
                strategy_id,
                as_of,
                (StrategyIntent(strategy_id, self.primary_instrument, 1, 1, 1, as_of),),
            )

    if selector:

        def selection_evidence(self, as_of, view):
            if mode == "two_selectors":
                return {
                    selector: {
                        "selector": selector,
                        "product": "CFFEX.IF",
                        "physical_symbol": symbol,
                    }
                    for selector, symbol in (("CFFEX.IF%1", PRIMARY), ("CFFEX.IF%2", OTHER))
                }
            return {
                self.primary_instrument: {
                    "selector": self.primary_instrument,
                    "product": "CFFEX.IF",
                    "physical_symbol": OTHER
                    if mode == "roll" and as_of.date().isoformat() == DAYS[1]
                    else PRIMARY,
                }
            }

        Child.selection_evidence = selection_evidence

    original_settle = day_engine.settle_day

    def settle(*args, **kwargs):
        if fail:
            raise RuntimeError("injected settlement failure")
        result = original_settle(*args, **kwargs)
        events.append(("settled",))
        return result

    monkeypatch.setattr(day_engine, "settle_day", settle)

    data = make_data()
    trading = [row["day"] for row in data["trading-calendar"] if row["is_trading"]]
    previous = dict(zip(trading[1:], trading[:-1], strict=True))
    for capability in ("future-contract-catalog", "execution-terms"):
        for row in data[capability]:
            if row["day"] in previous:
                stamp = shanghai(previous[row["day"]], "15:00")
                row["timestamp"] = row["known_at"] = stamp
                row["field_known_at"] = dict.fromkeys(row["field_known_at"], stamp)
    for row in data["futures_open"]:
        row["capacity"] = 1 if mode == "pending" else 100
    for row in data["example-bars"]:
        row.update(
            known_at=row["timestamp"],
            late=17,
            availability={"close": row["timestamp"], "late": shanghai(row["day"], "17:30")},
        )
    install_env(tmp_path, monkeypatch, data)
    module = ModuleType("shared_settlement_fixture")
    module.STRATEGIES = {"Child": Child}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    doc = {
        "plugins": [module.__name__, "canonical_fixture"],
        "portfolios": [{"id": "p", "klass": "joseph_alpha.components.EqualWeight"}],
        "accounts": [{"id": "main", "initial_capital": 3_000_000, "fractional_diagnostic": False}],
        "strategies": [
            {
                "id": "s",
                "portfolio": "p",
                "accounts": ["main"],
                "klass": "Child",
                "params": {
                    "products": ["CFFEX.IF"],
                    "primary_instrument": "CFFEX.IF%1" if selector else PRIMARY,
                },
            }
        ],
        "universe": {"plugins": ["futures"], "filters": {"futures": {"min_volume": 1}}},
        "dal": {
            "cache_dir": "cache",
            "sources": canonical_sources("futures_open", exclude=("future-bar-minute",)),
        },
        "trading_sessions": {
            "timezone": "Asia/Shanghai",
            "windows": [{"start": "09:30", "end": "11:30"}, {"start": "13:00", "end": "15:00"}],
        },
        "trading_gateway": {
            "klass": "NaiveBarGateway",
            "params": {
                "fill_timing": "next_open",
                "participation": 1.0,
                "post_close_time": "15:00",
            },
        },
        "session_close": {day: shanghai(day, "15:00") for day in DAYS},
        "settlement_cutoffs": {day: shanghai(day, "17:00") for day in DAYS},
        "decision_cutoffs": {day: shanghai(day, f"{hour}:00") for day in (*DAYS, "2024-12-31")},
    }
    if mode in {"two", "two_selectors"}:
        doc["universe"] = {
            "symbols": [
                {"symbol": symbol}
                for symbol in (("CFFEX.IF%1", "CFFEX.IF%2") if selector else (PRIMARY, OTHER))
            ],
            "allow_duplicate_products": True,
        }
        doc["strategies"][0]["params"] = {}
    path = tmp_path / "batch.yaml"
    path.write_text(yaml.safe_dump(doc))

    def replay():
        run_batch(
            load_config(path, start=DAYS[0], end=DAYS[-1]),
            base_dir=tmp_path / "work",
            output=tmp_path / "out",
            date_source="cli",
        )

    if fail:
        with pytest.raises(BatchError, match="replay failed") as exc:
            replay()
        assert "injected settlement failure" in str(exc.value.__cause__)
        assert not [event for event in events if event[0] == "publish"]
        assert not (tmp_path / "out" / "manifest.json").exists()
        return
    replay()
    assert [event[0] for event in events] == ["settled", "publish", "settled", "publish", "settled"]
    assert all(event[2] == {PRIMARY, OTHER} for event in events if event[0] == "publish")
    assert [event[1] for event in events if event[0] == "publish"] == [
        datetime.fromisoformat(shanghai(day, f"{hour}:00")).astimezone(ZoneInfo("Asia/Shanghai"))
        for day in DAYS[:2]
    ]
    output = read_results(tmp_path / "out")
    instance = output.instances["p"]
    tables = instance.tables
    fills = tables["fills"].to_pylist()
    if mode == "empty":
        assert not fills and not tables["orders"].to_pylist()
        return
    if mode in {"two", "two_selectors"}:
        assert {(r["symbol"], r["side"]) for r in fills} == {(PRIMARY, "BUY"), (OTHER, "SELL")}
        positions = tables["positions"].to_pylist()
        assert {r["symbol"] for r in positions if r["trading_date"].isoformat() == DAYS[2]} == {
            PRIMARY,
            OTHER,
        }
        fill_day = DAYS[2] if mode == "two_selectors" else DAYS[1]
        assert all(r["trading_date"].isoformat() == fill_day for r in fills)
        if mode == "two_selectors":
            warnings = instance.summary["warnings"]
            warning = next(w for w in warnings if w["code"] == "window_end_open_positions")
            assert {p["symbol"] for p in warning["positions"]} == {PRIMARY, OTHER}
            daily = tables["daily"].to_pylist()
            account = output.run["account_daily"][-1]
            assert account["trading_date"] == DAYS[2]
            assert account["equity"] == daily[-1]["equity"] == instance.summary["terminal_equity"]
            assert account["margin"] == daily[-1]["account_margin"]
            assert account["available"] == pytest.approx(account["equity"] - account["margin"])
        return
    if mode == "roll":
        assert [(r["symbol"], r["offset"]) for r in fills] == [
            (PRIMARY, "OPEN"),
            (PRIMARY, "CLOSE"),
            (OTHER, "OPEN"),
        ]
        return
    assert any(
        row["symbol"] == PRIMARY
        and row["offset"] == "OPEN"
        and row["trading_date"].isoformat() == DAYS[1]
        for row in fills
    )
    exits = [
        row
        for row in fills
        if row["symbol"] == PRIMARY
        and row["offset"] == "CLOSE"
        and row["trading_date"].isoformat() == DAYS[2]
    ]
    positions = tables["positions"].to_pylist()
    orders = tables["orders"].to_pylist()
    decisions = tables["decisions"].to_pylist()
    if mode == "none":
        assert not exits
        assert [(r["trading_date"].isoformat(), r["quantity"]) for r in positions] == [
            (DAYS[1], 3),
            (DAYS[2], 3),
        ]
        assert len(orders) == 1 and orders[0]["status"] == "FILLED"
    elif mode == "zero":
        assert decisions[-1]["weight"] == 0
        assert exits
        assert all(r["trading_date"].isoformat() != DAYS[2] for r in positions)
        assert any(r["offset"] == "CLOSE" and r["status"] == "FILLED" for r in orders)
    elif mode == "pending":
        assert not exits
        assert len(orders) == 1 and orders[0]["quantity"] == 3
        assert orders[0]["filled_quantity"] == 1
        assert orders[0]["status"] == "CANCELLED" and orders[0]["reason"] == "participation"
        assert [(r["trading_date"].isoformat(), r["quantity"]) for r in positions] == [
            (DAYS[1], 1),
            (DAYS[2], 1),
        ]


@pytest.mark.parametrize("selector", [False, True], ids=["fixed", "selector"])
@pytest.mark.parametrize("hour", [17, 18])
def test_host_publishes_after_settlement_and_executes_next_open(
    tmp_path, monkeypatch, hour, selector
):
    _run(tmp_path, monkeypatch, hour=hour, selector=selector)


def test_empty_publication_preserves_held_position(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, hour=18, selector=False, mode="none")


def test_zero_target_exits_held_position(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, hour=18, selector=False, mode="zero")


def test_failed_settlement_never_publishes(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, hour=18, selector=False, fail=True)


def test_empty_publication_preserves_partially_filled_position(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, hour=18, selector=False, mode="pending")


@pytest.mark.parametrize("selector", [False, True], ids=["fixed", "selector"])
def test_no_targets_from_flat_still_observes_each_decision(tmp_path, monkeypatch, selector):
    _run(tmp_path, monkeypatch, hour=17, selector=selector, mode="empty")


def test_selector_roll_admits_only_new_valuation_then_exits_before_entry(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, hour=18, selector=True, mode="roll")


def test_same_product_fixed_legs_remain_separate_across_sessions(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, hour=18, selector=False, mode="two")


def test_same_product_selectors_remain_owned_on_terminal_day(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, hour=18, selector=True, mode="two_selectors")
