"""Synthetic acceptance for futures selector and composite replay contracts; no vendor calls."""

from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest
from joseph_alpha._composite_strategy import CompositeWeightStrategy
from joseph_dal import CoverageCell
from joseph_dal.row_provider import RowFetchResult
from joseph_dal.row_registration import register_row_provider
from joseph_dal.schemas import default_registry
from joseph_dal.universe_filter import NormalNull, Resolved, activate_filters
from test_batch_futures_v2 import (
    BAR,
    CAT,
    _merge_receipt_roles,
    _write_bundle,
    sample_row,
    sample_spec,
    shanghai,
    stamped,
)
from test_fixed_composite import (
    CUTOFF,
    DAY,
    PREV,
    _canonical_rows,
    _execute,
    _replay,
    _SelectorPlugin,
)

from joseph_mini.batch import BatchError
from joseph_mini.batch_admission import AdmissionState
from joseph_mini.batch_config import DalConfig
from joseph_mini.batch_weight_replay import _admit_selector_inputs
from joseph_mini.futures_inputs import FuturesInputs
from joseph_mini.futures_plan import FuturesDayPlanner
from joseph_mini.portfolio import EpisodeSizing
from joseph_mini.weight_types import WeightDecision

NEXT_DAY = date(2025, 1, 3)


def _selector_env(tmp_path, *, drop_second=False, late_oi=False, conflict=False):
    days = (date(2024, 12, 27), date(2024, 12, 30), PREV, DAY)
    symbols = ("CFFEX.IF2502", "CFFEX.IF2503")

    def cat_key(row):
        return CoverageCell(CAT, date.fromisoformat(str(row["day"])), row["product"])

    def cat_fetch(cells):
        out = []
        evidence = {}
        for cell in cells:
            for symbol in symbols:
                if drop_second and symbol == "CFFEX.IF2503":
                    continue
                row, stamp = sample_row(CAT, cell.day, symbol)
                row["maturity_date"] = (
                    date(2025, 2, 21) if symbol.endswith("2502") else date(2025, 3, 21)
                )
                row = stamped(row, cell.day, symbol, cell.symbol, stamp)
                if conflict and symbol == "CFFEX.IF2503":
                    out.append(dict(row, maturity_date=date(2025, 4, 1)))
                out.append(row)
            evidence[cell] = datetime.fromisoformat(shanghai(cell.day.isoformat(), "09:00"))
        return RowFetchResult(out, completeness=evidence)

    def bar_key(row):
        return CoverageCell(BAR, date.fromisoformat(str(row["day"])), row["symbol"])

    def bar_fetch(cells):
        out = []
        for cell in cells:
            if cell.symbol not in symbols:
                continue
            row, stamp = sample_row(BAR, cell.day, cell.symbol)
            row["open_interest"] = 5000.0 if cell.symbol == "CFFEX.IF2503" else 1000.0
            if late_oi and cell.day == PREV:
                stamp = datetime.fromisoformat(shanghai(DAY.isoformat(), "10:00"))
            out.append(stamped(row, cell.day, cell.symbol, cell.symbol, stamp))
        return RowFetchResult(out)

    cat_spec = sample_spec("ma-cat", CAT, cat_key, cat_fetch)
    bar_spec = sample_spec("ma-bar", BAR, bar_key, bar_fetch)
    registered = {
        spec.provider_id: register_row_provider(spec, registry=default_registry())
        for spec in (cat_spec, bar_spec)
    }
    sources = {CAT: ["ma-cat"], BAR: ["ma-bar"]}
    seed_dal = DalConfig.model_validate(
        {"sources": sources, "cache_dir": str(tmp_path / "seed-cache")}
    )
    seed_state = AdmissionState(
        config=SimpleNamespace(dal=seed_dal),
        providers=registered,
        base_dir=tmp_path,
        cache_dir=seed_dal.cache_dir,
        manifests={},
    )
    cat_cells = {CoverageCell(CAT, d, "CFFEX.IF") for d in days}
    bar_cells = {CoverageCell(BAR, d, s) for d in days for s in symbols}
    seed_result = seed_state._admit_raw(
        {
            CAT: sorted(cat_cells, key=lambda c: (c.day, c.symbol or "")),
            BAR: sorted(bar_cells, key=lambda c: (c.day, c.symbol or "")),
        },
        tmp_path / "seed-work",
    )
    roles = {
        cap: _merge_receipt_roles([c.result.manifest for c in window.candidates])
        for cap, window in seed_result.windows.items()
    }
    _ref, manifest_ref = _write_bundle(tmp_path / "selector-bundle.json", roles)
    manifest_dal = DalConfig.model_validate({"sources": sources, "manifest": manifest_ref})
    state = AdmissionState(
        config=SimpleNamespace(dal=manifest_dal),
        providers=registered,
        base_dir=tmp_path,
        cache_dir=None,
        manifests={},
    )
    return state, activate_filters(["futures"]), days


def _resolve_selector(state, plugins, selector, days, tmp_path):
    formal, previous = days[3], days[2]
    cutoff = datetime.fromisoformat(shanghai(formal.isoformat(), "09:35"))
    plugin, inputs, options, _ = _admit_selector_inputs(
        selector,
        day=formal,
        previous_day=previous,
        cutoff=cutoff,
        config=SimpleNamespace(filters=SimpleNamespace(filters={})),
        instance_id="s1",
        universe_plugins=plugins,
        admission_cache=state,
        work_dir=tmp_path / f"sel-{selector[-2:]}",
        cache=None,
        manifests={},
        calendar=list(days),
        expiry_schedule={},
        provenance=[],
    )
    return plugin.resolve(
        formal, previous, {**inputs, "cutoff": cutoff}, selector, "s1", dict(options)
    )


def test_distinct_selectors_resolve_and_trade_on_one_budget():
    replay = _replay()
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF%1", _SelectorPlugin({"CFFEX.IF%1": "CFFEX.IF2502"}), {}, {}
    )
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF%2", _SelectorPlugin({"CFFEX.IF%2": "CFFEX.IF2503"}), {}, {}
    )
    plan = replay.plan(
        DAY,
        [
            WeightDecision(
                CUTOFF,
                (),
                (
                    {"signal": "one", "as_of": CUTOFF, "selector": "CFFEX.IF%1", "weight": 0.3},
                    {"signal": "two", "as_of": CUTOFF, "selector": "CFFEX.IF%2", "weight": 0.2},
                ),
            )
        ],
        (),
    )
    assert {r["selector"] for e in replay.universe for r in e["receipts"]} == {
        "CFFEX.IF%1",
        "CFFEX.IF%2",
    }
    assert all(r["input_identities"] for e in replay.universe for r in e["receipts"])
    _engine, result = _execute(plan)
    assert {"CFFEX.IF2502", "CFFEX.IF2503"} <= {f.symbol for f in result.fills}
    assert all(p.margin <= 3_000_000 for p in result.positions)


def test_same_contract_aliases_merge_once():
    replay = _replay()
    plugin = _SelectorPlugin({"CFFEX.IF%1": "CFFEX.IF2502", "CFFEX.IF@1": "CFFEX.IF2502"})
    for selector in ("CFFEX.IF%1", "CFFEX.IF@1"):
        replay.inputs.prepare_snapshot(DAY, PREV, CUTOFF, selector, plugin, {}, {})
    plan = replay.plan(
        DAY,
        [
            WeightDecision(
                CUTOFF,
                (),
                (
                    {"signal": "a", "as_of": CUTOFF, "selector": "CFFEX.IF%1", "weight": 0.3},
                    {"signal": "b", "as_of": CUTOFF, "selector": "CFFEX.IF@1", "weight": -0.1},
                ),
            )
        ],
        (),
    )
    assert [item[0] for item in plan.opportunities] == ["CFFEX.IF2502"]
    _engine, result = _execute(plan)
    entries = [f for f in result.fills if f.offset == "OPEN"]
    assert len(entries) == 1 and entries[0].symbol == "CFFEX.IF2502"


def test_missing_rank_does_not_reuse_first(tmp_path):
    state, plugins, days = _selector_env(tmp_path, drop_second=True)
    first = _resolve_selector(state, plugins, "CFFEX.IF%1", days, tmp_path)
    second = _resolve_selector(state, plugins, "CFFEX.IF%2", days, tmp_path)
    assert isinstance(first, Resolved) and first.contract == "CFFEX.IF2502"
    assert isinstance(second, NormalNull) and second.reason == "requested rank unavailable"

    replay = _replay()
    snapshot = replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF%2", _StubResultPlugin(second), {}, {}
    )
    assert snapshot.contract is None


class _StubResultPlugin:
    def __init__(self, result):
        self.result = result

    def resolve(self, *args):
        return self.result


@pytest.mark.parametrize("kind", ["late", "conflict"])
def test_late_or_conflicting_selector_data_is_rejected(tmp_path, kind):
    if kind == "late":
        state, plugins, days = _selector_env(tmp_path, late_oi=True)
        with pytest.raises(BatchError, match="point-in-time validation failed"):
            _resolve_selector(state, plugins, "CFFEX.IF%1", days, tmp_path)
    else:
        state, plugins, days = _selector_env(tmp_path, conflict=True)
        with pytest.raises(BatchError, match="Universe catalog or daily input admission failed"):
            _resolve_selector(state, plugins, "CFFEX.IF%1", days, tmp_path)
    assert not (tmp_path / "out").exists()


def test_selector_roll_charges_each_executed_leg_once():
    from cost_stub import Costs
    from gateway_stub import gateway_engine

    data = _canonical_rows()
    selector = "CFFEX.IF%1"
    replay = FuturesDayPlanner(
        FuturesInputs(("CFFEX.IF",), "Asia/Shanghai", "s1", instance="s1"),
        EpisodeSizing(3000000),
        CompositeWeightStrategy(),
    )
    replay.allocation.share(1)
    bars = replay.inputs.load(data, [DAY, NEXT_DAY])
    replay.inputs.retain_bar_window(DAY, 0, [DAY, NEXT_DAY], bars)
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, selector, _SelectorPlugin({selector: "CFFEX.IF2502"}), {}, {}
    )
    first = replay.plan(
        DAY,
        [
            WeightDecision(
                CUTOFF,
                (),
                ({"signal": "one", "as_of": CUTOFF, "selector": selector, "weight": 0.3},),
            )
        ],
        (),
    )
    engine = gateway_engine(
        initial_capital=3_000_000,
        multiplier=300,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.0001, multiplier=300),
    )
    result1 = engine.replay_target_day(
        trading_date=DAY,
        opportunities=first.opportunities,
        settlement_price=first.settlement_price,
        settlement_timestamp=first.settlement_timestamp,
        margin_rates=first.margin_rates,
    )
    next_cutoff = CUTOFF + timedelta(days=1)
    minute_rows = _canonical_rows()["future-bar-minute"]
    bars = replay.inputs.load_bars(minute_rows)
    replay.inputs.retain_bar_window(NEXT_DAY, 0, [DAY, NEXT_DAY], bars)
    replay.inputs.prepare_snapshot(
        NEXT_DAY, DAY, next_cutoff, selector, _SelectorPlugin({selector: "CFFEX.IF2503"}), {}, {}
    )
    second = replay.plan(
        NEXT_DAY,
        [
            WeightDecision(
                next_cutoff,
                (),
                ({"signal": "one", "as_of": next_cutoff, "selector": selector, "weight": 0.3},),
            )
        ],
        result1.positions,
    )
    result2 = engine.replay_target_day(
        trading_date=NEXT_DAY,
        opportunities=second.opportunities,
        settlement_price=second.settlement_price,
        settlement_timestamp=second.settlement_timestamp,
        margin_rates=second.margin_rates,
    )
    assert [(f.symbol, f.offset) for f in result2.fills] == [
        ("CFFEX.IF2502", "CLOSE"),
        ("CFFEX.IF2503", "OPEN"),
    ]
    for fill in (*result1.fills, *result2.fills):
        assert fill.fee == pytest.approx(fill.fill_price * fill.fill_quantity * 300 * 0.0001)
    assert sum(f.fee for f in result2.fills) == pytest.approx(180)


def test_first_decision_retains_both_contract_sizes_after_price_change():
    data = _canonical_rows()
    late_stamp = shanghai(DAY.isoformat(), "15:00")
    for row in data["future-bar-minute"]:
        if row["timestamp"] == late_stamp:
            row.update(open=3300.0, high=3300.0, low=3300.0, close=3300.0)
    replay = _replay(data=data)
    for selector, contract in (("CFFEX.IF%1", "CFFEX.IF2502"), ("CFFEX.IF%2", "CFFEX.IF2503")):
        replay.inputs.prepare_snapshot(
            DAY, PREV, CUTOFF, selector, _SelectorPlugin({selector: contract}), {}, {}
        )
    stamp2 = datetime.fromisoformat(late_stamp)

    def decision(stamp):
        return WeightDecision(
            stamp,
            (),
            (
                {"signal": "one", "as_of": stamp, "selector": "CFFEX.IF%1", "weight": 0.3},
                {"signal": "two", "as_of": stamp, "selector": "CFFEX.IF%2", "weight": 0.2},
            ),
        )

    plan = replay.plan(DAY, [decision(CUTOFF), decision(stamp2)], ())
    assert [item[1] for item in plan.opportunities] == pytest.approx([1, 2 / 3, 1, 2 / 3])
