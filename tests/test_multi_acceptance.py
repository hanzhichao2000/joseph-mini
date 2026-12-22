"""Synthetic acceptance for the multi-selector Batch contract; no vendor calls."""

from datetime import date

import pytest
import yaml
from joseph_alpha._composite_strategy import CompositeWeightStrategy
from test_batch_universe_wiring import (
    _activate_selector_fixture,
    _selector_config,
    _selector_data_with_null_on,
)
from test_batch_weights import env_builder, run


def configured(tmp_path, monkeypatch, second, data=None):
    import weight_stub
    from joseph_dal.futures_universe import FuturesUniverseFilter

    _activate_selector_fixture(monkeypatch)
    data = data if data is not None else _selector_data_with_null_on(None)
    cfg = _selector_config(env_builder(tmp_path, monkeypatch), data)
    config = yaml.safe_load(cfg.read_text())
    config["strategies"][0]["params"]["additional_instruments"] = [second]
    config["accounts"][0]["initial_capital"] = 3_000_000
    cfg.write_text(yaml.safe_dump(config))
    original = weight_stub.WeightStub.__init__

    def init(self, primary_instrument, additional_instruments, **kw):
        original(self, primary_instrument=primary_instrument, **kw)
        self.additional_instruments = tuple(additional_instruments)

    monkeypatch.setattr(weight_stub.WeightStub, "__init__", init)

    def decide(self, as_of, view):
        original_weights = self.decide(as_of, view)
        if not original_weights:
            return []
        duplicate = dict(self.decisions[-1])
        duplicate["decision_id"] = (
            f"{duplicate['trading_date'].isoformat()}#{sum(r['trading_date'] == duplicate['trading_date'] for r in self.decisions)}"
        )
        self.decisions.append(duplicate)
        return [
            {
                "signal": "one",
                "as_of": as_of,
                "selector": self.primary_instrument,
                "weight": 0.3,
            },
            {
                "signal": "two",
                "as_of": as_of,
                "selector": self.additional_instruments[0],
                "weight": 0.2,
            },
        ]

    monkeypatch.setattr(weight_stub.WeightStub, "decide_composite", decide, raising=False)
    monkeypatch.setattr(
        weight_stub.WeightStub,
        "build_composite_targets",
        CompositeWeightStrategy.build_composite_targets,
        raising=False,
    )
    called = []
    old = FuturesUniverseFilter.resolve

    def recording(self, day, previous_day, inputs, selector, instance, config):
        result = old(self, day, previous_day, inputs, selector, instance, config)
        called.append((selector, result))
        return result

    monkeypatch.setattr(FuturesUniverseFilter, "resolve", recording)
    return cfg, called


def test_distinct_selectors_resolve_and_trade_on_one_budget(tmp_path, monkeypatch):
    from joseph_dal.universe_filter import Resolved

    cfg, calls = configured(tmp_path, monkeypatch, "CFFEX.IF%2")
    result = run(tmp_path, cfg)
    first_day = [(name, x) for name, x in calls if x.receipt.day == date(2025, 1, 2)]
    assert {n for n, _ in first_day} == {"CFFEX.IF%1", "CFFEX.IF%2"}
    assert all(isinstance(v, Resolved) and v.receipt.input_identities for _, v in first_day)
    assert len({v.contract for _, v in first_day}) == 2
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    assert {"CFFEX.IF2502", "CFFEX.IF2503"} <= {f["symbol"] for f in fills}
    daily = result.instances["strategy-1"].tables["daily"].to_pylist()
    assert all(row["account_margin"] <= row["equity"] for row in daily)


def test_same_contract_aliases_merge_once(tmp_path, monkeypatch):
    cfg, calls = configured(tmp_path, monkeypatch, "CFFEX.IF@1")
    result = run(tmp_path, cfg)
    first_day = [v for _, v in calls if v.receipt.day == date(2025, 1, 2)]
    assert len(first_day) == 2 and first_day[0].contract == first_day[1].contract
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    entries = [f for f in fills if f["trading_date"] == date(2025, 1, 2) and f["offset"] == "OPEN"]
    assert len(entries) == 1


def test_missing_rank_does_not_reuse_first(tmp_path, monkeypatch):
    data = _selector_data_with_null_on(None)
    for cap in ("future-contract-catalog", "contract-observation"):
        data[cap] = [r for r in data[cap] if r["symbol"] != "CFFEX.IF2503"]
    cfg, calls = configured(tmp_path, monkeypatch, "CFFEX.IF%2", data)
    with pytest.raises(ValueError):
        run(tmp_path, cfg)
    assert any(
        n == "CFFEX.IF%2" and getattr(v, "reason", None) == "requested rank unavailable"
        for n, v in calls
    )


@pytest.mark.parametrize("kind", ["late", "conflict"])
def test_late_or_conflicting_selector_data_is_rejected(tmp_path, monkeypatch, kind):
    from joseph_dal.universe_filter import DataError

    data = _selector_data_with_null_on(None)
    if kind == "late":
        data["contract-observation"][0]["open_interest"]["known_at"] = "2025-01-02T15:00:00+00:00"
    else:
        original = data["future-contract-catalog"][0]
        data["future-contract-catalog"].append(dict(original, maturity_date="2025-03-21"))
    cfg, calls = configured(tmp_path, monkeypatch, "CFFEX.IF%2", data)
    with pytest.raises(ValueError) as error:
        run(tmp_path, cfg)
    if kind == "late":
        assert any(isinstance(value, DataError) for _, value in calls)
    else:
        assert "Universe catalog or observation admission failed" in str(error.value)
    assert not (tmp_path / "out" / "run.json").exists()


def test_selector_roll_charges_each_executed_leg_once(tmp_path, monkeypatch):
    data = _selector_data_with_null_on(None)
    for row in data["contract-observation"]:
        if row["day"] == "2025-01-02":
            row["open_interest"]["value"] = 3000 if row["symbol"] == "CFFEX.IF2503" else 1000
    cfg, _calls = configured(tmp_path, monkeypatch, "CFFEX.IF@1", data)
    result = run(tmp_path, cfg)
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    roll = [f for f in fills if f["trading_date"] == date(2025, 1, 3)]
    assert any(f["symbol"] == "CFFEX.IF2502" and f["offset"].startswith("CLOSE") for f in roll)
    assert any(f["symbol"] == "CFFEX.IF2503" and f["offset"] == "OPEN" for f in roll)
    assert all(
        f["fee"] == pytest.approx(f["fill_price"] * f["fill_quantity"] * 300 * 0.0001)
        for f in fills
    )
    daily = result.instances["strategy-1"].tables["daily"].to_pylist()
    for row in daily:
        assert row["fees"] == pytest.approx(
            sum(f["fee"] for f in fills if f["trading_date"] == row["trading_date"])
        )


def test_first_decision_retains_both_contract_sizes_after_price_change(tmp_path, monkeypatch):
    data = _selector_data_with_null_on(None)
    for row in data["future-bar-minute"]:
        if row["day"] == "2025-01-02" and "T07:00" in row["timestamp"]:
            row.update(open=3300.0, high=3300.0, low=3300.0, close=3300.0)
    cfg, _ = configured(tmp_path, monkeypatch, "CFFEX.IF%2", data)
    result = run(tmp_path, cfg)
    orders = result.instances["strategy-1"].tables["allocations"].to_pylist()
    first = [r["requested_quantity"] for r in orders if r["trading_date"] == date(2025, 1, 2)]
    assert first == pytest.approx([1, 2 / 3, 1, 2 / 3])
