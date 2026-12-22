import pytest
from joseph_alpha._composite_strategy import CompositeWeightStrategy
from test_batch_universe_wiring import (
    _activate_selector_fixture,
    _selector_config,
    _selector_data_with_null_on,
)
from test_batch_weights import env_builder, run


def install_composite(monkeypatch, first="CFFEX.IF%1", second="CFFEX.IF%2"):
    import weight_stub

    def decide_composite(self, stamp, view):
        weights = self.decide(stamp, view)
        if not weights:
            return []
        row = dict(self.decisions[-1])
        row["decision_id"] = (
            row["decision_id"].split("#")[0]
            + "#"
            + str(sum(item["trading_date"] == row["trading_date"] for item in self.decisions))
        )
        self.decisions.append(row)
        return [
            {"signal": "first", "as_of": stamp, "selector": first, "weight": 0.3},
            {"signal": "second", "as_of": stamp, "selector": second, "weight": 0.2},
        ]

    monkeypatch.setattr(weight_stub.WeightStub, "decide_composite", decide_composite, raising=False)
    monkeypatch.setattr(
        weight_stub.WeightStub,
        "build_composite_targets",
        CompositeWeightStrategy.build_composite_targets,
        raising=False,
    )
    monkeypatch.setattr(
        weight_stub.WeightStub, "additional_instruments", ("CFFEX.IF%2",), raising=False
    )


def test_actual_batch_resolves_two_selectors_and_keeps_one_account(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    install_composite(monkeypatch)
    path = _selector_config(build, _selector_data_with_null_on(None))
    result = run(tmp_path, path)
    entries = result.run["strategies"][0]["universe"]
    assert {entry["contract"] for entry in entries} == {"CFFEX.IF2502", "CFFEX.IF2503"}
    assert {receipt["selector"] for entry in entries for receipt in entry["receipts"]} == {
        "CFFEX.IF%1",
        "CFFEX.IF%2",
    }
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    assert {fill["symbol"] for fill in fills} == {"CFFEX.IF2502", "CFFEX.IF2503"}
    assert len(result.run["account_daily"]) == 2
    assert [row["fees"] for row in result.run["account_daily"]] == pytest.approx([150, 150])
    assert [row["equity"] for row in result.run["account_daily"]] == pytest.approx(
        [2_999_850, 2_999_700]
    )
    assert sorted(
        (fill["symbol"], fill["fill_quantity"], fill["fee"])
        for fill in fills
        if fill["offset"] == "OPEN"
    ) == [("CFFEX.IF2502", 1, 90), ("CFFEX.IF2503", pytest.approx(2 / 3), 60)]


def test_snapshot_set_is_rolled_back_if_second_resolution_fails(tmp_path, monkeypatch):
    from joseph_mini.weights import WeightReplay, WeightStrategyError

    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    install_composite(monkeypatch)
    path = _selector_config(build, _selector_data_with_null_on(None))
    saved = []
    original = WeightReplay.prepare_snapshot

    def broken(self, day, previous_day, cutoff, selector, plugin, inputs, config):
        saved.append(self)
        if selector.endswith("%2"):
            raise WeightStrategyError("synthetic second selector failure")
        return original(self, day, previous_day, cutoff, selector, plugin, inputs, config)

    monkeypatch.setattr(WeightReplay, "prepare_snapshot", broken)
    with pytest.raises(Exception, match="synthetic second selector failure"):
        run(tmp_path, path)
    assert saved and not saved[0]._daily_snapshots and not saved[0]._selector_snapshots


@pytest.mark.parametrize(
    ("first", "second", "same_contract"),
    [
        ("SHFE.rb%1", "SHFE.rb*1", True),
        ("SHFE.rb@1", "SHFE.rb*1", False),
        ("SHFE.rb2503", "SHFE.rb*1", True),
        ("SHFE.rb2502", "SHFE.rb2503", False),
    ],
)
def test_explicit_duplicate_products_resolve_and_net(
    tmp_path, monkeypatch, first, second, same_contract
):
    import yaml
    from test_batch_universe_wiring import _shfe_selector_data

    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    install_composite(monkeypatch, first, second)
    data = _shfe_selector_data()
    path = _selector_config(build, data)
    config = yaml.safe_load(path.read_text())
    config["strategies"][0]["params"] = {}
    config["accounts"][0]["fractional_diagnostic"] = False
    config["accounts"][0]["initial_capital"] = 9_000_000
    config["universe"] = {
        "allow_duplicate_products": True,
        "symbols": [{"symbol": first}, {"symbol": second}],
    }
    path.write_text(yaml.safe_dump(config))
    result = run(tmp_path, path)
    entries = result.run["strategies"][0]["universe"]
    assert {r["selector"] for e in entries for r in e["receipts"]} == {first, second}
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    opened = [f for f in fills if f["offset"] == "OPEN"]
    expected = {"SHFE.rb2503"} if same_contract else {"SHFE.rb2502", "SHFE.rb2503"}
    assert {f["symbol"] for f in opened} == expected
    assert len(opened) == len(expected)
    expected_quantities = (
        {"SHFE.rb2503": 5} if same_contract else {"SHFE.rb2502": 3, "SHFE.rb2503": 2}
    )
    assert {f["symbol"]: f["fill_quantity"] for f in opened} == expected_quantities
    assert sum(f["fee"] for f in opened) == pytest.approx(450)
