import json

import pytest
from joseph_alpha._composite_strategy import CompositeWeightStrategy
from test_batch_universe_wiring import (
    _activate_selector_fixture,
    _selector_config,
    _selector_data_with_null_on,
)
from test_batch_weights import env_builder, run


def configure(tmp_path, monkeypatch, contract, data=None):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    import weight_stub

    monkeypatch.setattr(
        weight_stub.WeightStub, "additional_instruments", (contract,), raising=False
    )

    def decide(self, stamp, view):
        result = self.decide(stamp, view)
        if not result:
            return []
        record = dict(self.decisions[-1])
        record["decision_id"] = (
            f"{record['trading_date'].isoformat()}#{sum(r['trading_date'] == record['trading_date'] for r in self.decisions)}"
        )
        self.decisions.append(record)
        return [
            {"signal": "dynamic", "as_of": stamp, "selector": "CFFEX.IF%1", "weight": 0.3},
            {"signal": "fixed", "as_of": stamp, "selector": contract, "weight": 0.2},
        ]

    monkeypatch.setattr(weight_stub.WeightStub, "decide_composite", decide, raising=False)
    monkeypatch.setattr(
        weight_stub.WeightStub,
        "build_composite_targets",
        CompositeWeightStrategy.build_composite_targets,
        raising=False,
    )
    return _selector_config(build, data if data is not None else _selector_data_with_null_on(None))


@pytest.mark.parametrize(("contract", "expected_count"), [("CFFEX.IF2502", 1), ("CFFEX.IF2503", 2)])
def test_fixed_and_dynamic_bind_to_admitted_catalog(
    tmp_path, monkeypatch, contract, expected_count
):
    result = run(tmp_path, configure(tmp_path, monkeypatch, contract))
    entries = [
        r
        for r in result.run["strategies"][0]["universe"]
        if r["day"] == "2025-01-02" and r["index"] < 2
    ]
    assert len(entries) == expected_count
    assert contract in {r["contract"] for r in entries}
    receipts = [
        receipt
        for entry in entries
        for receipt in entry["receipts"]
        if receipt["selector"] == contract
    ]
    assert receipts and all(receipt["input_identities"] for receipt in receipts)


@pytest.mark.parametrize("case", ["missing", "expired", "late", "conflict"])
def test_fixed_requires_current_unambiguous_catalog_evidence(tmp_path, monkeypatch, case):
    from joseph_mini.batch import BatchError

    data = _selector_data_with_null_on(None)
    if case == "missing":
        data["future-contract-catalog"] = [
            r for r in data["future-contract-catalog"] if r["symbol"] != "CFFEX.IF2503"
        ]
        data["contract-observation"] = [
            r for r in data["contract-observation"] if r["symbol"] != "CFFEX.IF2503"
        ]
    elif case == "expired":
        for row in data["future-contract-catalog"]:
            if row["symbol"] == "CFFEX.IF2503":
                row["maturity_date"] = "2025-01-01"
    elif case == "late":
        for row in data["future-contract-catalog"]:
            if row["symbol"] == "CFFEX.IF2503":
                row["field_known_at"]["product"] = "2025-01-02T02:00:00+00:00"
    else:
        row = next(r for r in data["future-contract-catalog"] if r["symbol"] == "CFFEX.IF2503")
        data["future-contract-catalog"].append({**row, "product": "CFFEX.OTHER"})
    with pytest.raises(BatchError):
        run(tmp_path, configure(tmp_path, monkeypatch, "CFFEX.IF2503", data))
    assert not (tmp_path / "out" / "run.json").exists()


def test_fixed_primary_uses_catalog_from_explicit_additional_selector(tmp_path, monkeypatch):
    import weight_stub
    import yaml

    cfg = configure(tmp_path, monkeypatch, "CFFEX.IF2503")
    raw = yaml.safe_load(cfg.read_text())
    raw["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF2503"
    cfg.write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(weight_stub.WeightStub, "additional_instruments", ("CFFEX.IF%1",))
    result = run(tmp_path, cfg)
    assert {row["contract"] for row in result.run["strategies"][0]["universe"]} == {
        "CFFEX.IF2502",
        "CFFEX.IF2503",
    }


def test_fixed_and_resolved_contract_products_must_agree(tmp_path, monkeypatch):
    from joseph_mini.batch import BatchError

    data = _selector_data_with_null_on(None)
    for row in data["future-bar"]:
        if row["symbol"] == "CFFEX.IF2503":
            row["product"] = "OTHER"
    with pytest.raises(BatchError):
        run(tmp_path, configure(tmp_path, monkeypatch, "CFFEX.IF2503", data))
    assert not (tmp_path / "out" / "run.json").exists()


def test_fixed_requires_scoped_verified_catalog():
    from datetime import UTC, date, datetime

    from joseph_mini.weights import WeightStrategyError, _fixed_catalog_receipt

    with pytest.raises(WeightStrategyError, match="catalog"):
        _fixed_catalog_receipt(
            "CFFEX.IF2502",
            date(2025, 1, 2),
            date(2024, 12, 31),
            datetime(2025, 1, 2, tzinfo=UTC),
            "instance",
            [],
        )


@pytest.mark.parametrize("mode", ["window", "pinned"])
def test_fixed_leg_uses_verified_catalog_in_fixed_input_modes(tmp_path, monkeypatch, mode):
    import yaml
    from test_window_pinned_multi import build_case

    path, _calls, _entered = build_case(tmp_path, monkeypatch, mode, False)
    cfg = yaml.safe_load(path.read_text())
    cfg["strategies"][0]["params"]["additional_instruments"] = ["CFFEX.IF2503"]
    path.write_text(yaml.safe_dump(cfg))
    result = run(tmp_path, path, "target")
    assert {item["contract"] for item in result.run["strategies"][0]["universe"]} == {
        "CFFEX.IF2502",
        "CFFEX.IF2503",
    }


def configure_fixed_only(tmp_path, monkeypatch, products=("CFFEX.IF",)):
    import weight_stub
    import yaml

    path = configure(tmp_path, monkeypatch, "CFFEX.IF2503")
    raw = yaml.safe_load(path.read_text())
    raw["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF2502"
    path.write_text(yaml.safe_dump(raw))
    # Fixed-contract execution costs are bound after a T-dated catalog listing check.
    data_path = tmp_path / "rows.json"
    data = json.loads(data_path.read_text())
    for row in list(data["future-contract-catalog"]):
        if row["day"] == "2025-01-02":
            t_row = dict(row, day="2025-01-03")
            t_row["field_known_at"] = dict(row["field_known_at"])
            data["future-contract-catalog"].append(t_row)
    data_path.write_text(json.dumps(data))
    if products is not None:
        monkeypatch.setattr(weight_stub.WeightStub, "catalog_products", products, raising=False)

    def decide(self, stamp, view):
        if not self.decide(stamp, view):
            return []
        item = dict(self.decisions[-1])
        item["decision_id"] = (
            f"{item['trading_date'].isoformat()}#{sum(r['trading_date'] == item['trading_date'] for r in self.decisions)}"
        )
        self.decisions.append(item)
        return [
            {"signal": "a", "as_of": stamp, "selector": "CFFEX.IF2502", "weight": 0.3},
            {"signal": "b", "as_of": stamp, "selector": "CFFEX.IF2503", "weight": 0.2},
        ]

    monkeypatch.setattr(weight_stub.WeightStub, "decide_composite", decide)
    return path


def test_two_fixed_legs_with_explicit_catalog_scope_share_budget(tmp_path, monkeypatch):
    result = run(tmp_path, configure_fixed_only(tmp_path, monkeypatch))
    rows = result.instances["strategy-1"].tables["fills"].to_pylist()
    assert {r["symbol"] for r in rows if r["offset"] == "OPEN"} == {"CFFEX.IF2502", "CFFEX.IF2503"}
    assert result.run["account_daily"][0]["fees"] == pytest.approx(150)
    assert result.run["account_daily"][0]["equity"] == pytest.approx(2_999_850)


def test_fixed_only_short_scope_without_explicit_catalog_fails(tmp_path, monkeypatch):
    from joseph_mini.batch import BatchError

    with pytest.raises(BatchError):
        run(tmp_path, configure_fixed_only(tmp_path, monkeypatch, products=None))
    assert not (tmp_path / "out" / "run.json").exists()


def test_complete_strategy_products_provide_catalog_scope_without_extra_declaration(
    tmp_path, monkeypatch
):
    import json

    import yaml

    path = configure_fixed_only(tmp_path, monkeypatch, products=None)
    config = yaml.safe_load(path.read_text())
    config["strategies"][0]["params"]["products"] = ["CFFEX.IF"]
    path.write_text(yaml.safe_dump(config))
    data_path = tmp_path / "rows.json"
    data = json.loads(data_path.read_text())
    for capability in ("example-bars", "future-bar-minute", "future-bar"):
        for row in data[capability]:
            if row.get("subject") == "IF":
                row["subject"] = "CFFEX.IF"
            if row.get("product") == "IF":
                row["product"] = "CFFEX.IF"
            if capability == "example-bars" and row.get("symbol") == "IF":
                row["symbol"] = "CFFEX.IF"
    for row in list(data["future-contract-catalog"]):
        if row["day"] == "2025-01-02":
            t_row = dict(row, day="2025-01-03")
            t_row["field_known_at"] = dict(row["field_known_at"])
            data["future-contract-catalog"].append(t_row)
    data["execution-costs"] = [
        row for row in data["execution-costs"] if row["symbol"] in ("CFFEX.IF2502", "CFFEX.IF2503")
    ]
    data_path.write_text(json.dumps(data))
    result = run(tmp_path, path)
    assert {row["contract"] for row in result.run["strategies"][0]["universe"]} == {
        "CFFEX.IF2502",
        "CFFEX.IF2503",
    }


@pytest.mark.parametrize("scopes", [(), ("CFFEX.IF", "CFFEX.IF"), ("",), ["CFFEX.IF"]])
def test_bad_catalog_scopes_are_rejected(tmp_path, monkeypatch, scopes):
    from joseph_mini.batch import BatchError

    with pytest.raises(BatchError, match="catalog_products"):
        run(tmp_path, configure_fixed_only(tmp_path, monkeypatch, products=scopes))
    assert not (tmp_path / "out" / "run.json").exists()


@pytest.mark.parametrize("mode", ["window", "pinned"])
def test_pure_fixed_legs_use_verified_fixed_input_catalogs(tmp_path, monkeypatch, mode):
    import weight_stub
    import yaml
    from test_window_pinned_multi import build_case

    path, _calls, _entered = build_case(tmp_path, monkeypatch, mode, False)
    config = yaml.safe_load(path.read_text())
    config["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF2502"
    config["strategies"][0]["params"]["additional_instruments"] = ["CFFEX.IF2503"]
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(weight_stub.WeightStub, "catalog_products", ("CFFEX.IF",), raising=False)
    result = run(tmp_path, path, "target")
    assert {item["contract"] for item in result.run["strategies"][0]["universe"]} == {
        "CFFEX.IF2502",
        "CFFEX.IF2503",
    }


@pytest.mark.parametrize("catalog_other, day_other", [("CFFEX.IF", "OTHER"), ("CFFEX.IH", "IF")])
def test_fixed_catalog_to_execution_product_correspondence_must_be_unambiguous(
    catalog_other, day_other
):
    import json
    from datetime import UTC, date, datetime, timedelta
    from types import SimpleNamespace

    from joseph_dal.universe_filter import Receipt

    from joseph_mini.weights import DailySnapshot, WeightStrategyError, _Context

    day = date(2025, 1, 2)
    previous = date(2024, 12, 31)
    cutoff = datetime(2025, 1, 2, 1, 30, tzinfo=UTC)

    def snapshot(symbol, catalog):
        receipt = Receipt(
            "catalog",
            "fixed",
            symbol,
            "id",
            (("catalog_product", catalog), ("catalog_peers", json.dumps([symbol]))),
            ("verified",),
            day,
            previous,
            cutoff,
            "1",
        )
        return DailySnapshot(day, previous, symbol, cutoff, symbol, receipt=receipt)

    first, second = snapshot("A1", "CFFEX.IF"), snapshot("B1", catalog_other)
    rows = [
        {
            "symbol": name,
            "product": product,
            "timestamp": (cutoff - timedelta(days=1)).isoformat(),
            "known_at": (cutoff - timedelta(days=1)).isoformat(),
        }
        for name, product in [("A1", "IF"), ("B1", day_other)]
    ]
    replay = SimpleNamespace(
        products=("IF", "OTHER"),
        _selector_snapshots={(day, "A1"): first, (day, "B1"): second},
        _contract_indices={"A1": [(previous, 0)], "B1": [(previous, 1)]},
        _contract_rows=rows,
        instance="id",
        identity="id",
    )
    with pytest.raises(WeightStrategyError, match="conflicts"):
        _Context(replay, day, cutoff, first).composite_identity("A1", cutoff)
