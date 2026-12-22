import json
from pathlib import Path

import pytest
import yaml

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import ConfigError, validate_batch_config
from joseph_mini.batch_results import read_results

FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "batch-fixture"


@pytest.fixture
def data():
    return {
        "start": "2025-01-02",
        "end": "2025-01-03",
        "accounts": [{"id": "a", "initial_capital": 600_000}],
        "portfolios": [{"id": "equal", "klass": "EqualNotional"}],
        "strategies": [
            {
                "id": "long",
                "klass": "FixtureStrategy",
                "portfolio": "equal",
                "accounts": ["a"],
                "params": {"quantity": 1},
            }
        ],
        "dal": {"sources": {"spot-bar": ["fixture"]}},
        "trading_gateway": {"params": {"fill_timing": "same_close"}},
    }


def test_defaults_and_explicit_bindings(data):
    parsed = validate_batch_config(data)
    assert parsed.strategies[0].account == "a"
    assert parsed.plugins == []
    assert parsed.gateway == "NaiveBarGateway"
    assert parsed.trading_gateway.params == {"fill_timing": "same_close"}
    data["accounts"].append({"id": "b", "initial_capital": 20})
    data["strategies"][0]["accounts"] = ["b"]
    assert validate_batch_config(data).strategies[0].account == "b"


@pytest.mark.parametrize("field", ["accounts", "portfolios", "strategies"])
def test_repeated_ids_rejected(data, field):
    data[field] *= 2
    with pytest.raises(ConfigError, match="duplicate"):
        validate_batch_config(data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("portfolio", "absent"),
        ("portfolio", {}),
        ("account", "absent"),
        ("account", None),
        ("id", "../escape"),
        ("id", "run.json"),
    ],
)
def test_invalid_references_and_names(data, field, value):
    data["strategies"][0][field] = value
    with pytest.raises(ValueError):
        validate_batch_config(data)


@pytest.mark.parametrize(
    ("field", "value", "replacement"),
    [
        ("account", {}, "accounts"),
        ("portfolio", {"accounts": []}, "portfolios"),
        ("gateway", "NaiveBarGateway", "trading_gateway"),
        ("batch", {"mode": "cash"}, "mode"),
        ("trading_gateway", {"klass": "NaiveBarGateway", "execution_costs": {}}, "params"),
    ],
)
def test_reject_obsolete_fields(data, field, value, replacement):
    data[field] = value
    with pytest.raises(ConfigError, match=replacement):
        validate_batch_config(data)


def test_physical_binding_is_runtime_only(data, monkeypatch):
    data["accounts"][0]["kind"] = "physical"
    data["accounts"].append({"id": "b", "initial_capital": 200_000, "kind": "physical"})
    data["strategies"][0]["accounts"] = ["a"]
    data["strategies"].append(dict(data["strategies"][0], id="short", accounts=["b"]))
    for routes in ("{}", '{"a":"same","b":"same"}', '{"a":"one","a":"two","b":"three"}'):
        monkeypatch.setenv("JOSEPH_MINI_SIMULATED_ROUTES", routes)
        with pytest.raises(ConfigError, match="simulated"):
            validate_batch_config(data)
    monkeypatch.setenv("JOSEPH_MINI_SIMULATED_ROUTES", '{"a":"route_one","b":"route_two"}')
    parsed = validate_batch_config(data)
    assert "route_one" not in parsed.model_dump_json()


@pytest.fixture
def configured(tmp_path, monkeypatch, data):
    raw = yaml.safe_load((FIXTURE / "config.yaml").read_text())
    monkeypatch.syspath_prepend(str(FIXTURE))
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(FIXTURE / "rows.json"))
    credentials = tmp_path / "xdg" / "joseph" / ".env"
    credentials.parent.mkdir(parents=True)
    credentials.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
    credentials.chmod(0o600)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    data.update(plugins=raw["plugins"], dal=raw["dal"])
    return data


def test_account_capital_and_strategy_ids_survive_replay(tmp_path, configured):
    data = configured
    data["accounts"].append({"id": "b", "initial_capital": 400_000})
    item = data["strategies"][0]
    item["accounts"] = ["a"]
    data["strategies"].extend([dict(item, id="second"), dict(item, id="third", accounts=["b"])])
    out = tmp_path / "results"
    run_batch(validate_batch_config(data), base_dir=tmp_path, output=out)
    batch = read_results(out)
    assert list(batch.instances) == ["long", "second", "third"]
    assert [i.tables["ledger"]["amount"][0].as_py() for i in batch.instances.values()] == [
        300_000,
        300_000,
        400_000,
    ]
    assert [s["account"] for s in batch.run["strategies"]] == ["a", "a", "b"]
    assert [s["accounts"] for s in batch.run["configuration"]["strategies"]] == [
        ["a"],
        ["a"],
        ["b"],
    ]
    assert {r["account"] for r in batch.run["account_daily"]} == {"a", "b"}
    assert len(batch.run["account_daily"]) == 4
    assert all(x["integer_lots"] for x in batch.run["strategies"])
    assert len(batch.run["total_daily"]) == 2
    assert batch.run["total_metrics"]["total_return"] == pytest.approx(
        batch.run["total_daily"][-1]["equity"] / 1_000_000 - 1
    )
    assert "route_one" not in json.dumps(batch.run)


def test_physical_forbids_fractional_diagnostic(data, monkeypatch):
    monkeypatch.setenv("JOSEPH_MINI_SIMULATED_ROUTES", '{"a":"one"}')
    data["accounts"][0].update(kind="physical", fractional_diagnostic=True)
    with pytest.raises(ConfigError, match="fractional"):
        validate_batch_config(data)


def test_reject_mixed_allocation(data):
    data["portfolios"].append({"klass": "ActiveEqualNotional", "id": "active"})
    data["strategies"].append(dict(data["strategies"][0], id="another", portfolio="active"))
    with pytest.raises(ConfigError, match="allocation"):
        validate_batch_config(data)


def test_insufficient_margin_isolated(tmp_path, configured, monkeypatch):
    data = configured
    data["accounts"][0].update(kind="physical", initial_capital=1)
    data["accounts"].append({"id": "b", "initial_capital": 600_000, "kind": "physical"})
    monkeypatch.setenv("JOSEPH_MINI_SIMULATED_ROUTES", '{"a":"route_one","b":"route_two"}')
    item = data["strategies"][0]
    item["accounts"] = ["a"]
    data["strategies"].append(dict(item, id="second", accounts=["b"]))
    out = tmp_path / "out"
    run_batch(validate_batch_config(data), base_dir=tmp_path, output=out)
    batch = read_results(out)
    assert not batch.instances["long"].tables["fills"].num_rows
    assert batch.instances["second"].tables["fills"].num_rows
    assert "route_one" not in json.dumps(batch.run)
    assert [r["equity"] for r in batch.run["account_daily"] if r["account"] == "a"] == [1, 1]


def test_physical_direct_cannot_assert_disjoint_products(tmp_path, configured, monkeypatch):
    data = configured
    monkeypatch.setenv("JOSEPH_MINI_SIMULATED_ROUTES", '{"a":"route_one"}')
    data["accounts"][0]["kind"] = "physical"
    data["strategies"].append(dict(data["strategies"][0], id="second"))
    with pytest.raises(BatchError, match="disjoint"):
        run_batch(validate_batch_config(data), base_dir=tmp_path, output=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_factor_only_plugin_validation(tmp_path, configured, monkeypatch):
    import sys
    from types import ModuleType

    from joseph_mini.batch import _load_plugins

    module = ModuleType("factor_only")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module.FACTORS = {"Custom": dict}
    configured["plugins"].append(module.__name__)
    configured["factors"] = [{"id": "sample", "klass": "Custom"}]
    run_batch(validate_batch_config(configured), base_dir=tmp_path, output=tmp_path / "out")
    assert read_results(tmp_path / "out").instances["long"].tables["fills"].num_rows > 0
    for invalid in ([], {}, {"broken": 1}):
        module.FACTORS = invalid
        with pytest.raises(BatchError, match="FACTORS"):
            _load_plugins([module.__name__])


def test_shared_physical_weights_require_disjoint_products(tmp_path, monkeypatch):
    from test_batch_weights import env_builder, rows, run

    path = env_builder(tmp_path, monkeypatch)(rows())
    data = yaml.safe_load(path.read_text())
    data["accounts"][0].update(kind="physical", fractional_diagnostic=False)
    monkeypatch.setenv("JOSEPH_MINI_SIMULATED_ROUTES", '{"main":"local"}')
    data["strategies"].append(dict(data["strategies"][0], id="other"))
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(BatchError, match="overlapping products"):
        run(tmp_path, path)
    assert not (tmp_path / "out").exists()
