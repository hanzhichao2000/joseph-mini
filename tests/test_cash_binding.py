import json
from copy import deepcopy
from datetime import date
from pathlib import Path

import pytest
import yaml

from joseph_mini.batch_config import BatchConfig
from joseph_mini.cash_cli import run_cash_cli
from joseph_mini.cash_config import instantiate

EXAMPLE = Path(__file__).parents[1] / "examples" / "cash_batch"


def example(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    return yaml.safe_load((EXAMPLE / "config.yaml").read_text())


def test_isolated_and_shared_accounts(monkeypatch, tmp_path):
    cfg = example(monkeypatch)
    first = cfg["strategies"][0]
    first["accounts"] = ["a"]
    cfg["accounts"] = [{"id": "a", "initial_capital": 1000}, {"id": "b", "initial_capital": 100}]
    cfg["strategies"] += [dict(first, id="other", accounts=["b"]), dict(first, id="shared")]
    cfg["trading_gateway"]["params"]["commission_bp"] = 0
    obj = BatchConfig.model_validate(cfg)
    _, _, portfolios, _, _ = instantiate(obj)
    assert portfolios[first["id"]] is not portfolios["other"]
    run_cash_cli(obj, tmp_path / "out")
    daily = json.loads((tmp_path / "out" / "cash_daily.json").read_text())
    assert set(daily) == {"a", "b"}
    record = json.loads((tmp_path / "out" / "cash_run.json").read_text())
    assert record["configuration"]["strategies"] == [
        {"id": first["id"], "klass": first["klass"], "portfolio": "equal", "accounts": ["a"]},
        {"id": "other", "klass": first["klass"], "portfolio": "equal", "accounts": ["b"]},
        {"id": "shared", "klass": first["klass"], "portfolio": "equal", "accounts": ["a"]},
    ]
    assert record["accounts"]["a"]["strategies"] == [first["id"], "shared"]
    assert daily["a"][0]["equity"] == 1000
    assert daily["b"][0]["equity"] == 100
    assert daily["a"][1]["equity"] > 1000
    assert daily["a"][0]["fees"] == 0
    assert daily["a"][0]["trading_date"] == date(2024, 1, 2).isoformat()


def test_bad_dependency_or_unused_portfolio(monkeypatch):
    raw = example(monkeypatch)
    for change in ("unknown", "cycle", "duplicate", "unused"):
        cfg = deepcopy(raw)
        if change == "unknown":
            cfg["strategies"][0]["params"]["factor"] = "bad"
        elif change == "cycle":
            cfg["factors"] = [
                {"id": "loop", "klass": "CompositeFactor", "params": {"weights": {"loop": 1}}}
            ]
        elif change == "duplicate":
            cfg["plugins"].append("joseph_alpha.components")
        else:
            cfg["portfolios"].append({"id": "other", "klass": "EqualWeight", "params": {"bad": 1}})
        with pytest.raises((ValueError, TypeError)):
            instantiate(BatchConfig.model_validate(cfg))


def test_cash_simulators_bound_per_route_and_rechecked_before_fetch(monkeypatch, tmp_path):
    import joseph_trading_gw

    from joseph_mini.batch_config import ConfigError

    cfg = example(monkeypatch)
    cfg["accounts"] = [
        {"id": key, "kind": "physical", "initial_capital": 1000} for key in ("a", "b")
    ]
    cfg["strategies"][0]["accounts"] = ["a"]
    cfg["strategies"].append(dict(cfg["strategies"][0], id="second", accounts=["b"]))
    route_var = "JOSEPH_MINI_SIMULATED_ROUTES"
    routes = '{"a":"sim_one","b":"sim_two"}'
    monkeypatch.setenv(route_var, routes)
    obj = BatchConfig.model_validate(cfg)
    real = joseph_trading_gw.discover_cash_gateways()["CashBarGateway"]
    quoted = set()
    opened = []

    class RecordingGateway(real):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            opened.append(self)

        def quote(self, **kwargs):
            quoted.add(id(self))
            return super().quote(**kwargs)

    monkeypatch.setattr(
        joseph_trading_gw, "discover_cash_gateways", lambda: {"CashBarGateway": RecordingGateway}
    )
    monkeypatch.delenv(route_var)
    with pytest.raises(ConfigError, match="simulated"):
        run_cash_cli(obj, tmp_path / "blocked")
    assert not opened and not (tmp_path / "blocked").exists()
    monkeypatch.setenv(route_var, routes)
    run_cash_cli(obj, tmp_path / "ok")
    assert len(quoted) == 2
    for path in (tmp_path / "ok").glob("*.json"):
        assert "sim_one" not in path.read_text() and "sim_two" not in path.read_text()


def test_shared_cash_rejects_different_rebalance_dates(monkeypatch, tmp_path):
    cfg = example(monkeypatch)
    import plugin

    original = plugin.DAILY_INPUTS["synthetic"]
    cfg["strategies"].append(dict(cfg["strategies"][0], id="second"))

    def staggered(*args):
        sessions, previous, decisions = original(*args)
        decisions["second"] = lambda before, now: None
        return sessions, previous, decisions

    monkeypatch.setitem(plugin.DAILY_INPUTS, "synthetic", staggered)
    with pytest.raises(ValueError, match="share review dates"):
        run_cash_cli(BatchConfig.model_validate(cfg), tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("binding", [None, "a", [], ["a", "a"], ["missing"]])
def test_invalid_strategy_account_lists_are_rejected(monkeypatch, binding):
    cfg = example(monkeypatch)
    cfg["strategies"][0].pop("account", None)
    cfg["strategies"][0]["accounts"] = binding
    with pytest.raises(ValueError):
        BatchConfig.model_validate(cfg)


def test_multiple_valid_accounts_are_not_implemented(monkeypatch):
    cfg = example(monkeypatch)
    cfg["accounts"] = [{"id": key, "initial_capital": 1000} for key in ("a", "b")]
    cfg["strategies"][0].pop("account", None)
    cfg["strategies"][0]["accounts"] = ["a", "b"]
    with pytest.raises(NotImplementedError):
        BatchConfig.model_validate(cfg)
