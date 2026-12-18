import json
from copy import deepcopy
from datetime import date
from pathlib import Path

import pytest
import yaml

from joseph_mini.batch_config import BatchConfig, UniverseItem, load_config
from joseph_mini.cash_cli import run_cash_cli
from joseph_mini.cash_config import instantiate

EXAMPLE = Path(__file__).parents[1] / "examples" / "cash_batch"


def example(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    return yaml.safe_load((EXAMPLE / "config.yaml").read_text())


@pytest.mark.parametrize("symbol", ["SSE.510050", "NYSE_ARCA.SPY", "SHFE.rb2401"])
def test_universe_item_preserves_valid_internal_symbol(symbol):
    assert UniverseItem(symbol=symbol, name="display").symbol == symbol


@pytest.mark.parametrize(
    "symbol",
    [
        "510050.SH",
        "SPY",
        "SSE.SSE.510050",
        "SSE.",
        "SSE.   ",
        " SSE.510050",
        "SSE.510050 ",
        "SSE.51 0050",
        "SSE.5100\t50",
        "NYSE_ARCA.\nSPY",
        "UNKNOWN.x",
        "FOO.510050",
    ],
)
def test_universe_item_rejects_invalid_internal_symbol(symbol):
    with pytest.raises(ValueError):
        UniverseItem(symbol=symbol, name="display")


def test_bad_universe_symbol_fails_config_load_before_construction(monkeypatch, tmp_path):
    cfg = example(monkeypatch)
    cfg["universe"][0]["symbol"] = "SPY"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))

    def forbidden(*args, **kwargs):
        pytest.fail("provider or gateway constructed before config validation")

    monkeypatch.setattr("joseph_mini.cash_config.instantiate", forbidden)
    monkeypatch.setattr("joseph_trading_gw.open_gateway", forbidden, raising=False)
    with pytest.raises(ValueError, match="universe"):
        load_config(path)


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

    staggered.validate_cash_universe = original.validate_cash_universe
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


@pytest.mark.parametrize("kind", ["STRATEGIES", "DAILY_INPUTS"])
def test_cash_duplicate_registrations_are_rejected(monkeypatch, kind):
    import sys
    from types import ModuleType

    cfg = example(monkeypatch)
    modules = [ModuleType("cash_first"), ModuleType("cash_second")]
    for module in modules:
        setattr(module, kind, {"duplicate": type("Component", (), {})})
        monkeypatch.setitem(sys.modules, module.__name__, module)
    cfg["plugins"] = [module.__name__ for module in modules]
    with pytest.raises(ValueError, match="duplicate plugin registration"):
        instantiate(BatchConfig.model_validate(cfg))


def test_cash_cli_conflict_hint_does_not_expose_registration_key(
    monkeypatch, tmp_path, capsys, caplog
):
    import sys
    from types import ModuleType

    from joseph_mini.batch_cli import main

    cfg = example(monkeypatch)
    modules = [ModuleType("cash_first"), ModuleType("cash_second")]
    for module in modules:
        module.STRATEGIES = {"sensitive-text\x1b[31m": type("Component", (), {})}
        monkeypatch.setitem(sys.modules, module.__name__, module)
    cfg["plugins"] = [module.__name__ for module in modules]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 1
    captured = capsys.readouterr()
    assert captured.err == "joseph batch: conflicting plugin registrations\n"
    assert "sensitive-text" not in captured.out
    assert "\x1b" not in captured.out
    assert "sensitive-text" not in caplog.text
    assert "\x1b" not in caplog.text
    assert not (tmp_path / "out").exists()


def test_cash_accepts_separate_dal_provider_module_but_uses_daily_adapter(monkeypatch):
    import sys
    from types import ModuleType

    cfg = example(monkeypatch)
    module = ModuleType("dal_only")
    module.DAL_PROVIDERS = {"futures": type("Provider", (), {})}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    cfg["plugins"].append(module.__name__)
    *_, adapter = instantiate(BatchConfig.model_validate(cfg))
    assert adapter is sys.modules["plugin"].DAILY_INPUTS["synthetic"]


def test_cash_dal_provider_is_not_a_daily_adapter(monkeypatch):
    import sys
    from types import ModuleType

    cfg = example(monkeypatch)
    module = ModuleType("dal_only")
    module.DAL_PROVIDERS = {"futures": type("Provider", (), {})}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    cfg["plugins"].append(module.__name__)
    cfg["dal"]["sources"]["daily_bars"] = ["futures"]
    with pytest.raises(ValueError, match="single registered daily input adapter"):
        instantiate(BatchConfig.model_validate(cfg))


def test_cash_daily_adapter_and_strategy_can_be_separate_modules(monkeypatch):
    import importlib
    import sys
    from types import ModuleType

    cfg = example(monkeypatch)
    original = importlib.import_module("plugin")
    strategy, provider = ModuleType("cash_strategy"), ModuleType("cash_adapter")
    from joseph_alpha.components import STRATEGIES

    strategy.STRATEGIES = {"TopCustom": STRATEGIES["TopK"]}
    cfg["strategies"][0]["klass"] = "TopCustom"
    provider.DAILY_INPUTS = original.DAILY_INPUTS
    monkeypatch.setitem(sys.modules, strategy.__name__, strategy)
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    cfg["plugins"] = [strategy.__name__, provider.__name__]
    *_, adapter = instantiate(BatchConfig.model_validate(cfg))
    assert adapter is original.DAILY_INPUTS["synthetic"]


def test_cash_mixed_strategy_and_dal_provider_uses_daily_adapter(monkeypatch):
    import importlib
    import sys
    from types import ModuleType

    from joseph_alpha.components import STRATEGIES

    cfg = example(monkeypatch)
    adapter = importlib.import_module("plugin").DAILY_INPUTS["synthetic"]
    module = ModuleType("mixed_cash_strategy")
    module.STRATEGIES = {"TopCustom": STRATEGIES["TopK"]}
    module.DAL_PROVIDERS = {"futures": type("Provider", (), {})}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    cfg["plugins"].append(module.__name__)
    cfg["strategies"][0]["klass"] = "TopCustom"
    *_, actual = instantiate(BatchConfig.model_validate(cfg))
    assert actual is adapter


@pytest.mark.parametrize(
    "mode", ["missing", "noncallable", "none", "one", "raise", "property", "async"]
)
def test_cash_admission_fails_safely_before_gateway_or_builder(monkeypatch, mode):
    import joseph_trading_gw

    from joseph_mini.batch_config import ConfigError

    cfg = example(monkeypatch)
    import plugin

    calls = []

    class Adapter:
        @property
        def validate_cash_universe(self):
            if mode == "property":
                raise RuntimeError("secret property")
            if mode == "missing":
                raise AttributeError("secret missing")
            if mode == "noncallable":
                return 1
            if mode == "async":

                async def validate(config):
                    return True

                return validate

            def validate(config):
                if mode == "raise":
                    raise RuntimeError("secret exception")
                return {"none": None, "one": 1}.get(mode)

            return validate

        def __call__(self, *args):
            calls.append("builder")

    monkeypatch.setitem(plugin.DAILY_INPUTS, "synthetic", Adapter())
    monkeypatch.setattr(
        joseph_trading_gw,
        "discover_cash_gateways",
        lambda: {"CashBarGateway": lambda **kwargs: calls.append("gateway")},
    )
    with pytest.raises(ConfigError) as exc:
        instantiate(BatchConfig.model_validate(cfg))
    assert "synthetic" in str(exc.value) and "validate_cash_universe" in str(exc.value)
    assert "secret" not in str(exc.value) and exc.value.__cause__ is None
    assert not calls


def test_cash_rejects_unknown_catalog_member_before_gateway(monkeypatch):
    import joseph_trading_gw

    cfg = example(monkeypatch)
    cfg["universe"].append({"symbol": "unknown", "name": "unknown"})
    calls = []
    monkeypatch.setattr(
        joseph_trading_gw,
        "discover_cash_gateways",
        lambda: {"CashBarGateway": lambda **kwargs: calls.append("gateway")},
    )
    with pytest.raises(ValueError):
        instantiate(BatchConfig.model_validate(cfg))
    assert not calls


@pytest.mark.parametrize("benchmark", [False, True])
def test_cash_rejects_unadmitted_zero_weight_before_quote(monkeypatch, tmp_path, benchmark):
    import joseph_trading_gw

    cfg = example(monkeypatch)
    import plugin

    original = plugin.DAILY_INPUTS["synthetic"]
    quoted = []
    real = joseph_trading_gw.discover_cash_gateways()["CashBarGateway"]

    class Gateway(real):
        def quote(self, **kwargs):
            quoted.append(kwargs["symbol"])
            return super().quote(**kwargs)

    def builder(*args):
        sessions, previous, decisions = original(*args)
        key = "benchmark" if benchmark else cfg["strategies"][0]["id"]
        decisions[key] = lambda before, now: {"outside": 0}
        return sessions, previous, decisions

    builder.validate_cash_universe = original.validate_cash_universe
    monkeypatch.setitem(plugin.DAILY_INPUTS, "synthetic", builder)
    monkeypatch.setattr(
        joseph_trading_gw, "discover_cash_gateways", lambda: {"CashBarGateway": Gateway}
    )
    with pytest.raises(ValueError, match="universe"):
        run_cash_cli(BatchConfig.model_validate(cfg), tmp_path / "out")
    assert "outside" not in quoted


@pytest.mark.parametrize("weights", [[], [("A", 1.0)]])
@pytest.mark.parametrize("benchmark", [False, True])
def test_cash_rejects_non_mapping_decisions(monkeypatch, tmp_path, weights, benchmark):
    cfg = example(monkeypatch)
    import plugin

    original = plugin.DAILY_INPUTS["synthetic"]

    def builder(*args):
        sessions, previous, decisions = original(*args)
        key = "benchmark" if benchmark else cfg["strategies"][0]["id"]
        decisions[key] = lambda before, now: weights
        return sessions, previous, decisions

    builder.validate_cash_universe = original.validate_cash_universe
    monkeypatch.setitem(plugin.DAILY_INPUTS, "synthetic", builder)
    with pytest.raises((TypeError, ValueError)):
        run_cash_cli(BatchConfig.model_validate(cfg), tmp_path / "out")


@pytest.mark.parametrize("mode", ["legacy", "hook_failure", "plugin_failure"])
def test_cash_cli_admission_message_hides_plugin_details(
    monkeypatch, tmp_path, capsys, caplog, mode
):
    from joseph_mini.batch_cli import main
    from joseph_mini.batch_config import ConfigError

    cfg = example(monkeypatch)
    import plugin

    source = "public_cash_adapter"
    exception_sentinel = "private_exception_sentinel"
    config_sentinel = "private_config_sentinel"
    cfg["dal"]["sources"]["daily_bars"] = [source]
    cfg["universe"][0]["name"] = config_sentinel

    def builder(*args):
        raise ConfigError(exception_sentinel)

    if mode == "hook_failure":

        def check(config):
            raise RuntimeError(exception_sentinel)

        builder.validate_cash_universe = check
    elif mode == "plugin_failure":
        builder.validate_cash_universe = lambda config: True
    monkeypatch.setitem(plugin.DAILY_INPUTS, source, builder)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(cfg))
    assert (
        main(["batch", "--path-config", str(config_file), "--dir-output", str(tmp_path / "out")])
        == 1
    )
    captured = capsys.readouterr()
    for sentinel in (exception_sentinel, config_sentinel):
        assert sentinel not in captured.out
        assert sentinel not in captured.err
        assert sentinel not in caplog.text
    assert "registered DAILY_INPUTS from plugin" in caplog.text
    if mode == "plugin_failure":
        assert "execution or output publication failed" in captured.err
        assert "validate_cash_universe" not in captured.err
    else:
        assert "validate_cash_universe" in captured.err
        assert "True" in captured.err
    assert not (tmp_path / "out").exists()
