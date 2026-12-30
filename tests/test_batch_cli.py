import json
from types import ModuleType, SimpleNamespace

import joseph_dal
import pytest
import yaml
from pydantic import ValidationError

from joseph_mini import batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import ConfigError, load_config


def test_ray_delegates_arguments_and_status(monkeypatch):
    seen = []

    def discover(**kwargs):
        assert kwargs == {"group": "joseph.ray", "name": "cli"}
        return [SimpleNamespace(load=lambda: lambda argv: seen.append(argv) or 7)]

    monkeypatch.setattr("joseph_mini.batch_cli.entry_points", discover)
    assert main(["ray", "--help", "value"]) == 7
    assert seen == [["--help", "value"]]


@pytest.mark.parametrize("plugins, message", [([], "install"), ([None, None], "multiple")])
def test_ray_missing_or_duplicate(monkeypatch, capsys, plugins, message):
    monkeypatch.setattr("joseph_mini.batch_cli.entry_points", lambda **kwargs: plugins)
    assert main(["ray"]) == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("plugin", [None, lambda argv: None, lambda argv: 1 / 0])
def test_ray_invalid_extension(monkeypatch, capsys, plugin):
    monkeypatch.setattr(
        "joseph_mini.batch_cli.entry_points",
        lambda **kwargs: [SimpleNamespace(load=lambda: plugin)],
    )
    assert main(["ray"]) == 1
    assert "extension failed" in capsys.readouterr().err


def test_ray_load_failure(monkeypatch, capsys):
    def fail_load():
        raise ImportError("private detail")

    monkeypatch.setattr(
        "joseph_mini.batch_cli.entry_points",
        lambda **kwargs: [SimpleNamespace(load=fail_load)],
    )
    assert main(["ray"]) == 1
    assert "extension failed" in capsys.readouterr().err


def test_batch_does_not_discover_ray(monkeypatch):
    monkeypatch.setattr("joseph_mini.batch_cli.entry_points", lambda **kwargs: pytest.fail())
    with pytest.raises(SystemExit) as error:
        main(["batch", "--help"])
    assert error.value.code == 0


@pytest.fixture
def config():
    return {
        "plugins": ["example_plugin"],
        "start": "2025-01-02",
        "end": "2025-01-03",
        "portfolios": [{"id": "equal", "klass": "EqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 200000}],
        "strategies": [
            {
                "id": "strategy-1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "Example",
                "params": {"quantity": 2},
            }
        ],
        "dal": {"sources": {"spot-bar": ["example"]}},
        "trading_gateway": {"params": {"fill_timing": "same_close"}},
    }


def test_json_and_yaml_share_configuration(tmp_path, config):
    json_path = tmp_path / "config.json"
    yaml_path = tmp_path / "config.yaml"
    json_path.write_text(json.dumps(config))
    yaml_path.write_text(yaml.safe_dump(config))
    assert load_config(json_path) == load_config(yaml_path)


def test_cli_dates_override_invalid_configured_window(tmp_path, config, monkeypatch):
    monkeypatch.setattr("joseph_mini.batch._load_plugins", lambda *_, **__: ([], {}))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    config["start"] = "invalid"
    config.pop("end")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    received = []
    monkeypatch.setattr(
        "joseph_mini.batch_cli.run_batch",
        lambda config, **kw: received.append((config, kw)),
    )
    command = ["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]
    assert main([*command, "--start", "2025-02-01", "--end", "2025-02-02"]) == 0
    loaded, options = received[0]
    assert loaded.start.isoformat() == "2025-02-01"
    assert loaded.end.isoformat() == "2025-02-02"
    assert options["date_source"] == "cli"
    assert main([*command, "--start", "2025-02-01"]) == 1
    assert main([*command]) == 1
    path.write_text(json.dumps({**config, "start": "2025-01-02", "end": "2025-01-03"}))
    assert main(command) == 0
    assert received[-1][1]["date_source"] == "config"


def test_numeric_date_is_not_a_configured_day(tmp_path, config):
    config["start"] = 0
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValidationError, match="YYYY-MM-DD"):
        load_config(path)


def test_cli_bootstraps_plugin_declarations_once_and_passes_context(tmp_path, config, monkeypatch):
    from joseph_api.env import Declaration

    declaration = Declaration(owner="fixture", name="JOSEPH_FIXTURE_WINDOW_ROOT", required=True)
    module = ModuleType("example_plugin")
    module.STRATEGIES = {"Example": type("Example", (), {})}
    provider = type(
        "Provider", (), {"provider_id": "example", "offline_declarations": (declaration,)}
    )
    module.DAL_PROVIDERS = {"example": provider}
    monkeypatch.setattr(batch, "import_module", lambda _: module)
    context = SimpleNamespace(values={"JOSEPH_FIXTURE_WINDOW_ROOT": "/frozen"})
    received = []
    bootstraps = []
    monkeypatch.setattr(
        "joseph_mini.batch_cli.run_batch",
        lambda config, **kw: received.append(kw),
    )
    monkeypatch.setattr(
        "joseph_mini.batch.bootstrap_context",
        lambda **kw: bootstraps.append(kw) or context,
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 0
    assert len(bootstraps) == 1
    assert bootstraps[0]["declarations"] == [declaration]
    assert bootstraps[0]["reservations"] == [("fixture", "JOSEPH_FIXTURE_")]
    assert received[0]["runtime"] is context


def test_cli_ignores_required_settings_for_unselected_provider(tmp_path, config, monkeypatch):
    from joseph_api.env import Declaration

    declaration = Declaration(owner="unused", name="JOSEPH_UNUSED_ROOT", required=True)
    module = ModuleType("example_plugin")
    module.STRATEGIES = {"Example": type("Example", (), {})}
    module.DAL_PROVIDERS = {
        "example": type("Selected", (), {"provider_id": "example"}),
        "unused": type(
            "Unused", (), {"provider_id": "unused", "offline_declarations": (declaration,)}
        ),
    }
    monkeypatch.setattr(batch, "import_module", lambda _: module)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("JOSEPH_UNUSED_ROOT", raising=False)
    seen = []
    monkeypatch.setattr("joseph_mini.batch_cli.run_batch", lambda config, **kw: seen.append(kw))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 0
    assert len(seen) == 1


def test_run_batch_ignores_conflicting_declarations_of_unselected_provider(
    tmp_path, config, monkeypatch, capsys
):
    from joseph_api.env import Declaration

    selected = Declaration(owner="fixture", name="JOSEPH_FIXTURE_ROOT")
    conflict = Declaration(owner="fixture", name="JOSEPH_FIXTURE_ROOT", required=True)
    module = ModuleType("example_plugin")
    module.STRATEGIES = {"Example": type("Example", (), {})}
    module.DAL_PROVIDERS = {
        "example": type(
            "Selected",
            (),
            {
                "provider_id": "example",
                "offline_declarations": (selected,),
                "capabilities": (),
                "transports": ("file",),
            },
        ),
        "unused": type(
            "Unused",
            (),
            {
                "provider_id": "unused",
                "offline_declarations": (conflict,),
                "capabilities": (),
                "transports": ("file",),
            },
        ),
    }
    monkeypatch.setattr(batch, "import_module", lambda _: module)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    result = main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")])
    assert result == 1
    # Discovery must succeed; the intentionally invalid strategy then fails validation.
    assert "strategy" in capsys.readouterr().err


@pytest.mark.parametrize("settings", [object(), (object(),)])
def test_cli_rejects_malformed_selected_declarations_without_traceback(
    tmp_path, config, monkeypatch, capsys, settings
):
    module = ModuleType("example_plugin")
    module.STRATEGIES = {"Example": type("Example", (), {})}
    module.DAL_PROVIDERS = {
        "example": type(
            "Selected", (), {"provider_id": "example", "offline_declarations": settings}
        )
    }
    monkeypatch.setattr(batch, "import_module", lambda _: module)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 1
    assert "Traceback" not in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("owner", 1),
        ("name", 1),
        ("is_shared", 1),
        ("sensitive", 1),
        ("allowed_sources", {1}),
        ("controlled_allow_environment", 1),
        ("controlled_allow_override", 1),
        ("required", 1),
    ],
)
def test_cli_rejects_invalid_declaration_fields(
    tmp_path, config, monkeypatch, capsys, field, value
):
    from joseph_api.env import Declaration

    values = {"owner": "fixture", "name": "JOSEPH_FIXTURE_ROOT", field: value}
    declaration = Declaration(**values)
    module = ModuleType("example_plugin")
    module.DAL_PROVIDERS = {"example": SimpleNamespace(offline_declarations=(declaration,))}
    monkeypatch.setattr("joseph_mini.batch._load_plugins", lambda *_, **__: ([module], {}))
    monkeypatch.setattr("joseph_mini.batch_cli.run_batch", lambda *a, **kw: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 1
    error = capsys.readouterr().err
    assert "runtime configuration failed" in error
    assert "Traceback" not in error


@pytest.mark.parametrize("record", ["missing.json", "mismatch.json"])
def test_cli_rejects_authority_expected_record(tmp_path, config, monkeypatch, capsys, record):
    config["dal"] = {
        "sources": {"contract-authority": ["example"]},
        "revisions": {"contract-authority": ["revision"]},
        "expected_records": {"contract-authority": record},
    }
    (tmp_path / "mismatch.json").write_text("{}")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(
        "joseph_mini.batch._load_plugins", lambda *_, **__: pytest.fail("loaded plugins")
    )
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 1
    error = capsys.readouterr().err
    assert "contract-authority" in error and "future-contract-authority" in error
    assert "Traceback" not in error


def test_run_batch_passes_frozen_values_to_provider_discovery(tmp_path, config, monkeypatch):
    module = ModuleType("example_plugin")
    module.STRATEGIES = {"Example": type("Example", (), {})}
    monkeypatch.setattr(batch, "_load_plugins", lambda *_, **__: ([module], module.STRATEGIES))
    seen = []
    monkeypatch.setattr(
        batch,
        "discover_batch_providers",
        lambda modules, **kw: seen.append(kw) or (_ for _ in ()).throw(RuntimeError("stop")),
    )
    context = SimpleNamespace(values={"JOSEPH_FIXTURE_WINDOW_ROOT": "/frozen"})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    loaded = load_config(path)
    with pytest.raises(RuntimeError, match="stop"):
        batch.run_batch(loaded, base_dir=tmp_path, output=tmp_path / "out", runtime=context)
    from joseph_dal.schemas import default_registry

    assert isinstance(seen[0].pop("schemas"), type(default_registry()))
    assert seen == [
        {
            "offline_config": {"JOSEPH_FIXTURE_WINDOW_ROOT": "/frozen"},
            "provider_ids": {"example"},
            "provider_settings": {},
        }
    ]


def _no_data(*args, **kwargs):
    pytest.fail("invalid input accessed data")


@pytest.mark.parametrize("override", [None, "custom-cache"])
def test_cache_root_must_be_disjoint_from_output(tmp_path, config, monkeypatch, override):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(batch, "_load_plugins", lambda *_, **__: ([], {}))
    monkeypatch.setattr(
        batch,
        "discover_batch_providers",
        lambda *args, **kw: {"example": SimpleNamespace(provider_id="example", provider=object())},
    )
    if override is not None:
        config["dal"]["cache_dir"] = override
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    root = tmp_path / override if override else tmp_path / "xdg" / "joseph-dal"
    with pytest.raises(batch.BatchError, match="cache and output directories must be disjoint"):
        batch.run_batch(load_config(path), base_dir=tmp_path, output=root / "results")


@pytest.mark.parametrize("invalid", ["window", "missing", "collision", "klass", "params"])
def test_invalid_batch_fails_before_data_access(tmp_path, monkeypatch, capsys, config, invalid):
    class Strategy:
        def __init__(self, *, quantity):
            raise ValueError("private strategy details")

    def import_plugin(name):
        if invalid == "missing":
            raise ModuleNotFoundError("private package details")
        module = ModuleType(name)
        module.STRATEGIES = {"Example": Strategy}
        return module

    monkeypatch.setattr(batch, "import_module", import_plugin)
    monkeypatch.setattr(
        batch,
        "discover_batch_providers",
        lambda _, **kw: {"example": SimpleNamespace(provider_id="example", provider=object())},
    )
    monkeypatch.setattr(joseph_dal, "admit_capabilities", _no_data)
    if invalid == "window":
        config["end"] = "2025-01-01"
    elif invalid == "collision":
        config["plugins"].append("another_plugin")
    elif invalid == "klass":
        config["strategies"][0]["klass"] = "Unknown"
    elif invalid == "params":
        config["strategies"][0]["params"]["quantity"] = -1

    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "output"
    assert main(["batch", "--path-config", str(path), "--dir-output", str(output)]) == 1
    assert "private" not in capsys.readouterr().err
    assert not output.exists()


def test_plugin_imports_source_package_without_distribution_metadata(tmp_path, monkeypatch):
    package = tmp_path / "example_source_only"
    package.mkdir()
    (package / "__init__.py").write_text(
        'class Strategy: pass\nSTRATEGIES = {"Example": Strategy}\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    modules, strategies = batch._load_plugins(["example_source_only"])
    assert list(strategies) == ["Example"]
    assert strategies["Example"] is modules[0].Strategy


@pytest.mark.parametrize(
    "key",
    [
        "initial_capital",
        "capital",
        "commission",
        "commission_config",
        "commission_rate",
        "fixed_per_lot",
    ],
)
def test_money_in_strategy_params_is_rejected_before_data(tmp_path, monkeypatch, config, key):
    monkeypatch.setattr(joseph_dal, "admit_capabilities", _no_data)
    config["strategies"][0]["params"][key] = 1
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("invalid", "error", "message"),
    [
        ("accounts", ConfigError, "duplicate or invalid account"),
        ("allocations", ValidationError, "Extra inputs are not permitted"),
        ("portfolios", ConfigError, "duplicate or invalid portfolio"),
    ],
)
def test_unsupported_portfolio_shapes_are_rejected(tmp_path, config, invalid, error, message):
    if invalid == "accounts":
        config["accounts"] *= 2
    elif invalid == "allocations":
        config["portfolios"][0]["allocation"] = ["equal_notional", "equal_notional"]
    else:
        config["portfolios"] *= 2
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(error, match=message):
        load_config(path)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c["accounts"].append(dict(c["accounts"][0])), "duplicate"),
        (lambda c: c["strategies"][0]["params"].update({"initial_capital": 5}), "accounts"),
    ],
)
def test_cli_names_safe_configuration_errors(tmp_path, config, capsys, mutate, message):
    mutate(config)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("extension", ["json", "yaml"])
@pytest.mark.parametrize(
    "case",
    ["missing", "null", "scalar", "empty", "duplicate", "unknown", "old", "mixed", "multiple"],
)
def test_account_bindings_fail_before_provider_access(
    tmp_path, monkeypatch, capsys, config, extension, case
):
    strategy = config["strategies"][0]
    if case == "missing":
        del strategy["accounts"]
    elif case == "old":
        del strategy["accounts"]
        strategy["account"] = "main"
    elif case == "mixed":
        strategy["account"] = "main"
    elif case == "multiple":
        config["accounts"].append({"id": "second", "initial_capital": 100})
        strategy["accounts"] = ["main", "second"]
    else:
        strategy["accounts"] = {
            "null": None,
            "scalar": "main",
            "empty": [],
            "duplicate": ["main", "main"],
            "unknown": ["unknown"],
        }[case]
    monkeypatch.setattr("joseph_mini.batch._load_plugins", _no_data)
    monkeypatch.setattr("joseph_mini.batch_cli.run_batch", _no_data)
    path = tmp_path / ("config." + extension)
    path.write_text(json.dumps(config) if extension == "json" else yaml.safe_dump(config))
    output = tmp_path / "out"
    assert main(["batch", "--path-config", str(path), "--dir-output", str(output)]) == 1
    error = capsys.readouterr().err
    if case == "multiple":
        assert "NotImplemented" in error
    assert not output.exists()


@pytest.mark.parametrize("kind", ["STRATEGIES", "DAL_PROVIDERS"])
def test_duplicate_plugin_registration_rejected_before_data(monkeypatch, kind):
    class Component:
        provider_id = "shared"

    first, second = ModuleType("first_plugin"), ModuleType("second_plugin")
    setattr(first, kind, {"shared": Component})
    setattr(second, kind, {"shared": Component})
    monkeypatch.setattr(
        batch, "import_module", lambda name: {first.__name__: first, second.__name__: second}[name]
    )
    with pytest.raises(batch.BatchError, match="duplicate plugin registration"):
        batch._load_plugins(["first_plugin", "second_plugin"])


@pytest.mark.parametrize("kind", ["STRATEGIES", "DAL_PROVIDERS"])
def test_conflict_precedes_factor_construction(tmp_path, config, monkeypatch, kind):
    import sys

    constructed = []

    class Factor:
        def __init__(self):
            constructed.append(True)

    first, second = ModuleType("first_plugin"), ModuleType("second_plugin")
    first.FACTORS = {"RecordingFactor": Factor}
    for module in (first, second):
        setattr(module, kind, {"shared": type("Component", (), {})})
        monkeypatch.setitem(sys.modules, module.__name__, module)
    config["plugins"] = [first.__name__, second.__name__]
    config["factors"] = [{"id": "record", "klass": "RecordingFactor"}]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    loaded = load_config(path).model_copy(update={"execution_params": {"test": True}})
    from joseph_mini import batch_config

    executions = []

    def record_execution(_config):
        executions.append(True)
        raise RuntimeError("execution constructed")

    monkeypatch.setattr(batch_config, "open_configured_execution", record_execution)
    with pytest.raises(RuntimeError, match="execution constructed"):
        batch_config.validate_execution_config(loaded)
    assert executions == [True]
    executions.clear()
    with pytest.raises(batch.BatchError, match="duplicate"):
        batch.run_batch(loaded, base_dir=tmp_path, output=tmp_path / "out")
    assert constructed == []
    assert executions == []
