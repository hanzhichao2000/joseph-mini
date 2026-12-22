from datetime import date
from pathlib import Path

import joseph_dal
import pytest
import yaml
from test_order_owner_config import config_path

from joseph_mini.batch_config import BatchConfig, ConfigError, load_config
from joseph_mini.batch_results import _run_document


def configurable_config(tmp_path, params):
    path = config_path(tmp_path)
    data = yaml.safe_load(path.read_text())
    data["execution"] = "configurable"
    data["execution_params"] = params
    path.write_text(yaml.safe_dump(data))
    return path


def install_configurable(monkeypatch, captured):
    import joseph_exec
    from joseph_exec import ChildOrder

    class Configurable:
        algo_id = "configurable"
        capabilities = ()
        features = ("single-physical",)
        owner_needs = ()

        def __init__(self, slices=1, api_token=None, nested=None, **extra):
            captured.append((slices, api_token, nested))

        def on_order(self, order, context):
            command = order.command
            context.sink.submit(
                ChildOrder(
                    **command.model_dump(exclude={"order_id"}),
                    order_id=command.order_id,
                    logical_order_id=command.order_id,
                )
            )

    discover = lambda: {"configurable": Configurable}
    monkeypatch.setattr(joseph_exec, "discover_execution_algos", discover)
    monkeypatch.setattr(joseph_exec.host, "discover_execution_algos", discover)


def test_execution_params_reach_algorithm_and_are_redacted(monkeypatch, tmp_path):
    captured = []
    install_configurable(monkeypatch, captured)
    config = load_config(
        configurable_config(
            tmp_path,
            {
                "slices": 3,
                "api_token": "dummy-secret",
                "nested": {"password": "nested-secret"},
                "credential": "credential-secret",
                "custom": "custom-value",
            },
        ),
        start="2025-01-02",
        end="2025-01-03",
    )
    assert captured == [(3, "dummy-secret", {"password": "nested-secret"})]
    document = _run_document(
        date(2025, 1, 2),
        date(2025, 1, 3),
        "cli",
        config,
        [],
        Path(tmp_path),
    )
    projected = document["configuration"]["execution_params"]
    assert projected["slices"] == 3
    assert projected["api_token"] == "[REDACTED]"
    assert projected["nested"]["password"] == "[REDACTED]"
    assert projected["credential"] == "[REDACTED]"
    assert projected["custom"] == "[REDACTED]"
    assert "dummy-secret" not in str(document)
    assert "nested-secret" not in str(document)
    assert "credential-secret" not in str(document)
    assert "custom-value" not in str(document)


def test_unknown_execution_param_fails_during_config(tmp_path):
    path = config_path(tmp_path)
    data = yaml.safe_load(path.read_text())
    data["execution_params"] = {"slices": 2}
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match="invalid execution parameters"):
        load_config(path, start="2025-01-02", end="2025-01-03")


def test_money_execution_param_fails_before_provider_creation(monkeypatch, tmp_path):
    from joseph_mini import batch
    from joseph_mini.batch import BatchError, run_batch

    config = load_config(config_path(tmp_path), start="2025-01-02", end="2025-01-03").model_copy(
        update={"execution_params": {"capital": 100}}
    )
    monkeypatch.setattr(
        batch,
        "discover_batch_providers",
        lambda *args, **kwargs: pytest.fail("provider created"),
    )
    with pytest.raises(BatchError, match="capital"):
        run_batch(config, base_dir=tmp_path, output=tmp_path / "out")


def test_execution_params_default_empty():
    assert BatchConfig.model_construct().execution_params == {}


def test_constructor_exception_is_safely_hidden(monkeypatch, tmp_path):
    import joseph_exec

    class SensitiveFailure:
        algo_id = "configurable"
        capabilities = ()
        features = ("single-physical",)
        owner_needs = ()

        def __init__(self, **params):
            raise RuntimeError(f"cannot use {params['credential']}")

        def on_order(self, order, context):
            raise AssertionError("not reached")

    discover = lambda: {"configurable": SensitiveFailure}
    monkeypatch.setattr(joseph_exec, "discover_execution_algos", discover)
    monkeypatch.setattr(joseph_exec.host, "discover_execution_algos", discover)
    with pytest.raises(ConfigError) as caught:
        load_config(
            configurable_config(tmp_path, {"credential": "dummy-secret"}),
            start="2025-01-02",
            end="2025-01-03",
        )
    assert "invalid execution parameters" in str(caught.value)
    assert "dummy-secret" not in str(caught.value)


def test_direct_strategy_rejects_nondefault_algorithm_before_data(monkeypatch, tmp_path):
    from joseph_mini.batch import BatchError, run_batch

    install_configurable(monkeypatch, [])
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples" / "batch-fixture"))
    monkeypatch.setattr(
        joseph_dal, "admit_capabilities", lambda *args, **kwargs: pytest.fail("data admitted")
    )
    config = load_config(
        configurable_config(tmp_path, {"slices": 3}),
        start="2025-01-02",
        end="2025-01-03",
    )
    with pytest.raises(BatchError, match="direct-quantity.*execution_params"):
        run_batch(config, base_dir=tmp_path, output=tmp_path / "out")
