"""Tick selection must fail before providers or plugins are opened."""

import pytest

from joseph_mini.batch import BatchError, run_batch, runtime_context
from joseph_mini.batch_config import (
    BatchConfig,
    ConfigError,
    GatewayConfig,
    validate_tick_selection,
)
from joseph_mini.batch_tick_admission import TickReplayConfig


def tick_profile():
    return TickReplayConfig(
        mode="tick",
        policy="next_fresh_tick",
        resolution="microsecond",
        capability="example-ticks",
        revision="a" * 64,
        contracts=("CFFEX.IF2502", "CFFEX.IH2502"),
    )


@pytest.mark.parametrize("entry", ["runtime", "replay", "prepare"])
def test_unbound_profile_fails_before_plugin_and_publication(entry, tmp_path, monkeypatch):
    # A caller can construct a model without running Pydantic validators.
    config = BatchConfig.model_construct(
        tick_replay=tick_profile(),
        checked_gateway_id="example-checked",
        trading_gateway=GatewayConfig(klass="example-checked"),
    )
    monkeypatch.setattr(
        "joseph_mini.batch._load_plugins", lambda *args, **kwargs: pytest.fail("plugin opened")
    )
    output = tmp_path / "results"
    with pytest.raises(BatchError, match="tick batch requires host tick_batch"):
        if entry == "runtime":
            runtime_context(config)
        else:
            run_batch(config, base_dir=tmp_path, output=output, prepare_only=entry == "prepare")
    assert not output.exists()


@pytest.mark.parametrize(
    "checked_id,selected,message",
    [
        (None, "example-checked", "explicit checked gateway"),
        ("example-checked", "other", "must match"),
        ("example-checked", "example-checked", "requires host tick_batch"),
    ],
)
def test_checked_gateway_identity_stays_fail_closed(checked_id, selected, message):
    config = BatchConfig.model_construct(
        tick_replay=tick_profile(),
        checked_gateway_id=checked_id,
        trading_gateway=GatewayConfig(klass=selected),
    )
    with pytest.raises(ConfigError, match=message):
        validate_tick_selection(config)


def test_default_bar_has_no_checked_gateway_requirement():
    validate_tick_selection(BatchConfig.model_construct())


@pytest.mark.parametrize("prepare", [False, True])
def test_cli_tick_profile_is_rejected_before_runtime(tmp_path, monkeypatch, capsys, prepare):
    import yaml

    from joseph_mini.batch_cli import main

    config = {
        "start": "2025-01-02",
        "end": "2025-01-03",
        "portfolios": [{"id": "equal", "klass": "EqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 1000}],
        "strategies": [{"id": "s", "portfolio": "equal", "accounts": ["main"], "klass": "S"}],
        "dal": {"sources": {"spot-bar": ["example"]}},
        "tick_replay": tick_profile().model_dump(mode="json"),
        "checked_gateway_id": "example-checked",
        "trading_gateway": {"klass": "example-checked"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(
        "joseph_mini.batch_cli.runtime_context", lambda *args: pytest.fail("runtime opened")
    )
    output = tmp_path / "results"
    args = ["batch", "--path-config", str(path)]
    args += ["--prepare-only"] if prepare else ["--dir-output", str(output)]
    assert main(args) == 1
    assert "requires host tick_batch" in capsys.readouterr().err
    assert not output.exists()


def complete_tick_config():
    from datetime import UTC, date, datetime, timedelta

    from joseph_mini.batch_config import (
        AccountConfig,
        DalConfig,
        StrategyConfig,
        TradingSessionsConfig,
    )

    start = datetime(2025, 1, 2, 10, tzinfo=UTC)
    profile = tick_profile().model_copy(
        update={
            "window_start": start,
            "window_end": start + timedelta(seconds=1),
            "terms_file": "never.json",
            "terms_sha256": "b" * 64,
            "fee_revision": "c" * 64,
        }
    )
    return BatchConfig.model_construct(
        tick_replay=profile,
        checked_gateway_id="example-checked",
        trading_gateway=GatewayConfig(klass="example-checked"),
        start=date(2025, 1, 2),
        end=date(2025, 1, 2),
        dal=DalConfig.model_construct(
            sources={"example-ticks": ["ticks"], "trading-calendar": ["calendar"]},
            revisions={"example-ticks": ["t"], "trading-calendar": ["c"]},
            expected_records={"example-ticks": "t.json", "trading-calendar": "c.json"},
        ),
        accounts=[AccountConfig(id="main", initial_capital=1000)],
        strategies=[StrategyConfig(id="s", portfolio="p", accounts=["main"], klass="S")],
        trading_sessions=TradingSessionsConfig.model_validate(
            {"timezone": "UTC", "windows": [{"start": "10:00", "end": "11:00"}]}
        ),
    )


@pytest.mark.parametrize("entry", ["runtime", "replay"])
@pytest.mark.parametrize(
    "invalid",
    [
        "gateway",
        "capital",
        "cutoff",
        "default-algo",
        "algo",
        "decision",
        "confirmation",
        "confirmation-null",
        "close",
    ],
)
def test_complete_profile_rejects_unsupported_settings_before_data(
    entry, invalid, tmp_path, monkeypatch
):
    import joseph_trading_gw.host

    from joseph_mini.batch_config import AccountConfig

    config = complete_tick_config()
    if invalid == "capital":
        config.accounts = [AccountConfig.model_construct(id="main", initial_capital=-1)]
    elif invalid == "cutoff":
        config = config.model_copy(update={"settlement_cutoffs": {}})
    elif invalid == "default-algo":
        config = config.model_copy(update={"execution": "immediate"})
    elif invalid == "algo":
        config = config.model_copy(update={"execution": "other"})
    elif invalid == "decision":
        config = config.model_copy(update={"decision_cutoffs": {}})
    elif invalid in ("confirmation", "confirmation-null"):
        value = {} if invalid == "confirmation" else None
        config = config.model_copy(update={"close_confirmation_cutoffs": value})
    elif invalid == "close":
        config = config.model_copy(update={"session_close": {}})

    def gateways():
        if invalid != "gateway":
            pytest.fail("gateway discovery reached for invalid configuration")
        return {}

    monkeypatch.setattr(joseph_trading_gw.host, "discover_gateways", gateways)
    monkeypatch.setattr(
        "joseph_mini.batch._load_plugins", lambda *args, **kwargs: pytest.fail("plugin opened")
    )
    output = tmp_path / "results"
    with pytest.raises(BatchError, match="tick host admission failed"):
        if entry == "runtime":
            runtime_context(config)
        else:
            run_batch(config, base_dir=tmp_path, output=output)
    assert not output.exists()


def test_failed_tick_publication_leaves_no_partial_output(tmp_path, monkeypatch):
    from datetime import date

    import joseph_mini.batch_tick_host

    config = BatchConfig.model_construct(
        tick_replay=tick_profile(), start=date(2025, 1, 2), end=date(2025, 1, 2)
    )
    monkeypatch.setattr("joseph_mini.batch._validate_tick_host", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        joseph_mini.batch_tick_host, "assemble_tick_instance", lambda *a, **k: object()
    )

    def fail_write(path, *args, **kwargs):
        (path / "partial").write_text("incomplete")
        raise OSError("synthetic write failure")

    monkeypatch.setattr("joseph_mini.batch.write_results", fail_write)
    output = tmp_path / "results"
    with pytest.raises(BatchError, match="publication failed"):
        run_batch(config, base_dir=tmp_path, output=output)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


def test_tick_configuration_rejects_submicrosecond_before_parsing():
    data = tick_profile().model_dump()
    data["window_start"] = "2025-01-02T10:00:00.000000001+00:00"
    with pytest.raises(ValueError, match="microsecond precision"):
        TickReplayConfig.model_validate(data)


@pytest.mark.parametrize(
    "text",
    [
        "2025-01-02T10:00:00.0000009+00:00",
        "20250102T100000.0000009Z",
        "2025-01-02T10:00:00,0000009+00:00",
        "2025-01-02T10:00:00+00:00:00.0000009",
    ],
)
def test_tick_rejects_submicrosecond_iso_forms_before_conversion(text):
    data = tick_profile().model_dump()
    data["window_start"] = text
    with pytest.raises(ValueError, match="microsecond precision"):
        TickReplayConfig.model_validate(data)


@pytest.mark.parametrize("merge", [False, True])
def test_tick_yaml_rejects_unquoted_nanoseconds_before_conversion(tmp_path, monkeypatch, merge):
    from joseph_mini.batch_cli import main
    from joseph_mini.batch_config import read_config

    raw = "window_start: 2025-01-02T10:00:00.0000009+00:00\n"
    text = (
        "defaults: &defaults\n  tick_replay:\n    " + raw + "<<: *defaults\n"
        if merge
        else "tick_replay:\n  " + raw
    )
    config = tmp_path / "batch.yaml"
    config.write_text(text)
    with pytest.raises(ValueError, match="microsecond precision"):
        read_config(config)
    monkeypatch.setattr("joseph_mini.batch_cli.runtime_context", lambda *_: pytest.fail("runtime"))
    out = tmp_path / "results"
    assert main(["batch", "--path-config", str(config), "--dir-output", str(out)]) == 1
    assert not out.exists()


def test_bar_yaml_timestamp_loading_is_unchanged(tmp_path):
    from datetime import datetime

    from joseph_mini.batch_config import read_config

    config = tmp_path / "bar.yaml"
    config.write_text("value: 2025-01-02T10:00:00.0000009+00:00\n")
    value = read_config(config)["value"]
    assert isinstance(value, datetime) and value.microsecond == 0


def test_tick_config_serialization_preserves_unset_defaults():
    import json

    config = complete_tick_config()
    unset = (
        "execution",
        "settlement_cutoffs",
        "decision_cutoffs",
        "close_confirmation_cutoffs",
        "session_close",
    )
    for data in (
        config.model_dump(),
        json.loads(config.model_dump_json()),
        config.model_dump(exclude_unset=True),
    ):
        assert not any(name in data for name in unset)
    bar = config.model_copy(update={"tick_replay": None}).model_dump()
    assert bar["execution"] == "immediate"
    assert bar["settlement_cutoffs"] is None and bar["session_close"] is None


@pytest.mark.parametrize(
    "name,value",
    [
        ("execution", "immediate"),
        ("settlement_cutoffs", None),
        ("decision_cutoffs", None),
        ("close_confirmation_cutoffs", None),
        ("session_close", None),
    ],
)
def test_tick_config_serialization_keeps_explicit_rejected_fields(name, value):
    import json

    config = complete_tick_config().model_copy(update={name: value})
    data = json.loads(config.model_dump_json())
    assert name in data and data[name] == value
    assert name not in config.model_dump(exclude={name})
    if value is None:
        assert name not in config.model_dump(exclude_none=True)
    assert name not in config.model_dump(exclude_defaults=True)
