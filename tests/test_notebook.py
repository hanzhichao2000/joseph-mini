import os
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest
import yaml

from joseph_mini import notebook as batch
from joseph_mini.experimental.performance import performance


def settings():
    return {
        "start": date(2024, 1, 2),
        "end": date(2024, 1, 3),
        "dal": {"sources": {"spot-bar": ["provider"], "trading-calendar": ["provider"]}},
        "strategies": [
            {
                "id": "one",
                "accounts": ["account"],
                "klass": "example.Strategy",
                "params": {"password": "hidden", "k": 2},
            }
        ],
    }


def test_frozen_inputs_and_redaction(tmp_path, monkeypatch, capsys):
    source = tmp_path / "batch.yaml"
    source.write_text(yaml.safe_dump(settings()))
    root = tmp_path / "secret-root"
    (root / "expected").mkdir(parents=True)
    for capability in ("spot-bar", "trading-calendar"):
        (root / capability).mkdir()
        (root / "expected" / f"{capability}.json").write_text("[]")
    monkeypatch.setenv("DATA_ROOT", str(root))
    config = batch.load(source, revisions_root=root)
    assert config.data["dal"]["revisions"]["spot-bar"] == [str(root / "spot-bar")]
    assert config.data["dal"]["expected_records"]["spot-bar"] == str(
        root / "expected/spot-bar.json"
    )
    batch.show_config(config)
    out = capsys.readouterr().out
    assert "example.Strategy" in out and "secret-root" not in out and "hidden" not in out
    (root / "expected/trading-calendar.json").unlink()
    with pytest.raises(ValueError, match="Cannot load"):
        batch.load(source, revisions_root=root)
    assert "revisions" not in batch.load(source).data["dal"]


def test_reject_existing_bindings_and_path_traversal(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("DATA_ROOT", str(root))
    path = tmp_path / "batch.yaml"
    data = settings()
    data["dal"]["revisions"] = {"spot-bar": ["existing"]}
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        batch.load(path, revisions_root=root)
    data["dal"] = {"sources": {"../escape": ["provider"]}}
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        batch.load(path, revisions_root=root)


def published():
    dates = [date(2024, 1, 2), date(2024, 1, 3)]
    daily = pa.table({"trading_date": pa.array(dates, type=pa.date32()), "equity": [100.0, 110.0]})
    instance = SimpleNamespace(tables={"daily": daily}, summary={"total_fees": 1.0})
    run = {
        "strategies": [{"instance_id": "one", "account": "account", "budget": 100.0}],
        "account_daily": [{"account": "account", "trading_date": d.isoformat()} for d in dates],
    }
    return SimpleNamespace(manifest={"status": "complete"}, run=run, instances={"one": instance})


def test_results_validation_and_performance(tmp_path, monkeypatch, capsys):
    pytest.importorskip("exchange_calendars")
    source = tmp_path / "batch.yaml"
    run = batch.Run(batch.Config(settings(), source), tmp_path / "out", tmp_path)
    result = published()
    monkeypatch.setattr(batch, "_read_results", lambda _: result)
    checked = batch.read_results(run, calendar="XSHG")
    assert "Results: 1 account, 2 sessions; run" in capsys.readouterr().out
    report = performance(checked)
    assert report.net.loc["one", "Net P&L"] == 10.0
    assert report.net.loc["one", "Fees"] == 1.0
    assert report.summary.loc["Total return (%)", "one"] == 10.0
    assert report.annual_returns.loc[2024, "one"] == 10.0
    result.run["account_daily"].pop()
    with pytest.raises(RuntimeError, match="failed validation"):
        batch.read_results(run, calendar="XSHG")
    assert (tmp_path / "diagnostic.log").is_file()


def test_missing_account_and_wrong_owner_are_rejected(tmp_path, monkeypatch):
    pytest.importorskip("exchange_calendars")
    run = batch.Run(batch.Config(settings(), tmp_path / "batch.yaml"), tmp_path / "out", tmp_path)
    result = published()
    monkeypatch.setattr(batch, "_read_results", lambda _: result)
    result.run["strategies"][0]["account"] = "other"
    with pytest.raises(RuntimeError):
        batch.read_results(run, calendar="XSHG")
    result.run["strategies"][0]["account"] = "account"
    result.run["account_daily"] = []
    with pytest.raises(RuntimeError):
        batch.read_results(run, calendar="XSHG")


def test_failed_cli_logs_are_private_and_error_redacted(tmp_path, monkeypatch):
    import joseph_mini

    monkeypatch.setattr(batch.tempfile, "mkdtemp", lambda **_: str(tmp_path))
    monkeypatch.setattr(
        batch.shutil, "which", lambda _: str(Path(batch.sys.executable).with_name("joseph"))
    )
    monkeypatch.setattr(
        batch.sysconfig,
        "get_path",
        lambda _: str(Path(joseph_mini.__file__).resolve().parent.parent),
    )
    monkeypatch.setenv("PYTHONPATH", "secret python path")

    def failed(*args, **kwargs):
        assert "PYTHONPATH" not in kwargs["env"]
        assert kwargs["cwd"] == tmp_path
        kwargs["stdout"].write("private")
        kwargs["stderr"].write("secret value")
        return SimpleNamespace(wait=lambda: 3)

    monkeypatch.setattr(batch.subprocess, "Popen", failed)
    config = batch.Config(settings(), tmp_path / "batch.yaml")
    with pytest.raises(RuntimeError) as caught:
        batch.run(config)
    assert "secret value" not in str(caught.value) and str(tmp_path) not in str(caught.value)
    assert caught.value._render_traceback_() == [str(caught.value)]
    assert (tmp_path / "stderr.log").read_text() == "secret value"
    assert (tmp_path.stat().st_mode & 0o077) == 0


def test_second_synthetic_report_and_unbounded_baselines(monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result = published()
    instance = result.instances["one"]
    for i in range(7):
        name = f"baseline_{i}"
        result.instances[name] = instance
        result.run["strategies"].append({"instance_id": name, "account": name, "budget": 100.0})
    report = performance(result)
    assert list(report.net.columns) == ["Net P&L", "Fees"]
    assert list(report.summary.index) == [
        "Total return (%)",
        "CAGR (%)",
        "Volatility (%)",
        "Max drawdown (%)",
        "Sharpe",
        "Calmar",
    ]
    assert len(report.values.columns) == 8
    monkeypatch.setattr(plt, "show", lambda: None)
    report.plot(strategies=["one"])
    top, bottom = plt.gcf().axes
    assert len(top.lines) == 8
    assert top.lines[-1].get_color() == bottom.lines[0].get_color()
    import pandas as pd

    with pd.option_context("display.max_columns", 2, "display.width", 30):
        assert "baseline_6" in repr(report.summary)
    with pytest.raises(ValueError, match="unknown strategy"):
        report.plot(strategies=["missing"])
    plt.close("all")


def test_new_schedule_display_and_corrupt_results(tmp_path, monkeypatch, capsys):
    pytest.importorskip("exchange_calendars")
    data = settings()
    data["strategies"][0]["schedule"] = {
        "at": "trading_day_close",
        "every_trading_days": 5,
        "once_when_ready": True,
    }
    source = tmp_path / "batch.yaml"
    source.write_text(yaml.safe_dump(data))
    config = batch.load(source)
    batch.show_config(config)
    shown = capsys.readouterr().out
    assert "example.Strategy" in shown and "trading_day_close" in shown
    run = batch.Run(config, tmp_path / "output", tmp_path)

    def corrupt(_):
        raise ValueError("private corrupt record")

    monkeypatch.setattr(batch, "_read_results", corrupt)
    with pytest.raises(RuntimeError) as error:
        batch.read_results(run, calendar="XSHG")
    assert "private corrupt record" not in str(error.value)
    assert error.value._render_traceback_() == [str(error.value)]


def test_grouped_preview_hides_sensitive_values_and_checks_dates(tmp_path, capsys):
    data = settings()
    data["mode"] = "event"
    data["trading_gateway"] = {"klass": "sample.gateway.Gateway", "params": {"commission_bp": 5}}
    data["factors"] = [{"id": "risk", "klass": "sample.factors.Risk", "params": {"lookback": 3}}]
    data["portfolios"] = [
        {"id": "p1", "klass": "sample.alloc.Equal", "params": {"gross": 1}},
        {"id": "p2", "klass": "sample.alloc.Equal", "params": {"gross": 1}},
        {"id": "p3", "klass": "sample.alloc.Inverse", "params": {"factor": "risk"}},
    ]
    data["strategies"][0].update(
        portfolio="p1",
        signals=["score"],
        schedule={
            "at": "trading_day_close",
            "every_trading_days": 5,
            "once_when_ready": True,
        },
    )
    batch.show_config(batch.Config(data, tmp_path / "private"))
    text = capsys.readouterr().out
    for expected in (
        "sample.gateway.Gateway",
        "commission_bp=5",
        "sample.alloc.Equal",
        "sample.alloc.Inverse",
        "factor=risk",
        "once when ready",
        "every 5",
        "portfolio=p1",
        "signals=score",
        "event",
    ):
        assert expected in text
    assert text.count("sample.alloc.Equal") == 1
    assert "hidden" not in text and "private" not in text
    data["start"] = "/private/secret"
    with pytest.raises(ValueError, match="valid start and end dates"):
        batch.show_config(batch.Config(data, tmp_path / "private"))
    assert "secret" not in capsys.readouterr().out


def test_notebook_errors_hide_traceback_and_leave_unexpected_errors_visible(tmp_path, monkeypatch):
    with pytest.raises(ValueError) as error:
        batch.load(tmp_path / "sensitive-missing-path")
    assert error.value._render_traceback_() == ["Cannot load configuration or frozen inputs."]
    assert "sensitive" not in repr(error.value._render_traceback_())

    def unexpected(_):
        raise ZeroDivisionError("unexpected bug")

    monkeypatch.setattr(batch, "read_config", unexpected)
    source = tmp_path / "config.yaml"
    source.write_text("dal: {}")
    with pytest.raises(ZeroDivisionError, match="unexpected bug"):
        batch.load(source)


def test_display_universe_symbols_without_daily_price_policy(capsys, tmp_path):
    data = settings()
    data["decision_path"] = "composed"
    data["dal"]["corporate_actions"] = {"source": "spot-bar"}
    data["universe"] = {
        "symbols": [{"symbol": "SHFE.rb@1"}, {"symbol": "SHFE.cu*1"}],
        "filters": {"futures": {"private": "hidden"}},
    }
    batch.show_config(batch.Config(data, tmp_path / "config.yaml"))
    out = capsys.readouterr().out
    assert "SHFE.rb@1, SHFE.cu*1" in out
    assert "hidden" not in out
    assert "raw close" not in out


def test_display_dal_selector_with_safe_punctuation(capsys, tmp_path):
    data = settings()
    data["universe"] = {"symbols": [{"symbol": "SHFE.rb-test%1"}]}
    batch.show_config(batch.Config(data, tmp_path / "config.yaml"))
    assert "SHFE.rb-test%1" in capsys.readouterr().out


@pytest.mark.parametrize("symbol", ["CFFEX.IF%1%1", "SHFE.rb/private%1"])
def test_display_rejects_malformed_or_unsafe_selector(tmp_path, symbol):
    data = settings()
    data["universe"] = {"symbols": [{"symbol": symbol}]}
    with pytest.raises(ValueError, match="Invalid configuration identity"):
        batch.show_config(batch.Config(data, tmp_path / "config.yaml"))


@pytest.mark.parametrize(("bars", "calendar"), [("spot-bar", "trading-calendar")])
def test_display_declared_inputs_and_price_policy(capsys, tmp_path, bars, calendar):
    data = settings()
    data["decision_path"] = "composed"
    data["universe"] = [{"symbol": "SSE.510300"}]
    data["dal"]["sources"] = {bars: ["provider"], calendar: ["provider"]}
    data["dal"]["corporate_actions"] = {"source": bars}
    data["strategies"][0]["schedule"] = {"at": "trading_day_close", "every_trading_days": 5}
    data["factors"] = [{"id": "f", "klass": "Momentum", "inputs": ["adj_close"]}]
    batch.show_config(batch.Config(data, tmp_path / "config.yaml"))
    out = capsys.readouterr().out
    assert "SSE.510300" in out
    assert f"Corporate actions: {bars}" in out
    assert "inputs=adj_close" in out
    assert "Execution and valuation: raw close" in out
    data["dal"] = {"sources": {"futures_open": ["provider"]}}
    data["execution"] = "next_open"
    batch.show_config(batch.Config(data, tmp_path / "config.yaml"))
    assert "raw close" not in capsys.readouterr().out


def test_account_action_examples_after_result_validation(tmp_path, monkeypatch, capsys):
    pytest.importorskip("exchange_calendars")
    data = settings()
    data["dal"]["corporate_actions"] = {"source": "spot-bar"}
    run = batch.Run(batch.Config(data, tmp_path / "batch.yaml"), tmp_path / "out", tmp_path)
    result = published()
    result.run["strategies"][0]["identity"] = {
        "source_actions": {"distributions": 2, "conversions": 0, "halts": 0}
    }
    result.instances["one"].tables["daily"] = (
        result.instances["one"]
        .tables["daily"]
        .append_column(
            "corporate_actions",
            pa.array(['[{"action":"dividend_accrued","symbol":"S","amount":2}]', "[]"]),
        )
    )
    monkeypatch.setattr(batch, "_read_results", lambda _: result)
    batch.read_results(run, calendar="XSHG")
    out = capsys.readouterr().out
    assert "2 distributions" in out and "1 accruals" in out
    del result.run["strategies"][0]["identity"]
    with pytest.raises(batch.NotebookRunError):
        batch.read_results(run, calendar="XSHG")


def test_progress_uses_dedicated_safe_events(tmp_path, monkeypatch):
    ipy_display = pytest.importorskip("IPython.display")

    import joseph_mini

    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(batch.tempfile, "mkdtemp", lambda **_: str(tmp_path))
    monkeypatch.setattr(
        batch.shutil, "which", lambda _: str(Path(batch.sys.executable).with_name("joseph"))
    )
    monkeypatch.setattr(
        batch.sysconfig,
        "get_path",
        lambda _: str(Path(joseph_mini.__file__).resolve().parent.parent),
    )
    shown = []

    class Handle:
        def update(self, value):
            shown.append(value)

    monkeypatch.setattr(
        ipy_display, "display", lambda value, **_: (shown.append(value), Handle())[1]
    )

    def start(args, **kwargs):
        assert "secret" not in str(args)
        kwargs["stderr"].write("secret diagnostic")
        os.write(kwargs["pass_fds"][0], b"replay 1 2\nsecret diagnostic\n")
        return SimpleNamespace(wait=lambda: 1)

    monkeypatch.setattr(batch.subprocess, "Popen", start)
    with pytest.raises(batch.NotebookRunError):
        batch.run(batch.Config(settings(), tmp_path / "batch.yaml"), progress=True)
    assert shown == ["Batch: starting", batch.progress_text("replay", 1, 2), "Batch failed"]
    assert "50%" in shown[1]
    assert (tmp_path / "stderr.log").read_text() == "secret diagnostic"


def test_progress_counts_sessions_across_accounts():
    from joseph_mini.batch_progress import ReplayProgress

    seen = []
    replay = ReplayProgress(lambda *event: seen.append(event), [2, 3])
    for _ in range(5):
        replay.advance()
    assert seen == [("replay", i, 5) for i in range(6)]


def test_show_month_end_declarations_without_execution_claims(capsys):
    data = settings()
    data["decision_path"] = "composed"
    data["universe"] = [{"symbol": "NYSE_ARCA.SPY"}]
    data["factors"] = [
        {
            "id": "trend",
            "klass": "example.Momentum",
            "inputs": ["adj_close"],
            "sampling": "month_end",
            "params": {"lookback": 12},
        }
    ]
    data["strategies"][0].update(
        signals=["score"],
        auxiliary_signals={"score": ["NYSE_ARCA.BIL"]},
        schedule={"at": "month_last_close", "once_when_ready": True},
    )
    batch.show_config(batch.Config(data, Path("batch.yaml")))
    shown = capsys.readouterr().out
    assert "inputs=adj_close" in shown and "sampling=month_end" in shown
    assert "auxiliary_signals (read-only): score=NYSE_ARCA.BIL" in shown
    assert "month_last_close, once when ready" in shown
    assert "every" not in shown and "Execution and valuation" not in shown
