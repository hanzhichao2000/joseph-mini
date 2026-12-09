import json
from datetime import date
from pathlib import Path

import pytest
import yaml
from joseph_dal import CoverageCell

from joseph_mini import batch
from joseph_mini.batch_cli import main


@pytest.fixture
def fixture_config(tmp_path, monkeypatch):
    fixture = Path(__file__).resolve().parents[1] / "examples" / "batch-fixture"
    monkeypatch.syspath_prepend(str(fixture))
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(fixture / "rows.json"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    credentials = tmp_path / "xdg" / "joseph" / ".env"
    credentials.parent.mkdir(parents=True)
    credentials.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
    credentials.chmod(0o600)
    config = yaml.safe_load((fixture / "config.yaml").read_text())
    config.update(start="2025-01-02", end="2025-01-03")
    return config


def command(tmp_path, config, *args):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return main(["batch", "--path-config", str(path), *args])


def test_list_declarations_without_acquisition_or_output(
    tmp_path, fixture_config, monkeypatch, capsys
):
    monkeypatch.setattr(batch, "select_preflight", lambda *a, **k: pytest.fail("acquisition"))
    assert command(tmp_path, fixture_config, "--list-capabilities") == 0
    lines = capsys.readouterr().out.splitlines()
    for name in ("trading_calendar", "contract-day", "contract-bars-5m"):
        assert f"{name}\tfixture\t1" in lines
    assert not (tmp_path / "cache").exists()
    assert not (tmp_path / "out").exists()


def test_typo_rejected_before_acquisition(tmp_path, fixture_config, monkeypatch, capsys):
    fixture_config["dal"]["sources"]["contract-bar-5m"] = ["fixture"]
    monkeypatch.setattr(batch, "select_preflight", lambda *a, **k: pytest.fail("acquisition"))
    assert command(tmp_path, fixture_config, "--dir-output", str(tmp_path / "out")) == 1
    error = capsys.readouterr().err
    assert "contract-bar-5m" in error and "contract-bars-5m" in error
    assert not (tmp_path / "out").exists()


def test_unknown_planned_demand_names_instance_after_calendar(
    tmp_path, fixture_config, monkeypatch, capsys
):
    import batch_fixture

    planned = []

    def plan(self, sessions, warmup):
        self.sessions = sessions
        self.warmup_dates = warmup
        planned.append(tuple(sessions))

    def demands(self, start, end):
        assert planned
        return [CoverageCell("contract-bar-5m", date(2025, 1, 2), "IF")]

    monkeypatch.setattr(batch_fixture.FixtureStrategy, "plan", plan, raising=False)
    monkeypatch.setattr(batch_fixture.FixtureStrategy, "demands", demands)
    original_admit = batch._admit
    admitted = []

    def admit(config, capability, *args, **kwargs):
        admitted.append(capability)
        assert capability == "trading_calendar"
        return original_admit(config, capability, *args, **kwargs)

    monkeypatch.setattr(batch, "_admit", admit)
    assert command(tmp_path, fixture_config, "--dir-output", str(tmp_path / "out")) == 1
    error = capsys.readouterr().err
    assert "strategy-1" in error and "contract-bar-5m" in error and "contract-bars-5m" in error
    assert planned and admitted and not (tmp_path / "out").exists()
