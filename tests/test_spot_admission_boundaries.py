import json
from pathlib import Path

import pytest
from joseph_dal.exceptions import RevisionVerificationError
from spot_batch_fixture import SpotFixtureProvider, publish_fixture

from joseph_mini.batch_results import read_results
from joseph_mini.spot_batch import run_spot_batch


def config_for(revisions, *, combined=False, strategy="SpotWeightFixture"):
    return {
        "mode": "spot_daily",
        "plugins": ["spot_batch_fixture"],
        "start": "2025-01-02",
        "end": "2025-01-05",
        "portfolio": {"accounts": [{"initial_capital": 100}], "allocation": "equal_notional"},
        "strategies": [{"klass": strategy}],
        "dal": {
            "sources": {name: ["spot-fixture"] for name in revisions},
            "revisions": revisions,
            "aliases": (
                {name: "bundle" for name in ("spot-bars", "spot-distributions", "trading_calendar")}
                if combined
                else {}
            ),
        },
    }


def run(config, root, name):
    output = root / name
    run_spot_batch(config, base_dir=root, output=output, start=None, end=None)
    return read_results(output).instances["strategy-1"].tables


@pytest.mark.parametrize("combined", [False, True])
def test_expected_record_pin_rejects_receipt_and_provider_record_override(
    tmp_path, combined, monkeypatch
):
    revisions = publish_fixture(tmp_path, combined=combined)
    capability = "bundle" if combined else "spot-bars"
    record = json.loads((Path(revisions[capability][0]) / "receipt.json").read_text())
    config = config_for(revisions, combined=combined)
    config["dal"]["expected_records"] = {capability: record}
    assert len(run(config, tmp_path, "positive")["fills"].to_pylist()) == 1
    pin = dict(record)
    pin["revision_id"] = "untrusted-other-revision"
    config["dal"]["expected_records"][capability] = pin
    provider_called = []

    def provider_override(revision):
        provider_called.append(revision)
        raise AssertionError("provider must not replace the protected pin")

    monkeypatch.setattr(SpotFixtureProvider, "coverage", provider_override)
    with pytest.raises(RevisionVerificationError, match="revision pin mismatch"):
        run(config, tmp_path, "rejected")
    assert not provider_called
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("missing", ["calendar", "bar"])
def test_missing_calendar_or_trading_bar_fails_closed(tmp_path, combined, missing):
    options = (
        {"missing_calendar": "2025-01-03"}
        if missing == "calendar"
        else {"missing_bar": "2025-01-03"}
    )
    revisions = publish_fixture(tmp_path, combined=combined, **options)
    config = config_for(revisions, combined=combined)
    with pytest.raises(ValueError):
        run(config, tmp_path, "rejected")
    assert not (tmp_path / "rejected").exists()


def test_warmup_boundary_dispatches_last_warmup_signal_and_starts_nav_at_replay(tmp_path):
    revisions = publish_fixture(tmp_path)
    config = config_for(revisions, strategy="InsufficientWarmupWeightFixture")
    config.update(decision_start="2025-01-02", replay_start="2025-01-03")
    with pytest.raises(ValueError, match="insufficient warmup"):
        run(config, tmp_path, "rejected")
    assert not (tmp_path / "rejected").exists()
    config["strategies"][0]["klass"] = "WarmupWeightFixture"
    tables = run(config, tmp_path, "positive")
    assert [x["as_of"][:10] for x in tables["decisions"].to_pylist()] == ["2025-01-02"]
    assert [x["timestamp"][:10] for x in tables["fills"].to_pylist()] == ["2025-01-03"]
    assert [str(x["day"]) for x in tables["nav"].to_pylist()] == ["2025-01-03"]
