import pytest
from spot_batch_fixture import publish_fixture

from joseph_mini.batch_results import read_results
from joseph_mini.spot_batch import _Config, run_spot_batch


def test_combined_spot_configuration_accepts_pin_and_decision_start():
    config = _Config.model_validate(
        {
            "mode": "spot_daily",
            "plugins": [],
            "start": "2025-01-01",
            "end": "2025-02-01",
            "decision_start": "2025-01-20",
            "portfolio": {"accounts": [{"initial_capital": 100}], "allocation": "equal_notional"},
            "strategies": [{"klass": "Example"}],
            "dal": {
                "sources": {"bundle": ["provider"]},
                "revisions": {"bundle": ["revision"]},
                "aliases": {
                    "spot-bars": "bundle",
                    "spot-distributions": "bundle",
                    "trading_calendar": "bundle",
                },
                "expected_records": {"bundle": {"revision_id": "pin"}},
            },
        }
    )
    assert config.decision_start.isoformat() == "2025-01-20"
    assert config.dal.aliases["spot-bars"] == "bundle"


def test_nav_includes_first_session_without_decisions(tmp_path):
    revisions = publish_fixture(tmp_path)
    config = {
        "mode": "spot_daily",
        "plugins": ["spot_batch_fixture"],
        "start": "2025-01-02",
        "end": "2025-01-05",
        "portfolio": {"accounts": [{"initial_capital": 100}], "allocation": "equal_notional"},
        "strategies": [{"klass": "NoDecisionFixture"}],
        "dal": {"sources": {name: ["spot-fixture"] for name in revisions}, "revisions": revisions},
    }
    out = tmp_path / "out"
    run_spot_batch(config, base_dir=tmp_path, output=out, start=None, end=None)
    tables = read_results(out).instances["strategy-1"].tables
    assert not tables["decisions"].to_pylist()
    assert [(str(row["day"]), row["nav"]) for row in tables["nav"].to_pylist()] == [
        ("2025-01-02", "100.0"),
        ("2025-01-03", "100.0"),
    ]


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("missing", [None, "day", "event_id", "amount_per_unit"])
def test_generic_distribution_schema(tmp_path, combined, missing):
    revisions = publish_fixture(tmp_path, combined=combined, missing=missing)
    aliases = (
        {name: "bundle" for name in ("spot-bars", "spot-distributions", "trading_calendar")}
        if combined
        else {}
    )
    config = {
        "mode": "spot_daily",
        "plugins": ["spot_batch_fixture"],
        "start": "2025-01-02",
        "end": "2025-01-05",
        "replay_start": "2025-01-03",
        "portfolio": {"accounts": [{"initial_capital": 100}], "allocation": "equal_notional"},
        "strategies": [{"klass": "SpotWeightFixture"}],
        "dal": {
            "sources": {name: ["spot-fixture"] for name in revisions},
            "revisions": revisions,
            "aliases": aliases,
        },
    }
    out = tmp_path / "out"
    if missing:
        with pytest.raises(ValueError, match="missing generic distribution field"):
            run_spot_batch(config, base_dir=tmp_path, output=out, start=None, end=None)
        assert not out.exists()
    else:
        run_spot_batch(config, base_dir=tmp_path, output=out, start=None, end=None)
        tables = read_results(out).instances["strategy-1"].tables
        assert [str(row["day"]) for row in tables["nav"].to_pylist()] == ["2025-01-03"]
        assert len(tables["spot_ledger"].to_pylist()) == 4
        assert tables["spot_ledger"].to_pylist()[2]["receivables"]
