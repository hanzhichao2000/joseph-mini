"""Settlement quality follows the admitted row into the affected account summary."""

import hashlib
import json
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import yaml

from joseph_mini.batch_config import DalConfig
from joseph_mini.settlement_quality import SettlementQuality, settlement_prices
from joseph_mini.weight_types import WeightStrategyError

DAY = date(2025, 1, 2)
AT = datetime(2025, 1, 2, 10, tzinfo=UTC)
SYMBOL = "CFFEX.IF2502"


def marked_row():
    return {
        "day": str(DAY),
        "symbol": SYMBOL,
        "timestamp": AT,
        "known_at": AT,
        "availability": {"settle": AT},
        "field_known_at": {"settle": AT},
        "settlement_estimated": True,
        "settlement_basis": "close",
        "settlement_evidence": "a" * 64,
        "settle": 3000.0,
        "close": 3000.0,
    }


def prices(rows, required, quality=None):
    return settlement_prices(
        rows, required, DAY, AT, settled_open=False, explicit_cutoff=False, quality=quality
    )


def test_research_settlement_requires_separate_bound_receipt():
    with pytest.raises(ValueError, match="requires a research input manifest"):
        DalConfig(
            sources={"future-bar": ["fixture"]},
            research_settlement={"path": "receipt.json", "sha256": "a" * 64},
        )
    with pytest.raises(WeightStrategyError, match="unauthorized"):
        prices([marked_row()], {SYMBOL})


def test_estimates_cannot_fill_another_leg_or_be_recreated_from_close():
    quality = SettlementQuality("b" * 64, [])
    row = marked_row()
    with pytest.raises(WeightStrategyError, match="settlement gap"):
        prices([row], {SYMBOL, "CFFEX.IF2503"}, quality)
    with pytest.raises(WeightStrategyError, match="settlement gap"):
        prices([{**row, "settle": None}], {SYMBOL}, quality)
    with pytest.raises(WeightStrategyError, match="settlement gap"):
        prices([{**row, "known_at": AT.replace(day=3)}], {SYMBOL}, quality)
    assert not quality.warnings


def test_strict_settlement_rejects_late_inputs_and_conflicting_prices():
    row = {
        "symbol": SYMBOL,
        "timestamp": AT,
        "known_at": AT,
        "settle": 101,
        "availability": {"settle": AT},
    }
    for name in ("known_at", "timestamp"):
        with pytest.raises(WeightStrategyError, match="settlement gap"):
            prices([{**row, name: AT.replace(day=3)}], {SYMBOL})
    other = {**row, "settle": 102}
    for observations in ([row, other], [other, row]):
        with pytest.raises(WeightStrategyError, match="conflicting settlement prices"):
            prices(observations, {SYMBOL})


def test_unused_contract_conflicts_do_not_affect_required_prices():
    row = {"symbol": SYMBOL, "timestamp": AT, "known_at": AT, "settle": 101}
    unused = dict(row, symbol="CFFEX.IF2503")
    rows = [row, unused, dict(unused, settle=102)]
    for observations in (rows, rows[::-1]):
        assert prices(observations, {SYMBOL}) == {SYMBOL: 101}
        with pytest.raises(WeightStrategyError, match="conflicting settlement prices"):
            prices(observations, {SYMBOL, unused["symbol"]})
    with pytest.raises(WeightStrategyError, match="unauthorized"):
        prices([row, dict(marked_row(), symbol=unused["symbol"])], {SYMBOL})


@pytest.mark.parametrize("explicit", [True, False])
def test_late_field_clock_cannot_be_hidden_by_row_timestamp(explicit):
    row = {
        "symbol": SYMBOL,
        "timestamp": AT,
        "known_at": AT,
        "settle": 101,
        "field_known_at": {"settle": AT.replace(day=3)},
    }
    if explicit:
        row["availability"] = {"settle": AT}
    with pytest.raises(WeightStrategyError, match="settlement (gap|clock)"):
        settlement_prices(
            [row], {SYMBOL}, DAY, AT, settled_open=False, explicit_cutoff=explicit, quality=None
        )


def test_later_observation_does_not_mask_earlier_conflict():
    earlier = AT.replace(hour=9)
    row = {"symbol": SYMBOL, "timestamp": earlier, "known_at": earlier, "settle": 101}
    rows = [row, dict(row, settle=102), dict(row, timestamp=AT, known_at=AT, settle=103)]
    for observations in (rows, rows[::-1]):
        with pytest.raises(WeightStrategyError, match="conflicting settlement prices"):
            prices(observations, {SYMBOL})


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_bound_estimate_in_overnight_batch(tmp_path, monkeypatch):
    dal = pytest.importorskip("joseph_dal.research_settlement")
    import test_batch_futures_v2 as fixture
    import weight_stub

    from joseph_mini.batch import BatchError

    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    at = AT.replace(hour=7)
    decision = dal.decide(
        dal.DailyEvidence(
            SYMBOL, DAY, 0, 3001.0, at, at, "c" * 64, "synthetic", "unit", "raw", True, True
        ),
        expected_contract=SYMBOL,
        expected_day=DAY,
        cutoff=AT,
        research_view=at,
        allow_estimate=True,
    )
    original = fixture.publish_lake
    stamped = fixture.stamped

    def marked(row, day, symbol, subject, stamp):
        result = stamped(row, day, symbol, subject, stamp)
        if day == DAY and symbol == SYMBOL:
            result.update(
                close=decision.price,
                settle=decision.price,
                settlement_estimated=True,
                settlement_basis="close",
                settlement_evidence=decision.identity,
                availability={"settle": stamp},
            )
        return result

    def publish(root, capability, *args):
        with monkeypatch.context() as local:
            if capability == fixture.BAR:
                local.setattr(fixture, "stamped", marked)
            return original(root, capability, *args)

    monkeypatch.setattr(fixture, "publish_lake", publish)
    path, bundle, pins = fixture.configure_bundle(tmp_path, monkeypatch, minute_snapshot=True)
    document = yaml.safe_load(path.read_text())
    evidence = tmp_path / "evidence.json"
    evidence.write_text(
        json.dumps(
            {
                "bundle_sha256": digest(bundle.path),
                "pin": pins[fixture.BAR],
                "policy": "research-close-v1",
                "estimates": [dict(asdict(decision), day=str(DAY), symbol=SYMBOL, basis="close")],
            },
            default=str,
        )
    )
    document["dal"]["research_inputs"] = {
        "source": "synthetic",
        "reason": "settlement",
        "scope": "research",
        "manifest_sha256": digest(bundle.path),
    }
    document["dal"]["research_settlement"] = {"path": str(evidence), "sha256": digest(evidence)}
    path.write_text(yaml.safe_dump(document))
    result = fixture.run(tmp_path, path)
    instance = result.instances["strategy-1"]
    assert any(
        row["trading_date"] == DAY and row["quantity"] > 0
        for row in instance.tables["positions"].to_pylist()
    )
    (warning,) = [w for w in instance.summary["warnings"] if w["code"] == "settlement_estimated"]
    assert warning["symbol"] == SYMBOL and warning["trading_date"] == str(DAY)
    assert warning["settlement_evidence"] == decision.identity
    assert datetime.fromisoformat(warning["cutoff"]) == AT
    assert warning["sidecar_sha256"] == digest(evidence)
    assert warning["price"] == 3001.0
    assert instance.tables["daily"].to_pylist()[0]["settlement_pnl"] == 600.0
    document["dal"]["research_settlement"]["sha256"] = "0" * 64
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(BatchError, match="invalid research settlement evidence"):
        fixture.run(tmp_path, path, "tampered")
    document["dal"].pop("research_settlement")
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(BatchError, match="research settlement requires scoped evidence"):
        fixture.run(tmp_path, path, "strict")


@pytest.mark.parametrize("hour", [15, 19])
def test_research_clock_is_independent_of_estimate_permission_and_market_time(hour):
    from weight_stub import WeightStub

    from joseph_mini.futures_inputs import FuturesInputs
    from joseph_mini.futures_plan import FuturesDayPlanner
    from joseph_mini.portfolio import EpisodeSizing

    strategy = WeightStub()
    market = FuturesInputs(strategy.products, strategy.timezone, "fixture", research=True)
    planner = FuturesDayPlanner(market, EpisodeSizing(100000), strategy)
    row = {"timestamp": AT.replace(hour=hour - 8)}
    assert planner._settlement_time(DAY, [row], set(), None, set(), set(), False) == datetime(
        2025, 1, 2, 18
    )
    assert market.quality is None
