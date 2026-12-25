"""Exercise the opt-in path with actual row provider admissions and an offline venue."""

from datetime import date, datetime

import pytest
import weight_stub
import yaml
from joseph_dal import AdmissionRequest, CoverageCell
from joseph_dal.row_provider import RowFetchResult, RowProviderSpec
from joseph_dal.schemas import default_registry
from test_batch_weights import env_builder, rows, run, shanghai
from test_prepare_only_margin_fields import _prepare

from joseph_mini.batch import BatchError
from joseph_mini.batch_config import ConfigError, load_config

SUPPORTED = hasattr(AdmissionRequest, "futures_v2")
candidate = pytest.mark.skipif(not SUPPORTED, reason="requires versioned futures schemas")
BAR = "future-bar"
CAT = "future-contract-catalog"
TERMS = "execution-terms"


def configure(
    tmp_path,
    monkeypatch,
    *,
    margin_class="speculative",
    bad=None,
    overnight=None,
    missing_open=False,
    delayed=False,
):
    data = rows()
    if overnight:
        data["example-bars"] = [
            row
            for row in data["example-bars"]
            if row["timestamp"] != shanghai("2025-01-02", "09:35")
        ]
    if delayed:
        for row in data["future-bar-minute"]:
            if row["timestamp"] == shanghai("2025-01-03", "09:35"):
                row["bar_timestamp"] = row["timestamp"]
                row["timestamp"] = shanghai("2025-01-03", "09:38")
    if missing_open:
        data["future-bar-minute"] = [
            row
            for row in data["future-bar-minute"]
            if row["day"] != "2025-01-03" or row["symbol"] != "CFFEX.IF2502"
        ]
    path = env_builder(tmp_path, monkeypatch)(data)
    doc = yaml.safe_load(path.read_text())
    doc["dal"]["futures_v2"] = True
    doc["accounts"][0]["margin_class"] = margin_class
    doc["dal"]["sources"].pop("execution-costs")
    calls = []

    def registration(cap):
        schema = default_registry(futures_v2=True).for_capability(cap)

        def key(row):
            return CoverageCell(cap, date.fromisoformat(str(row["day"])), row["subject"])

        def fetch(cells):
            calls.append((cap, cells))
            output = []
            evidence = {}
            for cell in cells:
                day = cell.day
                symbol = "CFFEX.IF2502"
                stamp = datetime.fromisoformat(shanghai(day.isoformat(), "09:00"))
                if cap == BAR:
                    row = {
                        "open": 3000.0,
                        "high": 3001.0,
                        "low": 2999.0,
                        "close": 3000.0,
                        "settle": 3000.0,
                        "volume": 100.0,
                        "amount": 90000000.0,
                        "amount_basis": "vendor_reported",
                        "open_interest": 2000.0,
                        "product": "CFFEX.IF",
                    }
                    stamp = datetime.fromisoformat(shanghai(day.isoformat(), "15:00"))
                elif cap == CAT:
                    row = {
                        "product": "CFFEX.IF",
                        "listing_date": date(2024, 6, 1),
                        "maturity_date": date(2025, 2, 21),
                        "multiplier": 300.0,
                        "tick_size": 0.2,
                    }
                    evidence[cell] = stamp
                else:
                    row = dict.fromkeys(schema.fields, 0.0)
                    row.update(
                        effective_from=day,
                        effective_to=day,
                        rate=0.0001,
                        margin_rate_long=0.1,
                        margin_rate_short=0.12,
                        hedge_margin_rate_long=0.08,
                        hedge_margin_rate_short=0.09,
                    )
                    if overnight and day == date(2025, 1, 3):
                        row["rate"] = 0.0002
                        stamp = datetime.fromisoformat(shanghai(day.isoformat(), overnight))
                    if bad == "late":
                        stamp = datetime.fromisoformat(shanghai(day.isoformat(), "10:00"))
                    elif bad:
                        row[bad] = None
                        row["missing"] = [bad]
                row.update(
                    day=day.isoformat(),
                    symbol=symbol,
                    subject=cell.symbol,
                    known_at=stamp,
                    timestamp=stamp,
                    field_known_at=dict.fromkeys([*row, "symbol"], stamp),
                )
                output.append(row)
            return RowFetchResult(output, completeness=evidence)

        return RowProviderSpec(
            provider_id="sample-" + cap,
            capability_id=cap,
            fields=tuple(
                f
                for f in schema.fields
                if f not in schema.conditional_fields or f == "amount_basis"
            ),
            pit_fields=schema.pit_fields,
            cell_key=key,
            fetch=fetch,
        )

    if SUPPORTED:
        plugins = {}
        for cap in (CAT, BAR, TERMS):
            reg = registration(cap)
            plugins[reg.provider_id] = reg
            doc["dal"]["sources"][cap] = [reg.provider_id]
        monkeypatch.setattr(weight_stub, "DAL_PROVIDERS", plugins, raising=False)
    path.write_text(yaml.safe_dump(doc))
    return path, calls


@pytest.mark.skipif(SUPPORTED, reason="locked host diagnostic")
def test_requires_new_dal(tmp_path, monkeypatch):
    path, _ = configure(tmp_path, monkeypatch)
    with pytest.raises(ConfigError, match="requires.*DAL"):
        load_config(path)


@candidate
@pytest.mark.parametrize("margin_class", ["speculative", "hedging"])
@pytest.mark.parametrize("timing", ["same_close", "next_open"])
def test_prepare_execute(tmp_path, monkeypatch, margin_class, timing):
    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", timing)
    path, calls = configure(tmp_path, monkeypatch, margin_class=margin_class)
    report = _prepare(tmp_path, path)
    assert report["status"] == "prepared"
    assert TERMS in report["capabilities"]
    assert "execution-costs" not in report["capabilities"]
    result = run(tmp_path, path)
    tables = result.instances["strategy-1"].tables
    fills = tables["fills"].to_pylist()
    assert fills and fills[0]["fee"] == pytest.approx(
        fills[0]["fill_quantity"] * 3000 * 300 * 0.0001
    )
    positions = tables["positions"].to_pylist()
    assert positions
    rate = 0.1 if margin_class == "speculative" else 0.08
    assert positions[0]["margin"] == pytest.approx(positions[0]["quantity"] * 3000 * 300 * rate)
    assert all(cap != "contract-observation" for cap, _ in calls)


@candidate
@pytest.mark.parametrize("bad", ["margin_rate_short", "late"])
@pytest.mark.parametrize("prepare_only", [True, False])
def test_refuse(tmp_path, monkeypatch, bad, prepare_only):
    path, _ = configure(tmp_path, monkeypatch, bad=bad)
    if prepare_only:
        report = _prepare(tmp_path, path)
        assert report["status"] != "prepared" and "IF2502" in report["error"]
        return
    with pytest.raises(BatchError, match="IF2502"):
        run(tmp_path, path)


@candidate
@pytest.mark.parametrize("mode", ["selector", "lake", "legacy_cost"])
def test_unsupported_paths_before_acquisition(tmp_path, monkeypatch, mode):
    path, calls = configure(tmp_path, monkeypatch)
    doc = yaml.safe_load(path.read_text())
    if mode == "selector":
        doc["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF%1"
    elif mode == "lake":
        doc["dal"]["lake_snapshots"] = {}
    else:
        doc["dal"]["sources"].pop(TERMS)
        doc["dal"]["sources"]["execution-costs"] = ["fixture"]
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(
        (BatchError, ValueError), match="fixed physical|lake_snapshots|execution-terms"
    ):
        _prepare(tmp_path, path)
    assert not calls


@candidate
def test_daily_decision_clock_refused_before_acquisition(tmp_path, monkeypatch):
    monkeypatch.setattr(weight_stub.WeightStub, "clock", BAR)
    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    path, calls = configure(tmp_path, monkeypatch)
    with pytest.raises(BatchError, match="intraday decision clock"):
        _prepare(tmp_path, path)
    assert not calls


@candidate
@pytest.mark.parametrize(
    "timing,known", [("next_open", "09:30"), ("next_open", "09:32"), ("same_close", "09:32")]
)
def test_overnight_fill_clock(tmp_path, monkeypatch, timing, known):
    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", timing)
    path, _ = configure(tmp_path, monkeypatch, overnight=known)
    report = _prepare(tmp_path, path)
    if timing == "next_open" and known == "09:32":
        assert report["status"] != "prepared" and "IF2502" in report["error"]
        with pytest.raises(BatchError, match="IF2502"):
            run(tmp_path, path)
        return
    assert report["status"] == "prepared"
    tables = run(tmp_path, path).instances["strategy-1"].tables
    fills = tables["fills"].to_pylist()
    assert fills[0]["submitted_at"] == "2025-01-02T15:00:00"
    if timing == "next_open":
        assert fills[0]["trading_date"] == date(2025, 1, 3)
        assert fills[0]["fee"] == pytest.approx(360.0)
    else:
        assert fills[0]["trading_date"] == date(2025, 1, 2)
        assert fills[0]["fee"] == pytest.approx(180.0)


@candidate
def test_missing_open_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    path, _ = configure(tmp_path, monkeypatch, overnight="09:30", missing_open=True)
    report = _prepare(tmp_path, path)
    assert report["status"] != "prepared" and "missing opening bar" in report["error"]
    with pytest.raises(BatchError, match="missing opening bar"):
        run(tmp_path, path)


@candidate
def test_delayed_overnight_bar_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    path, _ = configure(tmp_path, monkeypatch, overnight="09:32", delayed=True)
    report = _prepare(tmp_path, path)
    assert report["status"] != "prepared" and "bar_timestamp" in report["error"]
    with pytest.raises(BatchError, match="bar_timestamp"):
        run(tmp_path, path)
