"""Exercise fixed futures with actual row provider admissions and an offline venue."""

import json
from datetime import date, datetime
from pathlib import Path

import pytest
import weight_stub
import yaml
from joseph_dal import CoverageCell
from joseph_dal.row_provider import RowFetchResult, RowProviderSpec
from joseph_dal.schemas import default_registry
from test_batch_weights import env_builder, rows, run, shanghai
from test_prepare_only_margin_fields import _prepare

from joseph_mini.batch import BatchError
from joseph_mini.batch_config import ConfigError, load_config

BAR = "future-bar"
CAT = "future-contract-catalog"
TERMS = "execution-terms"


def sample_row(cap, day, symbol="CFFEX.IF2502"):
    """One unstamped v2 row and its availability clock."""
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
        return row, datetime.fromisoformat(shanghai(day.isoformat(), "15:00"))
    if cap == CAT:
        return {
            "product": "CFFEX.IF",
            "listing_date": date(2024, 6, 1),
            "maturity_date": date(2025, 2, 21) if symbol == "CFFEX.IF2502" else date(2025, 3, 21),
            "multiplier": 300.0,
            "tick_size": 0.2,
        }, stamp
    row = dict.fromkeys(default_registry().for_capability(cap).fields, 0.0)
    other = symbol != "CFFEX.IF2502"
    row.update(
        effective_from=day,
        effective_to=day,
        rate=0.0009 if other else 0.0001,
        margin_rate_long=0.3 if other else 0.1,
        margin_rate_short=0.12,
        hedge_margin_rate_long=0.3 if other else 0.08,
        hedge_margin_rate_short=0.09,
    )
    return row, stamp


def stamped(row, day, symbol, subject, stamp):
    row.update(
        day=day.isoformat(),
        symbol=symbol,
        subject=subject,
        known_at=stamp,
        timestamp=stamp,
        field_known_at=dict.fromkeys([*row, "symbol"], stamp),
    )
    return row


def sample_spec(provider_id, cap, key, fetch, **extra):
    schema = default_registry().for_capability(cap)
    return RowProviderSpec(
        provider_id=provider_id,
        capability_id=cap,
        fields=tuple(
            f for f in schema.fields if f not in schema.conditional_fields or f == "amount_basis"
        ),
        pit_fields=schema.pit_fields,
        cell_key=key,
        fetch=fetch,
        **extra,
    )


def configure(
    tmp_path,
    monkeypatch,
    *,
    margin_class="speculative",
    bad=None,
    overnight=None,
    missing_open=False,
    delayed=False,
    rate=None,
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
    doc["accounts"][0]["margin_class"] = margin_class
    doc["dal"]["sources"].pop("execution-costs")
    calls = []

    def registration(cap):
        def key(row):
            return CoverageCell(cap, date.fromisoformat(str(row["day"])), row["subject"])

        def fetch(cells):
            calls.append((cap, cells))
            output = []
            evidence = {}
            for cell in cells:
                day = cell.day
                row, stamp = sample_row(cap, day)
                if cap == CAT:
                    evidence[cell] = stamp
                elif cap == TERMS:
                    if rate is not None:
                        row["rate"] = rate
                    if overnight and day == date(2025, 1, 3):
                        row["rate"] = 0.0002
                        stamp = datetime.fromisoformat(shanghai(day.isoformat(), overnight))
                    if bad == "late":
                        stamp = datetime.fromisoformat(shanghai(day.isoformat(), "10:00"))
                    elif bad:
                        row[bad] = None
                        row["missing"] = [bad]
                output.append(stamped(row, day, "CFFEX.IF2502", cell.symbol, stamp))
            return RowFetchResult(output, completeness=evidence)

        return sample_spec("sample-" + cap, cap, key, fetch)

    plugins = {}
    for cap in (CAT, BAR, TERMS):
        reg = registration(cap)
        plugins[reg.provider_id] = reg
        doc["dal"]["sources"][cap] = [reg.provider_id]
    monkeypatch.setattr(weight_stub, "DAL_PROVIDERS", plugins, raising=False)
    path.write_text(yaml.safe_dump(doc))
    return path, calls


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


@pytest.mark.parametrize("bad", ["margin_rate_short", "late"])
@pytest.mark.parametrize("prepare_only", [True, False])
def test_refuse(tmp_path, monkeypatch, bad, prepare_only):
    path, _ = configure(tmp_path, monkeypatch, bad=bad)
    if prepare_only:
        report = _prepare(tmp_path, path)
        assert report["status"] != "prepared" and "IF2502" in report["error"]
        if bad == "margin_rate_short":
            assert bad in report["error"]
        return
    with pytest.raises(BatchError, match="IF2502") as error:
        run(tmp_path, path)
    if bad == "margin_rate_short":
        assert bad in str(error.value)


@pytest.mark.parametrize("mode", ["selector", "lake", "lake_selector", "lake_empty", "legacy_cost"])
def test_unsupported_paths_before_acquisition(tmp_path, monkeypatch, mode):
    path, calls = configure(tmp_path, monkeypatch)
    doc = yaml.safe_load(path.read_text())
    lake = {cap: {"root": "lake", "digest": "0" * 64} for cap in (CAT, TERMS)}
    if mode in {"selector", "lake_selector"}:
        doc["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF%1"
    if mode == "selector":
        doc["universe"] = {"plugins": ["futures"], "filters": {}}
    if mode == "lake":
        lake["spot-bar"] = {"root": "lake", "digest": "0" * 64}
    if mode.startswith("lake"):
        doc["dal"]["lake_snapshots"] = {} if mode == "lake_empty" else lake
    if mode == "legacy_cost":
        doc["dal"]["sources"].pop(TERMS)
        doc["dal"]["sources"]["execution-costs"] = ["fixture"]
    path.write_text(yaml.safe_dump(doc))
    match = {
        "lake": "lake_snapshots does not support spot-bar",
        "selector": "single fixed physical futures contract",
        "lake_selector": "fixed physical futures contract",
    }.get(mode, "fixed physical|lake_snapshots|execution-terms")
    with pytest.raises((BatchError, ValueError), match=match):
        _prepare(tmp_path, path)
    assert not calls


def test_daily_decision_clock_refused_before_acquisition(tmp_path, monkeypatch):
    monkeypatch.setattr(weight_stub.WeightStub, "clock", BAR)
    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    path, calls = configure(tmp_path, monkeypatch)
    with pytest.raises(BatchError, match="intraday decision clock"):
        _prepare(tmp_path, path)
    assert not calls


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


def test_missing_open_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    path, _ = configure(tmp_path, monkeypatch, overnight="09:30", missing_open=True)
    report = _prepare(tmp_path, path)
    assert report["status"] != "prepared" and "missing opening bar" in report["error"]
    with pytest.raises(BatchError, match="missing opening bar"):
        run(tmp_path, path)


def test_delayed_overnight_bar_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    path, _ = configure(tmp_path, monkeypatch, overnight="09:32", delayed=True)
    report = _prepare(tmp_path, path)
    assert report["status"] != "prepared" and "bar_timestamp" in report["error"]
    with pytest.raises(BatchError, match="bar_timestamp"):
        run(tmp_path, path)


LAKE_DAYS = {
    BAR: (date(2024, 12, 31), date(2025, 1, 2), date(2025, 1, 3)),
    CAT: (date(2024, 12, 31), date(2025, 1, 2), date(2025, 1, 3)),
    TERMS: (date(2024, 12, 31), date(2025, 1, 2), date(2025, 1, 3)),
}


def publish_lake(root, cap, contracts, days):
    """Export sample rows through DAL and publish one immutable snapshot."""
    from joseph_dal.contract_binding import ContractBinding
    from joseph_dal.export import export_window
    from joseph_dal.lake_snapshot import Cutover, LakeExport, publish_snapshot
    from joseph_dal.row_registration import register_row_provider

    registry = default_registry()
    subject = {BAR: "CFFEX.IF2502", CAT: "CFFEX.IF", TERMS: None}[cap]

    def fetch(cells):
        output, evidence = [], {}
        for cell in cells:
            for symbol in contracts:
                row, stamp = sample_row(cap, cell.day, symbol)
                output.append(stamped(row, cell.day, symbol, cell.symbol, stamp))
            if cap == CAT:
                evidence[cell] = sample_row(cap, cell.day)[1]
        return RowFetchResult(output, completeness=evidence)

    def key(row):
        return CoverageCell(cap, date.fromisoformat(str(row["day"])), row["subject"])

    def sessions(cells):
        return [
            {
                "day": c.day.isoformat(),
                "symbol": None,
                "is_trading": c.day.isoformat() in {d.isoformat() for d in days},
                "known_at": c.day.isoformat() + "T00:00:00+00:00",
            }
            for c in cells
        ]

    calendar = RowProviderSpec(
        provider_id="lake-calendar",
        capability_id="trading-calendar",
        fields=("is_trading",),
        pit_fields=(),
        cell_key=lambda row: CoverageCell("trading-calendar", date.fromisoformat(row["day"]), None),
        fetch=sessions,
    )
    source = sample_spec("vendor-" + cap, cap, key, fetch)
    providers = {
        spec.provider_id: register_row_provider(spec, registry=registry)
        for spec in (calendar, source)
    }
    root.mkdir()
    doc = export_window(
        source.provider_id,
        cap,
        start=days[0],
        end=days[-1],
        providers=providers,
        symbols=[subject] if subject else None,
        sources={"trading-calendar": [calendar.provider_id]},
        lake_dir=root / "batch",
        contract_binding=(
            ContractBinding({("CFFEX.IF", day): tuple(contracts) for day in days})
            if cap == TERMS
            else None
        ),
    )
    fetched = datetime.fromisoformat("2025-01-04T00:00:00+00:00")
    times = {r["record"]["revision_id"]: fetched for c in doc["chunks"] for r in c["revisions"]}
    return publish_snapshot(
        root,
        [LakeExport(doc, times, "UTC", "units", "v1", "identity")],
        [CoverageCell(cap, day, subject) for day in days],
        cutover=Cutover("CFFEX", cap, None, days[-1], source.provider_id, "unused"),
        parent=None,
    )


def lake_reader(cap):
    """File-only reader matching DAL's lake reader identity checks."""
    from functools import partial

    from joseph_dal.lake_admission import LakeRows
    from joseph_dal.lake_snapshot import snapshot_cell, snapshot_layout
    from joseph_dal.row_provider import RowProviderFactory

    name = "lake_" + cap.replace("-", "_")

    def create(*, root, pin):
        path = Path(root).resolve(strict=True)
        fields, interval = snapshot_layout(
            path,
            pin,
            cap,
        )
        schema = default_registry().for_capability(cap)
        return RowProviderSpec(
            provider_id=name,
            capability_id=cap,
            fields=fields,
            pit_fields=tuple(f for f in schema.pit_fields if f in fields),
            source_identity=f"{name}.{pin}",
            transports=("file",),
            supported_intervals=(interval,) if interval is not None else (),
            cell_key=partial(
                snapshot_cell,
                cap,
            ),
            fetch=LakeRows(path, pin),
        )

    return RowProviderFactory(name, cap, create)


def configure_lake(tmp_path, monkeypatch, *, contracts=None, days=None, **kwargs):
    """Serve the fixed contract's bars, catalog and terms only from pinned lake snapshots."""
    path, calls = configure(tmp_path, monkeypatch, **kwargs)
    doc = yaml.safe_load(path.read_text())
    contracts = {BAR: ("CFFEX.IF2502",), CAT: CONTRACTS, TERMS: CONTRACTS} | (contracts or {})
    lake = {}
    for cap in (BAR, CAT, TERMS):
        root = tmp_path / ("lake-" + cap)
        pin = publish_lake(root, cap, contracts[cap], (days or {}).get(cap, LAKE_DAYS[cap]))
        reader = lake_reader(cap)
        weight_stub.DAL_PROVIDERS[reader.provider_id] = reader
        doc["dal"]["sources"][cap] = [reader.provider_id]
        doc["dal"].setdefault("providers", {})[reader.provider_id] = {
            "root": str(root),
            "pin": pin,
        }
        lake[cap] = {"root": str(root), "digest": pin}
    doc["dal"]["lake_snapshots"] = lake
    path.write_text(yaml.safe_dump(doc))
    return path, calls


CONTRACTS = ("CFFEX.IF2502", "CFFEX.IF2503")


def ledger(result):
    tables = result.instances["strategy-1"].tables
    return {name: tables[name].to_pylist() for name in ("fills", "positions")}


def test_lake_fixed_contract_replays_offline(tmp_path, monkeypatch):
    import joseph_dal

    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    plain = tmp_path / "plain"
    plain.mkdir()
    baseline = ledger(run(plain, configure(plain, monkeypatch)[0]))

    # Seed the shared cache with vendor revisions whose fee rate differs from the lake.
    seed_path, seed_calls = configure(tmp_path, monkeypatch, rate=0.0005)
    assert _prepare(tmp_path, seed_path)["status"] == "prepared"
    assert {cap for cap, _ in seed_calls} >= {BAR, CAT, TERMS}
    assert any((tmp_path / "prepare-work" / "cache").rglob("*"))

    path, calls = configure_lake(tmp_path, monkeypatch)
    pins = {
        cap: v["digest"]
        for cap, v in yaml.safe_load(path.read_text())["dal"]["lake_snapshots"].items()
    }
    admitted = {}
    requests = []
    served = {}
    original = joseph_dal.admit_capabilities

    def spy(request):
        result = original(request)
        for cap, window in result.windows.items():
            admitted.setdefault(cap, window.candidates[0].result.manifest)
        if request.lake_snapshots:
            requests.append(request)
            for cap in request.lake_snapshots:
                served.setdefault(cap, set()).add(result.provenance[cap]["lake_snapshot"])
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", spy)
    report = _prepare(tmp_path, path)
    assert report["status"] == "prepared", report.get("error")
    assert {BAR, CAT, TERMS} <= set(admitted)
    terms = next(r for r in requests if TERMS in r.demands)
    assert set(terms.lake_snapshots) == {CAT, TERMS} == set(terms.sources)
    assert terms.context.contract_binding is None
    assert terms.context.catalog_products == frozenset({"CFFEX.IF"})
    days = {date(2025, 1, 2), date(2025, 1, 3)}
    # Each pin is narrowed to the request's demand within the wider snapshot.
    assert {c.day for c in terms.lake_snapshots[TERMS].scope} == days
    assert {c.day for c in terms.lake_snapshots[CAT].scope} == days
    assert all(r.read_policy == "local_first" and r.authority is None for r in requests)
    assert served == {cap: {pins[cap]} for cap in (BAR, CAT, TERMS)}

    doc = yaml.safe_load(path.read_text())
    manifests = {}
    for cap, manifest in admitted.items():
        target = tmp_path / f"{cap}.manifest.json"
        target.write_text(json.dumps(manifest, default=str))
        manifests[cap] = str(target)
    doc["dal"]["replay_manifests"] = manifests
    doc["dal"].pop("cache_dir", None)
    path.write_text(yaml.safe_dump(doc))
    requests.clear()
    replayed = ledger(run(tmp_path, path, "lake-replay"))
    assert requests and all(r.read_policy == "strict_local" for r in requests)
    assert all(r.cache_dir is None for r in requests)
    assert replayed == baseline
    assert replayed["fills"] and replayed["positions"]
    assert served == {cap: {pins[cap]} for cap in (BAR, CAT, TERMS)}
    # The seeded vendor providers stay registered but are never fetched in lake mode.
    assert not calls


@pytest.mark.parametrize(
    "contracts,match",
    [
        # The catalog binds only the wrong contract, so terms validation lacks the target.
        ({CAT: ("CFFEX.IF2503",), TERMS: ("CFFEX.IF2503",)}, "IF2502"),
        # The catalog binds the target but the terms snapshot does not hold its rows.
        ({TERMS: ("CFFEX.IF2503",)}, "lake_execution_terms"),
    ],
)
def test_lake_refuses_missing_target_contract(tmp_path, monkeypatch, contracts, match):
    path, calls = configure_lake(tmp_path, monkeypatch, contracts=contracts)
    report = _prepare(tmp_path, path)
    assert report["status"] != "prepared" and match in report["error"]
    with pytest.raises(BatchError, match=match):
        run(tmp_path, path)
    assert not calls


@pytest.mark.parametrize(
    "mix,match",
    [
        ("authority", "authority"),
        ("revisions", "dal.revisions"),
        ("expected_records", "dal.expected_records"),
        ("terms_only", "partial snapshot coverage"),
        ("two_contracts", "single fixed physical"),
    ],
)
def test_lake_refuses_mixed_config(tmp_path, monkeypatch, mix, match):
    path, calls = configure_lake(tmp_path, monkeypatch)
    doc = yaml.safe_load(path.read_text())
    dal = doc["dal"]
    if mix == "authority":
        dal["sources"]["future-contract-authority"] = ["fixture"]
    elif mix == "revisions":
        dal["revisions"] = {"future-bar-minute": [str(tmp_path)]}
    elif mix == "expected_records":
        dal["expected_records"] = {"future-bar-minute": str(tmp_path / "record.json")}
    elif mix == "terms_only":
        dal["lake_snapshots"].pop(CAT)
    else:
        doc["strategies"][0]["params"]["additional_instruments"] = ["CFFEX.IF2503"]
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ConfigError, match=match):
        load_config(path, start="2025-01-02", end="2025-01-03")
    assert not calls


def test_lake_refuses_explicit_binding_and_unpinned_inputs(tmp_path, monkeypatch):
    from joseph_dal import AdmissionContext, ContractBinding

    from joseph_mini.batch_admission import AdmissionState

    path, _ = configure_lake(tmp_path, monkeypatch)
    state = AdmissionState(
        config=load_config(path, start="2025-01-02", end="2025-01-03"),
        providers={},
        base_dir=tmp_path,
        cache_dir=None,
        manifests={},
    )
    day = date(2025, 1, 2)
    demands = {CAT: (CoverageCell(CAT, day, "CFFEX.IF"),), TERMS: (CoverageCell(TERMS, day, None),)}
    options = {
        "allow_partial": False,
        "required_demands": None,
        "capability_contexts": None,
        "cache_dir": None,
        "expected_records": {},
    }
    bound = AdmissionContext(contract_binding=ContractBinding({("CFFEX.IF", day): ("X",)}))
    with pytest.raises(BatchError, match="explicit contract binding"):
        state._request(demands, tmp_path, context=bound, **options)
    mixed = {**demands, "future-bar-minute": (CoverageCell("future-bar-minute", day, "IF", 5),)}
    with pytest.raises(BatchError, match="partial snapshot coverage for future-bar-minute"):
        state._request(mixed, tmp_path, context=None, **options)
    request = state._request(demands, tmp_path, context=None, **options)
    assert {cap: pin.scope for cap, pin in request.lake_snapshots.items()} == {
        cap: frozenset(cells) for cap, cells in demands.items()
    }


def test_lake_refuses_demand_outside_snapshot(tmp_path, monkeypatch):
    days = {BAR: (date(2025, 1, 2), date(2025, 1, 3))}
    path, calls = configure_lake(tmp_path, monkeypatch, days=days)
    report = _prepare(tmp_path, path)
    assert report["status"] != "prepared" and "future-bar" in report["error"]
    assert not calls


@pytest.mark.parametrize("encode", [yaml.safe_dump, json.dumps])
def test_manifest_reference(tmp_path, monkeypatch, encode):
    path = env_builder(tmp_path, monkeypatch)(rows())
    doc = yaml.safe_load(path.read_text())
    ref = {"path": "bundle.json", "sha256": "aB" * 32}
    doc["dal"]["manifest"] = ref
    path.write_text(encode(doc))
    config = load_config(path, start="2025-01-02", end="2025-01-03")
    assert config.dal.manifest.path == Path(ref["path"])
    assert config.dal.manifest.sha256 == ref["sha256"]
    from joseph_mini.batch_admission import AdmissionState

    state = AdmissionState(
        config=config, providers={}, base_dir=tmp_path, cache_dir=None, manifests={}
    )
    req = state._request(
        {BAR: (CoverageCell(BAR, date(2025, 1, 2), "CFFEX.IF2502"),)},
        tmp_path,
        allow_partial=False,
        required_demands=None,
        context=None,
        capability_contexts=None,
        cache_dir=None,
        expected_records={},
    )
    assert req.manifest.path == Path(ref["path"])
    assert req.manifest.sha256 == ref["sha256"]
    assert req.read_policy == "strict_local"


@pytest.mark.parametrize(
    "invalid",
    [
        {"manifest": {"path": "", "sha256": "a" * 64}},
        {"manifest": {"path": "x", "sha256": "z" * 64}},
        {"revisions": {BAR: ["rev"]}},
        {"expected_records": {BAR: "record"}},
        {"replay_manifests": {BAR: "manifest"}},
        {"lake_snapshots": {BAR: {"root": "lake", "digest": "0" * 64}}},
    ],
)
def test_invalid_combined_manifest(tmp_path, monkeypatch, invalid):
    path = env_builder(tmp_path, monkeypatch)(rows())
    doc = yaml.safe_load(path.read_text())
    doc["dal"]["manifest"] = {"path": "bundle.json", "sha256": "a" * 64}
    doc["dal"].update(invalid)
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ConfigError):
        load_config(path, start="2025-01-02", end="2025-01-03")


def test_direct_terms_recheck_declared_and_actual_clocks():
    from joseph_mini.futures_terms import FuturesTerms

    day = date(2025, 1, 2)
    symbol = "CFFEX.IF2502"
    catalog, known = sample_row(CAT, day, symbol)
    terms, _ = sample_row(TERMS, day, symbol)
    catalog = stamped(catalog, day, symbol, "CFFEX.IF", known)
    terms = stamped(terms, day, symbol, None, known)
    declared = datetime.fromisoformat(shanghai(day.isoformat(), "09:30"))
    inputs = FuturesTerms([catalog], [terms], "speculative", opening_cutoffs={day: declared})
    inputs.validate(day, symbol, declared)
    inputs.cost(symbol, day, datetime.fromisoformat(shanghai(day.isoformat(), "10:00")))
    with pytest.raises(ValueError):
        inputs.cost(symbol, day, datetime.fromisoformat(shanghai(day.isoformat(), "08:59")))

    later = datetime.fromisoformat(shanghai(day.isoformat(), "09:45"))
    terms = stamped(sample_row(TERMS, day, symbol)[0], day, symbol, None, later)
    inputs = FuturesTerms([catalog], [terms], "speculative", opening_cutoffs={day: declared})
    with pytest.raises(ValueError):
        inputs.cost(symbol, day, datetime.fromisoformat(shanghai(day.isoformat(), "10:00")))
