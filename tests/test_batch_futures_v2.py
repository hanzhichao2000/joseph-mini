"""Exercise fixed futures with actual row provider admissions and an offline venue."""

import json
from datetime import date, datetime
from functools import partial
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
    doc["dal"]["sources"].pop("execution-costs", None)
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


@pytest.mark.parametrize(
    "mode", ["unpinned_selector", "retired_field", "retired_field_empty", "legacy_cost"]
)
def test_unsupported_paths_before_acquisition(tmp_path, monkeypatch, mode):
    path, calls = configure(tmp_path, monkeypatch)
    doc = yaml.safe_load(path.read_text())
    if mode == "unpinned_selector":
        doc["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF%1"
    elif mode == "retired_field":
        doc["dal"]["lake_snapshots"] = {
            CAT: {"root": "snap", "digest": "0" * 64},
            TERMS: {"root": "snap", "digest": "0" * 64},
        }
    elif mode == "retired_field_empty":
        doc["dal"]["lake_snapshots"] = {}
    elif mode == "legacy_cost":
        doc["dal"]["sources"].pop(TERMS)
        doc["dal"]["sources"]["execution-costs"] = ["fixture"]
    path.write_text(yaml.safe_dump(doc))
    match = {
        "unpinned_selector": "selector requires an activated Universe plugin",
        "retired_field": "dal.manifest",
        "retired_field_empty": "dal.manifest",
        "legacy_cost": "fixed physical|execution-terms",
    }[mode]
    with pytest.raises((BatchError, ValueError), match=match):
        _prepare(tmp_path, path)
    assert not calls


def test_daily_decision_clock_requires_explicit_clocks_before_acquisition(tmp_path, monkeypatch):
    monkeypatch.setattr(weight_stub.WeightStub, "clock", BAR)
    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    path, calls = configure(tmp_path, monkeypatch)
    with pytest.raises(BatchError, match="requires explicit clocks"):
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


def publish_lake(root, cap, contracts, days, minute_spec=None):
    """Export sample rows through DAL and publish one immutable snapshot."""
    from joseph_dal.contract_binding import ContractBinding
    from joseph_dal.export import export_window
    from joseph_dal.lake_snapshot import Cutover, LakeExport, publish_snapshot
    from joseph_dal.row_registration import register_row_provider

    registry = default_registry()
    subject = {
        BAR: "CFFEX.IF2502",
        CAT: "CFFEX.IF",
        TERMS: None,
        "future-bar-minute": "CFFEX.IF2502",
    }[cap]

    subjects = contracts if cap == BAR or (minute_spec and contracts) else (subject,)

    def fetch(cells):
        output, evidence = [], {}
        for cell in cells:
            for symbol in (cell.symbol,) if cap == BAR else contracts:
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
    source = minute_spec or sample_spec("vendor-" + cap, cap, key, fetch)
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
        symbols=list(subjects) if subject else None,
        interval=5 if minute_spec else None,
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
        [
            LakeExport(
                doc,
                times,
                "Asia/Shanghai" if minute_spec else "UTC",
                "units",
                "v1",
                "identity",
                session_open="09:30" if minute_spec else None,
            )
        ],
        [
            CoverageCell(cap, day, name, 5 if minute_spec else None)
            for day in days
            for name in subjects
        ],
        cutover=Cutover(
            "CFFEX", cap, 5 if minute_spec else None, days[-1], source.provider_id, "unused"
        ),
        parent=None,
    )


CONTRACTS = ("CFFEX.IF2502", "CFFEX.IF2503")


def snap_reader(cap):
    """File-only snapshot reader factory with explicit snapshot evidence metadata."""
    from functools import partial

    from joseph_dal.lake_admission import LakeRows
    from joseph_dal.lake_snapshot import snapshot_cell, snapshot_layout
    from joseph_dal.row_provider import RowProviderFactory

    name = "snap_" + cap.replace("-", "_")

    def create(*, root, pin):
        path = Path(root).resolve(strict=True)
        fields, interval = snapshot_layout(path, pin, cap)
        schema = default_registry().for_capability(cap)
        return RowProviderSpec(
            provider_id=name,
            capability_id=cap,
            fields=fields,
            pit_fields=tuple(f for f in schema.pit_fields if f in fields),
            source_identity=f"{name}.{pin}",
            transports=("file",),
            supported_intervals=(interval,) if interval is not None else (),
            cell_key=partial(snapshot_cell, cap),
            fetch=LakeRows(path, pin),
            evidence_type="snapshot",
            evidence_ref={"root": str(path), "pin": pin},
        )

    return RowProviderFactory(name, cap, create)


def _merge_receipt_roles(manifests):
    from joseph_dal.manifest_replay import role_from_preflight_manifest

    from joseph_mini.batch_admission import scope_rows

    grouped = {}
    claimed = set()
    for manifest in manifests:
        if manifest.get("status") != "success":
            continue
        for ref in role_from_preflight_manifest(manifest)["revisions"]:
            key = (ref["root"], ref["revision_id"], ref["content_digest"])
            cells = set()
            for item in ref["scope"]:
                cells.add(
                    CoverageCell(
                        item["capability_id"],
                        date.fromisoformat(item["day"]) if item["day"] else None,
                        item.get("symbol"),
                        item.get("interval"),
                    )
                )
            fresh = cells - claimed
            if not fresh:
                continue
            claimed.update(fresh)
            grouped.setdefault(key, set()).update(fresh)
    return {
        "revisions": [
            {
                "root": root,
                "revision_id": revision_id,
                "content_digest": digest,
                "scope": scope_rows(cells),
            }
            for (root, revision_id, digest), cells in sorted(grouped.items())
        ]
    }


def _write_bundle(path, roles):
    from joseph_dal.manifest_replay import write_bundle_manifest

    ref = write_bundle_manifest(path, roles)
    return ref, {"path": str(ref.path), "sha256": ref.sha256}


def configure_bundle(
    tmp_path,
    monkeypatch,
    *,
    contracts=None,
    days=None,
    label="bundle",
    minute_snapshot=False,
    first_minutes=None,
    **kwargs,
):
    """Pin fixed-contract data to snapshot roles and other capabilities to local receipts."""
    root_dir = tmp_path / f"work-{label}"
    root_dir.mkdir(parents=True, exist_ok=True)
    base_path, _ = configure(root_dir, monkeypatch, **kwargs)
    path = root_dir / "config.yaml"
    doc = yaml.safe_load(base_path.read_text())

    seed_dir = tmp_path / f"seed-{label}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    seed_path, _ = configure(seed_dir, monkeypatch, **kwargs)

    import joseph_dal

    seed_manifests = {}
    original = joseph_dal.admit_capabilities

    def seed_spy(request):
        result = original(request)
        for cap, window in result.windows.items():
            for candidate in window.candidates:
                seed_manifests.setdefault(cap, []).append(candidate.result.manifest)
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", seed_spy)
    try:
        report = _prepare(seed_dir, seed_path)
        assert report["status"] == "prepared", report.get("error")
        run(seed_dir, seed_path)
    finally:
        monkeypatch.setattr(joseph_dal, "admit_capabilities", original)

    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(tmp_path / "rows.json"))

    selected_contracts = {
        BAR: ("CFFEX.IF2502",),
        CAT: CONTRACTS,
        TERMS: CONTRACTS,
    }
    for cap, symbols in (contracts or {}).items():
        selected_contracts[cap] = symbols

    roles = {
        cap: _merge_receipt_roles(items)
        for cap, items in seed_manifests.items()
        if cap not in (BAR, CAT, TERMS)
    }

    fbm = "future-bar-minute"

    def minute_key(row):
        return CoverageCell(fbm, date.fromisoformat(str(row["day"])), row["symbol"], 5)

    def minute_fetch(cells):
        out = []
        for cell in cells:
            symbol = cell.symbol if "." in (cell.symbol or "") else "CFFEX.IF2502"
            for clock in ((first_minutes or {}).get(symbol, "09:35"), "15:00"):
                stamp_iso = shanghai(cell.day.isoformat(), clock)
                row = {
                    "bar_timestamp": stamp_iso,
                    "instrument": symbol,
                    "open": 3000.0,
                    "high": 3000.0,
                    "low": 3000.0,
                    "close": 3000.0,
                    "volume": 100.0,
                    "interval": 5,
                }
                stamped_row = stamped(
                    row, cell.day, symbol, symbol, datetime.fromisoformat(stamp_iso)
                )
                stamped_row["bar_timestamp"] = stamp_iso
                out.append(stamped_row)
        return RowFetchResult(out)

    minute_spec = sample_spec(
        "sample-physical-minute",
        fbm,
        minute_key,
        minute_fetch,
        supported_intervals=(5,),
    )
    weight_stub.DAL_PROVIDERS[minute_spec.provider_id] = minute_spec
    doc["dal"]["sources"][fbm] = [minute_spec.provider_id]

    if not minute_snapshot:
        from importlib import import_module

        from joseph_mini.batch import batch_sources
        from joseph_mini.batch_admission import AdmissionState

        direct_doc = dict(doc)
        direct_doc["dal"] = {k: v for k, v in doc["dal"].items() if k != "manifest"}
        direct_doc["dal"]["cache_dir"] = str(tmp_path / f"minute-cache-{label}")
        direct_yaml = tmp_path / f"direct-minute-{label}.yaml"
        direct_yaml.write_text(yaml.safe_dump(direct_doc), encoding="utf-8")
        direct_cfg = load_config(direct_yaml, start="2025-01-02", end="2025-01-03")
        modules = [import_module(name) for name in direct_cfg.plugins]
        direct_providers, _ = batch_sources(direct_cfg, modules, None)
        minute_state = AdmissionState(
            config=direct_cfg,
            providers=direct_providers,
            base_dir=tmp_path,
            cache_dir=direct_cfg.dal.cache_dir,
            manifests={},
        )
        physical_minute_days = (date(2024, 12, 31), date(2025, 1, 2), date(2025, 1, 3))
        physical_minute_cells = {
            CoverageCell(fbm, day, "CFFEX.IF2502", 5) for day in physical_minute_days
        }
        _, minute_preflight = minute_state.admit_single(
            fbm, physical_minute_cells, tmp_path / f"minute-seed-{label}"
        )
        roles[fbm] = _merge_receipt_roles([minute_preflight.manifest])

    pins = {}
    doc["dal"]["providers"] = dict(doc["dal"].get("providers", {}))
    doc["dal"]["sources"][fbm] = [minute_spec.provider_id]
    for cap in (BAR, CAT, TERMS, *((fbm,) if minute_snapshot else ())):
        cap_days = (days or {}).get(cap, LAKE_DAYS[BAR] if cap == fbm else LAKE_DAYS[cap])
        subject = {
            BAR: "CFFEX.IF2502",
            CAT: "CFFEX.IF",
            TERMS: None,
            "future-bar-minute": "CFFEX.IF2502",
        }[cap]
        subjects = selected_contracts.get(cap, (subject,)) if cap in (BAR, fbm) else (subject,)
        snap_root = tmp_path / f"snapshot-{label}-{cap}"
        pin = publish_lake(
            snap_root,
            cap,
            selected_contracts.get(cap, ()),
            cap_days,
            minute_spec if cap == fbm else None,
        )
        reader = snap_reader(cap)
        weight_stub.DAL_PROVIDERS[reader.provider_id] = reader
        roles[cap] = {
            "root": str(snap_root),
            "pin": pin,
            "scope": [
                {
                    "capability_id": cap,
                    "day": day.isoformat(),
                    "symbol": name,
                    **({"interval": 5} if cap == fbm else {}),
                }
                for day in cap_days
                for name in subjects
            ],
        }
        pins[cap] = pin
        doc["dal"]["sources"][cap] = [reader.provider_id]
        doc["dal"]["providers"][reader.provider_id] = {
            "root": str(snap_root),
            "pin": pin,
        }

    ref, manifest_ref = _write_bundle(
        tmp_path / f"bundle-{label}.json",
        {cap: roles[cap] for cap in sorted(roles)},
    )
    doc["dal"]["manifest"] = manifest_ref
    doc["dal"].pop("cache_dir", None)
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path, ref, pins


def ledger(result):
    tables = result.instances["strategy-1"].tables
    return {name: tables[name].to_pylist() for name in ("fills", "positions")}


def test_src_has_no_legacy_snapshot_special_cases():
    import joseph_mini
    from joseph_mini.batch_config import DalConfig

    root = Path(joseph_mini.__file__).resolve().parent
    sources = list(root.glob("*.py"))
    assert sources
    for file in sources:
        text = file.read_text(encoding="utf-8")
        for forbidden in ("lake_snapshots", "LakePin", "LakeRows"):
            assert forbidden not in text, f"{file.name} references {forbidden}"
    assert "lake_snapshots" not in DalConfig.model_fields


@pytest.mark.parametrize("minute_snapshot", [False, True], ids=["receipt", "snapshot"])
def test_manifest_snapshot_fixed_contract_replays_offline(tmp_path, monkeypatch, minute_snapshot):
    import joseph_dal

    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    plain = tmp_path / "plain"
    plain.mkdir()
    baseline = ledger(run(plain, configure(plain, monkeypatch)[0]))

    path, ref, pins = configure_bundle(tmp_path, monkeypatch, minute_snapshot=minute_snapshot)
    digest_before = Path(ref.path).read_bytes()

    requests = []
    served = {}
    original = joseph_dal.admit_capabilities

    def spy(request):
        result = original(request)
        requests.append(request)
        for cap in (BAR, CAT, TERMS, "future-bar-minute"):
            if cap in result.windows:
                snapshot = result.provenance[cap].get("lake_snapshot")
                if snapshot is not None:
                    served.setdefault(cap, set()).add(snapshot)
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", spy)
    report = _prepare(tmp_path, path)
    assert report["status"] == "prepared", report.get("error")
    assert {BAR, CAT, TERMS} <= set(report["capabilities"])
    assert report["capabilities"][TERMS]["cells"] == 2

    bundle_requests = [r for r in requests if r.manifest is not None]
    assert bundle_requests
    terms_requests = [r for r in bundle_requests if TERMS in r.demands]
    assert terms_requests
    for terms_req in terms_requests:
        assert set(terms_req.demands) == {CAT, TERMS}
        assert terms_req.context.contract_binding is None
        assert terms_req.context.instrument_kind == "futures"
        assert terms_req.context.catalog_products == frozenset({"CFFEX.IF"})
        assert terms_req.context.session_days >= {date(2025, 1, 2), date(2025, 1, 3)}
    for request in bundle_requests:
        assert request.manifest.sha256 == ref.sha256
        assert request.read_policy == "strict_local"
        assert request.authority is None
        assert not request.lake_snapshots
        assert not request.revisions and not request.replay_manifests
    assert served == {cap: {pin} for cap, pin in pins.items()}

    prepared_demands = {
        cap: frozenset(cell for request in bundle_requests for cell in request.demands.get(cap, ()))
        for cap in (BAR, CAT, TERMS)
    }
    requests.clear()
    served.clear()
    replayed = ledger(run(tmp_path, path, "manifest-run"))
    runtime_requests = [request for request in requests if request.manifest is not None]
    assert runtime_requests
    if minute_snapshot:
        minute_requests = [r for r in runtime_requests if "future-bar-minute" in r.demands]
        assert minute_requests
        assert all(r.demands["future-bar-minute"] for r in minute_requests)
        assert served["future-bar-minute"] == {pins["future-bar-minute"]}
    runtime_demands = {
        cap: frozenset(
            cell for request in runtime_requests for cell in request.demands.get(cap, ())
        )
        for cap in (BAR, CAT, TERMS)
    }
    assert prepared_demands == runtime_demands
    assert replayed == baseline
    assert replayed["fills"] and replayed["positions"]
    assert Path(ref.path).read_bytes() == digest_before


@pytest.mark.parametrize(
    "contracts",
    [
        {CAT: ("CFFEX.IF2503",), TERMS: ("CFFEX.IF2503",)},
        {TERMS: ("CFFEX.IF2503",)},
    ],
)
def test_manifest_refuses_missing_target_contract(tmp_path, monkeypatch, contracts):
    path, _, _ = configure_bundle(tmp_path, monkeypatch, contracts=contracts)
    report = _prepare(tmp_path, path)
    assert report["status"] != "prepared" and "IF2502" in report["error"], report.get("error")
    with pytest.raises(BatchError, match="IF2502"):
        run(tmp_path, path, "missing-target-run")


@pytest.mark.parametrize(
    "mix", ["revisions", "expected_records", "replay_manifests", "two_sources"]
)
def test_manifest_refuses_mixed_config(tmp_path, monkeypatch, mix):
    path, _, _ = configure_bundle(tmp_path, monkeypatch, label=f"mix-{mix}")
    doc = yaml.safe_load(path.read_text())
    dal = doc["dal"]
    if mix == "revisions":
        dal["revisions"] = {"future-bar-minute": [str(tmp_path)]}
    elif mix == "expected_records":
        dal["expected_records"] = {"future-bar-minute": str(tmp_path / "record.json")}
    elif mix == "replay_manifests":
        dal["replay_manifests"] = {BAR: str(tmp_path / "old-manifest.json")}
    else:
        dal["sources"][CAT] = dal["sources"][CAT] + ["fixture"]
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    if mix != "two_sources":
        with pytest.raises(ConfigError):
            load_config(path, start="2025-01-02", end="2025-01-03")
    else:
        report = _prepare(tmp_path, path)
        assert report["status"] != "prepared" and "source" in report["error"].lower()


def test_manifest_refuses_demand_outside_bundle_scope(tmp_path, monkeypatch):
    short_days = {BAR: (date(2025, 1, 2), date(2025, 1, 3))}
    path, _, _ = configure_bundle(tmp_path, monkeypatch, days=short_days)
    report = _prepare(tmp_path, path)
    assert report["status"] != "prepared" and "future-bar" in report["error"]


def test_manifest_request_keeps_all_role_sources_and_strict_local(tmp_path):
    from joseph_mini.batch_admission import AdmissionState

    path = tmp_path / "manifest-only.yaml"
    doc = {
        "plugins": ["weight_stub"],
        "portfolios": [{"id": "equal", "klass": "ActiveEqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 1000000}],
        "strategies": [
            {
                "id": "s1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "WeightStub",
                "params": {},
            }
        ],
        "trading_gateway": {"params": {"fill_timing": "same_close"}},
        "dal": {
            "sources": {BAR: ["bar-src"], CAT: ["cat-src"], TERMS: ["terms-src"]},
            "manifest": {"path": "bundle.json", "sha256": "a" * 64},
        },
        "start": "2025-01-02",
        "end": "2025-01-03",
    }
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    config = load_config(path, start="2025-01-02", end="2025-01-03")
    state = AdmissionState(
        config=config, providers={}, base_dir=tmp_path, cache_dir=None, manifests={}
    )
    day = date(2025, 1, 2)
    single = {BAR: (CoverageCell(BAR, day, "CFFEX.IF2502"),)}
    request = state._request(
        single,
        tmp_path,
        allow_partial=False,
        required_demands=None,
        context=None,
        capability_contexts=None,
        cache_dir=None,
        expected_records={},
    )
    assert request.manifest == config.dal.manifest.reference()
    assert request.read_policy == "strict_local"
    assert set(request.sources) == {BAR, CAT, TERMS}
    assert not request.lake_snapshots


@pytest.mark.parametrize("encode", [yaml.safe_dump, json.dumps])
@pytest.mark.parametrize("cache", [False, True], ids=["no-cache", "cache"])
def test_manifest_reference(tmp_path, monkeypatch, capsys, encode, cache):
    import joseph_dal

    from joseph_mini.batch_cli import main
    from joseph_mini.batch_config import validate_batch_config
    from joseph_mini.batch_results import read_results

    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    seed, bundle, _ = configure_bundle(tmp_path, monkeypatch)
    doc = yaml.safe_load(seed.read_text())
    doc.update(start="2025-01-02", end="2025-01-03")
    path = tmp_path / ("relative.json" if encode is json.dumps else "relative.yaml")
    ref = {"path": bundle.path.name, "sha256": bundle.sha256.upper()}
    doc["dal"]["manifest"] = ref
    if cache:
        expected_cache = tmp_path / "cache"
        doc["dal"]["cache_dir"] = str(expected_cache)
    else:
        cache_home = tmp_path / "default-cache-home"
        monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
        expected_cache = cache_home / "joseph-dal"
        assert validate_batch_config(doc).dal.manifest.path == Path(ref["path"])
    path.write_text(encode(doc))
    elsewhere = tmp_path / "other-cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    config = load_config(Path("..") / path.name, start="2025-01-02", end="2025-01-03")
    assert config.dal.manifest.path.resolve() == bundle.path
    assert config.dal.manifest.path.is_absolute()
    assert config.dal.manifest.sha256 == ref["sha256"]

    requests = []
    admit = joseph_dal.admit_capabilities

    def record_bundle_request(request):
        if request.manifest is not None:
            requests.append(request)
        return admit(request)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", record_bundle_request)
    cli = ["batch", "--no-progress", "--path-config", f"../{path.name}"]
    output = tmp_path / "relative-replay"
    capsys.readouterr()
    assert main([*cli, "--prepare-only"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "prepared"
    prepare_requests = tuple(requests)
    requests.clear()
    assert main([*cli, "--dir-output", str(output)]) == 0
    for stage_requests in (prepare_requests, requests):
        assert stage_requests
        for req in stage_requests:
            assert req.manifest.path == config.dal.manifest.path
            assert req.manifest.sha256 == ref["sha256"]
            assert req.read_policy == "strict_local"
            assert req.cache_dir == expected_cache
    replayed = ledger(read_results(output))
    assert replayed["fills"] and replayed["positions"]

    for invalid, error in (
        ({**ref, "path": "missing-bundle.json"}, "manifest file unreadable"),
        ({**ref, "sha256": "0" * 64}, "manifest file sha256 mismatch"),
    ):
        doc["dal"]["manifest"] = invalid
        path.write_text(encode(doc))
        failed_output = tmp_path / "invalid-replay"
        for command in (["--prepare-only"], ["--dir-output", str(failed_output)]):
            capsys.readouterr()
            assert main([*cli, *command]) == 1
            assert error in capsys.readouterr().err
            assert not failed_output.exists()


def test_archive_bundle_cache_decision_requires_authentication(tmp_path, monkeypatch):
    pytest.importorskip("joseph_dal.crypto_history", reason="requires DAL archive roles")
    from joseph_dal import CRYPTO_SPOT_MINUTE

    from joseph_mini.batch_admission import AdmissionState

    path = env_builder(tmp_path, monkeypatch)(rows())
    doc = yaml.safe_load(path.read_text())
    bundle = tmp_path / "bundle.json"
    bundle.write_text('{"version": 1, "roles": {}}')
    doc["dal"] = {
        "sources": {CRYPTO_SPOT_MINUTE: ["archive"]},
        "manifest": {"path": bundle.name, "sha256": "0" * 64},
    }
    path.write_text(yaml.safe_dump(doc))
    config = load_config(path, start="2025-01-02", end="2025-01-03")
    state = AdmissionState(config, providers={}, base_dir=tmp_path, cache_dir=None, manifests={})
    with pytest.raises(BatchError, match="manifest file sha256 mismatch"):
        state.bundle_disallows_cache()


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        ("digest", "manifest file sha256 mismatch"),
        ("missing-manifest", "manifest file unreadable"),
        ("missing-archive", "cannot open revision receipt"),
    ],
)
def test_prepare_archive_bundle_failure_preserves_report(
    tmp_path, monkeypatch, capsys, failure, error
):
    crypto = pytest.importorskip("joseph_dal.crypto_history", reason="requires DAL archive roles")
    from joseph_api.revisions import RevisionRecord
    from joseph_dal import CRYPTO_SPOT_MINUTE
    from joseph_dal.manifest_replay import write_bundle_manifest
    from joseph_dal.row_provider import CryptoArchiveBinding

    from joseph_mini.batch_cli import main

    cap = CRYPTO_SPOT_MINUTE
    provider = RowProviderSpec(
        "archive",
        cap,
        ("record",),
        (),
        partial(crypto.crypto_row_cell_key, cap),
        pytest.fail,
        supported_intervals=(1,),
        archive_binding=CryptoArchiveBinding("archive", cap, lambda _: "fixture.zip"),
    )
    monkeypatch.setattr(
        weight_stub, "DAL_PROVIDERS", {provider.provider_id: provider}, raising=False
    )
    path = env_builder(tmp_path, monkeypatch)(rows())
    doc = yaml.safe_load(path.read_text())
    day = "2025-01-02"
    record = RevisionRecord(
        capability_id=cap,
        schema_version="1",
        source=provider.provider_id,
        revision_id="fixture",
        content_digest=RevisionRecord.compute_content_digest(cap, "1", provider.provider_id, ()),
        files=(),
    )
    bundle = write_bundle_manifest(
        tmp_path / "bundle.json",
        {
            cap: {
                "revisions": [
                    {
                        "root": "missing-archive",
                        "revision_id": record.revision_id,
                        "content_digest": record.content_digest,
                        "record": json.loads(record.to_json()),
                        "scope": [
                            {
                                "capability_id": cap,
                                "day": day,
                                "symbol": "BINANCE.SPOT:BTCUSDT",
                                "interval": 1,
                            }
                        ],
                    }
                ]
            }
        },
    )
    doc.update(start=day, end=day)
    doc["dal"] = {
        "sources": {cap: [provider.provider_id]},
        "manifest": {
            "path": bundle.path.name,
            "sha256": "0" * 64 if failure == "digest" else bundle.sha256,
        },
    }
    if failure == "missing-manifest":
        bundle.path.unlink()
    path.write_text(yaml.safe_dump(doc))
    cache_home = tmp_path / "unused-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    cli = ["batch", "--no-progress", "--path-config", str(path)]
    assert main([*cli, "--prepare-only"]) == 1
    captured = capsys.readouterr()
    assert error in captured.err
    report = json.loads(captured.out)
    assert report == {
        "status": "failed",
        "window": {"start": day, "end": day},
        "stages": [
            {"name": "calendar-planning", "status": "failed"},
            {"name": "decision-clock", "status": "unresolved"},
            {"name": "demand-admission", "status": "unresolved"},
            {"name": "execution-cost-admission", "status": "unresolved"},
        ],
        "capabilities": {},
        "deferred": [],
        "read_policy": None,
        "error": report["error"],
    }
    assert error in report["error"]

    output = tmp_path / "invalid-replay"
    assert main([*cli, "--dir-output", str(output)]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and error in captured.err
    assert not output.exists() and not cache_home.exists()


@pytest.mark.parametrize(
    "invalid",
    [
        {"manifest": {"path": "", "sha256": "a" * 64}},
        {"manifest": {"path": "x", "sha256": "z" * 64}},
        {"revisions": {BAR: ["rev"]}},
        {"expected_records": {BAR: "record"}},
        {"replay_manifests": {BAR: "manifest"}},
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


def _selector_bundle(tmp_path, *, late_catalog=False):
    """Build a local bundle of V2 T-1 catalog and physical daily-bar roles for two contracts."""
    from types import SimpleNamespace

    from joseph_dal.row_registration import register_row_provider

    from joseph_mini.batch_admission import AdmissionState
    from joseph_mini.batch_config import DalConfig

    days = (date(2024, 12, 27), date(2024, 12, 30), date(2024, 12, 31), date(2025, 1, 2))
    syms = ("CFFEX.IF2502", "CFFEX.IF2503")
    product = "CFFEX.IF"

    def cat_key(row):
        return CoverageCell(CAT, date.fromisoformat(str(row["day"])), row["product"])

    def cat_fetch(cells):
        output, evidence = [], {}
        for cell in cells:
            stamp = datetime.fromisoformat(shanghai(cell.day.isoformat(), "09:00"))
            if late_catalog and cell.day == days[2]:
                stamp = datetime.fromisoformat(shanghai(cell.day.isoformat(), "19:00"))
            for symbol in syms:
                row, _ = sample_row(CAT, cell.day, symbol)
                output.append(stamped(row, cell.day, symbol, cell.symbol, stamp))
            evidence[cell] = stamp
        return RowFetchResult(output, completeness=evidence)

    def bar_key(row):
        return CoverageCell(BAR, date.fromisoformat(str(row["day"])), row["symbol"])

    def bar_fetch(cells):
        output = []
        for cell in cells:
            row, stamp = sample_row(BAR, cell.day, cell.symbol)
            row["open_interest"] = 5000.0 if cell.symbol == "CFFEX.IF2503" else 1000.0
            row["close"] = 3100.0 if cell.symbol == "CFFEX.IF2503" else 3000.0
            output.append(stamped(row, cell.day, cell.symbol, cell.symbol, stamp))
        return RowFetchResult(output)

    cat_spec = sample_spec("sel-cat", CAT, cat_key, cat_fetch)
    bar_spec = sample_spec("sel-bar", BAR, bar_key, bar_fetch)
    registered = {
        spec.provider_id: register_row_provider(spec, registry=default_registry())
        for spec in (cat_spec, bar_spec)
    }
    cat_cells = {CoverageCell(CAT, d, product) for d in days}
    bar_cells = {CoverageCell(BAR, d, s) for d in days for s in syms}

    seed_dal = DalConfig.model_validate(
        {
            "sources": {CAT: ["sel-cat"], BAR: ["sel-bar"]},
            "cache_dir": str(tmp_path / "seed-cache"),
        }
    )
    seed_state = AdmissionState(
        config=SimpleNamespace(dal=seed_dal),
        providers=registered,
        base_dir=tmp_path,
        cache_dir=seed_dal.cache_dir,
        manifests={},
    )
    seed_result = seed_state._admit_raw(
        {
            CAT: sorted(cat_cells, key=lambda c: (c.day, c.symbol or "")),
            BAR: sorted(bar_cells, key=lambda c: (c.day, c.symbol or "")),
        },
        tmp_path / "seed-work",
    )
    roles = {}
    for cap, window in seed_result.windows.items():
        roles[cap] = _merge_receipt_roles(
            [candidate.result.manifest for candidate in window.candidates]
        )
    _, manifest_ref = _write_bundle(tmp_path / "selector-bundle.json", roles)
    manifest_dal = DalConfig.model_validate(
        {
            "sources": {CAT: ["sel-cat"], BAR: ["sel-bar"]},
            "manifest": manifest_ref,
        }
    )
    state = AdmissionState(
        config=SimpleNamespace(dal=manifest_dal),
        providers=registered,
        base_dir=tmp_path,
        cache_dir=None,
        manifests={},
    )
    return state, days


def test_research_selector_preserves_observation_and_decision_cutoffs(tmp_path):
    from types import SimpleNamespace

    from joseph_dal.universe_filter import activate_filters

    from joseph_mini.batch_weight_replay import _admit_selector_inputs
    from joseph_mini.futures_inputs import FuturesInputs

    state, days = _selector_bundle(tmp_path)
    day, previous = days[3], days[2]
    decision = datetime.fromisoformat(shanghai(day.isoformat(), "09:35"))
    expected = datetime.fromisoformat(shanghai(previous.isoformat(), "18:00"))
    config = SimpleNamespace(
        filters=SimpleNamespace(filters={}), dal=SimpleNamespace(research_inputs=object())
    )
    selector = "CFFEX.IF%1"
    plugin, inputs, options, _ = _admit_selector_inputs(
        selector,
        day=day,
        previous_day=previous,
        cutoff=decision,
        config=config,
        instance_id="s1",
        universe_plugins=activate_filters(["futures"]),
        admission_cache=state,
        work_dir=tmp_path / "research-selector",
        cache=None,
        manifests={},
        calendar=list(days),
        expiry_schedule={},
        provenance=[],
    )
    snapshot = FuturesInputs(("CFFEX.IF",), "Asia/Shanghai", "s1").prepare_snapshot(
        day, previous, decision, selector, plugin, inputs, options
    )
    assert snapshot.contract == "CFFEX.IF2503"
    assert snapshot.cutoff == decision
    assert snapshot.observation_cutoff == expected
    assert snapshot.receipt.cutoff == decision


def test_research_selector_rejects_catalog_after_observation_day_cutoff(tmp_path):
    from types import SimpleNamespace

    from joseph_dal.universe_filter import activate_filters

    from joseph_mini.batch_weight_replay import _admit_selector_inputs

    state, days = _selector_bundle(tmp_path, late_catalog=True)
    day, previous = days[3], days[2]
    decision = datetime.fromisoformat(shanghai(day.isoformat(), "09:35"))
    config = SimpleNamespace(
        filters=SimpleNamespace(filters={}), dal=SimpleNamespace(research_inputs=object())
    )
    strict = SimpleNamespace(
        filters=SimpleNamespace(filters={}), dal=SimpleNamespace(research_inputs=None)
    )
    _admit_selector_inputs(
        "CFFEX.IF%1",
        day=day,
        previous_day=previous,
        cutoff=decision,
        config=strict,
        instance_id="s1",
        universe_plugins=activate_filters(["futures"]),
        admission_cache=state,
        work_dir=tmp_path / "strict-selector",
        cache=None,
        manifests={},
        calendar=list(days),
        expiry_schedule={},
        provenance=[],
    )
    with pytest.raises(BatchError, match="future-contract-catalog"):
        _admit_selector_inputs(
            "CFFEX.IF%1",
            day=day,
            previous_day=previous,
            cutoff=decision,
            config=config,
            instance_id="s1",
            universe_plugins=activate_filters(["futures"]),
            admission_cache=state,
            work_dir=tmp_path / "late-selector",
            cache=None,
            manifests={},
            calendar=list(days),
            expiry_schedule={},
            provenance=[],
        )


def test_manifest_selector_uses_t1_daily_bars_without_observation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from joseph_dal.universe_filter import DataError, NormalNull, Resolved, activate_filters

    from joseph_mini.batch_weight_replay import _admit_selector_inputs, _resolve_snapshot
    from joseph_mini.futures_inputs import FuturesInputs

    state, days = _selector_bundle(tmp_path)
    plugins = activate_filters(["futures"])
    calendar = list(days)
    formal_day = days[3]
    previous_day = days[2]
    cutoff = datetime.fromisoformat(shanghai(formal_day.isoformat(), "09:35"))

    import joseph_dal

    original = joseph_dal.admit_capabilities
    seen_requests = []

    def spy(request):
        seen_requests.append(request)
        assert "contract-observation" not in request.demands
        return original(request)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", spy)

    for selector in ("CFFEX.IF%1", "CFFEX.IF*1"):
        seen_requests.clear()
        cfg = SimpleNamespace(filters=SimpleNamespace(filters={}))
        plugin, admitted_inputs, options, _ = _admit_selector_inputs(
            selector,
            day=formal_day,
            previous_day=previous_day,
            cutoff=cutoff,
            config=cfg,
            instance_id="s1",
            universe_plugins=plugins,
            admission_cache=state,
            work_dir=tmp_path / "selector" / selector,
            cache=None,
            manifests={},
            calendar=calendar,
            expiry_schedule={},
            provenance=[],
        )
        outcome = plugin.resolve(
            formal_day,
            previous_day,
            {**admitted_inputs, "cutoff": cutoff},
            selector,
            "s1",
            dict(options),
        )
        assert isinstance(outcome, Resolved), outcome
        assert outcome.contract == "CFFEX.IF2503"

        bar_requests = [r for r in seen_requests if BAR in r.demands]
        if selector.endswith("*1"):
            assert not bar_requests
        else:
            assert bar_requests
        for request in bar_requests:
            assert request.context.cutoff == cutoff
            assert request.context.instrument_kind == "futures"
            assert set(days) <= request.context.session_days
            for cell in request.demands[BAR]:
                assert cell.day == previous_day
                assert cell.symbol in ("CFFEX.IF2502", "CFFEX.IF2503")
                assert cell.interval is None

    seen_requests.clear()
    maturity_plugin, maturity_inputs, maturity_options, _ = _admit_selector_inputs(
        "CFFEX.IF@1",
        day=formal_day,
        previous_day=previous_day,
        cutoff=cutoff,
        config=SimpleNamespace(filters=SimpleNamespace(filters={})),
        instance_id="s1",
        universe_plugins=plugins,
        admission_cache=state,
        work_dir=tmp_path / "selector" / "maturity",
        cache=None,
        manifests={},
        calendar=calendar,
        expiry_schedule={},
        provenance=[],
    )
    assert all(BAR not in r.demands for r in seen_requests)
    maturity_outcome = maturity_plugin.resolve(
        formal_day,
        previous_day,
        {**maturity_inputs, "cutoff": cutoff},
        "CFFEX.IF@1",
        "s1",
        dict(maturity_options),
    )
    assert isinstance(maturity_outcome, Resolved)
    assert maturity_outcome.contract == "CFFEX.IF2502"

    null_cfg = SimpleNamespace(
        filters=SimpleNamespace(filters={"futures": {"min_open_interest": 100000}})
    )
    null_plugin, null_inputs, null_options, _ = _admit_selector_inputs(
        "CFFEX.IF%1",
        day=formal_day,
        previous_day=previous_day,
        cutoff=cutoff,
        config=null_cfg,
        instance_id="s1",
        universe_plugins=plugins,
        admission_cache=state,
        work_dir=tmp_path / "selector" / "null",
        cache=None,
        manifests={},
        calendar=calendar,
        expiry_schedule={},
        provenance=[],
    )
    assert null_options["min_open_interest"] == 100000
    null_replay = FuturesInputs(("CFFEX.IF",), "Asia/Shanghai", "s1", instance="s1")
    null_snapshot = _resolve_snapshot(
        null_replay,
        formal_day,
        previous_day,
        cutoff,
        "CFFEX.IF%1",
        null_plugin,
        null_inputs,
        null_options,
    )
    assert null_snapshot.contract is None
    assert isinstance(
        null_plugin.resolve(
            formal_day,
            previous_day,
            {**null_inputs, "cutoff": cutoff},
            "CFFEX.IF%1",
            "s1",
            dict(null_options),
        ),
        NormalNull,
    )

    filter_cls = type(next(iter(plugins.values())))
    monkeypatch.setattr(
        filter_cls,
        "resolve",
        lambda self, *args: DataError(formal_day, "s1", "CFFEX.IF%1", "forced daily input gap"),
    )
    with pytest.raises(BatchError, match="forced daily input gap|Universe data error"):
        _resolve_snapshot(
            FuturesInputs(("CFFEX.IF",), "Asia/Shanghai", "s2", instance="s2"),
            formal_day,
            previous_day,
            cutoff,
            "CFFEX.IF%1",
            null_plugin,
            null_inputs,
            {},
        )


def test_selector_admission_without_session_days_fails_explicitly(tmp_path):
    from types import SimpleNamespace

    from joseph_dal import AdmissionContext

    from joseph_mini.batch_admission import AdmissionState
    from joseph_mini.batch_config import DalConfig

    state, days = _selector_bundle(tmp_path)
    registered = state.providers
    dal_cfg = DalConfig.model_validate({"sources": {CAT: ["sel-cat"], BAR: ["sel-bar"]}})
    direct_state = AdmissionState(
        config=SimpleNamespace(dal=dal_cfg),
        providers=registered,
        base_dir=tmp_path,
        cache_dir=None,
        manifests={},
    )
    product_cells = [CoverageCell(BAR, days[1], "CFFEX.IF")]
    with pytest.raises(BatchError, match="session_days"):
        direct_state.admit_group(
            {BAR: product_cells},
            tmp_path / "missing-session-days",
            context=AdmissionContext(instrument_kind="futures", session_days=None),
        )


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


def test_prepare_only_bundle_scope_shortfall_reports_partial_and_exits_nonzero(
    tmp_path, monkeypatch, capsys
):
    from joseph_mini.batch_cli import main

    path, ref, _ = configure_bundle(tmp_path, monkeypatch, label="shortfall")
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    bundle_path = Path(ref.path)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["roles"][BAR]["scope"] = [
        item for item in bundle["roles"][BAR]["scope"] if item["day"] == "2025-01-02"
    ]
    bundle_path.write_text(json.dumps(bundle, sort_keys=True), encoding="utf-8")
    import hashlib

    doc["dal"]["manifest"]["sha256"] = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    doc["start"] = "2025-01-02"
    doc["end"] = "2025-01-03"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")

    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    assert code != 0
    report = json.loads(captured.out)
    assert report["status"] == "partial", report
    stages = {stage["name"]: stage["status"] for stage in report["stages"]}
    assert stages["calendar-planning"] == "completed"
    assert stages["demand-admission"] == "failed"
    assert stages["execution-cost-admission"] == "unresolved"
    assert report["error"] and "future-bar" in report["error"]

    normal_out = tmp_path / "shortfall-normal-out"
    normal_code = main(["batch", "--path-config", str(path), "--dir-output", str(normal_out)])
    capsys.readouterr()
    assert normal_code != 0
    assert not (normal_out / "manifest.json").exists()


@pytest.mark.parametrize(
    "term_clock, row_clock, accepted",
    [("09:00", "09:00", True), ("09:31", "09:00", False), ("09:00", "09:31", False)],
)
def test_host_member_terms_are_scoped_and_checked_at_open(
    tmp_path, monkeypatch, term_clock, row_clock, accepted
):
    from types import SimpleNamespace

    from joseph_mini import batch_futures_v2

    day = date(2025, 1, 2)
    decision = datetime.fromisoformat(shanghai(day.isoformat(), "10:00"))
    opening = datetime.fromisoformat(shanghai(day.isoformat(), "09:30"))
    stamp = datetime.fromisoformat(shanghai(day.isoformat(), "09:00"))
    symbols = {"CFFEX.IF2502", "CFFEX.IF2503"}
    opening_by_symbol = {
        "CFFEX.IF2502": opening,
        "CFFEX.IF2503": datetime.fromisoformat(shanghai(day.isoformat(), "09:35")),
    }
    rows_by_symbol = []
    proofs = {}
    for symbol in symbols:
        raw, _ = sample_row(TERMS, day, symbol)
        term_stamp = datetime.fromisoformat(shanghai(day.isoformat(), term_clock))
        rows_by_symbol.append(stamped(raw, day, symbol, "CFFEX.IF", term_stamp))
        clocks = dict.fromkeys(
            ("product", "symbol", "listing_date", "maturity_date", "multiplier", "tick_size"),
            stamp,
        )
        proofs[(day, "CFFEX.IF", symbol, opening_by_symbol[symbol])] = SimpleNamespace(
            day=day,
            product="CFFEX.IF",
            symbol=symbol,
            listing_date=date(2024, 6, 1),
            maturity_date=date(2025, 3, 21),
            multiplier=300.0,
            tick_size=0.2,
            field_clocks=clocks,
            known_at=datetime.fromisoformat(shanghai(day.isoformat(), row_clock)),
            source="source",
            revision_id="revision",
            content_digest="digest",
        )

    class State:
        def context_for(self, days, **kwargs):
            return kwargs

        def read_provenance(self, *args):
            return {"capability": TERMS}

        def _admit_raw(self, demands, work_dir, **kwargs):
            assert set(demands) == {TERMS}
            assert {item.symbol for item in kwargs["physical_member_demands"]} == symbols
            assert all(
                item.cutoff == opening_by_symbol[item.symbol]
                for item in kwargs["physical_member_demands"]
            )
            window = SimpleNamespace(
                provider_id="fixture", result=None, events=lambda: iter(rows_by_symbol)
            )
            return SimpleNamespace(window=lambda _: window, physical_member_proofs=proofs)

    def opens(planned, state, work_dir, cache_dir, days, physical, decisions, *, execution):
        assert execution is None
        assert physical == {day: symbols}
        assert decisions.keys() == {day}
        return {(day, symbol): opening_by_symbol[symbol] for symbol in symbols}

    monkeypatch.setattr(batch_futures_v2, "_host_opening_cutoffs", opens)
    planned = SimpleNamespace(strategy=SimpleNamespace(timezone="Asia/Shanghai"))
    inputs = batch_futures_v2._HostMemberTerms(planned, "speculative", State(), tmp_path, None, [])
    if accepted:
        inputs.admit_day(day, symbols, decision)
        assert inputs.prepare_candidates(date(2025, 1, 3)) == symbols
        assert not inputs.prepare_candidates(date(2025, 3, 22))
        with pytest.raises(BatchError, match="later than the decision clock"):
            inputs.admit_day(day, symbols, opening)
        assert inputs.cost("CFFEX.IF2502", day, decision).multiplier == 300.0
        with pytest.raises(ValueError):
            inputs.validate(day, "CFFEX.IF2504", decision)
    else:
        with pytest.raises(BatchError, match="physical execution terms admission failed"):
            inputs.admit_day(day, symbols, decision)


def test_prepare_selector_maturity_only_needs_no_daily_bar_source(tmp_path):
    from types import SimpleNamespace

    from joseph_dal.row_registration import register_row_provider
    from joseph_dal.universe_filter import activate_filters
    from weight_stub import WeightStub

    from joseph_mini.batch_admission import AdmissionState
    from joseph_mini.batch_config import BatchConfig
    from joseph_mini.batch_weight_replay import prepare_selector_coverage

    days = (date(2024, 12, 30), date(2024, 12, 31), date(2025, 1, 2), date(2025, 1, 3))
    formal_days = days[2:]
    product = "CFFEX.IF"
    syms = ("CFFEX.IF2502", "CFFEX.IF2503")

    def cat_key(row):
        return CoverageCell(CAT, date.fromisoformat(str(row["day"])), row["product"])

    def cat_fetch(cells):
        output, evidence = [], {}
        for cell in cells:
            stamp = datetime.fromisoformat(shanghai(cell.day.isoformat(), "09:00"))
            for symbol in syms:
                row, _ = sample_row(CAT, cell.day, symbol)
                output.append(stamped(row, cell.day, symbol, cell.symbol, stamp))
            evidence[cell] = stamp
        return RowFetchResult(output, completeness=evidence)

    cat_spec = sample_spec("maturity-cat", CAT, cat_key, cat_fetch)
    providers = {cat_spec.provider_id: register_row_provider(cat_spec, registry=default_registry())}
    plugins = activate_filters(["futures"])

    def run_prepare(selector):
        cfg = BatchConfig.model_validate(
            {
                "plugins": ["weight_stub"],
                "start": formal_days[0].isoformat(),
                "end": formal_days[-1].isoformat(),
                "universe": {
                    "symbols": [{"symbol": selector}],
                    "filters": {"futures": {}},
                    "plugins": ["futures"],
                },
                "portfolios": [{"id": "equal", "klass": "ActiveEqualNotional"}],
                "accounts": [
                    {"id": "main", "initial_capital": 100000, "fractional_diagnostic": True}
                ],
                "strategies": [
                    {
                        "id": "s1",
                        "portfolio": "equal",
                        "accounts": ["main"],
                        "klass": "WeightStub",
                        "params": {},
                    }
                ],
                "trading_gateway": {"params": {"fill_timing": "same_close"}},
                "dal": {"sources": {CAT: [cat_spec.provider_id]}},
            }
        )
        assert BAR not in cfg.dal.sources
        state = AdmissionState(
            config=cfg, providers=providers, base_dir=tmp_path, cache_dir=None, manifests={}
        )
        strategy = WeightStub(primary_instrument=selector)
        strategy.plan(list(formal_days), [days[0], days[1]])
        strategy.primary_instrument = selector
        strategy.products = (product,)
        instance = SimpleNamespace(
            strategy=strategy,
            declaration=SimpleNamespace(clock=strategy.clock, lookback_sessions=0),
            security=None,
            settings=SimpleNamespace(timing="same_close"),
            daily_clock=False,
            minute_interval=5,
            strategy_cells={},
            expiry_schedule={},
        )
        cutoffs = {
            day: datetime.fromisoformat(shanghai(day.isoformat(), "09:35")) for day in formal_days
        }
        prepare_selector_coverage(
            cfg,
            instance,
            instance_id="s1",
            work_dir=tmp_path / selector.replace("%", "_").replace("@", "_"),
            admission_cache=state,
            universe_plugins=plugins,
            cache=None,
            day_cutoffs=cutoffs,
        )
        return {capability for capability, _, _ in state.admitted_results}

    assert run_prepare("CFFEX.IF@1") == {CAT}
    with pytest.raises(BatchError, match="configure a source for future-bar"):
        run_prepare("CFFEX.IF%1")


@pytest.mark.parametrize("omit", [None, "2024-12-31", "2025-01-01", "2025-01-03"])
def test_bundle_calendar_only_trims_estimated_prefix(tmp_path, monkeypatch, omit):
    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    path, ref, _ = configure_bundle(tmp_path, monkeypatch)
    roles = json.loads(Path(ref.path).read_bytes())["roles"]
    for revision in roles["trading-calendar"]["revisions"]:
        revision["scope"] = [
            cell
            for cell in revision["scope"]
            if cell["day"] >= "2024-12-31" and cell["day"] != omit
        ]
    doc = yaml.safe_load(path.read_text())
    _, doc["dal"]["manifest"] = _write_bundle(tmp_path / "bounded.json", roles)
    path.write_text(yaml.safe_dump(doc))
    report = _prepare(tmp_path, path)
    if omit is None:
        assert report["status"] == "prepared", report.get("error")
    elif omit == "2024-12-31":
        assert report["status"] == "failed"
        assert "0 of 1 warm-up sessions" in str(report["error"])
    else:
        assert report["status"] == "failed"
        error = str(report["error"])
        assert "fixed scope mismatch" in error or (
            f"insufficient coverage for trading-calendar: 1 missing cells on {omit}" in error
        )


@pytest.mark.parametrize("missing", [None, "signal", "prior"])
def test_fixed_minute_bundle_distinguishes_signal_and_execution_history(
    tmp_path, monkeypatch, missing
):
    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    minute = "future-bar-minute"
    early = date(2024, 12, 30)
    days = {
        minute: LAKE_DAYS[BAR] if missing == "signal" else (early, *LAKE_DAYS[BAR]),
        BAR: LAKE_DAYS[BAR][1:] if missing == "prior" else LAKE_DAYS[BAR],
    }
    path, _, _ = configure_bundle(tmp_path, monkeypatch, minute_snapshot=True, days=days)

    def demands(self, start, end):
        assert self.warmup_dates == [early, date(2024, 12, 31)]
        return [
            CoverageCell(minute, day, self.primary_instrument, 5)
            for day in self.warmup_dates + self.sessions
        ]

    monkeypatch.setattr(weight_stub.WeightStub, "warmup_sessions", 2)
    monkeypatch.setattr(weight_stub.WeightStub, "clock", minute)
    monkeypatch.setattr(weight_stub.WeightStub, "demands", demands)
    report = _prepare(tmp_path, path)
    if missing is None:
        assert report["status"] == "prepared", report.get("error")
    else:
        assert report["status"] == ("failed" if missing == "signal" else "partial")
        error = str(report["error"])
        capability, day = (minute, "2024-12-30") if missing == "signal" else (BAR, "2024-12-31")
        assert capability in error
        assert "fixed scope mismatch" in error or (
            f"insufficient coverage for {capability}: 1 missing cells on {day}" in error
            and "CFFEX.IF2502" in error
        )


def test_research_fixed_terms_use_member_admission_at_day_clock(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from joseph_mini import batch_futures_v2

    day = date(2025, 1, 2)
    cutoff = datetime.fromisoformat(shanghai(day.isoformat(), "10:00"))
    opening = datetime.fromisoformat(shanghai(day.isoformat(), "09:30"))
    symbol = "CFFEX.IF9901"
    planned = SimpleNamespace(
        strategy=SimpleNamespace(primary_instrument=symbol, additional_instruments=()),
        declaration=object(),
        settings=SimpleNamespace(timing="next_open"),
    )
    state = SimpleNamespace(
        config=SimpleNamespace(
            dal=SimpleNamespace(research_futures_catalog=True, manifest=object())
        )
    )
    observed = []

    class Terms:
        def __init__(self, *args):
            pass

        def admit_day(self, target_day, symbols, clock):
            observed.append((target_day, symbols, clock))

    monkeypatch.setattr(batch_futures_v2, "_overnight_opens", lambda *args: {day: opening})
    monkeypatch.setattr(batch_futures_v2, "_HostMemberTerms", Terms)
    batch_futures_v2.admit_terms(
        planned,
        "speculative",
        state,
        tmp_path,
        None,
        [],
        {day: cutoff},
        {CoverageCell(TERMS, day, None)},
    )
    assert observed == [(day, {symbol}, cutoff)]
    with pytest.raises(BatchError, match="missing decision clock"):
        batch_futures_v2.admit_terms(
            planned,
            "speculative",
            state,
            tmp_path,
            None,
            [],
            {day: None},
            {CoverageCell(TERMS, day, None)},
        )


def test_research_selector_defers_terms_until_members_are_selected(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from joseph_mini import batch_futures_v2

    selector = "CFFEX.IF@1"
    planned = SimpleNamespace(
        strategy=SimpleNamespace(primary_instrument=selector, additional_instruments=()),
    )
    state = SimpleNamespace(
        config=SimpleNamespace(
            dal=SimpleNamespace(research_futures_catalog=True, manifest=object())
        )
    )
    sentinel = object()
    monkeypatch.setattr(batch_futures_v2, "_HostMemberTerms", lambda *args: sentinel)
    day = date(2025, 1, 2)
    assert (
        batch_futures_v2.admit_terms(
            planned,
            "speculative",
            state,
            tmp_path,
            None,
            [],
            {day: None},
            {CoverageCell(TERMS, day, None)},
        )
        is sentinel
    )


def _research_three_session_bundle(tmp_path, monkeypatch, *, selector):
    """Build an isolated bundle with three formal sessions and one warm-up session."""
    import sys

    from test_batch_weights import rows as original_rows

    from joseph_mini.batch import run_batch

    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")

    def three_session_rows():
        data = original_rows()
        for capability in ("example-bars", "future-bar-minute"):
            data[capability] += [
                json.loads(json.dumps(row).replace("2025-01-03", "2025-01-06"))
                for row in data[capability]
                if row["day"] == "2025-01-03"
            ]
        template = data["trading-calendar"][-1]
        for day in ("2025-01-04", "2025-01-05", "2025-01-06"):
            row = json.loads(json.dumps(template).replace("2025-01-03", day))
            row["is_trading"] = day == "2025-01-06"
            data["trading-calendar"].append(row)
        return data

    def batch(root, path, prepare_only=False):
        return run_batch(
            load_config(path, start="2025-01-02", end="2025-01-06"),
            base_dir=root / "clock-work",
            output=None if prepare_only else root / "clock-out",
            date_source="cli",
            prepare_only=prepare_only,
        )

    module = sys.modules[__name__]
    monkeypatch.setattr(module, "rows", three_session_rows)
    monkeypatch.setattr(module, "_prepare", lambda root, path: batch(root, path, True))
    monkeypatch.setattr(module, "run", batch)
    days = (date(2024, 12, 31), date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6))
    path, _, _ = configure_bundle(
        tmp_path,
        monkeypatch,
        minute_snapshot=True,
        days={capability: days for capability in (BAR, CAT, TERMS, "future-bar-minute")},
    )
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    doc["dal"]["research_inputs"] = {
        "source": "synthetic",
        "reason": "synthetic",
        "scope": "catalog",
        "manifest_sha256": doc["dal"]["manifest"]["sha256"],
    }
    doc["dal"]["research_futures_catalog"] = True
    if selector:
        doc["strategies"][0]["params"].pop("primary_instrument")
        doc["strategies"][0]["params"].pop("products")
        doc["universe"] = {
            "symbols": [{"symbol": "CFFEX.IF@1"}],
            "filters": {"futures": {"min_volume": 0}},
        }
        monkeypatch.setattr(
            weight_stub.WeightStub,
            "demands",
            lambda self, start, end: [
                CoverageCell("example-bars", day, "IF") for day in self.sessions
            ],
        )
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path, batch


@pytest.mark.parametrize("selector", [False, True], ids=["fixed", "selector"])
@pytest.mark.parametrize("missing", ["2025-01-02", "2025-01-03", "2025-01-06"])
def test_research_batch_rejects_missing_session_clock_without_results(
    tmp_path, monkeypatch, selector, missing
):
    from contextlib import closing

    import joseph_mini.batch as batch_module

    path, batch = _research_three_session_bundle(tmp_path, monkeypatch, selector=selector)
    original = batch_module._merged_events
    removed = []

    def clock_without_day(capability, *args):
        with closing(original(capability, *args)) as stream:
            for stamp, row in stream:
                if capability == "example-bars" and str(row.get("day")) == missing:
                    removed.append(stamp)
                    continue
                yield stamp, row

    monkeypatch.setattr(batch_module, "_merged_events", clock_without_day)
    with pytest.raises(BatchError, match=f"missing .*decision clock.*{missing}"):
        batch(tmp_path, path)
    assert removed
    output = tmp_path / "clock-out"
    assert not (output / "run.json").exists()
    assert not (output / "manifest.json").exists()
    assert not [p for p in output.rglob("*") if p.is_file() and p.name != ".batch-incomplete"]


def test_research_selector_batch_binds_declared_warmup_to_its_own_day(tmp_path, monkeypatch):
    from joseph_mini.batch_admission import AdmissionState

    path, batch = _research_three_session_bundle(tmp_path, monkeypatch, selector=True)
    seen = []

    def capture_roster(self, day, products, *, work_dir, cache_dir, cutoff):
        seen.append((day, cutoff))
        raise BatchError("synthetic roster cutoff captured")

    monkeypatch.setattr(AdmissionState, "catalog_roster", capture_roster)
    with pytest.raises(BatchError, match="synthetic roster cutoff captured"):
        batch(tmp_path, path)
    assert seen == [(date(2024, 12, 31), datetime.fromisoformat(shanghai("2024-12-31", "18:00")))]


@pytest.mark.parametrize("research", [False, True], ids=["default", "research"])
@pytest.mark.parametrize(
    ("timing", "missing_capability"),
    [
        ("same_close", None),
        ("same_close", "future-bar-minute"),
        ("next_open", None),
        ("next_open", "daily-signal"),
        ("next_open", "futures_open"),
        ("next_close", None),
        ("next_close", "future-bar"),
    ],
)
def test_research_prepare_roll_admits_held_contract_market_inputs(
    tmp_path, monkeypatch, research, timing, missing_capability
):
    from types import SimpleNamespace

    from joseph_mini import batch_weight_replay as replay
    from joseph_mini.batch_futures_v2 import _HostMemberTerms
    from joseph_mini.daily_futures import OPEN_CAPABILITY

    previous, first, roll = date(2024, 12, 31), date(2025, 1, 2), date(2025, 1, 3)
    old, new = "CFFEX.IF2502", "CFFEX.IF2503"
    strategy = SimpleNamespace(
        sessions=[first, roll],
        warmup_dates=[previous],
        primary_instrument="CFFEX.IF@1",
        products=("CFFEX.IF",),
        timezone="Asia/Shanghai",
    )
    instance = SimpleNamespace(
        strategy=strategy,
        declaration=SimpleNamespace(clock="daily-signal", lookback_sessions=0),
        security=None,
        settings=SimpleNamespace(timing=timing),
        daily_clock=timing != "same_close",
        minute_interval=5,
        strategy_cells={},
        expiry_schedule={},
    )
    config = SimpleNamespace(
        dal=SimpleNamespace(research_futures_catalog=research),
        settlement_cutoffs=None,
        session_close=None,
    )
    market_cells = []
    member_days = []

    class State:
        def __init__(self):
            self.manifests = {}

        def bar_context(self, cells, calendar):
            assert all(cell.interval == instance.minute_interval for cell in cells)

        def admit_cached(self, capability, cells, **kwargs):
            for cell in cells:
                market_cells.append((capability, cell.day, cell.symbol))
                if capability == missing_capability and cell.day == roll and cell.symbol == old:
                    raise BatchError(f"synthetic missing {capability} for {old} on {roll}")
            return "synthetic", None

    class MemberTerms(_HostMemberTerms):
        def __init__(self):
            self._prepared_maturities = {}

        def admit_day(self, day, symbols, cutoff):
            member_days.append((day, set(symbols)))
            for symbol in symbols:
                first_day = self._prepared_maturities.get(symbol, (day, day))[0]
                self._prepared_maturities[symbol] = (first_day, date(2025, 2, 21))

        def validate(self, day, symbol, cutoff):
            return {}

    def resolve(replay_instance, day, previous_day, cutoff, selector, *args):
        snapshot = SimpleNamespace(contract=old if day == first else new, cutoff=cutoff)
        replay_instance._selector_snapshots[(day, selector)] = snapshot
        return snapshot

    monkeypatch.setattr(
        replay, "_admit_selector_inputs", lambda *args, **kwargs: (None, {}, {}, ())
    )
    monkeypatch.setattr(replay, "_resolve_snapshot", resolve)
    cutoffs = {
        day: datetime.fromisoformat(shanghai(day.isoformat(), "10:00")) for day in (first, roll)
    }

    def prepare():
        replay.prepare_selector_coverage(
            config,
            instance,
            instance_id="strategy",
            day_cutoffs=cutoffs,
            work_dir=tmp_path,
            admission_cache=State(),
            universe_plugins={},
            cache=None,
            futures_terms=MemberTerms(),
        )

    if research and missing_capability:
        with pytest.raises(replay.SelectorPrepareError, match="synthetic missing"):
            prepare()
    else:
        prepare()
    assert member_days == [(first, {old}), (roll, {old, new})]
    if timing == "same_close":
        assert (("future-bar-minute", roll, old) in market_cells) is research
    elif timing == "next_close":
        assert ((BAR, roll, old) in market_cells) is research
    else:
        assert (("daily-signal", roll, old) in market_cells) is research
        if missing_capability != "daily-signal" or not research:
            assert ((OPEN_CAPABILITY, roll, old) in market_cells) is research


def test_daily_v2_accepts_four_fixed_products_and_rejects_same_close():
    from types import SimpleNamespace

    from joseph_mini.batch_futures_v2 import validate_strategy

    day = date(2025, 1, 2)
    config = SimpleNamespace(
        dal=SimpleNamespace(
            sources={TERMS: ["terms"], "futures_open": ["open"]}, future_bar_roles=None
        ),
        decision_cutoffs={day: datetime.fromisoformat(shanghai(day.isoformat(), "16:00"))},
        settlement_cutoffs={day: datetime.fromisoformat(shanghai(day.isoformat(), "16:00"))},
        session_close={day: datetime.fromisoformat(shanghai(day.isoformat(), "15:00"))},
    )
    strategy = SimpleNamespace(
        primary_instrument="CFFEX.IF2502",
        additional_instruments=("CFFEX.IH2502", "CFFEX.IC2502", "CFFEX.IM2502"),
        decide_composite=lambda _: None,
        build_composite_targets=lambda *args: [],
    )
    declaration = SimpleNamespace(clock=BAR)
    validate_strategy(config, strategy, declaration, "next_open")
    with pytest.raises(BatchError):
        validate_strategy(config, strategy, declaration, "same_close")


@pytest.mark.parametrize("obligation", ["none", "pending", "held", "conflicting"])
@pytest.mark.parametrize("catalog_late", [False, True])
def test_settled_member_uses_opening_only_for_existing_obligations(
    tmp_path, monkeypatch, obligation, catalog_late
):
    from types import SimpleNamespace

    from joseph_mini import batch_futures_v2

    day = date(2025, 1, 2)
    old, winner = "CFFEX.IF2502", "CFFEX.IF2503"
    decision = datetime.fromisoformat(shanghai(day.isoformat(), "18:05"))
    opening = datetime.fromisoformat(shanghai(day.isoformat(), "09:30"))
    publication = datetime.fromisoformat(shanghai(day.isoformat(), "18:00"))
    early = datetime.fromisoformat(shanghai(day.isoformat(), "09:00"))
    clock = publication if catalog_late else early
    carried = set() if obligation == "none" else {old}
    symbols = {winner} | carried
    proofs_seen = []
    open_calls = []

    def open_cutoffs(planned, state, work_dir, cache_dir, requested):
        open_calls.append(requested)
        return {(day, symbol): opening for symbol in requested[day]}

    class State:
        def context_for(self, days, **kwargs):
            return kwargs

        def read_provenance(self, *args):
            return {"capability": TERMS}

        def _admit_raw(self, demands, work_dir, **kwargs):
            members = kwargs["physical_member_demands"]
            proofs = {}
            rows = []
            for member in members:
                proofs_seen.append((member.symbol, member.cutoff))
                raw, _ = sample_row(TERMS, day, member.symbol)
                rows.append(stamped(raw, day, member.symbol, "CFFEX.IF", early))
                fields = (
                    "product",
                    "symbol",
                    "listing_date",
                    "maturity_date",
                    "multiplier",
                    "tick_size",
                )
                proof = SimpleNamespace(
                    day=day,
                    product="CFFEX.IF",
                    symbol=member.symbol,
                    listing_date=date(2024, 6, 1),
                    maturity_date=date(2025, 3, 21),
                    multiplier=300.0,
                    tick_size=0.2,
                    field_clocks=dict.fromkeys(fields, clock),
                    known_at=clock,
                    source="fixture",
                    revision_id="fixture",
                    content_digest="digest",
                )
                proofs[(day, member.product, member.symbol, member.cutoff)] = proof
            window = SimpleNamespace(provider_id="fixture", result=None, events=lambda: iter(rows))
            return SimpleNamespace(window=lambda _: window, physical_member_proofs=proofs)

    monkeypatch.setattr(batch_futures_v2, "_daily_opening_cutoffs", open_cutoffs)
    planned = SimpleNamespace(
        strategy=SimpleNamespace(timezone="Asia/Shanghai"),
        daily_clock=True,
        settings=SimpleNamespace(timing="next_open"),
    )
    inputs = batch_futures_v2._HostMemberTerms(planned, "speculative", State(), tmp_path, None, [])
    if obligation == "conflicting":
        market_open = datetime.fromisoformat(shanghai(day.isoformat(), "09:29"))
        inputs.bind_opening_cutoffs({(day, old): market_open})
        with pytest.raises(BatchError, match="conflicting opening clock"):
            inputs.admit_day(day, symbols, decision, opening_symbols=carried)
        assert inputs._opening_cutoffs[day, old] == market_open
        return
    if carried and catalog_late:
        with pytest.raises(BatchError, match="physical execution terms admission failed"):
            inputs.admit_day(day, symbols, decision, opening_symbols=carried)
    else:
        inputs.admit_day(day, symbols, decision, opening_symbols=carried)
    assert (winner, decision) in proofs_seen
    assert ((old, opening) in proofs_seen) == bool(carried)
    assert bool(open_calls) == bool(carried)


def test_prepare_reads_each_admitted_cost_clock_once(tmp_path, monkeypatch):
    from joseph_mini import batch

    path, _ = configure(tmp_path, monkeypatch)
    reads = []
    original = batch._merged_events

    def counted(capability, result, cells=None):
        if capability == "example-bars" and cells:
            reads.append(frozenset(cells))
        yield from original(capability, result, cells)

    monkeypatch.setattr(batch, "_merged_events", counted)
    assert _prepare(tmp_path, path)["status"] == "prepared"
    assert len(reads) == len(set(reads)) == 2
