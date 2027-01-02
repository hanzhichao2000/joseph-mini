"""Exact-pin runs admit each capability once and derive every session's scope from it."""

import json
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import joseph_dal
import pytest
import yaml
from joseph_dal import verify
from joseph_dal.coverage import CoverageCell
from joseph_dal.preflight import PreflightResult
from test_batch_universe_wiring import _activate_selector_fixture
from test_batch_weights import MARGIN_FIELDS, env_builder, local, shanghai, trading_days
from weight_stub import WeightStub

from joseph_mini import batch
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results

START, END = "2025-01-02", "2025-01-08"
SESSIONS = ("2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08")
HISTORY = ("2024-12-31", *SESSIONS)
STRATEGIES = (
    ("CFFEX.IF%1", 0.6, "WeightStub"),
    ("CFFEX.IF@1", 0.3, "WeightStub"),
    ("CFFEX.IF$1", 0.3, "WeightStub"),
)
FIXED = (("CFFEX.IF2502", 0.6, "WeightStub"),)
PINNED = (
    "example-bars",
    "execution-terms",
    "future-bar",
    "future-bar-minute",
    "future-contract-catalog",
    "trading-calendar",
)


def _cells(capability, day, *symbols):
    return [
        {
            "capability_id": capability,
            "day": day,
            "symbol": symbol,
            **({"interval": 5} if capability == "future-bar-minute" else {}),
        }
        for symbol in sorted(symbols)
    ]


def _interest(day, symbol):
    if symbol == "CFFEX.IF2502":
        return 2000
    return 3000 if symbol == "CFFEX.IF2503" and day >= "2025-01-03" else 1000


def _rows(calendar_first="2024-12-10", expired=False):
    """Five replay sessions for three strategies over one product."""
    trading = sorted(trading_days(calendar_first, "2025-01-10"))
    first = date.fromisoformat(calendar_first)
    calendar = [
        {
            "day": (first + timedelta(days=offset)).isoformat(),
            "subject": None,
            "timestamp": local((first + timedelta(days=offset)).isoformat(), "00:00"),
            "is_trading": (first + timedelta(days=offset)).isoformat() in trading,
        }
        for offset in range((date(2025, 1, 10) - first).days + 1)
    ]
    example = [
        {
            "day": day,
            "subject": "IF",
            "symbol": "IF",
            "timestamp": shanghai(day, clock),
            "close": 3000.0,
        }
        for day in SESSIONS
        for clock in ("09:35", "15:00")
    ]
    bars = [
        {
            "day": day,
            "subject": "IF",
            "symbol": symbol,
            "timestamp": shanghai(day, clock),
            "open": 3000.0,
            "high": 3000.0,
            "low": 3000.0,
            "close": 3000.0,
            "volume": 100.0,
        }
        for day in SESSIONS
        for clock in ("09:35", "15:00")
        for symbol in ("CFFEX.IF2502", "CFFEX.IF2503")
    ]
    contract_day = [
        {
            "day": day,
            "availability": {
                name: shanghai(day, "09:00" if day >= START else "15:00")
                for name in ("settle", "margin_rate", "multiplier", *MARGIN_FIELDS)
            },
            "subject": "IF",
            "product": "IF",
            "symbol": symbol,
            "listing_date": "2024-06-01",
            "timestamp": shanghai(day, "15:00"),
            "known_at": shanghai(day, "09:00" if day >= START else "15:00"),
            "open_interest": float(_interest(day, symbol)),
            "volume": 10.0,
            "multiplier": 300.0,
            "margin_rate": 0.1,
            "margin_rate_long": 0.1,
            "margin_rate_short": 0.1,
            "hedge_margin_rate_long": 0.1,
            "hedge_margin_rate_short": 0.1,
            "settle": 3000.0,
            "maturity_date": "2025-02-21",
        }
        for day in trading
        for symbol in ("CFFEX.IF2502", "CFFEX.IF2503")
    ]
    costs = [
        {
            "day": day,
            "subject": None,
            "timestamp": shanghai(previous, "15:00"),
            "symbol": symbol,
            "trading_date": day,
            "known_at": shanghai(previous, "15:00"),
            "rate": 0.0001,
            "fixed_per_lot": 0,
            "multiplier": 300.0,
        }
        for day in trading
        for previous in ((date.fromisoformat(day) - timedelta(days=1)).isoformat(),)
        for symbol in ("CFFEX.IF2502", "CFFEX.IF2503", "CFFEX.IH2502")
    ]
    listed = (("CFFEX.IF2502", "2025-02-21"), ("CFFEX.IF2503", "2025-03-21"))
    if expired:
        # Catalogued before first session maturity window.
        listed = (("CFFEX.IF2502", "2025-02-21"), ("CFFEX.IF2503", "2025-02-21"))
    catalog, observation = [], []
    for day in trading:
        known = shanghai(day, "09:00")
        for symbol, maturity in listed:
            catalog.append(
                {
                    "day": day,
                    "subject": "CFFEX.IF",
                    "timestamp": known,
                    "symbol": symbol,
                    "product": "CFFEX.IF",
                    "listing_date": "2024-06-01",
                    "maturity_date": maturity,
                    "multiplier": 300.0,
                    "tick_size": 0.2,
                    "known_at": known,
                    "field_known_at": {
                        key: known
                        for key in (
                            "symbol",
                            "product",
                            "listing_date",
                            "maturity_date",
                            "multiplier",
                            "tick_size",
                        )
                    },
                }
            )
            observation.append(
                {
                    "day": day,
                    "subject": symbol,
                    "timestamp": known,
                    "symbol": symbol,
                    "trading_date": day,
                    "open_interest": {"value": _interest(day, symbol), "known_at": known},
                    "volume": {"value": 100.0, "known_at": known},
                    "close": {"value": 3000.0, "known_at": known},
                }
            )

    from joseph_dal.schemas import default_registry

    t_schema = default_registry().for_capability("execution-terms")
    terms_rows = []
    for day in trading:
        t_clock = shanghai(day, "09:00")
        for symbol in ("CFFEX.IF2502", "CFFEX.IF2503"):
            r = dict.fromkeys(t_schema.fields, 0.1)
            r.update(
                day=day,
                effective_from=day,
                effective_to=day,
                rate=0.0001,
                fixed_per_lot=0.0,
                close_rate=0.0001,
                close_today_rate=0.0001,
                close_fixed_per_lot=0.0,
                close_today_fixed_per_lot=0.0,
                margin_rate_long=0.1,
                margin_rate_short=0.1,
                hedge_margin_rate_long=0.1,
                hedge_margin_rate_short=0.1,
                symbol=symbol,
                subject=None,
                timestamp=t_clock,
                known_at=t_clock,
                field_known_at=dict.fromkeys(t_schema.fields, t_clock),
            )
            terms_rows.append(r)

    return {
        "trading-calendar": calendar,
        "example-bars": example,
        "future-bar-minute": bars,
        "future-bar": contract_day,
        "execution-costs": costs,
        "execution-terms": terms_rows,
        "future-contract-catalog": catalog,
        "contract-observation": observation,
    }


def _config(build, data, name, revisions=None, strategies=STRATEGIES, selectors=True):
    from test_batch_weights import default_sources

    v2_keys = [k for k in data if k not in ("execution-costs", "contract-observation")]
    all_sources = default_sources(v2_keys)
    path = build(data, sources=all_sources, universe=None)
    config = yaml.safe_load(path.read_text())
    if selectors:
        config["universe"] = {"plugins": ["futures"], "filters": {}}
    config["strategies"] = [
        {
            "id": f"strategy-{i}",
            "portfolio": "equal",
            "accounts": ["main"],
            "klass": klass,
            "params": {"weight": weight, "products": ["IF"], "primary_instrument": primary},
        }
        for i, (primary, weight, klass) in enumerate(strategies, 1)
    ]
    if revisions is not None:
        config["dal"].pop("cache_dir", None)
        config["dal"]["revisions"] = revisions
        config["dal"]["sources"] = {
            capability: all_sources[capability]
            for capability in revisions
            if capability in all_sources
        }
    path = path.with_name(f"{name}.yaml")
    path.write_text(yaml.safe_dump(config))
    return path


def _run(root, config, output):
    batch.run_batch(
        load_config(config, start=START, end=END),
        base_dir=root / f"{output}-work",
        output=root / output,
        date_source="cli",
    )
    return read_results(root / output)


def _pins(root):
    revisions = {}
    for receipt in sorted((root / "automatic-work" / "cache").rglob("receipt.json")):
        capability = json.loads(receipt.read_text())["capability_id"]
        revisions.setdefault(capability, []).append(str(receipt.parent))
    return revisions


def _published(path):
    return {
        str(item.relative_to(path)): item.read_bytes()
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def _entries(result, index, capability):
    return [
        item
        for item in result.manifest["instances"][index]["provenance"]
        if item["capability"] == capability
    ]


def test_scope_rows_follow_the_receipt_manifest_order():
    assert batch._scope_rows(
        [
            CoverageCell("bars", date(2025, 1, 3), "B"),
            CoverageCell("bars", date(2025, 1, 2), "B"),
            CoverageCell("bars", None, None),
            CoverageCell("bars", date(2025, 1, 2), "A"),
        ]
    ) == [
        {"capability_id": "bars", "day": None, "symbol": None},
        {"capability_id": "bars", "day": "2025-01-02", "symbol": "A"},
        {"capability_id": "bars", "day": "2025-01-02", "symbol": "B"},
        {"capability_id": "bars", "day": "2025-01-03", "symbol": "B"},
    ]


def test_pinned_provenance_frame_preserves_published_shape():
    record = {
        "source": "fixture",
        "revision_id": "a",
        "content_digest": "digest-a",
    }
    result = PreflightResult(
        (),
        [],
        {
            "revisions": [
                {
                    "root": "/roots/a",
                    "record": record,
                    "scope": _cells("bars", "2025-01-03", "IF"),
                }
            ],
            "cache": {"effective": True, "source": "configuration"},
        },
    )
    assert batch._provenance("bars", "fixture", result) == {
        "capability": "bars",
        "provider": "fixture",
        "revisions": [{**record, "scope": _cells("bars", "2025-01-03", "IF")}],
        "cache": {"effective": True, "source": "configuration"},
    }


def _record(monkeypatch):
    seen = SimpleNamespace(log=[], reads=[], manifested=[])
    from joseph_dal import admission as dal_admission
    from joseph_dal import batch as dal_batch
    from joseph_dal import preflight_cache

    original_admit = joseph_dal.admit_capabilities

    def admit(request):
        for demand_capability in request.demands:
            seen.manifested.append((demand_capability, bool(request.replay_manifests)))
        return original_admit(request)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", admit)

    for module in (dal_admission, dal_batch, preflight_cache):
        original = module._preflight

        def make(original):
            def counted(demand, source, *args, **kwargs):
                cells = tuple(demand)
                capability = (
                    cells[0].capability_id
                    if cells
                    else getattr(getattr(source, "declaration", None), "capability_id", "?")
                )
                seen.log.append(("preflight", capability))
                return original(cells, source, *args, **kwargs)

            return counted

        monkeypatch.setattr(module, "_preflight", make(original))

    original_admit_receipt = verify.admit_receipt_file

    def verified(root, name, pin=None):
        seen.reads.append(json.loads((Path(root) / name).read_text())["capability_id"])
        return original_admit_receipt(root, name, pin)

    monkeypatch.setattr(verify, "admit_receipt_file", verified)
    original_memo = getattr(verify, "_admit_receipt_file", None)
    if original_memo is not None:

        def verified_memo(root, name, pin, memo, *args, **kwargs):
            seen.reads.append(json.loads((Path(root) / name).read_text())["capability_id"])
            return original_memo(root, name, pin, memo, *args, **kwargs)

        monkeypatch.setattr(verify, "_admit_receipt_file", verified_memo)

    original_decide = WeightStub.decide

    def decided(self, as_of, view):
        seen.log.append(("decide", as_of.date().isoformat()))
        return original_decide(self, as_of, view)

    monkeypatch.setattr(WeightStub, "decide", decided)
    return seen


def _admitted_before_the_first_decision(seen, count):
    kinds = [kind for kind, _ in seen.log]
    assert kinds[:count] == ["preflight"] * count
    assert "decide" in kinds
    assert "preflight" not in kinds[count:]


def test_replay_manifests_keep_their_exact_demand_validation(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    baseline = _run(
        tmp_path,
        _config(build, _rows(), "automatic", strategies=FIXED, selectors=False),
        "automatic",
    )
    manifests = {}
    from joseph_dal.row_store import iter_rows
    from joseph_dal.schemas import default_registry
    from joseph_dal.verify import admit_receipt_file

    for receipt in sorted((tmp_path / "automatic-work" / "cache").rglob("receipt.json")):
        record = json.loads(receipt.read_text())
        capability = record["capability_id"]
        cells = {}
        if (receipt.parent / "rows.json").exists():
            raw_rows = json.loads((receipt.parent / "rows.json").read_text())
            for row in raw_rows:
                cell = CoverageCell(
                    capability,
                    date.fromisoformat(str(row["day"])[:10]),
                    row["subject"],
                    5 if capability == "future-bar-minute" else None,
                )
                cells[(str(row["day"])[:10], cell.symbol or "", cell.interval)] = {
                    "capability_id": capability,
                    "day": str(row["day"])[:10],
                    "symbol": cell.symbol,
                    **({"interval": cell.interval} if cell.interval is not None else {}),
                }
        else:
            admitted = admit_receipt_file(receipt.parent, "receipt.json")
            schema = default_registry().for_capability(capability)
            for cell, _stamp, _row in iter_rows(admitted, spec=schema):
                key = (cell.day.isoformat(), cell.symbol or "", cell.interval)
                cells[key] = {
                    "capability_id": capability,
                    "day": cell.day.isoformat(),
                    "symbol": cell.symbol,
                    **({"interval": cell.interval} if cell.interval is not None else {}),
                }
        if not cells:
            continue
        manifest = manifests.setdefault(
            capability,
            {
                "status": "success",
                "source": record["source"],
                "schema_version": record["schema_version"],
                "capability_id": capability,
                "revisions": [],
                "demand": {},
            },
        )
        manifest["revisions"].append(
            {
                "root": str(receipt.parent),
                "record": record,
                "scope": [cells[key] for key in sorted(cells)],
            }
        )
        manifest["demand"].update(cells)
    for manifest in manifests.values():
        manifest["demand"] = [manifest["demand"][key] for key in sorted(manifest["demand"])]

    path = _config(build, _rows(), "manifest-config", strategies=FIXED, selectors=False)
    config = yaml.safe_load(path.read_text())
    config["dal"].pop("cache_dir")
    config["dal"]["sources"] = {
        capability: config["dal"]["sources"][capability]
        for capability in manifests
        if capability in config["dal"]["sources"]
    }
    config["dal"]["replay_manifests"] = {}
    for capability, manifest in manifests.items():
        target = tmp_path / f"{capability}.manifest.json"
        target.write_text(json.dumps(manifest))
        config["dal"]["replay_manifests"][capability] = str(target)
    path.write_text(yaml.safe_dump(config))

    seen = _record(monkeypatch)
    result = _run(tmp_path, path, "manifests")
    assert seen.manifested and all(manifested for _, manifested in seen.manifested)
    assert seen.log[0][1] == "trading-calendar"
    for name, table in baseline.instances["strategy-1"].tables.items():
        assert result.instances["strategy-1"].tables[name].equals(table), name
    for table in (tmp_path / "automatic" / "strategy-1").glob("*.parquet"):
        assert (
            table.read_bytes() == (tmp_path / "manifests" / "strategy-1" / table.name).read_bytes()
        )


def test_pinned_calendar_later_unadmitted_algorithm_stops_before_market_admission(
    tmp_path, monkeypatch
):
    import joseph_exec
    from joseph_exec_immediate import Immediate

    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _rows()
    _run(tmp_path, _config(build, data, "automatic"), "automatic")
    revisions = _pins(tmp_path)
    path = _config(build, data, "pinned", revisions)
    seen = _record(monkeypatch)

    class Missing(Immediate):
        algo_id = "missing"
        capabilities = ("missing-bars",)

    created = []

    def factory(_):
        algo = Immediate() if not created else Missing()
        created.append(algo)
        return joseph_exec.Execution(algo)

    monkeypatch.setattr(joseph_exec, "open_execution", factory)
    with pytest.raises(batch.BatchError, match="missing.*missing-bars.*WeightStub"):
        _run(tmp_path, path, "pinned")
    assert len(created) == 2
    assert seen.log
    assert all(capability == "trading-calendar" for _, capability in seen.log)
    assert set(seen.reads) <= {"trading-calendar"}
