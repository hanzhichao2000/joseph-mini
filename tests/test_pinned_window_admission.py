"""Exact-pin runs admit each capability once and derive every session's scope from it."""

import json
from collections import Counter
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
    "contract-observation",
    "example-bars",
    "execution-costs",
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
        # Catalogued but matured before every session: no session ever observes it.
        listed += (("CFFEX.IF2412", "2024-12-20"),)
    catalog, observation = [], []
    for day in trading:
        known = f"{day}T07:00:00+00:00"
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
                    "known_at": known,
                    "field_known_at": {
                        key: known for key in ("symbol", "product", "listing_date", "maturity_date")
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
    return {
        "trading-calendar": calendar,
        "example-bars": example,
        "future-bar-minute": bars,
        "future-bar": contract_day,
        "execution-costs": costs,
        "future-contract-catalog": catalog,
        "contract-observation": observation,
    }


def _config(build, data, name, revisions=None, strategies=STRATEGIES, selectors=True):
    sources = {
        key: ["fixture"]
        for key in data
        if selectors or key not in {"future-contract-catalog", "contract-observation"}
    }
    path = build(data, sources=sources, universe=None)
    config = yaml.safe_load(path.read_text())
    if selectors:
        config["universe"] = {"plugins": ["futures"], "filters": {}}
        config["dal"]["sources"].update(
            {
                capability: ["fixture"]
                for capability in ("future-contract-catalog", "contract-observation")
            }
        )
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
        config["dal"].pop("cache_dir")
        config["dal"]["revisions"] = revisions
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


def _pins(root, skip=lambda capability, rows: False):
    """Pin every revision the automatic run published, except those a test drops."""
    revisions = {}
    for receipt in sorted((root / "automatic-work" / "cache").rglob("receipt.json")):
        capability = json.loads(receipt.read_text())["capability_id"]
        data = "coverage.json" if capability == "execution-costs" else "rows.json"
        rows = json.loads((receipt.parent / data).read_text())
        if not skip(capability, rows):
            revisions.setdefault(capability, []).append(str(receipt.parent))
    assert tuple(sorted(revisions)) == PINNED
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

        def verified_memo(root, name, pin, memo):
            seen.reads.append(json.loads((Path(root) / name).read_text())["capability_id"])
            return original_memo(root, name, pin, memo)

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


def test_pinned_run_admits_each_capability_once_and_publishes_the_expected_bytes(
    tmp_path, monkeypatch
):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _rows()
    baseline = _run(tmp_path, _config(build, data, "automatic"), "automatic")
    revisions = _pins(tmp_path)
    assert len(revisions["contract-observation"]) == len(SESSIONS)
    current = _record(monkeypatch)
    result = _run(tmp_path, _config(build, data, "window", revisions), "window")

    assert Counter(
        capability for kind, capability in current.log if kind == "preflight"
    ) == Counter({capability: 1 for capability in PINNED})
    assert Counter(current.reads) == Counter(
        {capability: len(roots) for capability, roots in revisions.items()}
    )
    _admitted_before_the_first_decision(current, len(PINNED))
    for name, table in baseline.instances["strategy-1"].tables.items():
        assert result.instances["strategy-1"].tables[name].equals(table), name
    assert result.instances["strategy-1"].tables["fills"].num_rows > 0
    assert len(_published(tmp_path / "window")) == 2 + 9 * len(STRATEGIES)

    receipts = {}
    for capability, roots in revisions.items():
        for root in roots:
            record = json.loads((Path(root) / "receipt.json").read_text())
            receipts[(capability, record["revision_id"])] = record["content_digest"]
    for instance in result.manifest["instances"]:
        for entry in instance["provenance"]:
            assert entry["provider"] == "fixture"
            for revision in entry["revisions"]:
                assert "receipt" not in revision
                assert revision["source"] == "fixture"
                assert (
                    revision["content_digest"]
                    == receipts[(entry["capability"], revision["revision_id"])]
                )
    for index in range(len(STRATEGIES)):
        catalog = _entries(result, index, "future-contract-catalog")
        assert [len(item["revisions"]) for item in catalog] == [1] * len(SESSIONS)
        assert [item["revisions"][0]["scope"] for item in catalog] == [
            _cells("future-contract-catalog", day, "CFFEX.IF") for day in HISTORY[:-1]
        ]
        observation = _entries(result, index, "contract-observation")
        assert [len(item["revisions"]) for item in observation] == [1] * len(SESSIONS)
        assert [item["revisions"][0]["scope"] for item in observation] == [
            _cells("contract-observation", day, "CFFEX.IF2502", "CFFEX.IF2503")
            for day in HISTORY[:-1]
        ]
        bars = _entries(result, index, "future-bar-minute")
        assert sorted(item["revisions"][0]["scope"][0]["day"] for item in bars) == list(SESSIONS)
        assert all(
            item["revisions"][0]["scope"] == _cells("future-bar-minute", day, "IF")
            for item, day in zip(bars, SESSIONS, strict=True)
        )
    calendar = _entries(result, 0, "trading-calendar")
    assert min(scope["day"] for scope in calendar[0]["revisions"][0]["scope"]) == "2024-12-12"

    # Deterministic pinned publication: the same pins and configuration produce equal bytes.
    _run(tmp_path, _config(build, data, "window-again", revisions), "window-again")
    assert _published(tmp_path / "window") == _published(tmp_path / "window-again")

    dropped = _pins(
        tmp_path,
        skip=lambda capability, rows: (
            capability == "contract-observation" and any(row["day"] == "2025-01-06" for row in rows)
        ),
    )
    seen = _record(monkeypatch)
    with pytest.raises(
        batch.BatchError,
        match="insufficient coverage for contract-observation: 2 missing cells on 2025-01-06",
    ):
        _run(tmp_path, _config(build, data, "window-gap", dropped), "window-gap")
    decided = [day for kind, day in seen.log if kind == "decide"]
    assert "2025-01-06" in decided
    assert "2025-01-07" not in decided
    _admitted_before_the_first_decision(seen, len(PINNED))

    declared = _pins(
        tmp_path,
        skip=lambda capability, rows: (
            capability == "execution-costs"
            and any(row["trading_date"] == "2025-01-06" for row in rows)
        ),
    )
    seen = _record(monkeypatch)
    with pytest.raises(
        batch.BatchError,
        match="insufficient coverage for execution-costs: 1 missing cells on 2025-01-06",
    ):
        _run(tmp_path, _config(build, data, "window-declared", declared), "window-declared")
    assert not [day for kind, day in seen.log if kind == "decide"]
    assert not (tmp_path / "window-declared").exists()


def test_pinned_cells_no_strategy_declares_wait_for_the_session_that_needs_them(
    tmp_path, monkeypatch
):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _rows(calendar_first="2024-12-18", expired=True)
    baseline = _run(tmp_path, _config(build, data, "automatic"), "automatic")
    revisions = _pins(tmp_path)
    current = _record(monkeypatch)
    result = _run(tmp_path, _config(build, data, "window", revisions), "window")
    assert Counter(
        capability for kind, capability in current.log if kind == "preflight"
    ) == Counter({capability: 1 for capability in PINNED})
    _admitted_before_the_first_decision(current, len(PINNED))
    assert Counter(current.reads) == Counter(
        {capability: len(roots) for capability, roots in revisions.items()}
    )
    for name, table in baseline.instances["strategy-1"].tables.items():
        assert result.instances["strategy-1"].tables[name].equals(table), name


def test_pinned_calendar_covers_the_widest_planning_range_once(tmp_path, monkeypatch):
    import weight_stub

    class WideWarmup(WeightStub):
        warmup_sessions = 8

    monkeypatch.setitem(weight_stub.STRATEGIES, "WideWarmup", WideWarmup)
    strategies = (*STRATEGIES[1:], ("CFFEX.IF%1", 0.6, "WideWarmup"))
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _rows()
    baseline = _run(tmp_path, _config(build, data, "automatic", strategies=strategies), "automatic")
    revisions = _pins(tmp_path)
    current = _record(monkeypatch)
    result = _run(
        tmp_path, _config(build, data, "window", revisions, strategies=strategies), "window"
    )

    def preflights(seen):
        return Counter(capability for kind, capability in seen.log if kind == "preflight")

    assert preflights(current)["trading-calendar"] == 1
    assert preflights(current)["future-contract-catalog"] == 1
    assert preflights(current) == Counter({capability: 1 for capability in PINNED})
    _admitted_before_the_first_decision(current, len(PINNED))
    for name, table in baseline.instances["strategy-1"].tables.items():
        assert result.instances["strategy-1"].tables[name].equals(table), name


def test_replay_manifests_keep_their_exact_demand_validation(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    baseline = _run(
        tmp_path,
        _config(build, _rows(), "automatic", strategies=FIXED, selectors=False),
        "automatic",
    )
    manifests = {}
    for receipt in sorted((tmp_path / "automatic-work" / "cache").rglob("receipt.json")):
        record = json.loads(receipt.read_text())
        capability = record["capability_id"]
        data = "coverage.json" if capability == "execution-costs" else "rows.json"
        rows = json.loads((receipt.parent / data).read_text())
        cells = {
            (row["day"], row["subject"] or ""): {
                "capability_id": capability,
                "day": row["day"],
                "symbol": row["subject"],
                **({"interval": 5} if capability == "future-bar-minute" else {}),
            }
            for row in rows
        }
        manifest = manifests.setdefault(
            capability,
            {
                "status": "success",
                "source": "fixture",
                "schema_version": "1",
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
    assert sorted(manifests) == [
        capability
        for capability in PINNED
        if "-catalog" not in capability and "-observation" not in capability
    ]

    path = _config(build, _rows(), "manifest-config", strategies=FIXED, selectors=False)
    config = yaml.safe_load(path.read_text())
    config["dal"].pop("cache_dir")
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
