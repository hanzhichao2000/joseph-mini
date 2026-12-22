"""Exact-pin runs admit each capability once and derive every session's scope from it."""

import json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from joseph_dal import verify
from joseph_dal.coverage import CoverageCell
from joseph_dal.preflight import GapError, PreflightResult
from joseph_dal.streaming import ScopedRevision
from test_batch_universe_wiring import _activate_selector_fixture
from test_batch_weights import env_builder, local, shanghai, trading_days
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


def _cell(day):
    return CoverageCell("bars", date(2025, 1, day), "IF")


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


def _receipt(revision_id):
    return {
        "source": "fixture",
        "revision_id": revision_id,
        "content_digest": f"digest-{revision_id}",
    }


def _admission(*roots):
    """A whole-run admission: the pinned (root, revision, covered cells) in pin order."""
    revisions, rows = [], []
    for root, revision_id, cells in roots:
        revisions.append(
            ScopedRevision(
                SimpleNamespace(record=SimpleNamespace(revision_id=revision_id)),
                frozenset(cells),
                object(),
            )
        )
        rows.append({"root": root, "record": _receipt(revision_id), "scope": []})
    return PreflightResult(tuple(revisions), [], {"revisions": rows})


def test_pinned_window_scopes_each_demand_from_one_admission():
    # The earlier day carries the later symbol, so day-major order is observable.
    first = CoverageCell("bars", date(2025, 1, 2), "IH")
    second, third, missing = (_cell(day) for day in (3, 4, 6))
    window = batch._PinnedWindow(
        "bars",
        frozenset({first, second, third, missing}),
        "fixture",
        _admission(("/roots/a", "a", {first, second}), ("/roots/b", "b", {third})),
        frozenset({missing}),
    )

    provider, result = window.scoped({second, third})
    assert provider == "fixture"
    assert [(item.revision.record.revision_id, item.scope) for item in result.revisions] == [
        ("a", frozenset({second})),
        ("b", frozenset({third})),
    ]
    # Each row is DAL's own receipt row, narrowed to the scope this read actually uses.
    assert result.manifest["revisions"] == [
        {
            "root": "/roots/a",
            "record": _receipt("a"),
            "scope": _cells("bars", "2025-01-03", "IF"),
        },
        {
            "root": "/roots/b",
            "record": _receipt("b"),
            "scope": _cells("bars", "2025-01-04", "IF"),
        },
    ]
    assert batch._provenance("bars", provider, result) == {
        "capability": "bars",
        "provider": "fixture",
        "revisions": [
            {**_receipt("a"), "scope": _cells("bars", "2025-01-03", "IF")},
            {**_receipt("b"), "scope": _cells("bars", "2025-01-04", "IF")},
        ],
    }
    single = window.scoped({first, second})[1]
    assert [row["root"] for row in single.manifest["revisions"]] == ["/roots/a"]
    assert single.revisions[0].scope == frozenset({first, second})
    assert single.manifest["revisions"][0]["scope"] == [
        *_cells("bars", "2025-01-02", "IH"),
        *_cells("bars", "2025-01-03", "IF"),
    ]
    # A cell the pins do not cover is a gap for the demand that needs it, and only then.
    with pytest.raises(
        batch.BatchError, match="insufficient coverage for bars: 1 missing cells on 2025-01-06"
    ) as error:
        window.scoped({first, missing})
    assert isinstance(error.value.__cause__, GapError)
    assert error.value.__cause__.gaps == frozenset({missing})
    assert window.scoped({first, third})[1].revisions[0].scope == frozenset({first})
    for invalid in (set(), {CoverageCell("bars", date(2025, 1, 7), "IF")}):
        with pytest.raises(batch.BatchError, match="invalid scoped demand for bars"):
            window.scoped(invalid)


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
                for name in ("settle", "margin_rate", "multiplier")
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


_ORIGINAL = SimpleNamespace(
    select=batch.select_preflight,
    admit=verify.admit_receipt_file,
    admit_with_memo=getattr(verify, "_admit_receipt_file", None),
    prepare=batch._prepare_pinned_admissions,
    calendar=batch._prepare_pinned_calendar,
    decide=WeightStub.decide,
)


def _record(monkeypatch, *, previous=False):
    """Log preflights against decisions, count verified receipts, keep the admission cache."""
    seen = SimpleNamespace(log=[], reads=[], caches=[], strict=[], manifested=[])
    original = _ORIGINAL

    def counted(cells, priority, providers, **kwargs):
        seen.log.append(("preflight", next(iter(cells)).capability_id))
        seen.manifested.append(kwargs.get("manifest") is not None)
        # One provider, exact revisions only: no discovery, manifest or partial admission.
        seen.strict.append(
            len(priority) == 1
            and kwargs.get("cache_dir") is None
            and bool(kwargs.get("revisions"))
            and kwargs.get("manifest") is None
            and not kwargs.get("allow_partial", False)
        )
        return original.select(cells, priority, providers, **kwargs)

    def verified(root, name, pin=None):
        seen.reads.append(json.loads((Path(root) / name).read_text())["capability_id"])
        return original.admit(root, name, pin)

    def verified_with_memo(root, name, pin, memo):
        if memo is not None:
            seen.reads.append(json.loads((Path(root) / name).read_text())["capability_id"])
        return original.admit_with_memo(root, name, pin, memo)

    def capturing(config, instances, providers, universe_plugins, cache, **kwargs):
        seen.caches.append(cache)
        if previous:
            return None
        return original.prepare(config, instances, providers, universe_plugins, cache, **kwargs)

    def decided(self, as_of, view):
        seen.log.append(("decide", as_of.date().isoformat()))
        return original.decide(self, as_of, view)

    def nothing(*args, **kwargs):
        return None

    # The previous pinned path admitted every demand again on its own exact key.
    monkeypatch.setattr(
        batch, "_prepare_pinned_calendar", nothing if previous else original.calendar
    )
    monkeypatch.setattr(batch, "select_preflight", counted)
    monkeypatch.setattr(verify, "admit_receipt_file", verified)
    if original.admit_with_memo is not None:
        monkeypatch.setattr(verify, "_admit_receipt_file", verified_with_memo)
    monkeypatch.setattr(batch, "_prepare_pinned_admissions", capturing)
    monkeypatch.setattr(WeightStub, "decide", decided)
    return seen


def _admitted_before_the_first_decision(seen, count):
    kinds = [kind for kind, _ in seen.log]
    assert kinds[:count] == ["preflight"] * count
    assert "decide" in kinds
    assert "preflight" not in kinds[count:]


def test_pinned_run_admits_each_capability_once_and_publishes_the_previous_bytes(
    tmp_path, monkeypatch
):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _rows()
    _run(tmp_path, _config(build, data, "automatic"), "automatic")
    revisions = _pins(tmp_path)
    assert len(revisions["contract-observation"]) == len(SESSIONS)

    previous = _record(monkeypatch, previous=True)
    _run(tmp_path, _config(build, data, "previous", revisions), "previous")
    # The selectors ask for the same cells, so even the previous path shares their key.
    assert Counter(capability for kind, capability in previous.log if kind == "preflight") == {
        "trading-calendar": len(STRATEGIES),
        "future-bar": 1,
        "example-bars": 1,
        "execution-costs": 1,
        "future-bar-minute": len(SESSIONS),
        "future-contract-catalog": len(SESSIONS),
        "contract-observation": len(SESSIONS),
    }
    retained = Counter(capability for capability, _ in previous.caches[0])
    # One retained result per strategy demand and per selector session, as before the change.
    assert retained["future-contract-catalog"] == retained["contract-observation"] == len(SESSIONS)
    assert retained["future-bar-minute"] == len(SESSIONS)

    current = _record(monkeypatch)
    result = _run(tmp_path, _config(build, data, "window", revisions), "window")

    # One strict admission per capability, each pinned receipt verified exactly once, all
    # before the first decision; no per-demand result is retained.
    assert Counter(
        capability for kind, capability in current.log if kind == "preflight"
    ) == Counter({capability: 1 for capability in PINNED})
    assert current.strict == [True] * len(PINNED)
    assert Counter(current.reads) == Counter(
        {capability: len(roots) for capability, roots in revisions.items()}
    )
    _admitted_before_the_first_decision(current, len(PINNED))
    cache = current.caches[0]
    assert not cache
    assert tuple(sorted(cache.pinned)) == PINNED
    assert all(not window.gaps for window in cache.pinned.values())
    previous_reads = sum(
        len(revisions[capability]) for kind, capability in previous.log if kind == "preflight"
    )
    assert len(previous.reads) == previous_reads > len(current.reads)
    assert _published(tmp_path / "window") == _published(tmp_path / "previous")
    assert result.instances["strategy-1"].tables["fills"].num_rows > 0
    assert len(_published(tmp_path / "window")) == 2 + 9 * len(STRATEGIES)

    # Each session's read names the pinned receipt and exactly the scope it used.
    receipts = {}
    for capability, roots in revisions.items():
        for root in roots:
            record = json.loads((Path(root) / "receipt.json").read_text())
            receipts[(capability, record["revision_id"])] = record["content_digest"]
    for instance in result.manifest["instances"]:
        for entry in instance["provenance"]:
            assert entry["provider"] == "fixture"
            for revision in entry["revisions"]:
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

    # The single-pass projection equals the per-cell one the automatic path uses.
    catalog = cache.pinned["future-contract-catalog"]
    assert batch._pinned_observation_superset(
        catalog.admitted
    ) == batch._catalog_observation_superset(
        SimpleNamespace(
            capability="future-contract-catalog",
            candidates=[(catalog.provider, catalog.admitted, catalog.gaps)],
        )
    )
    assert cache.pinned["contract-observation"].cells >= batch._pinned_observation_superset(
        catalog.admitted
    )

    # A session that needs a cell the pins do not cover reports it there, as before.
    dropped = _pins(
        tmp_path,
        skip=lambda capability, rows: (
            capability == "contract-observation" and any(row["day"] == "2025-01-06" for row in rows)
        ),
    )
    assert len(dropped["contract-observation"]) == len(revisions["contract-observation"]) - 1
    messages = []
    for legacy, name in ((True, "previous-gap"), (False, "window-gap")):
        seen = _record(monkeypatch, previous=legacy)
        with pytest.raises(
            batch.BatchError,
            match="insufficient coverage for contract-observation: 2 missing cells on 2025-01-06",
        ) as error:
            _run(tmp_path, _config(build, data, name, dropped), name)
        messages.append(str(error.value))
        decided = [day for kind, day in seen.log if kind == "decide"]
        assert "2025-01-06" in decided
        assert "2025-01-07" not in decided
        if not legacy:
            _admitted_before_the_first_decision(seen, len(PINNED) + 1)
    assert messages[0] == messages[1]

    # A cell a strategy declares must be covered before any session runs.
    declared = _pins(
        tmp_path,
        skip=lambda capability, rows: (
            capability == "execution-costs"
            and any(row["trading_date"] == "2025-01-06" for row in rows)
        ),
    )
    assert len(declared["execution-costs"]) == len(revisions["execution-costs"]) - 1
    messages = []
    for legacy, name in ((True, "previous-declared"), (False, "window-declared")):
        seen = _record(monkeypatch, previous=legacy)
        with pytest.raises(
            batch.BatchError,
            match="insufficient coverage for execution-costs: 1 missing cells on 2025-01-06",
        ) as error:
            _run(tmp_path, _config(build, data, name, declared), name)
        messages.append(str(error.value))
        assert not [day for kind, day in seen.log if kind == "decide"]
        if not legacy:
            # A declared gap stops the run before its output directory is reserved.
            assert not (tmp_path / name).exists()
    assert messages[0] == messages[1]


def test_pinned_cells_no_strategy_declares_wait_for_the_session_that_needs_them(
    tmp_path, monkeypatch
):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    # The calendar starts inside the estimated warm-up prefix, and the catalog lists a
    # contract no session can observe. Neither cell is declared by a strategy.
    data = _rows(calendar_first="2024-12-18", expired=True)
    _run(tmp_path, _config(build, data, "automatic"), "automatic")
    revisions = _pins(tmp_path)

    previous = _record(monkeypatch, previous=True)
    _run(tmp_path, _config(build, data, "previous", revisions), "previous")
    current = _record(monkeypatch)
    _run(tmp_path, _config(build, data, "window", revisions), "window")
    assert _published(tmp_path / "window") == _published(tmp_path / "previous")
    assert len(previous.reads) == sum(
        len(revisions[capability]) for kind, capability in previous.log if kind == "preflight"
    )
    assert len(previous.reads) > len(current.reads)

    # Each uncovered demand is admitted once more without the cells it cannot cover.
    expected = Counter({capability: 1 for capability in PINNED})
    expected["trading-calendar"] += 1
    expected["contract-observation"] += 1
    assert (
        Counter(capability for kind, capability in current.log if kind == "preflight") == expected
    )
    _admitted_before_the_first_decision(current, len(PINNED) + 2)
    pinned = current.caches[0].pinned
    assert pinned["trading-calendar"].gaps == {
        CoverageCell("trading-calendar", date(2024, 12, day), None)
        for day in (12, 13, 14, 15, 16, 17)
    }
    assert pinned["contract-observation"].gaps == {
        CoverageCell("contract-observation", date.fromisoformat(day), "CFFEX.IF2412")
        for day in HISTORY[:-1]
    }
    assert all(
        not window.gaps
        for capability, window in pinned.items()
        if capability not in ("trading-calendar", "contract-observation")
    )
    assert Counter(current.reads)["future-contract-catalog"] == len(
        revisions["future-contract-catalog"]
    )


def test_pinned_calendar_covers_the_widest_planning_range_once(tmp_path, monkeypatch):
    import weight_stub

    class WideWarmup(WeightStub):
        warmup_sessions = 8

    monkeypatch.setitem(weight_stub.STRATEGIES, "WideWarmup", WideWarmup)
    # The widest range is declared last, where a first-strategy estimate would miss it.
    strategies = (*STRATEGIES[1:], ("CFFEX.IF%1", 0.6, "WideWarmup"))
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _rows()
    _run(tmp_path, _config(build, data, "automatic", strategies=strategies), "automatic")
    revisions = _pins(tmp_path)

    previous = _record(monkeypatch, previous=True)
    _run(tmp_path, _config(build, data, "previous", revisions, strategies=strategies), "previous")
    current = _record(monkeypatch)
    _run(tmp_path, _config(build, data, "window", revisions, strategies=strategies), "window")
    assert _published(tmp_path / "window") == _published(tmp_path / "previous")

    def preflights(seen):
        return Counter(capability for kind, capability in seen.log if kind == "preflight")

    # Only the wide strategy's range reaches past the calendar in the previous path.
    assert preflights(previous)["trading-calendar"] == len(STRATEGIES) + 1
    # The calendar starts one day inside the widest estimated prefix: the strict attempt
    # reports that day, and the covered range is admitted once for every strategy.
    assert preflights(current)["trading-calendar"] == 2
    assert preflights(current)["future-contract-catalog"] == 1
    assert current.caches[0].pinned["trading-calendar"].gaps == {
        CoverageCell("trading-calendar", date(2024, 12, 9), None)
    }
    _admitted_before_the_first_decision(current, len(PINNED) + 1)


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
    # A manifest is validated against each read's exact demand; no pinned window replaces it.
    assert seen.caches == []
    assert seen.manifested and all(seen.manifested)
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
