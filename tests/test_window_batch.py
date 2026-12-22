import hashlib
import json
import os
import sys
from datetime import date
from types import ModuleType

import joseph_dal
import pytest
import yaml
from joseph_dal import (
    FUTURE_BAR_MINUTE,
    FUTURE_CONTRACT_AUTHORITY,
    CapabilityDeclaration,
    CoverageCell,
    capability_descriptor,
)
from joseph_dal.verify import (
    AdmittedRevision,
    RevisionVerificationError,
    admit_receipt_file,
    replay_verification_covers,
)
from test_batch_universe_wiring import (
    _activate_selector_fixture,
    _selector_config,
    _selector_data_with_null_on,
)
from test_batch_weights import env_builder, rows, run
from test_window_production_route import _publish_authority

from joseph_mini import batch


class Authority:
    provider_id = "authority"
    transports = ("file",)
    published_only = True
    capabilities = (
        CapabilityDeclaration(
            capability_id=FUTURE_CONTRACT_AUTHORITY,
            schema_version="1",
            source="authority",
            history_mode="by_date",
        ),
    )

    @staticmethod
    def compatible(revision):
        return revision.record.source == "authority"

    @staticmethod
    def closed_week_before_for_revision(revision):
        return date(2026, 1, 5)

    @staticmethod
    def coverage(revision):
        return __import__("joseph_dal.coverage", fromlist=["Coverage"]).Coverage(
            "authority", "1", frozenset(), True
        )

    @staticmethod
    def iter_events(revision, capability):
        return iter(())


def _governed_records(cache):
    from joseph_dal.republication import authority_lineage  # noqa: F401

    records = []
    for receipt in cache.rglob("receipt.json"):
        revision = admit_receipt_file(receipt.parent, receipt.name)
        try:
            descriptor = capability_descriptor(revision.record.capability_id)
        except ValueError:
            continue
        if descriptor.policy.authority_governed:
            records.append(revision.record)
    return records


def _replace_future_bar_minute_cache(cache, keep_days):
    import shutil

    import batch_fixture
    from joseph_dal import Window, publish_revision

    namespace = cache / ("provider-" + hashlib.sha256(b"fixture").hexdigest())
    for receipt in list(namespace.rglob("receipt.json")):
        if json.loads(receipt.read_text())["capability_id"] == FUTURE_BAR_MINUTE:
            shutil.rmtree(receipt.parent)
    kept = [row for row in rows()[FUTURE_BAR_MINUTE] if row["day"] in keep_days]
    kept.sort(key=lambda row: (row["timestamp"], row["subject"]))
    destination = namespace / "future-bar-minute-partial"
    publish_revision(
        batch_fixture._Rows(kept),
        FUTURE_BAR_MINUTE,
        Window(
            start=date.fromisoformat(min(keep_days)),
            end=date.fromisoformat(max(keep_days)),
        ),
        destination,
        receipt_name="receipt.json",
    )


def _window_config(tmp_path, monkeypatch, config_path, cache, *, name="window_authority"):
    import batch_fixture
    from joseph_dal.republication import authority_lineage

    fixture = batch_fixture.FixtureProvider
    monkeypatch.setattr(fixture, "transports", ("file",))
    monkeypatch.setattr(fixture, "published_only", True, raising=False)
    monkeypatch.setattr(
        fixture,
        "closed_week_before_for_revision",
        staticmethod(lambda revision: date(2026, 1, 5)),
        raising=False,
    )
    records = _governed_records(cache)
    module = ModuleType(name)
    module.DAL_PROVIDERS = {"authority": Authority}
    monkeypatch.setitem(sys.modules, name, module)
    root = cache / ("provider-" + hashlib.sha256(b"authority").hexdigest()) / "authority"
    if (root / "receipt.json").exists():
        from joseph_api import RevisionRecord

        authority_record = RevisionRecord.model_validate_json((root / "receipt.json").read_text())
    else:
        authority_record = _publish_authority(root, authority_lineage(records))
    config = yaml.safe_load(config_path.read_text())
    if name not in config["plugins"]:
        config["plugins"].append(name)
    config["dal"]["sources"][FUTURE_CONTRACT_AUTHORITY] = ["authority"]
    config["dal"]["cache_dir"] = str(cache)
    monkeypatch.setenv("JOSEPH_DAL_AUTHORITY", str(root.relative_to(cache)))
    config_path.write_text(yaml.safe_dump(config))
    return config_path, root, authority_record, records


def test_batch_skips_ephemeral_preflight_manifest_persistence(tmp_path, monkeypatch):
    from joseph_dal import preflight

    config_path = env_builder(tmp_path, monkeypatch)(rows())
    calls = []
    original = preflight._persist

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(preflight, "_persist", spy)
    result = run(tmp_path, config_path, "no-persist")
    assert result.instances["strategy-1"]
    assert not calls
    assert list((tmp_path / "no-persist-work" / "cache").rglob("receipt.json"))


def test_window_replay_enters_replay_verification_and_reduces_receipt_walks(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    config_path = build(rows())
    baseline = run(tmp_path, config_path, "baseline")
    cache = tmp_path / "baseline-work" / "cache"
    config_path, _root, record, _records = _window_config(tmp_path, monkeypatch, config_path, cache)
    from weight_stub import WeightStub

    revisions = []
    original_admit = joseph_dal.admit_capabilities
    original_verify = AdmittedRevision._verify_receipt
    original_decide = WeightStub.decide
    walks = []
    coverage = []

    def admit(request):
        result = original_admit(request)
        if len(result.windows) > 1:
            for window in result.windows.values():
                for candidate in window.candidates:
                    revisions.extend(scoped.revision for scoped in candidate.result.revisions)
        return result

    def verify(self):
        if self in revisions:
            walks.append(self)
        return original_verify(self)

    def decide(self, as_of, view):
        coverage.append(bool(revisions) and replay_verification_covers(revisions))
        return original_decide(self, as_of, view)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", admit)
    monkeypatch.setattr(AdmittedRevision, "_verify_receipt", verify)
    monkeypatch.setattr(WeightStub, "decide", decide)
    actual = run(tmp_path, config_path, "window")
    assert coverage and all(coverage)
    assert not walks
    assert actual.run["contract_authority"] == {
        "capability": FUTURE_CONTRACT_AUTHORITY,
        "pinned": False,
        "receipt": record.model_dump(mode="json"),
    }
    receipts = {
        json.loads(path.read_text())["capability_id"]: path for path in cache.rglob("receipt.json")
    }
    assert receipts["execution-costs"].parent.parent == receipts[FUTURE_BAR_MINUTE].parent.parent
    assert all(
        table.equals(actual.instances["strategy-1"].tables[name])
        for name, table in baseline.instances["strategy-1"].tables.items()
    )
    paths = list((tmp_path / "baseline" / "strategy-1").glob("*.parquet"))
    assert paths
    for path in paths:
        assert path.read_bytes() == (tmp_path / "window" / "strategy-1" / path.name).read_bytes()


def test_window_replay_verification_rejects_in_replay_mutation_and_honors_full_verification(
    tmp_path, monkeypatch
):
    build = env_builder(tmp_path, monkeypatch)
    config_path = build(rows())
    run(tmp_path, config_path, "baseline")
    cache = tmp_path / "baseline-work" / "cache"
    config_path, _root, _record, _records = _window_config(
        tmp_path, monkeypatch, config_path, cache
    )
    from weight_stub import WeightStub

    receipt = next(
        path
        for path in cache.rglob("receipt.json")
        if json.loads(path.read_text())["capability_id"] == FUTURE_BAR_MINUTE
    )
    data_path = receipt.parent / "rows.json"
    original_decide = WeightStub.decide
    mutated = []

    def tamper(self, as_of, view):
        if not mutated:
            stat = data_path.stat()
            os.utime(data_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
            mutated.append(data_path)
        return original_decide(self, as_of, view)

    monkeypatch.setattr(WeightStub, "decide", tamper)
    with pytest.raises(RevisionVerificationError):
        run(tmp_path, config_path, "tampered")
    assert mutated
    assert not (tmp_path / "tampered" / "manifest.json").exists()

    monkeypatch.setenv("JOSEPH_DAL_FULL_VERIFICATION", "1")
    revisions = []
    original_admit = joseph_dal.admit_capabilities

    def admit(request):
        result = original_admit(request)
        for window in result.windows.values():
            for candidate in window.candidates:
                revisions.extend(scoped.revision for scoped in candidate.result.revisions)
        return result

    coverage = []
    walks = []
    original_verify = AdmittedRevision._verify_receipt

    def verify(self):
        if self in revisions:
            walks.append(self)
        return original_verify(self)

    def decide(self, as_of, view):
        coverage.append(bool(revisions) and replay_verification_covers(revisions))
        return original_decide(self, as_of, view)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", admit)
    monkeypatch.setattr(AdmittedRevision, "_verify_receipt", verify)
    monkeypatch.setattr(WeightStub, "decide", decide)
    run(tmp_path, config_path, "full")
    assert coverage and not any(coverage)
    assert walks


def test_weight_window_path_matches_legacy_tables_through_batch(tmp_path, monkeypatch):
    config_path = env_builder(tmp_path, monkeypatch)(rows())
    baseline = run(tmp_path, config_path, "baseline")
    cache = tmp_path / "baseline-work" / "cache"
    revisions = {}
    for receipt in cache.rglob("receipt.json"):
        capability = json.loads(receipt.read_text())["capability_id"]
        revisions.setdefault(capability, []).append(str(receipt.parent))
    pinned = yaml.safe_load(config_path.read_text())
    pinned["dal"].pop("cache_dir")
    pinned["dal"]["revisions"] = revisions
    pinned_path = tmp_path / "pinned.yaml"
    pinned_path.write_text(yaml.safe_dump(pinned))
    run(tmp_path, pinned_path, "pinned")
    for path in (tmp_path / "baseline" / "strategy-1").glob("*.parquet"):
        assert path.read_bytes() == (tmp_path / "pinned" / "strategy-1" / path.name).read_bytes()
    window_path, _root, _record, _records = _window_config(
        tmp_path, monkeypatch, config_path, cache
    )
    actual = run(tmp_path, window_path, "window")
    for name, table in baseline.instances["strategy-1"].tables.items():
        assert table.equals(actual.instances["strategy-1"].tables[name]), name
    for path in (tmp_path / "baseline" / "strategy-1").glob("*.parquet"):
        assert path.read_bytes() == (tmp_path / "window" / "strategy-1" / path.name).read_bytes()
    from joseph_mini.batch_results import resolve_manifest_receipts

    provenance = resolve_manifest_receipts(actual.manifest)["instances"][0]["provenance"]
    assert any(
        item["capability"] == FUTURE_CONTRACT_AUTHORITY and not item["pinned"]
        for item in provenance
    )
    assert any(row.get("receipt") for item in provenance for row in item.get("revisions", []))


def test_weight_window_defers_missing_execution_bar_until_required(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    config_path = build(rows())
    run(tmp_path, config_path, "seed-baseline")
    cache = tmp_path / "seed-baseline-work" / "cache"
    _replace_future_bar_minute_cache(cache, {"2025-01-02"})
    config_path, _root, _record, _records = _window_config(
        tmp_path, monkeypatch, config_path, cache
    )
    from weight_stub import WeightStub

    decisions = []
    decide = WeightStub.decide

    def capture(self, as_of, view):
        decisions.append(as_of.date())
        return decide(self, as_of, view)

    monkeypatch.setattr(WeightStub, "decide", capture)
    with pytest.raises(batch.BatchError, match="insufficient coverage"):
        run(tmp_path, config_path, "window-gap")
    assert date(2025, 1, 2) in decisions
    assert date(2025, 1, 3) not in decisions


def test_selector_fresh_shared_cache_replays_without_new_admissions(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    config_path = _selector_config(build, _selector_data_with_null_on(None))
    from weight_stub import WeightStub

    original_init = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original_init(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
    run(tmp_path, config_path, "selector-baseline")
    cache = tmp_path / "selector-baseline-work" / "cache"
    config_path, _root, _record, _records = _window_config(
        tmp_path, monkeypatch, config_path, cache
    )
    admissions = []
    replay_started = []
    original_admit = joseph_dal.admit_capabilities
    original_decide = WeightStub.decide

    def admit(request):
        result = original_admit(request)
        admissions.append((bool(replay_started), sorted(result.windows.keys())))
        return result

    def decide(self, as_of, view):
        replay_started.append(True)
        return original_decide(self, as_of, view)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", admit)
    monkeypatch.setattr(WeightStub, "decide", decide)
    run(tmp_path, config_path, "selector-window")
    assert admissions and not any(started for started, _ in admissions)
    assert any(
        {"future-contract-catalog", "contract-observation"} <= set(capabilities)
        for _, capabilities in admissions
    )
    paths = list((tmp_path / "selector-baseline" / "strategy-1").glob("*.parquet"))
    assert paths
    for path in paths:
        assert (
            path.read_bytes()
            == (tmp_path / "selector-window" / "strategy-1" / path.name).read_bytes()
        )


def test_no_pick_does_not_require_a_missing_session_bar_through_batch(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on("2025-01-02")
    config_path = _selector_config(build, data)
    config = yaml.safe_load(config_path.read_text())
    config["strategies"][0]["params"]["weight"] = 0.0
    config_path.write_text(yaml.safe_dump(config))
    from weight_stub import WeightStub

    original = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
    baseline = run(tmp_path, config_path, "null-baseline")
    cache = tmp_path / "null-baseline-work" / "cache"
    _replace_future_bar_minute_cache(cache, {"2025-01-02"})
    data[FUTURE_BAR_MINUTE] = [row for row in data[FUTURE_BAR_MINUTE] if row["day"] != "2025-01-03"]
    null_config = _selector_config(build, data)
    null_cfg = yaml.safe_load(null_config.read_text())
    null_cfg["strategies"][0]["params"]["weight"] = 0.0
    null_config.write_text(yaml.safe_dump(null_cfg))

    required = _selector_data_with_null_on(None)
    required_config = _selector_config(build, required)
    required_cfg = yaml.safe_load(required_config.read_text())
    required_cfg["strategies"][0]["params"]["weight"] = 0.0
    required_config.write_text(yaml.safe_dump(required_cfg))
    run(tmp_path, required_config, "required-baseline")
    required_cache = tmp_path / "required-baseline-work" / "cache"
    _replace_future_bar_minute_cache(required_cache, {"2025-01-02"})

    null_window_path, _root, _record, _records = _window_config(
        tmp_path, monkeypatch, null_config, cache
    )
    result = run(tmp_path, null_window_path, "null-window")
    assert all(
        table.equals(result.instances["strategy-1"].tables[name])
        for name, table in baseline.instances["strategy-1"].tables.items()
    )

    required[FUTURE_BAR_MINUTE] = [
        row for row in required[FUTURE_BAR_MINUTE] if row["day"] != "2025-01-03"
    ]
    config_path = _selector_config(build, required)
    config = yaml.safe_load(config_path.read_text())
    config["strategies"][0]["params"]["weight"] = 0.0
    config_path.write_text(yaml.safe_dump(config))
    config_path, _root, _record, _records = _window_config(
        tmp_path, monkeypatch, config_path, required_cache
    )
    decisions = []
    original_decide = WeightStub.decide

    def capture(self, as_of, view):
        decisions.append(as_of.date())
        return original_decide(self, as_of, view)

    monkeypatch.setattr(WeightStub, "decide", capture)
    with pytest.raises(batch.BatchError, match="required cells missing"):
        run(tmp_path, config_path, "null-required")
    assert date(2025, 1, 2) in decisions
    assert date(2025, 1, 3) not in decisions


def test_window_incremental_clock_matches_non_history_tables_and_keeps_clock_provenance(
    tmp_path, monkeypatch
):
    from datetime import datetime

    from test_batch_weights import shanghai
    from weight_stub import WeightStub

    from joseph_mini.batch_results import resolve_manifest_receipts

    data = rows()
    for row in list(data["example-bars"]):
        if row["day"] == "2025-01-02":
            data["example-bars"].append(
                {
                    key: value.replace("2025-01-02", "2024-12-31")
                    if isinstance(value, str)
                    else value
                    for key, value in row.items()
                }
            )
    for row in data["example-bars"]:
        row["known_at"] = row["timestamp"]
    monkeypatch.setattr(WeightStub, "lookback_sessions", 1)
    monkeypatch.setattr(
        WeightStub,
        "demands",
        lambda self, start, end: [
            CoverageCell(self.clock, day, product)
            for day in (*self.warmup_dates, *self.sessions)
            for product in self.products
        ],
    )
    config_path = env_builder(tmp_path, monkeypatch)(data)
    baseline = run(tmp_path, config_path, "baseline")
    cache = tmp_path / "baseline-work" / "cache"
    revisions = {}
    for receipt in cache.rglob("receipt.json"):
        capability = json.loads(receipt.read_text())["capability_id"]
        revisions.setdefault(capability, []).append(str(receipt.parent))
    pinned = yaml.safe_load(config_path.read_text())
    pinned["dal"].pop("cache_dir")
    pinned["dal"]["revisions"] = revisions
    pinned_path = tmp_path / "pinned.yaml"
    pinned_path.write_text(yaml.safe_dump(pinned))
    run(tmp_path, pinned_path, "pinned")
    window_path, _root, _record, _records = _window_config(
        tmp_path, monkeypatch, config_path, cache
    )

    def clock_request(self):
        return (
            {
                CoverageCell(self.clock, day, "IF"): {
                    datetime.fromisoformat(shanghai(day.isoformat(), clock))
                    for clock in ("09:35", "15:00")
                }
                for day in (*self.warmup_dates, *self.sessions)
            },
            {"close"},
        )

    monkeypatch.setattr(WeightStub, "incremental_clock_request", clock_request, raising=False)
    monkeypatch.setattr(
        batch._ParsedWindow, "__init__", lambda *args, **kwargs: pytest.fail("parsed window used")
    )
    run(tmp_path, window_path, "incremental")
    paths = list((tmp_path / "baseline" / "strategy-1").glob("*.parquet"))
    assert paths
    for path in paths:
        for name in ("pinned", "incremental"):
            assert path.read_bytes() == (tmp_path / name / "strategy-1" / path.name).read_bytes()
    manifest = json.loads((tmp_path / "incremental" / "manifest.json").read_text())
    provenance = [
        item
        for item in resolve_manifest_receipts(manifest)["instances"][0]["provenance"]
        if item["capability"] == "example-bars"
    ]
    assert len(provenance) == 3
    assert [item["revisions"][0]["scope"][0]["day"] for item in provenance] == [
        "2024-12-31",
        "2025-01-02",
        "2025-01-03",
    ]
    receipts = [item["revisions"][0]["receipt"] for item in provenance]
    assert len(receipts) == 3
    assert all(receipt == receipts[0] for receipt in receipts)
    assert baseline.instances["strategy-1"]
