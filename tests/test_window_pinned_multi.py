"""Offline synthetic window/pin Batch acceptance; never contacts a provider."""

import hashlib
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from joseph_alpha._composite_strategy import CompositeWeightStrategy
from joseph_dal import CapabilityDeclaration, CoverageCell
from joseph_dal.coverage import Coverage
from joseph_dal.republication import authority_lineage
from joseph_dal.universe_filter import Resolved
from joseph_dal.verify import admit_receipt_file
from test_batch_universe_wiring import (
    _activate_selector_fixture,
    _selector_config,
    _selector_data_with_null_on,
)
from test_batch_weights import env_builder, run
from test_window_production_route import _publish_authority

from joseph_mini import batch


def build_case(tmp_path, monkeypatch, mode, missing):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples" / "batch-fixture")
    )
    import batch_fixture
    from joseph_dal.futures_universe import FuturesUniverseFilter
    from weight_stub import WeightStub

    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None)
    if missing:
        data["future-bar-minute"] = [
            row for row in data["future-bar-minute"] if row["symbol"] != "CFFEX.IF2503"
        ]
    config_path = _selector_config(env_builder(tmp_path, monkeypatch), data)
    initial = WeightStub.__init__

    def init(self, primary_instrument, additional_instruments=(), **kwargs):
        initial(self, primary_instrument=primary_instrument, **kwargs)
        self.additional_instruments = tuple(additional_instruments)

    monkeypatch.setattr(WeightStub, "__init__", init)
    run(tmp_path, config_path, "seed")
    cache = tmp_path / "seed-work" / "cache"
    records = []
    roots = {}
    for path in cache.rglob("receipt.json"):
        revision = admit_receipt_file(path.parent, path.name)
        cap = revision.record.capability_id
        roots.setdefault(cap, []).append(str(path.parent))
        if cap in batch._GOVERNED:
            records.append(revision.record)
    assert {
        "future-contract-catalog",
        "contract-observation",
        "future-bar-minute",
    } <= roots.keys()

    fixture = batch_fixture.FixtureProvider
    monkeypatch.setattr(fixture, "transports", ("file",))
    monkeypatch.setattr(fixture, "published_only", True, raising=False)
    monkeypatch.setattr(
        fixture,
        "closed_week_before_for_revision",
        staticmethod(lambda revision: date(2026, 1, 5)),
        raising=False,
    )

    class Authority:
        provider_id = "authority"
        transports = ("file",)
        published_only = True
        capabilities = (
            CapabilityDeclaration(
                capability_id="future-contract-authority",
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
            return Coverage(
                "authority",
                "1",
                frozenset(
                    CoverageCell("future-contract-authority", date.fromisoformat(day), None)
                    for day in ("2024-12-31", "2025-01-02", "2025-01-03")
                ),
                True,
            )

        @staticmethod
        def iter_events(revision, capability):
            return iter(())

    module = ModuleType("selector_fixture_authority")
    module.DAL_PROVIDERS = {"authority": Authority}
    monkeypatch.setitem(__import__("sys").modules, module.__name__, module)
    root = cache / ("provider-" + hashlib.sha256(b"authority").hexdigest()) / "authority"
    _publish_authority(root, authority_lineage(records))
    cfg = yaml.safe_load(config_path.read_text())
    cfg["plugins"].append(module.__name__)
    cfg["strategies"][0]["params"]["additional_instruments"] = ["CFFEX.IF%2"]
    cfg["dal"]["sources"]["future-contract-authority"] = ["authority"]
    if mode == "window":
        cfg["dal"]["cache_dir"] = str(cache)
        monkeypatch.setenv("JOSEPH_DAL_AUTHORITY", str(root.relative_to(cache)))
    elif mode == "pinned":
        cfg["dal"].pop("cache_dir", None)
        roots["future-contract-authority"] = [str(root)]
        cfg["dal"]["revisions"] = roots
        monkeypatch.delenv("JOSEPH_DAL_AUTHORITY", raising=False)
    else:
        raise AssertionError(mode)
    config_path.write_text(yaml.safe_dump(cfg))

    def decide(self, as_of, view):
        if not self.decide(as_of, view):
            return []
        duplicate = dict(self.decisions[-1])
        duplicate["decision_id"] = (
            f"{duplicate['trading_date'].isoformat()}#{sum(r['trading_date'] == duplicate['trading_date'] for r in self.decisions)}"
        )
        self.decisions.append(duplicate)
        return [
            {
                "signal": "first",
                "as_of": as_of,
                "selector": self.primary_instrument,
                "weight": 0.3,
            },
            {
                "signal": "second",
                "as_of": as_of,
                "selector": self.additional_instruments[0],
                "weight": 0.2,
            },
        ]

    monkeypatch.setattr(WeightStub, "decide_composite", decide, raising=False)
    monkeypatch.setattr(
        WeightStub,
        "build_composite_targets",
        CompositeWeightStrategy.build_composite_targets,
        raising=False,
    )
    entered = []
    for function_name in ("_prepare_window_admissions", "_prepare_pinned_admissions"):
        function = getattr(batch, function_name)

        def spy(*args, _function=function, _name=function_name, **kwargs):
            entered.append(_name)
            return _function(*args, **kwargs)

        monkeypatch.setattr(batch, function_name, spy)
    observed = []
    original = FuturesUniverseFilter.resolve

    def resolve(self, day, previous, inputs, selector, instance, options):
        result = original(self, day, previous, inputs, selector, instance, options)
        observed.append((selector, result))
        return result

    monkeypatch.setattr(FuturesUniverseFilter, "resolve", resolve)
    return config_path, observed, entered


@pytest.mark.parametrize("mode", ["window", "pinned"])
def test_two_selectors_trade_with_verified_mode_receipts(tmp_path, monkeypatch, mode):
    path, calls, entered = build_case(tmp_path, monkeypatch, mode, False)
    output = run(tmp_path, path, "target")
    assert (
        "_prepare_window_admissions" if mode == "window" else "_prepare_pinned_admissions"
    ) in entered
    first = [
        (selector, value)
        for selector, value in calls
        if isinstance(value, Resolved) and value.receipt.day == date(2025, 1, 2)
    ]
    assert {s for s, _ in first} == {"CFFEX.IF%1", "CFFEX.IF%2"}
    assert all(v.receipt.input_identities for _, v in first)
    assert {v.contract for _, v in first} == {"CFFEX.IF2502", "CFFEX.IF2503"}
    fills = output.instances["strategy-1"].tables["fills"].to_pylist()
    assert {"CFFEX.IF2502", "CFFEX.IF2503"} <= {f["symbol"] for f in fills}


@pytest.mark.parametrize("mode", ["window", "pinned"])
def test_second_contract_missing_bar_fails_without_published_output(tmp_path, monkeypatch, mode):
    path, calls, entered = build_case(tmp_path, monkeypatch, mode, True)
    with pytest.raises(batch.BatchError, match=r"(future-bar-minute|contract bar)"):
        run(tmp_path, path, "target")
    assert (
        "_prepare_window_admissions" if mode == "window" else "_prepare_pinned_admissions"
    ) in entered
    assert any(
        s == "CFFEX.IF%2" and isinstance(v, Resolved) and v.contract == "CFFEX.IF2503"
        for s, v in calls
    )
    assert not (tmp_path / "target" / "manifest.json").exists()
