from datetime import date
from types import SimpleNamespace

import pytest
from joseph_dal import CoverageCell

from joseph_mini.batch import (
    BatchError,
    _calendar_end,
    _instruments,
    _prepare_pinned_admissions,
)


class Strategy:
    primary_instrument = "CFFEX.IF*1"
    additional_instruments = ("CFFEX.IF*2",)
    products = ("IF",)
    sessions = (date(2025, 1, 3),)
    warmup_dates = (date(2025, 1, 2),)

    def decide_composite(self, as_of, view):
        return []


class Plugin:
    def __init__(self):
        self.calls = []

    def expand(self, selectors, days, options):
        self.calls.append((selectors, tuple(days)))
        return SimpleNamespace(
            items={CoverageCell("future-contract-catalog", days[0], selectors[0])}
        )


def test_declared_instruments_are_ordered_and_unique():
    obj = Strategy()
    assert _instruments(obj) == ("CFFEX.IF*1", "CFFEX.IF*2")
    obj.additional_instruments = ("CFFEX.IF*1",)
    with pytest.raises(BatchError, match="unique"):
        _instruments(obj)
    obj.additional_instruments = ["CFFEX.IF*2"]
    with pytest.raises(BatchError, match="tuple"):
        _instruments(obj)


def test_additional_selector_extends_calendar():
    obj = Strategy()
    obj.primary_instrument = "CFFEX.IF2502"
    config = SimpleNamespace(
        filters=SimpleNamespace(filters={"futures": {"min_sessions_before_expiry": 5}})
    )
    assert _calendar_end(config, obj, date(2025, 1, 3)) > date(2025, 1, 3)


def test_pinned_catalog_contains_all_selector_demands(monkeypatch, tmp_path):
    import joseph_dal.universe_filter as uf

    from joseph_mini import batch

    plugin = Plugin()
    monkeypatch.setattr(uf, "require_filter", lambda plugins, selector: plugin)
    calls = {}

    def fake_admit(config, capability, cells, **kwargs):
        calls[capability] = set(cells)

    monkeypatch.setattr(batch, "_admit_pinned", fake_admit)
    instance = SimpleNamespace(strategy=Strategy(), uses_selector=True, demands={})
    config = SimpleNamespace(
        start=date(2025, 1, 3),
        end=date(2025, 1, 3),
        filters=None,
        dal=SimpleNamespace(
            revisions={"future-contract-catalog": ["catalog"], "future-bar-minute": ["bars"]}
        ),
    )
    cache = SimpleNamespace(authority=None, pinned={})
    _prepare_pinned_admissions(
        config, [instance], {}, {"futures": plugin}, cache, work_dir=tmp_path, base_dir=tmp_path
    )
    assert [call[0] for call in plugin.calls] == [["CFFEX.IF*1"], ["CFFEX.IF*2"]]
    assert {cell.symbol for cell in calls["future-contract-catalog"]} == {
        "CFFEX.IF*1",
        "CFFEX.IF*2",
    }
    assert calls["future-bar-minute"] == {
        CoverageCell("future-bar-minute", date(2025, 1, 3), "IF", 5)
    }


def test_window_catalog_contains_all_selector_demands(monkeypatch, tmp_path):
    import joseph_dal.universe_filter as uf

    from joseph_mini import batch

    plugin = Plugin()
    monkeypatch.setattr(uf, "require_filter", lambda plugins, selector: plugin)
    monkeypatch.setattr(batch, "_catalog_observation_superset", lambda catalog: set())
    monkeypatch.setattr(batch, "_validate_window_authority", lambda *a, **k: None)
    captured = {}

    class Window:
        def __init__(self, capability, cells, *args, **kwargs):
            captured[capability] = cells
            self.candidates = []

    monkeypatch.setattr(batch, "_WindowAdmission", Window)
    instance = SimpleNamespace(strategy=Strategy(), uses_selector=True, demands={})
    dal = SimpleNamespace(
        providers={}, sources={"future-contract-catalog": ["local"], "future-bar-minute": ["local"]}
    )
    config = SimpleNamespace(filters=None, dal=dal)
    authority = SimpleNamespace(revision=object(), provenance=lambda: {"kind": "fixture"})
    cache = SimpleNamespace(authority=authority, windows={}, window_mode=False)
    result = batch._prepare_window_admissions(
        config,
        [instance],
        {"local": SimpleNamespace(transports=("file",))},
        {"futures": plugin},
        cache,
        work_dir=tmp_path,
        cache_dir=tmp_path,
    )
    assert result == {"kind": "fixture"} and cache.window_mode
    assert {cell.symbol for cell in captured["future-contract-catalog"]} == {
        "CFFEX.IF*1",
        "CFFEX.IF*2",
    }
    assert captured["future-bar-minute"] == {
        CoverageCell("future-bar-minute", date(2025, 1, 3), "IF", 5)
    }
