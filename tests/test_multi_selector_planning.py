from datetime import date
from types import SimpleNamespace

import pytest
from joseph_dal import (
    FUTURE_BAR_MINUTE,
    FUTURE_CONTRACT_CATALOG,
    CoverageCell,
)

from joseph_mini.batch import (
    BatchError,
    _calendar_end,
    _instruments,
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
        return SimpleNamespace(items={CoverageCell(FUTURE_CONTRACT_CATALOG, days[0], selectors[0])})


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


def _state(tmp_path, capability_sources, revisions, authority=False):
    from joseph_mini.batch_admission import AdmissionState

    config = SimpleNamespace(
        start=date(2025, 1, 3),
        end=date(2025, 1, 3),
        filters=None,
        dal=SimpleNamespace(
            sources={name: ["local"] for name in capability_sources},
            revisions=revisions,
            replay_manifests={},
            expected_records={},
            providers={},
            corporate_actions=None,
        ),
    )
    state = AdmissionState(
        config=config,
        providers={"local": SimpleNamespace(transports=("file",))},
        base_dir=tmp_path,
        cache_dir=tmp_path,
        manifests={},
    )
    if authority:
        state.authority = SimpleNamespace(revision=object(), expected_record=None)
    return state


def test_pinned_catalog_contains_all_selector_demands(monkeypatch, tmp_path):
    import joseph_dal
    import joseph_dal.universe_filter as uf

    from joseph_mini.batch_admission import prepare_pinned_admissions

    plugin = Plugin()
    monkeypatch.setattr(uf, "require_filter", lambda plugins, selector: plugin)
    captured = []
    monkeypatch.setattr(
        joseph_dal,
        "admit_capabilities",
        lambda request: captured.append(request) or SimpleNamespace(windows={}),
    )
    instance = SimpleNamespace(strategy=Strategy(), uses_selector=True, demands={})
    state = _state(
        tmp_path,
        (FUTURE_CONTRACT_CATALOG, FUTURE_BAR_MINUTE),
        {FUTURE_CONTRACT_CATALOG: ["catalog"], FUTURE_BAR_MINUTE: ["bars"]},
    )
    prepare_pinned_admissions(state, [instance], {"futures": plugin}, work_dir=tmp_path)
    assert [call[0] for call in plugin.calls] == [["CFFEX.IF*1"], ["CFFEX.IF*2"]]
    assert len(captured) == 1
    assert {cell.symbol for cell in captured[0].demands[FUTURE_CONTRACT_CATALOG]} == {
        "CFFEX.IF*1",
        "CFFEX.IF*2",
    }
    assert set(captured[0].demands[FUTURE_BAR_MINUTE]) == {
        CoverageCell(FUTURE_BAR_MINUTE, date(2025, 1, 3), "IF", 5)
    }


def test_window_catalog_contains_all_selector_demands(monkeypatch, tmp_path):
    import joseph_dal
    import joseph_dal.universe_filter as uf

    from joseph_mini.batch_admission import prepare_window_admissions

    plugin = Plugin()
    monkeypatch.setattr(uf, "require_filter", lambda plugins, selector: plugin)
    captured = []
    monkeypatch.setattr(
        joseph_dal,
        "admit_capabilities",
        lambda request: captured.append(request) or SimpleNamespace(windows={}),
    )
    instance = SimpleNamespace(strategy=Strategy(), uses_selector=True, demands={})
    state = _state(
        tmp_path,
        (FUTURE_CONTRACT_CATALOG, FUTURE_BAR_MINUTE),
        {},
        authority=True,
    )
    prepare_window_admissions(state, [instance], {"futures": plugin}, work_dir=tmp_path)
    assert state.window_mode
    assert len(captured) == 1
    request = captured[0]
    assert {cell.symbol for cell in request.demands[FUTURE_CONTRACT_CATALOG]} == {
        "CFFEX.IF*1",
        "CFFEX.IF*2",
    }
    assert set(request.demands[FUTURE_BAR_MINUTE]) == {
        CoverageCell(FUTURE_BAR_MINUTE, date(2025, 1, 3), "IF", 5)
    }
    assert request.context.project_catalog_to_observation is True
