from copy import deepcopy
from datetime import timedelta

import pytest
from joseph_alpha.components import Momentum, TopK
from joseph_alpha.signals import ReturnScore
from test_batch_memory import (
    LEVELS,
    SESSIONS,
    START,
    SYMBOLS,
    TRADED,
    document,
    isolated,
    stamp,
)

from joseph_mini.batch import runtime_context
from joseph_mini.batch_config import validate_batch_config
from joseph_mini.experimental.research import DailyClose, FactorRequest, observe
from joseph_mini.experimental.research_parity import compare_traces, run_batch_parity

pytest_plugins = ("test_batch_memory", "test_composed_decision")

LAYERS = ("inputs", "selection", "clock", "values_state", "signal", "intent")


def test_first_difference_respects_six_layers_and_reports_location():
    baseline = {layer: [{"asset": "A", "value": 1}] for layer in LAYERS}
    for layer in LAYERS:
        changed = deepcopy(baseline)
        changed[layer][0]["value"] = 2
        report = compare_traces(baseline, changed)
        assert report.difference.layer == layer
        assert report.difference.path == (0, "value")
        assert (report.difference.research, report.difference.batch) == (1, 2)
    assert compare_traces(baseline, baseline).difference is None
    with pytest.raises(ValueError, match="missing"):
        compare_traces({}, baseline)


def test_actual_batch_and_independent_observation(plugin, tmp_path, monkeypatch):
    isolated(tmp_path, monkeypatch)
    cutoff = stamp(START)
    rows = [
        DailyClose(symbol, day, stamp(day), LEVELS[symbol][i])
        for symbol in SYMBOLS
        for i, day in enumerate(SESSIONS)
    ]
    observations = observe(
        rows,
        START,
        cutoff,
        cutoff + timedelta(hours=1),
        {s: (s, None) for s in SYMBOLS},
        [FactorRequest("trend", Momentum(2))],
        sessions=SESSIONS,
    )
    independent = {o.asset: o.value for o in observations}
    window = SESSIONS[1:4]
    independent_input = sorted(
        (s, d.isoformat(), LEVELS[s][SESSIONS.index(d)]) for s in SYMBOLS for d in window
    )
    signal = ReturnScore(unit="ratio").generate(independent, as_of=cutoff, source="trend")
    snapshot = TopK("trend", k=1, threshold=0.0, rebalance_interval=1).publish(
        signal, universe=TRADED, strategy_id="decision", granularity="asset"
    )
    independent_intents = [(i.asset, i.rank, i.direction, i.strength) for i in snapshot.intents]
    research_trace = {
        "inputs": [independent_input],
        "selection": [list(TRADED)],
        "clock": [cutoff],
        "values_state": [independent],
        "signal": [{"source": signal.source, "unit": signal.unit, "values": dict(signal.values)}],
        "intent": [independent_intents],
    }

    def adapt(captured):
        item = next(item for item in captured if item["trace"]["boundary"] == START)
        record = item["trace"]
        batch_input = sorted(
            (str(r["symbol"]), str(r["day"])[:10], r["adj_close"])
            for r in item["inputs"]
            if str(r["day"])[:10] in {d.isoformat() for d in window}
        )
        return {
            "inputs": [batch_input],
            "selection": [list(item["selection"])],
            "clock": [record["as_of"]],
            "values_state": [record["factors"]["trend"]["values"]],
            "signal": [record["signal"]],
            "intent": [record["snapshots"]["decision"]],
        }

    config = validate_batch_config(document())
    result = run_batch_parity(
        config,
        base_dir=tmp_path,
        research_trace=research_trace,
        adapt_batch=adapt,
        runtime=runtime_context(config),
    )
    assert result.report.difference is None and result.report.checked_layers == LAYERS
    altered = deepcopy(research_trace)
    altered["values_state"][0][SYMBOLS[0]] += 1
    report = compare_traces(altered, adapt(result.captured))
    assert report.difference.layer == "values_state"
    assert report.difference.path == (0, SYMBOLS[0])
    evidence = result.batch_evidence["decision"]
    assert any(row["weight"] > 0 for row in evidence["decisions"])
    assert evidence["fill_count"] > 0


def test_futures_batch_reports_wrong_physical_contract(tmp_path, monkeypatch):
    from test_batch_universe_wiring import (
        _activate_selector_fixture,
        _selector_config,
        _selector_data_with_null_on,
    )
    from test_batch_weights import env_builder

    from joseph_mini.batch_config import load_config

    _activate_selector_fixture(monkeypatch)
    path = _selector_config(env_builder(tmp_path, monkeypatch), _selector_data_with_null_on(None))
    config = load_config(path, start="2025-01-02", end="2025-01-03")
    research = {"selection": [{"CFFEX.IF%1": "CFFEX.IF2503"}]}

    def adapt(captured):
        selected = next(
            x
            for x in captured
            if x.get("kind") == "futures_selection" and x.get("day") == "2025-01-02"
        )
        return {"selection": [selected["selection"]]}

    result = run_batch_parity(
        config,
        base_dir=tmp_path / "work",
        output=tmp_path / "out",
        research_trace=research,
        adapt_batch=adapt,
        layers=("selection",),
    )
    assert result.report.difference.layer == "selection"
    assert result.report.difference.path == (0, "CFFEX.IF%1")
    assert result.report.difference.batch == "CFFEX.IF2502"


def test_missing_composed_review_is_captured(roles):
    from test_composed_decision import SESSIONS as DAYS
    from test_composed_decision import SYMBOLS as ASSETS
    from test_composed_decision import host, stamp, view

    from joseph_mini.decision_host import PARITY_CAPTURE

    built = host(roles)
    built.bind_daily_eligibility({symbol: DAYS[3] for symbol in ASSETS}, frozenset())
    captured = []
    token = PARITY_CAPTURE.set(captured)
    try:
        assert built.decide(stamp(3), view(3, first=3)) is None
    finally:
        PARITY_CAPTURE.reset(token)
    missing = captured[0]["trace"]["factors"]["trend"]["missing"]
    report = compare_traces(
        {"values_state": [{}]}, {"values_state": [missing]}, layers=("values_state",)
    )
    assert report.difference.layer == "values_state"
    assert report.difference.path == (0, min(ASSETS))
    assert report.difference.batch == "insufficient visible window"
