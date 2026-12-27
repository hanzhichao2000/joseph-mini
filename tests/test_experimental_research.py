from datetime import UTC, date, datetime

import pytest

from joseph_mini.experimental.research import DailyClose, FactorRequest, observe


def dt(day, hour=15):
    return datetime(2025, 1, day, hour, tzinfo=UTC)


def test_dynamic_subset_warmup_shared_dependencies_and_pit(monkeypatch):
    from joseph_alpha.components import Momentum

    calls = []
    original = Momentum.compute

    def counted(self, values):
        calls.append(tuple(values))
        return original(self, values)

    monkeypatch.setattr(Momentum, "compute", counted)
    rows = [DailyClose("a", date(2025, 1, d), dt(d), float(d)) for d in (1, 2, 3)]
    rows += [DailyClose("b", date(2025, 1, d), dt(d), float(d * 2)) for d in (1, 2, 3)]
    rows += [DailyClose("a", date(2025, 1, 4), dt(4), 999.0)]
    requests = [
        FactorRequest("one", "momentum", lookback=1),
        FactorRequest("two", "momentum", lookback=1),
    ]
    result = observe(
        rows,
        date(2025, 1, 3),
        dt(3),
        dt(3, 16),
        {"A": ("a", None), "B": ("b", None)},
        requests,
        requested={"A"},
        sessions=[date(2025, 1, d) for d in (1, 2, 3)],
    )
    assert {x.asset for x in result} == {"A"}
    assert [x.value for x in result] == pytest.approx([0.5, 0.5])
    # Full candidate universe is calculated, each dependency once.
    assert len(calls) == 2
    full = observe(
        rows,
        date(2025, 1, 3),
        dt(3),
        dt(3, 16),
        {"A": ("a", None), "B": ("b", None)},
        requests,
        sessions=[date(2025, 1, d) for d in (1, 2, 3)],
    )
    assert result == [x for x in full if x.asset == "A"]
    warm = observe(
        rows,
        date(2025, 1, 1),
        dt(1),
        dt(1, 16),
        {"A": ("a", None)},
        requests,
        sessions=[date(2025, 1, 1)],
    )
    assert all(x.value is None and x.reason == "warmup" for x in warm)


def test_carry_forecast_and_visibility(tmp_path):
    path = tmp_path / "forecast.csv"
    path.write_text(
        "date,available_at,symbol,score,horizon,model_id,fold\n"
        "2025-01-03,2025-01-03T14:00:00+00:00,A,0.7,1,m,f\n"
    )
    rows = [
        DailyClose("near", date(2025, 1, 3), dt(3), 110),
        DailyClose("far", date(2025, 1, 3), dt(3), 100),
    ]
    requests = [
        FactorRequest("carry", "carry"),
        FactorRequest("forecast", "forecast", path=path, model_id="m", horizon=1),
    ]
    result = observe(rows, date(2025, 1, 3), dt(3), dt(3, 16), {"A": ("near", "far")}, requests)
    assert [x.value for x in result] == pytest.approx([0.1, 0.7])
    early = observe(rows, date(2025, 1, 3), dt(3, 13), dt(3, 16), {"A": ("near", "far")}, requests)
    assert all(x.value is None for x in early)
    assert early[0].reason == "missing_close"
    assert early[1].reason == "forecast_unavailable"


def test_instances_scope_calendar_gaps_and_isolation():
    from joseph_alpha.components import Carry, Momentum

    class Custom:
        lookback = 1

        calls = 0

        def compute(self, closes):
            type(self).calls += 1
            return closes[-1] - closes[0]

    custom = Custom()
    rows = [DailyClose("a", date(2025, 1, d), dt(d), float(d)) for d in (1, 3)]
    rows += [DailyClose("b", date(2025, 1, d), dt(d), float(d)) for d in (1, 2, 3)]
    candidates = {"A": ("a", None), "B": ("b", None)}
    requests = [
        FactorRequest("momentum", Momentum(1)),
        FactorRequest("custom", custom, assets=frozenset({"B"})),
        FactorRequest("unused", Carry(), assets=frozenset()),
    ]
    sessions = [date(2025, 1, d) for d in (1, 2, 3)]
    result = observe(rows, sessions[-1], dt(3), dt(3, 16), candidates, requests, sessions=sessions)
    assert [(x.asset, x.factor_id, x.reason) for x in result] == [
        ("A", "momentum", "missing_close"),
        ("B", "momentum", None),
        ("B", "custom", None),
    ]
    assert Custom.calls == 1
    result2 = observe(rows, sessions[-1], dt(3), dt(3, 16), candidates, requests, sessions=sessions)
    assert result2 == result
    assert Custom.calls == 2


def test_direct_forecast_instance(tmp_path):
    from joseph_alpha.components import ExternalForecast

    path = tmp_path / "forecast.csv"
    path.write_text(
        "date,available_at,symbol,score,horizon,model_id,fold\n"
        "2025-01-03,2025-01-03T14:00:00+00:00,A,0.7,1,m,f\n"
    )
    forecast = ExternalForecast(path, model_id="m", horizon=1)
    result = observe(
        [],
        date(2025, 1, 3),
        dt(3),
        dt(3, 16),
        {"A": ("near", None)},
        [FactorRequest("f", forecast)],
    )
    assert result[0].value == pytest.approx(0.7)


def test_window_requires_calendar_and_isolated_history():
    from joseph_alpha.components import Momentum

    req = [FactorRequest("m", Momentum(1))]
    candidates = {"A": ("a", None)}
    sessions = [date(2025, 1, 2), date(2025, 1, 3)]
    rows = [DailyClose("a", sessions[0], dt(2), 1), DailyClose("a", sessions[1], dt(3), 2)]
    with pytest.raises(ValueError, match="sessions"):
        observe(rows, sessions[-1], dt(3), dt(3, 16), candidates, req)
    first = observe(rows, sessions[-1], dt(3), dt(3, 16), candidates, req, sessions=sessions)
    rows[-1] = DailyClose("a", sessions[-1], dt(3), 3)
    second = observe(rows, sessions[-1], dt(3), dt(3, 16), candidates, req, sessions=sessions)
    assert first[0].value == 1
    assert second[0].value == 2


def test_incremental_momentum_gap_and_visibility():
    from joseph_alpha.components import Momentum

    sessions = [date(2025, 1, d) for d in range(1, 7)]
    rows = [DailyClose("a", day, dt(day.day), float(day.day)) for day in sessions if day.day != 3]
    # An unavailable observation cannot fill the missing session at the decision cutoff.
    rows.append(DailyClose("a", sessions[2], dt(3, 16), 3))
    rows.append(DailyClose("a", date(2025, 1, 7), dt(7), 999))
    stream = Momentum(1).stream()
    for day in sessions:
        visible = [row for row in rows if row.day <= day and row.available_at <= dt(row.day.day)]
        current = next((row.close for row in visible if row.day == day), None)
        incremental = stream.update(dt(day.day), current)
        recomputed = observe(
            visible,
            day,
            dt(day.day),
            dt(day.day, 17),
            {"A": ("a", None)},
            [FactorRequest("m", Momentum(1))],
            sessions=sessions,
        )[0]
        assert recomputed.value == incremental.value
    late = observe(
        rows,
        sessions[2],
        dt(3),
        dt(3, 17),
        {"A": ("a", None)},
        [FactorRequest("m", Momentum(1))],
        sessions=sessions,
    )[0]
    assert late.value is None and late.reason == "missing_close"
    # A later correction is not visible for an earlier cutoff.
    changed = [
        DailyClose("a", r.day, r.available_at, 777 if r.day.day == 7 else r.close) for r in rows
    ]
    kwargs = {
        "day": sessions[1],
        "cutoff": dt(2),
        "entry_at": dt(2, 17),
        "candidates": {"A": ("a", None)},
        "requests": [FactorRequest("m", Momentum(1))],
        "sessions": sessions,
    }
    assert observe(rows, **kwargs) == observe(changed, **kwargs)


def test_mutable_custom_is_isolated_and_nonfinite_rejected():
    class Stateful:
        lookback = 1
        calls = 0

        def __init__(self):
            self.count = 0

        def compute(self, closes):
            type(self).calls += 1
            self.count += 1
            return self.count

    sessions = [date(2025, 1, d) for d in (1, 2)]
    rows = [DailyClose(x, day, dt(day.day), 1.0) for x in ("a", "b") for day in sessions]
    obj = Stateful()
    args = (
        rows,
        sessions[-1],
        dt(2),
        dt(2, 16),
        {"A": ("a", None), "B": ("b", None)},
        [FactorRequest("f", obj)],
    )
    assert [x.value for x in observe(*args, sessions=sessions)] == [1, 1]
    assert [x.value for x in observe(*args, sessions=sessions)] == [1, 1]
    assert obj.count == 0 and Stateful.calls == 4

    class Bad:
        lookback = 1

        def compute(self, closes):
            return float("nan")

    with pytest.raises(ValueError, match="non-finite"):
        observe(
            rows,
            sessions[-1],
            dt(2),
            dt(2, 16),
            {"A": ("a", None)},
            [FactorRequest("bad", Bad())],
            sessions=sessions,
        )


def test_direct_carry_and_equivalent_momentum_reuse(monkeypatch):
    from joseph_alpha.components import Carry, Momentum

    calls = []
    original = Momentum.compute

    def tracked(self, closes):
        calls.append(tuple(closes))
        return original(self, closes)

    monkeypatch.setattr(Momentum, "compute", tracked)
    sessions = [date(2025, 1, d) for d in (1, 2)]
    rows = [
        DailyClose("a", sessions[0], dt(1), 100),
        DailyClose("a", sessions[1], dt(2), 110),
        DailyClose("b", sessions[1], dt(2), 100),
    ]
    result = observe(
        rows,
        sessions[-1],
        dt(2),
        dt(2, 16),
        {"A": ("a", "b")},
        [
            FactorRequest("m1", Momentum(1)),
            FactorRequest("m2", Momentum(1)),
            FactorRequest("c", Carry()),
        ],
        sessions=sessions,
    )
    assert len(calls) == 1
    assert [x.value for x in result] == pytest.approx([0.1, 0.1, 0.1])


def test_assumed_forecast_is_diagnostic(tmp_path):
    from joseph_alpha.components import ExternalForecast

    path = tmp_path / "forecast.csv"
    path.write_text(
        "date,available_at,symbol,score,horizon,model_id,fold\n2025-01-03,,A,0.7,1,m,f\n"
    )
    forecast = ExternalForecast(path, model_id="m", horizon=1, assume_available_at="14:00 UTC")
    result = observe(
        [], date(2025, 1, 3), dt(3), dt(3, 16), {"A": ("a", None)}, [FactorRequest("f", forecast)]
    )[0]
    assert result.value == pytest.approx(0.7)
    assert result.diagnostic_only is True
    assert result.availability_assumption == "14:00 UTC"
