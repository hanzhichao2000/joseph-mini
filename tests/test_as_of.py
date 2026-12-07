from datetime import date, datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from joseph_mini.as_of import AsOfView

FRIDAY = date(2026, 1, 9)
MONDAY = date(2026, 1, 12)
TUESDAY = date(2026, 1, 13)
WEDNESDAY = date(2026, 1, 14)
CALENDAR = (FRIDAY, MONDAY, TUESDAY, WEDNESDAY)
MORNING = "2026-01-12T09:55:00+08:00"
AFTERNOON = "2026-01-12T15:00:00+08:00"


def _weight_declaration(**overrides):
    from joseph_mini.as_of import _WeightDecisionDeclaration

    def decide(as_of, data):
        pytest.fail("declaration validation must not call decide")

    fields = {"clock": "signal", "lookback_sessions": 0, "decide": decide} | overrides
    return _WeightDecisionDeclaration.from_strategy(SimpleNamespace(**fields))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("clock", None),
        ("clock", ""),
        ("clock", " \t"),
        ("clock", 1),
        ("lookback_sessions", None),
        ("lookback_sessions", -1),
        ("lookback_sessions", True),
        ("lookback_sessions", 1.0),
        ("decide", None),
        ("decide", "decide"),
    ],
)
def test_weight_decision_declaration_rejects_invalid_fields(field, value):
    error = TypeError if field == "decide" else ValueError
    with pytest.raises(error, match=rf"\b{field}\b"):
        _weight_declaration(**{field: value})


@pytest.mark.parametrize("field", ["clock", "lookback_sessions", "decide"])
def test_weight_decision_declaration_names_missing_fields(field):
    from joseph_mini.as_of import _WeightDecisionDeclaration

    strategy = SimpleNamespace(clock="signal", lookback_sessions=0, decide=lambda *_: ())
    delattr(strategy, field)
    error = TypeError if field == "decide" else ValueError
    with pytest.raises(error, match=rf"\b{field}\b"):
        _WeightDecisionDeclaration.from_strategy(strategy)


@pytest.mark.parametrize("lookback", [0, 2])
def test_weight_decision_declaration_does_not_require_prepare(lookback):
    declaration = _weight_declaration(lookback_sessions=lookback)

    assert declaration.clock == "signal"
    assert declaration.lookback_sessions == lookback
    declaration.require_clock_demand({"signal", "observations"})


def test_weight_clock_requires_a_strategy_demand_not_just_a_framework_demand():
    declaration = _weight_declaration(clock="contract-bars-5m")

    with pytest.raises(ValueError, match="clock.*contract-bars-5m.*strategy.*demand"):
        declaration.require_clock_demand({"signal"})
    declaration.require_clock_demand({"signal", "contract-bars-5m"})


def _row(label, timestamp=MORNING, *, day=MONDAY, **fields):
    return {"label": label, "day": day.isoformat(), "timestamp": timestamp, **fields}


def _view(events, *, day=MONDAY, as_of=MORNING, lookback_sessions=0, dated=()):
    return AsOfView(
        events,
        capabilities={"signal", "empty"},
        dated_capabilities=frozenset(dated),
        as_of=datetime.fromisoformat(as_of),
        day=day,
        calendar=CALENDAR,
        lookback_sessions=lookback_sessions,
    )


def test_both_event_time_and_publication_time_bound_visibility():
    events = {
        "signal": [
            _row("published late", "2026-01-12T09:50:00+08:00", known_at="2026-01-12T10:02+08:00"),
            _row("at cutoff", known_at="2026-01-12T01:55Z"),
            _row("future event", "2026-01-12T02:00Z", known_at="2026-01-12T01:50Z"),
        ]
    }
    assert [row["label"] for row in _view(events).rows("signal")] == ["at cutoff"]
    assert [row["label"] for row in _view(events, as_of=AFTERNOON).rows("signal")] == [
        "published late",
        "at cutoff",
        "future event",
    ]


@pytest.mark.parametrize("lookback, expected", [(0, ["night"]), (1, ["previous", "night"])])
def test_session_window_uses_trading_day_not_timestamp_date(lookback, expected):
    events = {
        "signal": [
            _row("outside window", "2026-01-08T15:00+08:00", day=date(2026, 1, 8)),
            _row("previous", "2026-01-09T15:00+08:00", day=FRIDAY),
            _row("night", "2026-01-09T21:00+08:00"),
            _row("future trading day", "2026-01-12T09:00+08:00", day=TUESDAY),
        ]
    }
    view = _view(events, lookback_sessions=lookback)
    assert [row["label"] for row in view.rows("signal")] == expected


def test_rows_after_filters_by_timestamp():
    events = {
        "signal": [
            _row("newer", "2026-01-12T10:00+08:00"),
            _row("equal one"),
            _row("late older", "2026-01-12T09:50+08:00", known_at="2026-01-12T10:00+08:00"),
            _row("equal two"),
            _row("newest", "2026-01-12T10:05+08:00"),
        ]
    }
    after = datetime.fromisoformat(MORNING)
    assert _view(events).rows_after("signal", after) == ()
    view = _view(events, as_of=AFTERNOON)
    assert [row["label"] for row in view.rows_after("signal", after)] == ["newer", "newest"]
    with pytest.raises(ValueError, match="framework"):
        view.rows_after("framework", after)


@pytest.mark.parametrize("parsed", [False, True])
def test_rows_after_does_not_parse_row_timestamps(monkeypatch, parsed):
    import joseph_mini.as_of as module

    events = {"signal": [_row("later", "2026-01-12T10:00+08:00"), _row("equal")]}
    if parsed:
        record_rows = tuple(
            module._ParsedRow(
                MONDAY,
                module._instant(row["timestamp"]),
                None,
                (),
                module._instant(row["timestamp"]),
                index,
                row,
            )
            for index, row in enumerate(events["signal"])
        )
        view = AsOfView._from_parsed(
            {"signal": record_rows},
            dated_capabilities=set(),
            as_of=datetime.fromisoformat(AFTERNOON),
        )
    else:
        view = _view(events, as_of=AFTERNOON)
    original = module._instant
    values = []

    def count(value):
        values.append(value)
        return original(value)

    monkeypatch.setattr(module, "_instant", count)
    after = datetime.fromisoformat(MORNING)
    assert [row["label"] for row in view.rows_after("signal", after)] == ["later"]
    assert values == [after]


def test_view_is_independent_of_host_window_and_deeply_read_only():
    nested = {"bands": [{"value": 4.0}]}
    events = {"signal": [_row("nested", extra=nested)]}
    view = _view(events)
    row = view.rows("signal")[0]
    with pytest.raises(TypeError):
        row["label"] = "changed"
    with pytest.raises(TypeError):
        row["extra"]["bands"][0]["value"] = 10.0
    nested["bands"][0]["value"] = 20.0
    events["signal"].clear()
    later = _view(events, day=TUESDAY, as_of="2026-01-13T15:00+08:00")
    assert later.rows("signal") == ()
    assert row["extra"]["bands"][0]["value"] == 4.0
    assert view.rows("signal") == (row,)


def test_only_strategy_capabilities_are_read_even_when_framework_has_other_rows():
    class Events(dict):
        def get(self, key, default=None):
            assert key != "framework", "an undeclared capability was read"
            return super().get(key, default)

        def __getitem__(self, key):
            assert key != "framework", "an undeclared capability was read"
            return super().__getitem__(key)

    view = _view(Events(framework=[_row("framework")]))
    assert view.rows("empty") == ()
    with pytest.raises(ValueError, match="framework"):
        view.rows("framework")


@pytest.mark.parametrize("value", [None, "bad", "2026-01-12T09:50", 0])
def test_unusable_publication_time_does_not_reveal_a_row(value):
    assert _view({"signal": [_row("hidden", known_at=value)]}).rows("signal") == ()


def test_missing_publication_time_only_allowed_when_capability_does_not_require_it():
    events = {"signal": [_row("missing")]}
    assert _view(events).rows("signal")
    assert _view(events, dated={"signal"}).rows("signal") == ()


@pytest.mark.parametrize("value", [None, "bad", "2026-01-12T09:50"])
def test_unusable_event_time_does_not_reveal_a_row(value):
    events = {"signal": [_row("hidden", value, known_at=MORNING), {"day": MONDAY.isoformat()}]}
    assert _view(events).rows("signal") == ()


def test_field_availability_can_hide_values_and_their_publication_metadata():
    row = _row(
        "field clocks",
        known_at=MORNING,
        price=101.0,
        settlement=102.0,
        turnover=1000,
        open_interest=800,
        availability={
            "price": MORNING,
            "settlement": "2026-01-12T10:02+08:00",
            "turnover": None,
        },
    )
    events = {"signal": [row]}
    morning = _view(events, dated={"signal"}).rows("signal")[0]
    assert morning["price"] == 101.0
    assert morning["open_interest"] == 800
    assert morning.get("settlement") is None
    assert morning.get("turnover") is None
    assert morning["availability"] == {"price": MORNING}
    later = _view(events, as_of=AFTERNOON, dated={"signal"}).rows("signal")[0]
    assert later["settlement"] == 102.0
    assert later.get("turnover") is None


def test_early_field_availability_does_not_bypass_late_row_publication():
    row = _row(
        "late row",
        known_at="2026-01-12T10:02+08:00",
        price=101.0,
        availability={"price": MORNING},
    )
    assert _view({"signal": [row]}, dated={"signal"}).rows("signal") == ()


def test_field_metadata_without_a_valid_row_clock_does_not_reveal_a_row():
    row = _row("missing row clock", price=101.0, availability={"price": MORNING})
    assert _view({"signal": [row]}).rows("signal") == ()


def test_invalid_field_availability_envelope_does_not_reveal_values():
    row = _row("bad metadata", known_at=MORNING, price=101.0, availability="invalid")
    assert _view({"signal": [row]}).rows("signal") == ()


def test_requires_aware_cutoff():
    with pytest.raises(ValueError, match="as_of.*timezone"):
        _view({}, as_of="2026-01-12T09:55")


def test_compares_repeated_local_times_by_instant():
    zone = ZoneInfo("America/New_York")
    day = date(2026, 11, 1)
    first = datetime(2026, 11, 1, 1, 30, tzinfo=zone)
    second = first.replace(fold=1)
    view = AsOfView(
        {"signal": [_row("second", second, day=day), _row("first", first, day=day)]},
        capabilities={"signal"},
        dated_capabilities=frozenset(),
        as_of=first,
        day=day,
        calendar=(day,),
        lookback_sessions=0,
    )
    assert [row["label"] for row in view.rows("signal")] == ["first"]


def test_rejects_rows_without_explicit_trading_day():
    with pytest.raises(ValueError, match="signal.*trading day"):
        _view({"signal": [{"timestamp": MORNING}]})


def test_cannot_rebind_a_snapshots_cutoff():
    view = _view({})
    assert view.as_of == datetime.fromisoformat(MORNING)
    with pytest.raises(AttributeError):
        view.as_of = datetime.fromisoformat(AFTERNOON)
