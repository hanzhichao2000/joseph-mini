from datetime import date, datetime

import pytest

from joseph_mini.as_of import AsOfView, _instant, _ParsedRow
from joseph_mini.batch import _decision_view
from joseph_mini.futures_inputs import FuturesInputs
from joseph_mini.weight_types import WeightStrategyError

DAY = date(2025, 1, 2)
EARLY = datetime.fromisoformat("2025-01-02T09:00:00+00:00")
LATE = datetime.fromisoformat("2025-01-02T15:00:00+00:00")


def view(row, cutoff, parsed):
    if parsed:
        record = _ParsedRow(
            DAY,
            EARLY,
            EARLY,
            tuple((k, _instant(v)) for k, v in (row["availability"] or {}).items()),
            EARLY,
            0,
            row,
        )
        return AsOfView._from_parsed({"signal": [record]}, dated_capabilities=set(), as_of=cutoff)
    return AsOfView(
        {"signal": [row]},
        capabilities={"signal"},
        dated_capabilities=set(),
        as_of=cutoff,
        day=DAY,
        calendar=(DAY,),
        lookback_sessions=0,
    )


@pytest.mark.parametrize("parsed", [False, True])
def test_unknown_fields_cannot_influence_decisions(parsed):
    row = {
        "day": DAY,
        "timestamp": EARLY,
        "known_at": EARLY,
        "early": 1,
        "late": 2,
        "open_interest": 999,
        "null": 3,
        "availability": {"early": EARLY, "late": LATE, "null": None},
    }
    morning = _decision_view(view(row, EARLY, parsed)).rows("signal")[0]
    afternoon = _decision_view(view(row, LATE, parsed)).rows("signal")[0]
    assert morning["early"] == 1
    assert "late" not in morning
    assert afternoon["late"] == 2
    assert "open_interest" not in morning and "open_interest" not in afternoon
    assert "null" not in morning and "null" not in afternoon
    assert (1 if morning.get("open_interest", 0) > 100 else 0) == 0


@pytest.mark.parametrize("parsed", [False, True])
def test_null_availability_hides_values(parsed):
    row = {"day": DAY, "timestamp": EARLY, "known_at": EARLY, "value": 42, "availability": None}
    assert "value" not in _decision_view(view(row, EARLY, parsed)).rows("signal")[0]


@pytest.mark.parametrize(
    ("symbol", "product", "subject", "valid"),
    [
        ("CFFEX.IF2502", "IF", "IF", True),
        ("CFFEX.IF2502", "CFFEX.IF", "CFFEX.IF", True),
        ("CFFEX.IF2502", "IH", "IH", False),
        ("CFFEX.IF2502", "IF", "IH", False),
        ("CFFEX.IF2502", "CFFEX.IF", "CFFEX.IF2502", False),
        ("CFFEX.IF", "IF", "IF", False),
        ("INVALID.IF2502", "IF", "IF", False),
        ("CFFEX.IF2502", " ", " ", False),
    ],
)
def test_contract_day_identity_validation(symbol, product, subject, valid):
    row = {
        "day": DAY,
        "timestamp": EARLY,
        "known_at": EARLY,
        "symbol": symbol,
        "product": product,
        "subject": subject,
        "availability": {},
    }
    source = AsOfView(
        {"future-bar": [row]},
        capabilities={"future-bar"},
        dated_capabilities=set(),
        as_of=EARLY,
        day=DAY,
        calendar=(DAY,),
        lookback_sessions=0,
    )
    if valid:
        result = _decision_view(source).rows("future-bar")[0]
        assert (result["symbol"], result["product"]) == (symbol, product)
    else:
        with pytest.raises(ValueError, match="invalid future-bar identity"):
            _decision_view(source)


@pytest.mark.parametrize("availability", [None, {}, {"settle": None}])
def test_missing_settlement_clock_never_uses_close(availability):
    replay = object.__new__(FuturesInputs)
    row = {
        "symbol": "X",
        "known_at": EARLY,
        "timestamp": EARLY,
        "settle": 100,
        "close": 200,
        "availability": availability,
    }
    with pytest.raises(WeightStrategyError, match="settlement gap"):
        replay._settlement_prices([row], {"X"}, DAY, LATE)


@pytest.mark.parametrize("availability", [{}, {"open_interest": None}])
def test_missing_open_interest_clock_is_not_zero_or_known(availability):
    replay = object.__new__(FuturesInputs)
    row = {"known_at": EARLY, "timestamp": EARLY, "open_interest": 0, "availability": availability}
    assert replay._field_clock(row, "open_interest") is None


def test_absent_availability_retains_row_clock_fallback():
    replay = object.__new__(FuturesInputs)
    assert replay._field_clock({"known_at": EARLY}, "multiplier") == EARLY


def test_field_clocks_are_independent():
    replay = object.__new__(FuturesInputs)
    row = {"known_at": EARLY, "availability": {"multiplier": EARLY, "margin_rate": LATE}}
    assert replay._field_clock(row, "multiplier") == EARLY
    assert replay._field_clock(row, "margin_rate") == LATE


@pytest.mark.parametrize("parsed", [False, True])
@pytest.mark.parametrize("subject_clock", [None, LATE])
def test_inconsistent_original_contract_subject_rejected_before_visibility(parsed, subject_clock):
    from joseph_mini.batch import _ParsedWindow, _validate_decision_rows

    row = {
        "day": DAY,
        "timestamp": EARLY,
        "known_at": EARLY,
        "symbol": "CFFEX.IF2502",
        "product": "IF",
        "subject": "IH",
        "availability": {"subject": subject_clock},
    }
    with pytest.raises(ValueError, match="invalid future-bar identity"):
        if parsed:
            _ParsedWindow({"future-bar": [(EARLY, row)]}, (DAY,))
        else:
            _validate_decision_rows("future-bar", [row])


@pytest.mark.parametrize("subject_clock", [None, LATE])
def test_late_required_subject_fails_in_parsed_decision_window(subject_clock):
    from joseph_mini.batch import _ParsedWindow

    row = {
        "day": DAY,
        "timestamp": EARLY,
        "known_at": EARLY,
        "subject": "IF",
        "availability": {"subject": subject_clock},
    }
    window = _ParsedWindow({"signal": [(EARLY, row)]}, (DAY,))
    with pytest.raises(ValueError, match="subject"):
        window.view_at(EARLY, dated_capabilities=set())
