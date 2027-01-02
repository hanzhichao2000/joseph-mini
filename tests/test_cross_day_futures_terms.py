from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pytest
from test_batch_futures_v2 import CAT, TERMS, sample_row, stamped

from joseph_mini.batch_futures_v2 import _daily_opening_cutoffs
from joseph_mini.batch_providers import BatchError
from joseph_mini.futures_terms import FuturesTerms
from joseph_mini.trading.day_context import MiniDayContext

DAY = date(2025, 1, 2)
NEXT = date(2025, 1, 3)
SYMBOL = "CFFEX.IF2502"
DECISION = datetime(2025, 1, 2, 10, tzinfo=UTC)
OPEN = datetime(2025, 1, 3, 1, 30, tzinfo=UTC)


def _book(next_known=DECISION):
    catalogs, terms = [], []
    for day, known, fixed in ((DAY, DECISION - timedelta(hours=2), 1), (NEXT, next_known, 8)):
        catalog, _ = sample_row(CAT, day)
        term, _ = sample_row(TERMS, day)
        catalogs.append(stamped(catalog, day, SYMBOL, "CFFEX.IF", known))
        terms.append(stamped(term | {"fixed_per_lot": fixed}, day, SYMBOL, None, known))
    return FuturesTerms(catalogs, terms, "speculative", opening_cutoffs={(NEXT, SYMBOL): OPEN})


def test_selector_opening_binding_cannot_relax_a_cutoff():
    book = _book(OPEN + timedelta(minutes=1))
    book.bind_opening_cutoffs({(NEXT, SYMBOL): OPEN})
    with pytest.raises(ValueError, match="conflicting opening"):
        book.bind_opening_cutoffs({(NEXT, SYMBOL): OPEN + timedelta(hours=1)})
    with pytest.raises(ValueError):
        book.cost(SYMBOL, NEXT, OPEN + timedelta(hours=1))


def _context(book):
    context = object.__new__(MiniDayContext)
    context.trading_date = DAY
    context.admission_day = None
    context.checked_costs = None
    context.cost_inputs = book
    context.multipliers = {SYMBOL: book.cost(SYMBOL, DAY, DECISION).multiplier}
    return context


def test_decision_uses_next_session_fee_and_fill_uses_actual_session():
    book = _book()
    context = _context(book)
    assert context.cost(SYMBOL, DECISION).fixed_per_lot == 1
    context.admission_day = NEXT
    decision_cost = context.cost(SYMBOL, DECISION)
    assert decision_cost.fixed_per_lot == 8
    assert decision_cost.trading_date == NEXT
    assert book.cost(SYMBOL, NEXT, OPEN).fixed_per_lot == 8


def test_future_terms_must_be_visible_at_decision_and_at_open():
    late_decision = _book(DECISION + timedelta(minutes=1))
    context = _context(late_decision)
    context.admission_day = NEXT
    with pytest.raises(ValueError):
        context.cost(SYMBOL, DECISION)
    assert late_decision.cost(SYMBOL, NEXT, OPEN).fixed_per_lot == 8
    late_open = _book(OPEN + timedelta(minutes=1))
    with pytest.raises(ValueError):
        late_open.cost(SYMBOL, NEXT, OPEN + timedelta(hours=1))


def test_daily_opening_cutoff_uses_each_independent_point(tmp_path, monkeypatch):
    from joseph_mini import batch

    other = "CFFEX.IC2502"
    cells = {SYMBOL: OPEN, other: OPEN - timedelta(hours=1)}

    class State:
        def admit_cached(self, *args, **kwargs):
            return "fixture", object()

    def events(*args):
        for symbol, at in cells.items():
            yield (
                at,
                {
                    "day": NEXT.isoformat(),
                    "symbol": symbol,
                    "subject": symbol,
                    "timestamp": at.isoformat(),
                    "session_open": at.isoformat(),
                    "known_at": at.isoformat(),
                },
            )

    monkeypatch.setattr(batch, "_merged_events", events)
    physical = {NEXT: set(cells)}
    assert _daily_opening_cutoffs(SimpleNamespace(), State(), tmp_path, None, physical) == {
        (NEXT, symbol): at for symbol, at in cells.items()
    }
    cells.pop(other)
    with pytest.raises(BatchError, match="missing independent opening"):
        _daily_opening_cutoffs(SimpleNamespace(), State(), tmp_path, None, physical)


def test_decision_rejects_next_session_multiplier_change():
    book = _book()
    context = _context(book)
    context.multipliers[SYMBOL] += 1
    context.admission_day = NEXT
    with pytest.raises(ValueError, match="multiplier conflict"):
        context.cost(SYMBOL, DECISION)


def test_daily_opening_cutoff_rejects_late_publication(tmp_path, monkeypatch):
    from joseph_mini import batch

    class State:
        def admit_cached(self, *args, **kwargs):
            return "fixture", object()

    def events(*args):
        yield (
            OPEN,
            {
                "day": NEXT.isoformat(),
                "symbol": SYMBOL,
                "subject": SYMBOL,
                "timestamp": OPEN.isoformat(),
                "session_open": OPEN.isoformat(),
                "known_at": (OPEN + timedelta(seconds=1)).isoformat(),
            },
        )

    monkeypatch.setattr(batch, "_merged_events", events)
    with pytest.raises(BatchError, match="invalid independent opening clock"):
        _daily_opening_cutoffs(SimpleNamespace(), State(), tmp_path, None, {NEXT: {SYMBOL}})


def test_checked_session_never_falls_back_or_prices_a_future_admission():
    book = _book()
    context = _context(book)
    frozen = book.cost(SYMBOL, DAY, DECISION)
    context.cost_inputs = SimpleNamespace(cost=lambda *_: pytest.fail("dynamic fee lookup"))
    context.checked_costs = {SYMBOL: frozen}
    assert context.cost(SYMBOL, DECISION) is frozen
    other = "CFFEX.IF2503"
    with pytest.raises(ValueError, match="missing or mismatched"):
        context.cost(other, DECISION)
    context.checked_costs[other] = frozen
    with pytest.raises(ValueError, match="missing or mismatched"):
        context.cost(other, DECISION)
    context.checked_costs[SYMBOL] = book.cost(SYMBOL, NEXT, OPEN)
    with pytest.raises(ValueError, match="missing or mismatched"):
        context.cost(SYMBOL, DECISION)
    context.admission_day = NEXT
    with pytest.raises(ValueError, match="frozen session"):
        context.cost(SYMBOL, DECISION)


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("multi_leg", [False, True])
def test_daily_opening_cutoff_accepts_iso_and_typed(tmp_path, monkeypatch, typed, multi_leg):
    from joseph_mini import batch

    class State:
        def admit_cached(self, *args, **kwargs):
            return "fixture", object()

    opens = {SYMBOL: OPEN}
    if multi_leg:
        opens["CFFEX.IC2502"] = OPEN - timedelta(hours=1)

    def events(*args):
        for symbol, stamp in opens.items():
            value = stamp if typed else stamp.isoformat()
            yield (
                stamp,
                {
                    "day": NEXT if typed else NEXT.isoformat(),
                    "symbol": symbol,
                    "subject": symbol,
                    "timestamp": value,
                    "known_at": value,
                    "session_open": value,
                },
            )

    monkeypatch.setattr(batch, "_merged_events", events)
    assert _daily_opening_cutoffs(
        SimpleNamespace(), State(), tmp_path, None, {NEXT: set(opens)}
    ) == {(NEXT, symbol): stamp for symbol, stamp in opens.items()}


@pytest.mark.parametrize(
    "bad",
    [
        "naive",
        "non_utc",
        "late",
        "session",
        "emitted",
        "subject",
        "unrequested",
        "field",
        "duplicate",
        "missing",
    ],
)
def test_daily_opening_cutoff_rejects_invalid_typed_points(tmp_path, monkeypatch, bad):
    from datetime import timezone

    from joseph_mini import batch

    class State:
        def admit_cached(self, *args, **kwargs):
            return "fixture", object()

    row = {
        "day": NEXT,
        "symbol": SYMBOL,
        "subject": SYMBOL,
        "timestamp": OPEN,
        "known_at": OPEN,
        "session_open": OPEN,
    }
    emitted = OPEN
    if bad == "naive":
        row["timestamp"] = OPEN.replace(tzinfo=None)
    elif bad == "non_utc":
        row["timestamp"] = OPEN.astimezone(timezone(timedelta(hours=8)))
    elif bad == "late":
        row["known_at"] = OPEN + timedelta(seconds=1)
    elif bad == "session":
        row["session_open"] = OPEN - timedelta(seconds=1)
    elif bad == "emitted":
        emitted -= timedelta(seconds=1)
    elif bad == "subject":
        row["subject"] = "CFFEX.IC2502"
    elif bad == "unrequested":
        row["symbol"] = row["subject"] = "CFFEX.IC2502"
    elif bad == "field":
        del row["known_at"]
    points = [] if bad == "missing" else [(emitted, row)]
    if bad == "duplicate":
        points *= 2
    monkeypatch.setattr(batch, "_merged_events", lambda *args: (point for point in points))
    with pytest.raises(BatchError, match="independent opening clock"):
        _daily_opening_cutoffs(SimpleNamespace(), State(), tmp_path, None, {NEXT: {SYMBOL}})
