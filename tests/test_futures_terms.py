import sys
from datetime import UTC, date, datetime, time, timedelta
from importlib.util import find_spec

import pytest
from gateway_stub import gateway_engine
from test_trading_day_engine import SYMBOL, fee_day

from joseph_mini.futures_inputs import FuturesInputs
from joseph_mini.futures_plan import FuturesDayPlanner
from joseph_mini.futures_terms import FuturesTerms
from joseph_mini.weight_types import WeightStrategyError

D = date(2025, 1, 2)
E = date(2025, 1, 3)
STAMP = datetime(2025, 1, 2, 1, tzinfo=UTC)
NEW = "CFFEX.IF2506"

candidate = pytest.mark.skipif(
    find_spec("joseph_dal.futures_schema") is None, reason="requires DAL futures v2"
)


def rows(day=D, symbol=SYMBOL):
    keys = {"symbol": symbol, "day": day.isoformat(), "known_at": STAMP.isoformat()}
    return keys | {
        "product": "CFFEX.IF",
        "listing_date": "2024-12-01",
        "maturity_date": "2025-03-31",
        "multiplier": 10,
        "tick_size": 0.2,
    }, keys | {
        "effective_from": D,
        "effective_to": E,
        "rate": 0,
        "fixed_per_lot": 1,
        "close_rate": 0,
        "close_fixed_per_lot": 2,
        "close_today_rate": 0,
        "close_today_fixed_per_lot": 20,
        "margin_rate_long": 0.1,
        "margin_rate_short": 0.12,
        "hedge_margin_rate_long": 0.05,
        "hedge_margin_rate_short": 0.08,
    }


def test_unsupported_dal_fails_explicitly(monkeypatch):
    monkeypatch.setitem(sys.modules, "joseph_dal.futures_schema", None)
    with pytest.raises(ValueError, match="DAL"):
        FuturesTerms([], [], "speculative")


@candidate
@pytest.mark.parametrize("direction", [1, -1])
def test_gateway_mixed_inventory(direction):
    catalog, terms = zip(rows(), rows(E), strict=True)
    book = FuturesTerms(catalog, terms, "speculative")
    engine = gateway_engine(initial_capital=10000, multiplier=10, margin_rate=0.1, cost_inputs=book)
    assert fee_day(engine, 2, [direction]).capital == 9999
    result = fee_day(engine, 3, [2 * direction, 0])
    assert [fill.fee for fill in result.fills] == [1, 22]
    assert result.capital == 9976


@candidate
@pytest.mark.parametrize(
    ("account", "rates"), [("speculative", (0.1, 0.12)), ("hedging", (0.05, 0.08))]
)
def test_held_contract_and_session_multiplier(account, rates):
    cat, t = rows()
    old, ot = rows(E)
    new, nt = rows(E, NEW)
    book = FuturesTerms(
        [cat, old | {"multiplier": 12}, new | {"multiplier": 20}],
        [t, ot, nt | {"fixed_per_lot": 0}],
        account,
    )
    replay = FuturesDayPlanner(
        FuturesInputs(
            ("CFFEX.IF",), "Asia/Shanghai", "sample", margin_class=account, futures_terms=book
        ),
        None,
        None,
    )
    assert tuple(replay.inputs._margin_rates(D, SYMBOL, STAMP)) == rates
    assert replay.inputs._economic_field(D, SYMBOL, "multiplier", STAMP) == 10
    assert replay.inputs._economic_field(E, SYMBOL, "multiplier", STAMP) == 12
    assert book.cost(NEW, E, STAMP).multiplier == 20
    assert book.cost(NEW, E, STAMP).fixed_per_lot == 0
    assert book.cost(SYMBOL, E, STAMP).fixed_per_lot == 1
    with pytest.raises(WeightStrategyError, match="IF2503"):
        replay.inputs._economic_field(E + timedelta(days=1), SYMBOL, "multiplier", STAMP)


@candidate
@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("tick_size", 0),
        ("multiplier", None),
        ("hedge_margin_rate_short", None),
        ("close_today_rate", None),
        ("effective_from", E),
    ],
)
def test_prepare_and_execution_fail_closed(field, bad):
    cat, t = rows()
    (cat if field in cat else t)[field] = bad
    book = FuturesTerms([cat], [t], "hedging")
    for call in (lambda: book.validate(D, SYMBOL, STAMP), lambda: book.cost(SYMBOL, D, STAMP)):
        with pytest.raises(ValueError, match=field):
            call()


@candidate
def test_visibility_and_conflicting_revisions():
    cat, t = rows()
    revised = t | {
        "rate": 0.05,
        "availability": {"rate": (STAMP + timedelta(minutes=1)).isoformat()},
    }
    book = FuturesTerms([cat], [t, revised], "speculative")
    assert book.cost(SYMBOL, D, datetime(2025, 1, 2, 9)).rate == 0
    with pytest.raises(ValueError, match="got 2"):
        book.validate(D, SYMBOL, STAMP + timedelta(minutes=1))
    with pytest.raises(ValueError, match="rate"):
        FuturesTerms([cat], [revised], "speculative").cost(SYMBOL, D, STAMP)


@candidate
def test_roll_books_each_leg_with_its_own_terms():
    from test_trading_day_engine import bar

    old, ot = rows()
    new, nt = rows(D, NEW)
    book = FuturesTerms(
        [old, new | {"multiplier": 20}],
        [ot | {"close_today_rate": 0.001}, nt | {"fixed_per_lot": 0, "rate": 0.002}],
        "hedging",
    )
    engine = gateway_engine(
        initial_capital=10000, multiplier={SYMBOL: 10, NEW: 20}, margin_rate=0.1, cost_inputs=book
    )
    result = engine.replay_target_day(
        trading_date=D,
        opportunities=[
            (SYMBOL, 1, {SYMBOL}, {SYMBOL: bar(100)}),
            (
                NEW,
                1,
                {SYMBOL, NEW},
                {SYMBOL: bar(100, 11), NEW: bar(100, 11).model_copy(update={"symbol": NEW})},
            ),
        ],
        settlement_price={SYMBOL: 100, NEW: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.05, NEW: 0.05},
    )
    assert [(f.symbol, f.fee) for f in result.fills] == [(SYMBOL, 1), (SYMBOL, 21), (NEW, 4)]
    assert result.capital == 9974
    assert [position.symbol for position in result.positions] == [NEW]


@candidate
def test_record_keeps_latest_required_clock():
    cat, term = rows()
    latest = STAMP + timedelta(seconds=30)
    term["availability"] = {"close_rate": latest.isoformat()}
    book = FuturesTerms([cat], [term], "speculative")
    assert book.cost(SYMBOL, D, latest + timedelta(minutes=1)).known_at == latest


@pytest.mark.parametrize("timing", ["same_close", "next_open"])
def test_fill_margin_uses_fill_cutoff_before_later_revision(timing, monkeypatch):
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo

    from joseph_mini.weight_types import CONTRACT_BARS, CONTRACT_DAY, WeightDecision

    day = date(2025, 1, 2)
    zone = ZoneInfo("Asia/Shanghai")

    def stamp(hour, minute):
        return datetime.combine(day, time(hour, minute), tzinfo=zone).isoformat()

    class RevisionTerms:
        margin_class = "speculative"

        def validate(self, day, symbol, cutoff):
            visible = [
                row for row in self.rows if datetime.fromisoformat(row["known_at"]) <= cutoff
            ]
            if not visible:
                raise ValueError(f"no visible terms for {symbol}")
            return max(visible, key=lambda row: datetime.fromisoformat(row["known_at"]))

        rows = (
            {
                "margin_rate_long": 0.1,
                "margin_rate_short": 0.12,
                "multiplier": 10,
                "known_at": stamp(9, 0),
            },
            {
                "margin_rate_long": 0.3,
                "margin_rate_short": 0.32,
                "multiplier": 10,
                "known_at": stamp(11, 0),
            },
        )

    builder = SimpleNamespace(decision_timing=timing)
    replay = FuturesDayPlanner(
        FuturesInputs(("CFFEX.IF",), "Asia/Shanghai", "sample", futures_terms=RevisionTerms()),
        None,
        builder,
    )
    bar_rows = []
    for hour, minute in ((9, 35), (15, 0)):
        ts = stamp(hour, minute)
        bar_rows.append(
            {
                "day": day.isoformat(),
                "symbol": SYMBOL,
                "subject": "IF",
                "timestamp": ts,
                "bar_timestamp": ts,
                "interval": replay.inputs.bar_interval,
                "open": 3000.0,
                "high": 3001.0,
                "low": 2999.0,
                "close": 3000.0,
                "volume": 10.0,
            }
        )
    daily_rows = [
        {
            "day": day.isoformat(),
            "symbol": SYMBOL,
            "settle": 3000.0,
            "timestamp": stamp(15, 0),
            "known_at": stamp(14, 0),
        }
    ]
    bar_inputs = replay.inputs.load({CONTRACT_BARS: bar_rows, CONTRACT_DAY: daily_rows}, [day])
    replay.inputs.retain_bar_window(day, 0, [day], bar_inputs)
    replay.inputs.prepare_snapshot(
        day,
        date(2024, 12, 31),
        datetime(2025, 1, 2, 0, 55, tzinfo=UTC),
        SYMBOL,
        None,
        {},
        {},
    )
    decisions = (
        [WeightDecision(datetime(2025, 1, 2, 1, 35, tzinfo=UTC), ())]
        if timing == "same_close"
        else []
    )
    positions = (SimpleNamespace(symbol=SYMBOL, quantity=1),)
    lookups = []
    margin_rates = replay.inputs._margin_rates

    def tracked(day, symbol, cutoff):
        lookups.append((day, symbol, cutoff))
        return margin_rates(day, symbol, cutoff)

    monkeypatch.setattr(replay.inputs, "_margin_rates", tracked)
    plan = replay.plan(day, decisions, positions)
    assert len(lookups) == len(set(lookups)) == 2
    assert plan.fill_margin_rates[SYMBOL].long == pytest.approx(0.1)
    assert plan.fill_margin_rates[SYMBOL].short == pytest.approx(0.12)
    assert plan.margin_rates[SYMBOL].long == pytest.approx(0.3)
    assert plan.margin_rates[SYMBOL].short == pytest.approx(0.32)


@candidate
def test_research_proof_is_forwarded_for_validation_and_cost():
    catalog, terms = rows()
    catalog["listing_date"] = None
    book = FuturesTerms([catalog], [terms], "speculative", opening_cutoffs={(D, SYMBOL): STAMP})
    proof = object()
    book._member_proofs[(D, SYMBOL)] = proof
    seen = []

    def lookup(catalog_rows, term_rows, *, symbol, day, cutoff, account, member_proof):
        seen.append((catalog_rows, term_rows, symbol, day, cutoff, account, member_proof))
        return terms | {"multiplier": 10, "tick_size": 0.2}

    book._lookup = lookup
    book.validate(D, SYMBOL, STAMP + timedelta(minutes=1))
    book.cost(SYMBOL, D, STAMP + timedelta(minutes=2))
    assert len(seen) == 2
    assert all(item[0] == () and item[4] == STAMP and item[6] is proof for item in seen)
    book._lookup = lambda catalog, terms, **kwargs: {}
    with pytest.raises(ValueError, match="does not support research member proof"):
        book.validate(D, SYMBOL, STAMP)


@candidate
def test_research_proof_is_retained_when_matching_terms_revision():
    catalog, terms = rows()
    catalog["listing_date"] = None
    late = dict(terms, known_at=(STAMP + timedelta(minutes=1)).isoformat())
    book = FuturesTerms([catalog], [late, terms], "speculative")
    proof = object()
    book._member_proofs[(D, SYMBOL)] = proof
    calls = []

    def lookup(catalog_rows, term_rows, *, symbol, day, cutoff, account, member_proof):
        calls.append((catalog_rows, member_proof, len(term_rows)))
        visible = [row for row in term_rows if datetime.fromisoformat(row["known_at"]) <= cutoff]
        if len(visible) != 1:
            raise ValueError("expected one visible term")
        return visible[0] | {"multiplier": 10, "tick_size": 0.2}

    book._lookup = lookup
    assert book.cost(SYMBOL, D, STAMP).known_at == STAMP
    assert calls == [((), proof, 2), ((), proof, 1), ((), proof, 1)]


@candidate
def test_research_late_terms_warn_and_retain_source_clock():
    catalog, terms = rows()
    late = STAMP + timedelta(days=7)
    terms["known_at"] = late.isoformat()
    terms["availability"] = {"rate": late.isoformat()}
    with pytest.raises(ValueError):
        FuturesTerms([catalog], [terms], "speculative").validate(D, SYMBOL, STAMP)
    warnings = []
    book = FuturesTerms([catalog], [terms], "speculative")
    book._bind_research_terms(warnings)
    assert book.validate(D, SYMBOL, STAMP)["fixed_per_lot"] == 1
    assert book.cost(SYMBOL, D, STAMP).known_at == STAMP
    assert book._terms[(D, SYMBOL)][0]["known_at"] == late.isoformat()
    assert warnings and warnings[0]["code"] == "research_execution_terms_clock_assumed"
    assert warnings[0]["original_known_at"] == late.isoformat()
    terms["fixed_per_lot"] = None
    with pytest.raises(ValueError, match="fixed_per_lot"):
        book = FuturesTerms([catalog], [terms], "speculative")
        book._bind_research_terms([])
        book.validate(D, SYMBOL, STAMP)


@candidate
def test_research_late_terms_execute_with_warning():
    catalog, terms = rows()
    terms["known_at"] = (STAMP + timedelta(days=7)).isoformat()
    warnings = []
    book = FuturesTerms([catalog], [terms], "speculative")
    book._bind_research_terms(warnings)
    engine = gateway_engine(initial_capital=10000, multiplier=10, margin_rate=0.1, cost_inputs=book)
    result = fee_day(engine, 2, [1])
    assert result.fills[0].fee == 1
    assert warnings and warnings[0]["code"] == "research_execution_terms_clock_assumed"


@candidate
def test_research_late_clocks_must_agree_before_adjustment():
    catalog, terms = rows()
    terms["availability"] = {"rate": STAMP + timedelta(hours=2)}
    terms["field_known_at"] = {"rate": STAMP + timedelta(hours=1)}
    book = FuturesTerms([catalog], [terms], "speculative")
    book._bind_research_terms([])
    with pytest.raises(ValueError, match="contradictory"):
        book.validate(D, SYMBOL, STAMP)
