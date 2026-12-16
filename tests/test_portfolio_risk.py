from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from statistics import stdev

import pytest
from joseph_dal.daily_inputs import prepare_daily
from joseph_dal.demand import plan_daily
from joseph_dal.function_source import local

from joseph_mini.portfolio_risk import PortfolioVolatility

DAYS = [date(2026, 1, 1) + timedelta(days=i) for i in range(91)]
CUTOFF = datetime(2026, 5, 1, tzinfo=UTC)
SCOPE = {"consumer": "portfolio", "sessions": DAYS, "evaluation": DAYS[-1], "cutoff": CUTOFF}
RISK = PortfolioVolatility("example", "1", ("A", "B"), 60)


def prepare(risk, cache_dir, calls, *, sessions=DAYS, known_at=CUTOFF):
    def feed(symbols, dates):
        calls.extend((s, d) for s in symbols for d in dates)
        return [
            {
                "symbol": s,
                "day": d,
                "known_at": known_at.isoformat(),
                "close": 100 + DAYS.index(d) if s == "A" else 50,
            }
            for s in symbols
            for d in dates
        ]

    plan = plan_daily({"portfolio": [risk.window()]}, sessions=sessions, cutoffs={DAYS[-1]: CUTOFF})
    return prepare_daily(
        plan, [local(feed, source="example", version="1")], cache_dir=cache_dir, allow_acquire=True
    )


def test_expansion_shrink_and_equal_weight_sample_volatility(tmp_path):
    for n, expected in [(60, 122), (90, 60), (60, 0)]:
        calls = []
        risk = replace(RISK, returns=n)
        report = prepare(risk, tmp_path, calls)
        assert len(calls) == len(set(calls)) == expected
        assert len(report.entries) == 2 * (n + 1)
        assert risk.calculate(report, **SCOPE) == pytest.approx(
            stdev(0.5 / price for price in range(190 - n, 190))
        )


def test_incomplete_or_unavailable_history(tmp_path):
    short = prepare(RISK, tmp_path, [], sessions=DAYS[-60:])
    with pytest.raises(ValueError):
        RISK.calculate(short, **SCOPE)
    late = prepare(RISK, tmp_path, [], known_at=CUTOFF + timedelta(seconds=1))
    with pytest.raises(ValueError):
        RISK.calculate(late, **SCOPE)


def test_exact_scope_and_valid_prices(tmp_path):
    report = prepare(RISK, tmp_path, [])
    first, *rest = report.entries
    for bad in (
        replace(first, source="other"),
        replace(first, version="2"),
        replace(first, symbol="C"),
        replace(first, day=DAYS[0]),
        replace(first, cutoff=CUTOFF + timedelta(seconds=1)),
        rest[0],
        *(
            replace(first, values={"close": v})
            for v in (0, -1, True, float("nan"), float("inf"), None)
        ),
    ):
        with pytest.raises(ValueError):
            RISK.calculate(replace(report, entries=(bad, *rest)), **SCOPE)
    with pytest.raises(ValueError):
        RISK.calculate(replace(report, entries=tuple(rest)), **SCOPE)
    with pytest.raises(ValueError):
        RISK.calculate(report, **(SCOPE | {"sessions": DAYS[-60:]}))


@pytest.mark.parametrize(
    "change", [{"returns": 1}, {"returns": True}, {"symbols": ("A", "A")}, {"symbols": ()}]
)
def test_reject_ambiguous_or_undersized_windows(change):
    with pytest.raises(ValueError):
        replace(RISK, **change)
