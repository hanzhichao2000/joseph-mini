from datetime import date
from zoneinfo import ZoneInfo

import pytest

from joseph_mini.daily_securities import index_daily_rows, normalize_daily_rows
from joseph_mini.portfolio import EpisodeSizing
from joseph_mini.weights import WeightReplay, WeightStrategyError

DAY = date(2024, 1, 2)
STAMP = "2024-01-02T15:00:00+08:00"
ETF = "SSE.ETF"
INDEX = "SSE.INDEX"


def row(symbol, asset_type, **other):
    return {
        "day": DAY.isoformat(),
        "symbol": symbol,
        "subject": symbol,
        "timestamp": STAMP,
        "known_at": STAMP,
        "close": 100.0,
        "asset_type": asset_type,
        **other,
    }


def normalize(rows, symbols, auxiliary=(), events=None):
    return list(
        normalize_daily_rows(rows, (DAY,), symbols, {}, events or {}, False, frozenset(auxiliary))
    )


def test_index_is_read_only_and_not_fabricated():
    index = row(INDEX, "INDEX", tradable=False)
    fund = row(ETF, "ETF", volume=1000.0)
    rows = normalize([index, fund], (INDEX, ETF), (INDEX,))
    assert rows[0] == index
    indexed = index_daily_rows(
        rows, (DAY,), (INDEX, ETF), {}, False, frozenset({INDEX}), ZoneInfo("Asia/Shanghai")
    )
    replay = WeightReplay((ETF,), "Asia/Shanghai", EpisodeSizing(1), 1, "test", None)
    plan = replay.plan_cash_day(
        DAY, indexed[DAY].values(), [(ETF, 1.0)], (), lot_size=1, auxiliary={INDEX}
    )
    assert set(plan.day.bars[0]) == {ETF}
    assert plan.day.settlement_price == {ETF: 100.0}
    assert plan.day.opportunities
    with pytest.raises(WeightStrategyError, match="invalid funded target"):
        replay.plan_cash_day(
            DAY, indexed[DAY].values(), [(INDEX, 1.0)], (), lot_size=1, auxiliary={INDEX}
        )


@pytest.mark.parametrize(
    "candidate", [row(INDEX, "INDEX"), row(INDEX, "INDEX", tradable=True), row(INDEX, None)]
)
def test_index_or_unknown_identity_not_admitted_for_trading(candidate):
    with pytest.raises(ValueError):
        normalize([candidate], (INDEX,))
    replay = WeightReplay((INDEX,), "Asia/Shanghai", EpisodeSizing(1), 1, "test", None)
    with pytest.raises(WeightStrategyError):
        replay.plan_cash_day(DAY, [candidate], [(INDEX, 1.0)], (), lot_size=1)


def test_contradictory_tradability_is_rejected():
    fund = row(ETF, "ETF", volume=1000.0, tradable=False)
    with pytest.raises(ValueError, match="contradictory tradability"):
        normalize([fund], (ETF,), events={(DAY, ETF): {"tradable": True}})
    assert normalize([fund], (ETF,))[0]["tradable"] is False


def test_index_cannot_claim_tradable_even_as_auxiliary():
    with pytest.raises(ValueError, match="non-tradable auxiliary"):
        normalize([row(INDEX, "INDEX", tradable=True)], (INDEX,), (INDEX,))


def test_asset_identity_cannot_change_between_sessions():
    tomorrow = date(2024, 1, 3)
    first = row(ETF, "ETF", volume=1000.0)
    second = dict(
        row(ETF, "INDEX"),
        day=tomorrow.isoformat(),
        timestamp="2024-01-03T15:00:00+08:00",
        known_at="2024-01-03T15:00:00+08:00",
    )
    with pytest.raises(ValueError, match="contradictory daily asset identity"):
        list(
            normalize_daily_rows(
                [first, second], (DAY, tomorrow), (ETF,), {}, {}, False, frozenset({ETF})
            )
        )
