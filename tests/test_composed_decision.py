"""Composed decisions travel the ordinary Batch entry through the declared role protocols."""

import json
import os
import sys
from datetime import date, datetime, timedelta
from types import ModuleType

import pytest
import yaml
from joseph_dal import CapabilityDeclaration, CoverageCell
from test_batch_weights import env_builder, local, trading_days

from joseph_mini.as_of import AsOfView
from joseph_mini.batch import BatchError, _load_plugins
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import ConfigError, validate_batch_config
from joseph_mini.batch_results import read_results
from joseph_mini.decision_host import (
    build_decision_host,
    build_decision_hosts,
    decision_registries,
)

SYMBOLS = ("NYSE_ARCA.A", "NYSE_ARCA.B", "NYSE_ARCA.C")
EXTRA = "NYSE_ARCA.D"
SESSIONS = tuple(
    day for i in range(13) if (day := date(2024, 11, 25) + timedelta(days=i)).weekday() < 5
)[:9]
# The first decision forms at the last warm-up session and is executed at the first
# replay session; the final session has no next execution boundary and never reviews.
FIRST_REPLAY = 3
REVIEWS = tuple(range(FIRST_REPLAY - 1, len(SESSIONS) - 1))
CLOSES = {
    SYMBOLS[0]: (100, 100, 100, 110, 110, 121, 121, 121, 121),
    SYMBOLS[1]: (100, 100, 100, 120, 120, 120, 120, 120, 120),
    SYMBOLS[2]: (100, 100, 100, 100, 108, 108, 108, 108, 108),
}
THIRD = 1 / 3
NINTH = 1 / 9

ROLES_MODULE = """
from datetime import timedelta
from types import SimpleNamespace


class Passthrough:
    def __init__(self, unit="ratio"):
        self.unit = unit

    def generate(self, values, *, as_of, source):
        return SimpleNamespace(values=dict(values), as_of=as_of, source=source, unit=self.unit)


class CountingPassthrough(Passthrough):
    def __init__(self, unit="ratio"):
        super().__init__(unit)
        self.calls = 0

    def generate(self, values, *, as_of, source):
        self.calls += 1
        return super().generate(values, as_of=as_of, source=source)


class TopPositive:
    def __init__(self, factor, k, threshold, rebalance_interval):
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        self.factor, self.k, self.threshold, self.rebalance_interval = (
            factor, k, threshold, rebalance_interval)

    def publish(self, signal, *, universe, strategy_id, granularity=None, identities=None):
        if self.factor != signal.source:
            raise ValueError("signal source must match the strategy factor")
        ranked = sorted(
            ((a, s) for a, s in signal.values.items() if a in universe and s > self.threshold),
            key=lambda pair: (-pair[1], universe.index(pair[0])),
        )[: self.k]
        return SimpleNamespace(
            source=strategy_id, as_of=signal.as_of,
            intents=[SimpleNamespace(source=strategy_id, asset=a, rank=r, direction=1,
                                     strength=s, as_of=signal.as_of)
                     for r, (a, s) in enumerate(ranked, 1)],
        )


def _selected(snapshots, universe):
    ranks = {}
    for snapshot in snapshots.values():
        for intent in snapshot.intents:
            ranks[intent.asset] = min(ranks.get(intent.asset, 99), intent.rank)
    return sorted(ranks, key=lambda asset: (ranks[asset], universe.index(asset)))


def _decision(as_of, gross, selected, weight):
    return SimpleNamespace(
        as_of=as_of, gross=gross,
        targets=[SimpleNamespace(rank=r, asset=a, weight=weight(a))
                 for r, a in enumerate(selected, 1)],
    )


class Equal:
    factor = None

    def __init__(self, gross=1.0):
        self.gross = gross

    def compose(self, snapshots, *, as_of, universe, risk=None):
        selected = _selected(snapshots, universe)
        share = self.gross / len(selected) if selected else 0.0
        return _decision(as_of, self.gross, selected, lambda asset: share)


class Inverse(Equal):
    def __init__(self, factor, gross=1.0):
        super().__init__(gross)
        self.factor = factor

    def compose(self, snapshots, *, as_of, universe, risk=None):
        selected = _selected(snapshots, universe)
        inverse = {asset: min(risk[a] for a in selected) / risk[asset] for asset in selected}
        total = sum(inverse.values()) or 1.0
        return _decision(as_of, self.gross, selected, lambda asset: self.gross * inverse[asset] / total)


class SkippedInverse(Inverse):
    def compose(self, snapshots, *, as_of, universe, risk=None):
        return Equal(self.gross).compose(snapshots, as_of=as_of, universe=universe)


class OverwrittenInverse(Inverse):
    def compose(self, snapshots, *, as_of, universe, risk=None):
        Inverse.compose(self, snapshots, as_of=as_of, universe=universe, risk=risk)
        return Equal(self.gross).compose(snapshots, as_of=as_of, universe=universe)


class KTop(TopPositive):
    def __init__(self, **params):
        if type(params.get("k")) is not int:
            raise ValueError("k must be a positive integer")
        self.__dict__.update(params)


class FlippingTop(TopPositive):
    def __init__(self, factor, k, threshold, rebalance_interval):
        super().__init__(factor, k, threshold, rebalance_interval)
        self.calls = 0

    def publish(self, signal, *, universe, strategy_id, granularity=None, identities=None):
        self.calls += 1
        self.k = 2 if self.calls % 2 else 1
        return super().publish(
            signal, universe=universe, strategy_id=strategy_id, granularity=granularity
        )


class RankFlipTop(TopPositive):
    def __init__(self, factor, k, threshold, rebalance_interval):
        super().__init__(factor, k, threshold, rebalance_interval)
        self.calls = 0

    def publish(self, signal, *, universe, strategy_id, granularity=None, identities=None):
        self.calls += 1
        snapshot = super().publish(
            signal, universe=universe, strategy_id=strategy_id, granularity=granularity
        )
        if self.calls % 2:
            return snapshot
        return SimpleNamespace(
            source=snapshot.source, as_of=snapshot.as_of,
            intents=[SimpleNamespace(**{**vars(i), "rank": 3 - i.rank}) for i in snapshot.intents],
        )


class BackdatingTop(TopPositive):
    def __init__(self, factor, k, threshold, rebalance_interval):
        super().__init__(factor, k, threshold, rebalance_interval)
        self.calls = 0

    def publish(self, signal, *, universe, strategy_id, granularity=None, identities=None):
        self.calls += 1
        snapshot = super().publish(
            signal, universe=universe, strategy_id=strategy_id, granularity=granularity
        )
        if self.calls > 1:
            return SimpleNamespace(
                source=snapshot.source, as_of=snapshot.as_of - timedelta(days=2), intents=()
            )
        return snapshot


class CountingInverse(Inverse):
    constructed = 0

    def __init__(self, factor, gross=1.0):
        super().__init__(factor, gross)
        CountingInverse.constructed += 1


class UnboundGross(Equal):
    def __init__(self, gross=1.0):
        pass  # accepts the configured gross but keeps no budget attribute

    def compose(self, snapshots, *, as_of, universe, risk=None):
        selected = _selected(snapshots, universe)
        share = 2.0 / len(selected) if selected else 0.0
        return _decision(as_of, 2.0, selected, lambda asset: share)


class IllegalGross(Equal):
    def __init__(self, gross=1.0):
        self.gross = -1.0

    def compose(self, snapshots, *, as_of, universe, risk=None):
        return UnboundGross.compose(self, snapshots, as_of=as_of, universe=universe, risk=risk)


class HalfGross(Equal):
    def __init__(self, gross=0.5):
        super().__init__(gross)


class FixedGross(Equal):
    def __init__(self, gross=0.5):
        super().__init__(0.5)  # keeps its default whatever the configuration declares


class WrongSource(TopPositive):
    def publish(self, signal, *, universe, strategy_id, granularity=None, identities=None):
        return SimpleNamespace(
            source="elsewhere", as_of=signal.as_of,
            intents=[SimpleNamespace(source="elsewhere", asset=universe[0], rank=1, direction=1,
                                     strength=1.0, as_of=signal.as_of)],
        )


class TestSelectAll:
    accepts_no_signal = True

    def __init__(self, factor=None, rebalance_interval=1):
        self.factor = factor
        self.rebalance_interval = rebalance_interval

    def publish(self, signal, *, universe, strategy_id, granularity=None, as_of=None):
        when = signal.as_of if signal is not None else as_of
        selected = [asset for asset in universe if signal is None or asset in signal.values]
        return SimpleNamespace(
            source=strategy_id, as_of=when,
            intents=[SimpleNamespace(source=strategy_id, asset=asset, rank=rank, direction=1,
                                     strength=1.0, as_of=when)
                     for rank, asset in enumerate(selected, 1)],
        )


class NoCompose:
    pass


class Windowless:
    def compute(self, closes):
        return closes[-1] / closes[0] - 1


class Fragile:
    lookback = 2

    def compute(self, closes):
        # Factors see the executor's adjusted closes, which start at 1.0.
        if closes[-1] > 1.15:
            raise ValueError("fragile above the declared range")
        return 0.1


SIGNAL_GENERATORS = {"Passthrough": Passthrough, "CountingPassthrough": CountingPassthrough}
STRATEGIES = {"TopPositive": TopPositive, "KTop": KTop, "FlippingTop": FlippingTop,
              "RankFlipTop": RankFlipTop, "BackdatingTop": BackdatingTop, "WrongSource": WrongSource,
              "TestSelectAll": TestSelectAll}
PORTFOLIOS = {"Equal": Equal, "Inverse": Inverse, "SkippedInverse": SkippedInverse,
              "OverwrittenInverse": OverwrittenInverse, "NoCompose": NoCompose,
              "CountingInverse": CountingInverse, "UnboundGross": UnboundGross,
              "IllegalGross": IllegalGross, "HalfGross": HalfGross, "FixedGross": FixedGross}
FACTORS = {"Windowless": Windowless, "Fragile": Fragile}
"""


def stamp(index):
    return datetime.fromisoformat(local(SESSIONS[index].isoformat(), "21:00"))


def bar(index, symbol):
    # The executor's adjusted close starts at 1.0 and chains daily growth; with no
    # corporate action it equals close / first close. Raw closes are for execution.
    return {
        "day": SESSIONS[index].isoformat(),
        "symbol": symbol,
        "subject": symbol,
        "close": CLOSES[symbol][index],
        "adj_close": CLOSES[symbol][index] / 100,
        "volume": 1000,
        "timestamp": stamp(index).isoformat(),
        "known_at": stamp(index).isoformat(),
    }


def window_view(rows, index, lookback=2):
    return AsOfView(
        {"spot-bar": rows},
        capabilities={"spot-bar"},
        dated_capabilities={"spot-bar"},
        as_of=stamp(index),
        day=SESSIONS[index],
        calendar=SESSIONS,
        lookback_sessions=lookback,
    )


def view(index, symbols=SYMBOLS, first=0, closes=CLOSES):
    rows = [
        {**bar(i, symbol), "close": closes[symbol][i], "adj_close": closes[symbol][i] / 100}
        for i in range(max(0, index - 2), index + 1)
        for symbol in symbols
        if i >= first
    ]
    return window_view(rows, index)


def strategy(**overrides):
    entry = {
        "id": "decision",
        "portfolio": "p",
        "accounts": ["main"],
        "klass": "TopPositive",
        "params": {"k": 2, "threshold": 0.0},
        "instruments": list(SYMBOLS),
        "signals": ["score"],
        "subscriptions": [{"event": "clock", "schedule": "session_close", "every_sessions": 1}],
    }
    entry.update(overrides)
    return entry


def document(**overrides):
    instruments = list(SYMBOLS)
    doc = {
        "decision_path": "composed",
        "mode": "event",
        "timezone": "UTC",
        "start": SESSIONS[FIRST_REPLAY].isoformat(),
        "end": SESSIONS[-1].isoformat(),
        "plugins": ["composed_roles"],
        "portfolios": [{"id": "p", "klass": "Inverse", "params": {"factor": "risk"}}],
        "accounts": [{"id": "main", "initial_capital": 1000, "lot_size": 100}],
        "strategies": [strategy()],
        "factors": [
            {
                "id": "trend",
                "klass": "Momentum",
                "params": {"lookback": 2},
                "instruments": instruments,
                "subscriptions": [{"event": "bar", "instruments": instruments, "interval": "1d"}],
            },
            {
                "id": "risk",
                "klass": "Volatility",
                "params": {"lookback": 2},
                "instruments": instruments,
            },
        ],
        "signal_generators": [
            {
                "id": "score",
                "klass": "Passthrough",
                "factors": ["trend"],
                "instruments": instruments,
            }
        ],
        "universe": [{"symbol": s, "name": s} for s in (*SYMBOLS, EXTRA)],
        "dal": {"sources": {"spot-bar": ["fixture"], "trading-calendar": ["fixture"]}},
        "trading_gateway": {
            "klass": "NaiveBarGateway",
            "params": {
                "participation": 1.0,
                "commission_bp": 0,
                "fill_timing": "same_close",
                "bar_class": "daily",
            },
        },
    }
    doc.update(overrides)
    return doc


def real_alpha(**overrides):
    """The same declaration bound to the candidate's real roles."""
    bound = {
        "portfolios": [{"id": "p", "klass": "EqualWeight", "params": {"gross": 1.0}}],
        "strategies": [strategy(klass="TopK", params={"k": 2, "threshold": 0.0})],
        "signal_generators": [
            {
                "id": "score",
                "klass": "ReturnScore",
                "params": {"unit": "ratio"},
                "factors": ["trend"],
                "instruments": list(SYMBOLS),
            }
        ],
    }
    for key, value in overrides.items():
        bound[key] = [{**bound[key][0], **value[0]}, *value[1:]] if key in bound else value
    return document(**bound)


@pytest.fixture
def roles(tmp_path, monkeypatch):
    (tmp_path / "composed_roles.py").write_text(ROLES_MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    return _load_plugins(["composed_roles"], composed=True)[0]


def host(roles, doc=None):
    config = validate_batch_config(doc or document())
    built = build_decision_host(config, config.strategies[0], decision_registries(roles))
    built.plan(SESSIONS[FIRST_REPLAY:], SESSIONS[:FIRST_REPLAY])
    return built


def decide_all(built, indices=None):
    return [
        tuple(built.decide(stamp(i), view(i))) for i in (REVIEWS if indices is None else indices)
    ]


@pytest.fixture
def candidate(monkeypatch):
    """Use the composed Alpha candidate when its source root is supplied or already importable."""
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] == "joseph_alpha"}
    source = os.environ.get("JOSEPH_ALPHA_CANDIDATE_SRC")
    if source:
        for name in saved:
            del sys.modules[name]
        monkeypatch.syspath_prepend(source)
    try:
        import joseph_alpha.composition
        import joseph_alpha.signals  # noqa: F401
    except ImportError:
        for name in [k for k in sys.modules if k.split(".")[0] == "joseph_alpha"]:
            del sys.modules[name]
        sys.modules.update(saved)
        pytest.skip("the installed Alpha has no composed roles")
    yield
    for name in [k for k in sys.modules if k.split(".")[0] == "joseph_alpha"]:
        del sys.modules[name]
    sys.modules.update(saved)


# Momentum is close[t]/close[t-2]-1 over the last three closes; volatility is the sample
# standard deviation of the two returns inside that window. Inverse weights are proportional
# to 1/volatility: a 10% versus 20% return split gives 2/3 and 1/3, 10% versus 8% gives 4/9
# and 5/9. The lists below are per review session, the last warm-up session first.
EXPECTED = {
    "Equal": [
        (),
        ((SYMBOLS[1], 0.5), (SYMBOLS[0], 0.5)),
        ((SYMBOLS[1], 0.5), (SYMBOLS[0], 0.5)),
        ((SYMBOLS[1], 0.0), (SYMBOLS[0], 0.5), (SYMBOLS[2], 0.5)),
        ((SYMBOLS[2], 0.0), (SYMBOLS[0], 1.0)),
        ((SYMBOLS[0], 0.0),),
    ],
    "Inverse": [
        (),
        ((SYMBOLS[1], THIRD), (SYMBOLS[0], 2 * THIRD)),
        ((SYMBOLS[1], THIRD), (SYMBOLS[0], 2 * THIRD)),
        ((SYMBOLS[1], 0.0), (SYMBOLS[0], 4 * NINTH), (SYMBOLS[2], 5 * NINTH)),
        ((SYMBOLS[2], 0.0), (SYMBOLS[0], 1.0)),
        ((SYMBOLS[0], 0.0),),
    ],
}


def approx(targets):
    return [(asset, pytest.approx(weight, abs=1e-12)) for asset, weight in targets]


@pytest.mark.parametrize("portfolio", ["Equal", "Inverse"])
def test_switching_only_the_portfolio_keeps_selections_and_changes_weights(roles, portfolio):
    params = {} if portfolio == "Equal" else {"factor": "risk"}
    results = decide_all(
        host(roles, document(portfolios=[{"id": "p", "klass": portfolio, "params": params}]))
    )
    assert [approx(targets) for targets in results] == [list(t) for t in EXPECTED[portfolio]]
    assert [[a for a, _ in t] for t in results] == [
        [],
        [SYMBOLS[1], SYMBOLS[0]],
        [SYMBOLS[1], SYMBOLS[0]],
        [SYMBOLS[1], SYMBOLS[0], SYMBOLS[2]],
        [SYMBOLS[2], SYMBOLS[0]],
        [SYMBOLS[0]],
    ]


def test_review_records_every_role_call_in_order(roles):
    built = host(roles)
    results = decide_all(built, [2, 3, 5])
    first, second, third = built.trace
    assert first["review"] == 0 and second["review"] == 1 and third["review"] == 2
    assert [entry["boundary"] for entry in built.trace] == [SESSIONS[2], SESSIONS[3], SESSIONS[5]]
    assert first["as_of"] == stamp(2) and second["as_of"] == stamp(3)
    # The first review is the last warm-up session: every momentum is zero, so the
    # strategy publishes nothing and the explicit empty selection retires nothing.
    assert first["factors"]["trend"]["values"] == pytest.approx({s: 0.0 for s in SYMBOLS})
    assert first["factors"]["risk"]["missing"] == {} and results[0] == ()
    assert first["signal"]["values"] == pytest.approx({s: 0.0 for s in SYMBOLS})
    assert first["snapshots"]["decision"] == [] and first["portfolio"]["targets"] == []
    assert first["targets"] == []
    assert second["factors"]["trend"]["values"] == pytest.approx(
        {SYMBOLS[0]: 0.1, SYMBOLS[1]: 0.2, SYMBOLS[2]: 0.0}, abs=1e-12
    )
    assert second["factors"]["risk"]["missing"] == {}
    assert second["signal"]["source"] == "trend" and second["signal"]["unit"] == "ratio"
    assert [(a, r) for a, r, _, _ in second["snapshots"]["decision"]] == [
        (SYMBOLS[1], 1),
        (SYMBOLS[0], 2),
    ]
    assert second["portfolio"]["gross"] == 1.0
    assert [(r, a) for r, a, _ in second["portfolio"]["targets"]] == [
        (1, SYMBOLS[1]),
        (2, SYMBOLS[0]),
    ]
    assert approx(third["targets"]) == [
        (SYMBOLS[1], 0.0),
        (SYMBOLS[0], 4 * NINTH),
        (SYMBOLS[2], 5 * NINTH),
    ]


def test_explicit_zero_targets_precede_new_entries_in_rank_order(roles):
    results = decide_all(host(roles))
    assert [[a for a, _ in targets] for targets in results] == [
        [],
        [SYMBOLS[1], SYMBOLS[0]],
        [SYMBOLS[1], SYMBOLS[0]],
        [SYMBOLS[1], SYMBOLS[0], SYMBOLS[2]],
        [SYMBOLS[2], SYMBOLS[0]],
        [SYMBOLS[0]],
    ]
    assert dict(results[5]) == {SYMBOLS[0]: 0.0}
    assert dict(results[3])[SYMBOLS[1]] == 0.0 and len(results[4]) == 2


def test_none_is_no_plan_and_an_empty_selection_retires_every_holding(roles):
    built = host(roles)
    assert list(built.decide(stamp(3), view(3))) == approx(
        [(SYMBOLS[1], THIRD), (SYMBOLS[0], 2 * THIRD)]
    )
    # A review whose selection empties is an explicit instruction to retire the holdings.
    flat = [{**bar(i, symbol), "adj_close": 1.0} for i in (2, 3, 4) for symbol in SYMBOLS]
    assert built.decide(stamp(4), window_view(flat, 4)) == [
        (SYMBOLS[1], 0.0),
        (SYMBOLS[0], 0.0),
    ]
    # No review close: no plan, so the executor keeps what it holds.
    assert built.decide(stamp(8), view(8)) is None
    assert len(built.trace) == 2


def test_once_when_ready_fires_once_at_the_first_qualified_review(roles):
    once = {
        "event": "clock",
        "schedule": "session_close",
        "every_sessions": 1,
        "once_when_ready": True,
    }
    built = host(
        roles,
        document(
            strategies=[
                strategy(
                    params={"k": 1, "threshold": 0.0},
                    instruments=[SYMBOLS[2]],
                    subscriptions=[once],
                )
            ],
            portfolios=[{"id": "p", "klass": "Equal"}],
        ),
    )
    assert built.review_days == SESSIONS[2:8]
    built.bind_daily_eligibility({symbol: SESSIONS[3] for symbol in SYMBOLS}, frozenset())
    # The single instrument lists at session 3: three reviews see no complete window
    # and publish no plan; none of them consumes the single trigger.
    for index in (2, 3, 4):
        assert built.decide(stamp(index), view(index, first=3)) is None
    assert len(built.trace) == 1 and built.trace[0]["targets"] is None
    assert len(built.missing_reviews) == 2
    assert built.missing_reviews[-1]["missing"] == {
        s: "insufficient visible window" for s in SYMBOLS
    }
    assert built.decide(stamp(5), view(5, first=3)) == [(SYMBOLS[2], 1.0)]
    assert built.trace[-1]["targets"] == [(SYMBOLS[2], 1.0)]
    # Fired: later review closes run no role, publish nothing and append no trace.
    assert built.decide(stamp(6), view(6, first=3)) is None
    assert built.decide(stamp(7), view(7, first=3)) is None
    assert [entry["boundary"] for entry in built.trace] == [SESSIONS[2], SESSIONS[5]]
    assert built.trace[-1]["targets"] == [(SYMBOLS[2], 1.0)]
    with pytest.raises(ConfigError, match="once_when_ready"):
        validate_batch_config(
            document(
                factors=[
                    {
                        **document()["factors"][0],
                        "subscriptions": [
                            {"event": "bar", "instruments": list(SYMBOLS), "once_when_ready": True}
                        ],
                    },
                    document()["factors"][1],
                ]
            )
        )


def test_demands_filter_listing_and_suspension_like_the_executor(roles):
    from joseph_mini.daily_securities import daily_demands, plan_daily_source

    pool = (*SYMBOLS, EXTRA)
    built = host(roles)
    listings = {EXTRA: SESSIONS[3], SYMBOLS[2]: SESSIONS[1]}
    suspended = frozenset({(SESSIONS[4], SYMBOLS[0])})
    # 9 sessions x 4 symbols, less 3 pre-listing cells of the late listing, 1 of the
    # second late listing and 1 suspended cell: the raw grid the executor must match.
    expected = {
        CoverageCell("spot-bar", day, symbol)
        for day in SESSIONS
        for symbol in pool
        if day >= listings.get(symbol, date.min) and (day, symbol) not in suspended
    }
    assert len(expected) == len(SESSIONS) * len(pool) - 3 - 1 - 1
    built.bind_daily_eligibility(listings, suspended)
    assert built.demands(SESSIONS[0], SESSIONS[-1]) == expected
    # The full dated event map stays with the executor; the host holds no such attribute.
    assert not hasattr(built, "security_events") and not hasattr(built, "listings")
    # The executor derives its own grid from the same terms and cross-checks the host.
    events = {(day, symbol): {"tradable": False} for day, symbol in suspended}
    plan_daily_source(
        built, SESSIONS[FIRST_REPLAY:], SESSIONS[:FIRST_REPLAY], listings, events, None
    )
    assert (
        daily_demands(built, SESSIONS, pool, listings, events, SESSIONS[0], SESSIONS[-1])
        == expected
    )
    for bad in (
        ({SYMBOLS[0]: datetime(2024, 11, 25)}, frozenset()),
        ({SYMBOLS[0]: "2024-11-25"}, frozenset()),
        ({}, {(SESSIONS[4],)}),
        ({}, {("2024-11-28", SYMBOLS[0])}),
        ([SYMBOLS[0]], frozenset()),
        ({}, [(SESSIONS[4], SYMBOLS[0])]),
    ):
        with pytest.raises(ValueError):
            built.bind_daily_eligibility(*bad)
    assert built.demands(SESSIONS[0], SESSIONS[-1]) == expected


def test_every_instance_demands_the_full_configured_pool(roles):
    # A single-instrument benchmark still demands every configured symbol: the executor
    # needs the whole pool's rows and terms, and each instance filters the same grid.
    single = host(
        roles,
        document(
            strategies=[
                strategy(
                    params={"k": 1, "threshold": 0.0},
                    instruments=[SYMBOLS[2]],
                    subscriptions=[
                        {
                            "event": "clock",
                            "schedule": "session_close",
                            "every_sessions": 5,
                            "once_when_ready": True,
                        }
                    ],
                )
            ],
            portfolios=[{"id": "p", "klass": "Equal"}],
        ),
    )
    full = {
        CoverageCell("spot-bar", day, symbol) for day in SESSIONS for symbol in (*SYMBOLS, EXTRA)
    }
    assert (
        single.demands(SESSIONS[0], SESSIONS[-1])
        == full
        == host(roles).demands(SESSIONS[0], SESSIONS[-1])
    )
    single.bind_daily_eligibility({EXTRA: SESSIONS[3]}, frozenset())
    assert single.demands(SESSIONS[0], SESSIONS[-1]) == full - {
        CoverageCell("spot-bar", day, EXTRA) for day in SESSIONS[:3]
    }
    assert single.primary_instrument == SYMBOLS[2] and len(single._instruments) == 1


def test_insufficient_window_excludes_the_column_instead_of_filling_zero(roles):
    built = host(roles)
    built.bind_daily_eligibility({symbol: SESSIONS[3] for symbol in SYMBOLS}, frozenset())
    targets = built.decide(stamp(3), view(3, first=3))
    assert targets is None and built.trace == []
    assert built.missing_reviews[-1]["missing"] == {
        s: "insufficient visible window" for s in SYMBOLS
    }
    built.bind_daily_eligibility({SYMBOLS[2]: SESSIONS[5]}, frozenset())
    rows = [bar(i, s) for i in (3, 4, 5) for s in SYMBOLS[:2]] + [bar(5, SYMBOLS[2])]
    targets = built.decide(stamp(5), window_view(rows, 5))
    record = built.trace[-1]
    assert record["factors"]["trend"]["missing"] == {SYMBOLS[2]: "insufficient visible window"}
    assert SYMBOLS[2] not in record["signal"]["values"]
    assert [a for a, _ in targets] == [SYMBOLS[0]]


def test_ties_break_by_declared_universe_order(roles):
    order = [SYMBOLS[1], SYMBOLS[0]]
    doc = document(
        strategies=[
            strategy(klass="TopPositive", params={"k": 1, "threshold": 0.0}, instruments=order)
        ],
        factors=[
            {"id": "trend", "klass": "Momentum", "params": {"lookback": 2}, "instruments": order},
            {"id": "risk", "klass": "Volatility", "params": {"lookback": 2}, "instruments": order},
        ],
        signal_generators=[
            {"id": "score", "klass": "Passthrough", "factors": ["trend"], "instruments": order}
        ],
        universe=[{"symbol": s, "name": s} for s in order],
    )
    built = host(roles, doc)
    tied = {s: (100, 100, 100, 110) for s in order}
    assert built.decide(stamp(3), view(3, symbols=order, closes=tied)) == [(SYMBOLS[1], 1.0)]
    assert [(a, r) for a, r, _, _ in built.trace[-1]["snapshots"]["decision"]] == [(SYMBOLS[1], 1)]


@pytest.mark.parametrize("faulty", ["SkippedInverse", "OverwrittenInverse"])
def test_skipped_or_overwritten_allocation_is_detectable(roles, faulty):
    built = host(
        roles, document(portfolios=[{"id": "p", "klass": faulty, "params": {"factor": "risk"}}])
    )
    results = decide_all(built, [3, 5])
    assert list(results[0]) != approx(EXPECTED["Inverse"][1])
    assert list(results[1]) != approx(EXPECTED["Inverse"][3])
    assert dict(results[0]) == pytest.approx({SYMBOLS[1]: 0.5, SYMBOLS[0]: 0.5})
    assert dict(results[1]) == pytest.approx({SYMBOLS[1]: 0.0, SYMBOLS[0]: 0.5, SYMBOLS[2]: 0.5})


def test_clock_demands_and_warmup_follow_the_declared_roles(roles):
    built = host(roles)
    # The decision at the last warm-up session needs that close plus lookback ones.
    assert built.lookback_sessions == 2 and built.warmup_sessions == 3
    assert built.lot_size == 100 and built.primary_instrument == SYMBOLS[0]
    assert (built.clock, built.target_kind) == ("spot-bar", "weights")
    assert not hasattr(built, "decision_timing")
    # Reviews start at the last warm-up session; the final session only values.
    assert built.review_days == SESSIONS[2:8]
    assert [day for day in SESSIONS if built.needs_review(day)] == list(SESSIONS[2:8])
    assert built.demands(SESSIONS[FIRST_REPLAY], SESSIONS[-1]) == {
        CoverageCell("spot-bar", day, symbol) for day in SESSIONS for symbol in (*SYMBOLS, EXTRA)
    }
    sparse = host(
        roles,
        document(
            strategies=[
                strategy(
                    subscriptions=[
                        {"event": "clock", "schedule": "session_close", "every_sessions": 2}
                    ]
                )
            ]
        ),
    )
    assert sparse.review_days == (SESSIONS[2], SESSIONS[4], SESSIONS[6])
    assert [sparse.needs_review(day) for day in SESSIONS] == [
        False,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        False,
    ]
    # The final session has no next execution boundary, so it never starts a decision.
    assert built.decide(stamp(len(SESSIONS) - 1), view(len(SESSIONS) - 1)) is None
    assert built.decide(stamp(0), view(0)) is None and built.trace == []


def test_review_days_need_no_warmup_and_follow_the_calendar(roles):
    built = host(roles)
    built.plan(list(SESSIONS[1:]), list(SESSIONS[:1]))
    assert built.review_days == SESSIONS[:8]
    built.plan(list(SESSIONS), [])
    assert built.review_days == SESSIONS[:-1]
    built.plan([SESSIONS[0]], [])
    assert built.review_days == () and not built.needs_review(SESSIONS[0])


def test_factor_windows_read_adjusted_closes_only(roles):
    # Raw closes tell one story (every column falls identically, nothing qualifies) and
    # adjusted closes another (A doubles daily, B halves, C is flat): selection follows
    # the adjusted series, and the raw close is never consulted.
    growth = {SYMBOLS[0]: 2.0, SYMBOLS[1]: 0.5, SYMBOLS[2]: 1.0}
    split_rows = [
        {
            **bar(index, symbol),
            "close": 100 - 10 * index,
            "adj_close": 100 * growth[symbol] ** index,
        }
        for index in range(5)
        for symbol in SYMBOLS
    ]
    built = host(
        roles,
        document(
            strategies=[strategy(params={"k": 1, "threshold": 0.0})],
            portfolios=[{"id": "p", "klass": "Equal"}],
        ),
    )
    targets = built.decide(stamp(4), window_view(split_rows, 4))
    record = built.trace[-1]["factors"]["trend"]["values"]
    assert record == pytest.approx({SYMBOLS[0]: 3.0, SYMBOLS[1]: -0.75, SYMBOLS[2]: 0.0})
    assert targets == [(SYMBOLS[0], 1.0)]

    # A row without a usable adjusted close leaves the cell missing with its reason;
    # the raw close on that row is never used to fill the window.
    equal = document(
        strategies=[strategy(params={"k": 1, "threshold": 0.0})],
        portfolios=[{"id": "p", "klass": "Equal"}],
    )
    for broken in ("absent", "text", "infinite", "boolean"):
        rows = [dict(bar(i, SYMBOLS[0])) for i in (2, 3, 4)]
        if broken == "absent":
            del rows[2]["adj_close"]
        else:
            rows[2]["adj_close"] = {"text": "1.1", "infinite": float("nan"), "boolean": True}[
                broken
            ]
        fresh = host(roles, equal)
        missing = fresh.decide(stamp(4), window_view(rows, 4))
        assert missing is None and fresh.trace == []
        assert fresh.missing_reviews[-1]["missing"][SYMBOLS[0]] == "adjusted close unavailable"
    late = host(roles)
    late.bind_daily_eligibility({symbol: SESSIONS[3] for symbol in SYMBOLS}, frozenset())
    late.decide(stamp(3), view(3, first=3))
    assert late.missing_reviews[-1]["missing"] == {
        s: "insufficient visible window" for s in SYMBOLS
    }


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"strategies": [strategy(params={"k": 1})]}, "parameters"),
        ({"strategies": [strategy(params={"k": "many", "threshold": 0.0})]}, "parameters"),
        ({"portfolios": [{"id": "p", "klass": "NoCompose"}]}, "lacks compose"),
        (
            {"portfolios": [{"id": "p", "klass": "Inverse", "params": {"factor": "none"}}]},
            "risk factor",
        ),
        (
            {
                "signal_generators": [
                    {
                        "id": "score",
                        "klass": "Missing",
                        "factors": ["trend"],
                        "instruments": list(SYMBOLS),
                    }
                ]
            },
            "no registered SIGNAL_GENERATORS",
        ),
        ({"strategies": [strategy(klass="Unknown")]}, "no registered STRATEGIES"),
        (
            {
                "factors": [
                    {"id": "trend", "klass": "Windowless", "instruments": list(SYMBOLS)},
                    document()["factors"][1],
                ]
            },
            "lookback",
        ),
        (
            {
                "factors": [
                    {"id": "trend", "klass": "Missing", "instruments": list(SYMBOLS)},
                    document()["factors"][1],
                ]
            },
            "no registered FACTORS",
        ),
    ],
)
def test_unbound_roles_fail_before_data(roles, override, message):
    config = validate_batch_config(document(**override))
    with pytest.raises(ConfigError, match=message):
        build_decision_host(config, config.strategies[0], decision_registries(roles))


def test_host_binds_the_clock_and_source_into_the_strategy_constructor(roles):
    explicit = strategy(
        params={"k": 2, "threshold": 0.0, "factor": "trend", "rebalance_interval": 1}
    )
    built = host(roles, document(strategies=[explicit]))
    assert (built._strategy.factor, built._strategy.rebalance_interval) == ("trend", 1)
    config = validate_batch_config(
        document(strategies=[strategy(params={"k": 2, "rebalance_interval": 5})])
    )
    with pytest.raises(ConfigError, match="rebalance_interval"):
        build_decision_host(config, config.strategies[0], decision_registries(roles))
    config = validate_batch_config(
        document(strategies=[strategy(params={"k": 2, "factor": "risk"})])
    )
    with pytest.raises(ConfigError, match="factor"):
        build_decision_host(config, config.strategies[0], decision_registries(roles))


def test_unused_declared_roles_and_risk_coverage_fail_before_data(roles):
    with pytest.raises(ConfigError, match="no registered PORTFOLIOS"):
        host(
            roles,
            document(
                portfolios=[
                    {"id": "p", "klass": "Inverse", "params": {"factor": "risk"}},
                    {"id": "spare", "klass": "Missing"},
                ]
            ),
        )
    with pytest.raises(ConfigError, match="no registered FACTORS"):
        host(
            roles,
            document(
                factors=[
                    *document()["factors"],
                    {"id": "spare", "klass": "Missing", "instruments": list(SYMBOLS)},
                ]
            ),
        )
    with pytest.raises(ConfigError, match="no registered SIGNAL_GENERATORS"):
        host(
            roles,
            document(
                signal_generators=[
                    *document()["signal_generators"],
                    {
                        "id": "spare",
                        "klass": "Missing",
                        "factors": ["trend"],
                        "instruments": list(SYMBOLS),
                    },
                ]
            ),
        )
    with pytest.raises(ConfigError, match="cover the mounted"):
        host(
            roles,
            document(
                factors=[
                    document()["factors"][0],
                    {
                        "id": "risk",
                        "klass": "Volatility",
                        "params": {"lookback": 2},
                        "instruments": list(SYMBOLS[:1]),
                    },
                ]
            ),
        )


def test_keyword_constructor_receives_the_host_bindings(roles):
    built = host(roles, document(strategies=[strategy(klass="KTop")]))
    assert (built._strategy.factor, built._strategy.rebalance_interval) == ("trend", 1)
    assert dict(decide_all(built, [3])[0]) == pytest.approx(
        {SYMBOLS[1]: THIRD, SYMBOLS[0]: 2 * THIRD}
    )


def test_spare_portfolio_risk_and_empty_registries_fail_before_data(roles, monkeypatch):
    with pytest.raises(ConfigError, match="undeclared risk factor"):
        host(
            roles,
            document(
                portfolios=[
                    {"id": "p", "klass": "Inverse", "params": {"factor": "risk"}},
                    {"id": "spare", "klass": "Inverse", "params": {"factor": "none"}},
                ]
            ),
        )

    class Role:
        pass

    for kind in ("STRATEGIES", "FACTORS", "SIGNAL_GENERATORS", "PORTFOLIOS"):
        alone = _module(f"empty_{kind.lower()}_plugin", **{kind: {}})
        monkeypatch.setitem(sys.modules, alone.__name__, alone)
        with pytest.raises(BatchError, match=f"empty {kind}"):
            _load_plugins([alone.__name__], composed=True)
        alongside = _module(
            f"along_{kind.lower()}_plugin", DAL_PROVIDERS={"fixture": Role}, **{kind: {}}
        )
        monkeypatch.setitem(sys.modules, alongside.__name__, alongside)
        with pytest.raises(BatchError, match=f"empty {kind}"):
            _load_plugins([alongside.__name__], composed=True)
    with pytest.raises(BatchError, match="declares neither"):
        _load_plugins([alone.__name__])


def test_snapshot_guards_reject_source_drift_and_same_instant_changes(roles):
    wrong = host(roles, document(strategies=[strategy(klass="WrongSource")]))
    with pytest.raises(ValueError, match="another source"):
        wrong.decide(stamp(3), view(3))
    flipping = host(roles, document(strategies=[strategy(klass="FlippingTop")]))
    assert [a for a, _ in flipping.decide(stamp(3), view(3))] == list(SYMBOLS[1::-1])
    with pytest.raises(ValueError, match="same instant"):
        flipping.decide(stamp(3), view(3))
    assert flipping.decide(stamp(4), view(4))  # a later review may change the content


def test_snapshot_guards_reject_rank_only_changes_and_backdating(roles):
    ranks = host(roles, document(strategies=[strategy(klass="RankFlipTop")]))
    first = ranks.decide(stamp(3), view(3))
    with pytest.raises(ValueError, match="same instant"):
        ranks.decide(stamp(3), view(3))
    assert [a for a, _ in first] == list(SYMBOLS[1::-1]) and len(ranks.trace) == 1
    older = host(roles, document(strategies=[strategy(klass="BackdatingTop")]))
    older.decide(stamp(3), view(3))
    with pytest.raises(ValueError, match="older"):
        older.decide(stamp(4), view(4))


def test_each_account_gets_its_own_role_instances(roles):
    roles[0].CountingInverse.constructed = 0
    config = validate_batch_config(
        document(
            signal_generators=[
                {
                    "id": "score",
                    "klass": "CountingPassthrough",
                    "factors": ["trend"],
                    "instruments": list(SYMBOLS),
                }
            ],
            portfolios=[
                {"id": "p", "klass": "CountingInverse", "params": {"factor": "risk"}},
                {"id": "q", "klass": "CountingInverse", "params": {"factor": "risk"}},
            ],
            accounts=[
                {"id": "main", "initial_capital": 1000, "lot_size": 100},
                {"id": "other", "initial_capital": 1000, "lot_size": 100},
            ],
            strategies=[strategy(), strategy(id="second", portfolio="q", accounts=["other"])],
        )
    )
    hosts = build_decision_hosts(config, decision_registries(roles))
    # Every host still constructs every declared role so an unbound class fails before
    # data; the bound roles are then private to that account.
    assert sorted(hosts) == ["decision", "second"]
    assert roles[0].CountingInverse.constructed == 2 * len(config.portfolios)
    first, second = hosts["decision"], hosts["second"]
    # Every registered role is constructed per account: no shared factor, generator
    # or portfolio instance can carry one account's state into another.
    assert first._portfolio is not second._portfolio
    assert first._generator is not second._generator
    assert all(first._factors[key][0] is not second._factors[key][0] for key in first._factors)
    for built in (first, second):
        built.plan(SESSIONS[FIRST_REPLAY:], SESSIONS[:FIRST_REPLAY])
    assert list(first.decide(stamp(3), view(3)))
    assert first._generator.calls == 1 and second._generator.calls == 0
    assert len(first.trace) == 1 and second.trace == []
    roles[0].CountingInverse.constructed = 0
    build_decision_host(config, config.strategies[0], decision_registries(roles))
    assert roles[0].CountingInverse.constructed == len(config.portfolios)


def test_selected_instrument_without_a_risk_value_fails_explicitly(roles):
    built = host(
        roles,
        document(
            factors=[
                document()["factors"][0],
                {"id": "risk", "klass": "Fragile", "params": {}, "instruments": list(SYMBOLS)},
            ]
        ),
    )
    with pytest.raises(ValueError, match="risk factor"):
        built.decide(stamp(5), view(5))
    assert built.trace == []


# Configuration and registration checks that never construct an Alpha role.


def legacy(**changes):
    doc = document()
    legacy_doc = {
        k: v
        for k, v in doc.items()
        if k not in ("decision_path", "mode", "timezone", "signal_generators")
    }
    legacy_doc["portfolios"] = [{"id": "p", "klass": "EqualNotional"}]
    legacy_doc["factors"] = [
        {k: v for k, v in factor.items() if k not in ("instruments", "subscriptions")}
        for factor in doc["factors"]
    ]
    legacy_doc["strategies"] = [
        {
            k: v
            for k, v in strategy().items()
            if k not in ("signals", "instruments", "subscriptions")
        }
    ]
    legacy_doc["accounts"] = [{"id": "main", "initial_capital": 1000}]
    legacy_doc.update(changes)
    return legacy_doc


def test_ordinary_path_rejects_every_composed_field():
    dumped = validate_batch_config(legacy()).model_dump(mode="json")
    assert not {"decision_path", "mode", "timezone", "signal_generators"} & dumped.keys()
    assert all(
        not {"signals", "instruments", "subscriptions"} & entry.keys()
        for entry in dumped["strategies"]
    )
    assert all(not {"instruments", "subscriptions"} & factor.keys() for factor in dumped["factors"])
    assert all("subscriptions" not in p and "lot_size" not in p for p in dumped["portfolios"])
    assert all("lot_size" not in a for a in dumped["accounts"])
    for empty in (
        {"decision_path": None},
        {"mode": None},
        {"timezone": None},
        {"signal_generators": []},
    ):
        with pytest.raises(ConfigError, match="decision_path"):
            validate_batch_config(legacy(**empty))
    with pytest.raises(ConfigError, match="decision_path"):
        validate_batch_config(legacy(strategies=[{**legacy()["strategies"][0], "signals": []}]))
    with pytest.raises(ConfigError, match="decision_path"):
        validate_batch_config(
            legacy(accounts=[{"id": "main", "initial_capital": 1000, "lot_size": None}])
        )
    with pytest.raises(ConfigError, match="declared account"):
        validate_batch_config(document(strategies=[strategy(accounts=["ghost"])]))
    with pytest.raises(ConfigError, match="signal generators"):
        validate_batch_config(legacy(signal_generators=document()["signal_generators"]))
    with pytest.raises(ConfigError, match="mode and timezone"):
        validate_batch_config(legacy(mode="event"))
    with pytest.raises(ConfigError, match="mode and timezone"):
        validate_batch_config(legacy(timezone="UTC"))
    with pytest.raises(ConfigError, match="strategy signals"):
        validate_batch_config(legacy(strategies=[strategy()]))
    with pytest.raises(ConfigError, match="factor instruments"):
        validate_batch_config(legacy(factors=[document()["factors"][0]]))
    with pytest.raises(ConfigError, match="portfolio subscriptions"):
        validate_batch_config(
            legacy(
                portfolios=[
                    {"id": "p", "klass": "EqualNotional", "subscriptions": [{"event": "snapshot"}]}
                ]
            )
        )
    with pytest.raises(ConfigError, match="lot_size"):
        validate_batch_config(
            legacy(accounts=[{"id": "main", "initial_capital": 1000, "lot_size": 100}])
        )
    with pytest.raises(ConfigError, match="decision_path"):
        validate_batch_config(
            legacy(
                strategies=[{**legacy()["strategies"][0], "auxiliary_signals": {"score": [EXTRA]}}]
            )
        )
    with pytest.raises(ConfigError, match="decision_path"):
        validate_batch_config(legacy(factors=[{**legacy()["factors"][0], "sampling": "month_end"}]))


def test_unbound_composed_shapes_are_rejected_before_plugins():
    with pytest.raises(NotImplementedError, match="Event"):
        validate_batch_config(document(mode="hybrid"))
    with pytest.raises(NotImplementedError, match="one composed portfolio"):
        validate_batch_config(document(strategies=[strategy(), strategy(id="again")]))
    with pytest.raises(NotImplementedError, match="one account"):
        validate_batch_config(
            document(
                strategies=[strategy(), strategy(id="again", portfolio="other")],
                portfolios=[
                    {"id": "p", "klass": "Inverse", "params": {"factor": "risk"}},
                    {"id": "other", "klass": "Equal"},
                ],
            )
        )
    with pytest.raises(ConfigError, match="timezone"):
        validate_batch_config(document(timezone="Mars/Olympus"))
    with pytest.raises(ConfigError, match="timezone"):
        validate_batch_config(document(timezone=None))
    with pytest.raises(ConfigError, match="exactly one clock"):
        validate_batch_config(document(strategies=[strategy(subscriptions=[])]))
    with pytest.raises(ConfigError, match="exactly one clock"):
        validate_batch_config(
            document(
                strategies=[
                    strategy(
                        subscriptions=[
                            {"event": "clock", "schedule": "session_close", "every_sessions": 1},
                            {"event": "clock", "schedule": "session_close", "every_sessions": 2},
                        ]
                    )
                ]
            )
        )
    with pytest.raises(ConfigError, match="lot_size"):
        validate_batch_config(document(accounts=[{"id": "main", "initial_capital": 1000}]))
    with pytest.raises(Exception, match="lot_size"):
        validate_batch_config(
            document(accounts=[{"id": "main", "initial_capital": 1000, "lot_size": True}])
        )
    with pytest.raises(ConfigError, match="outside the universe"):
        validate_batch_config(
            document(
                factors=[
                    {**document()["factors"][0], "instruments": ["NYSE.X"]},
                    document()["factors"][1],
                ]
            )
        )
    with pytest.raises(ConfigError, match="exceed their factor"):
        validate_batch_config(
            document(
                signal_generators=[
                    {
                        "id": "score",
                        "klass": "Passthrough",
                        "factors": ["trend"],
                        "instruments": [EXTRA, *SYMBOLS],
                    }
                ]
            )
        )
    with pytest.raises(ConfigError, match="cover the strategy"):
        validate_batch_config(document(strategies=[strategy(instruments=[EXTRA, *SYMBOLS])]))
    with pytest.raises(ConfigError, match="reference"):
        validate_batch_config(document(factors=[]))
    with pytest.raises(ConfigError, match="reference"):
        validate_batch_config(document(strategies=[strategy(signals=["missing"])]))
    with pytest.raises(ConfigError, match="snapshots"):
        validate_batch_config(
            document(
                portfolios=[
                    {
                        "id": "p",
                        "klass": "Inverse",
                        "params": {"factor": "risk"},
                        "subscriptions": [{"event": "snapshot"}, {"event": "snapshot"}],
                    }
                ]
            )
        )
    with pytest.raises(ConfigError, match="bar subscription"):
        validate_batch_config(
            document(
                factors=[
                    {
                        **document()["factors"][0],
                        "subscriptions": [{"event": "bar", "instruments": list(SYMBOLS)}],
                    },
                    document()["factors"][1],
                ]
            )
        )
    with pytest.raises(ConfigError, match="daily universe"):
        validate_batch_config(document(universe=None))


def _module(name, **exports):
    module = ModuleType(name)
    for key, value in exports.items():
        setattr(module, key, value)
    return module


def test_plugin_roles_are_admitted_only_on_their_decision_path(monkeypatch):
    class Role:
        pass

    generator = _module("generator_plugin", SIGNAL_GENERATORS={"Passthrough": Role})
    portfolio = _module("portfolio_plugin", PORTFOLIOS={"Equal": Role})
    legacy = _module("legacy_plugin", STRATEGIES={"Example": Role}, PORTFOLIOS={"Legacy": Role})
    for module in (generator, portfolio, legacy):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(BatchError, match="decision_path"):
        _load_plugins(["generator_plugin"])
    with pytest.raises(BatchError, match="decision_path"):
        _load_plugins(["portfolio_plugin"])
    modules, strategies = _load_plugins(["legacy_plugin"])
    assert strategies == {"Example": Role} and modules == [legacy]
    modules, strategies = _load_plugins(
        ["generator_plugin", "portfolio_plugin", "legacy_plugin"], composed=True
    )
    assert strategies == {"Example": Role} and modules == [generator, portfolio, legacy]
    registries = decision_registries(modules)
    assert registries["SIGNAL_GENERATORS"]["Passthrough"] is Role
    assert registries["PORTFOLIOS"]["Legacy"] is Role
    duplicate = _module("duplicate_plugin", PORTFOLIOS={"Legacy": Role})
    monkeypatch.setitem(sys.modules, "duplicate_plugin", duplicate)
    with pytest.raises(BatchError, match="duplicate plugin registration"):
        _load_plugins(["legacy_plugin", "duplicate_plugin"], composed=True)
    empty = _module("empty_plugin", SIGNAL_GENERATORS={})
    monkeypatch.setitem(sys.modules, "empty_plugin", empty)
    with pytest.raises(BatchError, match="empty SIGNAL_GENERATORS"):
        _load_plugins(["empty_plugin"], composed=True)
    invalid = _module("invalid_plugin", SIGNAL_GENERATORS={"Bad": 1})
    monkeypatch.setitem(sys.modules, "invalid_plugin", invalid)
    with pytest.raises(BatchError, match="invalid or duplicate SIGNAL_GENERATORS"):
        _load_plugins(["invalid_plugin"], composed=True)
    with pytest.raises(ConfigError, match="duplicate FACTORS"):
        decision_registries([_module("shadow_plugin", FACTORS={"Momentum": Role})])


# The real candidate roles behind the same host.


@pytest.mark.parametrize("portfolio", ["Equal", "Inverse"])
def test_real_alpha_roles_reach_the_same_ordered_targets(candidate, portfolio):
    params = {"gross": 1.0} if portfolio == "Equal" else {"gross": 1.0, "factor": "risk"}
    klass = "EqualWeight" if portfolio == "Equal" else "InverseVolatility"
    built = host([], real_alpha(portfolios=[{"id": "p", "klass": klass, "params": params}]))
    assert (built._strategy.factor, built._strategy.rebalance_interval) == ("trend", 1)
    results = decide_all(built)
    assert [approx(targets) for targets in results] == [list(t) for t in EXPECTED[portfolio]]


@pytest.mark.parametrize("fault", ["skipped", "overwritten", "none"])
def test_real_allocation_faults_are_detectable(candidate, monkeypatch, fault):
    from joseph_alpha import components

    def skipped(self, selected, vols):
        return components.equal_weight(selected)

    def overwritten(self, snapshots, *, as_of, universe, risk=None):
        components.ComposedPortfolio.compose(
            self, snapshots, as_of=as_of, universe=universe, risk=risk
        )
        return components.EqualWeight(gross=self.gross).compose(
            snapshots, as_of=as_of, universe=universe, risk=risk
        )

    if fault == "skipped":
        monkeypatch.setattr(components.InverseVolatility, "allocate", skipped)
    elif fault == "overwritten":
        monkeypatch.setattr(components.InverseVolatility, "compose", overwritten)
    built = host(
        [],
        real_alpha(
            portfolios=[
                {
                    "id": "p",
                    "klass": "InverseVolatility",
                    "params": {"gross": 1.0, "factor": "risk"},
                }
            ]
        ),
    )
    results = decide_all(built, [3, 5])
    if fault == "none":
        assert list(results[0]) == approx(EXPECTED["Inverse"][1])
        assert list(results[1]) == approx(EXPECTED["Inverse"][3])
    else:
        assert list(results[0]) != approx(EXPECTED["Inverse"][1])
        assert list(results[1]) != approx(EXPECTED["Inverse"][3])
        assert dict(results[0]) == pytest.approx({SYMBOLS[1]: 0.5, SYMBOLS[0]: 0.5})


def test_real_strategy_breaks_ties_by_declared_order(candidate):
    order = [SYMBOLS[1], SYMBOLS[0]]
    doc = real_alpha(
        strategies=[strategy(klass="TopK", params={"k": 1, "threshold": 0.0}, instruments=order)],
        factors=[
            {"id": "trend", "klass": "Momentum", "params": {"lookback": 2}, "instruments": order},
            {"id": "risk", "klass": "Volatility", "params": {"lookback": 2}, "instruments": order},
        ],
        signal_generators=[
            {"id": "score", "klass": "ReturnScore", "factors": ["trend"], "instruments": order}
        ],
        universe=[{"symbol": s, "name": s} for s in order],
    )
    tied = {s: (100, 100, 100, 110) for s in order}
    assert host([], doc).decide(stamp(3), view(3, symbols=order, closes=tied)) == [
        (SYMBOLS[1], 1.0)
    ]


def _cli_config(tmp_path, monkeypatch, doc):
    """Write the ordinary CLI fixture over synthetic daily bars and return its path."""
    build = env_builder(tmp_path, monkeypatch)
    import batch_fixture

    provider = batch_fixture.FixtureProvider
    monkeypatch.setattr(
        provider,
        "capabilities",
        (
            *provider.capabilities,
            CapabilityDeclaration(
                capability_id="spot-bar",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    monkeypatch.setattr(
        provider,
        "validate_daily_universe",
        staticmethod(lambda config: [i["symbol"] for i in config["universe"]] == list(SYMBOLS)),
        raising=False,
    )
    if "joseph_dal_cnequity" in doc["plugins"]:

        class DailyFixture(provider):
            provider_id = "cnequity_daily"

        class CalendarFixture(provider):
            provider_id = "cnequity_calendar"

        module = ModuleType("joseph_dal_cnequity")
        module.DAL_PROVIDERS = {
            "cnequity_daily": DailyFixture,
            "cnequity_calendar": CalendarFixture,
        }
        monkeypatch.setitem(sys.modules, module.__name__, module)
    days = set(trading_days(first="2024-11-04", last="2024-12-05"))
    calendar = [
        {
            "day": (date(2024, 11, 4) + timedelta(days=n)).isoformat(),
            "subject": None,
            "timestamp": local((date(2024, 11, 4) + timedelta(days=n)).isoformat(), "00:00"),
            "is_trading": (date(2024, 11, 4) + timedelta(days=n)).isoformat() in days,
        }
        for n in range(32)
    ]
    # Raw provider rows never carry an adjusted close: the executor produces it.
    raw = [
        {key: value for key, value in bar(i, symbol).items() if key != "adj_close"}
        for i in range(len(SESSIONS))
        for symbol in SYMBOLS
    ]
    assert all("adj_close" not in row for row in raw)
    data = {
        "trading-calendar": calendar,
        "spot-bar": [
            {**row, "asset_type": "ETF", "tradable": True, "split": 1, "dividend": 0} for row in raw
        ],
    }
    path = build(data, sources={key: ["fixture"] for key in data})
    path.write_text(yaml.safe_dump(doc))
    return path


def _cli_round_trip(tmp_path, monkeypatch, doc):
    """Run the installed command's ordinary entry over synthetic daily bars."""
    path = _cli_config(tmp_path, monkeypatch, doc)
    seen = []
    original = build_decision_hosts

    def spy(config, registries):
        built = original(config, registries)
        seen.extend(built.values())
        return built

    monkeypatch.setattr("joseph_mini.batch.build_decision_hosts", spy)
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 0
    replay = [day.isoformat() for day in SESSIONS[FIRST_REPLAY:]]
    decisions = read_results(tmp_path / "out").instances["decision"].tables["decisions"].to_pylist()
    if not doc["factors"]:
        assert seen[0].lookback_sessions == 0
        assert seen[0].warmup_sessions == 0
        assert seen[0].trace
        assert all(row["signal"] is None for row in seen[0].trace)
        assert any(row["weight"] > 0 for row in decisions)
        return decisions
    reviews = [day.isoformat() for day in SESSIONS[FIRST_REPLAY - 1 : -1]]
    assert {(str(r["trading_date"]), str(r["execution_date"])) for r in decisions} == {
        (review, review) for review in reviews
    }
    weights = {(str(r["execution_date"]), r["symbol"]): r["weight"] for r in decisions}
    assert len(seen) == 1 and len(seen[0].trace) == 6
    # The selections are non-empty with the exact weights of the table below.
    assert {day for (day, _), weight in weights.items() if weight > 0} == set(replay[:-2])
    assert approx(seen[0].trace[3]["targets"]) == [
        (SYMBOLS[1], 0.0),
        (SYMBOLS[0], 4 * NINTH),
        (SYMBOLS[2], 5 * NINTH),
    ]
    assert weights[(replay[2], SYMBOLS[0])] == pytest.approx(4 * NINTH, abs=1e-12)
    assert weights[(replay[2], SYMBOLS[2])] == pytest.approx(5 * NINTH, abs=1e-12)
    assert weights[(replay[0], SYMBOLS[1])] == pytest.approx(THIRD, abs=1e-12)
    assert weights[(replay[4], SYMBOLS[0])] == 0.0
    return weights


def test_cli_runs_registered_composed_roles_through_the_engine(roles, tmp_path, monkeypatch):
    replay = [day.isoformat() for day in SESSIONS[FIRST_REPLAY:]]
    weights = _cli_round_trip(
        tmp_path,
        monkeypatch,
        document(
            start=replay[0],
            end=replay[-1],
            plugins=["batch_fixture", "composed_roles"],
            universe=[{"symbol": s, "name": s} for s in SYMBOLS],
        ),
    )
    # Retirements are explicit zero weights in the published decision table.
    assert weights[(replay[2], SYMBOLS[1])] == 0.0
    decision_days = [day.isoformat() for day in SESSIONS[FIRST_REPLAY - 1 : -1]]
    assert sorted(weights) == sorted((day, symbol) for day in decision_days for symbol in SYMBOLS)


def test_cli_reaches_the_real_composed_roles_and_publishes_targets(
    candidate, tmp_path, monkeypatch
):
    replay = [day.isoformat() for day in SESSIONS[FIRST_REPLAY:]]
    _cli_round_trip(
        tmp_path,
        monkeypatch,
        real_alpha(
            start=replay[0],
            end=replay[-1],
            plugins=["batch_fixture"],
            portfolios=[
                {
                    "id": "p",
                    "klass": "InverseVolatility",
                    "params": {"gross": 1.0, "factor": "risk"},
                }
            ],
            universe=[{"symbol": s, "name": s} for s in SYMBOLS],
        ),
    )


# A registered portfolio that leaves the mounted intents must be refused before any
# state, mapping, sizing or order: the host owns that boundary for every plugin.

TAMPER_MODULE = """
from datetime import timedelta
from types import SimpleNamespace

from joseph_alpha.composition import (
    Contribution,
    LogicalTarget,
    PortfolioDecision,
    compose_decision,
)
from joseph_alpha.components import EqualWeight


def _single(as_of, gross, asset, contributions):
    return PortfolioDecision(as_of, gross, (LogicalTarget(1, asset, gross, contributions),))


class AddUnselected(EqualWeight):
    def compose(self, snapshots, *, as_of, universe, risk=None):
        decision = super().compose(snapshots, as_of=as_of, universe=universe, risk=risk)
        if not decision.targets:
            return decision
        selected = {target.asset for target in decision.targets}
        extra = next((asset for asset in universe if asset not in selected), None)
        if extra is None:
            return decision
        return _single(as_of, decision.gross, extra, (Contribution("decision", 1, 1, 1.0),))


class FutureDecision(EqualWeight):
    def compose(self, snapshots, *, as_of, universe, risk=None):
        decision = super().compose(snapshots, as_of=as_of, universe=universe, risk=risk)
        if not decision.targets:
            return decision
        (top,) = decision.targets[:1]
        return _single(as_of + timedelta(days=1), decision.gross, top.asset, top.contributions)


class ForgedSource(EqualWeight):
    def compose(self, snapshots, *, as_of, universe, risk=None):
        decision = super().compose(snapshots, as_of=as_of, universe=universe, risk=risk)
        if not decision.targets:
            return decision
        (top,) = decision.targets[:1]
        return _single(as_of, decision.gross, top.asset, (Contribution("ghost", 1, 1, 1.0),))


class OutsideScope(EqualWeight):
    def compose(self, snapshots, *, as_of, universe, risk=None):
        decision = super().compose(snapshots, as_of=as_of, universe=universe, risk=risk)
        if not decision.targets:
            return decision
        return _single(as_of, decision.gross, "NYSE_ARCA.D", (Contribution("decision", 1, 1, 1.0),))


class FlippedDirection(EqualWeight):
    def compose(self, snapshots, *, as_of, universe, risk=None):
        decision = super().compose(snapshots, as_of=as_of, universe=universe, risk=risk)
        return PortfolioDecision(as_of, decision.gross, tuple(
            LogicalTarget(t.rank, t.asset, -t.weight, tuple(
                Contribution(c.source, c.rank, -c.direction, c.strength) for c in t.contributions
            )) for t in decision.targets
        ))


class DoubledGross(EqualWeight):
    def compose(self, snapshots, *, as_of, universe, risk=None):
        decision = super().compose(snapshots, as_of=as_of, universe=universe, risk=risk)
        if not decision.targets:
            return decision
        return PortfolioDecision(as_of, 2 * decision.gross, tuple(
            LogicalTarget(t.rank, t.asset, 2 * t.weight, t.contributions) for t in decision.targets
        ))


class InflatedGross(EqualWeight):
    def compose(self, snapshots, *, as_of, universe, risk=None):
        decision = super().compose(snapshots, as_of=as_of, universe=universe, risk=risk)
        if not decision.targets:
            return decision
        return PortfolioDecision(as_of, 2 * decision.gross, decision.targets, decision.gross)


class MutatingGross(EqualWeight):
    def compose(self, snapshots, *, as_of, universe, risk=None):
        if snapshots and any(s.intents for s in snapshots.values()):
            self.gross *= 2
        return super().compose(snapshots, as_of=as_of, universe=universe, risk=risk)


class UnboundGross(EqualWeight):
    def __init__(self, gross=1.0, **params):
        pass  # accepts the configured gross but keeps no budget attribute

    def compose(self, snapshots, *, as_of, universe, risk=None):
        return compose_decision(
            self.allocate, snapshots, as_of=as_of, universe=universe, risk=risk, gross=2.0
        )


class IllegalGross(EqualWeight):
    def __init__(self, gross=1.0, **params):
        self.gross = -1.0

    def compose(self, snapshots, *, as_of, universe, risk=None):
        return compose_decision(
            self.allocate, snapshots, as_of=as_of, universe=universe, risk=risk, gross=2.0
        )


class OverBudget(EqualWeight):
    def compose(self, snapshots, *, as_of, universe, risk=None):
        decision = super().compose(snapshots, as_of=as_of, universe=universe, risk=risk)
        return SimpleNamespace(
            as_of=decision.as_of, gross=decision.gross,
            targets=[SimpleNamespace(rank=t.rank, asset=t.asset, weight=2 * t.weight)
                     for t in decision.targets],
        )


class ZeroWeight(EqualWeight):
    def compose(self, snapshots, *, as_of, universe, risk=None):
        decision = super().compose(snapshots, as_of=as_of, universe=universe, risk=risk)
        return SimpleNamespace(
            as_of=decision.as_of, gross=decision.gross,
            targets=[SimpleNamespace(rank=t.rank, asset=t.asset, weight=0.0)
                     for t in decision.targets],
        )


PORTFOLIOS = {"AddUnselected": AddUnselected, "FutureDecision": FutureDecision,
              "ForgedSource": ForgedSource, "OutsideScope": OutsideScope,
              "FlippedDirection": FlippedDirection, "DoubledGross": DoubledGross,
              "InflatedGross": InflatedGross, "MutatingGross": MutatingGross,
              "UnboundGross": UnboundGross, "IllegalGross": IllegalGross,
              "OverBudget": OverBudget, "ZeroWeight": ZeroWeight}
"""

# Every tamper keeps the real candidate TopK, ReturnScore, Momentum and Volatility
# roles; only the registered portfolio leaves the published intents. With 1000 cash
# and one-share lots, the unselected C and the misattributed B would cost 9 and 8
# shares at the execution close. The gross cases cover a doubled budget, an inflated
# declaration, a plugin mutating its own gross after compose, and a duck-typed
# over-allocation; the budget is the one bound when the portfolio was constructed.
TAMPERS = {
    "AddUnselected": "no strategy selected",
    "FutureDecision": "as_of does not match",
    "ForgedSource": "no such intent",
    "OutsideScope": "outside the authorized scope",
    "FlippedDirection": "direction",
    "DoubledGross": "changed its declared gross",
    "InflatedGross": "changed its declared gross",
    "MutatingGross": "changed its declared gross",
    "OverBudget": "exceeded its declared gross",
    "ZeroWeight": "nonzero",
}
FUNDED = {
    "start": SESSIONS[FIRST_REPLAY].isoformat(),
    "end": SESSIONS[-1].isoformat(),
    "plugins": ["batch_fixture", "tamper"],
    "universe": [{"symbol": s, "name": s} for s in SYMBOLS],
    "accounts": [{"id": "main", "initial_capital": 1000, "lot_size": 1}],
}


def _tampered(tmp_path, monkeypatch, klass, **overrides):
    (tmp_path / "tamper.py").write_text(TAMPER_MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "tamper", raising=False)
    return real_alpha(
        portfolios=[{"id": "p", "klass": f"tamper.{klass}", "params": {"gross": 1.0}}],
        **overrides,
    )


def _fills(published):
    return [
        (str(row["trading_date"]), row["symbol"], row["fill_quantity"])
        for row in published.instances["decision"].tables["fills"].to_pylist()
    ]


@pytest.mark.parametrize("klass", sorted(TAMPERS))
def test_real_candidate_refuses_a_portfolio_that_leaves_the_intents(
    candidate, tmp_path, monkeypatch, klass
):
    doc = _tampered(tmp_path, monkeypatch, klass)
    built = host(_load_plugins(["tamper"], composed=True)[0], doc)
    # The empty first review commits an empty snapshot; the tampered second one must
    # leave that snapshot, the holdings and the trace exactly as they were.
    assert built.decide(stamp(2), view(2)) == []
    with pytest.raises(ValueError, match=TAMPERS[klass]):
        built.decide(stamp(3), view(3))
    assert len(built.trace) == 1 and built._held == {}
    assert not built._snapshots["decision"].intents


# UnboundGross keeps no gross attribute and IllegalGross stores -1.0 although both
# are configured with gross = 1.0; each declares 2.0 from its first review on. The
# configured budget is the one bound, so every review is refused and nothing commits.
@pytest.mark.parametrize("klass", ["UnboundGross", "IllegalGross"])
def test_real_candidate_binds_the_configured_gross_over_the_instance(
    candidate, tmp_path, monkeypatch, klass
):
    doc = _tampered(tmp_path, monkeypatch, klass)
    built = host(_load_plugins(["tamper"], composed=True)[0], doc)
    assert built._gross == 1.0
    for index in (2, 3):
        with pytest.raises(ValueError, match="changed its declared gross"):
            built.decide(stamp(index), view(index))
        assert built.trace == [] and built._held == {} and built._snapshots == {}


@pytest.mark.parametrize(
    "klass, reviews",
    [("AddUnselected", 1), ("FutureDecision", 1), ("ForgedSource", 1), ("UnboundGross", 0)],
)
def test_cli_refuses_a_tampered_portfolio_before_any_order(
    candidate, tmp_path, monkeypatch, klass, reviews
):
    from joseph_trading_gw_bar import BarGateway

    from joseph_mini.trading.sizing import WholeLots

    path = _cli_config(tmp_path, monkeypatch, _tampered(tmp_path, monkeypatch, klass, **FUNDED))
    seen, sized, submitted = [], [], []
    original = build_decision_hosts

    def spy(config, registries):
        built = original(config, registries)
        seen.extend(built.values())
        return built

    monkeypatch.setattr("joseph_mini.batch.build_decision_hosts", spy)
    size, submit = WholeLots.size, BarGateway.submit

    def record_size(self, targets, *args, **kwargs):
        sized.append([(target.symbol, target.weight) for target in targets])
        return size(self, targets, *args, **kwargs)

    def record(self, command):
        submitted.append((command.symbol, command.quantity))
        return submit(self, command)

    monkeypatch.setattr(WholeLots, "size", record_size)
    monkeypatch.setattr(BarGateway, "submit", record)
    out = tmp_path / "out"
    code = main(["batch", "--path-config", str(path), "--dir-output", str(out)])
    fills = _fills(read_results(out)) if code == 0 else []
    # A valid warmup review may size exactly one all-zero basket; the tampered
    # review never reaches sizing, the gateway or a published result.
    expected_sizes = [[(symbol, 0.0) for symbol in SYMBOLS]] if reviews else []
    assert sized == expected_sizes
    assert code == 1 and not submitted and not fills
    assert not (out / "manifest.json").exists()
    # The refusal came before any state: only the reviews before the tampered one
    # remain, and an unbound gross declares another budget from its first review.
    (built,) = seen
    assert len(built.trace) == reviews and built._held == {}
    assert all(not current.intents for current in built._snapshots.values())


def test_cli_keeps_a_legitimate_rebalance_and_its_explicit_exit(candidate, tmp_path, monkeypatch):
    path = _cli_config(
        tmp_path,
        monkeypatch,
        real_alpha(
            portfolios=[{"id": "p", "klass": "EqualWeight", "params": {"gross": 1.0}}],
            **{**FUNDED, "plugins": ["batch_fixture"]},
        ),
    )
    replay = [day.isoformat() for day in SESSIONS[FIRST_REPLAY:]]
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 0
    published = read_results(tmp_path / "out")
    decisions = published.instances["decision"].tables["decisions"].to_pylist()
    weights = {(str(r["execution_date"]), r["symbol"]): r["weight"] for r in decisions}
    # B is bought with the first selection, loses its momentum at the fourth review and
    # leaves through an explicit zero target that the same close executes as a sale.
    assert weights[(replay[0], SYMBOLS[1])] == pytest.approx(0.5)
    assert weights[(replay[2], SYMBOLS[1])] == 0.0
    assert weights[(replay[2], SYMBOLS[0])] > 0 and weights[(replay[2], SYMBOLS[2])] > 0
    assert (replay[0], SYMBOLS[1], 4.0) in _fills(published)
    assert any(day == replay[2] and symbol == SYMBOLS[1] for day, symbol, _ in _fills(published))


# The budget the host enforces is bound once when the portfolio is constructed: the
# declared parameter when there is one, else the constructed default. A plugin that
# keeps no gross attribute, stores an illegal one or ignores the declaration spends
# against that bound, and a value that cannot be bound fails before any data.


@pytest.mark.parametrize("klass", ["UnboundGross", "IllegalGross"])
def test_configured_gross_binds_over_a_missing_or_illegal_instance_attribute(roles, klass):
    built = host(
        roles, document(portfolios=[{"id": "p", "klass": klass, "params": {"gross": 1.0}}])
    )
    assert built._gross == 1.0
    for index in (2, 3):
        with pytest.raises(ValueError, match="changed its declared gross"):
            built.decide(stamp(index), view(index))
        assert built.trace == [] and built._held == {} and built._snapshots == {}


def test_configured_gross_binds_over_the_constructed_default(roles):
    built = host(
        roles, document(portfolios=[{"id": "p", "klass": "FixedGross", "params": {"gross": 1.0}}])
    )
    assert built._gross == 1.0
    with pytest.raises(ValueError, match="changed its declared gross"):
        built.decide(stamp(3), view(3))
    assert built.trace == [] and built._held == {}


@pytest.mark.parametrize(
    "params, bound",
    [({}, 0.5), ({"gross": 0.25}, 0.25), ({"gross": 1}, 1.0)],
)
def test_unconfigured_gross_binds_the_constructed_default(roles, params, bound):
    built = host(roles, document(portfolios=[{"id": "p", "klass": "HalfGross", "params": params}]))
    assert built._gross == bound
    targets = built.decide(stamp(3), view(3))
    assert targets and sum(abs(weight) for _, weight in targets) == pytest.approx(bound)


@pytest.mark.parametrize("gross", [True, "1", None, float("nan"), float("inf"), 0, -1.0])
def test_an_invalid_configured_gross_fails_before_any_data(roles, gross):
    with pytest.raises(ConfigError, match="positive finite gross"):
        host(
            roles, document(portfolios=[{"id": "p", "klass": "Equal", "params": {"gross": gross}}])
        )


@pytest.mark.parametrize("klass", ["UnboundGross", "IllegalGross"])
def test_an_unconfigured_gross_needs_a_legal_constructed_value(roles, klass):
    with pytest.raises(ConfigError, match="positive finite gross"):
        host(roles, document(portfolios=[{"id": "p", "klass": klass}]))


def test_signal_free_clock_and_required_signal(roles):
    doc = document(
        strategies=[
            strategy(klass="TestSelectAll", params={}, signals=[], instruments=list(SYMBOLS[:2]))
        ],
        portfolios=[{"id": "p", "klass": "Equal"}],
        factors=[],
        signal_generators=[],
    )
    built = host(roles, doc)
    assert built.lookback_sessions == 0
    assert built.decide(stamp(3), view(3)) == [(SYMBOLS[0], 0.5), (SYMBOLS[1], 0.5)]
    assert built.trace[-1]["signal"] is None
    doc["strategies"][0]["klass"] = "TopPositive"
    doc["strategies"][0]["params"] = {"k": 1, "threshold": 0.0}
    with pytest.raises(ConfigError, match="requires a signal"):
        host(roles, doc)


def test_scope_inheritance_and_empty_rejection(roles):
    doc = document(
        strategies=[strategy(klass="TestSelectAll", params={}, signals=[])],
        portfolios=[{"id": "p", "klass": "Equal"}],
        factors=[],
        signal_generators=[],
    )
    del doc["strategies"][0]["instruments"]
    built = host(roles, doc)
    assert built._instruments == (*SYMBOLS, EXTRA)
    doc["strategies"][0]["instruments"] = []
    with pytest.raises(ConfigError, match="instruments"):
        validate_batch_config(doc)


def test_missing_required_input_preserves_previous_intent(roles):
    built = host(roles, document(portfolios=[{"id": "p", "klass": "Equal"}]))
    assert built.decide(stamp(3), view(3))
    previous = built._snapshots.copy()
    rows = [bar(i, symbol) for i in (2, 3, 4) for symbol in SYMBOLS]
    rows[-1]["adj_close"] = None
    assert built.decide(stamp(4), window_view(rows, 4)) is None
    assert built._snapshots == previous
    assert built.missing_reviews[-1]["missing"][SYMBOLS[2]] == "adjusted close unavailable"


def test_signal_free_selection_uses_independent_risk(roles):
    built = host(
        roles,
        document(
            strategies=[
                strategy(
                    klass="TestSelectAll", params={}, signals=[], instruments=list(SYMBOLS[:2])
                )
            ],
            signal_generators=[],
            factors=[document()["factors"][1]],
        ),
    )
    weights = dict(built.decide(stamp(4), view(4)))
    assert set(weights) == set(SYMBOLS[:2])
    assert sum(weights.values()) == pytest.approx(1.0)
    assert built.trace[-1]["signal"] is None
    assert "risk" in built.trace[-1]["factors"]


def test_missing_observation_without_listing_evidence_does_not_publish(roles):
    built = host(roles, document(portfolios=[{"id": "p", "klass": "Equal"}]))
    assert built.decide(stamp(3), view(3))
    previous = built._snapshots.copy()
    rows = [bar(i, symbol) for i in (2, 3, 4) for symbol in SYMBOLS if symbol != SYMBOLS[2]]
    assert built.decide(stamp(4), window_view(rows, 4)) is None
    assert built._snapshots == previous
    assert built.missing_reviews[-1]["missing"][SYMBOLS[2]] == "adjusted close unavailable"


def test_single_listing_once_waits_then_fires_on_first_ready_review(roles):
    once = {
        "event": "clock",
        "schedule": "session_close",
        "every_sessions": 1,
        "once_when_ready": True,
    }
    doc = document(
        strategies=[
            strategy(
                klass="TestSelectAll", params={}, instruments=[SYMBOLS[2]], subscriptions=[once]
            )
        ],
        portfolios=[{"id": "p", "klass": "Equal"}],
    )
    built = host(roles, doc)
    built.bind_daily_eligibility({SYMBOLS[2]: SESSIONS[3]}, frozenset())
    assert built._universe == (SYMBOLS[2],)
    for index in (2, 3, 4):
        assert built.decide(stamp(index), view(index, first=3)) is None
        assert not built._fired
    assert built.decide(stamp(5), view(5, first=3)) == [(SYMBOLS[2], 1.0)]
    assert built._fired
    assert built.decide(stamp(6), view(6, first=3)) is None
    assert len([row for row in built.trace if row["targets"]]) == 1


def test_stale_signal_and_snapshot_never_replace_existing_intent(roles):
    built = host(roles, document(portfolios=[{"id": "p", "klass": "Equal"}]))
    assert built.decide(stamp(3), view(3))
    retained = built._snapshots.copy()
    original_generate = built._generator.generate

    def stale_signal(*args, **kwargs):
        result = original_generate(*args, **kwargs)
        result.as_of -= timedelta(days=1)
        return result

    built._generator.generate = stale_signal
    with pytest.raises(ValueError, match="signal as_of"):
        built.decide(stamp(4), view(4))
    assert built._snapshots == retained
    built._generator.generate = original_generate
    original_publish = built._strategy.publish

    def stale_snapshot(*args, **kwargs):
        result = original_publish(*args, **kwargs)
        result.as_of -= timedelta(hours=1)
        return result

    built._strategy.publish = stale_snapshot
    with pytest.raises(ValueError, match="snapshot as_of"):
        built.decide(stamp(4), view(4))
    assert built._snapshots == retained


def test_missing_interior_bar_is_not_individual_warmup(roles):
    built = host(roles, document(portfolios=[{"id": "p", "klass": "Equal"}]))
    built.bind_daily_eligibility({symbol: SESSIONS[0] for symbol in SYMBOLS}, frozenset())
    assert built.decide(stamp(3), view(3))
    retained = built._snapshots.copy()
    rows = [
        bar(i, symbol)
        for i in (2, 3, 4)
        for symbol in SYMBOLS
        if not (i == 3 and symbol == SYMBOLS[2])
    ]
    assert built.decide(stamp(4), window_view(rows, 4)) is None
    assert built._snapshots == retained
    assert built.missing_reviews[-1]["missing"][SYMBOLS[2]] == "adjusted close unavailable"


def test_signal_free_cli_reaches_ordinary_engine(roles, tmp_path, monkeypatch):
    replay = [day.isoformat() for day in SESSIONS[FIRST_REPLAY:]]
    doc = document(
        start=replay[0],
        end=replay[-1],
        plugins=["batch_fixture", "composed_roles"],
        universe=[{"symbol": s, "name": s} for s in SYMBOLS],
        strategies=[strategy(klass="TestSelectAll", params={}, signals=[])],
        factors=[],
        signal_generators=[],
        portfolios=[{"id": "p", "klass": "Equal"}],
    )
    _cli_round_trip(tmp_path, monkeypatch, doc)
    run_path = tmp_path / "out" / "run.json"
    original = json.loads(run_path.read_text())
    assert original["account_daily"]
    damaged = dict(original, account_daily=[])
    run_path.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="account_daily"):
        read_results(tmp_path / "out")
    damaged = json.loads(json.dumps(original))
    damaged["strategies"][0]["account"] = "wrong-owner"
    run_path.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="owner"):
        read_results(tmp_path / "out")


def test_score_bound_selection_keeps_zero_and_negative_in_declared_order(roles):
    order = [SYMBOLS[1], SYMBOLS[0], SYMBOLS[2]]
    built = host(
        roles,
        document(
            strategies=[strategy(klass="TestSelectAll", params={}, instruments=order)],
            portfolios=[{"id": "p", "klass": "Equal"}],
        ),
    )
    closes = {
        SYMBOLS[0]: [100] * 9,
        SYMBOLS[1]: [100, 100, 100, 90, 80, 80, 80, 80, 80],
        SYMBOLS[2]: [100] * 9,
    }
    targets = built.decide(stamp(4), view(4, closes=closes))
    assert [asset for asset, _ in targets] == order
    assert built.trace[-1]["signal"]["values"][SYMBOLS[1]] < 0
    assert built.trace[-1]["signal"]["values"][SYMBOLS[0]] == 0


def test_complete_empty_selection_retires_prior_contribution(roles):
    built = host(roles, document(portfolios=[{"id": "p", "klass": "Equal"}]))
    first = built.decide(stamp(3), view(3))
    assert first
    built._strategy.threshold = 100.0
    assert built.decide(stamp(4), view(4)) == [(asset, 0.0) for asset, _ in first]
    assert not built._snapshots["decision"].intents


def test_public_paths_and_schedule_match_legacy_review(roles):
    legacy_doc = document(portfolios=[{"id": "p", "klass": "Equal"}])
    explicit = document(
        factors=[
            {**factor, "klass": f"joseph_alpha.components.{factor['klass']}"}
            for factor in legacy_doc["factors"]
        ],
        signal_generators=[
            {**legacy_doc["signal_generators"][0], "klass": "composed_roles.Passthrough"}
        ],
        portfolios=[{"id": "p", "klass": "composed_roles.Equal"}],
        strategies=[
            {key: value for key, value in strategy().items() if key != "subscriptions"}
            | {
                "klass": "composed_roles.TopPositive",
                "schedule": {"at": "trading_day_close", "every_trading_days": 1},
            }
        ],
        trading_gateway={
            "klass": "joseph_trading_gw_bar.BarGateway",
            "params": {
                "participation": 1.0,
                "commission_bp": 0,
                "fill_timing": "same_close",
                "bar_class": "daily",
            },
        },
    )
    old, new = host(roles, legacy_doc), host(roles, explicit)
    assert old.review_days == new.review_days
    assert [old.decide(stamp(i), view(i)) for i in REVIEWS] == [
        new.decide(stamp(i), view(i)) for i in REVIEWS
    ]
    resolved = validate_batch_config(explicit)
    assert resolved.trading_gateway.klass == "joseph_trading_gw_bar.BarGateway"
    assert resolved.gateway == "NaiveBarGateway"
    assert resolved.strategies[0].klass == "composed_roles.TopPositive"


def test_schedule_once_and_conflicting_declarations(roles):
    entry = {key: value for key, value in strategy().items() if key != "subscriptions"}
    entry.update(
        instruments=[SYMBOLS[2]],
        schedule={"at": "trading_day_close", "every_trading_days": 1, "once_when_ready": True},
    )
    built = host(roles, document(strategies=[entry], portfolios=[{"id": "p", "klass": "Equal"}]))
    built.bind_daily_eligibility({symbol: SESSIONS[3] for symbol in SYMBOLS}, frozenset())
    for i in (2, 3, 4):
        assert built.decide(stamp(i), view(i, first=3)) is None
    assert built.decide(stamp(5), view(5, first=3)) == [(SYMBOLS[2], 1.0)]
    assert built.decide(stamp(6), view(6, first=3)) is None
    with pytest.raises(ConfigError, match="conflicts"):
        validate_batch_config(document(strategies=[entry | {"subscriptions": []}]))
    for schedule in (
        {"at": "trading_day_close", "every_trading_days": 0},
        {"at": "open", "every_trading_days": 5},
        {"at": "trading_day_close", "every_trading_days": True},
    ):
        with pytest.raises(ValueError):
            validate_batch_config(document(strategies=[entry | {"schedule": schedule}]))


@pytest.mark.parametrize(
    "role,name",
    [
        ("strategy", "other.TopPositive"),
        ("strategy", "composed_roles.Equal"),
        ("factor", "other.Momentum"),
        ("factor", "joseph_alpha.components.TopK"),
    ],
)
def test_public_class_requires_exact_registered_role_and_module(roles, role, name):
    doc = document()
    if role == "strategy":
        doc["strategies"][0]["klass"] = name
    else:
        doc["factors"][0]["klass"] = name
    with pytest.raises(ConfigError, match="registered"):
        host(roles, doc)


def test_separate_daily_and_calendar_provider_names_are_not_rewritten():
    doc = document(
        plugins=["joseph_dal_cnequity"],
        dal={
            "sources": {"spot-bar": ["cnequity_daily"], "trading-calendar": ["cnequity_calendar"]}
        },
    )
    parsed = validate_batch_config(doc)
    assert parsed.plugins == ["joseph_dal_cnequity"]
    assert parsed.dal.sources == {
        "spot-bar": ["cnequity_daily"],
        "trading-calendar": ["cnequity_calendar"],
    }


def test_candidate_public_role_paths_match_registered_short_names(candidate):
    old_doc = real_alpha()
    new_doc = document(
        factors=[
            {**factor, "klass": f"joseph_alpha.components.{factor['klass']}"}
            for factor in old_doc["factors"]
        ],
        signal_generators=[
            {**old_doc["signal_generators"][0], "klass": "joseph_alpha.signals.ReturnScore"}
        ],
        portfolios=[
            {"id": "p", "klass": "joseph_alpha.components.EqualWeight", "params": {"gross": 1.0}}
        ],
        strategies=[
            {
                key: value
                for key, value in old_doc["strategies"][0].items()
                if key != "subscriptions"
            }
            | {
                "klass": "joseph_alpha.components.TopK",
                "schedule": {"at": "trading_day_close", "every_trading_days": 1},
            }
        ],
    )
    previous, current = host([], old_doc), host([], new_doc)
    assert previous.review_days == current.review_days
    assert [previous.decide(stamp(i), view(i)) for i in REVIEWS] == [
        current.decide(stamp(i), view(i)) for i in REVIEWS
    ]
    new_doc["strategies"][0].update(klass="joseph_alpha.components.SelectAll", params={})
    new_doc["portfolios"][0].update(
        klass="joseph_alpha.components.InverseVolatility", params={"factor": "risk"}
    )
    inverse = host([], new_doc)
    assert inverse.decide(stamp(4), view(4))


def test_public_role_path_is_not_tied_to_specific_funds(roles):
    symbols = ("NYSE.ABC", "NYSE.DEF")
    doc = document(
        universe=[{"symbol": symbol, "name": symbol} for symbol in symbols],
        strategies=[strategy(klass="composed_roles.TopPositive", instruments=list(symbols))],
        factors=[
            {
                "id": "trend",
                "klass": "joseph_alpha.components.Momentum",
                "params": {"lookback": 2},
                "instruments": list(symbols),
            }
        ],
        signal_generators=[
            {
                "id": "score",
                "klass": "composed_roles.Passthrough",
                "factors": ["trend"],
                "instruments": list(symbols),
            }
        ],
        portfolios=[{"id": "p", "klass": "composed_roles.Equal"}],
    )
    built = host(roles, doc)
    closes = {symbols[0]: [100, 100, 100, 110, 120, 120, 120, 120, 120], symbols[1]: [100] * 9}
    rows = [
        {
            **bar(i, SYMBOLS[0]),
            "symbol": symbol,
            "subject": symbol,
            "close": closes[symbol][i],
            "adj_close": closes[symbol][i] / 100,
        }
        for i in (2, 3, 4)
        for symbol in symbols
    ]
    assert built.decide(stamp(4), window_view(rows, 4)) == [(symbols[0], 1.0)]


def test_gateway_rejects_same_class_name_from_unregistered_module():
    with pytest.raises(ConfigError, match="gateway"):
        validate_batch_config(
            document(
                trading_gateway={
                    "klass": "other.BarGateway",
                    "params": {
                        "participation": 1.0,
                        "commission_bp": 0,
                        "fill_timing": "same_close",
                        "bar_class": "daily",
                    },
                }
            )
        )


def test_public_gateway_path_must_match_registered_factory(monkeypatch):
    monkeypatch.setattr(
        "joseph_mini.batch_config.joseph_trading_gw.discover_gateways",
        lambda: {"NaiveBarGateway": object},
    )
    with pytest.raises(ConfigError, match="does not match"):
        validate_batch_config(
            document(
                trading_gateway={
                    "klass": "joseph_trading_gw_bar.BarGateway",
                    "params": {
                        "participation": 1.0,
                        "commission_bp": 0,
                        "fill_timing": "same_close",
                        "bar_class": "daily",
                    },
                }
            )
        )


def test_cli_full_paths_and_schedule_use_registered_candidate(candidate, tmp_path, monkeypatch):
    replay = [day.isoformat() for day in SESSIONS[FIRST_REPLAY:]]
    base = real_alpha()
    configured = document(
        start=replay[0],
        end=replay[-1],
        plugins=["joseph_dal_cnequity"],
        universe=[{"symbol": symbol, "name": symbol} for symbol in SYMBOLS],
        dal={
            "sources": {"spot-bar": ["cnequity_daily"], "trading-calendar": ["cnequity_calendar"]}
        },
        factors=[
            {key: value for key, value in factor.items() if key != "subscriptions"}
            | {"klass": f"joseph_alpha.components.{factor['klass']}"}
            for factor in base["factors"]
        ],
        signal_generators=[
            {**base["signal_generators"][0], "klass": "joseph_alpha.signals.ReturnScore"}
        ],
        portfolios=[
            {
                "id": "p",
                "klass": "joseph_alpha.components.InverseVolatility",
                "params": {"gross": 1.0, "factor": "risk"},
            }
        ],
        strategies=[
            {key: value for key, value in base["strategies"][0].items() if key != "subscriptions"}
            | {
                "klass": "joseph_alpha.components.TopK",
                "schedule": {"at": "trading_day_close", "every_trading_days": 1},
            }
        ],
        trading_gateway={
            "klass": "joseph_trading_gw_bar.BarGateway",
            "params": {
                "participation": 1.0,
                "commission_bp": 0,
                "fill_timing": "same_close",
                "bar_class": "daily",
            },
        },
    )
    _cli_round_trip(tmp_path, monkeypatch, configured)


def test_five_session_schedule_keeps_review_anchor(roles):
    original = strategy(
        subscriptions=[{"event": "clock", "schedule": "session_close", "every_sessions": 5}]
    )
    revised = {key: value for key, value in original.items() if key != "subscriptions"}
    revised["schedule"] = {"at": "trading_day_close", "every_trading_days": 5}
    old = host(roles, document(strategies=[original], portfolios=[{"id": "p", "klass": "Equal"}]))
    new = host(roles, document(strategies=[revised], portfolios=[{"id": "p", "klass": "Equal"}]))
    assert old.review_days == new.review_days == (SESSIONS[2], SESSIONS[7])
    assert [old.decide(stamp(i), view(i)) for i in (2, 7)] == [
        new.decide(stamp(i), view(i)) for i in (2, 7)
    ]


@pytest.mark.parametrize(
    "inputs", [[], None, ["close"], ["adj_close", "close"], ["adj_close", "adj_close"], "adj_close"]
)
def test_factor_rejects_invalid_explicit_inputs(inputs):
    from pydantic import ValidationError

    from joseph_mini.batch_config import FactorConfig

    with pytest.raises(ValidationError):
        FactorConfig.model_validate({"id": "f", "klass": "Momentum", "inputs": inputs})


def test_factor_input_binding_and_legacy_default():
    from joseph_mini.batch_config import FactorConfig

    explicit = FactorConfig.model_validate(
        {"id": "f", "klass": "Momentum", "inputs": ["adj_close"]}
    )
    legacy = FactorConfig.model_validate({"id": "f", "klass": "Momentum"})
    assert explicit.inputs == ["adj_close"]
    assert legacy.inputs is None
    assert "inputs" not in legacy.model_dump()


def test_explicit_adjusted_inputs_drive_the_same_factor_values(roles):
    doc = document()
    for factor in doc["factors"]:
        factor["inputs"] = ["adj_close"]
    built = host(roles, doc)
    rows = [{**bar(i, symbol), "close": 9999.0} for i in range(1, 4) for symbol in SYMBOLS]
    built.decide(stamp(3), window_view(rows, 3))
    assert built.trace[-1]["factors"]["trend"]["values"][SYMBOLS[1]] == pytest.approx(0.2)


def test_weight_owner_capability_is_checked_without_decision_timing(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from joseph_mini import batch_config

    class DirectOwner:
        features = ("bar",)
        batch_features = ("direct-quantity",)
        admitted_gateways = ("NaiveBarGateway",)

        def __init__(self, *, session, planner=None):
            pass

        def bind_batch_account(self, view):
            pass

        def unbind_batch_account(self):
            pass

    original = batch_config.discover_order_owners
    monkeypatch.setattr(
        batch_config, "discover_order_owners", lambda: {**original(), "direct": DirectOwner}
    )
    config = SimpleNamespace(
        order_owner="direct",
        execution="immediate",
        gateway="NaiveBarGateway",
        required_execution_features=(),
    )
    with pytest.raises(ConfigError, match="requires weight-target batch support"):
        batch_config.validate_execution_config(config, decision_timing=None, weights=True)
