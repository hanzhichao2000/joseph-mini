"""Month-end sampling, the month-last-close clock and read-only auxiliary signal columns.

Every scenario is an offline engineering counterexample: a weekday calendar with a few
closures, synthetic geometric prices and a generic threshold rule. No vendor data, real
fund or lesson-specific code is involved.
"""

import json
from datetime import date, datetime, timedelta

import pytest
import yaml
from joseph_dal import CapabilityDeclaration
from test_batch_weights import env_builder, local

from joseph_mini.as_of import AsOfView
from joseph_mini.batch import _load_plugins
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import ConfigError, validate_batch_config
from joseph_mini.batch_results import read_results
from joseph_mini.decision_host import (
    build_decision_host,
    build_decision_hosts,
    complete_month_ends,
    decision_registries,
)

LEAD, ALTERNATE, DEFENSIVE, HURDLE = (
    "NYSE_ARCA.A",
    "NYSE_ARCA.B",
    "NYSE_ARCA.C",
    "NYSE_ARCA.D",
)
TRADABLE = (LEAD, ALTERNATE, DEFENSIVE)
POOL = (*TRADABLE, HURDLE)
ROLES = {"lead": LEAD, "alternate": ALTERNATE, "defensive": DEFENSIVE, "hurdle": HURDLE}
HOLIDAYS = {date(2023, 12, 25), date(2024, 1, 1), date(2024, 2, 19)}
FIRST = date(2023, 1, 2)
START, END = date(2024, 2, 1), date(2024, 3, 28)
# Daily drift so that every twelve-month score is distinct and ordered by construction.
RATES = {LEAD: 0.001, ALTERNATE: 0.0005, DEFENSIVE: 0.0, HURDLE: 0.0008}

ROLES_MODULE = """
from types import SimpleNamespace


class Passthrough:
    def __init__(self, unit="ratio"):
        self.unit = unit

    def generate(self, values, *, as_of, source):
        return SimpleNamespace(values=dict(values), as_of=as_of, source=source, unit=self.unit)


class Dropping:
    def __init__(self, unit="ratio", drop=None):
        self.unit, self.drop = unit, drop

    def generate(self, values, *, as_of, source):
        kept = {asset: value for asset, value in values.items() if asset != self.drop}
        return SimpleNamespace(values=kept, as_of=as_of, source=source, unit=self.unit)


class ThresholdGate:
    \"\"\"Hold the leading tradable fund while it clears a read-only hurdle, else the defensive fund.\"\"\"

    def __init__(self, factor, gate, rebalance_interval, roles):
        if gate not in ("lead_gate", "winner_gate"):
            raise ValueError("unknown gate")
        if type(rebalance_interval) is not int or rebalance_interval < 1:
            raise ValueError("expected a positive interval")
        self.factor, self.gate, self.rebalance_interval, self.roles = (
            factor, gate, rebalance_interval, dict(roles))
        self.reviews = []

    @property
    def auxiliary_instruments(self):
        return (self.roles["hurdle"],)

    def publish(self, signal, *, universe, strategy_id, granularity=None):
        values = signal.values
        lead, alternate = values[self.roles["lead"]], values[self.roles["alternate"]]
        hurdle = values[self.roles["hurdle"]]
        leader = self.roles["lead"] if lead >= alternate else self.roles["alternate"]
        gated = max(lead, alternate) if self.gate == "winner_gate" else lead
        choice = leader if gated > hurdle else self.roles["defensive"]
        self.reviews.append((tuple(universe), dict(values), choice))
        return SimpleNamespace(
            source=strategy_id, as_of=signal.as_of,
            intents=[SimpleNamespace(source=strategy_id, asset=choice, rank=1, direction=1,
                                     strength=1.0, as_of=signal.as_of)],
        )


class LeakingGate(ThresholdGate):
    def publish(self, signal, **keywords):
        snapshot = super().publish(signal, **keywords)
        return SimpleNamespace(
            source=snapshot.source, as_of=snapshot.as_of,
            intents=[SimpleNamespace(source=snapshot.source, asset=self.roles["hurdle"], rank=1,
                                     direction=1, strength=1.0, as_of=snapshot.as_of)],
        )


class BlindGate(ThresholdGate):
    auxiliary_instruments = ()


class OtherGate(ThresholdGate):
    @property
    def auxiliary_instruments(self):
        return (self.roles["defensive"],)


class CallableGate(ThresholdGate):
    def auxiliary_instruments(self):
        return (self.roles["hurdle"],)


class Equal:
    factor = None

    def __init__(self, gross=1.0):
        self.gross = gross

    def compose(self, snapshots, *, as_of, universe, risk=None):
        selected = [intent.asset for snapshot in snapshots.values() for intent in snapshot.intents]
        share = self.gross / len(selected) if selected else 0.0
        return SimpleNamespace(
            as_of=as_of, gross=self.gross,
            targets=[SimpleNamespace(rank=rank, asset=asset, weight=share)
                     for rank, asset in enumerate(selected, 1)],
        )


SIGNAL_GENERATORS = {"Passthrough": Passthrough, "Dropping": Dropping}
STRATEGIES = {"ThresholdGate": ThresholdGate, "LeakingGate": LeakingGate, "BlindGate": BlindGate,
              "OtherGate": OtherGate, "CallableGate": CallableGate}
PORTFOLIOS = {"Equal": Equal}
"""


def weekdays(first, last):
    day = first
    while day <= last:
        if day.weekday() < 5 and day not in HOLIDAYS:
            yield day
        day += timedelta(days=1)


CALENDAR = tuple(weekdays(FIRST, END))


def sessions_between(first, last):
    return [day for day in CALENDAR if first <= day <= last]


def stamp(day):
    return datetime.fromisoformat(local(day.isoformat(), "21:00"))


def close(symbol, day, rates=RATES):
    return 100.0 * (1.0 + rates[symbol]) ** CALENDAR.index(day)


def bar(day, symbol, rates=RATES):
    moment = local(day.isoformat(), "21:00")
    return {
        "day": day.isoformat(),
        "symbol": symbol,
        "subject": symbol,
        "close": close(symbol, day, rates),
        "adj_close": close(symbol, day, rates) / 100,
        "volume": 1000,
        "timestamp": moment,
        "known_at": moment,
    }


def momentum(symbol, review, lookback=12, rates=RATES):
    """The hand-computed score: the last close over the close lookback month-ends earlier."""
    ends = [day for day in complete_month_ends(CALENDAR) if day <= review]
    return close(symbol, ends[-1], rates) / close(symbol, ends[-(lookback + 1)], rates) - 1


def strategy(**overrides):
    entry = {
        "id": "gate",
        "portfolio": "p",
        "accounts": ["main"],
        "klass": "monthly_roles.ThresholdGate",
        "params": {"gate": "lead_gate", "roles": dict(ROLES)},
        "instruments": list(TRADABLE),
        "signals": ["score"],
        "auxiliary_signals": {"score": [HURDLE]},
        "schedule": {"at": "month_last_close"},
    }
    entry.update(overrides)
    return entry


def document(**overrides):
    doc = {
        "decision_path": "composed",
        "mode": "event",
        "timezone": "UTC",
        "start": START.isoformat(),
        "end": END.isoformat(),
        "plugins": ["monthly_roles"],
        "portfolios": [{"id": "p", "klass": "monthly_roles.Equal", "params": {"gross": 1.0}}],
        "accounts": [{"id": "main", "initial_capital": 1000, "lot_size": 1}],
        "strategies": [strategy()],
        "factors": [
            {
                "id": "trend",
                "klass": "Momentum",
                "inputs": ["adj_close"],
                "sampling": "month_end",
                "params": {"lookback": 12},
            }
        ],
        "signal_generators": [
            {"id": "score", "klass": "monthly_roles.Passthrough", "factors": ["trend"]}
        ],
        "universe": [{"symbol": s, "name": s} for s in POOL],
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


@pytest.fixture
def roles(tmp_path, monkeypatch):
    (tmp_path / "monthly_roles.py").write_text(ROLES_MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    return _load_plugins(["monthly_roles"], composed=True)[0]


def host(roles, doc=None, *, start=START, end=END, days=CALENDAR):
    config = validate_batch_config(doc or document())
    built = build_decision_host(config, config.strategies[0], decision_registries(roles))
    built.plan(sessions_between(start, end), built.warmup_days(days, start))
    return built


def view(built, day, rows):
    return AsOfView(
        {"spot-bar": rows},
        capabilities={"spot-bar"},
        dated_capabilities={"spot-bar"},
        as_of=stamp(day),
        day=day,
        calendar=CALENDAR,
        lookback_sessions=built.lookback_sessions,
    )


def visible(built, day, rates=RATES, symbols=POOL, listed=None):
    index = CALENDAR.index(day)
    return [
        bar(moment, symbol, rates)
        for moment in CALENDAR[max(0, index - built.lookback_sessions) : index + 1]
        for symbol in symbols
        if moment >= (listed or {}).get(symbol, FIRST)
    ]


def test_complete_month_ends_follow_the_calendar_and_never_the_final_session():
    ends = complete_month_ends(CALENDAR)
    # The calendar's own last session of each month, holidays included.
    assert date(2023, 12, 29) in ends and date(2024, 1, 31) in ends and date(2024, 2, 29) in ends
    assert date(2024, 2, 19) not in ends and all(day.weekday() < 5 for day in ends)
    # A month that the calendar does not close is never a month-end, even when the
    # truncated calendar happens to stop on its last session.
    truncated = CALENDAR[: CALENDAR.index(date(2024, 3, 15)) + 1]
    assert complete_month_ends(truncated)[-1] == date(2024, 2, 29)
    assert CALENDAR[-1] not in ends
    assert complete_month_ends((date(2024, 1, 2),)) == ()


def test_month_last_close_reviews_complete_month_ends_from_the_warmup_anchor(roles):
    built = host(roles)
    # Thirteen month-ends end at the last warm-up session: the warm-up starts exactly
    # at the twelfth one back and the estimate only sized the calendar admission.
    assert built.warmup_sessions > len(built.warmup_days(CALENDAR, START))
    assert built.warmup_days(CALENDAR, START) == sessions_between(
        date(2023, 1, 31), START - timedelta(days=1)
    )
    assert built.review_days == (date(2024, 1, 31), date(2024, 2, 29))
    assert CALENDAR[-1] not in built.review_days
    span = len(sessions_between(date(2023, 1, 31), date(2024, 1, 31))) - 1
    assert built.lookback_sessions == span
    assert built.auxiliary_instruments == (HURDLE,)
    assert built._strategy.rebalance_interval == 1
    # A mid-month start anchors before the first month-end of the replay.
    later = host(roles, start=date(2024, 2, 15))
    assert later.review_days == (date(2024, 2, 29),)
    assert later.warmup_days(CALENDAR, date(2024, 2, 15)) == sessions_between(
        date(2023, 1, 31), date(2024, 2, 14)
    )
    # The declared clock subscription form is equivalent to the schedule form.
    entry = strategy(subscriptions=[{"event": "clock", "schedule": "month_last_close"}])
    del entry["schedule"]
    assert host(roles, document(strategies=[entry])).review_days == built.review_days


def test_calendar_without_a_review_or_enough_month_ends_fails_before_data(roles):
    with pytest.raises(ConfigError, match="no complete month-end review"):
        host(roles, start=date(2024, 3, 4))
    config = validate_batch_config(document())
    built = build_decision_host(config, config.strategies[0], decision_registries(roles))
    with pytest.raises(ConfigError, match="supplies 8 of 13 month-ends"):
        built.warmup_days(CALENDAR[CALENDAR.index(date(2023, 6, 1)) :], START)
    with pytest.raises(ConfigError, match="supplies 0 of 13 month-ends"):
        built.warmup_days((), START)


def test_month_end_factor_reads_thirteen_month_end_closes_and_the_gate_sees_the_hurdle(roles):
    built = host(roles)
    review = date(2024, 1, 31)
    assert built.decide(stamp(review), view(built, review, visible(built, review))) == [(LEAD, 1.0)]
    trace = built.trace[-1]
    assert trace["boundary"] == review
    assert trace["factors"]["trend"]["values"] == pytest.approx(
        {symbol: momentum(symbol, review) for symbol in POOL}, rel=1e-12
    )
    assert trace["factors"]["trend"]["missing"] == {}
    assert set(trace["signal"]["values"]) == set(POOL)
    assert trace["auxiliary"] == pytest.approx({HURDLE: momentum(HURDLE, review)}, rel=1e-12)
    assert trace["portfolio"]["targets"] == [(1, LEAD, 1.0)]
    universe, values, choice = built._strategy.reviews[-1]
    assert universe == TRADABLE and HURDLE in values and choice == LEAD

    # Only month-end closes enter the window: an intermediate close moves nothing,
    # a sampled month-end close does. Each perturbation starts from a fresh host.
    second = date(2024, 2, 29)
    expected = {symbol: momentum(symbol, second) for symbol in POOL}

    def scored(perturbed):
        fresh = host(roles)
        rows = visible(fresh, second)
        for row in rows:
            if (row["day"], row["symbol"]) in perturbed:
                row["adj_close"] *= 5
        assert fresh.decide(stamp(second), view(fresh, second, rows)) is not None
        return fresh.trace[-1]["factors"]["trend"]["values"]

    assert scored({(date(2024, 2, 28).isoformat(), symbol) for symbol in POOL}) == pytest.approx(
        expected, rel=1e-12
    )
    moved = scored({(date(2023, 2, 28).isoformat(), LEAD)})
    assert moved[LEAD] != pytest.approx(expected[LEAD])
    assert {s: v for s, v in moved.items() if s != LEAD} == pytest.approx(
        {s: v for s, v in expected.items() if s != LEAD}, rel=1e-12
    )


def test_changing_only_the_hurdle_switches_the_gate(roles):
    high = {**RATES, HURDLE: 0.002}
    review = date(2024, 1, 31)
    plain = host(roles)
    assert plain.decide(stamp(review), view(plain, review, visible(plain, review))) == [(LEAD, 1.0)]
    raised = host(roles)
    assert raised.decide(stamp(review), view(raised, review, visible(raised, review, high))) == [
        (DEFENSIVE, 1.0)
    ]
    tradable = {symbol: RATES[symbol] for symbol in TRADABLE}
    assert {s: v for s, v in plain.trace[-1]["signal"]["values"].items() if s in tradable} == (
        pytest.approx(
            {s: v for s, v in raised.trace[-1]["signal"]["values"].items() if s in tradable},
            rel=1e-12,
        )
    )
    winner = host(
        roles,
        document(strategies=[strategy(params={"gate": "winner_gate", "roles": dict(ROLES)})]),
    )
    assert winner.decide(stamp(review), view(winner, review, visible(winner, review, high))) == [
        (DEFENSIVE, 1.0)
    ]
    # Equality with the hurdle is defensive.
    tied = {**RATES, HURDLE: RATES[LEAD]}
    equal = host(roles)
    assert equal.decide(stamp(review), view(equal, review, visible(equal, review, tied))) == [
        (DEFENSIVE, 1.0)
    ]


def test_missing_hurdle_month_end_publishes_nothing_and_keeps_the_snapshot(roles):
    built = host(roles)
    first, second = date(2024, 1, 31), date(2024, 2, 29)
    assert built.decide(stamp(first), view(built, first, visible(built, first))) == [(LEAD, 1.0)]
    retained = dict(built._snapshots)
    # A hurdle close that is present but unusable, and one that never arrived.
    for rows in (
        [
            {**row, "adj_close": None}
            if (row["day"], row["symbol"]) == (second.isoformat(), HURDLE)
            else row
            for row in visible(built, second)
        ],
        [
            row
            for row in visible(built, second)
            if (row["day"], row["symbol"]) != (second.isoformat(), HURDLE)
        ],
        [
            row
            for row in visible(built, second)
            if (row["day"], row["symbol"]) != (first.isoformat(), HURDLE)
        ],
    ):
        assert built.decide(stamp(second), view(built, second, rows)) is None
        assert built._snapshots == retained
        assert built.missing_reviews[-1]["missing"][HURDLE] == "adjusted close unavailable"
        assert len(built.trace) == 1 and built.trace[-1]["boundary"] == first
    assert built.decide(stamp(second), view(built, second, visible(built, second))) == [(LEAD, 1.0)]


def test_hurdle_without_a_full_window_is_not_individual_warmup(roles):
    built = host(roles)
    review = date(2024, 1, 31)
    # A recently listed tradable fund waits on its own while the others proceed.
    built.bind_daily_eligibility({DEFENSIVE: date(2023, 12, 29)}, frozenset())
    rows = visible(built, review, listed={DEFENSIVE: date(2023, 12, 29)})
    assert built.decide(stamp(review), view(built, review, rows)) == [(LEAD, 1.0)]
    assert built.trace[-1]["factors"]["trend"]["missing"] == {
        DEFENSIVE: "insufficient visible window"
    }
    # A recently listed hurdle leaves the gate unreadable: nothing publishes.
    built = host(roles)
    built.bind_daily_eligibility({HURDLE: date(2023, 12, 29)}, frozenset())
    rows = visible(built, review, listed={HURDLE: date(2023, 12, 29)})
    assert built.decide(stamp(review), view(built, review, rows)) is None
    assert built.missing_reviews[-1]["missing"][HURDLE] == "insufficient visible window"
    assert built.trace == []


def test_publishing_the_hurdle_or_dropping_it_from_the_signal_is_rejected(roles):
    review = date(2024, 1, 31)
    leaking = host(roles, document(strategies=[strategy(klass="monthly_roles.LeakingGate")]))
    with pytest.raises(ValueError, match="cannot publish an auxiliary instrument"):
        leaking.decide(stamp(review), view(leaking, review, visible(leaking, review)))
    dropping = host(
        roles,
        document(
            signal_generators=[
                {
                    "id": "score",
                    "klass": "monthly_roles.Dropping",
                    "factors": ["trend"],
                    "params": {"drop": HURDLE},
                }
            ]
        ),
    )
    with pytest.raises(ValueError, match="dropped a declared auxiliary instrument"):
        dropping.decide(stamp(review), view(dropping, review, visible(dropping, review)))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"auxiliary_signals": {"ghost": [HURDLE]}}, "signal the strategy consumes"),
        ({"auxiliary_signals": {"score": ["NYSE_ARCA.Z"]}}, "outside the universe"),
        ({"auxiliary_signals": {"score": []}}, "at least 1 item"),
        ({"auxiliary_signals": {"score": [HURDLE, HURDLE]}}, "unique nonempty"),
        ({"auxiliary_signals": {}}, "at least one column"),
        ({"auxiliary_signals": {"score": [LEAD]}}, "cannot also be a trading target"),
        ({"instruments": list(POOL)}, "cannot also be a trading target"),
        (
            {"schedule": {"at": "month_last_close", "every_trading_days": 1}},
            "month_last_close takes none",
        ),
        ({"schedule": {"at": "trading_day_close"}}, "month_last_close takes none"),
        (
            {
                "subscriptions": [
                    {"event": "clock", "schedule": "month_last_close", "every_sessions": 1}
                ]
            },
            "month_last_close alone",
        ),
    ],
)
def test_auxiliary_and_clock_declarations_are_bound_before_data(change, message):
    entry = strategy()
    for key in ("schedule", "subscriptions"):
        if key in change:
            entry.pop(key, None)
    with pytest.raises(ValueError, match=message):
        validate_batch_config(document(strategies=[{**entry, **change}]))


def test_generator_scope_and_sampling_are_checked_before_data():
    narrowed = document(
        signal_generators=[
            {
                "id": "score",
                "klass": "monthly_roles.Passthrough",
                "factors": ["trend"],
                "instruments": list(TRADABLE),
            }
        ]
    )
    with pytest.raises(ConfigError, match="does not cover a declared auxiliary instrument"):
        validate_batch_config(narrowed)
    with pytest.raises(ValueError, match="factor inputs"):
        validate_batch_config(document(factors=[{**document()["factors"][0], "inputs": ["close"]}]))
    with pytest.raises(ValueError):
        validate_batch_config(document(factors=[{**document()["factors"][0], "sampling": "daily"}]))
    with pytest.raises(ValueError, match="greater than 0"):
        validate_batch_config(
            document(
                strategies=[strategy(schedule={"at": "trading_day_close", "every_trading_days": 0})]
            )
        )
    resolved = validate_batch_config(document())
    assert resolved.strategies[0].auxiliary_signals == {"score": [HURDLE]}
    assert resolved.factors[0].sampling == "month_end"
    assert resolved.strategies[0].clock_subscription().schedule == "month_last_close"
    assert (
        "auxiliary_signals"
        not in validate_batch_config(document(strategies=[strategy(auxiliary_signals=None)]))
        .strategies[0]
        .model_dump()
    )


@pytest.mark.parametrize(
    ("klass", "message"),
    [
        ("monthly_roles.BlindGate", "reads exactly"),
        ("monthly_roles.OtherGate", "reads exactly"),
        ("monthly_roles.CallableGate", "invalid auxiliary_instruments"),
    ],
)
def test_strategy_class_must_read_exactly_the_declared_auxiliary_columns(roles, klass, message):
    with pytest.raises(ConfigError, match=message):
        host(roles, document(strategies=[strategy(klass=klass)]))


def test_a_class_that_reads_a_column_needs_its_declaration(roles):
    with pytest.raises(ConfigError, match="reads exactly"):
        host(roles, document(strategies=[strategy(auxiliary_signals=None)]))


def test_cli_month_end_warmup_reviews_and_keeps_the_hurdle_out_of_trading(
    roles, tmp_path, monkeypatch
):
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
        staticmethod(lambda config: [item["symbol"] for item in config["universe"]] == list(POOL)),
        raising=False,
    )
    calendar = [
        {
            "day": day.isoformat(),
            "subject": None,
            "timestamp": local(day.isoformat(), "00:00"),
            "is_trading": day in set(CALENDAR),
        }
        for day in (FIRST + timedelta(days=offset) for offset in range((END - FIRST).days + 1))
    ]
    raw = [
        {key: value for key, value in bar(day, symbol).items() if key != "adj_close"}
        for day in CALENDAR
        for symbol in POOL
    ]
    data = {
        "trading-calendar": calendar,
        "spot-bar": [
            {**row, "asset_type": "ETF", "tradable": True, "split": 1, "dividend": 0} for row in raw
        ],
    }
    path = build(data, sources={key: ["fixture"] for key in data})
    path.write_text(yaml.safe_dump(document(plugins=["batch_fixture", "monthly_roles"])))
    seen = []
    original = build_decision_hosts

    def spy(config, registries):
        built = original(config, registries)
        seen.extend(built.values())
        return built

    monkeypatch.setattr("joseph_mini.batch.build_decision_hosts", spy)
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 0
    run = json.loads((tmp_path / "out" / "run.json").read_text())["strategies"][0]
    assert run["warmup_dates"] == [
        day.isoformat() for day in sessions_between(date(2023, 1, 31), START - timedelta(days=1))
    ]
    assert run["sessions"][0] == START.isoformat() and run["sessions"][-1] == END.isoformat()
    assert seen[0].review_days == (date(2024, 1, 31), date(2024, 2, 29))
    decisions = read_results(tmp_path / "out").instances["gate"].tables["decisions"].to_pylist()
    assert {(str(r["trading_date"]), str(r["execution_date"])) for r in decisions} == {
        ("2024-01-31", "2024-02-01"),
        ("2024-02-29", "2024-03-01"),
    }
    # Tradable funds outside the selection keep their explicit zero exits; the
    # read-only column never appears as a target at all.
    assert {r["symbol"] for r in decisions} == set(TRADABLE)
    assert {r["symbol"] for r in decisions if r["weight"] > 0} == {LEAD}
    for row in decisions:
        inputs = json.loads(row["payload"])
        assert inputs["auxiliary"] == pytest.approx(
            {HURDLE: momentum(HURDLE, date.fromisoformat(str(row["trading_date"])))}, rel=1e-12
        )
        assert set(inputs["signal"]["values"]) == set(POOL)
    sizing = read_results(tmp_path / "out").instances["gate"].tables["sizing"].to_pylist()
    assert HURDLE not in {row["symbol"] for row in sizing}
    assert {row["symbol"] for row in sizing if row["sized_quantity"]} == {LEAD}
