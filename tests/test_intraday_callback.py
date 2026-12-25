import json
from dataclasses import FrozenInstanceError, dataclass
from datetime import date
from pathlib import Path

import pytest
from cost_stub import Costs
from test_batch_next_open import engine_bar

from joseph_mini.batch import BatchError, ReplayDay, _DecisionSettings, _run_direct_days, run_batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results
from joseph_mini.trading.day_engine import DayResult, TradingDayEngine

FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "batch-fixture"
IF = "CFFEX.IF2502"
IH = "CFFEX.IH2502"


@pytest.fixture
def example(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(FIXTURE))
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(FIXTURE / "rows.json"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    marker = tmp_path / "xdg" / "joseph" / ".env"
    marker.parent.mkdir(parents=True)
    marker.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
    marker.chmod(0o600)
    config = tmp_path / "intraday.yaml"
    config.write_bytes((FIXTURE / "intraday.yaml").read_bytes())
    return config


def test_cli_cold_warm_and_cross_day_fills(example, tmp_path):
    outputs = []
    for name in ("cold", "warm"):
        path = tmp_path / name
        assert (
            main(
                [
                    "batch",
                    "--path-config",
                    str(example),
                    "--dir-output",
                    str(path),
                    "--start",
                    "2025-01-02",
                    "--end",
                    "2025-01-03",
                ]
            )
            == 0
        )
        outputs.append(read_results(path))
    assert outputs[0] == outputs[1]
    assert not outputs[0].manifest["instances"][0]["look_ahead_sensitive"]
    tables = outputs[0].instances["strategy-1"].tables
    decisions = tables["decisions"].to_pylist()
    fills = tables["fills"].to_pylist()
    orders = tables["orders"].to_pylist()
    assert [row["target_quantity"] for row in decisions] == [1, 0.5, 0.5, 0.5]
    assert json.loads(decisions[0]["payload"]) == {"observed_fill_ids": [], "long": 0}
    for i, quantity in ((1, 1), (2, 0.5)):
        assert fills[i - 1]["order_id"] == orders[i - 1]["order_id"]
        assert (
            orders[i - 1]["submitted_at"] < fills[i - 1]["timestamp"] == decisions[i]["timestamp"]
        )
        assert json.loads(decisions[i]["payload"]) == {
            "observed_fill_ids": [fills[i - 1]["fill_id"]],
            "long": quantity,
        }


def test_invalid_callback_fails_before_acquisition(example, tmp_path, monkeypatch):
    import batch_fixture

    monkeypatch.setattr(batch_fixture.IntradayStrategy, "on_opportunity", lambda self: 1)
    calls = tmp_path / "calls"
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_CALLS", str(calls))
    with pytest.raises(BatchError, match="on_opportunity"):
        run_batch(
            load_config(example, start="2025-01-02", end="2025-01-03"),
            base_dir=tmp_path,
            output=tmp_path / "out",
        )
    assert not calls.exists()


def test_frozen_strategy_defaults_to_next_open(example, tmp_path, monkeypatch):
    import batch_fixture

    @dataclass(frozen=True, slots=True)
    class Frozen:
        quantity: int
        session_admission = False
        primary_instrument = batch_fixture.FixtureStrategy.primary_instrument
        timezone = batch_fixture.FixtureStrategy.timezone
        execution_cutoff = batch_fixture.FixtureStrategy.execution_cutoff
        demands = batch_fixture.FixtureStrategy.demands
        prepare = batch_fixture.FixtureStrategy.prepare
        _plan = batch_fixture.FixtureStrategy._plan

        def on_opportunity(self, context):
            return context.planned_quantity

    monkeypatch.setitem(batch_fixture.STRATEGIES, "IntradayStrategy", Frozen)
    run_batch(
        load_config(example, start="2025-01-02", end="2025-01-03"),
        base_dir=tmp_path,
        output=tmp_path / "out",
        date_source="cli",
    )
    output = read_results(tmp_path / "out")
    assert output.manifest["instances"][0]["decision_timing"] == "next_open"
    order = output.instances["strategy-1"].tables["orders"].to_pylist()[0]
    assert order["submitted_at"] < order["filled_at"]


def engine():
    return TradingDayEngine(
        initial_capital=50000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(),
        route=False,
        fill_timing="next_open",
    )


def run_day(subject, day, entries, callback, *, next_open=True):
    opportunities = [
        (symbol, 1.0, {symbol}, {symbol: engine_bar(day, clock, symbol)})
        for clock, symbol in entries
    ]
    return subject.replay_batch_day(
        trading_date=date(2025, 1, day),
        opportunities=opportunities,
        settlement_price={IF: 100, IH: 100},
        margin_rates={IF: 0.1, IH: 0.1},
        settlement_timestamp=engine_bar(day, "15:00", IF).timestamp,
        next_open=next_open,
        on_opportunity=callback,
    )


def test_empty_day_no_fills_and_same_clock_cohort():
    subject = engine()
    calls = []

    def callback(context):
        with pytest.raises(FrozenInstanceError):
            context.current_long = 7
        calls.append(context)
        return 1 if context.symbol == IF else 0

    empty = run_day(subject, 2, [], callback)
    assert not empty.fills and not empty.orders and not calls
    result = run_day(
        subject, 3, [("09:35", IF), ("09:35", IH), ("09:40", IF)], callback, next_open=False
    )
    assert calls[0].fills == calls[1].fills == ()
    assert len(result.fills) == 1
    assert calls[2].fills[0].fill_id == result.fills[0].fill_id
    with pytest.raises(FrozenInstanceError):
        calls[2].fills[0].price = 0


def test_failure_after_fill_discards_working_day():
    subject = engine()
    run_day(subject, 2, [("09:35", IF)], lambda ctx: 0)
    previous = (
        subject._ledger,
        subject._positions,
        subject.order_owner.snapshot(),
        subject._symbols.copy(),
        subject._order_ids.copy(),
    )
    calls = []

    def callback(context):
        calls.append(context)
        if context.opportunity_index == 1:
            raise RuntimeError("decision failed")
        return 1

    with pytest.raises(RuntimeError, match="decision failed"):
        run_day(subject, 3, [("09:35", IH), ("09:40", IH)], callback)
    assert calls[1].current_long == 1 and len(calls[1].fills) == 1
    assert subject._date == date(2025, 1, 2)
    assert previous == (
        subject._ledger,
        subject._positions,
        subject.order_owner.snapshot(),
        subject._symbols,
        subject._order_ids,
    )


def test_scheduler_accepts_fake_engine():
    class Fake:
        def replay_batch_day(self, **kwargs):
            assert kwargs["next_open"]
            assert kwargs["on_opportunity"] is callback
            return DayResult((), (), (), (), 100, 0, 0)

    def callback(context):
        return 0

    class Plugin:
        on_opportunity = staticmethod(callback)

    day = date(2025, 1, 2)
    plan = ReplayDay([], {}, {}, {}, engine_bar(2, "15:00", IF).timestamp)
    result = _run_direct_days(
        Fake(),
        Plugin(),
        [day],
        {day: lambda _: plan},
        {},
        {},
        _DecisionSettings("next_open", callback),
    )
    assert result[0][0] == day


def test_callback_cannot_relabel_decision_metadata_or_fill_policy_after_validation(
    example, tmp_path, monkeypatch
):
    import batch_fixture

    class ChangesTiming(batch_fixture.IntradayStrategy):
        decision_timing = "same_close"

        def on_opportunity(self, context):
            self.decision_timing = "next_open"
            return super().on_opportunity(context)

    monkeypatch.setitem(batch_fixture.STRATEGIES, "IntradayStrategy", ChangesTiming)
    run_batch(
        load_config(example, start="2025-01-02", end="2025-01-03"),
        base_dir=tmp_path,
        output=tmp_path / "out",
        date_source="cli",
    )
    output = read_results(tmp_path / "out")
    metadata = output.manifest["instances"][0]
    assert metadata["look_ahead_sensitive"] and metadata["decision_timing"] == "same_close"
    fills = output.instances["strategy-1"].tables["fills"].to_pylist()
    assert len({row["trading_date"] for row in fills}) == 2
    assert all(row["submitted_at"] < row["filled_at"] for row in fills)


def test_callback_failure_publishes_no_partial_results(example, tmp_path, monkeypatch):
    import batch_fixture

    def fail(self, context):
        if context.fills:
            raise RuntimeError("private callback detail")
        return 1

    monkeypatch.setattr(batch_fixture.IntradayStrategy, "on_opportunity", fail)
    output = tmp_path / "out"
    with pytest.raises(BatchError, match="replay failed"):
        run_batch(
            load_config(example, start="2025-01-02", end="2025-01-03"),
            base_dir=tmp_path,
            output=output,
        )
    assert not list(output.rglob("*.parquet"))
    assert not (output / "manifest.json").exists()


def test_mixed_clock_rejected_before_callback():
    bars = {IF: engine_bar(2, "09:35", IF), IH: engine_bar(2, "09:40", IH)}
    calls = []
    with pytest.raises(ValueError, match="same timestamp"):
        engine().replay_batch_day(
            trading_date=date(2025, 1, 2),
            opportunities=[(IF, 1.0, set(bars), bars)],
            settlement_price={IF: 100, IH: 100},
            margin_rates={IF: 0.1, IH: 0.1},
            settlement_timestamp=engine_bar(2, "15:00", IF).timestamp,
            on_opportunity=calls.append,
        )
    assert not calls
