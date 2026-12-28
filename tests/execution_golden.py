"""Hash all published files as raw bytes, except canonical run.json.

The run record excludes ``configuration.execution`` and ``configuration.order_owner``
metadata and ``versions.python``, since the fixture was frozen on another interpreter.
The ``legacy_*`` scenarios pin Bar-only clocks (five-minute next-open, one-minute fixed contract)
so that clock and trigger changes can prove legacy runs unchanged.
"""

import argparse
import hashlib
import json
import tempfile
from datetime import date
from functools import partial
from pathlib import Path

import weight_stub
import yaml
from joseph_dal import row_registration
from test_batch_next_open import NextOpenStub, engine_bar, engine_day, make_engine, sparse
from test_batch_universe_wiring import (
    _activate_selector_fixture,
    _selector_config,
    _selector_data_with_null_on,
)
from test_batch_weights import _decision_rows, env_builder, rows, run, shanghai

from joseph_mini.batch import run_batch
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import BatchInstanceResult, reserve_output, write_results

ROOT = Path(__file__).resolve().parents[1]
OLD, NEW, OTHER = "CFFEX.IF2502", "CFFEX.IH2502", "CFFEX.IC2502"


def _pin_receipt_week(monkeypatch):
    # DAL includes the closed-week boundary in revision IDs. Keep the fixture's
    # original UTC Monday so replay hashes do not drift with the test runner's date.
    monkeypatch.setattr(
        row_registration,
        "register_row_provider",
        partial(row_registration.register_row_provider, week=lambda: date(2026, 12, 21)),
    )


def example_same_close(tmp_path, monkeypatch):
    _pin_receipt_week(monkeypatch)
    example = ROOT / "examples" / "batch-fixture"
    monkeypatch.syspath_prepend(str(example))
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(example / "rows.json"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    credentials = tmp_path / "xdg" / "joseph" / ".env"
    credentials.parent.mkdir(parents=True)
    credentials.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
    credentials.chmod(0o600)
    output = tmp_path / "out"
    run_batch(
        load_config(example / "config.yaml", start="2025-01-02", end="2025-01-03"),
        base_dir=tmp_path / "work",
        output=output,
        date_source="cli",
    )
    return output


def weights(tmp_path, monkeypatch, *, next_open=False, held=False):
    if next_open:
        monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", NextOpenStub)
    data = rows()
    if held:
        sparse(data, OLD, "2025-01-02", {"09:35"})
    result = run(tmp_path, env_builder(tmp_path, monkeypatch)(data))
    order = _decision_rows(result, "2025-01-02#0")[2][0]
    assert order["filled_at"] == (
        "2025-01-03T09:35:00"
        if held
        else "2025-01-02T15:00:00"
        if next_open
        else "2025-01-02T09:35:00"
    )
    return tmp_path / "out"


def roll_inside_session(tmp_path, monkeypatch):
    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", NextOpenStub)
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None)
    for row in data["future-bar"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2503":
            row["open_interest"] = 9000.0
    result = run(tmp_path, _selector_config(build, data))
    orders = [
        o
        for o in result.instances["strategy-1"].tables["orders"].to_pylist()
        if o["decision_id"] == "2025-01-03#0"
    ]
    assert [(o["offset"], o["status"]) for o in orders] == [("CLOSE", "FILLED"), ("OPEN", "FILLED")]
    return tmp_path / "out"


def risk_recheck_cancel(tmp_path, monkeypatch):
    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", NextOpenStub)
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None)
    for row in data["future-bar"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2503":
            row["open_interest"] = 9000.0
    for row in data["execution-terms"]:
        if row["day"] in ("2025-01-02", "2025-01-03"):
            margin_rate = 0.95 if row["symbol"] == "CFFEX.IF2503" else 0.5
            row["margin_rate_long"] = margin_rate
            row["margin_rate_short"] = margin_rate
            row["hedge_margin_rate_long"] = margin_rate
            row["hedge_margin_rate_short"] = margin_rate
    stamp = shanghai("2025-01-03", "11:00")
    data["example-bars"].append(
        {"day": "2025-01-03", "subject": "IF", "symbol": "IF", "timestamp": stamp, "close": 3000.0}
    )
    data["future-bar-minute"].append(
        {
            "day": "2025-01-03",
            "subject": "IF",
            "symbol": OLD,
            "timestamp": stamp,
            "open": 100.0,
            "high": 3000.0,
            "low": 100.0,
            "close": 100.0,
            "volume": 100.0,
        }
    )
    config_path = _selector_config(build, data)
    config = yaml.safe_load(config_path.read_text())
    config["accounts"][0]["initial_capital"] = 100_000
    config_path.write_text(yaml.safe_dump(config))
    tables = run(tmp_path, config_path).instances["strategy-1"].tables
    actions = tables["actions"].to_pylist()
    assert len(actions) == 1 and actions[0]["action"] == "cancel"
    assert actions[0]["timestamp"] == "2025-01-03T11:00:00"
    assert actions[0]["required_margin"] == 57000.0
    return tmp_path / "out"


def direct(tmp_path, kind):
    def bars(day, clock, names=(OLD, NEW)):
        return {name: engine_bar(day, clock, name) for name in names}

    engine = make_engine(capital=1000)
    first = engine_day(
        engine,
        1,
        [(OLD, 1, {OLD}, bars(1, "10:00", (OLD,))), (OLD, 1, {OLD}, bars(1, "11:00", (OLD,)))],
        [],
    )
    days = [(date(2025, 1, 1), first)]
    if kind == "order_pending":
        second = engine_day(
            engine,
            2,
            [
                (NEW, 1, {OLD, NEW}, bars(2, "14:55")),
                (OTHER, 1, {OTHER, OLD}, bars(2, "15:00", (OTHER,))),
            ],
            [],
            symbols=(OLD, NEW, OTHER),
        )
        assert second.allocations[1].reason == "order pending"
    else:
        second = engine_day(
            engine, 2, [(NEW, 1, {OLD, NEW}, bars(2, "15:00"))], [], finalize=kind == "finalization"
        )
        if kind == "finalization":
            assert [(o.status, o.reason) for o in second.orders] == [
                ("CANCELLED", "window end"),
                ("CANCELLED", "window end"),
            ]
            assert second.positions[0].symbol == OLD
        else:
            assert not second.orders
    days.append((date(2025, 1, 2), second))
    if kind == "roll_across_session":
        third = engine_day(engine, 3, [(OLD, 0, {OLD}, bars(3, "09:30"))], [])
        assert [(o.symbol, o.status) for o in third.orders] == [(OLD, "FILLED"), (NEW, "FILLED")]
        days.append((date(2025, 1, 3), third))
    output = tmp_path / "out"
    reserve_output(output)
    instance = BatchInstanceResult("strategy-1", "Example", tuple(days), [], "next_open", False)
    write_results(output, days[0][0], days[-1][0], [instance], date_source="cli")
    return output


def margin_rejection(tmp_path, monkeypatch):
    from cost_stub import Costs
    from gateway_stub import bar_session

    from joseph_mini.experimental.hard_risk import MarginCheckResult, SimpleMarginChecker
    from joseph_mini.trading.day_engine import TradingDayEngine

    monkeypatch.setattr(
        SimpleMarginChecker,
        "check_margin",
        lambda *args: MarginCheckResult(False, 1, 0, "rejected"),
    )
    costs = Costs(multiplier=1)
    session, feed = bar_session(cost_inputs=costs)
    commands = []
    original = session.submit

    class Gateway:
        def submit(self, command):
            commands.append(command)
            original(command)

        def __getattr__(self, name):
            return getattr(session, name)

    engine = TradingDayEngine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=1,
        cost_inputs=costs,
        gateway=Gateway(),
        feed=feed,
    )
    bar = engine_bar(2, "10:00", OLD)
    day = engine.replay_target_day(
        trading_date=bar.trading_date,
        opportunities=[(OLD, 1, {OLD}, {OLD: bar})],
        settlement_price={OLD: 100},
        margin_rates={OLD: 1},
        settlement_timestamp=bar.timestamp.replace(hour=15),
    )
    assert not commands and day.orders[0].status == "REJECTED"
    output = tmp_path / "out"
    reserve_output(output)
    write_results(
        output,
        bar.trading_date,
        bar.trading_date,
        [
            BatchInstanceResult(
                "strategy-1", "Example", ((bar.trading_date, day),), [], "same_close", True
            )
        ],
        date_source="cli",
    )
    return output


def partial_fill_failure(tmp_path, monkeypatch):
    import joseph_trading_gw
    from weight_stub import WeightStub

    from joseph_mini.batch import BatchError
    from joseph_mini.trading.day_engine import TradingDayEngine

    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on("2025-01-02")
    for row in data["future-bar-minute"]:
        if row["day"] == "2025-01-03":
            row["volume"] = 2.0
    config = _selector_config(build, data)
    original_init = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original_init(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
    open_session = joseph_trading_gw.open_session
    monkeypatch.setattr(
        joseph_trading_gw,
        "open_session",
        lambda name, **kwargs: open_session(name, participation=0.5, **kwargs),
    )
    replay_day = TradingDayEngine.replay_target_day

    def without_finalization(self, **kwargs):
        kwargs["finalize"] = False
        return replay_day(self, **kwargs)

    monkeypatch.setattr(TradingDayEngine, "replay_target_day", without_finalization)
    try:
        run(tmp_path, config)
    except BatchError as exc:
        cause = exc.__cause__
        assert cause is not None and "partial target order cannot be safely replanned" in str(cause)
        return {"type": type(cause).__name__, "message": str(cause)}
    raise AssertionError("partial target order did not fail")


def minute_clock(tmp_path, monkeypatch, *, interval):
    """Bar-only fixed-contract clock: one-minute same-close, five-minute next-open."""
    build = env_builder(tmp_path, monkeypatch)
    import minute_interval_stub

    klass = "MinuteClockStub" if interval == 1 else "FiveMinuteClockStub"
    timing = "same_close" if interval == 1 else "next_open"
    if interval == 5:
        stub = type("FiveMinuteClockStub", (minute_interval_stub.FiveMinuteClockStub,), {})
        stub.decision_timing = timing
        monkeypatch.setitem(minute_interval_stub.STRATEGIES, klass, stub)
    clocks = ("09:35", "09:40", "15:00")
    data = rows()
    data["future-bar-minute"] = [
        {
            "day": day,
            "subject": "IF",
            "symbol": symbol,
            "timestamp": shanghai(day, clock),
            "open": 3000.0 + 10 * index,
            "high": 3030.0,
            "low": 2990.0,
            "close": 3005.0 + 10 * index,
            "volume": 100.0,
            "interval": interval,
        }
        for day in ("2025-01-02", "2025-01-03")
        for symbol in ("CFFEX.IF2502", "CFFEX.IF2503")
        for index, clock in enumerate(clocks)
    ]
    config_path = build(data, weight=0.3)
    config = yaml.safe_load(config_path.read_text())
    config["plugins"] = ["minute_interval_stub"]
    config["strategies"][0]["klass"] = klass
    config["trading_gateway"] = {"params": {"fill_timing": timing}}
    config_path.write_text(yaml.safe_dump(config))
    result = run(tmp_path, config_path)
    decision, _, _, (fill,) = _decision_rows(result, "2025-01-02#0")
    assert decision[0]["timestamp"] == "2025-01-02T09:35:00"
    expected = ("2025-01-02T09:40:00", 3010.0) if interval == 5 else ("2025-01-02T09:35:00", 3005.0)
    assert (fill["filled_at"], fill["fill_price"]) == expected
    return tmp_path / "out"


def scenarios():
    return {
        "example_same_close": example_same_close,
        "weights_same_close": lambda p, m: weights(p, m),
        "weights_next_open": lambda p, m: weights(p, m, next_open=True),
        "held_across_session": lambda p, m: weights(p, m, next_open=True, held=True),
        "roll_inside_session": roll_inside_session,
        "roll_across_session": lambda p, m: direct(p, "roll_across_session"),
        "cut_between_order_and_fill": lambda p, m: direct(p, "cut_between_order_and_fill"),
        "finalization": lambda p, m: direct(p, "finalization"),
        "risk_recheck_cancel": risk_recheck_cancel,
        "order_pending": lambda p, m: direct(p, "order_pending"),
        "margin_rejection": margin_rejection,
        "partial_fill_failure": partial_fill_failure,
        "legacy_five_minute_breakout_style": lambda p, m: minute_clock(p, m, interval=5),
        "legacy_one_minute_fixed_contract": lambda p, m: minute_clock(p, m, interval=1),
    }


def digest(result_dir):
    result = {}
    for path in sorted(result_dir.rglob("*")):
        if path.is_file():
            content = path.read_bytes()
            if path.name == "run.json":
                document = json.loads(content)
                if isinstance(document.get("configuration"), dict):
                    document["configuration"].pop("execution", None)
                    document["configuration"].pop("order_owner", None)
                    document["configuration"].pop("required_execution_features", None)
                if isinstance(document.get("versions"), dict):
                    document["versions"].pop("python", None)
                content = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
            result[path.relative_to(result_dir).as_posix()] = hashlib.sha256(content).hexdigest()
    return result


def capture(tmp_path, monkeypatch):
    result = {}
    for name, scenario in scenarios().items():
        path = tmp_path / name
        path.mkdir()
        with monkeypatch.context() as isolated:
            if scenario is not example_same_close:
                _pin_receipt_week(isolated)
            value = scenario(path, isolated)
            result[name] = digest(value) if isinstance(value, Path) else value
    return result


# Update explicitly with: .venv/bin/python tests/execution_golden.py --write


def write_fixture():
    from pytest import MonkeyPatch

    fixture = Path(__file__).parent / "fixtures" / "execution_seam_golden.json"
    with tempfile.TemporaryDirectory(dir=ROOT) as directory, MonkeyPatch.context() as monkeypatch:
        actual = capture(Path(directory), monkeypatch)
    fixture.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", required=True)
    parser.parse_args()
    write_fixture()
