"""A new simulation rebuilds the settled prefix without calling the strategy twice."""

import json
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_tick_checkpoint import TickCheckpoint, TickJournal
from joseph_mini.tick_strategy import (
    TickAccountFacts,
    TickDecisionContext,
    TickIntentValidator,
    TickObservation,
    TickOrderIntent,
)

DAYS = tuple(date(2025, 1, 1) + timedelta(days=i) for i in range(20))
SYMBOL = "EX.A1"


class Strategy:
    def __init__(self):
        self.calls = []
        self.count = 0

    def on_tick(self, context):
        assert self.count == context.current.sequence
        self.calls.append(self.count)
        self.count += 1
        if self.count % 2:
            return ()
        return (
            TickOrderIntent(str(self.count), SYMBOL, "BUY", "OPEN", "LIMIT", 3, 100, context.as_of),
        )

    def checkpoint_state(self):
        return {"last": self.count - 1, "count": self.count}

    def restore_state(self, state):
        assert list(state) == ["last", "count"]
        self.count = state["count"]


def replay(path, mode, *, strategy=None, identity="plan", change=None):
    strategy = strategy or Strategy()
    journal = None
    if mode != "continuous":
        request = TickCheckpoint(path, DAYS[9] if mode == "save" else None)
        journal = TickJournal(request, strategy, days=DAYS, identity=identity)
    validator = TickIntentValidator(
        journal.decide if journal else strategy.on_tick, contracts=(SYMBOL,)
    )
    rows = []
    reports = []
    for n, day in enumerate(DAYS):
        at = datetime.combine(day, datetime.min.time(), UTC)
        validator.begin_day(day)
        payload = b"changed" if change == "tick" and n == 3 else b"\xff"
        tick = TickObservation(SYMBOL, at, at, at, at, n, payload)
        account = TickAccountFacts(at, 1000, (), ())
        orders = validator.decide(TickDecisionContext(at, tick, (tick,), account))
        if orders:
            reports.append((orders[0].order_id, "placed"))
        rows.append([day.isoformat(), [o.order_id for o in orders]])
        if n == 9 and change == "report":
            reports.append(("10", "cancel"))
        engine = SimpleNamespace(
            order_owner=SimpleNamespace(report_progress=lambda: (tuple(reports), ())),
            unfinished_contracts=() if change == "pending" else (SYMBOL,),
        )
        result = 99 if change == "settlement" and n == 2 else 100
        if journal and journal.settled(day, result, engine):
            break
    return {"calls": strategy.calls, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1]), sys.argv[2])))


def test_twenty_days_in_fresh_processes(tmp_path):
    path = tmp_path / "settled"

    def invoke(mode):
        output = subprocess.check_output([sys.executable, __file__, str(path), mode])
        return json.loads(output)

    continuous = replay(path, "continuous")
    first = invoke("save")
    before = path.read_bytes()
    second = invoke("resume")
    assert first["rows"] == continuous["rows"][:10]
    assert first["calls"] == list(range(10))
    assert second["calls"] == list(range(10, 20))
    assert second["rows"] == continuous["rows"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("change", ["tick", "settlement", "report", "pending"])
def test_divergence_stops_before_restore_or_live_callback(tmp_path, change):
    path = tmp_path / "checkpoint"
    replay(path, "save")
    fresh = Strategy()
    with pytest.raises(ValueError, match="diverged"):
        replay(path, "resume", strategy=fresh, change=change)
    assert fresh.calls == [] and fresh.count == 0


def test_reject_changed_plan_damage_and_overwrite(tmp_path):
    path = tmp_path / "checkpoint"
    replay(path, "save")
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        replay(path, "save")
    with pytest.raises(ValueError, match="incompatible"):
        replay(path, "resume", identity="changed")
    assert path.read_bytes() == original
    path.write_bytes(original[:-1])
    with pytest.raises(ValueError, match="damaged"):
        replay(path, "resume")


def test_strategy_must_restore_exact_state(tmp_path):
    path = tmp_path / "checkpoint"
    replay(path, "save")
    strategy = Strategy()
    strategy.restore_state = lambda state: None
    with pytest.raises(ValueError, match="failed to restore"):
        replay(path, "resume", strategy=strategy)
    assert strategy.calls == []


@pytest.mark.parametrize("value", [None, {1: "lossy"}, {"k": (1,)}, {"k": float("nan")}])
def test_invalid_state_never_publishes(tmp_path, value):
    strategy = Strategy()
    strategy.checkpoint_state = lambda: value
    with pytest.raises(ValueError):
        replay(tmp_path / "checkpoint", "save", strategy=strategy)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("cut", [DAYS[-1], DAYS[0] - timedelta(days=1)])
def test_cut_must_have_a_following_trading_day(tmp_path, cut):
    with pytest.raises(ValueError, match="non-final"):
        TickJournal(TickCheckpoint(tmp_path / "day", cut), Strategy(), days=DAYS, identity={})


@pytest.mark.parametrize(
    "extra",
    [
        ["--checkpoint-after", "2025-01-10"],
        ["--checkpoint-file", "one"],
        ["--checkpoint-file", "one", "--checkpoint-after", "2025-01-10", "--dir-output", "two"],
        ["--checkpoint-file", "one", "--checkpoint-after", "2025-01-10", "--resume-from", "two"],
        ["--resume-from", "one", "--prepare-only"],
        ["--resume-from", "one"],
    ],
)
def test_invalid_cli_modes_fail_before_config(extra):
    with pytest.raises(SystemExit) as exc:
        main(["batch", "--path-config", "missing", *extra])
    assert exc.value.code == 2


def test_checkpoint_is_tick_only_and_save_cannot_publish(tmp_path):
    checkpoint = TickCheckpoint(tmp_path / "cut", DAYS[9])
    with pytest.raises(BatchError, match="requires a Tick replay"):
        run_batch(SimpleNamespace(tick_replay=None), base_dir=tmp_path, tick_checkpoint=checkpoint)
    with pytest.raises(BatchError, match="cannot publish"):
        run_batch(
            SimpleNamespace(tick_replay=True),
            base_dir=tmp_path,
            output=tmp_path,
            tick_checkpoint=checkpoint,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("source", ["strategy", "provider"])
def test_checkpoint_rejects_ambiguous_params_before_strategy_or_publication(
    tmp_path, monkeypatch, source
):
    import yaml
    from test_tick_batch_entry import complete_tick_config

    from joseph_mini.batch_config import StrategyConfig

    config = complete_tick_config()
    params = yaml.safe_load("cut: 2025-01-01")
    quoted = yaml.safe_load('cut: "2025-01-01"')
    assert params != quoted

    def strategy(values):
        return StrategyConfig(id="s", portfolio="p", accounts=["main"], klass="S", params=values)

    assert strategy(params).model_dump(mode="json") == strategy(quoted).model_dump(mode="json")
    if source == "strategy":
        config.strategies = [strategy(params)]
    else:
        config.dal.providers = {"ticks": params}
    calls = []

    def construct(**kwargs):
        calls.append(kwargs)
        return Strategy()

    prepared = SimpleNamespace(factory=construct)
    monkeypatch.setattr("joseph_mini.batch._validate_tick_host", lambda *a, **kw: prepared)
    output = tmp_path / "results"
    with pytest.raises(BatchError) as caught:
        run_batch(
            config,
            base_dir=tmp_path,
            output=output,
            tick_checkpoint=TickCheckpoint(tmp_path / "cut"),
        )
    assert not calls
    assert "JSON" in str(caught.value.__cause__)
    assert not output.exists()


@pytest.mark.parametrize("count", [True, 0, -1, 1.0, "1"])
def test_invalid_tick_boundaries(tmp_path, count):
    with pytest.raises(ValueError):
        TickCheckpoint(tmp_path / "cut", after_ticks=count)


def test_intraday_capture_is_exclusive(tmp_path):
    path = tmp_path / "cut"
    with pytest.raises(ValueError):
        TickCheckpoint(path, after=DAYS[0], after_ticks=2)
    with pytest.raises(BatchError, match="cannot publish"):
        run_batch(
            SimpleNamespace(tick_replay=True),
            base_dir=tmp_path,
            output=tmp_path,
            tick_checkpoint=TickCheckpoint(path, after_ticks=2),
        )
    for extra in (
        ["--checkpoint-after-ticks", "0", "--checkpoint-file", str(path)],
        [
            "--checkpoint-after-ticks",
            "2",
            "--checkpoint-file",
            str(path),
            "--checkpoint-after",
            "2025-01-01",
        ],
        ["--checkpoint-after-ticks", "2"],
    ):
        with pytest.raises(SystemExit) as exc:
            main(["batch", "--path-config", "missing", *extra])
        assert exc.value.code == 2


def test_only_complete_visible_groups_before_last_tick_are_eligible():
    from joseph_mini.batch_tick_memory import _ADMITTED_TOKEN, AdmittedTickMemory

    at = datetime(2025, 1, 1, tzinfo=UTC)
    # Multiple receipt groups can become visible on the same clock.
    groups = tuple(
        SimpleNamespace(ticks=(SimpleNamespace(visible_at=at + timedelta(seconds=i)),) * n)
        for i, n in [(0, 2), (0, 1), (1, 1), (2, 2)]
    )
    source = AdmittedTickMemory(groups, (), _token=_ADMITTED_TOKEN)
    assert source.checkpoint_clock(3) == at
    assert source.checkpoint_clock(4) == at + timedelta(seconds=1)
    for bad in (1, 2, 5, 6, 7):
        with pytest.raises(ValueError, match="visibility group"):
            source.checkpoint_clock(bad)


def test_intraday_rebuild_checks_post_step_facts_before_next_callback(tmp_path):
    from joseph_mini.batch_tick_checkpoint import write_checkpoint

    path = tmp_path / "cut"
    at = datetime(2025, 1, 1, tzinfo=UTC)

    def simulate(strategy, *, capture=False, changed=False):
        journal = TickJournal(
            TickCheckpoint(path, after_ticks=2 if capture else None),
            strategy,
            days=DAYS[:1],
            identity="plan",
        )
        validator = TickIntentValidator(journal.decide, contracts=(SYMBOL,), history_limit=2)
        validator.begin_day(DAYS[0])
        orders = []
        for seq in range(4):
            clock = at + timedelta(milliseconds=seq // 2)
            tick = TickObservation(SYMBOL, clock, clock, clock, clock, seq, b"data")
            context = TickDecisionContext(
                clock,
                tick,
                validator.observations_with(tick),
                TickAccountFacts(clock, 1000, (), ()),
            )
            orders.extend(validator.decide(context))
            if seq == 1:
                view = SimpleNamespace(
                    account=SimpleNamespace(
                        ledger_revision="changed" if changed else "ledger",
                        valuation_revision="marks",
                    ),
                    fills=(),
                )
                port = SimpleNamespace(checkpoint_snapshot=lambda _, view=view: view)
                owner = SimpleNamespace(report_progress=lambda: ((), ()), snapshot=lambda: orders)
                engine = SimpleNamespace(order_owner=owner, unfinished_contracts=(SYMBOL,))
                body = journal.stepped(clock, port, engine)
                if capture:
                    write_checkpoint(path, body)
                    break
                assert body is None and journal.restored
        return orders

    first = Strategy()
    before = simulate(first, capture=True)
    assert first.calls == [0, 1]
    broken = Strategy()
    with pytest.raises(ValueError, match="diverged"):
        simulate(broken, changed=True)
    assert broken.count == 0 and broken.calls == []
    second = Strategy()
    after = simulate(second)
    assert after[:1] == before and [o.order_id for o in after] == ["2", "4"]
    assert second.calls == [2, 3]


def test_final_auto_refusal_is_bound_before_restore(tmp_path):
    path = tmp_path / "auto"
    engine = SimpleNamespace(
        order_owner=SimpleNamespace(report_progress=lambda: ((), ())), unfinished_contracts=()
    )
    outcome = {
        "parent_order_id": "parent",
        "quantity": 4,
        "refused_quantity": 4,
        "reason": "limit",
        "children": [],
    }

    def run(strategy, result, *, capture=False):
        journal = TickJournal(
            TickCheckpoint(path, DAYS[0] if capture else None),
            strategy,
            days=DAYS,
            identity="plan",
            research=True,
        )
        journal.record_auto(result)
        journal.settled(DAYS[0], {}, engine)
        return journal.restored

    assert not run(Strategy(), outcome, capture=True)
    with pytest.raises(ValueError, match="diverged"):
        run(Strategy(), outcome | {"reason": "changed"})
    assert run(Strategy(), outcome)
