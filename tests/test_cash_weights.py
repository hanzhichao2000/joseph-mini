import json
import os
import subprocess
import sys
from datetime import date

import pytest

from joseph_mini.cash_batch import CashSession
from joseph_mini.cash_weights import CashAccountPlan, run_cash_weights


def test_reviews_costs_and_dividend_receivable():
    days = [date(2024, 1, n) for n in range(1, 5)]
    sessions = [
        CashSession(days[0], {"X": 10, "Y": 10}, {}, {}),
        CashSession(days[1], {"X": 9, "Y": 20}, {"X": 1, "Y": 0}, {"X": 1, "Y": 1}, {"X": days[3]}),
        CashSession(
            days[2],
            {"X": 9, "Y": 20},
            {"X": 0, "Y": 0},
            {"X": 1, "Y": 1},
            suspended=frozenset({"Y"}),
        ),
        CashSession(days[3], {"X": 9, "Y": 20}, {"X": 0, "Y": 0}, {"X": 1, "Y": 1}),
    ]
    decisions = [{"X": 0.5, "Y": 0.5}, None, {}, {}]
    seen = []

    def decide(previous, day):
        seen.append((previous, day))
        return decisions[len(seen) - 1]

    rows = run_cash_weights(sessions, CashAccountPlan(date(2023, 12, 29), 100, 5, decide))
    assert seen[0] == (date(2023, 12, 29), days[0])
    assert rows[0].holdings == {"X": 4, "Y": 4}
    assert rows[0].fees == pytest.approx(0.04)
    assert rows[1].receivable == 4
    assert rows[2].holdings == rows[1].holdings
    assert rows[3].holdings == {}
    assert rows[3].receivable == 0
    assert rows[3].nav == pytest.approx(139.902)


def test_single_position_is_held_and_empty_weights_exit():
    days = [date(2024, 1, n) for n in range(1, 4)]
    sessions = [CashSession(d, {"X": 10}, {"X": 0}, {"X": 1}) for d in days]
    choices = iter([{"X": 1}, {"X": 1}, {}])
    rows = run_cash_weights(
        sessions, CashAccountPlan(date(2023, 12, 31), 100, 5, lambda a, b: next(choices))
    )
    assert rows[0].holdings == rows[1].holdings == {"X": 9}
    assert rows[1].fees == 0
    assert rows[2].holdings == {}


def test_actual_cli_loads_external_plugin_once(tmp_path):
    plugin = tmp_path / "fixture_plugin.py"
    plugin.write_text("""from datetime import date
from joseph_mini.cash_batch import CashSession
from joseph_mini.cash_cli import CashBatchInput
from joseph_mini.cash_weights import CashAccountPlan

def build(config):
    rows = [CashSession(date(2024,1,2), {"X":10}, {}, {})]
    plan = CashAccountPlan(date(2024,1,1), config["capital"], config["fee_bp"], lambda a,b: {"X":1})
    return CashBatchInput(rows, {"strategy": plan, "benchmark": plan})
""")
    config = tmp_path / "config.yaml"
    config.write_text(
        "cash_plugin: fixture_plugin:build\nstart: 2024-01-02\nend: 2024-01-02\ncapital: 100\nfee_bp: 5\n"
    )
    output = tmp_path / "out"
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    executable = os.path.join(os.path.dirname(sys.executable), "joseph")
    proc = subprocess.run(
        [executable, "batch", "--path-config", str(config), "--dir-output", str(output)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    results = json.loads((output / "cash_daily.json").read_text())
    assert results["strategy"][0]["equity"] == pytest.approx(99.955)
    assert results["benchmark"] == results["strategy"]


def test_conversion_and_weight_validation():
    days = [date(2024, 1, n) for n in range(1, 3)]
    sessions = [
        CashSession(days[0], {"X": 10}, {}, {}),
        CashSession(days[1], {"X": 5}, {"X": 0}, {"X": 2}),
    ]
    plan = CashAccountPlan(date(2023, 12, 31), 100, 0, lambda a, b: {"X": 1})
    rows = run_cash_weights(sessions, plan)
    assert rows[0].holdings == {"X": 10}
    assert rows[1].holdings == {"X": 20}
    assert rows[1].nav == 100
    for invalid in ({"X": 1.1}, {"X": -0.1}, {"X": float("nan")}):
        with pytest.raises(ValueError):
            run_cash_weights(
                sessions,
                CashAccountPlan(date(2023, 12, 31), 100, 0, lambda a, b, invalid=invalid: invalid),
            )


def test_float_roundoff_weights_are_normalized_but_overallocation_is_rejected():
    session = CashSession(date(2024, 1, 2), {"X": 10, "Y": 10}, {}, {})

    def run(weights):
        plan = CashAccountPlan(date(2024, 1, 1), 100, 0, lambda previous, day: weights)
        return run_cash_weights([session], plan)[0]

    row = run({"X": 0.6000000000000001, "Y": 0.4000000000000001})
    assert row.cash >= 0
    assert row.nav == 100
    with pytest.raises(ValueError, match="Weights exceed one"):
        run({"X": 0.6, "Y": 0.400000000001})
