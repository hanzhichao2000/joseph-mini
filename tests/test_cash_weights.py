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
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / "examples" / "cash_batch"
    config = example / "config.yaml"
    output = tmp_path / "out"
    env = {**os.environ, "PYTHONPATH": str(example)}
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
    assert results["top assets"][0]["equity"] == pytest.approx(99950.025)
    assert results["benchmark"][0]["equity"] < 100000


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


def test_gateway_costs_apply_to_sizing_and_sales():
    from decimal import Decimal

    class Gateway:
        def quote(self, *, symbol, previous_day, day, close, quantity):
            notional = close * quantity * (Decimal("1.01") if quantity > 0 else Decimal("0.99"))
            return notional, abs(notional) * Decimal("0.01")

    sessions = [CashSession(date(2024, 1, d), {"X": 10}, {"X": 0}, {"X": 1}) for d in (2, 3)]
    choices = iter([{"X": 1}, {}])
    rows = run_cash_weights(
        sessions, CashAccountPlan(date(2024, 1, 1), 100, 0, lambda a, b: next(choices), Gateway())
    )
    assert rows[0].holdings == {"X": 9}
    assert rows[0].cash == pytest.approx(8.191)
    assert rows[1].cash == pytest.approx(96.4)


def test_cash_config_rejects_invalid_before_provider_runs(monkeypatch):
    from copy import deepcopy
    from pathlib import Path

    import yaml

    from joseph_mini.cash_config import CashConfig, instantiate

    example = Path(__file__).resolve().parents[1] / "examples" / "cash_batch"
    monkeypatch.syspath_prepend(str(example))
    raw = yaml.safe_load((example / "config.yaml").read_text())
    for mutate in (
        lambda c: c["strategies"][0]["params"].update(factor="missing"),
        lambda c: c["strategies"][0].update(klass="missing"),
        lambda c: c["factors"].append(c["factors"][0]),
        lambda c: c.update(fee_bp=5),
    ):
        invalid = deepcopy(raw)
        mutate(invalid)
        with pytest.raises(ValueError):
            instantiate(CashConfig.model_validate(invalid))


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("params", "commission_bp", 5),
        ("params", "slippage_bp", 0),
        ("execution_costs", "fill_timing", "next_close"),
        ("execution_costs", "other", 1),
        ("execution_costs", "commission_bp", 10000),
        ("execution_costs", "commission_bp", float("nan")),
        ("execution_costs", "slippage_bp", -1),
        ("execution_costs", "slippage_bp", "5"),
    ],
)
def test_gateway_cost_schema_rejects_misplaced_or_invalid_values(section, key, value):
    from joseph_mini.cash_config import Gateway

    with pytest.raises(ValueError):
        Gateway.model_validate({"klass": "CashBarGateway", section: {key: value}})
