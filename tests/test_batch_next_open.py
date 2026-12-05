import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_batch_weights import _decision_rows, env_builder, rows, run, shanghai
from weight_stub import WeightStub


class NextOpenStub(WeightStub):
    decision_timing = "next_open"


@pytest.fixture
def env(tmp_path, monkeypatch):
    return env_builder(tmp_path, monkeypatch)


@pytest.fixture
def next_open(monkeypatch):
    import weight_stub

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", NextOpenStub)


def data_at(*clocks):
    data = rows()
    data["example-bars"] = [row for row in data["example-bars"] if row["timestamp"] in clocks]
    return data


def test_same_weights_use_selected_timing(tmp_path, env, monkeypatch):
    import weight_stub

    data = rows()
    same = run(tmp_path, env(data), output="same")
    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", NextOpenStub)
    later = run(tmp_path, env(data), output="next")
    assert same.manifest["instances"][0]["look_ahead_sensitive"] is True
    assert later.manifest["instances"][0]["look_ahead_sensitive"] is False
    assert _decision_rows(same, "2025-01-02#0")[3][0]["timestamp"].endswith("09:35:00")
    assert _decision_rows(later, "2025-01-02#0")[3][0]["timestamp"].endswith("15:00:00")


def test_cross_session_pending_fills_at_first_open(tmp_path, env, next_open):
    data = data_at(
        shanghai("2025-01-02", "15:00"),
        shanghai("2025-01-03", "09:35"),
        shanghai("2025-01-03", "15:00"),
    )
    result = run(tmp_path, env(data))
    fill = _decision_rows(result, "2025-01-02#0")[3][0]
    assert fill["timestamp"].startswith("2025-01-03T09:35")


def test_window_end_cancels_pending(tmp_path, env, next_open):
    data = data_at(shanghai("2025-01-02", "15:00"), shanghai("2025-01-03", "15:00"))
    # The last decision raises the weight, so its top-up order has no next bar.
    result = run(tmp_path, env(data, weights_by_day={"2025-01-03": 0.9}))
    order = _decision_rows(result, "2025-01-03#0")[2][0]
    assert (order["status"], order["reason"]) == ("CANCELLED", "window end")


def test_open_change_does_not_change_submission_or_prior_ledger(tmp_path, env, next_open):
    data = data_at(
        shanghai("2025-01-02", "09:55"),
        shanghai("2025-01-03", "09:35"),
        shanghai("2025-01-03", "15:00"),
    )
    data["example-bars"].append(
        {
            "day": "2025-01-02",
            "subject": "IF",
            "symbol": "IF",
            "timestamp": shanghai("2025-01-02", "09:55"),
            "close": 3000.0,
        }
    )
    for symbol in ("CFFEX.IF2502", "CFFEX.IF2503"):
        for clock in ("09:55", "10:05"):
            data["contract-bars-5m"].append(
                {
                    "day": "2025-01-02",
                    "subject": "IF",
                    "symbol": symbol,
                    "timestamp": shanghai("2025-01-02", clock),
                    "open": 3000.0,
                    "high": 3200.0,
                    "low": 2800.0,
                    "close": 3000.0,
                    "volume": 100.0,
                }
            )
    altered = deepcopy(data)
    for row in altered["contract-bars-5m"]:
        if row["symbol"] == "CFFEX.IF2502" and row["timestamp"] == shanghai("2025-01-02", "10:05"):
            row["open"] = 3100.0
    left = run(tmp_path, env(data), output="base")
    right = run(tmp_path, env(altered), output="altered")
    order1 = _decision_rows(left, "2025-01-02#0")[2][0]
    order2 = _decision_rows(right, "2025-01-02#0")[2][0]
    for field in ("decision_id", "symbol", "side", "quantity", "submitted_at"):
        assert order1[field] == order2[field]
    for name in ("ledger",):
        a = left.instances["strategy-1"].tables[name].to_pylist()
        b = right.instances["strategy-1"].tables[name].to_pylist()
        assert [r for r in a if r["timestamp"] <= "2025-01-02T10:00"] == [
            r for r in b if r["timestamp"] <= "2025-01-02T10:00"
        ]
    assert (
        _decision_rows(left, "2025-01-02#0")[3][0]["fill_price"]
        != _decision_rows(right, "2025-01-02#0")[3][0]["fill_price"]
    )


def test_importing_the_package_registers_nothing(tmp_path):
    import subprocess
    import sys

    code = (
        "import joseph_mini.trading as t, joseph_mini.trading.day_engine as d\n"
        "print(hasattr(t, 'set_default_fill_policy'))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
