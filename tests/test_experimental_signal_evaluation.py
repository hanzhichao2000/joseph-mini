import csv
import math
from datetime import date, timedelta

import numpy as np
import pytest

from joseph_mini.experimental.signal_evaluation import evaluate_signals, icir


def _labels(days, actuals, *, symbol="AU", horizon=5):
    rows = []
    for day, ret in zip(days, actuals, strict=True):
        rows.append(
            {
                "date": day.isoformat(),
                "entry": (day + timedelta(days=1)).isoformat(),
                "exit": (day + timedelta(days=6)).isoformat(),
                "actual": ret,
                "symbol": symbol,
                "horizon": horizon,
            }
        )
    return rows


def _signals_from_labels(labels, scores, *, model_id="model.one", available=None):
    rows = []
    for idx, (label, score) in enumerate(zip(labels, scores, strict=True)):
        ts = "" if available is None else available[idx]
        rows.append(
            {
                "date": label["date"],
                "available_at": ts,
                "symbol": label["symbol"],
                "score": score,
                "horizon": label["horizon"],
                "model_id": model_id,
                "fold": "fold-a",
            }
        )
    return rows


def test_grouping_default_equal_month_and_pooled_hand_computed():
    jan = [date(2025, 1, 6) + timedelta(days=i) for i in range(2)]
    feb = [date(2025, 2, 3) + timedelta(days=i) for i in range(4)]
    days = jan + feb
    actuals = [0.1, 0.2, 0.4, 0.3, 0.2, 0.1]
    scores = [1, 2, 10, 20, 30, 40]
    labels = _labels(days, actuals)
    times = [""] * 5 + ["2025-02-03T18:00:00+08:00"]
    signals = _signals_from_labels(labels, scores, available=times)

    default = evaluate_signals(signals, labels)
    equal = evaluate_signals(signals, labels, grouping="equal_month")
    pooled = evaluate_signals(signals, labels, grouping="pooled")

    m = default["metrics"][0]
    assert m["n"] == 6 and m["known_times"] == 1 and m["diagnostic"] is True
    assert m["rank_ic"] == pytest.approx(0.0)
    assert m["monthly_ic"] == pytest.approx({"2025-01": 1.0, "2025-02": -1.0})
    assert m["icir"] == pytest.approx(0.0)
    assert m["hits"] == 6 and m["hit_rate"] == 1.0 and m["valid_months"] == 2
    assert m["mae"] == pytest.approx((0.9 + 1.8 + 9.6 + 19.7 + 29.8 + 39.9) / 6)
    assert m["low_return"] == pytest.approx(0.225)
    assert m["high_return"] == pytest.approx(0.175)
    assert m["factor_return"] == pytest.approx(-0.05)
    by_group = {g["group"]: g for g in default["groups"]}
    assert by_group["low"]["n"] == by_group["high"]["n"] == 3
    assert by_group["low"]["mean_return"] == pytest.approx(0.225)
    assert by_group["high"]["mean_return"] == pytest.approx(0.175)

    assert default == equal
    pm = pooled["metrics"][0]
    assert pm["low_return"] == pytest.approx(0.7 / 3)
    assert pm["high_return"] == pytest.approx(0.2)
    assert pm["factor_return"] == pytest.approx(0.2 - 0.7 / 3)
    p_groups = {g["group"]: g for g in pooled["groups"]}
    assert p_groups["low"]["n"] == p_groups["high"]["n"] == 3
    for field in ("rank_ic", "monthly_ic", "icir", "hit_rate", "mae"):
        assert pm[field] == m[field]


def test_icir_rule_ddof1_and_threshold():
    vals = [0.1, -0.1, 0.2]
    std = float(np.std(vals, ddof=1))
    assert icir(dict(zip(("a", "b", "c"), vals, strict=True))) == pytest.approx(
        float(np.mean(vals)) / std
    )
    assert math.isnan(icir({"m": 0.5}))
    assert math.isnan(icir({"m1": 0.0, "m2": 1e-14}))
    assert math.isnan(icir({"m1": 0.2, "m2": 0.2}))
    boundary = icir({"m1": 0.0, "m2": 4e-12})
    assert boundary == pytest.approx(2e-12 / (4e-12 / math.sqrt(2)))
    assert math.isnan(icir({}))


def test_non_finite_pairs_dropped_and_exclusion_audit():
    base = date(2025, 3, 3)
    days = [base + timedelta(days=i) for i in range(30)]
    labels = _labels(days, [0.01 * ((i % 5) + 1) * (1 if i % 2 == 0 else -1) for i in range(30)])
    s1 = _signals_from_labels(labels, [float(i + 1) for i in range(30)], model_id="alpha+v1")
    s2 = _signals_from_labels(labels, [float(30 - i) for i in range(30)], model_id="cb/ctl")
    s1[25]["score"] = float("nan")
    s1[26]["score"] = float("inf")
    labels[23]["actual"] = float("nan")
    s1.append(dict(s1[0], date="2025-04-15"))
    s2.pop(19)

    result = evaluate_signals(s1 + s2, labels)
    nonfinite = [e for e in result["exclusions"] if e["reason"] == "non_finite_pair"]
    assert {(e["model_id"], e["date"].isoformat()) for e in nonfinite} == {
        ("alpha+v1", days[25].isoformat()),
        ("alpha+v1", days[26].isoformat()),
        ("alpha+v1", days[23].isoformat()),
        ("cb/ctl", days[23].isoformat()),
    }
    cov = {c["model_id"]: c for c in result["coverage"]}
    assert cov["alpha+v1"]["n_signals"] == 31
    assert cov["alpha+v1"]["missing_label"] == 1
    assert cov["alpha+v1"]["missing_signal"] == 0
    assert cov["alpha+v1"]["unpaired"] == 1
    assert cov["alpha+v1"]["n_paired"] == 26
    assert cov["cb/ctl"]["missing_signal"] == 1
    assert all(m["n"] == 26 for m in result["metrics"])
    assert all(m["valid_months"] == 1 for m in result["metrics"])


def test_missing_signal_unpaired_and_no_signal_series():
    days = [date(2025, 1, 2) + timedelta(days=i) for i in range(5)]
    labels = _labels(days, [-0.02, 0.03, 0.05, -0.06, 0.08], symbol="RB", horizon=3)
    labels += _labels(
        [date(2025, 2, 3) + timedelta(days=i) for i in range(3)],
        [0.01, 0.02, 0.03],
        symbol="ES",
        horizon=3,
    )
    s1 = _signals_from_labels(labels[:5], [1, 2, 3, 4, 5], model_id="m-1")
    s2 = _signals_from_labels(labels[:4], [2, 1, 4, 3], model_id="m-2")
    s1 = [r for r in s1 if r["date"] != "2025-01-04"]
    result = evaluate_signals(s1 + s2, labels)
    pairs = {(e["model_id"], e["reason"]) for e in result["exclusions"]}
    assert ("m-1", "missing_signal") in pairs and ("m-2", "missing_signal") in pairs
    assert any(e["reason"] == "unpaired" for e in result["exclusions"])
    no_series = [e for e in result["exclusions"] if e["reason"] == "no_signal_series"]
    assert len(no_series) == 3
    assert all(e["model_id"] == "" and e["symbol"] == "ES" for e in no_series)
    assert {m["symbol"] for m in result["metrics"]} == {"RB"}
    for table in ("trades", "equity", "summary", "annual"):
        assert result[table] == []


def test_degenerate_month_reasons_and_empty_metrics_raise():
    specs = [
        (date(2025, 1, 6), [1.0], [0.1]),
        (date(2025, 2, 3), [1.0, 2.0, 3.0], [0.1, 0.1, 0.1]),
        (date(2025, 3, 3), [2.0, 2.0, 2.0], [0.1, 0.2, 0.3]),
        (date(2025, 4, 1), [1.0, 2.0, 3.0, 4.0], [0.01, 0.02, 0.03, 0.04]),
    ]
    signals, labels = [], []
    for start, sc, rets in specs:
        days = [start + timedelta(days=i) for i in range(len(sc))]
        lab = _labels(days, rets)
        labels.extend(lab)
        signals.extend(_signals_from_labels(lab, sc))
    result = evaluate_signals(signals, labels)
    m = result["metrics"][0]
    assert m["valid_months"] == 1 and list(m["monthly_ic"]) == ["2025-04"]
    assert math.isnan(m["icir"])
    reasons = {(e["date"].month, e["reason"]) for e in result["exclusions"]}
    assert reasons == {
        (1, "insufficient_samples"),
        (2, "constant_label"),
        (3, "constant_score"),
    }
    assert result["coverage"][0]["excluded_months"] == 3

    shifted = [
        dict(
            l,
            date=(date(2026, 1, 1) + timedelta(days=i)).isoformat(),
            entry=(date(2026, 1, 2) + timedelta(days=i)).isoformat(),
            exit=(date(2026, 1, 7) + timedelta(days=i)).isoformat(),
        )
        for i, l in enumerate(labels)
    ]
    with pytest.raises(ValueError, match="common model dates"):
        evaluate_signals(signals, shifted)


def test_validation_provenance_duplicates_horizon_and_timestamps():
    days = [date(2025, 1, 6) + timedelta(days=i) for i in range(4)]
    labels = _labels(days, [0.1, -0.2, 0.3, -0.4], symbol="AU-RB-spread", horizon=10)
    signals = _signals_from_labels(labels, [1, -2, 3, -4], model_id="seed.7+arb")

    bad_prov = [dict(l, label_version="v1") for l in labels]
    with pytest.raises(ValueError):
        evaluate_signals(signals, bad_prov)
    mixed_prov = [
        dict(l, label_version="v2" if i == 0 else "v1", return_definition="open/open")
        for i, l in enumerate(labels)
    ]
    with pytest.raises(ValueError, match="inconsistent"):
        evaluate_signals(signals, mixed_prov)
    both_prov = [dict(l, label_version="v1", return_definition="open/open") for l in labels]
    assert len(evaluate_signals(signals, both_prov)["metrics"]) == 1

    with pytest.raises(ValueError, match="duplicate"):
        evaluate_signals(signals + [signals[0]], labels)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_signals(signals, labels + [labels[0]])
    with pytest.raises(ValueError):
        evaluate_signals([dict(s, horizon=0) for s in signals], labels)
    with pytest.raises(ValueError):
        evaluate_signals([dict(s, available_at="2025-01-06T18:00:00") for s in signals], labels)
    overlap = [dict(l) for l in labels]
    overlap[1]["entry"] = overlap[0]["entry"]
    with pytest.raises(ValueError, match="AU-RB-spread"):
        evaluate_signals(signals, overlap)
    with pytest.raises(ValueError, match="tercile"):
        evaluate_signals(signals, labels, grouping="tercile")


def test_csv_paths_and_subprocess_no_pandas(tmp_path):
    days = [date(2025, 1, 6) + timedelta(days=i) for i in range(4)]
    labels = _labels(days, [0.1, -0.2, 0.3, -0.4], symbol="RB", horizon=3)
    signals = _signals_from_labels(labels, [1, -2, 3, -4], model_id="m-9")
    sig_path, lab_path = tmp_path / "signals.csv", tmp_path / "labels.csv"
    with sig_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(signals[0]))
        writer.writeheader()
        writer.writerows(signals)
    with lab_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(labels[0]))
        writer.writeheader()
        writer.writerows(labels)
    result = evaluate_signals(sig_path, lab_path)
    assert result["metrics"][0]["n"] == 4 and result["metrics"][0]["symbol"] == "RB"

    import subprocess
    import sys

    code = (
        "import sys; import joseph_mini.experimental.signal_evaluation, "
        "joseph_mini.experimental.factor_evaluation; assert 'pandas' not in sys.modules"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


def test_equal_month_uses_valid_ic_months_only_d1_regression():
    days = [date(2025, 1, 2), date(2025, 1, 3), date(2025, 2, 3), date(2025, 2, 4)]
    labels = _labels(days, [0.2, 0.2, 0.4, 0.8], symbol="AU", horizon=5)
    signals = _signals_from_labels(labels, [1, 2, 1, 2], model_id="m-reg")

    equal = evaluate_signals(signals, labels, grouping="equal_month")
    m = equal["metrics"][0]
    assert m["valid_months"] == 1 and list(m["monthly_ic"]) == ["2025-02"]
    assert m["low_return"] == pytest.approx(0.4)
    assert m["high_return"] == pytest.approx(0.8)
    assert m["factor_return"] == pytest.approx(0.4)
    by_group = {g["group"]: g for g in equal["groups"]}
    assert by_group["low"]["n"] == by_group["high"]["n"] == 1
    assert by_group["low"]["mean_return"] == pytest.approx(0.4)
    assert by_group["high"]["mean_return"] == pytest.approx(0.8)
    assert any(e["reason"] == "constant_label" for e in equal["exclusions"])

    pooled = evaluate_signals(signals, labels, grouping="pooled")
    pm = pooled["metrics"][0]
    assert pm["low_return"] == pytest.approx(0.3)
    assert pm["high_return"] == pytest.approx(0.5)
    p_groups = {g["group"]: g for g in pooled["groups"]}
    assert p_groups["low"]["n"] == p_groups["high"]["n"] == 2


def test_common_valid_months_exclude_peer_constant_month_for_all_models():
    jan = [date(2025, 1, 6) + timedelta(days=i) for i in range(4)]
    feb = [date(2025, 2, 3) + timedelta(days=i) for i in range(4)]
    mar = [date(2025, 3, 3) + timedelta(days=i) for i in range(4)]
    actuals = [0.1, 0.2, 0.3, 0.4] * 3
    labels = _labels(jan + feb + mar, actuals)
    scores_a = [1, 2, 3, 4] + [7, 7, 7, 7] + [2, 1, 4, 3]
    scores_b = [1, 3, 2, 4] + [1, 2, 3, 4] + [4, 1, 3, 2]
    signals_a = _signals_from_labels(labels, scores_a, model_id="model-a")
    signals_b = _signals_from_labels(labels, scores_b, model_id="model-b")

    result = evaluate_signals(signals_a + signals_b, labels)
    by_model = {m["model_id"]: m for m in result["metrics"]}
    expected_a = {"2025-01": 1.0, "2025-03": pytest.approx(0.6)}
    expected_b = {"2025-01": pytest.approx(0.8), "2025-03": pytest.approx(-0.4)}
    assert by_model["model-a"]["monthly_ic"] == expected_a
    assert by_model["model-b"]["monthly_ic"] == expected_b
    assert set(by_model["model-a"]["monthly_ic"]) == set(by_model["model-b"]["monthly_ic"])
    assert all(m["valid_months"] == 2 for m in by_model.values())
    assert by_model["model-a"]["rank_ic"] == pytest.approx(0.8)
    assert by_model["model-b"]["rank_ic"] == pytest.approx(0.2)
    assert by_model["model-a"]["icir"] == pytest.approx(icir({"2025-01": 1.0, "2025-03": 0.6}))
    assert by_model["model-b"]["icir"] == pytest.approx(icir({"2025-01": 0.8, "2025-03": -0.4}))
    assert all(m["n"] == 12 for m in by_model.values())
    assert all(c["excluded_months"] == 1 for c in result["coverage"])
    exclusions = result["exclusions"]
    assert {
        (e["model_id"], e["reason"])
        for e in exclusions
        if e["reason"] in ("constant_score", "peer_constant_score")
    } == {("model-a", "constant_score"), ("model-b", "peer_constant_score")}
    assert any(
        e["model_id"] == "model-a" and e["reason"] == "constant_score" and e["date"] == feb[0]
        for e in exclusions
    )
    assert any(
        e["model_id"] == "model-b" and e["reason"] == "peer_constant_score" and e["date"] == feb[0]
        for e in exclusions
    )
