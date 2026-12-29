import copy
from datetime import date, timedelta

import pytest

from joseph_mini.experimental.signal_charts import render_signal_charts
from joseph_mini.experimental.signal_evaluation import evaluate_signals


def inputs(count=8):
    dates = [date(2025, 1, 27) + timedelta(days=i) for i in range(count)]
    labels = [
        {
            "date": d,
            "entry": d + timedelta(days=1),
            "exit": d + timedelta(days=2),
            "symbol": s,
            "horizon": h,
            "actual": (i % 7 - 3) / 100,
        }
        for s, h in [("AU", 1), ("RB", 5)]
        for i, d in enumerate(dates)
    ]
    signals = [
        {
            "date": r["date"],
            "symbol": r["symbol"],
            "horizon": r["horizon"],
            "model_id": m,
            "available_at": "",
            "fold": "f",
            "score": (i * k % 11 - 5) / 10,
        }
        for m, k in [("model<A", 2), ("modelB", 3)]
        for i, r in enumerate(labels)
        if m != "modelB" or r["date"] != dates[-1]
    ]
    return signals, labels


def test_five_charts_use_existing_tables_and_escape():
    signals, labels = inputs()
    result = evaluate_signals(signals, labels)
    before = copy.deepcopy(result)
    for symbol, horizon in [("AU", 1), ("RB", 5)]:
        charts = render_signal_charts(result, symbol=symbol, horizon=horizon)
        assert charts.count("<svg") == 5
        assert "model&lt;A" in charts and "model<A" not in charts
        assert "<script" not in charts
        assert charts.count('<figure class="chart">') == 5
    assert result == before


@pytest.mark.parametrize("damage", ["missing", "wrong_day"])
def test_inconsistent_exclusions_fail(damage):
    signals, labels = inputs()
    result = evaluate_signals(signals, labels)
    if damage == "missing":
        result["exclusions"] = []
    else:
        row = next(r for r in result["exclusions"] if r["reason"] == "unpaired")
        row["date"] -= timedelta(days=1)
    with pytest.raises(ValueError, match="exclusions"):
        render_signal_charts(result, symbol="AU", horizon=1)


def test_nonfinite_and_constant_months():
    signals, labels = inputs()
    signals[0]["score"] = float("inf")
    for row in signals:
        if row["symbol"] == "AU" and row["model_id"] == "model<A":
            row["score"] = 1.0 if row is not signals[0] else float("inf")
    result = evaluate_signals(signals, labels)
    charts = render_signal_charts(result, symbol="AU", horizon=1)
    assert charts.count("<svg") == 2
    assert "nan" not in charts.lower() and "inf" not in charts.lower()


def test_long_series_samples_whole_dates():
    signals, labels = inputs(602)
    result = evaluate_signals(signals, labels)
    charts = render_signal_charts(result, symbol="AU", horizon=1)
    scatter = charts.split("信号值与未来收益散点", 1)[1].split("</figure>", 1)[0]
    assert "每个日期保留全部模型" in scatter
    assert scatter.count("<circle") % 2 == 0


def test_chart_module_has_no_reverse_or_dataframe_dependency():
    import ast
    from pathlib import Path

    source = Path(__file__).parents[1] / "src/joseph_mini/experimental/signal_charts.py"
    tree = ast.parse(source.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        assert all(not name.startswith(("pandas", "joseph_copilot")) for name in names)


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ([1.7e308, 1.7e308, -1.7e308], [2**-0.5, 2**-0.5, -(2**0.5)]),
        ([1.0e308, 1.4e308, 1.7e308], [-1.278724026, 0.116247638, 1.162476388]),
        ([-1.7e308, -1.4e308, -1.0e308], [-1.162476388, -0.116247638, 1.278724026]),
        ([1.7e308, 1.7e308, 1.7e308], [0.0, 0.0, 0.0]),
        ([1.7976931348623157e308] * 3, [0.0, 0.0, 0.0]),
        (
            [1.7976931348623157e308, 1.7976931348623157e308, -1.7976931348623157e308],
            [2**-0.5, 2**-0.5, -(2**0.5)],
        ),
    ],
)
def test_extreme_finite_scores_render_and_preserve_relative_positions(scores, expected):
    import math
    import re
    import xml.etree.ElementTree as ET

    from joseph_mini.experimental.signal_charts import _zscores

    days = [date(2025, 1, 1) + timedelta(days=i) for i in range(3)]
    labels = [
        {
            "date": d,
            "entry": d + timedelta(days=1),
            "exit": d + timedelta(days=2),
            "symbol": "AU",
            "horizon": 1,
            "actual": (i + 1) / 100,
        }
        for i, d in enumerate(days)
    ]
    signals = [
        {
            "date": day,
            "symbol": "AU",
            "horizon": 1,
            "available_at": "",
            "fold": "f",
            "model_id": "extreme",
            "score": score,
        }
        for day, score in zip(days, scores, strict=True)
    ]
    original = copy.deepcopy((signals, labels))
    result = evaluate_signals(signals, labels)
    charts = render_signal_charts(result, symbol="AU", horizon=1)
    assert (signals, labels) == original
    assert not re.search(r"(?i)\b(?:nan|inf)\b", charts)
    root = ET.fromstring(f"<div>{charts}</div>")
    scatter = next(
        f for f in root.findall("figure") if "信号值与未来收益散点" in "".join(f.itertext())
    )
    circles = scatter.findall(".//circle")
    assert len(circles) == len(scores)
    positions = [float(circle.attrib["cx"]) for circle in circles]
    for i in range(len(scores)):
        for j in range(len(scores)):
            if scores[i] < scores[j]:
                assert positions[i] < positions[j]
            elif scores[i] == scores[j]:
                assert positions[i] == positions[j]
    assert all(math.isfinite(value) for value in positions)
    series = next(
        f for f in root.findall("figure") if "信号与未来收益时间序列" in "".join(f.itertext())
    )
    lines = series.findall(".//polyline")
    model_points = [
        tuple(map(float, point.split(","))) for point in lines[1].attrib["points"].split()
    ]
    assert len(model_points) == len(scores)
    for i in range(len(scores)):
        for j in range(len(scores)):
            if scores[i] < scores[j]:
                assert model_points[i][1] > model_points[j][1]
            elif scores[i] == scores[j]:
                assert model_points[i][1] == model_points[j][1]
    assert all(math.isfinite(x) and math.isfinite(y) for x, y in model_points)
    assert _zscores(scores) == pytest.approx(expected, abs=1e-8)


def test_maximum_float_and_adjacent_values():
    import math
    import sys

    from joseph_mini.experimental.signal_charts import _bounds, _zscores

    maximum = sys.float_info.max
    adjacent = math.nextafter(maximum, 0.0)
    assert _zscores([maximum] * 3) == [0.0] * 3
    assert _zscores([maximum, adjacent, adjacent]) == pytest.approx(
        [2**0.5, -(2**-0.5), -(2**-0.5)]
    )
    for values in ([maximum, -maximum], [maximum] * 3, [-maximum] * 3):
        low, high = _bounds(values, include_zero=False, pad=0.12)
        assert math.isfinite(low) and math.isfinite(high)
        assert low < high and low <= min(values) <= max(values) <= high


def _extreme_actual_result(actuals, scores=None):
    scores = scores if scores is not None else list(range(len(actuals)))
    dates = [date(2025, 1, 1) + timedelta(days=i) for i in range(len(actuals))]
    labels = [
        {
            "date": d,
            "entry": d + timedelta(days=1),
            "exit": d + timedelta(days=2),
            "symbol": "AU",
            "horizon": 1,
            "actual": actual,
        }
        for d, actual in zip(dates, actuals, strict=True)
    ]
    signals = [
        {
            "date": d,
            "symbol": "AU",
            "horizon": 1,
            "available_at": "",
            "fold": "f",
            "model_id": "model<A",
            "score": score,
        }
        for d, score in zip(dates, scores, strict=True)
    ]
    return evaluate_signals(signals, labels)


def _group_figure(charts):
    import xml.etree.ElementTree as ET

    root = ET.fromstring(f"<div>{charts}</div>")
    return next(
        (
            figure
            for figure in root.findall("figure")
            if "高 / 低信号组平均收益对比" in "".join(figure.itertext())
        ),
        None,
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_extreme_finite_actual_labels_preserve_sign_and_magnitude(reverse):
    import re

    scores = [2, 1, 0] if reverse else [0, 1, 2]
    result = _extreme_actual_result([1e307, 1.1e307, 1.2e307], scores)
    before = copy.deepcopy(result)
    charts = render_signal_charts(result, symbol="AU", horizon=1)
    figure = _group_figure(charts)
    assert figure is not None and len(figure.findall(".//rect")) == 2
    content = " ".join(figure.itertext())
    assert "+1e+307×100%" in content and "+1.2e+307×100%" in content
    assert ("-2e+306×100%" if reverse else "+2e+306×100%") in content
    assert not re.search(r"(?i)\b(?:nan|inf)\b", charts)
    assert result == before


def test_all_overflowed_group_metrics_produce_explicit_figure():
    result = _extreme_actual_result([1e308 + i * 1e307 for i in range(8)])
    before = copy.deepcopy(result)
    figure = _group_figure(render_signal_charts(result, symbol="AU", horizon=1))
    assert figure is not None
    assert "指标不可用" in " ".join(figure.itertext())
    assert len(figure.findall(".//rect")) == 0
    assert result == before


def test_partly_unavailable_groups_keep_valid_bar_and_no_samples_stay_absent():
    result = _extreme_actual_result([0.01, 0.02, 0.03])
    result["groups"][0]["mean_return"] = float("inf")
    result["metrics"][0]["factor_return"] = float("nan")
    figure = _group_figure(render_signal_charts(result, symbol="AU", horizon=1))
    assert figure is not None and len(figure.findall(".//rect")) == 1
    assert "指标不可用" in " ".join(figure.itertext())
    no_samples = _extreme_actual_result([0.01, 0.02, 0.03], [1, 1, 1])
    assert _group_figure(render_signal_charts(no_samples, symbol="AU", horizon=1)) is None


def test_negative_extreme_actuals_and_unavailable_spread_keep_bars():
    result = _extreme_actual_result([-1.2e307, -1.1e307, -1e307])
    result["metrics"][0]["factor_return"] = float("inf")
    figure = _group_figure(render_signal_charts(result, symbol="AU", horizon=1))
    assert figure is not None and len(figure.findall(".//rect")) == 2
    content = " ".join(figure.itertext())
    assert "-1.2e+307×100%" in content and "-1e+307×100%" in content
    assert "高减低指标不可用" in content
    assert "inf" not in content.lower()


def test_empty_group_is_not_reported_as_unavailable():
    result = _extreme_actual_result([0.01, 0.02, 0.03])
    result["groups"][0]["n"] = 0
    result["groups"][0]["mean_return"] = float("nan")
    result["metrics"][0]["factor_return"] = float("nan")
    figure = _group_figure(render_signal_charts(result, symbol="AU", horizon=1))
    assert figure is not None and len(figure.findall(".//rect")) == 1
    content = " ".join(figure.itertext())
    assert "指标不可用" not in content
