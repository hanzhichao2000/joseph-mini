import json
from dataclasses import asdict, replace
from datetime import UTC, date, datetime

import pytest

from joseph_mini.experimental.paired import paired_loss_comparison
from joseph_mini.experimental.research_report import Output, evaluate_outputs, main
from joseph_mini.experimental.research_study import Sample

DAYS = [date(2025, 3, n) for n in range(3, 10)]


def output(target="price", model="candidate", asset="A"):
    rows = [
        Sample(
            day,
            datetime(day.year, day.month, day.day, 8, tzinfo=UTC),
            asset,
            asset,
            model,
            5,
            i * 0.01 if model == "candidate" else 0.0,
            (i + 1) * 0.01,
            None,
        )
        for i, day in enumerate(DAYS)
    ]
    return Output(target, "ratio", "v1", rows, returns=target == "price")


def test_dual_outputs_and_cli(tmp_path, capsys):
    outputs = [
        output(target, model) for target in ("price", "sigma") for model in ("candidate", "ref")
    ]
    report = evaluate_outputs(outputs, sessions=DAYS, baseline="ref", lag=2)
    assert len(report["comparisons"]) == 2
    ref = paired_loss_comparison([0.01] * 7, [0.01 * (i + 1) for i in range(7)], lag=2)
    for k, v in asdict(ref).items():
        assert report["comparisons"][0][k] == pytest.approx(v)
    assert {r["target"] for r in report["factors"]} == {"price"}
    assert len(report["metrics"]) == 4
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "outputs": [asdict(o) for o in outputs],
                "sessions": DAYS,
                "baseline": "ref",
                "lag": 2,
            },
            default=str,
        )
    )
    main([str(path)])
    result = json.loads(capsys.readouterr().out)
    assert result["comparisons"][0]["n"] == 7
    assert result["comparisons"][0]["lag"] == 2


def test_exclusions_and_per_asset_comparison():
    o = output()
    o.samples[1] = replace(o.samples[1], reason="post_expiry", actual=None)
    o.samples[3] = replace(o.samples[3], reason="missing_close", score=None)
    result = evaluate_outputs([o, output(model="ref")], sessions=DAYS, baseline="ref", lag=1)
    assert result["comparisons"][0]["reason"] == "internal_gap"
    assert result["comparisons"][0]["n"] == 5
    assert "lower" not in result["comparisons"][0]
    assert result["coverage"][0]["business"] == 1
    assert result["coverage"][0]["engineering"] == 1
    other = output(asset="B")
    o.samples.extend(other.samples)
    result = evaluate_outputs([o], sessions=DAYS, mode="cross_sectional")
    assert len(result["factors"]) == 1
    assert len(evaluate_outputs([o], sessions=DAYS)["factors"]) == 2


def test_refuse_mixed_or_duplicate():
    for bad in (
        output("sigma", "ref"),
        replace(output(model="ref"), unit="bp"),
        replace(output(model="ref"), label_version="v2"),
    ):
        with pytest.raises(ValueError):
            evaluate_outputs([output(), bad], sessions=DAYS, baseline="ref", lag=2)
    ref = output(model="ref")
    ref.samples[1] = replace(ref.samples[1], actual=99)
    with pytest.raises(ValueError, match="label"):
        evaluate_outputs([output(), ref], sessions=DAYS, baseline="ref", lag=2)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_outputs([output(), output()], sessions=DAYS)
