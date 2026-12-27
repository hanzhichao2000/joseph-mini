import json
from dataclasses import asdict, replace
from datetime import UTC, date, datetime, timedelta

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


def test_local_months_and_cross_market_instants():
    from calendar import monthrange
    from math import isnan
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    days = [date(y, m, monthrange(y, m)[1]) for y in range(2009, 2025) for m in range(1, 13)]
    days = [d - timedelta(days=max(0, d.weekday() - 4)) for d in days]
    samples = [
        Sample(
            d,
            datetime(d.year, d.month, d.day, 16, tzinfo=ny),
            "US",
            "US",
            "model",
            1,
            float(i),
            float(i),
            None,
        )
        for i, d in enumerate(days)
    ]
    factor = evaluate_outputs(
        [Output("price", "ratio", "v1", samples, returns=True)], sessions=days
    )["factors"][0]
    assert [p["period"] for p in factor["periods"]] == [d.strftime("%Y-%m") for d in days]
    assert len(factor["periods"]) == 192
    assert factor["valid_periods"] == 0
    assert all(p["events"] == 1 and isnan(p["rank_ic"]) for p in factor["periods"])

    us_day, cn_day = date(2020, 1, 31), date(2020, 2, 1)
    instant = datetime(2020, 2, 1, 1, tzinfo=UTC)
    rows = [
        Sample(us_day, instant.astimezone(ny), "US", "US", "model", 1, 1.0, 1.0, None),
        Sample(
            cn_day,
            instant.astimezone(ZoneInfo("Asia/Shanghai")),
            "CN",
            "CN",
            "model",
            1,
            2.0,
            2.0,
            None,
        ),
        Sample(
            us_day,
            datetime(2020, 1, 31, 1, tzinfo=UTC),
            "OTHER",
            "OTHER",
            "model",
            1,
            3.0,
            3.0,
            None,
        ),
    ]
    item = Output("price", "ratio", "v1", rows, returns=True)
    sessions = [us_day, cn_day]
    factors = evaluate_outputs([item], sessions=sessions)["factors"]
    periods = {f["asset"]: f["periods"][0]["period"] for f in factors}
    assert periods == {"US": "2020-01", "CN": "2020-02", "OTHER": "2020-01"}
    cross = evaluate_outputs([item], sessions=sessions, mode="cross_sectional")["factors"][0]
    assert [p["events"] for p in cross["periods"]] == [1, 2]
    assert cross["valid_periods"] == 1


def test_cutoff_identity_across_days_and_dst_fold():
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    days = [date(2020, 11, 1), date(2020, 11, 2)]
    first = datetime(2020, 11, 1, 1, 30, tzinfo=ny, fold=0)
    second = first.replace(fold=1)
    row = Sample(days[0], first, "US", "US", "model", 1, 1.0, 1.0, None)
    duplicate = replace(row, day=days[1])
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_outputs(
            [Output("price", "ratio", "v1", [row, duplicate], returns=True)], sessions=days
        )
    candidate = Output("price", "ratio", "v1", [row], returns=True)
    baseline = Output(
        "price",
        "ratio",
        "v1",
        [replace(row, factor_id="ref", cutoff=first.astimezone(UTC))],
        returns=True,
    )
    evaluate_outputs([candidate, baseline], sessions=days, baseline="ref", lag=0)
    baseline.samples[0] = replace(baseline.samples[0], cutoff=second)
    with pytest.raises(ValueError, match="cutoff"):
        evaluate_outputs([candidate, baseline], sessions=days, baseline="ref", lag=0)
