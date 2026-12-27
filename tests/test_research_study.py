from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from joseph_alpha.components import Momentum
from joseph_dal import AdmissionRequest, CoverageCell, admit_capabilities
from joseph_dal.row_provider import RowFetchResult
from joseph_dal.row_registration import register_row_provider
from joseph_dal.schemas import default_registry
from test_batch_futures_v2 import BAR, sample_row, sample_spec, stamped

from joseph_mini.experimental.research import FactorRequest
from joseph_mini.experimental.research_study import FactorStudy, Review

DAYS = tuple(date(2025, 1, n) for n in (2, 3, 6, 7, 8))
A, B = "CFFEX.IF2502", "CFFEX.IF2503"
CUT = datetime(2025, 1, 3, 9, tzinfo=UTC)
ENTRY = datetime(2025, 1, 6, 1, 30, tzinfo=UTC)


def admitted(tmp_path, omit=()):
    def fetch(cells):
        events = []
        for cell in cells:
            row, clock = sample_row(BAR, cell.day, cell.symbol)
            row.update(close=3000.0 + DAYS.index(cell.day), high=3005.0)
            events.append(stamped(row, cell.day, cell.symbol, cell.symbol, clock))
        return RowFetchResult(events)

    def key(row):
        day = row["day"]
        return CoverageCell(
            BAR, date.fromisoformat(day) if isinstance(day, str) else day, row["symbol"]
        )

    provider = register_row_provider(
        sample_spec("study", BAR, key, fetch), registry=default_registry(), transports=("file",)
    )
    cells = {
        CoverageCell(BAR, day, symbol)
        for symbol in (A, B)
        for day in DAYS
        if (day, symbol) not in omit
    }
    return admit_capabilities(
        AdmissionRequest(
            demands={BAR: cells},
            sources={BAR: ["study"]},
            providers={"study": provider},
            work_dir=tmp_path / "work",
            cache_dir=tmp_path / "cache",
        )
    ).capability(BAR)


MATURE = ENTRY + timedelta(days=4)


def test_study(tmp_path):
    bars = admitted(tmp_path)
    study = FactorStudy(bars, sessions=DAYS, expiry={A: DAYS[2], B: DAYS[-1]})
    review = Review(DAYS[1], CUT, ENTRY, {"main": (A, None)})
    factors = [FactorRequest("mom", Momentum(1))]
    results = study.prepare([review], factors, horizons=[1, 2, 5], as_of=MATURE)
    assert results[0].score == pytest.approx(1 / 3000)
    assert results[0].actual == pytest.approx(2 / 3000)
    assert results[1].reason == "post_expiry"
    assert results[2].reason == "unmatured"
    cross = study.prepare(
        [review], factors, horizons=[2], as_of=MATURE, targets={(DAYS[1], "main"): B}
    )
    assert cross[0].actual == pytest.approx(3 / 3000)
    assert cross[0].contract == B and cross[0].asset == "main"
    assert (
        study.prepare([review], factors, horizons=[1], as_of=MATURE, targets={})[0].reason
        == "unresolved"
    )
    with pytest.raises(ValueError, match="maturity cutoff"):
        study.prepare([review], factors, horizons=[1])
    assert study.provenance


def test_study_missing_middle_and_late(tmp_path):
    study = FactorStudy(admitted(tmp_path, [(DAYS[3], B)]), sessions=DAYS, expiry={B: DAYS[-1]})
    review = Review(DAYS[1], CUT, ENTRY, {"main": (B, None)})
    factors = [FactorRequest("mom", Momentum(1))]
    assert study.prepare([review], factors, horizons=[3], as_of=MATURE)[0].reason == "crossed_gap"
    assert study.prepare([review], factors, horizons=[1], as_of=ENTRY)[0].reason == "unmatured"
    late = Review(DAYS[1], CUT - timedelta(hours=4), ENTRY, review.candidates)
    assert study.prepare([late], factors, horizons=[1], as_of=MATURE)[0].reason == "missing_close"


def test_virtual_review_and_frozen_outputs(tmp_path):
    from joseph_dal.universe_filter import Receipt, Resolved

    from joseph_mini.experimental.research_report import Output, evaluate_outputs

    receipt = Receipt("futures", "%1", "CFFEX.IF%1", "s", (), ("pin",), DAYS[1], DAYS[0], CUT, "1")
    main = Resolved(A, receipt)
    review = Review.from_resolutions(DAYS[1], CUT, ENTRY, {"logical": main})
    with pytest.raises(ValueError, match="visible"):
        Review.from_resolutions(DAYS[1], CUT - timedelta(hours=1), ENTRY, {"logical": main})
    study = FactorStudy(admitted(tmp_path), sessions=DAYS, expiry={A: DAYS[-1]})
    outputs = []
    for name, score in (("price", 0.01), ("sigma", 0.15)):
        path = tmp_path / f"{name}.csv"
        path.write_text(
            "date,available_at,symbol,score,horizon,model_id,fold\n"
            f"{DAYS[1]},{CUT.isoformat()},logical,{score},2,model,fold1\n"
        )
        factor = FactorRequest("model", "forecast", path=path, model_id="model", horizon=2)
        rows = study.prepare(
            [review],
            [factor],
            horizons=[2],
            as_of=MATURE if name == "price" else None,
            labels={(DAYS[1], "logical", 2): (0.12, None)} if name == "sigma" else None,
        )
        outputs.append(Output(name, "ratio", "v1", rows, returns=name == "price"))
    report = evaluate_outputs(outputs, sessions=DAYS)
    assert report["metrics"][1]["mae"] == pytest.approx(0.03)
    assert report["metrics"][0]["model_id"] == report["metrics"][1]["model_id"] == "model"
    assert {f["target"] for f in report["factors"]} == {"price"}


@pytest.mark.parametrize(
    ("cutoff", "entry", "valid"),
    [
        (datetime(2025, 1, 3, 9, tzinfo=UTC), datetime(2025, 1, 3, 10, tzinfo=UTC), True),
        (
            datetime.fromisoformat("2025-01-03T09:00:00+00:00"),
            datetime.fromisoformat("2025-01-03T10:00:00+01:00"),
            False,
        ),
        (datetime(2025, 1, 3, 11, tzinfo=UTC), datetime(2025, 1, 3, 10, tzinfo=UTC), False),
        (datetime(2025, 1, 3, 9), datetime(2025, 1, 3, 10, tzinfo=UTC), False),
        (datetime(2025, 1, 3, 9, tzinfo=UTC), datetime(2025, 1, 3, 10), False),
        (
            datetime(2025, 11, 2, 1, 30, tzinfo=ZoneInfo("America/New_York"), fold=0),
            datetime(2025, 11, 2, 1, 30, tzinfo=ZoneInfo("America/New_York"), fold=1),
            True,
        ),
        (
            datetime(2025, 11, 2, 1, 30, tzinfo=ZoneInfo("America/New_York"), fold=1),
            datetime(2025, 11, 2, 1, 30, tzinfo=ZoneInfo("America/New_York"), fold=0),
            False,
        ),
    ],
)
def test_observe_and_prepare_share_strict_instant_boundary(tmp_path, cutoff, entry, valid):
    from joseph_mini.experimental.research import observe

    study = FactorStudy(admitted(tmp_path), sessions=DAYS, expiry={A: DAYS[-1]})
    review = Review(DAYS[1], cutoff, entry, {})

    def direct():
        return observe([], DAYS[1], cutoff, entry, {}, [])

    def prepared():
        return study.prepare([review], [], horizons=[1], labels={})

    if valid:
        assert direct() == []
        assert prepared() == []
    else:
        with pytest.raises(ValueError, match="cutoff and entry"):
            direct()
        with pytest.raises(ValueError, match="cutoff and entry"):
            prepared()


def test_fall_back_does_not_make_later_inputs_visible():
    from joseph_dal.universe_filter import Receipt, Resolved

    from joseph_mini.experimental.research import DailyClose, observe

    cutoff = datetime(2025, 11, 2, 1, 30, tzinfo=ZoneInfo("America/New_York"))
    later = cutoff.replace(fold=1)
    day = cutoff.date()
    previous = day - timedelta(days=1)
    receipt = Receipt("futures", "%1", "CFFEX.IF%1", "s", (), ("pin",), day, previous, later, "1")
    with pytest.raises(ValueError, match="visible"):
        Review.from_resolutions(day, cutoff, later, {"asset": Resolved(A, receipt)})
    rows = [DailyClose(A, previous, cutoff, 100), DailyClose(A, day, later, 101)]
    points = observe(
        rows,
        day,
        cutoff,
        later,
        {"asset": (A, None)},
        [FactorRequest("mom", Momentum(1))],
        sessions=[previous, day],
    )
    assert points[0].reason == "missing_close"
