"""Lake preparation guidance keeps planned cells and real DAL gap evidence distinct."""

import json
import os
import subprocess
from datetime import date
from types import SimpleNamespace

from joseph_dal import CoverageCell
from joseph_dal.preflight import GapError
from joseph_dal.row_provider import RowProviderSpec

from joseph_mini.batch_prepare import _build_prepare_report
from joseph_mini.batch_providers import BatchError


def report(sources, instances=(), error=None):
    providers = {}
    for capability, names in sources.items():
        for name in names:
            spec = RowProviderSpec(
                provider_id=name,
                capability_id=capability,
                fields=(),
                pit_fields=(),
                cell_key=lambda row: None,
                fetch=lambda cells: None,
                evidence_type="snapshot" if name.startswith("lake_") else "receipt",
            )
            providers[name] = SimpleNamespace(provider=SimpleNamespace(row_spec=spec))
    return _build_prepare_report(
        config=SimpleNamespace(dal=SimpleNamespace(sources=sources)),
        start=date(2025, 1, 2),
        end=date(2025, 1, 3),
        admission_cache=SimpleNamespace(
            admitted_results=[], pinned={}, windows={}, providers=providers
        ),
        instances=instances,
        stage_order=["calendar-planning", "demand-admission"],
        stage_statuses={"calendar-planning": "completed"},
        current_stage="demand-admission",
        error=error,
    )


def test_lake_gap_and_planned_requests_are_distinct_and_extractable(tmp_path):
    first = CoverageCell("spot-bar", date(2025, 1, 2), "SSE.000001")
    second = CoverageCell("spot-bar", date(2025, 1, 3), "SSE.000001")
    try:
        try:
            raise GapError({second})
        except GapError as exc:
            raise ValueError("admission failed") from exc
    except ValueError as exc:
        error = BatchError("failed")
        error.__cause__ = exc
    result = report(
        {"spot-bar": ["lake_spot_bar"]},
        [SimpleNamespace(demands={"spot-bar": {first, second}})],
        error,
    )
    assert result["status"] == "partial"
    advice = result["lake"]
    assert len(advice["planned"][0]["request"]["cells"]) == 2
    assert advice["reported_gap_cells"] == [
        {"capability_id": "spot-bar", "day": "2025-01-03", "symbol": "SSE.000001"}
    ]
    assert advice["gap_requests"][0]["request"]["cells"] == advice["reported_gap_cells"]
    report_path, request_path = tmp_path / "report.json", tmp_path / "request.json"
    report_path.write_text(json.dumps(result))
    env = {
        **os.environ,
        "REPORT": str(report_path),
        "REQUEST": str(request_path),
        "GROUP": "gap_requests",
        "INDEX": "0",
    }
    subprocess.run(advice["commands"][0], shell=True, check=True, env=env)
    assert json.loads(request_path.read_text()) == advice["gap_requests"][0]["request"]
    assert "source" in advice["request_fields_needed"]
    assert "backfill-plan" in advice["commands"][1]
    assert "--authorize-target" in advice["commands"][3]


def test_early_failure_no_invented_demands_and_non_lake_is_unchanged():
    cell = CoverageCell("trading-calendar", date(2025, 1, 2), None)
    err = BatchError("calendar unavailable")
    err.__cause__ = GapError({cell})
    result = report({"trading-calendar": ["lake_trading_calendar"]}, error=err)
    assert result["lake"]["planned"] == []
    assert result["lake"]["gap_requests"][0]["request"]["cells"][0]["day"] == "2025-01-02"
    assert "unresolved" in result["lake"]["limitations"]
    assert "lake" not in report({"trading-calendar": ["other"]}, error=err)
    assert "lake" not in report({"trading-calendar": ["other", "lake_trading_calendar"]}, error=err)


def test_intervals_and_instances_are_not_merged():
    cap = "spot-bar-minute"
    one = CoverageCell(cap, date(2025, 1, 2), "SSE.000001", 1)
    five = CoverageCell(cap, date(2025, 1, 2), "SSE.000001", 5)
    instances = [SimpleNamespace(demands={cap: {one, five}}), SimpleNamespace(demands={cap: {one}})]
    result = report({cap: ["lake_spot_bar_minute"]}, instances)
    entries = result["lake"]["planned"]
    assert [(e["instance_index"], e["request"]["interval"]) for e in entries] == [
        (0, 1),
        (0, 5),
        (1, 1),
    ]


def test_lake_plan_parser_accepts_extracted_cells_without_acquisition(tmp_path, capsys):
    import pytest

    lake = pytest.importorskip("joseph_dal_lake.library")
    cell = CoverageCell("spot-bar", date(2025, 1, 2), "SSE.000001")
    advice = report(
        {"spot-bar": ["lake_spot_bar"]},
        [SimpleNamespace(demands={"spot-bar": {cell}})],
    )["lake"]
    request = dict(advice["planned"][0]["request"])
    root = tmp_path / "library"
    root.mkdir()
    request_file = tmp_path / "request.json"
    request_file.write_text(json.dumps(request))
    with pytest.raises(ValueError, match="request requires explicit"):
        lake.main([str(root), "backfill-plan", str(request_file)])
    request.update(
        source_family="synthetic",
        market="CN",
        exchange="SSE",
        source="synthetic-source",
        provider="synthetic-provider",
        timezone="UTC",
        units="units",
        transform="identity",
        symbol_mapping="identity",
    )
    request_file.write_text(json.dumps(request))
    assert lake.main([str(root), "backfill-plan", str(request_file)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["request"]["cells"] == request["cells"]
    assert plan["batches"] == [
        {"start": "2025-01-02", "end": "2025-01-02", "symbols": ["SSE.000001"]}
    ]
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan))
    assert lake.main([str(root), "backfill-execute", str(plan_file), "--strict-local"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["missing"]
    assert result["pin"] is None


def test_lake_batch_cli_reports_snapshot_scope_gap(tmp_path, monkeypatch, capsys):
    import hashlib

    import pytest
    import yaml

    lake = pytest.importorskip("joseph_dal_lake")
    import test_batch_futures_v2 as fixture

    from joseph_mini.batch_cli import main

    monkeypatch.setattr(
        fixture, "snap_reader", lambda cap: getattr(lake, "lake_" + cap.replace("-", "_"))
    )
    path, ref, _ = fixture.configure_bundle(tmp_path, monkeypatch, label="advice")
    capsys.readouterr()  # Discard the synthetic bundle seeding requests.
    doc = yaml.safe_load(path.read_text())
    bundle_path = ref.path
    bundle = json.loads(bundle_path.read_text())
    bundle["roles"][fixture.BAR]["scope"] = [
        row for row in bundle["roles"][fixture.BAR]["scope"] if row["day"] == "2025-01-02"
    ]
    bundle_path.write_text(json.dumps(bundle, sort_keys=True))
    doc["dal"]["manifest"]["sha256"] = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    doc["start"], doc["end"] = "2025-01-02", "2025-01-03"
    path.write_text(yaml.safe_dump(doc))
    assert main(["batch", "--path-config", str(path), "--prepare-only"]) != 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert "ERROR: Lake coverage gap; preflight stopped" in captured.err
    assert f"provider={doc['dal']['sources'][fixture.BAR][0]}" in captured.err
    assert fixture.BAR in captured.err and "2025-01-03" in captured.err
    assert "symbol=" in captured.err and "backfill-plan" in captured.err
    assert "WARNING: Preflight provider=" not in captured.err
    assert result["status"] == "partial"
    gaps = result["lake"]["reported_gap_cells"]
    assert any(c["capability_id"] == fixture.BAR and c["day"] == "2025-01-03" for c in gaps)
    assert any(entry["capability"] == fixture.BAR for entry in result["lake"]["planned"])


def test_security_admission_gap_before_planning_reports_nonzero(tmp_path, monkeypatch, capsys):
    import test_daily_securities as fixture

    import joseph_mini.batch as batch_module
    import joseph_mini.batch_prepare as prepare_module
    from joseph_mini.batch_cli import main

    path, _, _ = fixture._build_controlled_manifest(tmp_path, monkeypatch)
    cap = "spot-bar"
    cell = CoverageCell(cap, date.fromisoformat(fixture.MS_DAYS[0]), fixture.MS_SYMS[0])
    monkeypatch.setattr(batch_module, "_lake_capabilities", lambda config, providers: {cap})
    monkeypatch.setattr(prepare_module, "_lake_capabilities", lambda config, providers: {cap})

    def fail_security(*args, **kwargs):
        raise GapError({cell})

    monkeypatch.setattr(batch_module, "admit_security_strategy", fail_security)
    assert main(["batch", "--path-config", str(path), "--prepare-only"]) != 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "failed"
    assert result["lake"]["planned"] == []
    assert result["lake"]["reported_gap_cells"][0]["symbol"] == fixture.MS_SYMS[0]
    assert (
        result["lake"]["gap_requests"][0]["request"]["cells"]
        == result["lake"]["reported_gap_cells"]
    )
    assert "security admission failed" in result["error"]

    def invalid_evidence(*args, **kwargs):
        raise ValueError("untrusted provider detail")

    monkeypatch.setattr(batch_module, "admit_security_strategy", invalid_evidence)
    assert main(["batch", "--path-config", str(path), "--prepare-only"]) != 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "failed"
    assert "manifest digest" in result["error"]
    assert "untrusted provider detail" not in result["error"]
    assert result["lake"]["reported_gap_cells"] == []
    assert result["lake"]["planned"] == []


def test_lake_gap_reports_provider_and_actionable_stop():
    cell = CoverageCell("spot-bar-minute", date(2025, 1, 2), "SYNTH.A", 5)
    error = BatchError("admission failed")
    error.__cause__ = GapError({cell})
    result = report({"spot-bar-minute": ["lake_bars"]}, error=error)
    advice = result["lake"]
    assert advice["status"] == "ERROR: Lake coverage gap; preflight stopped"
    assert advice["gap_providers"] == {"spot-bar-minute": "lake_bars"}
    assert advice["reported_gap_cells"][0]["interval"] == 5
    assert "backfill-plan" in advice["instructions"]
    assert "not automatically" in advice["instructions"]
