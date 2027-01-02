"""Prepare-only report source counters and PIT availability summaries."""

import hashlib
import json
import os
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, date, datetime
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from joseph_api import AuthDeclaration, RevisionFile, RevisionRecord, RevisionWindow
from joseph_dal import CapabilityDeclaration, CoverageCell, Window, publish_revision
from joseph_dal.counters import report_live_client_construction, report_transport_attempt
from joseph_dal.coverage import Coverage
from joseph_dal.preflight import GapError, PreflightResult
from joseph_dal.row_provider import RowFetchResult, RowProviderSpec
from joseph_dal.schemas import default_registry

from joseph_mini.batch import (
    _build_prepare_report,
    _merge_source_counters,
    run_batch,
    runtime_context,
)
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "counterfixture"
PLUGIN = "counter_fixture_report_plugin"
CALLS_ENV = "COUNTER_FIXTURE_CALLS"
DATA_ENV = "COUNTER_FIXTURE_DATA"
INSTRUMENTED_ENV = "COUNTER_FIXTURE_INSTRUMENTED"
SILENT_CAPABILITY_ENV = "COUNTER_FIXTURE_SILENT_CAPABILITY"
FEE_TIMEOUT_ENV = "COUNTER_FEE_TIMEOUT"
CREDENTIAL_ENV = f"JOSEPH_{SOURCE.upper()}_MARKER"
CAPABILITIES = ("trading-calendar", "example-bars")
TERMS_PROVIDER = "counter-terms"
CAT_PROVIDER = "counter-catalog"
SYMBOL = "CFFEX.IF2501"
PRODUCT = "CFFEX.IF"
CONVENTION_A = "historical-viewpoint-bar-end-not-real-time-arrival"
CONVENTION_B = "database-post-eod-not-real-time-arrival"


def _cell(capability: str, row: dict[str, Any]) -> CoverageCell:
    interval = 5 if capability in {"spot-bar-minute", "future-bar-minute"} else None
    return CoverageCell(capability, date.fromisoformat(row["day"]), row["subject"], interval)


class _Rows:
    def __init__(self, rows: list[dict[str, Any]], strip_fields: tuple[str, ...] = ()):
        self.coverage_data = json.dumps(rows, sort_keys=True).encode() if strip_fields else None
        content = [
            {key: value for key, value in row.items() if key not in strip_fields} for row in rows
        ]
        self.data = json.dumps(content, sort_keys=True).encode()
        self.digest = hashlib.sha256(self.data).hexdigest()

    def export(self, capability: str, window: Window, out_dir: Path) -> RevisionRecord:
        data_file = "rows.json"
        (out_dir / data_file).write_bytes(self.data)
        files = [RevisionFile(path=data_file, size=len(self.data), digest=self.digest)]
        if self.coverage_data is not None:
            (out_dir / "coverage.json").write_bytes(self.coverage_data)
            files.append(
                RevisionFile(
                    path="coverage.json",
                    size=len(self.coverage_data),
                    digest=hashlib.sha256(self.coverage_data).hexdigest(),
                )
            )
        digest = RevisionRecord.compute_content_digest(capability, "1", SOURCE, tuple(files))
        return RevisionRecord(
            revision_id=digest,
            capability_id=capability,
            schema_version="1",
            source=SOURCE,
            content_digest=digest,
            window=RevisionWindow(start=window.start, end=window.end),
            files=tuple(files),
        )


class _CounterProvider:
    provider_id = SOURCE
    transports = ("live",)
    supported_intervals = (5,)
    auth = AuthDeclaration(SOURCE, ("marker",))
    capabilities = tuple(
        CapabilityDeclaration(
            capability_id=name, schema_version="1", source=SOURCE, history_mode="by_date"
        )
        for name in CAPABILITIES
    )

    def __init__(self, *, credentials: Any):
        if credentials.field("marker") != "local-sample":
            raise ValueError("fixture authentication failed")

    @staticmethod
    def closed_week_before() -> date:
        return date(2026, 1, 5)

    @staticmethod
    def compatible(revision: Any) -> bool:
        return revision.record.schema_version == "1"

    @staticmethod
    def coverage(revision: Any) -> Coverage:
        capability = revision.record.capability_id
        with revision.open_verified("rows.json") as stream:
            rows = json.load(stream)
        return Coverage(SOURCE, "1", frozenset(_cell(capability, row) for row in rows), True)

    @staticmethod
    def iter_events(revision: Any, capability: str) -> Any:
        with revision.open_verified("rows.json") as stream:
            rows = json.load(stream)
        for row in rows:
            yield (
                _cell(capability, row),
                datetime.fromisoformat(row["timestamp"]).astimezone(UTC),
                row,
            )

    def acquire(self, cells: set[CoverageCell], *, target_dir: Path) -> tuple[Path, ...]:
        capability = next(iter(cells)).capability_id
        _log_source(capability)
        _report_instrumented(capability)
        data = json.loads(Path(os.environ[DATA_ENV]).read_text(encoding="utf-8"))
        rows = [row for row in data.get(capability, []) if _cell(capability, row) in cells]
        if not rows:
            return ()
        rows.sort(key=lambda row: (row["timestamp"], row.get("symbol") or ""))
        days = [_cell(capability, row).day for row in rows]
        batch = _Rows(rows)
        destination = target_dir / f"{capability}-{batch.digest}"
        publish_revision(
            batch,
            capability,
            Window(start=min(days), end=max(days)),
            destination,
            receipt_name="receipt.json",
        )
        return (destination,)


def _report_instrumented(capability: str) -> None:
    if os.environ.get(INSTRUMENTED_ENV, "1") == "1" and capability != os.environ.get(
        SILENT_CAPABILITY_ENV
    ):
        report_live_client_construction()
        report_transport_attempt("quotes", "ok", "initial", 4)
        report_transport_attempt("quotes", "failed", "retry", 4)
        report_transport_attempt("quotes", "ok", "retry", 4)
        report_transport_attempt("quotes", "ok", "page", 2)
        report_transport_attempt("quotes", "ok", "page", 2)


def _log_source(capability: str) -> None:
    if log_path := os.environ.get(CALLS_ENV):
        with Path(log_path).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"kind": "source", "capability": capability}) + "\n")


def _dt(value: Any) -> Any:
    return datetime.fromisoformat(value) if isinstance(value, str) else value


def _d(value: Any) -> Any:
    return date.fromisoformat(str(value)[:10]) if value is not None else None


def _row_spec(provider_id: str, capability: str, cell_key, fetch) -> RowProviderSpec:
    schema = default_registry().for_capability(capability)
    return RowProviderSpec(
        provider_id=provider_id,
        capability_id=capability,
        fields=schema.fields,
        pit_fields=schema.pit_fields,
        cell_key=cell_key,
        fetch=fetch,
        transports=("live",),
    )


def _terms_cell(row: dict[str, Any]) -> CoverageCell:
    return CoverageCell("execution-terms", _d(row["day"]), row.get("subject"))


def _terms_fetch(cells: set[CoverageCell]):
    capability = "execution-terms"
    _log_source(capability)
    fee_mode = os.environ.get(FEE_TIMEOUT_ENV)
    if fee_mode in {"timeout", "silent-timeout"}:
        if fee_mode == "timeout":
            report_live_client_construction()
            report_transport_attempt("fees", "failed", "initial", len(cells))
        raise TimeoutError("fee timeout")
    _report_instrumented(capability)
    dataset = json.loads(Path(os.environ[DATA_ENV]).read_text(encoding="utf-8")).get(capability, [])
    out = []
    for cell in sorted(cells, key=lambda item: (item.day, str(item.symbol))):
        for source in dataset:
            if _d(source["day"]) != cell.day:
                continue
            row = dict(source)
            row.update(day=cell.day, subject=cell.symbol)
            for key in ("effective_from", "effective_to"):
                if key in row:
                    row[key] = _d(row[key])
            for key in ("timestamp", "known_at"):
                if key in row:
                    row[key] = _dt(row[key])
            row["field_known_at"] = {
                k: _dt(v) for k, v in (row.get("field_known_at") or {}).items()
            }
            out.append(row)
    return out


def _cat_cell(row: dict[str, Any]) -> CoverageCell:
    return CoverageCell("future-contract-catalog", _d(row["day"]), row["product"])


def _cat_fetch(cells: set[CoverageCell]):
    capability = "future-contract-catalog"
    _log_source(capability)
    _report_instrumented(capability)
    dataset = json.loads(Path(os.environ[DATA_ENV]).read_text(encoding="utf-8")).get(capability, [])
    out = []
    clocks = {}
    for cell in sorted(cells, key=lambda item: (item.day, str(item.symbol))):
        latest = None
        for source in dataset:
            if _d(source["day"]) != cell.day or source.get("product") != cell.symbol:
                continue
            row = dict(source)
            row["day"] = cell.day
            for key in ("listing_date", "maturity_date"):
                if key in row:
                    row[key] = _d(row[key])
            for key in ("timestamp", "known_at"):
                if key in row:
                    row[key] = _dt(row[key])
            fka = {k: _dt(v) for k, v in (row.get("field_known_at") or {}).items()}
            fka.setdefault("symbol", row["known_at"])
            row["field_known_at"] = fka
            out.append(row)
            stamp = row["known_at"]
            latest = stamp if latest is None or stamp > latest else latest
        if latest is None:
            stamp = datetime.combine(cell.day, datetime.min.time(), tzinfo=UTC)
            latest = stamp
        clocks[cell] = latest
    return RowFetchResult(out, completeness=clocks)


_TERMS_SPEC = _row_spec(TERMS_PROVIDER, "execution-terms", _terms_cell, _terms_fetch)
_CAT_SPEC = _row_spec(CAT_PROVIDER, "future-contract-catalog", _cat_cell, _cat_fetch)


@pytest.fixture
def counter_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.syspath_prepend(str(ROOT / "examples" / "batch-fixture"))
    monkeypatch.syspath_prepend(str(ROOT / "tests"))
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / f"{PLUGIN}.py").write_text(
        "from batch_fixture import FixtureStrategy\n"
        "from test_prepare_only_report_counters import (\n"
        "    _CAT_SPEC, _CounterProvider, _TERMS_SPEC, CAT_PROVIDER, TERMS_PROVIDER\n"
        ")\n"
        f"DAL_PROVIDERS = {{{SOURCE!r}: _CounterProvider, TERMS_PROVIDER: _TERMS_SPEC, CAT_PROVIDER: _CAT_SPEC}}\n"
        'STRATEGIES = {"FixtureStrategy": FixtureStrategy}\n',
        encoding="utf-8",
    )

    data = json.loads((ROOT / "examples" / "batch-fixture" / "rows.json").read_text())
    data_path = tmp_path / "fixture-data.json"
    data_path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setenv(DATA_ENV, str(data_path))
    monkeypatch.setenv(INSTRUMENTED_ENV, "1")
    xdg = tmp_path / "xdg"
    env_file = xdg / "joseph" / ".env"
    env_file.parent.mkdir(parents=True)
    env_file.write_text(f"{CREDENTIAL_ENV}=local-sample\n", encoding="utf-8")
    env_file.chmod(0o600)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))

    config = {
        "plugins": [PLUGIN],
        "portfolios": [{"id": "equal", "klass": "EqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 200000}],
        "strategies": [
            {
                "id": "s1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "FixtureStrategy",
                "params": {"quantity": 1},
            }
        ],
        "start": "2025-01-02",
        "end": "2025-01-03",
        "trading_gateway": {"klass": "NaiveBarGateway", "params": {"fill_timing": "same_close"}},
        "dal": {
            "cache_dir": "cache",
            "sources": {
                **{name: [SOURCE] for name in CAPABILITIES},
                "execution-terms": [TERMS_PROVIDER],
                "future-contract-catalog": [CAT_PROVIDER],
            },
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    def write_data() -> None:
        data_path.write_text(json.dumps(data), encoding="utf-8")

    return {
        "config_path": config_path,
        "data": data,
        "write_data": write_data,
        "tmp_path": tmp_path,
    }


def _prepare(config_path: Path) -> tuple[int, dict[str, Any], str]:
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(["batch", "--path-config", str(config_path), "--prepare-only"])
    text = out.getvalue()
    if not text.strip():
        raise AssertionError(f"no report (code={code}): {err.getvalue()}")
    return code, json.loads(text), err.getvalue()


def test_cold_report_counts_transport_attempts(
    counter_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
):
    calls = counter_env["tmp_path"] / "cold.calls"
    monkeypatch.setenv(CALLS_ENV, str(calls))
    code, report, err = _prepare(counter_env["config_path"])
    assert code == 0, err

    entries = [json.loads(line) for line in calls.read_text().splitlines()]
    bar_acquisitions = sum(1 for e in entries if e["capability"] == "example-bars")
    assert bar_acquisitions >= 1

    top = report["source_counters"]
    assert top["measured"] is True
    assert top["attempts"] > 0 and top["attempts"] != top["dispatches"]
    assert top["dispatches"] == sum(
        report["capabilities"][cap]["source_counters"]["dispatches"]
        for cap in report["capabilities"]
    )
    assert top["observed_dispatches"] == top["dispatches"]
    assert "host_counters" not in report

    bar = report["capabilities"]["example-bars"]["source_counters"]
    assert bar["dispatches"] == bar_acquisitions
    assert bar["attempts"] == 5 * bar_acquisitions
    assert bar["measured"] is True
    assert bar["by_outcome"] == {"ok": 4 * bar_acquisitions, "failed": bar_acquisitions}
    assert bar["by_endpoint"] == {"quotes": 5 * bar_acquisitions}
    assert (bar["pages"], bar["retries"], bar["initial"]) == (
        2 * bar_acquisitions,
        2 * bar_acquisitions,
        bar_acquisitions,
    )
    assert bar["batch_sizes"] == {
        "min": 2,
        "max": 4,
        "sum": 16 * bar_acquisitions,
    }
    assert bar["live_client_constructions"] == bar_acquisitions
    assert all("pit_availability" not in entry for entry in report["capabilities"].values())


def test_warm_report_measured_with_zero_attempts(
    counter_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
):
    config_path = counter_env["config_path"]
    cold_code, cold_report, err = _prepare(config_path)
    assert cold_code == 0, err
    assert cold_report["source_counters"]["attempts"] > 0
    assert "WARNING: Preflight provider=counterfixture capability=trading-calendar" in err
    assert "checks the cache first" in err
    assert "WARNING: Preflight DAL acquisition dispatches:" in err

    warm_calls = counter_env["tmp_path"] / "warm.calls"
    monkeypatch.setenv(CALLS_ENV, str(warm_calls))
    warm_code, warm_report, err = _prepare(config_path)
    assert warm_code == 0, err
    assert warm_report["status"] == "prepared"
    assert "WARNING: Preflight provider=counterfixture capability=trading-calendar" in err
    assert "may request missing data" in err
    assert "acquisition dispatches:" not in err
    assert not warm_calls.exists(), warm_calls.read_text() if warm_calls.exists() else ""

    top = warm_report["source_counters"]
    assert top["measured"] is True
    assert top["attempts"] == 0
    assert top["live_client_constructions"] == 0
    assert top["dispatches"] == 0
    for entry in warm_report["capabilities"].values():
        assert entry["source_counters"]["measured"] is True
        assert entry["source_counters"]["attempts"] == 0


def test_uninstrumented_provider_is_measured_false(
    counter_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(INSTRUMENTED_ENV, "0")
    code, report, err = _prepare(counter_env["config_path"])
    assert code == 0, err

    top = report["source_counters"]
    assert top["measured"] is False
    assert top["attempts"] == 0
    assert top["dispatches"] > 0
    assert top["observed_dispatches"] == 0
    bar = report["capabilities"]["example-bars"]["source_counters"]
    assert bar["measured"] is False and bar["attempts"] == 0 and bar["dispatches"] > 0


def test_pit_summary_counts_conventions_and_preserves_provenance(
    counter_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    bars = counter_env["data"]["example-bars"]
    bars[0]["availability_convention"] = CONVENTION_A
    bars[1]["availability_convention"] = CONVENTION_A
    bars[2]["availability_convention"] = CONVENTION_B
    bars[3]["availability_convention"] = None
    for row in bars:
        row["field_known_at"] = "2025-01-01T09:00:00+00:00"
    counter_env["write_data"]()

    code, report, err = _prepare(counter_env["config_path"])
    assert code == 0, err
    expected_pit = {CONVENTION_A: 2, CONVENTION_B: 1, "actual_acquisition_clock": 1}
    assert report["capabilities"]["example-bars"]["pit_availability"] == expected_pit
    for cap, entry in report["capabilities"].items():
        if cap != "example-bars":
            assert "pit_availability" not in entry

    config_path = counter_env["config_path"]
    config = load_config(config_path)
    cold_base = tmp_path / "cold-base"
    cold_base.mkdir()
    cold_out = tmp_path / "cold-out"
    run_batch(config, base_dir=cold_base, output=cold_out, runtime=runtime_context(config))

    calls = tmp_path / "warm-normal.calls"
    monkeypatch.setenv(CALLS_ENV, str(calls))
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(tmp_path),
            str(ROOT / "src"),
            str(ROOT / "examples" / "batch-fixture"),
            str(ROOT / "tests"),
            env.get("PYTHONPATH", ""),
        ]
    )
    snippet = (
        "import sys; from joseph_mini.batch_cli import main; raise SystemExit(main(sys.argv[1:]))"
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            snippet,
            "batch",
            "--path-config",
            str(config_path),
            "--dir-output",
            str(tmp_path / "warm-out"),
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert not calls.exists(), calls.read_text() if calls.exists() else ""

    warm_out = tmp_path / "warm-out"
    cold_manifest = json.loads((cold_out / "manifest.json").read_text())
    warm_manifest = json.loads((warm_out / "manifest.json").read_text())
    assert (
        cold_manifest["instances"][0]["provenance"] == warm_manifest["instances"][0]["provenance"]
    )
    assert read_results(cold_out) == read_results(warm_out)

    stored_files = [
        path
        for path in (tmp_path / "cache").rglob("rows.json")
        if json.loads(path.read_text()) == bars
    ]
    assert stored_files, "prepared rows.json with unchanged PIT markers not found"


def test_counters_aggregate_skips_zero_attempt_min_and_omits_missing():
    zero = {
        "attempts": 0,
        "by_outcome": {"ok": 0, "failed": 0},
        "by_endpoint": {},
        "pages": 0,
        "retries": 0,
        "initial": 0,
        "batch_sizes": {"min": 0, "max": 0, "sum": 0},
        "live_client_constructions": 0,
        "dispatches": 0,
        "observed_dispatches": 0,
        "measured": True,
    }
    live = {
        "attempts": 2,
        "by_outcome": {"ok": 1, "failed": 1},
        "by_endpoint": {"quotes": 2},
        "pages": 1,
        "retries": 1,
        "initial": 0,
        "batch_sizes": {"min": 3, "max": 8, "sum": 11},
        "live_client_constructions": 1,
        "dispatches": 1,
        "observed_dispatches": 1,
        "measured": True,
    }
    merged = _merge_source_counters([zero, live])
    assert merged["batch_sizes"] == {"min": 3, "max": 8, "sum": 11}
    assert merged["attempts"] == 2 and merged["measured"] is True
    unmeasured = _merge_source_counters(
        [
            live,
            {**live, "dispatches": 1, "observed_dispatches": 0, "attempts": 0, "measured": False},
        ]
    )
    assert unmeasured["measured"] is False and unmeasured["dispatches"] == 2

    results = [
        (
            "example-bars",
            "p",
            PreflightResult((), [], {"status": "success", "read_policy": "local_first"}),
        ),
        (
            "spot-bar",
            "p",
            PreflightResult((), [], {"status": "success", "source_counters": {}}),
        ),
    ]
    cache = SimpleNamespace(admitted_results=results, pinned={}, windows={})
    report = _build_prepare_report(
        config=SimpleNamespace(dal=SimpleNamespace(sources={})),
        start=date(2025, 1, 2),
        end=date(2025, 1, 3),
        admission_cache=cache,
        instances=(),
        stage_order=(),
        stage_statuses={},
        current_stage=None,
    )
    assert "source_counters" not in report
    assert "source_counters" not in report["capabilities"]["example-bars"]
    assert "source_counters" not in report["capabilities"]["spot-bar"]


def test_failed_then_trimmed_calendar_counts_attempts_and_silent_failure(
    counter_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
):
    calendar = counter_env["data"]["trading-calendar"]
    assert calendar[0]["day"] == "2024-12-12"
    calendar.pop(0)
    counter_env["write_data"]()
    config_path = counter_env["config_path"]

    code1, report1, err1 = _prepare(config_path)
    assert code1 == 0 and report1["status"] == "prepared", err1
    top1 = report1["source_counters"]
    assert top1["attempts"] == 15
    assert top1["measured"] is True
    cal1 = report1["capabilities"]["trading-calendar"]
    assert cal1["source_counters"]["attempts"] == 5
    admitted_revisions = cal1["revisions"]

    code2, report2, err2 = _prepare(config_path)
    assert code2 == 0 and report2["status"] == "prepared", err2
    top2 = report2["source_counters"]
    assert top2["attempts"] == 5
    assert top2["dispatches"] >= 1
    assert top2["measured"] is True
    assert report2["capabilities"]["trading-calendar"]["revisions"] == admitted_revisions


def test_failed_silent_admission_keeps_aggregate_unmeasured(
    counter_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
):
    calendar = counter_env["data"]["trading-calendar"]
    calendar.pop(0)
    counter_env["write_data"]()
    monkeypatch.setenv(SILENT_CAPABILITY_ENV, "trading-calendar")

    code, report, err = _prepare(counter_env["config_path"])
    assert code == 0 and report["status"] == "prepared", err
    top = report["source_counters"]
    assert top["measured"] is False
    assert top["dispatches"] > top["observed_dispatches"]


def test_failed_execution_terms_report_counts_each_partial_run(
    counter_env: dict[str, Any],
):
    counter_env["data"]["execution-terms"] = []
    counter_env["write_data"]()
    config_path = counter_env["config_path"]

    code1, report1, _ = _prepare(config_path)
    assert code1 != 0 and report1["status"] != "prepared"
    assert report1["source_counters"]["attempts"] >= 5

    code2, report2, _ = _prepare(config_path)
    assert code2 != 0 and report2["status"] != "prepared"
    assert report2["source_counters"]["attempts"] == 5
    assert report2["source_counters"]["dispatches"] >= 1


def test_admit_raw_records_exception_manifest_once_without_recursing(monkeypatch, tmp_path: Path):
    import joseph_mini.batch_admission as admission_module
    from joseph_mini.batch import BatchError

    summary = {
        "attempts": 5,
        "dispatches": 1,
        "observed_dispatches": 1,
        "measured": True,
    }
    nested_summary = {**summary, "attempts": 99}

    err = GapError(set())
    err.manifest = {
        "capability_id": "example-bars",
        "source_counters": summary,
        "nested": {"source_counters": nested_summary},
    }
    cause = RuntimeError("inner")
    cause.manifest = {"source_counters": nested_summary}
    err.__cause__ = cause

    def boom(request):
        raise err

    monkeypatch.setattr(admission_module.joseph_dal, "admit_capabilities", boom)
    state = admission_module.AdmissionState.__new__(admission_module.AdmissionState)
    state.config = SimpleNamespace(dal=SimpleNamespace(expected_records={}, sources={}))
    state.failed_source_counters = []
    state.admitted_results = []
    state.pinned = {}
    state.windows = {}
    monkeypatch.setattr(state, "_request", lambda *a, **kw: object())
    monkeypatch.setattr(state, "_expected_subset", lambda *a, **kw: {})

    with pytest.raises(GapError) as caught:
        state._admit_raw(
            {"example-bars": (CoverageCell("example-bars", date(2025, 1, 2), "example"),)},
            tmp_path,
            expected_records={},
        )
    assert caught.value is err
    assert state.failed_source_counters == [("example-bars", summary)]
    assert state.admitted_results == []

    report = _build_prepare_report(
        config=SimpleNamespace(dal=SimpleNamespace(sources={})),
        start=date(2025, 1, 2),
        end=date(2025, 1, 3),
        admission_cache=state,
        instances=(),
        stage_order=(),
        stage_statuses={},
        current_stage=None,
        error=BatchError("failed"),
    )
    assert "capabilities" in report and report["capabilities"] == {}
    assert report["source_counters"]["attempts"] == 5


def test_fee_timeout_wrapped_manifest_counts_two_partial_runs(
    counter_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(FEE_TIMEOUT_ENV, "timeout")
    config_path = counter_env["config_path"]

    code1, report1, err = _prepare(config_path)
    assert code1 != 0 and report1["status"] != "prepared"
    assert "WARNING: Preflight provider=counter-terms capability=execution-terms" in err
    assert "may request missing data" in err
    top1 = report1["source_counters"]
    assert top1["attempts"] == 11
    assert top1["by_outcome"] == {"ok": 8, "failed": 3}
    assert top1["live_client_constructions"] == 3
    assert top1["measured"] is True

    code2, report2, _ = _prepare(config_path)
    assert code2 != 0 and report2["status"] != "prepared"
    top2 = report2["source_counters"]
    assert top2["attempts"] == 1
    assert top2["by_outcome"]["failed"] == 1
    assert top2["by_outcome"]["ok"] == 0
    assert top2["live_client_constructions"] == 1
    assert top2["measured"] is True


def test_fee_timeout_silent_variant_is_unmeasured(
    counter_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(FEE_TIMEOUT_ENV, "silent-timeout")
    code, report, _ = _prepare(counter_env["config_path"])
    assert code != 0 and report["status"] != "prepared"
    top = report["source_counters"]
    assert top["measured"] is False
    assert top["observed_dispatches"] < top["dispatches"]


def test_wrapper_counter_selection_prefers_outer_and_unmeasured_fallback():
    from joseph_dal import AdmissionError
    from joseph_dal.exceptions import DalHostError

    import joseph_mini.batch_admission as admission_module

    outer_summary = {"attempts": 3, "dispatches": 1, "observed_dispatches": 1, "measured": True}
    inner_summary = {"attempts": 7, "dispatches": 1, "observed_dispatches": 1, "measured": True}

    both_inner = DalHostError("inner")
    both_inner.manifest = {
        "capability_id": "execution-costs",
        "source_counters": inner_summary,
        "host_counters": {"dispatch_attempts": 1},
    }
    both_outer = AdmissionError("outer")
    both_outer.manifest = {
        "capability_id": "example-bars",
        "source_counters": outer_summary,
        "host_counters": {"dispatch_attempts": 1},
    }
    both_outer.__context__ = both_inner

    state = admission_module.AdmissionState.__new__(admission_module.AdmissionState)
    state.failed_source_counters = []
    state._record_failed_source_counters(both_outer, {"example-bars": ()})
    assert state.failed_source_counters == [("example-bars", outer_summary)]

    inner_unmeasured = DalHostError("inner-no-counters")
    inner_unmeasured.manifest = {"host_counters": {"dispatch_attempts": 1}}
    no_outer_counters = AdmissionError("outer-no-counters")
    no_outer_counters.manifest = {"host_counters": {"dispatch_attempts": 1}}
    no_outer_counters.__context__ = inner_unmeasured
    state.failed_source_counters.clear()
    state._record_failed_source_counters(no_outer_counters, {"execution-costs": ()})
    assert len(state.failed_source_counters) == 1
    cap, rec_summary = state.failed_source_counters[0]
    assert cap == "execution-costs"
    merged = _merge_source_counters([rec_summary])
    assert merged["measured"] is False and merged["attempts"] == 0

    plain = RuntimeError("plain")
    plain.manifest = {"host_counters": {"dispatch_attempts": 1}}
    plain.__context__ = both_inner
    state.failed_source_counters.clear()
    state._record_failed_source_counters(plain, {"example-bars": ()})
    assert len(state.failed_source_counters) == 1
    assert _merge_source_counters([state.failed_source_counters[0][1]])["measured"] is False
