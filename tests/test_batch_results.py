import json
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pytest
from cost_stub import Costs
from gateway_stub import gateway_engine as TradingDayEngine

from joseph_mini.batch_results import (
    BatchInstanceResult,
    read_results,
    reserve_output,
    write_results,
)
from joseph_mini.trading.models import Bar

START, END = date(2024, 1, 3), date(2024, 1, 4)
SYMBOL = "CFFEX.IF2401"


@pytest.fixture
def instance():
    engine = TradingDayEngine(
        initial_capital=10_000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0, fixed_per_lot=2),
    )
    results = []
    for day in (START, END):
        timestamp = datetime.combine(day, time(10))
        bar = Bar(
            timestamp=timestamp,
            open_time=timestamp - timedelta(minutes=5),
            trading_date=day,
            symbol=SYMBOL,
            open=100,
            high=100,
            low=100,
            close=100,
            volume=10,
        )
        result = engine.replay_target_day(
            trading_date=day,
            opportunities=[(SYMBOL, 1, {SYMBOL}, {SYMBOL: bar})],
            settlement_price={SYMBOL: 101},
            margin_rates={SYMBOL: 0.1},
            settlement_timestamp=datetime.combine(day, time(15)),
        )
        results.append((day, result))
    return BatchInstanceResult(
        "strategy-1",
        "Example",
        tuple(results),
        [{"capability": "bars", "provider": "fixture", "revisions": []}],
        "same_close",
    )


@pytest.mark.parametrize("expected_records", [{}, {"bars": "record.json"}])
def test_write_results_does_not_mutate_configuration(tmp_path, instance, expected_records):
    configuration = {"dal": {"expected_records": expected_records.copy()}}
    before = {"dal": {"expected_records": expected_records.copy()}}
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [instance], date_source="cli", configuration=configuration)
    assert configuration == before
    projected = json.loads((tmp_path / "run.json").read_text())["configuration"]["dal"]
    if expected_records:
        assert projected["expected_records"] == expected_records
    else:
        assert "expected_records" not in projected


def test_runtime_artifacts_contain_only_the_redacted_view(tmp_path, instance):
    reserve_output(tmp_path)
    redacted = {"JOSEPH_SAMPLE_SECRET": "***"}
    write_results(tmp_path, START, END, [instance], runtime_config=redacted)
    result = read_results(tmp_path)
    assert result.manifest["runtime"] == redacted
    assert result.run is None or result.run["runtime"] == redacted
    assert "secret-canary" not in json.dumps(result.manifest)


def test_round_trip_keeps_settlement_and_counts_cumulative_ledger_once(tmp_path, instance):
    cold, warm = tmp_path / "cold", tmp_path / "warm"
    warm.mkdir()
    for path in (cold, warm):
        reserve_output(path)
        write_results(path, START, END, [instance])

    result = read_results(cold)
    assert result == read_results(warm)
    published = result.instances["strategy-1"]
    assert published.summary == {
        "terminal_equity": instance.days[-1][1].capital,
        "total_fees": 2.0,
        "fill_count": 1,
    }
    assert result.manifest["instances"][0]["provenance"] == instance.provenance
    assert result.manifest["instances"][0]["look_ahead_sensitive"] is True
    assert published.tables["daily"]["trading_date"].to_pylist() == [START, END]
    assert published.tables["daily"]["fees"].to_pylist() == [2.0, 0.0]
    assert published.tables["fills"]["fee"].to_pylist() == [2.0]
    assert published.tables["positions"].num_rows == 2
    assert published.tables["ledger"].num_rows == len(instance.days[-1][1].entries)

    with pytest.raises(ValueError, match="new or empty"):
        reserve_output(cold)
    assert read_results(cold) == result


def test_flat_no_signal_days_keep_daily_equity(tmp_path):
    engine = TradingDayEngine(
        initial_capital=10_000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0, fixed_per_lot=2),
    )
    timestamp = datetime.combine(END, time(10))
    bar = Bar(
        timestamp=timestamp,
        open_time=timestamp - timedelta(minutes=5),
        trading_date=END,
        symbol=SYMBOL,
        open=100,
        high=100,
        low=100,
        close=100,
        volume=10,
    )
    later = bar.model_copy(
        update={
            "timestamp": timestamp + timedelta(minutes=5),
            "open_time": timestamp,
        }
    )
    targets = [(SYMBOL, 1, {SYMBOL}, {SYMBOL: bar}), (SYMBOL, 0, {SYMBOL}, {SYMBOL: later})]
    final_day = END + timedelta(days=1)
    days = tuple(
        (
            day,
            engine.replay_target_day(
                trading_date=day,
                opportunities=targets if day == END else [],
                settlement_price=100,
                margin_rates={SYMBOL: 0.1},
                settlement_timestamp=datetime.combine(day, time(15)),
                finalize=day == final_day,
            ),
        )
        for day in (START, END, final_day)
    )
    instance = BatchInstanceResult("strategy-1", "Example", days, [], "same_close")
    reserve_output(tmp_path)
    write_results(tmp_path, START, final_day, [instance])
    published = read_results(tmp_path).instances["strategy-1"]
    assert published.tables["daily"]["trading_date"].to_pylist() == [START, END, final_day]
    assert published.tables["daily"]["fill_count"].to_pylist() == [0, 2, 0]
    assert published.tables["daily"]["equity"].to_pylist() == [10_000.0, 9_996.0, 9_996.0]
    assert published.summary["terminal_equity"] == 9_996.0
    assert published.tables["ledger"]["entry_type"].to_pylist().count("INIT") == 1


def test_interrupted_publication_rejected(tmp_path, instance):
    reserve_output(tmp_path)
    (tmp_path / instance.instance_id).mkdir()
    with pytest.raises(ValueError, match="manifest.json"):
        read_results(tmp_path)
    with pytest.raises(ValueError, match="new or empty"):
        reserve_output(tmp_path)


@pytest.mark.parametrize("changed", ["version", "path", "missing", "corrupt"])
def test_reader_rejects_incompatible_or_missing_results(
    tmp_path: Path, instance: BatchInstanceResult, changed: str
):
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [instance])
    manifest = tmp_path / "manifest.json"
    fills = tmp_path / instance.instance_id / "fills.parquet"
    if changed == "missing":
        fills.unlink()
    elif changed == "corrupt":
        fills.write_bytes(b"invalid")
    else:
        document = json.loads(manifest.read_text())
        if changed == "version":
            document["format_version"] = "v2"
        else:
            document["instances"][0]["files"]["fills"] = "../fills.parquet"
        manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        read_results(tmp_path)


def _trace_instance(instance):
    from dataclasses import replace

    from joseph_mini.trading.oms import OrderSnapshot

    first_day, first = instance.days[0]
    rejected = OrderSnapshot(
        "target-2024-01-03-9-0",
        SYMBOL,
        "BUY",
        "OPEN",
        1.0,
        "REJECTED",
        0.0,
        None,
        "Insufficient funds for opening fee",
    )
    return replace(
        instance,
        days=((first_day, replace(first, orders=(*first.orders, rejected))), *instance.days[1:]),
        provenance=[
            {"capability": "trading_calendar", "provider": "fixture", "revisions": []},
            *instance.provenance,
        ],
        planning=[{"capability": "trading_calendar", "provider": "fixture", "revisions": []}],
        sessions=(START,),
        identity={"name": "Example"},
        decisions=[
            {
                "decision_id": f"{START}#0",
                "trading_date": START,
                "timestamp": datetime.combine(START, time(10)),
                "symbol": SYMBOL,
                "target_quantity": 1.0,
                "weight": 1.0,
                "inputs": {"reason": "breakout"},
            }
        ],
        decisions_recorded=True,
    )


def test_action_round_trip(tmp_path, instance):
    from dataclasses import replace

    from joseph_mini.trading.day_engine import OrderAction

    stamp = datetime.combine(START, time(11))
    action = OrderAction(START, stamp, "order-1", "decision-1", "cancel", "margin", 200.0, 150.0)
    day, result = instance.days[0]
    traced = replace(_trace_instance(instance), days=((day, replace(result, actions=(action,))),))
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [traced], date_source="cli", configuration={})
    table = read_results(tmp_path).instances["strategy-1"].tables["actions"]
    assert table.column_names == [
        "trading_date",
        "timestamp",
        "order_id",
        "decision_id",
        "action",
        "reason",
        "required_margin",
        "available_margin",
    ]
    assert table.to_pylist() == [
        {
            "trading_date": START,
            "timestamp": stamp.isoformat(),
            "order_id": "order-1",
            "decision_id": "decision-1",
            "action": "cancel",
            "reason": "margin",
            "required_margin": 200.0,
            "available_margin": 150.0,
        }
    ]


def test_orders_placement_clock_round_trip(tmp_path, instance):
    from dataclasses import replace

    day, result = instance.days[0]
    stamp = datetime.combine(day, time(10, 1))
    placed = replace(result.orders[0], placed_at=stamp)
    traced = _trace_instance(instance)
    rejected = traced.days[0][1].orders[-1]
    traced = replace(
        traced, days=((day, replace(result, orders=(placed, rejected))), *instance.days[1:])
    )
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [traced], date_source="cli", configuration={})
    orders = read_results(tmp_path).instances["strategy-1"].tables["orders"]
    assert orders.schema.field("placed_at").nullable
    assert orders["placed_at"].to_pylist()[0] == stamp.isoformat()
    assert all(value is None for value in orders["placed_at"].to_pylist()[1:])


def test_v3_reader_resolves_receipts_without_mutating_manifest(tmp_path, instance):
    from copy import deepcopy

    from joseph_mini.batch_results import resolve_manifest_receipts

    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [_trace_instance(instance)], date_source="cli")
    path = tmp_path / "manifest.json"
    document = json.loads(path.read_text())
    receipt = {"source": "fixture", "items": [1, 2]}
    document["format_version"] = "v3"
    document["receipts"] = {"key": receipt}
    document["instances"][0]["provenance"] = [
        {"receipt_ref": "key", "revisions": [{"receipt_ref": "key"}]}
    ]
    path.write_text(json.dumps(document))
    result = read_results(tmp_path)
    original = deepcopy(result.manifest)
    resolved = resolve_manifest_receipts(result.manifest)
    assert result.manifest == original
    assert "receipts" not in resolved
    assert resolved["format_version"] == "v3"
    assert resolved["instances"][0]["provenance"] == [
        {"receipt": receipt, "revisions": [{"receipt": receipt}]}
    ]
    resolved["instances"][0]["provenance"][0]["receipt"]["items"].append(3)
    assert result.manifest == original


@pytest.mark.parametrize(
    "case", ["missing", "dangling", "conflict", "non_dict", "v2_table", "v2_ref"]
)
def test_reader_rejects_invalid_receipt_references(tmp_path, instance, case):
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [_trace_instance(instance)], date_source="cli")
    path = tmp_path / "manifest.json"
    document = json.loads(path.read_text())
    document["format_version"] = "v3"
    document["receipts"] = {"key": {"value": 1}}
    source = document["instances"][0]["provenance"][0]
    if case == "missing":
        del document["receipts"]
    elif case == "dangling":
        source["revisions"] = [{"receipt_ref": "missing"}]
    elif case == "conflict":
        source.update(receipt_ref="key", receipt={"value": 2})
    elif case == "non_dict":
        document["receipts"] = {"key": 1}
    elif case == "v2_table":
        document["format_version"] = "v2"
    else:
        document["format_version"] = "v2"
        del document["receipts"]
        source["revisions"] = [{"receipt_ref": "key"}]
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        read_results(tmp_path)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_legacy_reader_rejects_null_receipts(tmp_path, instance, version):
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [instance], date_source="cli" if version == "v2" else None)
    path = tmp_path / "manifest.json"
    document = json.loads(path.read_text())
    document["format_version"] = version
    document["receipts"] = None
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="receipts table requires"):
        read_results(tmp_path)


def test_traced_writer_serializes_plain_receipt_json_values(tmp_path, instance):
    from pydantic import TypeAdapter

    from joseph_mini.batch_results import resolve_manifest_receipts

    receipt = {"day": date(2024, 1, 3), "timestamp": datetime(2024, 1, 3, 10, 30)}
    expected = TypeAdapter(dict[str, object]).dump_python(receipt, mode="json")
    reserve_output(tmp_path)
    write_results(
        tmp_path,
        START,
        END,
        [replace(instance, provenance=[{"receipt": receipt}])],
        date_source="cli",
    )
    manifest = read_results(tmp_path).manifest
    assert manifest["format_version"] == "v3"
    assert resolve_manifest_receipts(manifest)["instances"][0]["provenance"] == [
        {"receipt": expected}
    ]


def test_traced_writer_deduplicates_source_and_revision_receipts(tmp_path, instance):
    from joseph_mini.batch_results import _WindowReceipt, resolve_manifest_receipts

    receipt = _WindowReceipt({"source": "fixture", "revision_id": "r1", "content_digest": "abc"})
    provenance = [{"receipt": {}, "revisions": [{"receipt": receipt}, {"receipt": receipt}]}]
    reserve_output(tmp_path)
    write_results(
        tmp_path, START, END, [replace(instance, provenance=provenance)], date_source="cli"
    )
    manifest = read_results(tmp_path).manifest
    assert manifest["format_version"] == "v3"
    assert len(manifest["receipts"]) == 2
    source = manifest["instances"][0]["provenance"][0]
    assert source["revisions"][0]["receipt_ref"] == source["revisions"][1]["receipt_ref"]
    assert resolve_manifest_receipts(manifest)["instances"][0]["provenance"] == provenance


def test_v1_result_stays_readable_without_trace(tmp_path, instance):
    reserve_output(tmp_path / "out")
    write_results(tmp_path / "out", START, END, [instance])
    result = read_results(tmp_path / "out")
    assert result.manifest["format_version"] == "v1" and result.run is None
    assert set(result.instances["strategy-1"].tables) == {
        "daily",
        "fills",
        "positions",
        "ledger",
    }
    assert not (tmp_path / "out" / "run.json").exists()


def test_v3_publishes_trace_and_run_metadata(tmp_path, instance):
    from joseph_mini.batch_results import _project

    configuration = {
        "start": "2024-01-03",
        "dal": {"revisions": {"bars": [str(tmp_path.parent / "elsewhere" / "bars-rev")]}},
        "API_SECRET": "hidden-value",
        "note": f"see {Path.home() / 'private' / 'notes.txt'} and {tmp_path / 'inside.txt'}",
    }
    reserve_output(tmp_path / "out")
    write_results(
        tmp_path / "out",
        START,
        END,
        [_trace_instance(instance)],
        date_source="cli",
        configuration=configuration,
        base_dir=tmp_path,
    )
    result = read_results(tmp_path / "out")
    assert result.manifest["format_version"] == "v3"
    assert result.manifest["date_source"] == "cli" and result.manifest["run"] == "run.json"
    entry = result.manifest["instances"][0]
    assert entry["decisions_recorded"] is True
    assert entry["provenance"][0]["capability"] == "trading_calendar"
    tables = result.instances["strategy-1"].tables
    orders = tables["orders"].to_pylist()
    rejected = next(row for row in orders if row["status"] == "REJECTED")
    assert rejected["decision_id"] == "2024-01-03#9" and rejected["kind"] == "decision"
    assert rejected["reason"] == "Insufficient funds for opening fee"
    assert rejected["placed_at"] is None
    assert next(row for row in orders if row["status"] == "FILLED")["placed_at"] == (
        datetime.combine(START, time(10)).isoformat()
    )
    assert {row["decision_id"] for row in tables["decisions"].to_pylist()} == {f"{START}#0"}
    assert tables["decisions"].to_pylist()[0]["payload"] == '{"reason": "breakout"}'
    assert all(
        row["admitted_quantity"] == row["requested_quantity"]
        for row in tables["allocations"].to_pylist()
    )
    run = result.run
    assert run["date_source"] == "cli"
    assert run["strategies"][0]["identity"] == {"name": "Example"}
    assert run["strategies"][0]["sessions"] == ["2024-01-03"]
    assert run["versions"]["python"] and run["versions"]["joseph-mini"]
    recorded = run["configuration"]
    assert recorded["dal"]["revisions"]["bars"] == ["bars-rev"]
    assert recorded["API_SECRET"] == "[REDACTED]"
    assert recorded["note"] == "see notes.txt and inside.txt"
    assert "hidden-value" not in json.dumps(run) and str(Path.home()) not in json.dumps(run)
    assert _project({"a": ["/x/y/z.txt"]}, None) == {"a": ["z.txt"]}


def test_run_metadata_records_optional_installed_distributions(tmp_path, instance, monkeypatch):
    from importlib.metadata import PackageNotFoundError

    from joseph_mini import batch_results

    installed = {"joseph-alpha": "1.2.3", "joseph-trading-gw": "4.5.6"}

    def package_version(name):
        if name in installed:
            return installed[name]
        raise PackageNotFoundError(name)

    monkeypatch.setattr(batch_results, "version", package_version)
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [_trace_instance(instance)], date_source="cli")

    versions = read_results(tmp_path).run["versions"]
    assert {name: versions[name] for name in (*installed, "joseph-trading-gw-bar")} == {
        **installed,
        "joseph-trading-gw-bar": None,
    }


def test_v2_reader_accepts_legacy_run_metadata_without_input_bounds(tmp_path, instance):
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [_trace_instance(instance)], date_source="cli")
    manifest_path = tmp_path / "manifest.json"
    legacy_manifest = json.loads(manifest_path.read_text())
    legacy_manifest["format_version"] = "v2"
    del legacy_manifest["receipts"]
    manifest_path.write_text(json.dumps(legacy_manifest))
    legacy_run = {
        "format_version": 1,
        "start": START.isoformat(),
        "end": END.isoformat(),
        "date_source": "cli",
        "configuration": {},
        "strategies": [
            {
                "instance_id": "strategy-1",
                "klass": "Example",
                "identity": {"name": "Example"},
                "sessions": [START.isoformat(), END.isoformat()],
                "warmup_dates": [],
                "planning": [],
                "universe": {},
            }
        ],
        "versions": {"python": "3.13.0", "joseph-mini": "0.6.1"},
    }
    (tmp_path / "run.json").write_text(json.dumps(legacy_run), encoding="utf-8")

    result = read_results(tmp_path)

    assert result.manifest["format_version"] == "v2"
    assert "receipts" not in result.manifest
    assert result.run == legacy_run
    published = result.instances["strategy-1"]
    assert published.tables["daily"]["trading_date"].to_pylist() == [START, END]
    assert published.tables["decisions"]["decision_id"].to_pylist() == [f"{START}#0"]


def test_v2_reader_rejects_missing_run_file(tmp_path, instance):
    reserve_output(tmp_path / "out")
    write_results(tmp_path / "out", START, END, [instance], date_source="config")
    (tmp_path / "out" / "run.json").unlink()
    with pytest.raises(Exception, match="missing or invalid batch result file"):
        read_results(tmp_path / "out")


def test_write_json_caches_shared_window_receipts_with_byte_exact_output(tmp_path, monkeypatch):
    from joseph_mini.batch_results import _WindowReceipt, _write_json

    receipt = _WindowReceipt({"text": '雪 "quoted"', "items": [True, 2, 1.5, None, {}, []]})
    other = _WindowReceipt({"nested": {"empty": []}})
    doc = {
        "receipts": [receipt] * 20,
        "nested": {"items": [other, receipt, other]},
        "literal": "__RECEIPT_SENTINEL_0__",
        "keys": {True: "bool", 2: "int", 1.5: "float", None: "none"},
        "tuple": ([], {}),
    }
    expected = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode()
    original = json.dumps
    calls = []

    def spy(value, *args, **kwargs):
        if value is receipt:
            calls.append(value)
        return original(value, *args, **kwargs)

    monkeypatch.setattr(json, "dumps", spy)
    path = tmp_path / "fast.json"
    _write_json(path, doc)
    assert path.read_bytes() == expected
    assert json.loads(path.read_text()) == json.loads(expected)
    assert len(calls) == 2


def test_write_json_rejects_nan_and_circular_references(tmp_path):
    from joseph_mini.batch_results import _WindowReceipt, _write_json

    for index, value in enumerate((float("nan"), float("inf"), -float("inf"))):
        for inside in (False, True):
            doc = {
                "receipt": _WindowReceipt({"value": value} if inside else {}),
                "value": None if inside else value,
            }
            with pytest.raises(ValueError):
                _write_json(tmp_path / f"bad-{index}-{inside}.json", doc)
    circular = {}
    circular["self"] = circular
    for index, doc in enumerate(
        ({"cycle": circular}, {"receipt": _WindowReceipt(), "cycle": circular})
    ):
        with pytest.raises(ValueError, match="Circular reference detected"):
            _write_json(tmp_path / f"cycle-{index}.json", doc)
    with pytest.raises(TypeError):
        _write_json(tmp_path / "key.json", {"receipt": _WindowReceipt(), "keys": {(1,): 1}})


def test_manifest_document_round_trip_with_shared_window_receipts(tmp_path, instance):
    from joseph_mini.batch_results import _Manifest, _manifest_document, _WindowReceipt

    receipt = _WindowReceipt({"nested": ["雪", {}, []]})
    provenance = [
        {"capability": "bars", "provider": "fixture", "revisions": [{"receipt": receipt}]}
        for _ in range(3)
    ]
    instance = replace(instance, provenance=provenance)
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [instance])
    published = read_results(tmp_path)
    manifest = _Manifest.model_validate_json(json.dumps(published.manifest))
    for source in manifest.instances[0].provenance:
        source["revisions"][0]["receipt"] = receipt
    expected = (json.dumps(_manifest_document(manifest), indent=2, allow_nan=False) + "\n").encode()
    assert (tmp_path / "manifest.json").read_bytes() == expected
    assert published.manifest["instances"][0]["provenance"] == provenance
