import json
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pytest
from cost_stub import Costs
from gateway_stub import gateway_engine as TradingDayEngine

from joseph_mini.batch_results import (
    BatchInstanceResult,
    build_results,
    read_results,
    reserve_output,
    write_results,
)
from joseph_mini.trading.day_engine import DayResult, SizingRecord
from joseph_mini.trading.models import Bar

START, END = date(2024, 1, 3), date(2024, 1, 4)
SYMBOL = "CFFEX.IF2401"
OTHER = "CFFEX.IF2402"
FUNDED_COLUMNS = ("cash", "receivable", "positions_value", "corporate_actions")
requires_actions = pytest.mark.skipif(
    not hasattr(DayResult, "corporate_actions"),
    reason="the engine does not record DayResult.corporate_actions yet",
)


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
        True,
    )


def test_instance_requires_decision_lookahead_metadata() -> None:
    assert "look_ahead_sensitive" in BatchInstanceResult.__dataclass_fields__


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
        "warnings": [
            {
                "code": "window_end_open_positions",
                "positions": [
                    {"symbol": SYMBOL, "direction": "LONG", "quantity": 1.0},
                ],
            }
        ],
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


@pytest.mark.parametrize("traced", [False, True])
def test_build_results_is_the_reader_view_of_what_write_results_publishes(
    tmp_path, instance, traced
):
    published = tmp_path / "out"
    reserve_output(published)
    date_source = "cli" if traced else None
    write_results(published, START, END, [instance], date_source=date_source)
    files = sorted(item.relative_to(published) for item in published.rglob("*"))
    memory = build_results(START, END, [instance], date_source=date_source)
    assert memory == read_results(published)
    assert memory.manifest["format_version"] == ("v3" if traced else "v1")
    assert (memory.run is not None) is traced
    assert sorted(item.relative_to(published) for item in published.rglob("*")) == files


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
    instance = BatchInstanceResult("strategy-1", "Example", days, [], "same_close", True)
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
            {"capability": "trading-calendar", "provider": "fixture", "revisions": []},
            *instance.provenance,
        ],
        planning=[{"capability": "trading-calendar", "provider": "fixture", "revisions": []}],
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
    assert entry["provenance"][0]["capability"] == "trading-calendar"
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


def _published(tmp_path, instance, *, trace=True):
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [instance], date_source="cli" if trace else None)
    return read_results(tmp_path).instances["strategy-1"].tables["daily"]


@pytest.mark.parametrize("trace", [False, True])
def test_daily_publishes_funded_facts_as_recorded_and_never_zero_fills(tmp_path, instance, trace):
    first_day, first = instance.days[0]
    second_day, second = instance.days[1]
    funded = replace(first, cash=10.03, market_value=99_850.0, receivables=12.5, capital=99_872.53)
    partial = replace(second, cash=None, market_value=99_900.0, receivables=0.0)
    traced = _trace_instance(instance) if trace else instance

    daily = _published(
        tmp_path, replace(traced, days=((first_day, funded), (second_day, partial))), trace=trace
    )

    assert daily["trading_date"].to_pylist() == [START, END]
    assert daily["cash"].to_pylist() == [10.03, None]
    assert daily["receivable"].to_pylist() == [12.5, 0.0]
    assert daily["positions_value"].to_pylist() == [99_850.0, 99_900.0]
    assert daily["corporate_actions"].to_pylist() == [None, None]
    assert daily["equity"].to_pylist() == [99_872.53, second.capital]
    assert all(daily.schema.field(name).nullable for name in FUNDED_COLUMNS)
    assert all(daily.schema.field(name).type == pa.float64() for name in FUNDED_COLUMNS[:3])
    assert daily.schema.field("corporate_actions").type == pa.string()


@pytest.mark.parametrize("trace", [False, True])
def test_unfunded_days_leave_funded_facts_null(tmp_path, instance, trace):
    daily = _published(tmp_path, _trace_instance(instance) if trace else instance, trace=trace)

    for name in FUNDED_COLUMNS:
        assert daily[name].to_pylist() == [None, None]
    assert daily.schema.field("cash").type == pa.float64()


def test_sizing_trace_links_targets_to_decisions_and_keeps_both_days(tmp_path, instance):
    first_day, first = instance.days[0]
    second_day, second = instance.days[1]
    first_sizing = SizingRecord(
        targets=((SYMBOL, 1.0, 0.0), (OTHER, 0.0, 100.0)),
        budget=100_000.0,
        prices={SYMBOL: 10.0, OTHER: 20.0},
        lot_sizes={SYMBOL: 100, OTHER: 100},
        multipliers={SYMBOL: 1.0, OTHER: 1.0},
        fees=((SYMBOL, 4997.0, 2.4985), (SYMBOL, 4900.0, 2.45)),
        sized=(4997.0, 0.0),
    )
    second_sizing = SizingRecord(
        targets=((SYMBOL, 0.5, 4997.0),),
        budget=100_010.0,
        prices={SYMBOL: 10.0},
        lot_sizes={SYMBOL: 100},
        multipliers={SYMBOL: 1.0},
        fees=(),
        sized=(5001.0,),
    )
    # The decision was made at the first close; its request was sized next session
    # without any order reaching the gateway.
    traced = replace(
        _trace_instance(instance),
        days=(
            (first_day, replace(first, sizing=(first_sizing,))),
            (second_day, replace(second, sizing=(second_sizing,))),
        ),
        decisions=[
            *[_trace_instance(instance).decisions[0]],
            {
                "decision_id": f"{END}#0",
                "trading_date": START,
                "timestamp": datetime.combine(END, time(15)),
                "symbol": SYMBOL,
                "weight": 0.5,
                "inputs": {"boundary": START.isoformat()},
            },
        ],
    )
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [traced], date_source="cli")
    result = read_results(tmp_path)

    assert result.manifest["instances"][0]["files"]["sizing"] == "strategy-1/sizing.parquet"
    sizing = result.instances["strategy-1"].tables["sizing"]
    assert sizing.column_names == [
        "trading_date",
        "decision_date",
        "decision_id",
        "sizing_index",
        "target_index",
        "symbol",
        "weight",
        "held_quantity",
        "budget",
        "price",
        "lot_size",
        "multiplier",
        "sized_quantity",
        "fee_estimates",
    ]
    first_row, second_row, third_row = sizing.to_pylist()
    assert first_row == {
        "trading_date": START,
        "decision_date": START,
        "decision_id": f"{START}#0",
        "sizing_index": 0,
        "target_index": 0,
        "symbol": SYMBOL,
        "weight": 1.0,
        "held_quantity": 0.0,
        "budget": 100_000.0,
        "price": 10.0,
        "lot_size": 100,
        "multiplier": 1.0,
        "sized_quantity": 4997.0,
        "fee_estimates": json.dumps(
            [
                {"symbol": SYMBOL, "signed_quantity": 4997.0, "fee": 2.4985},
                {"symbol": SYMBOL, "signed_quantity": 4900.0, "fee": 2.45},
            ]
        ),
    }
    assert second_row == {
        "trading_date": START,
        "decision_date": None,
        "decision_id": f"{START}#1",
        "sizing_index": 0,
        "target_index": 1,
        "symbol": OTHER,
        "weight": 0.0,
        "held_quantity": 100.0,
        "budget": 100_000.0,
        "price": 20.0,
        "lot_size": 100,
        "multiplier": 1.0,
        "sized_quantity": 0.0,
        "fee_estimates": first_row["fee_estimates"],
    }
    assert third_row == {
        "trading_date": END,
        "decision_date": START,
        "decision_id": f"{END}#0",
        "sizing_index": 0,
        "target_index": 0,
        "symbol": SYMBOL,
        "weight": 0.5,
        "held_quantity": 4997.0,
        "budget": 100_010.0,
        "price": 10.0,
        "lot_size": 100,
        "multiplier": 1.0,
        "sized_quantity": 5001.0,
        "fee_estimates": "[]",
    }
    decisions = result.instances["strategy-1"].tables["decisions"].to_pylist()
    assert [(row["decision_id"], row["trading_date"]) for row in decisions] == [
        (f"{START}#0", START),
        (f"{END}#0", START),
    ]
    orders = result.instances["strategy-1"].tables["orders"].to_pylist()
    assert not [row for row in orders if row["trading_date"] == END]
    assert sizing.schema.field("decision_date").nullable
    assert sizing.schema.field("sized_quantity").nullable
    assert not sizing.schema.field("budget").nullable


def test_sizing_request_that_contradicts_its_decision_record_is_rejected(tmp_path, instance):
    first_day, first = instance.days[0]
    sized = replace(
        _trace_instance(instance),
        days=(
            (
                first_day,
                replace(
                    first,
                    sizing=(
                        SizingRecord(
                            targets=((SYMBOL, 1.0, 0.0), (OTHER, 0.0, 100.0)),
                            budget=100_000.0,
                            prices={SYMBOL: 10.0, OTHER: 20.0},
                            lot_sizes={SYMBOL: 100, OTHER: 100},
                            multipliers={SYMBOL: 1.0, OTHER: 1.0},
                            fees=(),
                            sized=(4997.0, 0.0),
                        ),
                    ),
                ),
            ),
            *instance.days[1:],
        ),
        decisions=[
            *_trace_instance(instance).decisions,
            {
                "decision_id": f"{START}#1",
                "trading_date": START,
                "timestamp": datetime.combine(START, time(15)),
                "symbol": SYMBOL,
                "weight": 0.0,
                "inputs": {},
            },
        ],
    )
    reserve_output(tmp_path)

    with pytest.raises(ValueError, match="sizing request 1 on 2024-01-03 is CFFEX.IF2402"):
        write_results(tmp_path, START, END, [sized], date_source="cli")

    assert not (tmp_path / "manifest.json").exists()


def test_sizing_table_is_absent_without_sizing_records(tmp_path, instance):
    traced = _trace_instance(instance)
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [traced], date_source="cli")
    result = read_results(tmp_path)

    assert "sizing" not in result.manifest["instances"][0]["files"]
    assert "sizing" not in result.instances["strategy-1"].tables
    assert not (tmp_path / "strategy-1" / "sizing.parquet").exists()

    first_day, first = instance.days[0]
    sized = replace(
        instance,
        days=(
            (
                first_day,
                replace(
                    first,
                    sizing=(
                        SizingRecord(
                            targets=((SYMBOL, 1.0, 0.0),),
                            budget=10_000.0,
                            prices={SYMBOL: 100.0},
                            lot_sizes={SYMBOL: 1},
                            multipliers={SYMBOL: 10.0},
                            fees=(),
                            sized=(9.0,),
                        ),
                    ),
                ),
            ),
            *instance.days[1:],
        ),
    )
    reserve_output(tmp_path / "plain")
    write_results(tmp_path / "plain", START, END, [sized])
    plain = read_results(tmp_path / "plain")
    assert plain.manifest["format_version"] == "v1"
    assert "sizing" not in plain.instances["strategy-1"].tables

    manifest_path = tmp_path / "plain" / "manifest.json"
    document = json.loads(manifest_path.read_text())
    document["instances"][0]["files"]["sizing"] = "strategy-1/sizing.parquet"
    manifest_path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="sizing trace requires format_version v2 or v3"):
        read_results(tmp_path / "plain")


def test_sizing_link_reads_the_decision_day_only_from_the_record():
    from joseph_mini.batch_results import _decision_records, _sizing_decision

    assert _sizing_decision({}, START, 0, SYMBOL) == (f"{START}#0", None)
    records = _decision_records(
        [
            {"decision_id": f"{START}#0", "symbol": SYMBOL, "trading_date": date(2024, 1, 2)},
            {"decision_id": f"{START}#0", "symbol": OTHER, "trading_date": START},
            {"decision_id": f"{START}#1", "symbol": OTHER, "trading_date": date(2024, 1, 2)},
            {"decision_id": f"{START}#1", "symbol": OTHER, "trading_date": START},
            {"decision_id": f"{START}#2", "symbol": SYMBOL},
        ]
    )
    assert _sizing_decision(records, START, 0, SYMBOL) == (f"{START}#0", date(2024, 1, 2))
    assert _sizing_decision(records, START, 0, OTHER) == (f"{START}#0", START)
    assert _sizing_decision(records, START, 1, OTHER) == (f"{START}#1", None)
    assert _sizing_decision(records, START, 2, SYMBOL) == (f"{START}#2", None)
    with pytest.raises(ValueError, match="decision 2024-01-03#1 records"):
        _sizing_decision(records, START, 1, SYMBOL)


def test_decisions_payload_publishes_recorded_inputs_verbatim(tmp_path, instance):
    traced = replace(
        _trace_instance(instance),
        decisions=[
            {
                "decision_id": f"{START}#0",
                "trading_date": date(2024, 1, 2),
                "timestamp": datetime(2024, 1, 2, 15),
                "symbol": SYMBOL,
                "target_quantity": None,
                "weight": 0.5,
                "inputs": {
                    "boundary": date(2024, 1, 2),
                    "as_of": datetime(2024, 1, 2, 15),
                    "gross": Decimal("1.0"),
                    "signal": {"source": "trend", "unit": "ratio", "values": {SYMBOL: 0.02}},
                    "snapshots": {"s": [(SYMBOL, 1, 1, Decimal("0.02"))]},
                    "portfolio": {"targets": [(1, SYMBOL, Decimal("0.5"))]},
                },
            },
            {
                "decision_id": f"{START}#1",
                "trading_date": date(2024, 1, 2),
                "timestamp": datetime(2024, 1, 2, 15),
                "symbol": OTHER,
                "weight": None,
                "inputs": {},
            },
            {
                "decision_id": f"{START}#2",
                "trading_date": date(2024, 1, 2),
                "timestamp": datetime(2024, 1, 2, 15),
                "symbol": OTHER,
            },
        ],
    )
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [traced], date_source="cli")
    decisions = read_results(tmp_path).instances["strategy-1"].tables["decisions"].to_pylist()

    assert [row["trading_date"] for row in decisions] == [date(2024, 1, 2)] * 3
    assert json.loads(decisions[0]["payload"]) == {
        "as_of": "2024-01-02T15:00:00",
        "boundary": "2024-01-02",
        "gross": 1.0,
        "portfolio": {"targets": [[1, SYMBOL, 0.5]]},
        "signal": {"source": "trend", "unit": "ratio", "values": {SYMBOL: 0.02}},
        "snapshots": {"s": [[SYMBOL, 1, 1, 0.02]]},
    }
    assert decisions[0]["weight"] == 0.5
    assert decisions[1]["payload"] == "{}" and decisions[1]["weight"] is None
    assert decisions[2]["payload"] == "null" and decisions[2]["weight"] is None


@requires_actions
def test_corporate_actions_publish_one_json_array_per_session(tmp_path, instance):
    first_day, first = instance.days[0]
    second_day, second = instance.days[1]
    actions = (
        {
            "action": "dividend_accrued",
            "symbol": SYMBOL,
            "units": 4997,
            "cash_per_unit": Decimal("0.05"),
            "amount": Decimal("249.85"),
            "payment_date": date(2024, 1, 5),
        },
        {
            "action": "conversion",
            "symbol": OTHER,
            "units": 1000.0,
            "ratio": Decimal("1.2"),
            "new_units": 1200,
        },
        {
            "action": "dividend_paid",
            "symbol": SYMBOL,
            "amount": 249.85,
            "payment_date": "2024-01-05",
            "entry_id": "ledger-7",
        },
    )
    days = (
        (first_day, replace(first, corporate_actions=actions)),
        (second_day, replace(second, corporate_actions=())),
    )

    daily = _published(tmp_path, replace(instance, days=days), trace=False)
    recorded = daily["corporate_actions"].to_pylist()
    assert recorded[1] == "[]"
    assert json.loads(recorded[0]) == [
        {
            "action": "dividend_accrued",
            "symbol": SYMBOL,
            "units": 4997.0,
            "cash_per_unit": 0.05,
            "amount": 249.85,
            "payment_date": "2024-01-05",
        },
        {
            "action": "conversion",
            "symbol": OTHER,
            "units": 1000.0,
            "ratio": 1.2,
            "new_units": 1200.0,
        },
        {
            "action": "dividend_paid",
            "symbol": SYMBOL,
            "amount": 249.85,
            "payment_date": "2024-01-05",
            "entry_id": "ledger-7",
        },
    ]
    assert daily["trading_date"].to_pylist() == [first_day, second_day]

    none_day = ((first_day, replace(first, corporate_actions=None)), *days[1:])
    daily = _published(tmp_path / "none", replace(instance, days=none_day), trace=False)
    assert daily["corporate_actions"].to_pylist() == [None, "[]"]


@requires_actions
@pytest.mark.parametrize(
    "action, error, message",
    [
        (
            {"action": "dividend_paid", "amount": 1.0, "payment_date": "2024-01-05"},
            ValueError,
            "has no symbol",
        ),
        (
            {"action": "dividend_paid", "symbol": "", "amount": 1.0, "payment_date": "2024-01-05"},
            ValueError,
            "has no symbol",
        ),
        (
            {"action": "dividend_paid", "symbol": SYMBOL, "amount": 1.0},
            ValueError,
            "lacks payment_date",
        ),
        (
            {
                "action": "dividend_accrued",
                "symbol": SYMBOL,
                "units": 1,
                "cash_per_unit": 0.1,
                "payment_date": "2024-01-05",
            },
            ValueError,
            "lacks amount",
        ),
        (
            {"action": "conversion", "symbol": SYMBOL, "units": 1, "ratio": 1.0},
            ValueError,
            "lacks new_units",
        ),
        ({"action": "merger", "symbol": SYMBOL}, ValueError, "unknown action"),
        ({"symbol": SYMBOL, "amount": 1.0}, ValueError, "unknown action"),
        ("dividend_paid", TypeError, "must be a mapping"),
        (
            {
                "action": "dividend_paid",
                "symbol": SYMBOL,
                "amount": True,
                "payment_date": "2024-01-05",
            },
            TypeError,
            "must be a number",
        ),
        (
            {
                "action": "dividend_paid",
                "symbol": SYMBOL,
                "amount": "1.0",
                "payment_date": "2024-01-05",
            },
            TypeError,
            "must be a number",
        ),
        (
            {
                "action": "conversion",
                "symbol": SYMBOL,
                "units": 1,
                "ratio": float("nan"),
                "new_units": 1,
            },
            ValueError,
            "must be finite",
        ),
        (
            {
                "action": "dividend_paid",
                "symbol": SYMBOL,
                "amount": 1.0,
                "payment_date": "05/01/2024",
            },
            ValueError,
            "ISO date",
        ),
        (
            {
                "action": "dividend_paid",
                "symbol": SYMBOL,
                "amount": 1.0,
                "payment_date": None,
            },
            TypeError,
            "ISO date",
        ),
    ],
)
def test_corporate_actions_with_missing_or_invalid_fields_are_rejected(
    tmp_path, instance, action, error, message
):
    first_day, first = instance.days[0]
    bad = replace(
        instance,
        days=((first_day, replace(first, corporate_actions=(action,))), *instance.days[1:]),
    )
    reserve_output(tmp_path)

    with pytest.raises(error, match=message):
        write_results(tmp_path, START, END, [bad], date_source="cli")

    assert not (tmp_path / "manifest.json").exists()
    assert (tmp_path / ".batch-incomplete").exists()


@requires_actions
def test_corporate_actions_must_be_a_sequence_of_records(tmp_path, instance):
    first_day, first = instance.days[0]
    for index, actions in enumerate(({"action": "dividend_paid"}, "dividend_paid", 7)):
        bad = replace(
            instance,
            days=((first_day, replace(first, corporate_actions=actions)), *instance.days[1:]),
        )
        with pytest.raises(TypeError, match="must be a sequence of records"):
            _published(tmp_path / f"case-{index}", bad, trace=False)


def _account_result_config():
    from test_composed_decision import document

    from joseph_mini.batch_config import validate_batch_config

    return validate_batch_config(document())


@pytest.mark.parametrize(
    "corruption",
    ["missing", "duplicate", "wrong_date", "unknown_account", "wrong_owner", "unlinked"],
)
def test_account_details_reject_corrupt_complete_results(tmp_path, instance, corruption):
    output = tmp_path / "out"
    reserve_output(output)
    config = _account_result_config()
    owned = replace(instance, instance_id="decision")
    write_results(output, START, END, [owned], date_source="cli", configuration=config)
    original = read_results(output)
    assert {row["account"] for row in original.run["account_daily"]} == {"main"}
    assert len(original.run["account_daily"]) == 2
    path = output / "run.json"
    run = json.loads(path.read_text())
    rows = run["account_daily"]
    if corruption == "missing":
        run["account_daily"] = []
    elif corruption == "duplicate":
        rows.append(dict(rows[0]))
    elif corruption == "wrong_date":
        rows[0]["trading_date"] = "2023-12-31"
    elif corruption == "unknown_account":
        rows[0]["account"] = "other"
    elif corruption == "wrong_owner":
        run["strategies"][0]["account"] = "other"
    else:
        run["configuration"]["strategies"][0]["id"] = "unrelated"
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="account|ownership"):
        read_results(output)


def test_writer_refuses_missing_account_details_before_publication(tmp_path, instance, monkeypatch):
    from joseph_mini import batch_results

    output = tmp_path / "out"
    reserve_output(output)
    monkeypatch.setattr(batch_results, "_account_results", lambda *_: {"account_daily": []})
    with pytest.raises(ValueError, match="account_daily"):
        write_results(
            output,
            START,
            END,
            [replace(instance, instance_id="decision")],
            date_source="cli",
            configuration=_account_result_config(),
        )
    assert not (output / "manifest.json").exists()


def test_account_details_allow_two_instances_with_same_account(tmp_path, instance):
    config = _account_result_config()
    config.strategies.append(config.strategies[0].model_copy(update={"id": "second"}))
    output = tmp_path / "out"
    reserve_output(output)
    instances = [replace(instance, instance_id="decision"), replace(instance, instance_id="second")]
    write_results(output, START, END, instances, date_source="cli", configuration=config)
    run = read_results(output).run
    assert len(run["account_daily"]) == 2
    assert {item["account"] for item in run["strategies"]} == {"main"}


def test_shared_account_asynchronous_marks_remain_readable(tmp_path, instance):
    config = _account_result_config()
    config.strategies.append(config.strategies[0].model_copy(update={"id": "second"}))
    first = replace(instance, instance_id="decision")
    second = replace(
        instance,
        instance_id="second",
        days=tuple(
            (
                day,
                replace(
                    result, settlement_timestamp=result.settlement_timestamp + timedelta(hours=1)
                ),
            )
            for day, result in instance.days
        ),
    )
    output = tmp_path / "out"
    reserve_output(output)
    write_results(output, START, END, [first, second], date_source="cli", configuration=config)
    run = read_results(output).run
    assert run["account_daily"] == [] and run["total_daily"] == []
    path = output / "run.json"
    run["total_daily"] = [{"trading_date": START.isoformat(), "equity": 1000.0}]
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="account_daily"):
        read_results(output)


def test_composed_timing_metadata_reader_compatibility(tmp_path, instance):
    traced = replace(
        instance, decisions_recorded=True, decision_timing=None, look_ahead_sensitive=None
    )
    reserve_output(tmp_path)
    write_results(
        tmp_path,
        START,
        END,
        [traced],
        date_source="cli",
        configuration={"decision_path": "composed"},
    )
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    item = manifest["instances"][0]
    assert read_results(tmp_path).manifest["instances"][0]["decision_timing"] is None
    item.update(decision_timing="next_close", look_ahead_sensitive=False)
    manifest_path.write_text(json.dumps(manifest))
    assert read_results(tmp_path).manifest["instances"][0]["decision_timing"] == "next_close"
    for timing, sensitive in ((None, False), ("next_close", None)):
        item.update(decision_timing=timing, look_ahead_sensitive=sensitive)
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="inconsistent decision timing"):
            read_results(tmp_path)
    item.update(decision_timing=None, look_ahead_sensitive=None)
    manifest_path.write_text(json.dumps(manifest))
    run_path = tmp_path / "run.json"
    run = json.loads(run_path.read_text())
    run["configuration"]["decision_path"] = "other"
    run_path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="missing decision timing"):
        read_results(tmp_path)


def test_tick_timing_metadata_round_trips_without_bar_timing(tmp_path, instance):
    tick = replace(instance, decision_timing=None, look_ahead_sensitive=None)
    reserve_output(tmp_path)
    write_results(
        tmp_path,
        START,
        END,
        [tick],
        date_source="cli",
        configuration={"tick_replay": {"mode": "tick"}},
    )
    assert read_results(tmp_path).manifest["instances"][0]["decision_timing"] is None
    path = tmp_path / "run.json"
    run = json.loads(path.read_text())
    run["configuration"]["tick_replay"]["mode"] = "mixed"
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="missing decision timing"):
        read_results(tmp_path)


@pytest.mark.parametrize("auto", [True, False])
def test_tick_auto_outcomes_have_a_separate_round_trip_schema(tmp_path, auto):
    from joseph_mini.trading.ledger import LedgerStore

    exact = pytest.importorskip("joseph_api.clock").EpochNanosecond
    entries = tuple(LedgerStore(10, init_timestamp=exact(1)).entries())
    row = {
        "trading_date": START,
        "symbol": SYMBOL,
        "sequence": 1,
        "event_ns": 1,
        "received_ns": 2,
        "available_ns": 2,
        "visible_ns": 2,
        "model_identity": None,
        "prediction": None,
        "reason": "decision",
        "order_ids": ["manual"],
        "risk_funds_exact": "10",
        "margin_max_exact": "1",
        "risk_level": None,
    }
    if auto:
        row["auto_orders"] = [
            {
                "parent_order_id": "parent",
                "quantity": 3,
                "refused_quantity": 3,
                "reason": "no capacity",
                "children": [
                    {
                        "order_id": "parent#auto#0",
                        "quantity": 3,
                        "offset": "OPEN",
                        "reason": "no capacity",
                    }
                ],
            }
        ]
        row["order_ids"].append("parent#auto#0")
    instance = BatchInstanceResult(
        "strategy-1",
        "Example",
        ((START, DayResult((), (), (), entries, 10, 0, 0)),),
        [],
        None,
        None,
        tick_decisions=[row],
    )
    reserve_output(tmp_path)
    write_results(
        tmp_path,
        START,
        START,
        [instance],
        date_source="cli",
        configuration={"tick_replay": {"mode": "tick", "resolution": "nanosecond"}},
    )
    result = read_results(tmp_path)
    assert result.instances["strategy-1"].tables["tick_decisions"].to_pylist() == [row]
    assert ("tick_auto_format" in result.manifest["instances"][0]) == auto
    mixed = [row, {**row, "sequence": 2, "auto_orders": []}]
    mixed[0] = {key: value for key, value in row.items() if key != "auto_orders"}
    with pytest.raises(ValueError, match="inconsistent automatic tick order trace"):
        build_results(
            START,
            START,
            [replace(instance, tick_decisions=mixed if auto else mixed[::-1])],
            date_source="cli",
            configuration={"tick_replay": {"mode": "tick", "resolution": "nanosecond"}},
        )
