import hashlib
import json
from dataclasses import replace
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from io import BytesIO

import pandas as pd
import pytest
from fixtures import frozen_replay
from fixtures.frozen_capture import Capture, read_capture
from fixtures.frozen_replay import replay_capture_days as replay_with_targets
from fixtures.frozen_replay import select_bar
from gateway_stub import gateway_engine


@pytest.fixture(autouse=True)
def gateway_for_frozen_replay(monkeypatch):
    monkeypatch.setattr(frozen_replay, "TradingDayEngine", gateway_engine)


def replay_capture_days(capture, **kwargs):
    decisions = pd.read_parquet(BytesIO(capture.decisions))
    targets = {
        (stamp.to_pydatetime(), product): 1.0
        for stamp in decisions.index
        for product in decisions.columns
    }
    kwargs.setdefault("projected_targets", targets)
    return replay_with_targets(capture, **kwargs)


def parquet(frame):
    output = BytesIO()
    frame.to_parquet(output, index=False)
    return output.getvalue()


def capture():
    old, new = "CFFEX.IF2503", "CFFEX.IF2506"
    timestamps = pd.to_datetime(["2025-01-02 02:00Z", "2025-01-03 02:00Z", "2025-01-03 02:00Z"])
    physical = pd.DataFrame(
        {
            "symbol": [old, old, new],
            "timestamp": timestamps,
            "open": [100.0, 110.0, 200.0],
            "high": [100.0, 110.0, 200.0],
            "low": [100.0, 110.0, 200.0],
            "close": [100.0, 110.0, 200.0],
            "volume": [100.0, 100.0, 100.0],
        }
    )
    decisions = pd.DataFrame(
        {"IF": [0.1, 0.2]}, index=pd.to_datetime(["2025-01-02 10:00", "2025-01-03 10:00"])
    )
    output = BytesIO()
    decisions.to_parquet(output)
    daily = pd.DataFrame(
        {
            "trading_date": ["2025-01-02", "2025-01-03", "2025-01-03"],
            "symbol": [old, old, new],
            "settle": [105.0, 110.0, 210.0],
        }
    )
    rules = [
        {"trading_date": day, "symbol": symbol, "margin_rate": rate, "provenance": "synthetic"}
        for day, symbol, rate in [
            ("2025-01-02", old, 0.1),
            ("2025-01-03", old, 0.2),
            ("2025-01-03", new, 0.15),
        ]
    ]
    metadata = {
        "2025-01-02:IF": [{"symbol": old, "multiplier": 10.0}],
        "2025-01-03:IF": [{"symbol": old, "multiplier": 10.0}, {"symbol": new, "multiplier": 10.0}],
    }
    return Capture(
        b"{}",
        b"{}",
        b'{"schema_version":"example-full-margin/v1","selection_policy":"trading-date"}',
        "c" * 64,
        "d" * 64,
        "e" * 64,
        output.getvalue(),
        json.dumps({"2025-01-02": {"IF": old}, "2025-01-03": {"IF": new}}).encode(),
        parquet(physical),
        parquet(daily),
        json.dumps(rules).encode(),
        json.dumps(metadata).encode(),
    )


def test_replay_requires_explicit_projected_targets():
    with pytest.raises(ValueError, match="projected target"):
        replay_with_targets(capture(), days=[date(2025, 1, 2)], notional_basis=10000)


def multi_coordinate_capture():
    day = "2025-01-02"
    symbols = {"IF": "CFFEX.IF2503", "IC": "CFFEX.IC2503"}
    times = pd.to_datetime([f"{day} 10:00", f"{day} 10:05"])
    decisions = pd.DataFrame({"IF": [0.0, 0.0], "IC": [0.0, 0.0]}, index=times)
    physical = pd.DataFrame(
        [
            {
                "symbol": symbol,
                "timestamp": timestamp.tz_localize("Asia/Shanghai").tz_convert("UTC"),
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "close": 100.0,
                "volume": 100.0,
            }
            for timestamp in times
            for symbol in symbols.values()
        ]
    )
    daily = pd.DataFrame(
        [{"trading_date": day, "symbol": symbol, "settle": 100.0} for symbol in symbols.values()]
    )
    rules = [
        {"trading_date": day, "symbol": symbol, "margin_rate": 0.1} for symbol in symbols.values()
    ]
    metadata = {
        f"{day}:{product}": [{"symbol": symbol, "multiplier": 10.0}]
        for product, symbol in symbols.items()
    }
    return replace(
        with_decisions(capture(), decisions),
        mapping=json.dumps({day: symbols}).encode(),
        physical=parquet(physical),
        settlement_daily=parquet(daily),
        margin_rules=json.dumps(rules).encode(),
        metadata=json.dumps(metadata).encode(),
    )


def test_projected_targets_are_consumed_by_time_and_product():
    times = pd.to_datetime(["2025-01-02 10:00", "2025-01-02 10:05"])
    targets = {
        (times[0], "IF"): 1.0,
        (times[0], "IC"): -2.0,
        (times[1], "IF"): 4.0,
        (times[1], "IC"): -3.0,
    }
    (result,) = replay_with_targets(
        multi_coordinate_capture(),
        days=[date(2025, 1, 2)],
        notional_basis=10000,
        projected_targets=targets,
    )
    fills = {
        (fill.timestamp, fill.symbol): (fill.side, fill.offset, fill.fill_quantity)
        for fill in result.fills
    }
    assert fills == {
        (times[0], "CFFEX.IF2503"): ("BUY", "OPEN", 1.0),
        (times[0], "CFFEX.IC2503"): ("SELL", "OPEN", 2.0),
        (times[1], "CFFEX.IF2503"): ("BUY", "OPEN", 3.0),
        (times[1], "CFFEX.IC2503"): ("SELL", "OPEN", 1.0),
    }


@pytest.mark.parametrize("missing", [("2025-01-02 10:00", "IF"), ("2025-01-02 10:05", "IC")])
def test_missing_projected_target_coordinate_rejected(missing):
    times = pd.to_datetime(["2025-01-02 10:00", "2025-01-02 10:05"])
    targets = {(time, product): 1.0 for time in times for product in ("IF", "IC")}
    del targets[(pd.Timestamp(missing[0]), missing[1])]
    with pytest.raises(ValueError, match="missing projected target"):
        replay_with_targets(
            multi_coordinate_capture(),
            days=[date(2025, 1, 2)],
            notional_basis=10000,
            projected_targets=targets,
        )


def test_synthetic_roll_uses_recorded_daily_economics():
    first, second = replay_capture_days(
        capture(), days=[date(2025, 1, 2), date(2025, 1, 3)], notional_basis=10000
    )
    assert [(f.symbol, f.side, f.offset) for f in first.fills] == [("CFFEX.IF2503", "BUY", "OPEN")]
    assert [(f.symbol, f.side, f.offset) for f in second.fills] == [
        ("CFFEX.IF2503", "SELL", "CLOSE"),
        ("CFFEX.IF2506", "BUY", "OPEN"),
    ]
    assert first.capital == pytest.approx(10049.9)
    assert second.capital == pytest.approx(10199.59)
    assert second.account_margin == pytest.approx(315.0)
    assert [(p.symbol, p.quantity) for p in second.positions] == [("CFFEX.IF2506", 1)]


def test_replay_fee_uses_recorded_contract_multiplier():
    old, new = "CFFEX.IF2503", "CFFEX.IF2506"
    packet = replace(
        capture(),
        metadata=json.dumps(
            {
                "2025-01-02:IF": [{"symbol": old, "multiplier": 300.0}],
                "2025-01-03:IF": [
                    {"symbol": old, "multiplier": 300.0},
                    {"symbol": new, "multiplier": 300.0},
                ],
            }
        ).encode(),
    )
    first, second = replay_capture_days(
        packet, days=[date(2025, 1, 2), date(2025, 1, 3)], notional_basis=10000
    )
    # The bar gateway rounds each fee half-up to the cent.
    rate, multiplier = Decimal("0.0001"), Decimal(300)
    for fill in (*first.fills, *second.fills):
        raw = Decimal(str(fill.fill_quantity)) * (Decimal(str(fill.fill_price)) * multiplier * rate)
        assert fill.fee == pytest.approx(
            float(raw.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        )


@pytest.mark.parametrize("field", ["settlement_daily", "margin_rules"])
def test_missing_and_duplicate_coordinates_fail_closed(field):
    packet = capture()
    if field == "settlement_daily":
        frame = pd.read_parquet(BytesIO(packet.settlement_daily))
        missing, duplicate = parquet(frame.iloc[:-1]), parquet(pd.concat([frame, frame.iloc[[-1]]]))
    else:
        rows = json.loads(packet.margin_rules)
        missing, duplicate = json.dumps(rows[:-1]).encode(), json.dumps(rows + [rows[-1]]).encode()
    for value in (missing, duplicate):
        with pytest.raises(ValueError, match="coordinate"):
            replay_capture_days(
                replace(packet, **{field: value}),
                days=[date(2025, 1, 2), date(2025, 1, 3)],
                notional_basis=10000,
            )


def test_legacy_margin_policy_rejected():
    packet = replace(
        capture(),
        margin=b'{"schema_version":"example-full-margin/v1","selection_policy":"legacy-prior-session"}',
    )
    with pytest.raises(ValueError, match="legacy"):
        replay_capture_days(packet, days=[date(2025, 1, 2)], notional_basis=10000)


def test_missing_expected_decision_timestamp_rejected():
    expected = pd.to_datetime(["2025-01-02 10:00", "2025-01-02 10:05"])
    with pytest.raises(ValueError, match="decision.*(calendar|coordinates)"):
        replay_capture_days(
            capture(), days=[date(2025, 1, 2)], notional_basis=10000, expected_decisions=expected
        )


def test_matching_explicit_calendar_preserves_small_sample():
    result = replay_capture_days(
        capture(),
        days=[date(2025, 1, 2)],
        notional_basis=10000,
        expected_decisions=pd.to_datetime(["2025-01-02 10:00"]),
    )
    assert len(result[0].fills) == 1


def test_day_without_decisions_rejected():
    packet = capture()
    decisions = pd.read_parquet(BytesIO(packet.decisions)).iloc[1:]
    output = BytesIO()
    decisions.to_parquet(output)
    with pytest.raises(ValueError, match="missing decision"):
        replay_capture_days(
            replace(packet, decisions=output.getvalue()),
            days=[date(2025, 1, 2)],
            notional_basis=10000,
        )


def test_duplicate_decision_timestamp_rejected():
    packet = capture()
    decisions = pd.read_parquet(BytesIO(packet.decisions))
    output = BytesIO()
    pd.concat([decisions, decisions.iloc[[0]]]).to_parquet(output)
    with pytest.raises(ValueError, match="decision.*(unique|duplicate)"):
        replay_capture_days(
            replace(packet, decisions=output.getvalue()),
            days=[date(2025, 1, 2)],
            notional_basis=10000,
        )


def test_missing_product_mapping_rejected():
    packet = capture()
    decisions = pd.read_parquet(BytesIO(packet.decisions))
    decisions["IC"] = 0.0
    output = BytesIO()
    decisions.to_parquet(output)
    with pytest.raises(ValueError, match="mapping"):
        replay_capture_days(
            replace(packet, decisions=output.getvalue()),
            days=[date(2025, 1, 2)],
            notional_basis=10000,
        )


@pytest.mark.parametrize("symbol", ["CFFEX.IC2503", "CFFEX.IF2500", "CFFEX.IF2503x"])
def test_mapping_rejects_wrong_or_unparseable_contract_identity(symbol):
    packet = capture()
    old = "CFFEX.IF2503"
    physical = pd.read_parquet(BytesIO(packet.physical)).replace(old, symbol)
    daily = pd.read_parquet(BytesIO(packet.settlement_daily)).replace(old, symbol)
    mapping = json.loads(packet.mapping)
    mapping["2025-01-02"]["IF"] = symbol
    metadata = json.loads(packet.metadata)
    metadata["2025-01-02:IF"][0]["symbol"] = symbol
    rules = json.loads(packet.margin_rules)
    rules[0]["symbol"] = symbol
    packet = replace(
        packet,
        mapping=json.dumps(mapping).encode(),
        metadata=json.dumps(metadata).encode(),
        physical=parquet(physical),
        settlement_daily=parquet(daily),
        margin_rules=json.dumps(rules).encode(),
    )
    with pytest.raises(ValueError, match="mapping"):
        replay_capture_days(packet, days=[date(2025, 1, 2)], notional_basis=10000)


def with_decisions(packet, decisions):
    output = BytesIO()
    decisions.to_parquet(output)
    return replace(packet, decisions=output.getvalue())


def pre_listing_capture(weight):
    packet = capture()
    decisions = pd.read_parquet(BytesIO(packet.decisions)).iloc[[0]].copy()
    decisions.index = pd.to_datetime(["2022-07-21 10:00"])
    decisions["IM"] = weight
    physical = pd.read_parquet(BytesIO(packet.physical)).iloc[[0]].copy()
    physical["timestamp"] = pd.to_datetime(["2022-07-21 02:00Z"])
    daily = pd.read_parquet(BytesIO(packet.settlement_daily)).iloc[[0]].copy()
    daily["trading_date"] = "2022-07-21"
    symbol = "CFFEX.IF2503"
    return replace(
        with_decisions(packet, decisions),
        mapping=json.dumps({"2022-07-21": {"IF": symbol}}).encode(),
        physical=parquet(physical),
        settlement_daily=parquet(daily),
        margin_rules=json.dumps(
            [{"trading_date": "2022-07-21", "symbol": symbol, "margin_rate": 0.1}]
        ).encode(),
        metadata=json.dumps({"2022-07-21:IF": [{"symbol": symbol, "multiplier": 10.0}]}).encode(),
    )


@pytest.mark.parametrize("weight", [-1.0, 0.0, 1.0])
def test_decision_weight_boundaries_are_accepted(weight):
    packet = capture()
    decisions = pd.read_parquet(BytesIO(packet.decisions))
    decisions.loc[decisions.index[0], "IF"] = weight
    result = replay_capture_days(
        with_decisions(packet, decisions),
        days=[date(2025, 1, 2)],
        notional_basis=10000,
        expected_decisions=pd.to_datetime(["2025-01-02 10:00"]),
    )
    assert len(result) == 1


@pytest.mark.parametrize("weight", [-1.00001, 1.00001, float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("product", ["IF", "IM"])
def test_invalid_decision_weight_rejected_even_for_unmapped_pre_listing_im(product, weight):
    packet = pre_listing_capture(0.0)
    decisions = pd.read_parquet(BytesIO(packet.decisions))
    decisions.loc[decisions.index[0], product] = weight
    with pytest.raises(ValueError, match="weight"):
        replay_capture_days(
            with_decisions(packet, decisions),
            days=[date(2022, 7, 21)],
            notional_basis=10000,
            expected_decisions=pd.to_datetime(["2022-07-21 10:00"]),
        )


def test_pre_listing_unmapped_im_accepted_but_mapping_it_rejected():
    packet = pre_listing_capture(1.0)
    kwargs = {
        "days": [date(2022, 7, 21)],
        "notional_basis": 10000,
        "expected_decisions": pd.to_datetime(["2022-07-21 10:00"]),
    }
    assert len(replay_capture_days(packet, **kwargs)) == 1
    mapping = json.loads(packet.mapping)
    mapping["2022-07-21"]["IM"] = "CFFEX.IM2208"
    with pytest.raises(ValueError, match="mapping"):
        replay_capture_days(replace(packet, mapping=json.dumps(mapping).encode()), **kwargs)


def test_listing_day_requires_im_mapping():
    packet = pre_listing_capture(0.0)
    decisions = pd.read_parquet(BytesIO(packet.decisions))
    decisions.index = pd.to_datetime(["2022-07-22 10:00"])
    packet = replace(
        with_decisions(packet, decisions),
        mapping=json.dumps({"2022-07-22": {"IF": "CFFEX.IF2503"}}).encode(),
    )
    with pytest.raises(ValueError, match="mapping"):
        replay_capture_days(
            packet,
            days=[date(2022, 7, 22)],
            notional_basis=10000,
            expected_decisions=pd.to_datetime(["2022-07-22 10:00"]),
        )


def test_missing_bar_rejected():
    with pytest.raises(ValueError, match="missing physical bar"):
        select_bar({}, pd.Timestamp("2025-01-02 10:00"), "CFFEX.IF2503")


@pytest.mark.parametrize(
    ("namespace", "schema"),
    [("example", "full-margin"), ("archive1", "full-margin"), ("archive1", "margin-rules")],
)
def test_recorded_same_slice_allocates_in_product_order_with_fee_budget(
    tmp_path, namespace, schema
):
    day = "2025-01-02"
    first, second = "CFFEX.IC2503", "CFFEX.IF2503"
    decisions = pd.DataFrame({"IF": [1.0], "IC": [0.5]}, index=pd.to_datetime([f"{day} 10:00"]))
    output = BytesIO()
    decisions.to_parquet(output)
    physical = pd.DataFrame(
        {
            "symbol": [second, first],
            "timestamp": pd.to_datetime([f"{day} 02:00Z"] * 2),
            "open": [100.0, 100.0],
            "high": [100.0, 100.0],
            "low": [100.0, 100.0],
            "close": [100.0, 100.0],
            "volume": [100.0, 100.0],
        }
    )
    daily = pd.DataFrame(
        {"trading_date": [day, day], "symbol": [second, first], "settle": [100.0, 100.0]}
    )
    artifacts = {
        "decisions.parquet": output.getvalue(),
        "mapping.json": json.dumps({day: {"IF": second, "IC": first}}).encode(),
        "physical.parquet": parquet(physical),
        "metadata.json": json.dumps(
            {
                f"{day}:IF": [{"symbol": second, "multiplier": 10.0}],
                f"{day}:IC": [{"symbol": first, "multiplier": 10.0}],
            }
        ).encode(),
    }
    rules = json.dumps(
        [{"trading_date": day, "symbol": symbol, "margin_rate": 1.0} for symbol in (second, first)]
    ).encode()
    digest = lambda data: hashlib.sha256(data).hexdigest()
    receipt = json.dumps(
        {"artifacts": {name: digest(data) for name, data in artifacts.items()}}
    ).encode()
    settlement_daily = parquet(daily)
    settlement = json.dumps(
        {
            "primary_receipt_sha256": digest(receipt),
            "daily_path": "daily.parquet",
            "daily_sha256": digest(settlement_daily),
        }
    ).encode()
    margin = json.dumps(
        {
            "schema_version": f"{namespace}-{schema}/v1",
            "selection_policy": "trading-date",
            "primary_receipt_sha256": digest(receipt),
            "rules_path": "rules.json",
            "rules_sha256": digest(rules),
        }
    ).encode()
    root = tmp_path / ("a" * 64)
    generation = "b" * 32
    for role, files in {
        "primary": {**artifacts, "receipt.json": receipt},
        "settlement": {"manifest.json": settlement, "daily.parquet": settlement_daily},
        "margin": {"manifest.json": margin, "rules.json": rules},
    }.items():
        directory = root / generation / role
        directory.mkdir(parents=True)
        for name, data in files.items():
            (directory / name).write_bytes(data)
    (root / "current.json").write_text(
        json.dumps(
            {
                "version": f"{namespace}-frozen-capture/v1",
                "demand": root.name,
                "generation": generation,
                "receipt_hash": digest(receipt),
                "settlement_hash": digest(settlement),
                "margin_hash": digest(margin),
            }
        )
    )
    packet = read_capture(root, namespace=namespace)
    assert packet is not None
    (result,) = replay_capture_days(
        packet,
        days=[date(2025, 1, 2)],
        notional_basis=150,
        projected_targets={
            (pd.Timestamp(f"{day} 10:00"), "IC"): 0.075,
            (pd.Timestamp(f"{day} 10:00"), "IF"): 1.0,
        },
        expected_decisions=pd.to_datetime([f"{day} 10:00"]),
    )
    assert [(fill.symbol, fill.side, fill.offset, fill.timestamp) for fill in result.fills] == [
        (first, "BUY", "OPEN", pd.Timestamp(f"{day} 10:00")),
        (second, "BUY", "OPEN", pd.Timestamp(f"{day} 10:00")),
    ]
    assert [fill.fill_quantity for fill in result.fills] == pytest.approx([0.075, 0.07498])
    assert result.capital == pytest.approx(150 - 2 * 0.01)
    assert result.account_margin == pytest.approx(result.capital)
    assert result.capital >= result.account_margin


@pytest.mark.parametrize(
    ("schema", "policy", "error"),
    [
        ("example-full-margin/v1", "trading-date", "unsupported margin schema"),
        ("archive1-full-margin/v2", "trading-date", "unsupported margin schema"),
        ("archive1-margin-rules/v2", "trading-date", "unsupported margin schema"),
        ("archive1-full-margin/v1", "legacy-prior-session", "legacy margin policy"),
    ],
)
def test_archived_replay_requires_matching_margin_schema_and_policy(schema, policy, error):
    packet = replace(
        capture(),
        namespace="archive1",
        margin=json.dumps({"schema_version": schema, "selection_policy": policy}).encode(),
    )
    with pytest.raises(ValueError, match=error):
        replay_capture_days(packet, days=[date(2025, 1, 2)], notional_basis=10000)
