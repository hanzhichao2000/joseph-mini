"""Dynamic daily execution uses physical observations across a roll."""

from copy import deepcopy
from datetime import date, datetime, timedelta

import pytest
import yaml
from joseph_api import Bar
from joseph_dal import CapabilityDeclaration, CoverageCell
from test_batch_universe_wiring import _activate_selector_fixture, _selector_data_with_null_on
from test_batch_weights import CAPABILITIES, env_builder, shanghai
from test_daily_futures_clock import DailyStrategy


class DailyDynamic(DailyStrategy):
    clock = "daily-signal"

    def demands(self, start, end):
        return [CoverageCell(self.clock, day, "CFFEX.IF2502") for day in self.sessions]

    def decide(self, as_of, view):
        records = view.rows(self.clock)
        day = date.fromisoformat(records[-1]["day"])
        weight = self.weights_by_day.get(day.isoformat(), self.weight)
        self.decisions.append(
            {
                "decision_id": f"{day.isoformat()}#0",
                "trading_date": day,
                "timestamp": as_of.astimezone(
                    __import__("zoneinfo").ZoneInfo(self.timezone)
                ).replace(tzinfo=None),
                "symbol": "IF",
                "weight": weight,
                "inputs": {},
            }
        )
        return [("IF", weight)]


def run_roll(
    tmp_path,
    monkeypatch,
    *,
    late=False,
    limited=False,
    missing_old=False,
    composite=False,
    flip_today=False,
    history=None,
    history_gap=False,
    history_null=False,
    history_late=False,
    composite_selectors=None,
    composite_weights=None,
    initial_capital=3_000_000,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    build = env_builder(tmp_path, monkeypatch)
    if composite_selectors is None:
        _activate_selector_fixture(monkeypatch)
    import batch_fixture
    import weight_stub

    provider = batch_fixture.FixtureProvider
    original = provider.iter_events

    def events(revision, capability):
        for cell, stamp, row in original(revision, capability):
            if capability == "daily-signal":
                price = row.get("close", 3000)
                row = Bar(
                    symbol=cell.symbol,
                    exchange="CFFEX",
                    start=datetime.fromisoformat(row["start"]),
                    end=stamp,
                    open=price,
                    high=price,
                    low=price,
                    close=price,
                    volume=100,
                    extra={"known_at": row.get("known_at", row["timestamp"])},
                )
            if late and capability == "futures_open" and cell.symbol.endswith("2503"):
                row["known_at"] = (stamp + timedelta(minutes=1)).isoformat()
            yield cell, stamp, row

    monkeypatch.setattr(provider, "iter_events", staticmethod(events))
    monkeypatch.setattr(
        provider,
        "capabilities",
        provider.capabilities
        + tuple(
            CapabilityDeclaration(
                capability_id=cap, schema_version="1", source="fixture", history_mode="by_date"
            )
            for cap in (
                "daily-signal",
                "futures_open",
                *(("future-contract-catalog",) if composite_selectors is not None else ()),
            )
        ),
    )
    strategy_class = DailyDynamic
    if history is not None:

        class HistoricalDaily(DailyDynamic):
            selection_history = True
            warmup_sessions = 2
            lookback_sessions = 2

            def demands(self, start, end):
                return [
                    CoverageCell(self.clock, day, "CFFEX.IF2502")
                    for day in (*self.warmup_dates, *self.sessions)
                ]

            def decide(self, as_of, view):
                history.append((as_of, view.selection_history()))
                return super().decide(as_of, view)

        strategy_class = HistoricalDaily
    if composite or composite_selectors is not None:
        from joseph_alpha._composite_strategy import CompositeWeightStrategy

        class CompositeDaily(DailyDynamic):
            build_composite_targets = CompositeWeightStrategy.build_composite_targets

            def decide_composite(self, as_of, view):
                _, weight = self.decide(as_of, view)[0]
                second = dict(self.decisions[-1])
                second["decision_id"] = second["decision_id"].replace("#0", "#1")
                self.decisions.append(second)
                selectors = composite_selectors or (self.primary_instrument,) * 2
                weights = composite_weights or (weight * 2 / 3, weight / 3)
                return [
                    {
                        "signal": signal,
                        "as_of": as_of,
                        "selector": selector,
                        "weight": leg_weight,
                    }
                    for signal, selector, leg_weight in zip(
                        ("a", "b"), selectors, weights, strict=True
                    )
                ]

        strategy_class = CompositeDaily
        if composite_selectors is not None:

            class EvidenceCompositeDaily(CompositeDaily):
                warmup_sessions = 1
                decision_timing = "next_close"

                def demands(self, start, end):
                    return [
                        CoverageCell(capability, day, symbol)
                        for day in (*self.warmup_dates, *self.sessions)
                        for capability, symbol in (
                            *((self.clock, symbol) for symbol in symbols),
                            ("future-bar", "CFFEX.IF"),
                            ("future-contract-catalog", "CFFEX.IF"),
                        )
                    ] + [
                        CoverageCell("future-bar", day, selector)
                        for day in self.sessions
                        for selector in composite_selectors
                        if selector in {"CFFEX.IF2502", "CFFEX.IF2503"}
                    ]

                def selection_evidence(self, as_of, view):
                    day = as_of.astimezone(__import__("zoneinfo").ZoneInfo(self.timezone)).date()
                    return {
                        selector: {
                            "selector": selector,
                            "product": "CFFEX.IF",
                            "physical_symbol": "CFFEX.IF2502"
                            if day < date(2025, 1, 6)
                            else "CFFEX.IF2503",
                        }
                        for selector in composite_selectors
                        if selector not in {"CFFEX.IF2502", "CFFEX.IF2503"}
                    }

            strategy_class = EvidenceCompositeDaily
    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", strategy_class)
    data = _selector_data_with_null_on(None)
    days = ("2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08")
    for day in days[2:]:
        for row in list(data["future-bar"]):
            if row["day"] == "2025-01-03":
                row = deepcopy(row)
                row.update(
                    day=day, timestamp=shanghai(day, "15:00"), known_at=shanghai(day, "09:00")
                )
                row["availability"] = dict.fromkeys(row["availability"], shanghai(day, "09:00"))
                data["future-bar"].append(row)
        if day in ("2025-01-07", "2025-01-08"):
            for row in list(data["execution-costs"]):
                if row["day"] == "2025-01-06":
                    row = deepcopy(row)
                    row.update(
                        day=day,
                        timestamp=shanghai(
                            (date.fromisoformat(day) - timedelta(days=1)).isoformat(), "15:00"
                        ),
                        known_at=shanghai(
                            (date.fromisoformat(day) - timedelta(days=1)).isoformat(), "15:00"
                        ),
                        trading_date=day,
                    )
                    data["execution-costs"].append(row)
    data["trading-calendar"].extend(
        {
            "day": f"2025-01-0{n}",
            "subject": None,
            "timestamp": shanghai(f"2025-01-0{n}", "00:00"),
            "is_trading": n >= 6,
        }
        for n in (4, 5, 6, 7, 8)
    )
    for day in ("2025-01-03", "2025-01-06", "2025-01-07"):
        for cap in ("future-contract-catalog", "contract-observation"):
            for row in list(data[cap]):
                if row["day"] != "2025-01-02":
                    continue
                row = deepcopy(row)
                known = shanghai(day, "15:00")
                row.update(day=day, timestamp=known)
                if cap == "future-contract-catalog":
                    row["known_at"] = known
                    row["field_known_at"] = dict.fromkeys(row["field_known_at"], known)
                else:
                    row["trading_date"] = day
                    row["open_interest"] = {
                        "value": 3000 if row["symbol"].endswith("2503") else 1000,
                        "known_at": known,
                    }
                data[cap].append(row)
    if flip_today:
        for row in data["contract-observation"]:
            if row["day"] == "2025-01-06":
                row["open_interest"]["value"] = 3000 if row["symbol"].endswith("2502") else 1000
    if history is not None:
        for cap in ("future-contract-catalog", "contract-observation"):
            for row in list(data[cap]):
                if row["day"] != "2024-12-31":
                    continue
                item = deepcopy(row)
                known = shanghai("2024-12-30", "15:00")
                item.update(day="2024-12-30", timestamp=known)
                if cap == "future-contract-catalog":
                    item["known_at"] = known
                    item["field_known_at"] = dict.fromkeys(item["field_known_at"], known)
                else:
                    item["trading_date"] = "2024-12-30"
                    item["open_interest"]["known_at"] = known
                data[cap].append(item)
    if history_null:
        for cap in ("future-contract-catalog", "contract-observation"):
            data[cap] = [row for row in data[cap] if row["day"] != "2024-12-30"]
    symbols = ("CFFEX.IF2502", "CFFEX.IF2503")
    data["daily-signal"] = [
        {
            "day": day,
            "subject": symbol,
            "timestamp": shanghai(day, "15:00"),
            "start": shanghai(day, "09:30"),
        }
        for day in (
            ("2024-12-30", "2024-12-31") + days
            if history is not None
            else ("2024-12-31", *days)
            if composite_selectors is not None
            else days
        )
        for symbol in symbols
    ]
    if composite_selectors is not None:
        for row in data["daily-signal"]:
            row["timestamp"] = shanghai(row["day"], "17:00")
    if history is not None:
        for row in data["daily-signal"]:
            if row["subject"].endswith("2503"):
                row["close"] = 2990
    if history_late:
        for row in data["daily-signal"]:
            if row["day"] == "2025-01-06" and row["subject"].endswith("2503"):
                row["timestamp"] = shanghai("2025-01-06", "16:00")
    if history_gap:
        data["daily-signal"] = [
            row
            for row in data["daily-signal"]
            if not (row["day"] == "2025-01-03" and row["subject"].endswith("2503"))
        ]
    data["futures_open"] = [
        {
            "day": day,
            "subject": symbol,
            "symbol": symbol,
            "timestamp": shanghai(day, "09:30"),
            "session_open": shanghai(day, "09:30"),
            "known_at": shanghai(day, "09:30"),
            "tradable": True,
            "capacity": 1,
            "price": 3000,
        }
        for day in days
        for symbol in symbols
    ]
    if limited:
        next(
            row
            for row in data["futures_open"]
            if row["day"] == "2025-01-07" and row["symbol"].endswith("2503")
        )["capacity"] = 0.5
    if missing_old:
        data["futures_open"] = [
            row
            for row in data["futures_open"]
            if not (row["day"] == "2025-01-07" and row["symbol"].endswith("2502"))
        ]
    if composite_selectors is not None:
        product_rows = []
        physical_rows = []
        for row in data["future-bar"]:
            row.update(
                subject="CFFEX.IF",
                product="CFFEX.IF",
                timestamp=shanghai(row["day"], "17:00"),
                known_at=shanghai(row["day"], "17:00"),
            )
            row.pop("availability", None)
            product_rows.append(row)
            physical = deepcopy(row)
            physical.update(
                subject=row["symbol"],
                open=3000.0,
                high=3010.0,
                low=2990.0,
                close=3000.0,
                volume=100.0,
                timestamp=shanghai(row["day"], "15:00"),
                known_at=shanghai(row["day"], "15:00"),
            )
            physical_rows.append(physical)
        data["future-bar"] = product_rows + physical_rows
        data["future-contract-catalog"] = [
            {
                "day": day,
                "subject": "CFFEX.IF",
                "product": "CFFEX.IF",
                "symbol": symbol,
                "listing_date": "2024-06-01",
                "maturity_date": "2025-02-21",
                "timestamp": shanghai(day, "17:00"),
                "known_at": shanghai(day, "17:00"),
                "field_known_at": dict.fromkeys(
                    ("symbol", "product", "listing_date", "maturity_date"),
                    shanghai(day, "17:00"),
                ),
            }
            for day in ("2024-12-31", *days)
            for symbol in ("CFFEX.IF2502", "CFFEX.IF2503")
        ]
        data["execution-costs"] = [
            row
            for row in data["execution-costs"]
            if row["symbol"] in ("CFFEX.IF2502", "CFFEX.IF2503")
        ]
    sources = {
        cap: ["fixture"]
        for cap in (
            *CAPABILITIES,
            "daily-signal",
            "futures_open",
            "future-contract-catalog",
            "contract-observation",
        )
        if cap != "future-bar-minute"
    }
    path = build(
        data, sources=sources, weight=0.3, weights_by_day={"2025-01-07": 0.0, "2025-01-08": 0.0}
    )
    config = yaml.safe_load(path.read_text())
    config["universe"] = {"plugins": ["futures"], "filters": {}}
    config["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF%1"
    if composite_selectors is not None:
        config["universe"] = {
            "allow_duplicate_products": True,
            "symbols": [{"symbol": selector} for selector in composite_selectors],
        }
        config["strategies"][0]["params"] = {}
    config["accounts"][0]["fractional_diagnostic"] = False
    config["accounts"][0]["initial_capital"] = initial_capital
    config["trading_gateway"] = {
        "klass": "NaiveBarGateway",
        "params": {
            "participation": 1.0,
            "fill_timing": "next_close" if composite_selectors is not None else "next_open",
            **(
                {"bar_class": "daily", "post_close_time": "15:00"}
                if composite_selectors is not None
                else {}
            ),
        },
    }
    path.write_text(yaml.safe_dump(config))
    from joseph_mini.batch import run_batch
    from joseph_mini.batch_config import load_config
    from joseph_mini.batch_results import read_results

    run_batch(
        load_config(path, start=days[0], end=days[-1]),
        base_dir=tmp_path / "work",
        output=tmp_path / "out",
        date_source="cli",
    )
    return read_results(tmp_path / "out").instances["strategy-1"].tables


def test_dynamic_daily_roll_uses_both_physical_openings_and_fees(tmp_path, monkeypatch):
    tables = run_roll(tmp_path, monkeypatch)
    fills = tables["fills"].to_pylist()
    assert [
        (r["timestamp"], r["symbol"], r["side"], r["fill_quantity"], r["fee"]) for r in fills
    ] == [
        ("2025-01-03T09:30:00", "CFFEX.IF2502", "BUY", 1.0, 90.0),
        ("2025-01-07T09:30:00", "CFFEX.IF2502", "SELL", 1.0, 90.0),
        ("2025-01-07T09:30:00", "CFFEX.IF2503", "BUY", 1.0, 90.0),
        ("2025-01-08T09:30:00", "CFFEX.IF2503", "SELL", 1.0, 90.0),
    ]
    fees = [
        row["amount"] for row in tables["ledger"].to_pylist() if row["entry_type"] == "COMMISSION"
    ]
    assert fees == [-90.0] * 4
    daily = tables["daily"].to_pylist()
    assert [row["account_margin"] for row in daily] == [0, 90000, 90000, 90000, 0]
    assert [row["equity"] for row in daily] == [3000000, 2999910, 2999910, 2999730, 2999640]
    assert [(row["symbol"], row["quantity"]) for row in tables["positions"].to_pylist()] == [
        ("CFFEX.IF2502", 1),
        ("CFFEX.IF2502", 1),
        ("CFFEX.IF2503", 1),
    ]


def test_dynamic_roll_respects_open_capacity_and_charges_only_fills(tmp_path, monkeypatch):
    tables = run_roll(tmp_path, monkeypatch, limited=True)
    fills = tables["fills"].to_pylist()
    assert [(row["symbol"], row["side"]) for row in fills] == [
        ("CFFEX.IF2502", "BUY"),
        ("CFFEX.IF2502", "SELL"),
    ]
    assert sum(row["fee"] for row in fills) == 180.0


def test_composite_signals_share_one_account_and_roll_once(tmp_path, monkeypatch):
    fills = run_roll(tmp_path, monkeypatch, composite=True)["fills"].to_pylist()
    assert [(row["side"], row["fill_quantity"], row["fee"]) for row in fills] == [
        ("BUY", 1.0, 90.0),
        ("SELL", 1.0, 90.0),
        ("BUY", 1.0, 90.0),
        ("SELL", 1.0, 90.0),
    ]


def test_later_selection_does_not_change_pending_opening_fill(tmp_path, monkeypatch):
    with monkeypatch.context() as first:
        baseline = run_roll(tmp_path / "baseline", first)["fills"].to_pylist()
    with monkeypatch.context() as second:
        changed = run_roll(tmp_path / "changed", second, flip_today=True)["fills"].to_pylist()
    assert changed[:3] == baseline[:3]


def test_dynamic_roll_requires_old_contract_open(tmp_path, monkeypatch):
    from joseph_mini.batch import BatchError

    with pytest.raises(BatchError, match="futures_open"):
        run_roll(tmp_path, monkeypatch, missing_old=True)


def test_dynamic_roll_rejects_late_opening_information(tmp_path, monkeypatch):
    from joseph_mini.batch import BatchError

    with pytest.raises(BatchError):
        run_roll(tmp_path, monkeypatch, late=True)


def test_selection_history_uses_each_days_selection_and_same_contract_prices(tmp_path, monkeypatch):
    history = []
    run_roll(tmp_path, monkeypatch, history=history)
    first = history[0][1]
    assert [item["day"] for item in first] == [date(2024, 12, 31), date(2025, 1, 2)]
    assert all(item["contract"] == "CFFEX.IF2502" for item in first)
    roll = next(records for at, records in history if at.date() == date(2025, 1, 6))
    segment = roll[-1]
    assert segment["contract"] == "CFFEX.IF2503"
    assert segment["previous_day"] == date(2025, 1, 3)
    assert segment["previous_close"] == segment["close"] == 2990.0
    assert segment["previous_close_known_at"] <= segment["cutoff"]
    assert segment["close_known_at"] <= segment["cutoff"]
    assert all(item["cutoff"] <= at for at, records in history for item in records)


def test_selection_history_reports_missing_previous_contract_close(tmp_path, monkeypatch):
    history = []
    run_roll(tmp_path, monkeypatch, history=history, history_gap=True)
    roll = next(records for at, records in history if at.date() == date(2025, 1, 6))
    assert roll[-1]["contract"] == "CFFEX.IF2503"
    assert roll[-1]["reason"] == "missing daily close"
    assert roll[-1]["previous_close"] is None


def test_selection_history_preserves_null_and_is_read_only(tmp_path, monkeypatch):
    history = []
    run_roll(tmp_path, monkeypatch, history=history, history_null=True)
    first = history[0][1][0]
    assert first["contract"] is None and first["reason"]
    assert first["previous_close"] is None and first["close"] is None
    with pytest.raises(TypeError):
        first["contract"] = "CFFEX.IF2502"


def test_later_selector_observation_cannot_change_earlier_history(tmp_path, monkeypatch):
    first, second = [], []
    with monkeypatch.context() as scope:
        run_roll(tmp_path / "first", scope, history=first)
    with monkeypatch.context() as scope:
        run_roll(tmp_path / "second", scope, history=second, flip_today=True)
    for left, right in zip(first, second, strict=True):
        if left[0].date() <= date(2025, 1, 6):
            assert left == right
    assert first[0][1][0]["cutoff"] < first[0][0]


def test_selection_history_rejects_multiple_daily_clock_contracts():
    from joseph_mini.batch import BatchError
    from joseph_mini.daily_futures import validate_history_clock

    previous, day = date(2025, 1, 2), date(2025, 1, 3)
    cells = {
        CoverageCell("daily-signal", day, "CFFEX.IF2502"),
        CoverageCell("daily-signal", day, "CFFEX.IF2503"),
    }
    with pytest.raises(BatchError, match="one physical daily clock"):
        validate_history_clock(cells, (previous, day))


def test_selection_history_hides_close_after_decision_cutoff(tmp_path, monkeypatch):
    history = []
    run_roll(tmp_path, monkeypatch, history=history, history_late=True)
    roll = next(records for at, records in history if at.date() == date(2025, 1, 6))
    assert roll[-1]["reason"] == "daily close unavailable at cutoff"
    assert roll[-1]["close"] is None and roll[-1]["close_known_at"] is None


@pytest.mark.parametrize(
    ("fixed", "expected"),
    [
        ("CFFEX.IF2502", {"CFFEX.IF2502": 5}),
        ("CFFEX.IF2503", {"CFFEX.IF2502": 3, "CFFEX.IF2503": 2}),
    ],
)
def test_daily_mixed_fixed_and_dynamic_legs_net_by_contract(tmp_path, monkeypatch, fixed, expected):
    tables = run_roll(
        tmp_path,
        monkeypatch,
        composite_selectors=("CFFEX.IF%1", fixed),
        composite_weights=(0.3, 0.2),
        initial_capital=9_000_000,
    )
    opened = [
        row
        for row in tables["fills"].to_pylist()
        if row["offset"] == "OPEN" and row["timestamp"].startswith("2025-01-03")
    ]
    assert {row["symbol"]: row["fill_quantity"] for row in opened} == expected


def test_selector_mapping_rejects_double_suffix_product():
    from joseph_mini.daily_futures import validate_selector_mappings

    selector = "CFFEX.IF%1%1"
    product = "CFFEX.IF%1"
    evidence = {
        selector: {"selector": selector, "product": product, "physical_symbol": "CFFEX.IF2502"}
    }
    with pytest.raises(ValueError, match="invalid or missing mapping"):
        validate_selector_mappings({selector: product}, evidence)


def test_fixed_leg_maps_only_to_itself_while_dynamic_leg_keeps_evidence():
    from joseph_mini.daily_futures import validate_selector_mappings

    fixed = "CFFEX.IF2502"
    dynamic = "CFFEX.IF%1"
    assert validate_selector_mappings({fixed: "CFFEX.IF"}, {}) == {fixed: fixed}
    with pytest.raises(ValueError, match=fixed):
        validate_selector_mappings(
            {fixed: "CFFEX.IF"},
            {
                fixed: {
                    "selector": fixed,
                    "product": "CFFEX.IF",
                    "physical_symbol": "CFFEX.IF2503",
                }
            },
        )
    with pytest.raises(ValueError, match=dynamic):
        validate_selector_mappings({dynamic: "CFFEX.IF"}, {})
