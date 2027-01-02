"""End-to-end daily settled futures decisions through the Batch entry point."""

from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml
from joseph_dal import CapabilityDeclaration, CoverageCell
from test_batch_futures_v2 import configure
from test_batch_weights import env_builder, shanghai
from weight_stub import WeightStub

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results

DAYS = ("2025-01-02", "2025-01-03")
CONTRACT = "CFFEX.IF2502"


def _joined_daily_manifests(parts):
    """Combine fixture-day manifest evidence into the same full binding DAL would emit."""
    from datetime import date

    from joseph_dal import ContractBinding

    manifest = dict(parts[0])
    manifest["demand"] = [cell for item in parts for cell in item["demand"]]
    manifest["revisions"] = [row for item in parts for row in item["revisions"]]
    buckets = {}
    for cell in manifest["demand"]:
        symbol = cell["symbol"]
        product = next(
            name
            for name in parts[0]["catalog_binding"]["binding"]["products"]
            if symbol.startswith(name)
        )
        buckets.setdefault((product, date.fromisoformat(cell["day"])), []).append(symbol)
    catalog = dict(parts[0]["catalog_binding"]["catalog"])
    catalog["demand"] = [
        row for item in parts for row in item["catalog_binding"]["catalog"]["demand"]
    ]
    catalog["revisions"] = sorted(
        [row for item in parts for row in item["catalog_binding"]["catalog"]["revisions"]],
        key=lambda row: (str(row["revision_id"] or ""), str(row["content_digest"] or "")),
    )
    manifest["catalog_binding"] = {
        "catalog": catalog,
        "binding": ContractBinding(
            by_product_day={k: tuple(sorted(v)) for k, v in buckets.items()}
        ).summary(),
    }
    return manifest


def _assert_target_view(context, as_of, contract):
    import pytest

    assert {name for name in dir(context) if not name.startswith("_")} == {
        "main",
        "price",
        "multiplier",
        "allocation",
    }
    assert {name for name in dir(context.allocation) if not name.startswith("_")} == {"target"}
    later = as_of + timedelta(seconds=1)
    for lookup, key in (
        (context.main, "IF"),
        (context.price, contract),
        (context.multiplier, contract),
    ):
        with pytest.raises(ValueError, match="decision cutoff"):
            lookup(key, later)


class SettledStrategy(WeightStub):
    clock = "future-bar"
    decision_timing = "next_open"

    def demands(self, start, end):
        return [CoverageCell(self.clock, day, CONTRACT) for day in self.sessions]

    def decide(self, as_of, view):
        from weight_stub import ZONE

        stamp = as_of.astimezone(ZONE).replace(tzinfo=None)
        self.decisions.append(
            {
                "decision_id": f"{stamp.date()}#0",
                "trading_date": stamp.date(),
                "timestamp": stamp,
                "symbol": "IF",
                "weight": self.weight,
                "inputs": {},
            }
        )
        return [("IF", self.weight)]


def test_product_daily_next_open_clock_admits_product(tmp_path, monkeypatch):
    import joseph_dal

    requests = []
    original = joseph_dal.admit_capabilities

    def record(request):
        if "future-bar" in request.demands and request.context.cutoff is not None:
            requests.append(request)
        return original(request)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", record)

    def product_demands(self, start, end):
        return [
            CoverageCell(self.clock, day, "CFFEX.IF")
            for day in (*self.warmup_dates, *self.sessions)
        ]

    monkeypatch.setattr(SettledStrategy, "demands", product_demands)
    _exercise_batch_daily_settled_fixed_and_callback(tmp_path, monkeypatch)
    product_requests = [
        req
        for req in requests
        if any(cell.symbol == "CFFEX.IF" for cell in req.demands["future-bar"])
    ]
    assert product_requests
    for request in product_requests:
        days = {cell.day for cell in request.demands["future-bar"]}
        assert len(days) == 1
        assert request.context.cutoff.astimezone(ZoneInfo("Asia/Shanghai")).date() == days.pop()


def test_product_daily_next_open_rejects_late_warmup_catalog(tmp_path, monkeypatch):
    def product_demands(self, start, end):
        return [
            CoverageCell(self.clock, day, "CFFEX.IF")
            for day in (*self.warmup_dates, *self.sessions)
        ]

    monkeypatch.setattr(SettledStrategy, "demands", product_demands)
    with pytest.raises(BatchError, match="catalog"):
        _exercise_batch_daily_settled_fixed_and_callback(tmp_path, monkeypatch, late_catalog=True)
    assert not (tmp_path / "fixed-out" / "manifest.json").exists()


def test_later_catalog_perturbation_cannot_change_earlier_product_admission(tmp_path, monkeypatch):
    import joseph_dal
    import test_batch_futures_v2 as v2

    sample = v2.sample_row
    original_admit = joseph_dal.admit_capabilities
    observed = []

    def record(request):
        result = original_admit(request)
        cells = request.demands.get("future-bar", ())
        if {cell.day.isoformat() for cell in cells} == {"2025-01-02"} and any(
            cell.symbol == "CFFEX.IF" for cell in cells
        ):
            manifest = result.window("future-bar").result.manifest
            observed.append(manifest["catalog_binding"]["binding"]["binding_digest"])
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", record)
    monkeypatch.setattr(
        SettledStrategy,
        "demands",
        lambda self, start, end: [
            CoverageCell(self.clock, day, "CFFEX.IF")
            for day in (*self.warmup_dates, *self.sessions)
        ],
    )
    before = tmp_path / "before"
    before.mkdir()
    _exercise_batch_daily_settled_fixed_and_callback(before, monkeypatch)
    assert observed
    earlier = observed[0]
    observed.clear()
    monkeypatch.setattr(v2, "sample_row", sample)
    after = tmp_path / "after"
    after.mkdir()
    with pytest.raises(BatchError, match="catalog"):
        _exercise_batch_daily_settled_fixed_and_callback(
            after, monkeypatch, late_catalog="2025-01-03"
        )
    assert observed and observed[0] == earlier
    assert not (after / "fixed-out" / "manifest.json").exists()


def test_product_daily_next_open_replays_pinned_revisions(tmp_path, monkeypatch):
    import json

    import test_batch_futures_v2 as v2

    original_sample = v2.sample_row

    def product_demands(self, start, end):
        return [
            CoverageCell(self.clock, day, "CFFEX.IF")
            for day in (*self.warmup_dates, *self.sessions)
        ]

    monkeypatch.setattr(SettledStrategy, "demands", product_demands)
    path, original = _exercise_batch_daily_settled_fixed_and_callback(tmp_path, monkeypatch)
    roots = {}
    for receipt in (tmp_path / "fixed" / "cache").rglob("receipt.json"):
        capability = json.loads(receipt.read_text())["capability_id"]
        roots.setdefault(capability, []).append(str(receipt.parent))
    assert {
        "future-bar",
        "future-contract-catalog",
        "trading-calendar",
        "futures_open",
        "execution-terms",
    } <= roots.keys()
    doc = yaml.safe_load(path.read_text())
    doc["dal"].pop("cache_dir", None)
    doc["dal"]["sources"] = {cap: doc["dal"]["sources"][cap] for cap in roots}
    doc["dal"]["revisions"] = roots
    path.write_text(yaml.safe_dump(doc))
    run_batch(
        load_config(path, start=DAYS[0], end=DAYS[-1]),
        base_dir=tmp_path / "pinned-work",
        output=tmp_path / "pinned-out",
        date_source="cli",
    )
    pinned = read_results(tmp_path / "pinned-out").instances["strategy-1"].tables
    for table in ("daily", "decisions", "allocations", "orders", "fills", "positions", "ledger"):
        assert pinned[table].to_pylist() == original[table].to_pylist()

    bad_dir = tmp_path / "late-catalog"
    bad_dir.mkdir()
    monkeypatch.setattr(v2, "sample_row", original_sample)
    with pytest.raises(BatchError, match="catalog"):
        _exercise_batch_daily_settled_fixed_and_callback(bad_dir, monkeypatch, late_catalog=True)

    def covers_warmup(root):
        partitions = json.loads((root / "partitions.json").read_text())["partitions"]
        return any(["2024-12-31", "CFFEX.IF"] in item["cells"] for item in partitions)

    bad_catalogs = [
        receipt.parent
        for receipt in (bad_dir / "fixed" / "cache").rglob("receipt.json")
        if json.loads(receipt.read_text())["capability_id"] == "future-contract-catalog"
        and covers_warmup(receipt.parent)
    ]
    assert len(bad_catalogs) == 1
    doc["dal"]["revisions"]["future-contract-catalog"] = [
        root for root in roots["future-contract-catalog"] if not covers_warmup(Path(root))
    ] + [str(bad_catalogs[0])]
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(BatchError, match="catalog"):
        run_batch(
            load_config(path, start=DAYS[0], end=DAYS[-1]),
            base_dir=tmp_path / "late-pinned-work",
            output=tmp_path / "late-pinned-out",
            date_source="cli",
        )
    assert not (tmp_path / "late-pinned-out" / "manifest.json").exists()


@pytest.mark.parametrize("catalog_manifest", [False, True])
@pytest.mark.parametrize("damage", [None, "record", "duplicate", "late", "binding"])
def test_product_daily_replays_full_physical_manifest_per_day(
    tmp_path, monkeypatch, damage, catalog_manifest
):
    import json

    import joseph_dal

    found = {}
    original_admit = joseph_dal.admit_capabilities

    def capture(request):
        result = original_admit(request)
        cells = request.demands.get("future-bar", ())
        if cells and all(cell.symbol == "CFFEX.IF" for cell in cells):
            for candidate in result.window("future-bar").candidates:
                manifest = candidate.result.manifest
                if manifest.get("status") == "success":
                    for cell in manifest["demand"]:
                        found[cell["day"]] = manifest
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture)
    monkeypatch.setattr(
        SettledStrategy,
        "demands",
        lambda self, start, end: [
            CoverageCell(self.clock, day, "CFFEX.IF")
            for day in (*self.warmup_dates, *self.sessions)
        ],
    )
    path, baseline = _exercise_batch_daily_settled_fixed_and_callback(tmp_path, monkeypatch)
    manifests = [found[day] for day in sorted(found)]
    assert len(manifests) == 3
    manifest = _joined_daily_manifests(manifests)
    if damage == "record":
        # Damage a later day's record: verifying only the first day's slice must not pass.
        manifest["revisions"][-1] = {
            **manifest["revisions"][-1],
            "record": {**manifest["revisions"][-1]["record"], "content_digest": "0" * 64},
        }
    elif damage == "duplicate":
        manifest["revisions"].append(manifest["revisions"][-1])
    elif damage == "binding":
        manifest["catalog_binding"]["binding"]["binding_digest"] = "0" * 64
    manifest_path = tmp_path / "physical-replay-manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    roots = {}
    for receipt in (tmp_path / "fixed" / "cache").rglob("receipt.json"):
        cap = json.loads(receipt.read_text())["capability_id"]
        roots.setdefault(cap, []).append(str(receipt.parent))
    doc = yaml.safe_load(path.read_text())
    doc["dal"].pop("cache_dir", None)
    doc["dal"]["sources"] = {cap: doc["dal"]["sources"][cap] for cap in roots}
    doc["dal"]["revisions"] = {cap: paths for cap, paths in roots.items() if cap != "future-bar"}
    doc["dal"]["replay_manifests"] = {"future-bar": str(manifest_path)}
    if catalog_manifest:
        from datetime import date

        from joseph_mini.batch import _load_plugins, batch_sources
        from joseph_mini.batch_admission import AdmissionState

        config = load_config(path, start=DAYS[0], end=DAYS[-1])
        modules, _ = _load_plugins(config.plugins)
        providers, _ = batch_sources(config, modules, None)
        state = AdmissionState(config, providers, tmp_path, tmp_path / "fixed" / "cache", {})
        days = [date.fromisoformat(day) for day in ("2024-12-31", *DAYS)]
        cells = {CoverageCell("future-contract-catalog", day, "CFFEX.IF") for day in days}
        admitted = state._admit_raw(
            {"future-contract-catalog": cells},
            tmp_path / "catalog-manifest-work",
            context=state.context_for(days),
        )
        catalog = admitted.window("future-contract-catalog").result.manifest
        catalog_path = tmp_path / "catalog-replay-manifest.json"
        catalog_path.write_text(json.dumps(catalog))
        doc["dal"]["revisions"].pop("future-contract-catalog")
        doc["dal"]["replay_manifests"]["future-contract-catalog"] = str(catalog_path)
    if damage == "late":
        doc["decision_cutoffs"]["2024-12-31"] = shanghai("2024-12-31", "14:59")
    path.write_text(yaml.safe_dump(doc))

    def replay():
        run_batch(
            load_config(path, start=DAYS[0], end=DAYS[-1]),
            base_dir=tmp_path / "manifest-work",
            output=tmp_path / "manifest-out",
            date_source="cli",
        )

    if damage is not None:
        with pytest.raises(BatchError):
            replay()
        assert not (tmp_path / "manifest-out" / "manifest.json").exists()
    else:
        replay()
        result = read_results(tmp_path / "manifest-out").instances["strategy-1"].tables
        for table in (
            "daily",
            "decisions",
            "allocations",
            "orders",
            "fills",
            "positions",
            "ledger",
        ):
            assert result[table].to_pylist() == baseline[table].to_pylist()


def test_batch_daily_settled_fixed_and_callback_agree(tmp_path, monkeypatch):
    _exercise_batch_daily_settled_fixed_and_callback(tmp_path, monkeypatch)


def _exercise_batch_daily_settled_fixed_and_callback(tmp_path, monkeypatch, *, late_catalog=False):
    env_builder(tmp_path, monkeypatch)
    import batch_fixture
    import weight_stub

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", SettledStrategy)
    monkeypatch.setattr(
        batch_fixture.FixtureProvider,
        "capabilities",
        (
            *(
                cap
                for cap in batch_fixture.FixtureProvider.capabilities
                if cap.capability_id != "futures_open"
            ),
            CapabilityDeclaration(
                capability_id="futures_open",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    import test_batch_futures_v2 as v2

    sample = v2.sample_row

    def published(cap, day, symbol=CONTRACT):
        row, stamp = sample(cap, day, symbol)
        if cap in (v2.CAT, v2.TERMS):
            stamp -= timedelta(days=1)
        late_day = late_catalog if isinstance(late_catalog, str) else "2024-12-31"
        if late_catalog and cap == v2.CAT and day.isoformat() == late_day:
            stamp += timedelta(days=3)
        return row, stamp

    monkeypatch.setattr(v2, "sample_row", published)
    path, _ = configure(tmp_path, monkeypatch)
    import json

    rows_path = tmp_path / "rows.json"
    data = json.loads(rows_path.read_text())
    data["futures_open"] = [
        {
            "day": day,
            "subject": CONTRACT,
            "symbol": CONTRACT,
            "timestamp": shanghai(day, "09:30"),
            "session_open": shanghai(day, "09:30"),
            "known_at": shanghai(day, "09:30"),
            "tradable": True,
            "capacity": 100,
            "price": 3000.0,
        }
        for day in DAYS
    ]
    rows_path.write_text(json.dumps(data))
    doc = yaml.safe_load(path.read_text())
    doc["dal"]["sources"]["futures_open"] = ["fixture"]
    doc["trading_sessions"] = {
        "timezone": "Asia/Shanghai",
        "windows": [{"start": "09:30", "end": "11:30"}, {"start": "13:00", "end": "15:00"}],
    }
    doc["accounts"][0]["fractional_diagnostic"] = False
    doc["trading_gateway"] = {
        "klass": "NaiveBarGateway",
        "params": {"fill_timing": "next_open", "participation": 1.0, "post_close_time": "15:00"},
    }
    for name in ("decision_cutoffs", "settlement_cutoffs", "session_close"):
        clock = "15:00" if name == "session_close" else "17:00"
        doc[name] = {day: shanghai(day, clock) for day in DAYS}
    doc["decision_cutoffs"]["2024-12-31"] = shanghai("2024-12-31", "17:00")
    path.write_text(yaml.safe_dump(doc))

    def replay(name):
        run_batch(
            load_config(path, start=DAYS[0], end=DAYS[-1]),
            base_dir=tmp_path / name,
            output=tmp_path / (name + "-out"),
            date_source="cli",
        )
        effective = json.loads((tmp_path / (name + "-out") / "run.json").read_text())[
            "effective_gateway_params"
        ]
        assert effective["bar_class"] == "opening_point"
        assert effective["accepts_opening_capacity"] is True
        return read_results(tmp_path / (name + "-out")).instances["strategy-1"].tables

    builds = []
    original = WeightStub.build_targets

    def build(self, as_of, weights, context):
        _assert_target_view(context, as_of, CONTRACT)
        builds.append(context.main("IF", as_of))
        return original(self, as_of, weights, context)

    monkeypatch.setattr(SettledStrategy, "build_targets", build)
    fixed = replay("fixed")
    assert builds == [CONTRACT]
    calls = []

    def decide_after_settlement(self, as_of, view, account):
        calls.append((as_of, account))
        return [("IF", self.weight)]

    monkeypatch.setattr(
        SettledStrategy, "decide_after_settlement", decide_after_settlement, raising=False
    )
    adaptive = replay("adaptive")
    assert builds == [CONTRACT, CONTRACT]
    assert len(calls) == 1
    for table in ("orders", "fills", "positions"):
        assert fixed[table].to_pylist() == adaptive[table].to_pylist()
    assert fixed["fills"].num_rows > 0
    return path, fixed


PRODUCTS = ("CFFEX.IF", "CFFEX.IH", "CFFEX.IC", "CFFEX.IM")
CONTRACTS = tuple(f"{product}2502" for product in PRODUCTS)
MULTI_DAYS = (*DAYS, "2025-01-06")


class FourProductStrategy(WeightStub):
    clock = "future-bar"
    decision_timing = "next_open"
    additional_instruments = CONTRACTS[1:]

    def demands(self, start, end):
        return [
            CoverageCell(self.clock, day, symbol) for day in self.sessions for symbol in CONTRACTS
        ]

    def decide_composite(self, as_of, view):
        from weight_stub import ZONE

        stamp = as_of.astimezone(ZONE).replace(tzinfo=None)
        self.decisions.extend(
            {
                "decision_id": f"{stamp.date()}#{index}",
                "trading_date": stamp.date(),
                "timestamp": stamp,
                "symbol": product,
                "weight": 0.6,
                "inputs": {},
            }
            for index, product in enumerate(PRODUCTS)
        )
        return [
            {"signal": product, "as_of": as_of, "selector": contract, "weight": 0.6}
            for product, contract in zip(PRODUCTS, CONTRACTS, strict=True)
        ]

    def build_composite_targets(self, as_of, resolved, product_map, context):
        from types import SimpleNamespace

        from joseph_alpha.identity import compose_targets

        _assert_target_view(context, as_of, CONTRACTS[0])
        targets = []
        for combined in compose_targets(resolved):
            product = product_map[combined.contract]
            quantity = context.allocation.target(
                product,
                combined.contract,
                combined.weight,
                context.price(combined.contract, as_of),
                context.multiplier(combined.contract, as_of),
            )
            targets.append(
                (
                    SimpleNamespace(
                        as_of=as_of,
                        product=product,
                        contract=combined.contract,
                        weight=combined.weight,
                        quantity=quantity,
                    ),
                    combined,
                )
            )
        return targets


def multi_batch_fixture(tmp_path, monkeypatch, *, capacity=100, late=False):
    import json
    from datetime import date, timedelta

    env_builder(tmp_path, monkeypatch)
    import batch_fixture
    import test_batch_futures_v2 as v2
    import weight_stub
    from joseph_dal.row_provider import RowFetchResult

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", FourProductStrategy)
    monkeypatch.setattr(
        batch_fixture.FixtureProvider,
        "capabilities",
        (
            *batch_fixture.FixtureProvider.capabilities,
            CapabilityDeclaration(
                capability_id="futures_open",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    path, _ = configure(tmp_path, monkeypatch)
    data_path = tmp_path / "rows.json"
    data = json.loads(data_path.read_text())
    data["trading-calendar"] += [
        {
            "day": day,
            "subject": None,
            "timestamp": shanghai(day, "00:00"),
            "is_trading": day in MULTI_DAYS,
        }
        for day in ("2025-01-04", "2025-01-05", *MULTI_DAYS[2:])
    ]
    data["futures_open"] = [
        {
            "day": day,
            "subject": symbol,
            "symbol": symbol,
            "timestamp": shanghai(day, "09:30"),
            "session_open": shanghai(day, "09:30"),
            "known_at": shanghai(day, "09:31" if late and day == DAYS[1] else "09:30"),
            "tradable": True,
            "capacity": capacity,
            "price": 3000.0,
        }
        for day in MULTI_DAYS
        for symbol in CONTRACTS
    ]
    data_path.write_text(json.dumps(data))

    def registration(cap):
        def key(row):
            return CoverageCell(cap, date.fromisoformat(str(row["day"])), row["subject"])

        def fetch(cells):
            output, completeness = [], {}
            for cell in cells:
                symbols = (
                    CONTRACTS
                    if cap == v2.TERMS and cell.symbol is None
                    else ((f"{cell.symbol}2502",) if cap == v2.CAT else (cell.symbol,))
                )
                for symbol in symbols:
                    product = symbol[:-4]
                    row, stamp = v2.sample_row(cap, cell.day, symbol)
                    if cap in (v2.CAT, v2.TERMS):
                        stamp -= timedelta(days=4)
                    if cap == v2.CAT:
                        row.update(product=product, multiplier=300.0, tick_size=0.2)
                        completeness[cell] = stamp
                    if cap == v2.BAR:
                        row.update(product=product, settle=3000.0, close=3000.0)
                    if cap == v2.BAR:
                        row["availability"] = {"close": stamp}
                    output.append(v2.stamped(row, cell.day, symbol, cell.symbol, stamp))
            return RowFetchResult(output, completeness=completeness)

        return v2.sample_spec("multi-" + cap, cap, key, fetch)

    doc = yaml.safe_load(path.read_text())
    for cap in (v2.BAR, v2.CAT, v2.TERMS):
        spec = registration(cap)
        weight_stub.DAL_PROVIDERS[spec.provider_id] = spec
        doc["dal"]["sources"][cap] = [spec.provider_id]
    doc["dal"]["sources"]["futures_open"] = ["fixture"]
    doc["strategies"][0]["params"]["products"] = list(PRODUCTS)
    doc["accounts"][0]["fractional_diagnostic"] = False
    doc["trading_sessions"] = {
        "timezone": "Asia/Shanghai",
        "windows": [{"start": "09:30", "end": "11:30"}, {"start": "13:00", "end": "15:00"}],
    }
    doc["trading_gateway"] = {
        "klass": "NaiveBarGateway",
        "params": {"fill_timing": "next_open", "participation": 0.5, "post_close_time": "15:00"},
    }
    for name in ("decision_cutoffs", "settlement_cutoffs", "session_close"):
        doc[name] = {
            day: shanghai(day, "15:00" if name == "session_close" else "17:00")
            for day in MULTI_DAYS
        }
    doc["decision_cutoffs"]["2024-12-31"] = shanghai("2024-12-31", "17:00")
    path.write_text(yaml.safe_dump(doc))

    def replay(name):
        run_batch(
            load_config(path, start=MULTI_DAYS[0], end=MULTI_DAYS[-1]),
            base_dir=tmp_path / name,
            output=tmp_path / (name + "-out"),
            date_source="cli",
        )
        return read_results(tmp_path / (name + "-out")).instances["strategy-1"].tables

    return replay


def test_four_product_settled_batch_reconciles(tmp_path, monkeypatch):
    import math
    from itertools import pairwise

    import pytest

    replay = multi_batch_fixture(tmp_path, monkeypatch)
    fixed = replay("fixed-four")
    snapshots = []

    def feedback(self, as_of, view, account):
        snapshots.append(account)
        return [(product, 0.6) for product in PRODUCTS]

    monkeypatch.setattr(FourProductStrategy, "decide_after_settlement", feedback, raising=False)
    adaptive = replay("feedback-four")
    assert len(snapshots) == 2
    for table in ("daily", "decisions", "allocations", "orders", "fills", "positions", "ledger"):
        assert fixed[table].to_pylist() == adaptive[table].to_pylist(), table
    daily = fixed["daily"].to_pylist()
    assert len(daily) == 3
    assert [row["equity"] for row in daily] == pytest.approx([3_000_000, 2_994_960, 2_994_960])
    assert [row["fees"] for row in daily] == pytest.approx([0, 5040, 0])
    assert all(row["equity"] > 0 for row in daily)
    equity = [3_000_000.0, *(row["equity"] for row in daily)]
    assert sum(math.log(b / a) for a, b in pairwise(equity)) == pytest.approx(
        math.log(equity[-1] / equity[0]), abs=1e-10
    )
    assert all(
        not row["submitted_at"].startswith(MULTI_DAYS[-1]) for row in fixed["orders"].to_pylist()
    )
    assert {row["symbol"] for row in fixed["fills"].to_pylist()} == set(CONTRACTS)
    assert sum(row["fee"] for row in fixed["fills"].to_pylist()) == pytest.approx(
        sum(row["fees"] for row in daily)
    )


def test_settled_sizing_reacts_to_fees_without_replaying_strategy(tmp_path, monkeypatch):
    import pytest
    import test_batch_futures_v2 as v2

    sample = v2.sample_row

    def priced(cap, day, symbol=CONTRACT):
        row, stamp = sample(cap, day, symbol)
        if cap == v2.TERMS and day.isoformat() == DAYS[1]:
            row["rate"] = 0.0002
        return row, stamp

    monkeypatch.setattr(v2, "sample_row", priced)
    replay = multi_batch_fixture(tmp_path, monkeypatch)
    seen = []
    built = []

    def feedback(self, as_of, view, account):
        seen.append(account)
        return [(product, 0.6) for product in PRODUCTS]

    def build(self, as_of, weights, context):
        built.append(tuple(weights))
        return WeightStub.build_targets(self, as_of, weights, context)

    monkeypatch.setattr(FourProductStrategy, "decide_after_settlement", feedback, raising=False)
    monkeypatch.setattr(FourProductStrategy, "build_targets", build)
    result = replay("fees")
    assert built == [tuple((product, 0.6) for product in PRODUCTS)] * 2
    assert [s.net_equity for s in seen] == pytest.approx([3_000_000, 2_998_560])
    assert len(seen[1].fills) == 4
    assert all(fill.fee == pytest.approx(360) for fill in seen[1].fills)
    assert {p.symbol: p.quantity for p in seen[1].positions} == dict.fromkeys(CONTRACTS, 2)
    # The same 60% target falls below the two-lot threshold after opening fees.
    exits = [row for row in result["orders"].to_pylist() if row["submitted_at"].startswith(DAYS[1])]
    assert {row["symbol"]: row["quantity"] for row in exits} == dict.fromkeys(CONTRACTS, 1)


def test_product_clock_exit_needs_held_contract_opening_data(tmp_path, monkeypatch):
    import json

    import test_batch_futures_v2 as v2

    sample = v2.sample_row

    def priced(cap, day, symbol=CONTRACT):
        row, stamp = sample(cap, day, symbol)
        if cap == v2.TERMS and day.isoformat() == DAYS[1]:
            row["rate"] = 0.0002
        return row, stamp

    monkeypatch.setattr(v2, "sample_row", priced)
    replay = multi_batch_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(
        FourProductStrategy,
        "demands",
        lambda self, start, end: [
            CoverageCell(self.clock, day, product)
            for day in (*self.warmup_dates, *self.sessions)
            for product in PRODUCTS
        ],
    )
    monkeypatch.setattr(
        FourProductStrategy,
        "decide_after_settlement",
        lambda self, as_of, view, account: [
            (
                product,
                0.0
                if as_of.astimezone(ZoneInfo("Asia/Shanghai")).date().isoformat() == DAYS[1]
                else 0.6,
            )
            for product in PRODUCTS
        ],
        raising=False,
    )
    monkeypatch.setattr(FourProductStrategy, "build_targets", WeightStub.build_targets)
    tables = replay("product-exit")
    close = [row for row in tables["fills"].to_pylist() if row["offset"] == "CLOSE"]
    assert {row["symbol"] for row in close} == set(CONTRACTS)
    assert all(row["fill_quantity"] == 2 for row in close)
    assert all(row["trading_date"].isoformat() == MULTI_DAYS[-1] for row in close)
    assert not [
        row
        for row in tables["positions"].to_pylist()
        if row["trading_date"].isoformat() == MULTI_DAYS[-1]
    ]
    roots = {}
    for receipt in (tmp_path / "product-exit" / "cache").rglob("receipt.json"):
        capability = json.loads(receipt.read_text())["capability_id"]
        roots.setdefault(capability, []).append(str(receipt.parent))
    config = yaml.safe_load((tmp_path / "config.yaml").read_text())
    config["dal"].pop("cache_dir", None)
    config["dal"]["sources"] = {cap: config["dal"]["sources"][cap] for cap in roots}
    config["dal"]["revisions"] = roots
    pinned_path = tmp_path / "product-exit-pinned.yaml"
    pinned_path.write_text(yaml.safe_dump(config))
    run_batch(
        load_config(pinned_path, start=MULTI_DAYS[0], end=MULTI_DAYS[-1]),
        base_dir=tmp_path / "product-exit-pinned-work",
        output=tmp_path / "product-exit-pinned-out",
        date_source="cli",
    )
    pinned = read_results(tmp_path / "product-exit-pinned-out").instances["strategy-1"].tables
    for table in ("daily", "decisions", "allocations", "orders", "fills", "positions", "ledger"):
        assert tables[table].to_pylist() == pinned[table].to_pylist()
    rows_path = tmp_path / "rows.json"
    data = json.loads(rows_path.read_text())
    data["futures_open"] = [
        row
        for row in data["futures_open"]
        if (row["day"], row["symbol"]) != (MULTI_DAYS[-1], CONTRACTS[0])
    ]
    rows_path.write_text(json.dumps(data))
    with pytest.raises(BatchError, match="(?i)(future|opening|open|coverage)"):
        replay("missing-held-open")
    assert not (tmp_path / "missing-held-open-out" / "manifest.json").exists()
    bad_open = [
        str(receipt.parent)
        for receipt in (tmp_path / "missing-held-open" / "cache").rglob("receipt.json")
        if json.loads(receipt.read_text())["capability_id"] == "futures_open"
    ]
    assert len(bad_open) == 1
    config["dal"]["revisions"]["futures_open"] = bad_open
    pinned_path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError, match="(?i)(future|opening|open|coverage)"):
        run_batch(
            load_config(pinned_path, start=MULTI_DAYS[0], end=MULTI_DAYS[-1]),
            base_dir=tmp_path / "missing-held-pinned-work",
            output=tmp_path / "missing-held-pinned-out",
            date_source="cli",
        )
    assert not (tmp_path / "missing-held-pinned-out" / "manifest.json").exists()


@pytest.mark.parametrize(
    "scenario",
    [
        "roll",
        "null",
        "missing-old-open",
        "flat",
        "flat-missing-old-open",
        "missing-first-open",
        "declared-missing-open",
    ],
)
def test_daily_product_selector_carries_old_leg(tmp_path, monkeypatch, scenario):
    import json
    import sys
    from types import ModuleType

    import joseph_dal
    from canonical_fixture import OTHER, PRIMARY, canonical_sources, install_env, make_data

    class Dynamic(SettledStrategy):
        def demands(self, start, end):
            return [
                CoverageCell(self.clock, day, "CFFEX.IF")
                for day in (*self.warmup_dates, *self.sessions)
            ]

        def decide(self, as_of, view):
            stamp = as_of.astimezone(ZoneInfo(self.timezone)).replace(tzinfo=None)
            self.decisions.append(
                {
                    "decision_id": f"{stamp.date()}#0",
                    "trading_date": stamp.date(),
                    "timestamp": stamp,
                    "symbol": "CFFEX.IF",
                    "weight": self.weight,
                    "inputs": {},
                }
            )
            return [("CFFEX.IF", self.weight)]

    manifests = {}
    opening_requests = set()
    original_admit = joseph_dal.admit_capabilities

    def capture(request):
        opening_requests.update(request.demands.get("futures_open", ()))
        result = original_admit(request)
        cells = request.demands.get("future-bar", ())
        if cells and all(cell.symbol == "CFFEX.IF" for cell in cells):
            for candidate in result.window("future-bar").candidates:
                manifest = candidate.result.manifest
                if manifest.get("status") == "success":
                    for cell in manifest["demand"]:
                        manifests[cell["day"]] = manifest
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture)
    data = make_data()
    trading = [row["day"] for row in data["trading-calendar"] if row["is_trading"]]
    previous = dict(zip(trading[1:], trading[:-1], strict=True))
    for capability in ("future-contract-catalog", "execution-terms"):
        for row in data[capability]:
            if row["day"] not in previous:
                continue
            stamp = shanghai(previous[row["day"]], "15:00")
            row["timestamp"] = row["known_at"] = stamp
            row["field_known_at"] = dict.fromkeys(row["field_known_at"], stamp)
    for row in data["future-bar"]:
        if row["day"] == "2025-01-02":
            row["open_interest"] = 9000.0 if row["symbol"] == OTHER else 1000.0
            if scenario == "null":
                row["volume"] = 0.0
    for row in data["futures_open"]:
        row["capacity"] = 100
    if scenario in {"missing-old-open", "flat-missing-old-open"}:
        data["futures_open"] = [
            row
            for row in data["futures_open"]
            if (row["day"], row["symbol"]) != (MULTI_DAYS[-1], PRIMARY)
        ]
    if scenario in {"missing-first-open", "declared-missing-open"}:
        data["futures_open"] = [
            row
            for row in data["futures_open"]
            if (row["day"], row["symbol"]) != (MULTI_DAYS[0], PRIMARY)
        ]
    install_env(tmp_path, monkeypatch, data)
    module = ModuleType("daily_dynamic_probe")
    module.STRATEGIES = {"Dynamic": Dynamic}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    days = MULTI_DAYS
    doc = {
        "plugins": [module.__name__, "canonical_fixture"],
        "portfolios": [{"id": "equal", "klass": "ActiveEqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 3_000_000, "fractional_diagnostic": False}],
        "strategies": [
            {
                "id": "strategy-1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "Dynamic",
                "params": {
                    "products": ["CFFEX.IF"],
                    "primary_instrument": "CFFEX.IF%1",
                    "weight": 0.0 if scenario in {"flat", "flat-missing-old-open"} else 0.6,
                },
            }
        ],
        "universe": {"plugins": ["futures"], "filters": {"futures": {"min_volume": 1}}},
        "dal": {
            "cache_dir": "cache",
            "sources": canonical_sources(
                "futures_open", exclude=("example-bars", "future-bar-minute")
            ),
        },
        "trading_sessions": {
            "timezone": "Asia/Shanghai",
            "windows": [{"start": "09:30", "end": "11:30"}, {"start": "13:00", "end": "15:00"}],
        },
        "trading_gateway": {
            "klass": "NaiveBarGateway",
            "params": {
                "fill_timing": "next_open",
                "participation": 0.5,
                "post_close_time": "15:00",
            },
        },
        "session_close": {day: shanghai(day, "15:00") for day in days},
        "settlement_cutoffs": {day: shanghai(day, "17:00") for day in days},
        "decision_cutoffs": {day: shanghai(day, "17:00") for day in (*days, "2024-12-31")},
    }
    if scenario == "declared-missing-open":
        doc["strategies"][0]["prepare_coverage"] = [PRIMARY]
    path = tmp_path / "dynamic.yaml"
    path.write_text(yaml.safe_dump(doc))

    def replay():
        run_batch(
            load_config(path, start=days[0], end=days[-1]),
            base_dir=tmp_path / "dynamic-work",
            output=tmp_path / "dynamic-out",
            date_source="cli",
        )

    if scenario in {"missing-first-open", "declared-missing-open", "missing-old-open"}:
        report = run_batch(
            load_config(path, start=days[0], end=days[-1]),
            base_dir=tmp_path / "prepare",
            date_source="cli",
            prepare_only=True,
        )
        if scenario != "missing-first-open":
            assert report["status"] != "prepared" and PRIMARY in report["error"]
            if scenario == "declared-missing-open":
                return
        else:
            assert report["status"] == "prepared", report.get("error")
            assert not any(cell.day.isoformat() == days[0] for cell in opening_requests)
        opening_requests.clear()
    if scenario == "missing-old-open":
        with pytest.raises(BatchError, match="(?i)(opening|open|coverage)"):
            replay()
        assert not (tmp_path / "dynamic-out" / "manifest.json").exists()
        return
    replay()
    result = read_results(tmp_path / "dynamic-out")
    instance = result.instances["strategy-1"]
    fills = instance.tables["fills"].to_pylist()
    assert not any(cell.day.isoformat() == days[0] for cell in opening_requests)
    if scenario in {"flat", "flat-missing-old-open"}:
        assert not fills and not opening_requests
        return
    assert any(
        cell.day.isoformat() == days[1] and cell.symbol == PRIMARY for cell in opening_requests
    )
    assert any(
        cell.day.isoformat() == days[-1] and cell.symbol == PRIMARY for cell in opening_requests
    )
    assert any(row["symbol"] == PRIMARY and row["offset"] == "OPEN" for row in fills)
    assert any(row["symbol"] == PRIMARY and row["offset"] == "CLOSE" for row in fills)
    if scenario in {"roll", "missing-first-open"}:
        assert [(row["symbol"], row["offset"]) for row in fills] == [
            (PRIMARY, "OPEN"),
            (PRIMARY, "CLOSE"),
            (OTHER, "OPEN"),
        ]
    else:
        assert any(entry["status"] == "null" for entry in result.run["strategies"][0]["universe"])

    roots = {}
    for receipt in (tmp_path / "dynamic-work" / "cache").rglob("receipt.json"):
        capability = json.loads(receipt.read_text())["capability_id"]
        roots.setdefault(capability, []).append(str(receipt.parent))
    assert "future-bar" in roots and manifests
    doc["dal"].pop("cache_dir", None)
    doc["dal"]["sources"] = {cap: doc["dal"]["sources"][cap] for cap in roots}
    doc["dal"]["revisions"] = roots
    for mode in ("revision", "manifest"):
        if mode == "manifest":
            parts = [manifests[day] for day in sorted(manifests)]
            manifest = _joined_daily_manifests(parts)
            manifest_path = tmp_path / "physical-manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            doc["dal"]["revisions"] = {
                cap: paths for cap, paths in roots.items() if cap != "future-bar"
            }
            doc["dal"]["replay_manifests"] = {"future-bar": str(manifest_path)}
        path.write_text(yaml.safe_dump(doc))
        run_batch(
            load_config(path, start=days[0], end=days[-1]),
            base_dir=tmp_path / f"{mode}-work",
            output=tmp_path / f"{mode}-out",
            date_source="cli",
        )
        fixed = read_results(tmp_path / f"{mode}-out").instances["strategy-1"].tables
        for table in (
            "daily",
            "decisions",
            "allocations",
            "orders",
            "fills",
            "positions",
            "ledger",
        ):
            assert fixed[table].to_pylist() == instance.tables[table].to_pylist()


def test_four_product_open_capacity_limits_fills(tmp_path, monkeypatch):
    replay = multi_batch_fixture(tmp_path, monkeypatch, capacity=2)
    tables = replay("capacity-four")
    fills = [r for r in tables["fills"].to_pylist() if r["trading_date"].isoformat() == DAYS[1]]
    orders = [r for r in tables["orders"].to_pylist() if r["submitted_at"].startswith(DAYS[0])]
    assert {r["symbol"] for r in fills} == set(CONTRACTS)
    assert all(r["fill_quantity"] == 1 for r in fills)
    assert len(orders) == 4 and all(r["quantity"] == 2 for r in orders)


def test_four_product_rejects_late_open(tmp_path, monkeypatch):
    import pytest

    from joseph_mini.batch import BatchError

    replay = multi_batch_fixture(tmp_path, monkeypatch, late=True)
    with pytest.raises(BatchError, match="(?i)(late|opening|open|known)"):
        replay("late-four")


def _boundary_batch(tmp_path, monkeypatch, capital, weight, *, instances=1):
    """Run fixed and feedback strategies against identical physical opening data."""
    import json

    env_builder(tmp_path, monkeypatch)
    import batch_fixture
    import test_batch_futures_v2 as v2
    import weight_stub

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", SettledStrategy)
    monkeypatch.setattr(
        batch_fixture.FixtureProvider,
        "capabilities",
        (
            *batch_fixture.FixtureProvider.capabilities,
            CapabilityDeclaration(
                capability_id="futures_open",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    sample = v2.sample_row

    def published(cap, day, symbol=CONTRACT):
        row, stamp = sample(cap, day, symbol)
        if cap in (v2.CAT, v2.TERMS):
            stamp -= timedelta(days=1)
        return row, stamp

    monkeypatch.setattr(v2, "sample_row", published)
    path, _ = configure(tmp_path, monkeypatch)
    rows_path = tmp_path / "rows.json"
    data = json.loads(rows_path.read_text())
    data["futures_open"] = [
        {
            "day": day,
            "subject": CONTRACT,
            "symbol": CONTRACT,
            "timestamp": shanghai(day, "09:30"),
            "session_open": shanghai(day, "09:30"),
            "known_at": shanghai(day, "09:30"),
            "tradable": True,
            "capacity": 100,
            "price": 3000.0,
        }
        for day in DAYS
    ]
    rows_path.write_text(json.dumps(data))
    doc = yaml.safe_load(path.read_text())
    doc["accounts"][0].update(initial_capital=capital, fractional_diagnostic=False)
    doc["strategies"][0]["params"]["weight"] = weight
    if instances == 2:
        import copy

        second = copy.deepcopy(doc["strategies"][0])
        second["id"] = "strategy-2"
        doc["strategies"].append(second)
    doc["dal"]["sources"]["futures_open"] = ["fixture"]
    doc["trading_sessions"] = {
        "timezone": "Asia/Shanghai",
        "windows": [{"start": "09:30", "end": "11:30"}, {"start": "13:00", "end": "15:00"}],
    }
    doc["trading_gateway"] = {
        "klass": "NaiveBarGateway",
        "params": {"fill_timing": "next_open", "participation": 1.0, "post_close_time": "15:00"},
    }
    for name in ("decision_cutoffs", "settlement_cutoffs", "session_close"):
        doc[name] = {
            day: shanghai(day, "15:00" if name == "session_close" else "17:00") for day in DAYS
        }
    path.write_text(yaml.safe_dump(doc))

    def replay(name):
        output = tmp_path / (name + "-boundary-out")
        run_batch(
            load_config(path, start=DAYS[0], end=DAYS[-1]),
            base_dir=tmp_path / name,
            output=output,
            date_source="cli",
        )
        return read_results(output).instances

    fixed = replay("fixed")
    seen = []

    def feedback(self, as_of, view, account):
        seen.append(account.net_equity)
        return [("IF", self.weight)]

    monkeypatch.setattr(SettledStrategy, "decide_after_settlement", feedback, raising=False)
    adaptive = replay("feedback")
    return fixed, adaptive, seen


def _assert_boundary_lots(instances, quantity, side):
    for instance in instances.values():
        tables = instance.tables
        allocations = tables["allocations"].to_pylist()
        orders = tables["orders"].to_pylist()
        fills = tables["fills"].to_pylist()
        assert len(allocations) == len(orders) == len(fills) == 1
        assert allocations[0]["requested_quantity"] == quantity
        assert allocations[0]["admitted_quantity"] == quantity
        assert orders[0]["quantity"] == abs(quantity)
        assert orders[0]["side"] == side
        assert fills[0]["fill_quantity"] == abs(quantity)
        assert fills[0]["side"] == side


@pytest.mark.parametrize("capital,lots", [(89_999_999, 34), (90_000_000, 35), (90_000_001, 35)])
@pytest.mark.parametrize("direction", [1, -1], ids=["long", "short"])
def test_settled_decimal_boundary_through_batch(tmp_path, monkeypatch, capital, lots, direction):
    fixed, feedback, equities = _boundary_batch(tmp_path, monkeypatch, capital, direction * 0.35)
    assert equities == [capital]
    for result in (fixed, feedback):
        _assert_boundary_lots(result, direction * lots, "BUY" if direction > 0 else "SELL")
    for table in ("decisions", "allocations", "orders", "fills"):
        assert (
            fixed["strategy-1"].tables[table].to_pylist()
            == feedback["strategy-1"].tables[table].to_pylist()
        )


def test_settled_two_instances_size_funded_equity_once(tmp_path, monkeypatch):
    fixed, feedback, equities = _boundary_batch(
        tmp_path, monkeypatch, 90_000_000, 0.36, instances=2
    )
    assert equities == [45_000_000, 45_000_000]
    assert set(fixed) == set(feedback) == {"strategy-1", "strategy-2"}
    for result in (fixed, feedback):
        _assert_boundary_lots(result, 18, "BUY")
    for instance in fixed:
        for table in ("decisions", "allocations", "orders", "fills"):
            assert (
                fixed[instance].tables[table].to_pylist()
                == feedback[instance].tables[table].to_pylist()
            )


def test_session_funding_keeps_committed_capital_until_released():
    """Exercise funding and settled sizing across changing eligibility and exposure."""
    from joseph_mini.portfolio import SessionCapital, SessionFunding, SettledSizing

    funding = SessionFunding(90_000_000)
    balances = {0: 0.0, 1: 0.0}

    def session(eligible, committed, expected_transfers, expected_balances, expected_lots):
        states = {
            index: SessionCapital(eligible[index], balances[index], committed[index])
            for index in balances
        }
        count, transfers = funding.allocate(states)
        assert count == sum(eligible)
        assert {index: transfers.get(index, 0.0) for index in balances} == expected_transfers
        for index in balances:
            balances[index] += transfers.get(index, 0.0)
        assert balances == expected_balances
        assert sum(balances.values()) == 90_000_000
        # Each session is a fresh decision: unchanged weights use funded equity, not an old target.
        sizing = SettledSizing()
        lots = {
            index: sizing.decide(index, "IF", CONTRACT, 0.36, 3000.0, 300.0, balance).quantity
            for index, balance in balances.items()
            if eligible[index]
        }
        assert lots == expected_lots

    session(
        (True, True),
        (False, False),
        {0: 45_000_000, 1: 45_000_000},
        {0: 45_000_000, 1: 45_000_000},
        {0: 18, 1: 18},
    )
    # A loses eligibility while holding a position; its capital stays put.
    session((False, True), (True, False), {0: 0, 1: 0}, {0: 45_000_000, 1: 45_000_000}, {1: 18})
    # Once A is flat, its capital can be transferred to the eligible account.
    session(
        (False, True),
        (False, False),
        {0: -45_000_000, 1: 45_000_000},
        {0: 0, 1: 90_000_000},
        {1: 36},
    )
    # Re-eligibility does not pull funds from B while B has a position.
    session((True, True), (False, True), {0: 0, 1: 0}, {0: 0, 1: 90_000_000}, {0: 0, 1: 36})
    # A receives its share only after B has become flat.
    session(
        (True, True),
        (False, False),
        {0: 45_000_000, 1: -45_000_000},
        {0: 45_000_000, 1: 45_000_000},
        {0: 18, 1: 18},
    )


def test_research_late_terms_batch_warns_and_strict_rejects(tmp_path, monkeypatch):
    from collections import defaultdict
    from datetime import date

    import joseph_dal
    import test_batch_futures_v2 as v2

    from joseph_mini.batch import _load_plugins, batch_sources
    from joseph_mini.batch_admission import AdmissionState

    manifests = defaultdict(list)
    original_admit = joseph_dal.admit_capabilities

    def capture(request):
        result = original_admit(request)
        for capability, window in result.windows.items():
            manifests[capability].extend(item.result.manifest for item in window.candidates)
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture)
    path, _ = _exercise_batch_daily_settled_fixed_and_callback(tmp_path, monkeypatch)
    original_sample = v2.sample_row

    def late_terms(capability, day, symbol=CONTRACT):
        row, stamp = original_sample(capability, day, symbol)
        return row, stamp + timedelta(days=730) if capability == v2.TERMS else stamp

    monkeypatch.setattr(v2, "sample_row", late_terms)
    config = load_config(path, start=DAYS[0], end=DAYS[-1])
    modules, _ = _load_plugins(config.plugins)
    providers, _ = batch_sources(config, modules, None)
    state = AdmissionState(config, providers, tmp_path, tmp_path / "late-cache", {})
    cells = {CoverageCell(v2.TERMS, date.fromisoformat(day), None) for day in DAYS}
    manifests[v2.TERMS] = []
    state._admit_raw(
        {v2.TERMS: cells},
        tmp_path / "late-terms",
        cache_dir=tmp_path / "late-cache",
        context=state.context_for(
            (date.fromisoformat(day) for day in DAYS), contract_binding=joseph_dal.ContractBinding()
        ),
    )
    assert manifests[v2.TERMS]
    roles = {cap: v2._merge_receipt_roles(items) for cap, items in manifests.items()}
    _, ref = v2._write_bundle(tmp_path / "late-bundle.json", roles)
    doc = yaml.safe_load(path.read_text())
    doc["dal"].pop("cache_dir", None)
    doc["dal"]["manifest"] = ref
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(BatchError):
        run_batch(
            load_config(path, start=DAYS[0], end=DAYS[-1]),
            base_dir=tmp_path / "late-strict-work",
            output=tmp_path / "late-strict-out",
            date_source="cli",
        )
    assert not (tmp_path / "late-strict-out" / "manifest.json").exists()
    doc["dal"]["research_inputs"] = {
        "source": "synthetic",
        "reason": "late terms clocks",
        "scope": "futures",
        "manifest_sha256": ref["sha256"],
    }
    path.write_text(yaml.safe_dump(doc))
    run_batch(
        load_config(path, start=DAYS[0], end=DAYS[-1]),
        base_dir=tmp_path / "late-research-work",
        output=tmp_path / "late-research-out",
        date_source="cli",
    )
    result = read_results(tmp_path / "late-research-out")
    assert result.instances["strategy-1"].tables["fills"].num_rows
    assert any(
        warning["code"] == "research_execution_terms_clock_assumed"
        for warning in result.instances["strategy-1"].summary["warnings"]
    )


@pytest.mark.parametrize("research", [False, True])
def test_product_daily_clock_reads_authenticated_physical_bundle(tmp_path, monkeypatch, research):
    from collections import defaultdict

    import joseph_dal
    import test_batch_futures_v2 as v2

    captured = defaultdict(list)
    original = joseph_dal.admit_capabilities

    def capture(request):
        result = original(request)
        for capability, window in result.windows.items():
            captured[capability].extend(item.result.manifest for item in window.candidates)
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture)
    monkeypatch.setattr(
        SettledStrategy,
        "demands",
        lambda self, start, end: [
            CoverageCell(self.clock, day, "CFFEX.IF")
            for day in (*self.warmup_dates, *self.sessions)
        ],
    )
    path, baseline = _exercise_batch_daily_settled_fixed_and_callback(tmp_path, monkeypatch)
    from datetime import date

    from joseph_mini.batch import _load_plugins, batch_sources
    from joseph_mini.batch_admission import AdmissionState

    config = load_config(path, start=DAYS[0], end=DAYS[-1])
    modules, _ = _load_plugins(config.plugins)
    providers, _ = batch_sources(config, modules, None)
    state = AdmissionState(config, providers, tmp_path, tmp_path / "fixed" / "cache", {})
    days = [date.fromisoformat(day) for day in ("2024-12-31", *DAYS)]
    cells = {CoverageCell(v2.CAT, day, "CFFEX.IF") for day in days}
    state._admit_raw({v2.CAT: cells}, tmp_path / "bundle-catalog", context=state.context_for(days))
    roles = {cap: v2._merge_receipt_roles(items) for cap, items in captured.items()}
    _, ref = v2._write_bundle(tmp_path / "product-bundle.json", roles)
    doc = yaml.safe_load(path.read_text())
    doc["dal"].pop("cache_dir", None)
    doc["dal"]["manifest"] = ref
    if research:
        doc["dal"]["research_inputs"] = {
            "source": "synthetic",
            "reason": "test",
            "scope": "futures",
            "manifest_sha256": ref["sha256"],
        }
    path.write_text(yaml.safe_dump(doc))
    run_batch(
        load_config(path, start=DAYS[0], end=DAYS[-1]),
        base_dir=tmp_path / "bundle-work",
        output=tmp_path / "bundle-out",
        date_source="cli",
    )
    actual = read_results(tmp_path / "bundle-out").instances["strategy-1"].tables
    for table in ("daily", "decisions", "allocations", "orders", "fills", "positions", "ledger"):
        assert actual[table].to_pylist() == baseline[table].to_pylist()
    bundle_path = Path(ref["path"])
    bundle_path.write_bytes(bundle_path.read_bytes() + b" ")
    with pytest.raises(BatchError, match="(?i)(manifest|sha256|digest)"):
        run_batch(
            load_config(path, start=DAYS[0], end=DAYS[-1]),
            base_dir=tmp_path / "bad-bundle-work",
            output=tmp_path / "bad-bundle-out",
            date_source="cli",
        )
    assert not (tmp_path / "bad-bundle-out" / "manifest.json").exists()


@pytest.mark.parametrize("publication_hour", [15, 17, 18])
@pytest.mark.parametrize("research", [False, True])
def test_selector_account_keeps_close_confirmation_and_settlement_clocks(
    tmp_path, monkeypatch, publication_hour, research
):
    from collections import defaultdict
    from datetime import date, datetime

    import joseph_dal
    import test_batch_futures_v2 as v2

    from joseph_mini.batch import _load_plugins, batch_sources
    from joseph_mini.batch_admission import AdmissionState

    captured = defaultdict(list)
    original_admit = joseph_dal.admit_capabilities

    def capture(request):
        result = original_admit(request)
        for capability, window in result.windows.items():
            captured[capability].extend(item.result.manifest for item in window.candidates)
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture)
    monkeypatch.setattr(
        SettledStrategy,
        "demands",
        lambda self, start, end: [
            CoverageCell(self.clock, day, "CFFEX.IF")
            for day in (*self.warmup_dates, *self.sessions)
        ],
    )
    path, _ = _exercise_batch_daily_settled_fixed_and_callback(tmp_path, monkeypatch)
    original_sample = v2.sample_row

    def published(capability, day, symbol=CONTRACT):
        row, stamp = original_sample(capability, day, symbol)
        return row, stamp + timedelta(
            hours=publication_hour - 15
        ) if capability == v2.BAR else stamp

    monkeypatch.setattr(v2, "sample_row", published)
    config = load_config(path, start=DAYS[0], end=DAYS[-1])
    modules, _ = _load_plugins(config.plugins)
    providers, _ = batch_sources(config, modules, None)
    state = AdmissionState(config, providers, tmp_path, tmp_path / "late-bar-cache", {})
    days = [date.fromisoformat(day) for day in ("2024-12-31", *DAYS)]
    cat_cells = {CoverageCell(v2.CAT, day, "CFFEX.IF") for day in days}
    state._admit_raw({v2.CAT: cat_cells}, tmp_path / "all-cat", context=state.context_for(days))
    captured[v2.BAR] = []
    for day in days:
        cutoff = datetime.fromisoformat(shanghai(day.isoformat(), "18:05"))
        state._admit_raw(
            {v2.BAR: {CoverageCell(v2.BAR, day, "CFFEX.IF")}},
            tmp_path / "all-bars" / day.isoformat(),
            cache_dir=tmp_path / "late-bar-cache",
            context=state.context_for(days, cutoff=cutoff),
        )
    roles = {cap: v2._merge_receipt_roles(items) for cap, items in captured.items()}
    _, ref = v2._write_bundle(tmp_path / "confirmed-bundle.json", roles)
    doc = yaml.safe_load(path.read_text())
    doc["dal"].pop("cache_dir", None)
    doc["dal"]["manifest"] = ref
    if research:
        doc["dal"]["research_inputs"] = {
            "source": "synthetic",
            "reason": "daily availability",
            "scope": "futures",
            "manifest_sha256": ref["sha256"],
        }
    doc["strategies"][0]["params"].pop("primary_instrument", None)
    doc["strategies"][0]["params"].pop("products", None)
    doc["universe"] = {
        "symbols": [{"symbol": "CFFEX.IF%1"}],
        "filters": {"futures": {"min_volume": 0}},
    }
    for cap in ("future-bar-minute", "example-bars"):
        doc["dal"]["sources"].pop(cap, None)
    for day in DAYS:
        doc["session_close"][day] = shanghai(day, "15:00")
        doc["settlement_cutoffs"][day] = shanghai(day, "18:00")
        doc["decision_cutoffs"][day] = shanghai(day, "18:05")
    doc["decision_cutoffs"]["2024-12-31"] = shanghai("2024-12-31", "18:05")
    monkeypatch.setattr(
        SettledStrategy, "decide_after_settlement", lambda self, *a: [("CFFEX.IF", 0.6)]
    )
    monkeypatch.setattr(SettledStrategy, "build_targets", WeightStub.build_targets)
    path.write_text(yaml.safe_dump(doc))

    def replay():
        run_batch(
            load_config(path, start=DAYS[0], end=DAYS[-1]),
            base_dir=tmp_path / "account-work",
            output=tmp_path / "account-out",
            date_source="cli",
        )

    if not research and publication_hour > 15:
        with pytest.raises(BatchError, match="(?i)(unavailable at close|late)"):
            replay()
        assert not (tmp_path / "account-out" / "manifest.json").exists()
        return
    replay()
    tables = read_results(tmp_path / "account-out").instances["strategy-1"].tables
    fills = tables["fills"].to_pylist()
    assert len(fills) == 1 and fills[0]["trading_date"].isoformat() == DAYS[1]
    assert fills[0]["filled_at"].startswith(DAYS[1] + "T09:30")
    assert tables["orders"].to_pylist()[0]["submitted_at"].startswith(DAYS[0] + "T18:05")
    if research:
        assert tables["ledger"].to_pylist()[0]["timestamp"].startswith(DAYS[0] + "T18:00")
    assert tables["daily"].num_rows == 2 and tables["ledger"].num_rows > 0


def test_typed_opening_provider_prepare_and_fill(tmp_path, monkeypatch):
    from datetime import UTC, date, datetime, time

    import weight_stub
    from joseph_dal.row_provider import RESERVED_ROW_KEYS, RowFetchResult, RowProviderSpec
    from joseph_dal.schemas import default_registry

    path, iso = _exercise_batch_daily_settled_fixed_and_callback(tmp_path, monkeypatch)
    assert iso["fills"].num_rows == 1
    capability = "futures_open"
    schema = default_registry().for_capability(capability)
    fields = tuple(key for key in schema.fields if key not in RESERVED_ROW_KEYS)

    def fetch(cells):
        rows = []
        for cell in cells:
            stamp = datetime.combine(cell.day, time(1, 30), UTC)
            rows.append(
                {
                    "day": cell.day,
                    "symbol": cell.symbol,
                    "subject": cell.symbol,
                    "timestamp": stamp,
                    "known_at": stamp,
                    "session_open": stamp,
                    "tradable": True,
                    "capacity": 100.0,
                    "price": 3000.0,
                    "field_known_at": dict.fromkeys((*fields, "symbol"), stamp),
                }
            )
        return RowFetchResult(rows)

    def key(row):
        return CoverageCell(capability, date.fromisoformat(str(row["day"])), row["symbol"])

    monkeypatch.setitem(
        weight_stub.DAL_PROVIDERS,
        "typed_open",
        RowProviderSpec(
            provider_id="typed_open",
            capability_id=capability,
            fields=fields,
            pit_fields=tuple(field for field in fields if field in schema.pit_fields),
            cell_key=key,
            fetch=fetch,
        ),
    )
    doc = yaml.safe_load(path.read_text())
    doc["dal"]["sources"][capability] = ["typed_open"]
    path.write_text(yaml.safe_dump(doc))
    config = load_config(path, start=DAYS[0], end=DAYS[-1])
    report = run_batch(
        config,
        base_dir=tmp_path / "typed-prepare",
        output=None,
        date_source="cli",
        prepare_only=True,
    )
    assert report["status"] == "prepared", report.get("error")
    output = tmp_path / "typed-out"
    run_batch(config, base_dir=tmp_path / "typed-run", output=output, date_source="cli")
    instances = read_results(output).instances
    assert sum(instance.tables["fills"].num_rows for instance in instances.values()) == 1
