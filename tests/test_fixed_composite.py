from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest
from joseph_alpha._composite_strategy import CompositeWeightStrategy
from joseph_dal import CoverageCell
from joseph_dal.row_provider import RowFetchResult
from joseph_dal.row_registration import register_row_provider
from joseph_dal.schemas import default_registry
from joseph_dal.universe_filter import Receipt, Resolved
from test_batch_weights import rows, shanghai

from joseph_mini.batch import BatchError
from joseph_mini.batch_admission import AdmissionState
from joseph_mini.batch_config import DalConfig
from joseph_mini.batch_universe import fixed_catalog_products
from joseph_mini.futures_inputs import FuturesInputs
from joseph_mini.futures_plan import FuturesDayPlanner
from joseph_mini.portfolio import EpisodeSizing
from joseph_mini.weight_types import WeightDecision, WeightStrategyError

CAT = "future-contract-catalog"
DAY = date(2025, 1, 2)
PREV = date(2024, 12, 31)
CUTOFF = datetime.fromisoformat(shanghai(DAY.isoformat(), "09:35"))


def _catalogs(
    tmp_path,
    *,
    product="CFFEX.IF",
    symbols=("CFFEX.IF2502", "CFFEX.IF2503"),
    mutate=None,
    mode="window",
    complete_at=CUTOFF,
):
    from test_batch_futures_v2 import sample_row, sample_spec, stamped

    def key(row):
        return CoverageCell(CAT, date.fromisoformat(str(row["day"])), row["product"])

    def fetch(cells):
        out = []
        clocks = {}
        for cell in cells:
            if cell.symbol == product and cell.day in (PREV, DAY):
                for symbol in symbols:
                    row, stamp = sample_row(CAT, cell.day, symbol)
                    if symbol.endswith("2503"):
                        row["maturity_date"] = date(2025, 3, 21)
                    row["product"] = product
                    out.append(stamped(row, cell.day, symbol, product, stamp))
            clocks[cell] = complete_at
        if mutate is not None:
            out = mutate(out)
        return RowFetchResult([dict(r) for r in out], completeness=clocks)

    spec = sample_spec("fixed-cat-prov", CAT, key, fetch)
    providers = {spec.provider_id: register_row_provider(spec, registry=default_registry())}

    def state_for(dal, cache_dir):
        return AdmissionState(
            config=SimpleNamespace(dal=dal),
            providers=providers,
            base_dir=tmp_path,
            cache_dir=cache_dir,
            manifests={},
        )

    cell = CoverageCell(CAT, PREV, product)
    cache = tmp_path / f"cache-{mode}"
    if mode == "window":
        state = state_for(DalConfig.model_validate({"sources": {CAT: [spec.provider_id]}}), cache)
        _provider, admitted = state.admit_cached(CAT, {cell}, work_dir=tmp_path / "work-window")
        return [(cell, admitted)]

    seed_state = state_for(DalConfig.model_validate({"sources": {CAT: [spec.provider_id]}}), cache)
    _provider, seed_admitted = seed_state.admit_cached(CAT, {cell}, work_dir=tmp_path / "seed-work")
    roots = []
    for scoped in seed_admitted.revisions:
        root = getattr(scoped.revision, "root", None) or getattr(scoped.revision, "path", None)
        if root is not None:
            roots.append(str(root))
    if not roots:
        import json

        for receipt in cache.rglob("receipt.json"):
            if json.loads(receipt.read_text())["capability_id"] == CAT:
                roots.append(str(receipt.parent))
                break
    pinned_state = state_for(
        DalConfig.model_validate({"sources": {CAT: [spec.provider_id]}, "revisions": {CAT: roots}}),
        None,
    )
    _provider, admitted = pinned_state.admit_cached(
        CAT,
        {cell},
        work_dir=tmp_path / "work-pinned",
        allow_manifest_subset=True,
    )
    return [(cell, admitted)]


def _canonical_rows():
    data = rows()
    for capability in ("future-bar", "future-bar-minute", "example-bars"):
        for row in data[capability]:
            if "product" in row:
                row["product"] = "CFFEX.IF"
            if row.get("subject") == "IF":
                row["subject"] = "CFFEX.IF"
            if capability == "example-bars" and row.get("symbol") == "IF":
                row["symbol"] = "CFFEX.IF"
    return data


class _SelectorPlugin:
    def __init__(self, mappings):
        self.mappings = mappings

    def resolve(self, day, previous, inputs, selector, instance, config):
        return Resolved(
            self.mappings[selector],
            Receipt(
                "futures",
                "rule",
                selector,
                instance,
                (),
                ("verified",),
                day,
                previous,
                inputs["cutoff"],
                "1",
            ),
        )


def _replay(*, products=("CFFEX.IF",), data=None):
    replay = FuturesDayPlanner(
        FuturesInputs(products, "Asia/Shanghai", "s1", instance="s1"),
        EpisodeSizing(3000000),
        CompositeWeightStrategy(),
    )
    replay.allocation.share(1)
    bars = replay.inputs.load(data if data is not None else _canonical_rows(), [DAY])
    replay.inputs.retain_bar_window(DAY, 0, [DAY], bars)
    return replay


def _signals(*pairs):
    return tuple(
        {"signal": f"s{i}", "as_of": CUTOFF, "selector": selector, "weight": weight}
        for i, (selector, weight) in enumerate(pairs)
    )


def _execute(plan):
    from cost_stub import Costs
    from gateway_stub import gateway_engine

    engine = gateway_engine(
        initial_capital=3_000_000,
        multiplier=300,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.0001, multiplier=300),
    )
    result = engine.replay_target_day(
        trading_date=DAY,
        opportunities=plan.opportunities,
        settlement_price=plan.settlement_price,
        settlement_timestamp=plan.settlement_timestamp,
        margin_rates=plan.margin_rates,
    )
    return engine, result


@pytest.mark.parametrize(("contract", "expected_count"), [("CFFEX.IF2502", 1), ("CFFEX.IF2503", 2)])
def test_fixed_and_dynamic_bind_to_admitted_catalog(tmp_path, contract, expected_count):
    catalogs = _catalogs(tmp_path)
    replay = _replay()
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF%1", _SelectorPlugin({"CFFEX.IF%1": "CFFEX.IF2502"}), {}, {}
    )
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, contract, None, {"fixed_catalogs": catalogs}, {}
    )
    plan = replay.plan(
        DAY,
        [WeightDecision(CUTOFF, (), _signals(("CFFEX.IF%1", 0.3), (contract, 0.2)))],
        (),
    )
    assert plan.opportunities
    entries = [r for r in replay.universe if r["day"] == DAY.isoformat()]
    assert len(entries) == expected_count
    assert contract in {r["contract"] for r in entries}
    receipts = [
        receipt
        for entry in entries
        for receipt in entry["receipts"]
        if receipt["selector"] == contract
    ]
    assert receipts and all(receipt["input_identities"] for receipt in receipts)


@pytest.mark.parametrize("case", ["missing", "expired", "late", "conflict"])
def test_fixed_requires_current_unambiguous_catalog_evidence(tmp_path, case):
    def mutate(rows_in):
        if case == "missing":
            rows_in[:] = [
                r for r in rows_in if r["day"] != PREV.isoformat() or r["symbol"] != "CFFEX.IF2503"
            ]
        elif case == "expired":
            for r in rows_in:
                if r["symbol"] == "CFFEX.IF2503":
                    r["maturity_date"] = date(2025, 1, 1)
        elif case == "late":
            for r in rows_in:
                if r["symbol"] == "CFFEX.IF2503" and r["day"] == PREV.isoformat():
                    r["field_known_at"] = {
                        **r["field_known_at"],
                        "maturity_date": datetime(2025, 1, 2, 2, 0, tzinfo=UTC),
                    }
        else:
            dupes = [
                dict(r, maturity_date=date(2025, 4, 21))
                for r in rows_in
                if r["symbol"] == "CFFEX.IF2503" and r["day"] == PREV.isoformat()
            ]
            rows_in.extend(dupes)
        return rows_in

    replay = _replay()
    with pytest.raises((BatchError, WeightStrategyError)):
        catalogs = _catalogs(tmp_path, mutate=mutate)
        replay.inputs.prepare_snapshot(
            DAY, PREV, CUTOFF, "CFFEX.IF2503", None, {"fixed_catalogs": catalogs}, {}
        )
    assert not replay.inputs._selector_snapshots


def test_fixed_primary_uses_catalog_from_explicit_additional_selector(tmp_path):
    catalogs = _catalogs(tmp_path)
    replay = _replay()
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF2503", None, {"fixed_catalogs": catalogs}, {}
    )
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF%1", _SelectorPlugin({"CFFEX.IF%1": "CFFEX.IF2502"}), {}, {}
    )
    replay.plan(
        DAY,
        [WeightDecision(CUTOFF, (), _signals(("CFFEX.IF2503", 0.3), ("CFFEX.IF%1", 0.2)))],
        (),
    )
    assert {row["contract"] for row in replay.universe} == {"CFFEX.IF2502", "CFFEX.IF2503"}


def test_fixed_and_resolved_contract_products_must_agree(tmp_path):
    catalogs = _catalogs(tmp_path)
    data = _canonical_rows()
    for row in data["future-bar"]:
        if row["symbol"] == "CFFEX.IF2503":
            row["product"] = "OTHER"
    replay = _replay(data=data)
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF2503", None, {"fixed_catalogs": catalogs}, {}
    )
    with pytest.raises(WeightStrategyError, match="product"):
        replay.plan(
            DAY,
            [WeightDecision(CUTOFF, (), _signals(("CFFEX.IF2503", 0.3)))],
            (),
        )


def test_fixed_requires_scoped_verified_catalog():
    from joseph_mini.futures_inputs import _fixed_catalog_receipt

    with pytest.raises(WeightStrategyError, match="catalog"):
        _fixed_catalog_receipt(
            "CFFEX.IF2502",
            date(2025, 1, 2),
            date(2024, 12, 31),
            datetime(2025, 1, 2, tzinfo=UTC),
            "instance",
            [],
        )


def _fixed_strategy(*fixed, products=("CFFEX.IF",), catalog_products=()):
    extra = {} if catalog_products is None else {"catalog_products": catalog_products}
    return SimpleNamespace(
        primary_instrument=fixed[0],
        additional_instruments=tuple(fixed[1:]),
        products=products,
        decide_composite=lambda *args, **kwargs: [],
        **extra,
    )


def test_fixed_catalogs_keep_dynamic_scope_and_admit_only_missing_products(tmp_path):
    from joseph_mini.batch_weight_replay import BatchDayPlanner

    shared, other = (CoverageCell(CAT, PREV, product) for product in ("CFFEX.IF", "CFFEX.IC"))
    strategy = _fixed_strategy(
        "CFFEX.IF%1", "CFFEX.IC2503", catalog_products=(shared.symbol, other.symbol)
    )
    plugin = SimpleNamespace(
        selectors=("%1",), expand=lambda *_: SimpleNamespace(items=frozenset({shared}))
    )
    state = SimpleNamespace(
        context_for=lambda calendar, **kw: kw["cutoff"],
        admit_cached=lambda cap, cells, **kw: ("fixture", (next(iter(cells)), kw["context"])),
        read_provenance=lambda cap, provider, result: {"cell": result[0]},
    )
    planner = SimpleNamespace(
        strategy=strategy,
        universe_plugins={"fixture": plugin},
        admission_cache=state,
        config=SimpleNamespace(filters=None),
        calendar=(PREV, DAY),
        work_dir=tmp_path,
        cache=None,
        manifests={},
        provenance=[],
    )
    result = BatchDayPlanner._fixed_catalogs(planner, DAY, PREV, CUTOFF)
    assert result == [(cell, (cell, CUTOFF)) for cell in (shared, other)]
    assert [entry["cell"] for entry in planner.provenance] == [shared, other]
    assert all(entry["observation_cutoff"] == CUTOFF.isoformat() for entry in planner.provenance)


@pytest.mark.parametrize("mode", ["window", "pinned"])
def test_fixed_leg_uses_verified_catalog_in_fixed_input_modes(tmp_path, mode):
    catalogs = _catalogs(tmp_path, mode=mode)
    strategy = _fixed_strategy(
        "CFFEX.IF2503", products=("CFFEX.IF",), catalog_products=("CFFEX.IF",)
    )
    assert fixed_catalog_products(strategy) == ("CFFEX.IF",)
    replay = _replay()
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF%1", _SelectorPlugin({"CFFEX.IF%1": "CFFEX.IF2502"}), {}, {}
    )
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF2503", None, {"fixed_catalogs": catalogs}, {}
    )
    replay.plan(
        DAY,
        [WeightDecision(CUTOFF, (), _signals(("CFFEX.IF%1", 0.3), ("CFFEX.IF2503", 0.2)))],
        (),
    )
    assert {item["contract"] for item in replay.universe} == {
        "CFFEX.IF2502",
        "CFFEX.IF2503",
    }
    fixed_receipts = [
        r for entry in replay.universe for r in entry["receipts"] if r["selector"] == "CFFEX.IF2503"
    ]
    assert fixed_receipts and all(r["input_identities"] for r in fixed_receipts)


def test_two_fixed_legs_with_explicit_catalog_scope_share_budget(tmp_path):
    strategy = _fixed_strategy(
        "CFFEX.IF2502",
        "CFFEX.IF2503",
        products=("CFFEX.IF",),
        catalog_products=("CFFEX.IF",),
    )
    assert fixed_catalog_products(strategy) == ("CFFEX.IF",)
    catalogs = _catalogs(tmp_path)
    replay = _replay()
    for contract in ("CFFEX.IF2502", "CFFEX.IF2503"):
        replay.inputs.prepare_snapshot(
            DAY, PREV, CUTOFF, contract, None, {"fixed_catalogs": catalogs}, {}
        )
    plan = replay.plan(
        DAY,
        [WeightDecision(CUTOFF, (), _signals(("CFFEX.IF2502", 0.3), ("CFFEX.IF2503", 0.2)))],
        (),
    )
    _engine, result = _execute(plan)
    opened = [f for f in result.fills]
    assert {r.symbol for r in opened} == {"CFFEX.IF2502", "CFFEX.IF2503"}
    assert sum(f.fee for f in result.fills) == pytest.approx(150)
    assert result.capital == pytest.approx(2_999_850)


def test_fixed_only_short_scope_without_explicit_catalog_fails():
    strategy = SimpleNamespace(
        primary_instrument="CFFEX.IF2502",
        additional_instruments=("CFFEX.IF2503",),
        products=None,
        catalog_products=None,
        decide_composite=lambda *args, **kwargs: [],
    )
    with pytest.raises(BatchError, match="catalog_products"):
        fixed_catalog_products(strategy)

    replay = _replay()
    replay.inputs.prepare_snapshot(DAY, PREV, CUTOFF, "CFFEX.IF2503", None, {}, {})
    with pytest.raises(WeightStrategyError, match="authority receipt"):
        replay.plan(
            DAY,
            [WeightDecision(CUTOFF, (), _signals(("CFFEX.IF2503", 0.3)))],
            (),
        )
    assert not replay.allocation.sizings


def test_complete_strategy_products_provide_catalog_scope_without_extra_declaration(tmp_path):
    strategy = SimpleNamespace(
        primary_instrument="CFFEX.IF2502",
        additional_instruments=("CFFEX.IF2503",),
        products=("CFFEX.IF",),
        decide_composite=lambda *args, **kwargs: [],
    )
    assert fixed_catalog_products(strategy) == ("CFFEX.IF",)
    catalogs = _catalogs(tmp_path)
    replay = _replay()
    for contract in ("CFFEX.IF2502", "CFFEX.IF2503"):
        replay.inputs.prepare_snapshot(
            DAY, PREV, CUTOFF, contract, None, {"fixed_catalogs": catalogs}, {}
        )
    replay.plan(
        DAY,
        [WeightDecision(CUTOFF, (), _signals(("CFFEX.IF2502", 0.3), ("CFFEX.IF2503", 0.2)))],
        (),
    )
    assert {row["contract"] for row in replay.universe} == {
        "CFFEX.IF2502",
        "CFFEX.IF2503",
    }


@pytest.mark.parametrize("scopes", [(), ("CFFEX.IF", "CFFEX.IF"), ("",), ["CFFEX.IF"]])
def test_bad_catalog_scopes_are_rejected(tmp_path, scopes):
    strategy = _fixed_strategy("CFFEX.IF2502", "CFFEX.IF2503", catalog_products=scopes)
    with pytest.raises(BatchError, match="catalog_products"):
        fixed_catalog_products(strategy)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("mode", ["window", "pinned"])
def test_pure_fixed_legs_use_verified_fixed_input_catalogs(tmp_path, mode):
    strategy = _fixed_strategy(
        "CFFEX.IF2502",
        "CFFEX.IF2503",
        products=("CFFEX.IF",),
        catalog_products=("CFFEX.IF",),
    )
    assert fixed_catalog_products(strategy) == ("CFFEX.IF",)
    catalogs = _catalogs(tmp_path, mode=mode)
    replay = _replay()
    for contract in ("CFFEX.IF2502", "CFFEX.IF2503"):
        replay.inputs.prepare_snapshot(
            DAY, PREV, CUTOFF, contract, None, {"fixed_catalogs": catalogs}, {}
        )
    replay.plan(
        DAY,
        [WeightDecision(CUTOFF, (), _signals(("CFFEX.IF2502", 0.3), ("CFFEX.IF2503", 0.2)))],
        (),
    )
    assert {item["contract"] for item in replay.universe} == {
        "CFFEX.IF2502",
        "CFFEX.IF2503",
    }


@pytest.mark.parametrize("catalog_other, day_other", [("CFFEX.IF", "OTHER"), ("CFFEX.IH", "IF")])
def test_fixed_catalog_to_execution_product_correspondence_must_be_unambiguous(
    catalog_other, day_other
):
    import json
    from datetime import timedelta

    from joseph_mini.futures_targets import TargetContext
    from joseph_mini.weight_types import DailySnapshot

    day = date(2025, 1, 2)
    previous = date(2024, 12, 31)
    cutoff = datetime(2025, 1, 2, 1, 30, tzinfo=UTC)

    def snapshot(symbol, catalog):
        receipt = Receipt(
            "catalog",
            "fixed",
            symbol,
            "id",
            (("catalog_product", catalog), ("catalog_peers", json.dumps([symbol]))),
            ("verified",),
            day,
            previous,
            cutoff,
            "1",
        )
        return DailySnapshot(day, previous, symbol, cutoff, symbol, receipt=receipt)

    first, second = snapshot("A1", "CFFEX.IF"), snapshot("B1", catalog_other)
    rows = [
        {
            "symbol": name,
            "product": product,
            "timestamp": (cutoff - timedelta(days=1)).isoformat(),
            "known_at": (cutoff - timedelta(days=1)).isoformat(),
        }
        for name, product in [("A1", "IF"), ("B1", day_other)]
    ]
    replay = FuturesInputs(("IF", "OTHER"), "UTC", "id", instance="id")
    replay.bind_selector(first)
    replay.bind_selector(second)
    replay.load({"future-bar": [dict(row, day=previous) for row in rows]}, [previous, day])
    with pytest.raises(WeightStrategyError, match="conflicts"):
        TargetContext(replay, day, cutoff, first).composite_identity("A1", cutoff)


def test_fixed_catalog_research_observation_cutoff_preserves_decision_receipt(tmp_path):
    observation = datetime.fromisoformat(shanghai(PREV.isoformat(), "18:00"))
    late = datetime.fromisoformat(shanghai(PREV.isoformat(), "19:00"))

    def mark_late(rows):
        for row in rows:
            row["timestamp"] = row["known_at"] = late
            row["field_known_at"] = dict.fromkeys(row["field_known_at"], late)
        return rows

    valid_catalogs = _catalogs(tmp_path / "valid", complete_at=observation)
    visible = _replay().inputs.prepare_snapshot(
        DAY,
        PREV,
        CUTOFF,
        "CFFEX.IF2503",
        None,
        {"fixed_catalogs": valid_catalogs, "_observation_cutoff": observation},
        {},
    )
    assert visible.receipt.cutoff == visible.cutoff == CUTOFF
    assert visible.observation_cutoff == observation

    catalogs = _catalogs(tmp_path, mutate=mark_late)
    ordinary = _replay().inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF2503", None, {"fixed_catalogs": catalogs}, {}
    )
    assert ordinary.receipt.cutoff == CUTOFF
    with pytest.raises(WeightStrategyError, match="catalog evidence"):
        _replay().inputs.prepare_snapshot(
            DAY,
            PREV,
            CUTOFF,
            "CFFEX.IF2503",
            None,
            {"fixed_catalogs": catalogs, "_observation_cutoff": observation},
            {},
        )
