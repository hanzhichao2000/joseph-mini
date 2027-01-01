"""Selector prepare-only completes daily input admission without strategy or order hooks."""

import json
import sys
from datetime import date, datetime, timedelta
from itertools import count
from pathlib import Path
from types import ModuleType

import yaml
from joseph_dal import CoverageCell, current_contract_binding
from joseph_dal.row_provider import RowFetchResult, RowProviderSpec
from joseph_dal.schemas import default_registry
from test_batch_weights import default_sources, env_builder, rows, shanghai
from weight_stub import WeightStub

from joseph_mini import batch
from joseph_mini.batch import run_batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import load_config

DAY1 = "2025-01-02"
DAY2 = "2025-01-03"
PRODUCT = "CFFEX.IF"
BAR = "future-bar"
CAT = "future-contract-catalog"
TERMS = "execution-terms"
_BUNDLE_SEQ = count(1)


def install_v2_bundle(
    monkeypatch,
    *,
    syms=("CFFEX.IF2502", "CFFEX.IF2503"),
    bar_edit=None,
    terms_edit=None,
    empty_terms=False,
):
    seq = next(_BUNDLE_SEQ)
    bar_pid, cat_pid, terms_pid = f"g2v2-bar-{seq}", f"g2v2-cat-{seq}", f"g2v2-terms-{seq}"
    registry = default_registry()
    terms_fields = registry.for_capability(TERMS).fields

    def product_of(symbol):
        exchange, suffix = symbol.split(".", 1)
        variety = "".join(ch for ch in suffix if not ch.isdigit())
        return f"{exchange}.{variety}"

    def stamped(row, day, symbol, subject, stamp):
        row.update(
            day=day.isoformat(),
            symbol=symbol,
            subject=subject,
            known_at=stamp,
            timestamp=stamp,
        )
        row["field_known_at"] = {key: stamp for key in (*row, "symbol") if key != "field_known_at"}
        return row

    def spec(pid, cap, key, fetch):
        s = registry.for_capability(cap)
        return RowProviderSpec(
            provider_id=pid,
            capability_id=cap,
            fields=tuple(
                f for f in s.fields if f not in s.conditional_fields or f == "amount_basis"
            ),
            pit_fields=tuple(f for f in s.pit_fields if f in s.fields),
            cell_key=key,
            fetch=fetch,
        )

    def bar_fetch(cells):
        out = []
        for cell in sorted(cells, key=lambda c: (c.day, str(c.symbol))):
            stamp = datetime.fromisoformat(shanghai(cell.day.isoformat(), "15:00"))
            for sym in syms:
                prow = product_of(sym)
                variety = prow.split(".", 1)[1]
                if cell.symbol not in (sym, prow, variety):
                    continue
                row = {
                    "product": prow,
                    "open": 3000.0,
                    "high": 3001.0,
                    "low": 2999.0,
                    "close": 3000.0,
                    "settle": 3000.0,
                    "volume": 100.0,
                    "open_interest": 2000.0 if sym == syms[0] else 1000.0,
                    "amount": 90000000.0,
                    "amount_basis": "vendor_reported",
                }
                if bar_edit is not None:
                    bar_edit(cell.day.isoformat(), sym, row)
                out.append(stamped(row, cell.day, sym, cell.symbol, stamp))
        return out

    def cat_fetch(cells):
        out, evidence = [], {}
        for cell in sorted(cells, key=lambda c: (c.day, str(c.symbol))):
            stamp = datetime.fromisoformat(shanghai(cell.day.isoformat(), "09:00"))
            for sym in syms:
                prow = product_of(sym)
                if cell.symbol not in (prow, prow.split(".", 1)[1]):
                    continue
                row = {
                    "product": prow,
                    "listing_date": date(2024, 6, 1),
                    "maturity_date": date(2025, 2, 21) if sym == syms[0] else date(2025, 3, 21),
                    "multiplier": 300.0,
                    "tick_size": 0.2,
                }
                out.append(stamped(row, cell.day, sym, cell.symbol, stamp))
            evidence[cell] = stamp
        return RowFetchResult(out, completeness=evidence)

    def terms_fetch(cells):
        if empty_terms:
            return []
        out = []
        for cell in sorted(cells, key=lambda c: (c.day, str(c.symbol))):
            stamp = datetime.fromisoformat(
                shanghai((cell.day - timedelta(days=1)).isoformat(), "09:00")
            )
            binding = current_contract_binding()
            requested = binding.for_cell(cell) if binding else None
            for sym in syms:
                if requested is not None and sym not in requested:
                    continue
                row = dict.fromkeys(terms_fields, 0.0)
                row.update(
                    effective_from=cell.day,
                    effective_to=cell.day,
                    rate=0.0001,
                    fixed_per_lot=0.0,
                    close_rate=0.0001,
                    close_today_rate=0.0001,
                    close_fixed_per_lot=0.0,
                    close_today_fixed_per_lot=0.0,
                    margin_rate_long=0.1,
                    margin_rate_short=0.1,
                    hedge_margin_rate_long=0.1,
                    hedge_margin_rate_short=0.1,
                )
                if terms_edit is not None:
                    terms_edit(cell.day.isoformat(), sym, row)
                out.append(stamped(row, cell.day, sym, cell.symbol, stamp))
        return out

    specs = [
        spec(
            bar_pid,
            BAR,
            lambda r: CoverageCell(BAR, date.fromisoformat(str(r["day"])), r["subject"]),
            bar_fetch,
        ),
        spec(
            cat_pid,
            CAT,
            lambda r: CoverageCell(CAT, date.fromisoformat(str(r["day"])), r["product"]),
            cat_fetch,
        ),
        spec(
            terms_pid,
            TERMS,
            lambda r: CoverageCell(TERMS, date.fromisoformat(str(r["day"])), r.get("subject")),
            terms_fetch,
        ),
    ]
    plugin_name = f"g2v2_futures_bundle_{seq}"
    module = ModuleType(plugin_name)
    module.DAL_PROVIDERS = {s.provider_id: s for s in specs}
    monkeypatch.setitem(sys.modules, plugin_name, module)
    sources = default_sources()
    sources.update({BAR: [bar_pid], CAT: [cat_pid], TERMS: [terms_pid]})
    return plugin_name, sources


def _assert_single_json(text: str) -> dict:
    decoder = json.JSONDecoder()
    value, end = decoder.raw_decode(text.lstrip())
    assert text.lstrip()[end:].strip() == ""
    assert isinstance(value, dict)
    return value


def _selector_deferred_config(tmp_path: Path, monkeypatch) -> tuple[Path, list[str]]:
    hooks: list[str] = []

    class RecordingSelectorStrategy(WeightStub):
        def decide(self, as_of, view):
            hooks.append("decide")
            return super().decide(as_of, view)

        def build_targets(self, as_of, weights, context):
            hooks.append("build_targets")
            return super().build_targets(as_of, weights, context)

        def publish(self, *args, **kwargs):
            hooks.append("publish")
            return []

        def place_order(self, *args, **kwargs):
            hooks.append("place_order")
            raise AssertionError("order placement is forbidden in prepare-only")

        def submit_order(self, *args, **kwargs):
            hooks.append("submit_order")
            raise AssertionError("order submission is forbidden in prepare-only")

        def on_order(self, *args, **kwargs):
            hooks.append("on_order")

    plugin_name = "recording_selector_deferred_plugin"
    module = ModuleType(plugin_name)
    module.STRATEGIES = {"RecordingSelectorStrategy": RecordingSelectorStrategy}
    monkeypatch.setitem(sys.modules, plugin_name, module)

    bundle_plugin, sources = install_v2_bundle(monkeypatch)
    data = rows()
    build = env_builder(tmp_path, monkeypatch)
    path = build(data, sources=sources, universe=None)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["plugins"] = [plugin_name, bundle_plugin, *config["plugins"]]
    config["strategies"][0].update(
        klass="RecordingSelectorStrategy",
        params={"weight": 0.6, "primary_instrument": f"{PRODUCT}%1"},
    )
    config["universe"] = {"plugins": ["futures"], "filters": {}}
    config["start"] = DAY1
    config["end"] = DAY2
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path, hooks


def test_selector_prepare_only_completes_observations_without_hooks(tmp_path, monkeypatch, capsys):
    path, hooks = _selector_deferred_config(tmp_path, monkeypatch)

    published: list[str] = []
    reserved: list[str] = []
    real_write = batch.write_results
    real_reserve = batch.reserve_output

    def recording_write(*args, **kwargs):
        published.append(str(args[0]))
        return real_write(*args, **kwargs)

    def recording_reserve(*args, **kwargs):
        reserved.append(str(args[0]))
        return real_reserve(*args, **kwargs)

    monkeypatch.setattr(batch, "write_results", recording_write)
    monkeypatch.setattr(batch, "reserve_output", recording_reserve)

    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    report = _assert_single_json(captured.out)

    assert code == 0, captured.err
    assert report["status"] == "prepared"
    assert report["window"] == {"start": DAY1, "end": DAY2}
    assert report["deferred"] == []

    stages = {stage["name"]: stage["status"] for stage in report["stages"]}
    assert stages["observation-admission"] == "completed"
    assert all(
        status == "completed" for name, status in stages.items() if name != "observation-admission"
    )
    assert "contract-observation" not in report["capabilities"]
    assert report["capabilities"]["future-bar"]["status"] == "completed"
    assert report["capabilities"]["future-bar"]["cells"] > 0
    assert report["capabilities"]["future-contract-catalog"]["cells"] >= 2
    assert report["capabilities"]["future-bar-minute"]["cells"] == 2

    assert hooks == []
    assert published == [] and reserved == []
    assert not (tmp_path / "out").exists()

    out = tmp_path / "out"
    run_batch(load_config(path), base_dir=tmp_path, output=out)
    assert "decide" in hooks and "build_targets" in hooks
    assert published == [str(out)]
