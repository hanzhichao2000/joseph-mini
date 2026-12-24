"""Prepare-only and execution reject missing weight margin fields at the same admission."""

import hashlib
import json
import shutil
import sys
from dataclasses import replace
from datetime import date
from types import ModuleType

import pytest
import yaml
from joseph_dal import Window, discover_batch_providers, publish_revision
from joseph_dal.coverage import CoverageCell
from joseph_dal.row_provider import RowProviderSpec
from joseph_dal.schemas import default_registry
from test_batch_weights import CAPABILITIES, MARGIN_FIELDS, env_builder, rows, run
from test_margin_direction import _data
from test_window_batch import _window_config

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import load_config

START, END = "2025-01-02", "2025-01-03"
PRIMARY = "CFFEX.IF2502"
GAP_TOKENS = ("capability=future-bar", f"symbol={PRIMARY}", f"day={START}")
MODES = pytest.mark.parametrize("prepare_only", [True, False], ids=["prepare_only", "execute"])


def _prepare(tmp_path, path):
    return run_batch(
        load_config(path, start=START, end=END),
        base_dir=tmp_path / "prepare-work",
        date_source="cli",
        prepare_only=True,
    )


def _admit(tmp_path, path, *, prepare_only):
    """Run one mode; a prepare-only report means the gap was not raised."""
    if not prepare_only:
        return run(tmp_path, path)
    report = _prepare(tmp_path, path)
    raise AssertionError(
        f"prepare-only reported {report['status']!r} instead of raising: {report.get('error')!r}"
    )


def _assert_succeeds(tmp_path, path, *, prepare_only, table):
    if prepare_only:
        assert _prepare(tmp_path, path)["status"] == "prepared"
    else:
        assert run(tmp_path, path).instances["strategy-1"].tables[table].num_rows > 0


def _assert_gap(exc, field):
    text = str(exc)
    for token in (*GAP_TOKENS, f"field={field}"):
        assert token in text, f"diagnostic lacks {token!r}: {text!r}"


def _set_margin_class(path, margin_class):
    config = yaml.safe_load(path.read_text())
    config["accounts"][0]["margin_class"] = margin_class
    path.write_text(yaml.safe_dump(config))


@MODES
def test_missing_speculative_short_rate_fails_both_modes(tmp_path, monkeypatch, prepare_only):
    data = _data()
    for row in data["future-bar"]:
        del row["margin_rate_short"]
    path = env_builder(tmp_path, monkeypatch)(data)
    with pytest.raises(BatchError) as caught:
        _admit(tmp_path, path, prepare_only=prepare_only)
    _assert_gap(caught.value, "margin_rate_short")
    assert not (tmp_path / "out" / "manifest.json").exists()


@MODES
def test_missing_hedging_long_rate_fails_both_modes_without_speculative_fallback(
    tmp_path, monkeypatch, prepare_only
):
    data = _data()
    for row in data["future-bar"]:
        del row["hedge_margin_rate_long"]
    path = env_builder(tmp_path, monkeypatch)(data)
    _set_margin_class(path, "hedging")
    with pytest.raises(BatchError) as caught:
        _admit(tmp_path, path, prepare_only=prepare_only)
    _assert_gap(caught.value, "hedge_margin_rate_long")
    assert "field=margin_rate_long" not in str(caught.value)
    assert not (tmp_path / "out" / "manifest.json").exists()


@MODES
def test_nan_short_rate_fails_both_modes(tmp_path, monkeypatch, prepare_only):
    data = _data()
    for row in data["future-bar"]:
        row["margin_rate_short"] = float("nan")
    path = env_builder(tmp_path, monkeypatch)(data)
    with pytest.raises(BatchError) as caught:
        _admit(tmp_path, path, prepare_only=prepare_only)
    _assert_gap(caught.value, "margin_rate_short")
    assert not (tmp_path / "out" / "manifest.json").exists()


@MODES
def test_short_rate_named_missing_fails_both_modes_despite_present_value(
    tmp_path, monkeypatch, prepare_only
):
    data = _data()
    for row in data["future-bar"]:
        row["missing"] = ["margin_rate_short"]
        assert row["margin_rate_short"] == 0.3
    path = env_builder(tmp_path, monkeypatch)(data)
    with pytest.raises(BatchError) as caught:
        _admit(tmp_path, path, prepare_only=prepare_only)
    _assert_gap(caught.value, "margin_rate_short")
    assert not (tmp_path / "out" / "manifest.json").exists()


@MODES
def test_complete_margin_fields_succeed_in_both_modes(tmp_path, monkeypatch, prepare_only):
    path = env_builder(tmp_path, monkeypatch)(_data())
    _assert_succeeds(tmp_path, path, prepare_only=prepare_only, table="positions")


def _direct_quantity_plugin(monkeypatch):
    """Direct quantities reading future-bar settlement rows while keeping their own margin."""
    from batch_fixture import FixtureStrategy

    class ContractDayFixtureStrategy(FixtureStrategy):
        def demands(self, start, end):
            return [
                *(CoverageCell("future-bar", day, "IF") for day in (start, end)),
                *(CoverageCell("future-bar-minute", day, "IF", 5) for day in (start, end)),
            ]

        def prepare(self, start, end, events):
            settles = {(row["day"], row["symbol"]): row for row in events["future-bar"]}
            minutes = [row for row in events["future-bar-minute"] if row["symbol"] == PRIMARY]
            plans = FixtureStrategy.prepare(self, start, end, {"example-bars": minutes})
            for day, build in plans.items():
                settle = settles[(day.isoformat(), PRIMARY)]
                plan = replace(
                    build(()),
                    settlement_price={PRIMARY: settle["settle"]},
                    multiplier={PRIMARY: settle["multiplier"]},
                )
                plans[day] = lambda positions, plan=plan: plan
            return plans

    name = "margin_fields_direct_stub"
    module = ModuleType(name)
    module.STRATEGIES = {"ContractDayFixtureStrategy": ContractDayFixtureStrategy}
    monkeypatch.setitem(sys.modules, name, module)
    return name


@MODES
def test_direct_quantity_consumer_without_margin_fields_succeeds_in_both_modes(
    tmp_path, monkeypatch, prepare_only
):
    data = rows()
    for row in data["future-bar"]:
        for name in ("margin_rate", *MARGIN_FIELDS):
            del row[name]
    plugin = _direct_quantity_plugin(monkeypatch)
    path = env_builder(tmp_path, monkeypatch)(data)
    config = yaml.safe_load(path.read_text())
    config["plugins"] = [plugin, "batch_fixture"]
    config["portfolios"] = [{"id": "equal", "klass": "EqualNotional"}]
    config["strategies"][0].update(klass="ContractDayFixtureStrategy", params={"quantity": 1})
    path.write_text(yaml.safe_dump(config))
    _assert_succeeds(tmp_path, path, prepare_only=prepare_only, table="fills")


def _window_authority_config(tmp_path, monkeypatch, build):
    """Seed a published cache, swap its future-bar rows for ones lacking the short rate."""
    config_path = build(_data())
    run(tmp_path, config_path, "baseline")
    cache = tmp_path / "baseline-work" / "cache"
    import batch_fixture

    namespace = cache / ("provider-" + hashlib.sha256(b"fixture").hexdigest())
    for receipt in list(namespace.rglob("receipt.json")):
        if json.loads(receipt.read_text())["capability_id"] == "future-bar":
            shutil.rmtree(receipt.parent)
    gap = _data()["future-bar"]
    for row in gap:
        del row["margin_rate_short"]
    days = [date.fromisoformat(row["day"]) for row in gap]
    publish_revision(
        batch_fixture._Rows(gap),
        "future-bar",
        Window(start=min(days), end=max(days)),
        namespace / "future-bar-gap",
        receipt_name="receipt.json",
    )
    return _window_config(tmp_path, monkeypatch, config_path, cache)[0]


@MODES
def test_window_authority_short_rate_gap_fails_both_modes(tmp_path, monkeypatch, prepare_only):
    config_path = _window_authority_config(
        tmp_path, monkeypatch, env_builder(tmp_path, monkeypatch)
    )
    with pytest.raises(BatchError) as caught:
        _admit(tmp_path, config_path, prepare_only=prepare_only)
    _assert_gap(caught.value, "margin_rate_short")
    assert not (tmp_path / "out" / "manifest.json").exists()


ROW_FIELDS = (
    "product",
    "volume",
    "open_interest",
    "multiplier",
    "margin_rate_long",
    "hedge_margin_rate_long",
    "hedge_margin_rate_short",
    "settle",
    "maturity_date",
)


def _partitioned_config(tmp_path, monkeypatch, *, short_rate):
    """Serve future-bar from a registered row provider whose partitioned decoder may omit the rate."""
    data = _data()
    if not short_rate:
        for row in data["future-bar"]:
            del row["margin_rate_short"]

    def cell(row):
        return CoverageCell("future-bar", date.fromisoformat(row["day"]), row["product"])

    def fetch(cells):
        return [row for row in data["future-bar"] if cell(row) in cells]

    fields = (*ROW_FIELDS, "margin_rate_short") if short_rate else ROW_FIELDS
    spec = RowProviderSpec(
        provider_id="rowbars",
        capability_id="future-bar",
        fields=fields,
        pit_fields=(),
        cell_key=cell,
        fetch=fetch,
    )
    plugin = "margin_fields_rowbars"
    module = ModuleType(plugin)
    module.DAL_PROVIDERS = {"rowbars": spec}
    monkeypatch.setitem(sys.modules, plugin, module)
    provider = discover_batch_providers([module], schemas=default_registry())["rowbars"].provider
    assert callable(getattr(provider, "iter_events_scoped", None))
    sources = {capability: ["fixture"] for capability in CAPABILITIES}
    sources["future-bar"] = ["rowbars"]
    path = env_builder(tmp_path, monkeypatch)(data, sources=sources)
    config = yaml.safe_load(path.read_text())
    config["plugins"] = [plugin, *config["plugins"]]
    path.write_text(yaml.safe_dump(config))
    return path


@MODES
def test_partitioned_decoder_short_rate_gap_fails_both_modes(tmp_path, monkeypatch, prepare_only):
    path = _partitioned_config(tmp_path, monkeypatch, short_rate=False)
    with pytest.raises(BatchError) as caught:
        _admit(tmp_path, path, prepare_only=prepare_only)
    _assert_gap(caught.value, "margin_rate_short")
    assert not (tmp_path / "out" / "manifest.json").exists()


@MODES
def test_partitioned_decoder_complete_fields_succeed_in_both_modes(
    tmp_path, monkeypatch, prepare_only
):
    path = _partitioned_config(tmp_path, monkeypatch, short_rate=True)
    _assert_succeeds(tmp_path, path, prepare_only=prepare_only, table="positions")
