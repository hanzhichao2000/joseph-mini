"""Prepare-only and execution reject missing weight margin fields at the same admission."""

import pytest
import yaml
from test_batch_weights import env_builder, run
from test_margin_direction import _data

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import load_config

START, END = "2025-01-02", "2025-01-03"
PRIMARY = "CFFEX.IF2502"


MODES = pytest.mark.parametrize("prepare_only", [True, False], ids=["prepare_only", "execute"])


def _prepare(tmp_path, path):
    return run_batch(
        load_config(path, start=START, end=END),
        base_dir=tmp_path / "prepare-work",
        date_source="cli",
        prepare_only=True,
    )


def _admit(tmp_path, path, *, prepare_only):
    if prepare_only:
        report = _prepare(tmp_path, path)
        assert report["status"] != "prepared"
        return report["error"]
    with pytest.raises(BatchError) as caught:
        run(tmp_path, path)
    return str(caught.value)


def _assert_succeeds(tmp_path, path, *, prepare_only, table):
    if prepare_only:
        assert _prepare(tmp_path, path)["status"] == "prepared"
    else:
        assert run(tmp_path, path).instances["strategy-1"].tables[table].num_rows > 0


def _assert_gap(text, field):
    assert field in text, f"diagnostic lacks {field!r}: {text!r}"


def _set_margin_class(path, margin_class):
    config = yaml.safe_load(path.read_text())
    config["accounts"][0]["margin_class"] = margin_class
    path.write_text(yaml.safe_dump(config))


@MODES
def test_missing_speculative_short_rate_fails_both_modes(tmp_path, monkeypatch, prepare_only):
    data = _data()
    for row in data["execution-terms"]:
        row["margin_rate_short"] = None
        row["missing"] = ["margin_rate_short"]
    path = env_builder(tmp_path, monkeypatch)(data)
    text = _admit(tmp_path, path, prepare_only=prepare_only)
    _assert_gap(text, "margin_rate_short")
    assert PRIMARY in text and START in text
    assert not (tmp_path / "out" / "manifest.json").exists()


@MODES
def test_missing_hedging_long_rate_fails_both_modes_without_speculative_fallback(
    tmp_path, monkeypatch, prepare_only
):
    data = _data()
    for row in data["execution-terms"]:
        row["hedge_margin_rate_long"] = None
        row["missing"] = ["hedge_margin_rate_long"]
    path = env_builder(tmp_path, monkeypatch)(data)
    _set_margin_class(path, "hedging")
    text = _admit(tmp_path, path, prepare_only=prepare_only)
    _assert_gap(text, "hedge_margin_rate_long")
    assert "missing margin_rate_long" not in text
    assert not (tmp_path / "out" / "manifest.json").exists()


@MODES
def test_nan_short_rate_fails_both_modes(tmp_path, monkeypatch, prepare_only):
    data = _data()
    for row in data["execution-terms"]:
        row["margin_rate_short"] = float("nan")
    path = env_builder(tmp_path, monkeypatch)(data)
    text = _admit(tmp_path, path, prepare_only=prepare_only)
    assert "execution-terms" in text
    assert not (tmp_path / "out" / "manifest.json").exists()


@MODES
def test_short_rate_named_missing_fails_both_modes_despite_present_value(
    tmp_path, monkeypatch, prepare_only
):
    data = _data()
    for row in data["execution-terms"]:
        row["missing"] = ["margin_rate_short"]
        assert row["margin_rate_short"] == 0.3
    path = env_builder(tmp_path, monkeypatch)(data)
    text = _admit(tmp_path, path, prepare_only=prepare_only)
    assert "execution-terms" in text


@MODES
def test_complete_margin_fields_succeed_in_both_modes(tmp_path, monkeypatch, prepare_only):
    path = env_builder(tmp_path, monkeypatch)(_data())
    _assert_succeeds(tmp_path, path, prepare_only=prepare_only, table="positions")
