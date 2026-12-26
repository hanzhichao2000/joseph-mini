from datetime import date, datetime

import pytest
import yaml
from test_batch_weights import env_builder, rows, run

from joseph_mini.batch import BatchError
from joseph_mini.trading.models import Fill
from joseph_mini.trading.position import MarginRates, PositionManager

RATES = {
    "margin_rate_long": 0.1,
    "margin_rate_short": 0.3,
    "hedge_margin_rate_long": 0.2,
    "hedge_margin_rate_short": 0.4,
}


def _data():
    data = rows()
    for row in data["execution-terms"]:
        row.update(RATES)
    return data


def _positions(tmp_path, monkeypatch, *, weight, margin_class=None, data=None, output="out"):
    path = env_builder(tmp_path, monkeypatch)(data or _data(), weight=weight)
    if margin_class is not None:
        config = yaml.safe_load(path.read_text())
        config["accounts"][0]["margin_class"] = margin_class
        path.write_text(yaml.safe_dump(config))
    result = run(tmp_path, path, output=output)
    return result.instances["strategy-1"].tables["positions"].to_pylist()


@pytest.mark.parametrize(
    ("weight", "direction", "margin_class", "rate"),
    [
        (0.6, "LONG", None, 0.1),
        (-0.6, "SHORT", None, 0.3),
        (0.6, "LONG", "hedging", 0.2),
        (-0.6, "SHORT", "hedging", 0.4),
    ],
)
def test_position_margin_uses_leg_direction_and_account_class(
    tmp_path, monkeypatch, weight, direction, margin_class, rate
):
    positions = _positions(tmp_path, monkeypatch, weight=weight, margin_class=margin_class)
    assert positions
    for row in positions:
        assert row["direction"] == direction
        # Revalued at settlement: settlement price x lots x multiplier x leg rate.
        assert row["margin"] == pytest.approx(row["avg_price"] * row["quantity"] * 300.0 * rate)


def test_missing_short_rate_has_no_fallback(tmp_path, monkeypatch):
    data = _data()
    for row in data["execution-terms"]:
        row["margin_rate_short"] = None
        row["missing"] = ["margin_rate_short"]
    with pytest.raises(BatchError, match="margin_rate_short") as caught:
        _positions(tmp_path, monkeypatch, weight=0.6, data=data)
    assert "CFFEX.IF2502" in str(caught.value)


def test_hedging_account_does_not_fall_back_to_speculative_pair(tmp_path, monkeypatch):
    data = _data()
    for row in data["execution-terms"]:
        row["hedge_margin_rate_long"] = None
        row["missing"] = ["hedge_margin_rate_long"]
    with pytest.raises(BatchError, match="hedge_margin_rate_long"):
        _positions(tmp_path, monkeypatch, weight=0.6, margin_class="hedging", data=data)


def _fill(side, offset, order_id):
    return Fill(
        fill_id=order_id,
        order_id=order_id,
        symbol="CFFEX.IF2502",
        side=side,
        offset=offset,
        fill_price=3000.0,
        fill_quantity=2.0,
        fee=0.0,
        timestamp=datetime(2025, 1, 2, 9, 35),
        trading_date=date(2025, 1, 2),
        reference_bar_open=None,
    )


def test_open_and_close_margin_follow_the_leg_rate():
    manager = PositionManager()
    rates = MarginRates(long=0.1, short=0.3)
    manager.update(_fill("BUY", "OPEN", "a"), 300.0, 0.0, rates)
    manager.update(_fill("SELL", "OPEN", "b"), 300.0, 0.0, rates)
    legs = {p.direction: p for p in manager.get_all_positions()}
    assert legs["LONG"].margin == pytest.approx(3000 * 2 * 300 * 0.1)
    assert legs["SHORT"].margin == pytest.approx(3000 * 2 * 300 * 0.3)
    close = _fill("BUY", "CLOSE", "c").model_copy(update={"fill_quantity": 1.0})
    manager.update(close, 300.0, 0.0, rates)
    legs = {p.direction: p for p in manager.get_all_positions()}
    assert legs["SHORT"].margin == pytest.approx(3000 * 1 * 300 * 0.3)
    assert legs["LONG"].margin == pytest.approx(3000 * 2 * 300 * 0.1)
