from datetime import date, datetime
from types import SimpleNamespace

import yaml
from test_order_owner_config import config_path

from joseph_mini.batch_config import load_config
from joseph_mini.oms import BATCH_OWNER_FEATURES, BatchAccountView
from joseph_mini.trading.batch_account import MiniBatchAccountView
from joseph_mini.trading.economics import ProductCommissionConfig
from joseph_mini.trading.ledger import LedgerStore
from joseph_mini.trading.models import Position


def test_batch_account_view_projects_current_host_economics():
    symbol = "CFFEX.IF2502"
    other = "CFFEX.IH2502"
    at = datetime(2025, 1, 2, 10, 0)
    positions = [
        Position(
            symbol=symbol,
            direction="LONG",
            quantity=2,
            td_quantity=2,
            avg_price=100,
            open_trading_date=date(2025, 1, 2),
            margin=24000,
        ),
        Position(
            symbol=other,
            direction="SHORT",
            quantity=1,
            yd_quantity=1,
            avg_price=90,
            open_trading_date=date(2025, 1, 1),
            margin=9000,
        ),
    ]

    class Costs:
        def cost(self, contract, trading_day, stamp):
            assert trading_day == date(2025, 1, 2)
            assert stamp == at
            return ProductCommissionConfig(
                rate=0.001 if contract == symbol else 0.002,
                fixed_per_lot=3 if contract == symbol else 5,
            )

    context = SimpleNamespace(
        trading_date=date(2025, 1, 2),
        ledger=LedgerStore(250000, init_timestamp=at),
        positions=SimpleNamespace(get_all_positions=lambda: positions),
        multipliers={symbol: 300.0, other: 200.0},
        fill_rates={symbol: 0.12, other: 0.15},
        cost_inputs=Costs(),
    )
    view = MiniBatchAccountView(context)
    assert isinstance(view, BatchAccountView)
    snapshot = view.snapshot(at)
    assert snapshot.cash_balance == 250000
    assert [(p.symbol, p.long_quantity, p.short_quantity) for p in snapshot.positions] == [
        (symbol, 2, 0),
        (other, 0, 1),
    ]
    assert snapshot.economics[symbol].multiplier == 300
    assert snapshot.economics[symbol].margin_rate == 0.12
    assert snapshot.economics[symbol].opening_fee_rate == 0.001
    assert snapshot.economics[symbol].opening_fee_fixed_per_lot == 3
    assert snapshot.economics[other].multiplier == 200
    assert snapshot.economics[other].opening_fee_rate == 0.002


def test_external_owner_with_batch_capability_passes_config(monkeypatch, tmp_path):
    class BoundOwner:
        features = ("bar",)
        batch_features = ("direct-quantity",)
        admitted_gateways = ("gw-bar",)

    from joseph_mini import batch_config

    original = batch_config.discover_order_owners
    monkeypatch.setattr(
        batch_config,
        "discover_order_owners",
        lambda: {**original(), "bound": BoundOwner},
    )
    assert "direct-quantity" in BATCH_OWNER_FEATURES
    config = load_config(config_path(tmp_path, "bound"), start="2025-01-02", end="2025-01-03")
    assert config.order_owner == "bound"


def test_weight_batch_rejects_direct_only_external_owner_before_data(monkeypatch, tmp_path):
    from test_batch_weights import env_builder, rows

    from joseph_mini import batch, batch_config
    from joseph_mini.batch import BatchError, run_batch

    class BoundOwner:
        features = ("bar",)
        batch_features = ("direct-quantity",)
        admitted_gateways = ("gw-bar",)

    for module in (batch, batch_config):
        original = module.discover_order_owners
        monkeypatch.setattr(
            module,
            "discover_order_owners",
            lambda original=original: {**original(), "bound": BoundOwner},
        )
    path = env_builder(tmp_path, monkeypatch)(rows())
    data = yaml.safe_load(path.read_text())
    data["order_owner"] = "bound"
    path.write_text(yaml.safe_dump(data))
    config = load_config(path, start="2025-01-02", end="2025-01-03")
    monkeypatch.setattr(
        batch,
        "_admit",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("data admitted")),
    )
    try:
        run_batch(config, base_dir=tmp_path / "work", output=tmp_path / "out")
    except BatchError as exc:
        assert "weight" in str(exc)
        assert "bound" in str(exc)
    else:
        raise AssertionError("weight batch accepted a direct-only owner")
