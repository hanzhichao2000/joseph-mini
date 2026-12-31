import pytest
from pydantic import ValidationError

from joseph_mini.batch_config import AccountConfig


def test_account_funding_policy_defaults_and_explicit_values():
    assert AccountConfig(id="demo", initial_capital=100000).funding_policy is None
    assert (
        AccountConfig(
            id="demo", initial_capital=100000, lot_size=1, funding_policy="sell_then_buy"
        ).funding_policy
        == "sell_then_buy"
    )


@pytest.mark.parametrize("value", ["cash_only", "sell-and-buy", "sell_then_buy_open", None, True])
def test_account_funding_policy_rejects_aliases(value):
    with pytest.raises(ValidationError):
        AccountConfig(id="demo", initial_capital=100000, funding_policy=value)


@pytest.mark.parametrize(
    "session,supports",
    [
        (object(), False),
        (
            type(
                "NoSupport",
                (),
                {
                    "supports_linked_open": lambda self: False,
                    "submit_linked_open": lambda self, *a, **k: None,
                },
            )(),
            False,
        ),
        (
            type(
                "FutureSupport",
                (),
                {
                    "supports_linked_open": lambda self: True,
                    "submit_linked_open": lambda self, *a, **k: None,
                },
            )(),
            True,
        ),
    ],
)
def test_linked_open_requires_gateway_and_order_owner(monkeypatch, session, supports):
    from types import SimpleNamespace

    import joseph_mini.batch_replay as replay
    from joseph_mini.batch_providers import BatchError

    config = SimpleNamespace(
        gateway="fixture", order_owner=None, trading_gateway=SimpleNamespace(params={})
    )
    account = AccountConfig(
        id="demo", initial_capital=100000, lot_size=1, funding_policy="sell_then_buy"
    )
    monkeypatch.setattr(
        replay, "gateway_execution_params", lambda config, bar_class: {"fill_timing": "next_open"}
    )
    monkeypatch.setattr(replay.joseph_trading_gw, "open_session", lambda *a, **k: session)

    def forbidden(**kwargs):
        raise AssertionError("replay engine must not be constructed")

    monkeypatch.setattr(replay, "TradingDayEngine", forbidden)
    with pytest.raises(
        BatchError, match="order-owner integration" if supports else "gateway support"
    ):
        replay.create_replay_engine(
            initial_capital=100000,
            cost_inputs=object(),
            config=config,
            account=account,
            session_admission=False,
            execution_bar_class="daily",
            funded_security=True,
        )


def test_historical_opening_purchase_cannot_spend_sale_proceeds():
    from datetime import date, datetime
    from types import SimpleNamespace

    from cost_stub import Costs
    from test_experimental_hard_risk import _recording_session_with_estimates
    from test_margin_release_points import A, engine_bar

    from joseph_mini.experimental.hard_risk import ExperimentalMiniReferenceOrderOwner
    from joseph_mini.trading.models import Order

    at = datetime(2025, 1, 3, 9, 30)
    owner = ExperimentalMiniReferenceOrderOwner(
        session=_recording_session_with_estimates(Costs(multiplier=1))
    )
    owner._day = SimpleNamespace(
        funded=True,
        next_open=True,
        trading_date=at.date(),
        ledger=SimpleNamespace(balance=lambda: 1000.0),
        multipliers={A: 1.0},
        fill_rates={A: 0.0},
        integer_lots=True,
        leverage_limit=None,
        margin_basis="gross",
        cost_inputs=Costs(multiplier=1),
        cost=lambda symbol, at: Costs(multiplier=1).cost(symbol, at.date(), at),
        actions=[],
    )
    for index in range(2):
        order = Order(
            order_id=str(index),
            timestamp=at,
            symbol=A,
            side="BUY",
            offset="OPEN",
            order_type="MARKET",
            quantity=4,
        )
        owner._known_orders[order.order_id] = order
        owner._cash_holds[order.order_id] = 40.0
        owner._held_orders[order.order_id] = (
            order,
            engine_bar(2, "15:00", A, 10),
            (date(2025, 1, 2), index),
        )
    owner._cash_batches[at] = 80.0
    owner._cash_batch_spent[at] = 0.0
    owner._cash_order_batches = {"0": at, "1": at}
    assert (
        owner.review_purchase(order_id="0", at=at, price=12.5, quantity=4, fee=0)
        == "insufficient cash at execution"
    )
    assert (
        owner.review_purchase(order_id="1", at=at, price=12.5, quantity=4, fee=0)
        == "insufficient cash at execution"
    )
    # The first order may use the ten unallocated units, but not both buys.
    owner._cash_batches[at] = 90.0
    assert owner.review_purchase(order_id="0", at=at, price=12.5, quantity=4, fee=0) is None
    owner._cash_batch_spent[at] = 50.0
    owner._cash_holds.pop("0")
    owner._cash_order_batches.pop("0")
    assert (
        owner.review_purchase(order_id="1", at=at, price=12.5, quantity=4, fee=0)
        == "insufficient cash at execution"
    )
    # An opening order with no snapshot cannot fall back to post-sale cash.
    owner._cash_order_batches.pop("1")
    assert (
        owner.review_purchase(order_id="1", at=at, price=10, quantity=4, fee=0)
        == "insufficient cash at execution"
    )


@pytest.mark.parametrize("policy", [None, "sell_then_buy"])
def test_daily_cash_next_open_default_and_explicit_do_not_fallback(monkeypatch, policy):
    from types import SimpleNamespace

    import joseph_mini.batch_replay as replay
    from joseph_mini.batch_providers import BatchError

    kwargs = {} if policy is None else {"funding_policy": policy}
    account = AccountConfig(id="demo", initial_capital=100000, **kwargs)
    config = SimpleNamespace(
        gateway="fixture", order_owner=None, trading_gateway=SimpleNamespace(params={})
    )
    monkeypatch.setattr(replay, "gateway_execution_params", lambda *a: {"fill_timing": "next_open"})
    monkeypatch.setattr(replay.joseph_trading_gw, "open_session", lambda *a, **k: object())
    with pytest.raises(BatchError, match="gateway support"):
        replay.create_replay_engine(
            initial_capital=100000,
            cost_inputs=object(),
            config=config,
            account=account,
            session_admission=False,
            execution_bar_class="daily",
            funded_security=True,
        )
    with pytest.raises(BatchError, match="verified daily"):
        replay.create_replay_engine(
            initial_capital=100000,
            cost_inputs=object(),
            config=config,
            account=account,
            session_admission=False,
            execution_bar_class=None,
            funded_security=True,
        )


def test_same_close_and_explicit_historical_do_not_require_linked_capability(monkeypatch):
    from types import SimpleNamespace

    import joseph_mini.batch_replay as replay

    config = SimpleNamespace(
        gateway="fixture", order_owner=None, trading_gateway=SimpleNamespace(params={})
    )
    monkeypatch.setattr(replay.joseph_trading_gw, "open_session", lambda *a, **k: object())
    monkeypatch.setattr(replay, "TradingDayEngine", lambda **kw: kw)
    for timing, policy in (("same_close", None), ("next_open", "sell_and_buy")):
        account = AccountConfig(
            id="demo",
            initial_capital=100000,
            resize_cash_buys=False,
            **({"funding_policy": policy} if policy else {}),
        )
        monkeypatch.setattr(
            replay,
            "gateway_execution_params",
            lambda *a, selected=timing: {"fill_timing": selected},
        )
        engine, _, _ = replay.create_replay_engine(
            initial_capital=100000,
            cost_inputs=object(),
            config=config,
            account=account,
            session_admission=False,
            execution_bar_class="daily",
            funded_security=True,
        )
        assert engine["gateway"] is not None


@pytest.mark.parametrize("policy", [None, "sell_then_buy", "sell_and_buy"])
@pytest.mark.parametrize("gross", [0.97, 1.0])
@pytest.mark.parametrize("last_price", [10.0, 15.0])
def test_open_rotation(tmp_path, monkeypatch, policy, gross, last_price):
    import sys

    import yaml
    from test_composed_decision import ROLES_MODULE, document, strategy
    from test_daily_securities import MS_SYMS, _build_controlled_manifest

    from joseph_mini.batch_cli import main
    from joseph_mini.batch_results import read_results

    path, _, _ = _build_controlled_manifest(
        tmp_path, monkeypatch, open_offset=-0.05, last_price=last_price
    )
    config = yaml.safe_load(path.read_text())
    module = (
        ROLES_MODULE
        + """
class Rotate(TestSelectAll):
    def publish(self, signal, *, universe, strategy_id, granularity=None, as_of=None):
        selected = universe[0 if as_of.day < 8 else 1]
        return super().publish(signal, universe=[selected], strategy_id=strategy_id, as_of=as_of)
STRATEGIES["Rotate"] = Rotate
"""
    )
    (tmp_path / "rotation_roles.py").write_text(module)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delattr(sys.modules["controlled_sec_manifest_plugin"], "FACTORS")
    config["plugins"].append("rotation_roles")
    doc = document()
    config.update({key: doc[key] for key in ("decision_path", "mode", "timezone")})
    config["accounts"][0]["lot_size"] = 1
    if policy is not None:
        config["accounts"][0]["funding_policy"] = policy
    if policy == "sell_and_buy":
        config["accounts"][0]["resize_cash_buys"] = False
    config.update(
        portfolios=[{"id": "p", "klass": "Equal", "params": {"gross": gross}}],
        strategies=[strategy(klass="Rotate", params={}, signals=[], instruments=list(MS_SYMS))],
        factors=[],
        signal_generators=[],
        trading_sessions={
            "timezone": "America/New_York",
            "windows": [{"start": "09:30", "end": "16:00"}],
        },
    )
    config["trading_gateway"]["params"] = {
        "fill_timing": "next_open",
        "bar_class": "daily",
        "commission_bp": 10,
        "round_fees": False,
    }
    path.write_text(yaml.safe_dump(config))
    out = tmp_path / "out"
    rc = main(["batch", "--path-config", str(path), "--dir-output", str(out)])
    linked = policy != "sell_and_buy"
    assert rc == 0
    result = read_results(out)
    identity = result.run["strategies"][0]["identity"]
    assert identity["funding_policy"] == (policy or "sell_then_buy")
    assert identity["same_open_net_sale_reuse_assumed"] is linked
    tables = result.instances["decision"].tables
    first, sale, buy = tables["orders"].to_pylist()
    assert sale["filled_quantity"] == first["filled_quantity"] > 0
    assert sale["submitted_at"] == buy["submitted_at"] < sale["filled_at"]
    if linked:
        assert sale["filled_at"] == buy["filled_at"]
        expected = (6539, 6535) if last_price == 15 else (9549, 9819)
        assert buy["filled_quantity"] == expected[0 if gross == 0.97 else 1]
        if last_price == 15 or gross == 1.0:
            assert buy["filled_quantity"] < buy["quantity"] and buy["status"] == "CANCELLED"
    elif last_price == 15:
        assert buy["filled_quantity"] == 0 and buy["reason"] == "insufficient cash at execution"
    else:
        assert buy["filled_quantity"] == (338 if gross == 0.97 else 49)
    for fill in tables["fills"].to_pylist():
        assert fill["fee"] == pytest.approx(fill["fill_price"] * fill["fill_quantity"] * 0.001)
    assert min(row["balance_after"] for row in tables["ledger"].to_pylist()) >= 0


@pytest.mark.parametrize("timing", ["next_open", "next_close"])
@pytest.mark.parametrize("blocked_sale", [False, True])
def test_open_rotation_one_sale_funds_three_buys_once(
    tmp_path, monkeypatch, caplog, timing, blocked_sale
):
    """A real batch may split one sale across purchases without spending it repeatedly."""
    import sys

    import test_daily_securities as fixtures
    import yaml
    from test_composed_decision import ROLES_MODULE, document, strategy

    from joseph_mini.batch_cli import main
    from joseph_mini.batch_results import read_results

    symbols = ("NYSE_ARCA.A", "NYSE_ARCA.B", "NYSE_ARCA.C", "NYSE_ARCA.D")
    # Extend the existing pinned DAL fixture with two additional securities.
    monkeypatch.setattr(fixtures, "MS_SYMS", symbols)
    path, _, _ = fixtures._build_controlled_manifest(
        tmp_path,
        monkeypatch,
        open_offset=-0.05,
        last_price=15.0,
        extra_symbols=symbols[2:],
    )
    config = yaml.safe_load(path.read_text())
    if blocked_sale:
        # Simulate an exchange refusing the sale while retaining the real linked-order path.
        from joseph_trading_gw_bar import BarGateway

        original_match = BarGateway._match

        def refuse_sale(self, command, bar):
            if (
                command.symbol == symbols[0]
                and str(command.side) == "SELL"
                and str(bar.trading_date) == "2025-01-09"
            ):
                yield self._cancel(command, self._match_clock(bar), "sale unavailable")
            else:
                yield from original_match(self, command, bar)

        monkeypatch.setattr(BarGateway, "_match", refuse_sale)
    module = (
        ROLES_MODULE
        + """
class RotateMany(TestSelectAll):
    def publish(self, signal, *, universe, strategy_id, granularity=None, as_of=None):
        selected = universe[:1] if as_of.day < 8 else universe[1:]
        return super().publish(signal, universe=selected, strategy_id=strategy_id, as_of=as_of)
STRATEGIES["RotateMany"] = RotateMany
"""
    )
    (tmp_path / "rotation_many_roles.py").write_text(module)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delattr(sys.modules["controlled_sec_manifest_plugin"], "FACTORS")
    config["plugins"].append("rotation_many_roles")
    doc = document()
    config.update({key: doc[key] for key in ("decision_path", "mode", "timezone")})
    config["accounts"][0].update(lot_size=100, funding_policy="sell_then_buy")
    config.update(
        portfolios=[{"id": "p", "klass": "Equal", "params": {"gross": 1.0}}],
        strategies=[strategy(klass="RotateMany", params={}, signals=[], instruments=list(symbols))],
        factors=[],
        signal_generators=[],
        trading_sessions={
            "timezone": "America/New_York",
            "windows": [{"start": "09:30", "end": "16:00"}],
        },
    )
    config["trading_gateway"]["params"] = {
        "fill_timing": timing,
        "bar_class": "daily",
        "commission_bp": 10,
        "round_fees": False,
    }
    if timing == "next_close":
        config["trading_gateway"]["params"]["participation"] = 1.0
    path.write_text(yaml.safe_dump(config))
    out = tmp_path / "out-many"
    assert main(["batch", "--path-config", str(path), "--dir-output", str(out)]) == 0
    result = read_results(out)
    tables = result.instances["decision"].tables
    orders = tables["orders"].to_pylist()
    fills = tables["fills"].to_pylist()
    rotation = [r for r in orders if str(r["submitted_at"]).startswith("2025-01-08")]
    sells = [r for r in rotation if r["side"] == "SELL"]
    buys = [r for r in rotation if r["side"] == "BUY"]
    assert len(sells) == 1 and len(buys) == 3
    assert (sells[0]["filled_quantity"] == 0) if blocked_sale else (sells[0]["filled_quantity"] > 0)
    assert all(r["filled_quantity"] % 100 == 0 for r in buys)
    if blocked_sale:
        assert all(r["filled_quantity"] == 0 for r in buys)
        assert all(r["reason"] == "dependency unfilled" for r in buys)
    else:
        assert any(r["filled_quantity"] > 0 for r in buys)
    assert any(r["filled_quantity"] < r["quantity"] for r in buys)
    assert all(
        f["fee"] == pytest.approx(f["fill_price"] * f["fill_quantity"] * 0.001) for f in fills
    )
    assert min(row["balance_after"] for row in tables["ledger"].to_pylist()) >= -1e-8
    # The ledger, rather than each order's individual limit, proves combined affordability.
    sale_fill = next((f for f in fills if f["order_id"] == sells[0]["order_id"]), None)
    buy_fills = [f for f in fills if f["order_id"] in {b["order_id"] for b in buys}]
    sale_net = (
        (sale_fill["fill_price"] * sale_fill["fill_quantity"] - sale_fill["fee"])
        if sale_fill
        else 0.0
    )
    ledger = tables["ledger"].to_pylist()
    if sale_fill:
        sale_index = next(
            i
            for i, r in enumerate(ledger)
            if r["source_id"] == sale_fill["fill_id"] and r["entry_type"] == "TRADE_VALUE"
        )
        assert sale_index > 0
        cash_before = ledger[sale_index - 1]["balance_after"]
    else:
        # No sale proceeds exist; only the cash at the prior close can fund these orders.
        cash_before = next(
            r["cash"] for r in tables["daily"].to_pylist() if str(r["trading_date"]) == "2025-01-08"
        )
    assert (
        sum(f["fill_price"] * f["fill_quantity"] + f["fee"] for f in buy_fills)
        <= cash_before + sale_net + 1e-8
    )
    assert any(b.get("reason") or b["status"] == "CANCELLED" for b in buys)
    assert any(
        r.levelname in ("WARNING", "ERROR")
        and any(
            word in r.getMessage().lower()
            for word in ("cash", "resiz", "reduc", "cancel", "budget")
        )
        for r in caplog.records
    ), "cash-constrained resize or cancellation must be visible in logs"


@pytest.mark.parametrize("resize", [None, False, True])
def test_next_close_cash_resize_default_and_explicit_override(tmp_path, monkeypatch, resize):
    import sys

    import yaml
    from test_composed_decision import ROLES_MODULE, document, strategy
    from test_daily_securities import MS_SYMS, _build_controlled_manifest

    from joseph_mini.batch_cli import main
    from joseph_mini.batch_results import read_results

    path, _, _ = _build_controlled_manifest(tmp_path, monkeypatch, last_price=15.0)
    config = yaml.safe_load(path.read_text())
    (tmp_path / "close_rotation_roles.py").write_text(
        ROLES_MODULE
        + """
class RotateClose(TestSelectAll):
    def publish(self, signal, *, universe, strategy_id, granularity=None, as_of=None):
        selected = universe[0 if as_of.day < 8 else 1]
        return super().publish(signal, universe=[selected], strategy_id=strategy_id, as_of=as_of)
STRATEGIES["RotateClose"] = RotateClose
"""
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delattr(sys.modules["controlled_sec_manifest_plugin"], "FACTORS")
    config["plugins"].append("close_rotation_roles")
    doc = document()
    config.update({key: doc[key] for key in ("decision_path", "mode", "timezone")})
    config["accounts"][0]["lot_size"] = 100
    if resize is not None:
        config["accounts"][0]["resize_cash_buys"] = resize
    config.update(
        portfolios=[{"id": "p", "klass": "Equal", "params": {"gross": 0.97}}],
        strategies=[
            strategy(klass="RotateClose", params={}, signals=[], instruments=list(MS_SYMS))
        ],
        factors=[],
        signal_generators=[],
        trading_sessions={
            "timezone": "America/New_York",
            "windows": [{"start": "09:30", "end": "16:00"}],
        },
    )
    config["trading_gateway"]["params"] = {
        "fill_timing": "next_close",
        "bar_class": "daily",
        "participation": 1.0,
        "commission_bp": 10,
        "round_fees": False,
    }
    path.write_text(yaml.safe_dump(config))
    out = tmp_path / "out-close"
    assert main(["batch", "--path-config", str(path), "--dir-output", str(out)]) == 0
    result = read_results(out)
    assert result.run["strategies"][0]["identity"]["funding_policy"] == "sell_and_buy"
    tables = result.instances["decision"].tables
    orders = tables["orders"].to_pylist()
    buy = next(o for o in orders if o["symbol"] == MS_SYMS[1] and o["side"] == "BUY")
    if resize is not False:
        assert 0 < buy["filled_quantity"] < buy["quantity"]
        assert buy["filled_quantity"] % 100 == 0
    else:
        assert buy["filled_quantity"] == 0
    assert min(row["balance_after"] for row in tables["ledger"].to_pylist()) >= -1e-8
    for fill in tables["fills"].to_pylist():
        assert fill["fee"] == pytest.approx(fill["fill_price"] * fill["fill_quantity"] * 0.001)
