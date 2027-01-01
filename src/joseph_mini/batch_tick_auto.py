"""Expand an admitted automatic Tick intent after the checked group reconciles."""

from datetime import datetime
from math import isfinite
from typing import Any

from joseph_api.execution import PhysicalOrder

from joseph_mini.batch_tick_admission import OmsAutoConfig
from joseph_mini.oms.automatic_offsets import plan_automatic_offsets
from joseph_mini.tick_strategy import _AUTO_CHILD_ORDER_SEPARATOR, TickOrderIntent
from joseph_mini.trading.intraday_driver import IntradayReplayPort


def _lots(value: Any) -> int:
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError("automatic offset requires nonnegative integral lots")
    if value > 2**53 or int(value) != value:
        raise ValueError("automatic offset requires exactly representable integral lots")
    return int(value)


def plan_tick_auto(
    intent: TickOrderIntent, port: IntradayReplayPort, at: datetime, config: OmsAutoConfig
) -> dict[str, Any]:
    """Ask the bound owner to plan using only its just-reconciled account facts."""
    if intent.offset != "AUTO" or intent.as_of != at:
        raise ValueError("automatic intent has an invalid dispatch clock")
    snapshot = port.auto_snapshot(at)
    day = port.auto_trading_day(at)
    if snapshot.account.cutoff != at or not snapshot.active_orders_available:
        raise ValueError("automatic offset requires complete current account and order facts")
    buckets = {
        name: 0 for name in ("long_today", "long_yesterday", "short_today", "short_yesterday")
    }
    seen: set[str] = set()
    for leg in snapshot.account.legs:
        if leg.symbol != intent.symbol:
            continue
        if leg.direction not in ("LONG", "SHORT") or leg.direction in seen:
            raise ValueError("automatic offset has invalid position buckets")
        seen.add(leg.direction)
        prefix = "long_" if leg.direction == "LONG" else "short_"
        buckets[prefix + "today"] = _lots(leg.today_quantity)
        buckets[prefix + "yesterday"] = _lots(leg.yesterday_quantity)
    pending = []
    for order in snapshot.active_orders:
        if type(order) is not tuple or len(order) != 8:
            raise ValueError("invalid active order facts")
        _, symbol, side, offset, _, remaining, _, _ = order
        if symbol == intent.symbol:
            pending.append({"side": side, "offset": offset, "remaining": _lots(remaining)})
    opened = {"BUY": 0, "SELL": 0}
    for fill in snapshot.fills:
        if fill.trading_date != day:
            raise ValueError("automatic offset fill is outside the active trading day")
        if fill.symbol == intent.symbol and fill.offset == "OPEN":
            if fill.side not in opened:
                raise ValueError("automatic offset fill has an invalid side")
            opened[fill.side] += _lots(fill.quantity)
    request = {
        "mode": config.mode,
        "side": intent.side,
        "quantity": _lots(intent.quantity),
        "lots": buckets,
        "pending": pending,
        "open_filled_today": opened,
        "limits": config.limits.model_dump(),
    }
    plan = port.plan_automatic_offsets(request, at=at)
    if type(plan) is not dict or set(plan) != {"legs", "refused_quantity", "reason"}:
        raise ValueError("invalid automatic offset planner output")
    legs, refused, reason = plan["legs"], plan["refused_quantity"], plan["reason"]
    if type(legs) is not list or type(refused) is not int or refused < 0:
        raise ValueError("invalid automatic offset planner quantities")
    if (refused == 0 and reason is not None) or (
        refused > 0 and (type(reason) is not str or not reason.strip())
    ):
        raise ValueError("invalid automatic offset refusal reason")
    total, opened_leg = refused, False
    for leg in legs:
        if type(leg) is not dict or set(leg) != {"offset", "quantity", "kind"}:
            raise ValueError("invalid automatic offset leg")
        offset, quantity, kind = leg["offset"], leg["quantity"], leg["kind"]
        if type(quantity) is not int or quantity <= 0 or quantity > 2**53:
            raise ValueError("invalid automatic offset leg quantity")
        if kind == "close":
            if opened_leg or offset not in ("CLOSE_TODAY", "CLOSE_YESTERDAY"):
                raise ValueError("invalid automatic close leg")
            if config.mode == "no_close_today" and offset == "CLOSE_TODAY":
                raise ValueError("automatic close-today is disabled")
        elif kind in ("hedge_open", "new_open"):
            if offset != "OPEN" or (kind == "hedge_open" and config.mode != "no_close_today"):
                raise ValueError("invalid automatic opening leg")
            opened_leg = True
        else:
            raise ValueError("invalid automatic leg kind")
        total += quantity
    if total != request["quantity"]:
        raise ValueError("automatic offset plan does not conserve quantity")
    # Refuse dispatch when the bound owner and the independent host planner disagree.
    if plan != plan_automatic_offsets(request):
        raise ValueError("automatic offset owner and host plans disagree")
    return plan


def physical_child(intent: TickOrderIntent, leg: dict[str, Any], index: int) -> PhysicalOrder:
    """Create a physical child; its reversible ID records the parent and leg."""
    return PhysicalOrder.model_validate(
        {
            "order_id": f"{intent.order_id}{_AUTO_CHILD_ORDER_SEPARATOR}{index}",
            "symbol": intent.symbol,
            "side": intent.side,
            "offset": leg["offset"],
            "type": intent.type,
            "quantity": leg["quantity"],
            "price": intent.price,
            "as_of": intent.as_of,
            "deadline": intent.deadline,
        }
    )


def fallback_close_today_quantity(
    intent: TickOrderIntent,
    port: IntradayReplayPort,
    at: datetime,
    rejected_hedge: int,
    config: OmsAutoConfig,
) -> int:
    """Re-read only unreserved today lots for the original failed hedge reduction."""
    if type(rejected_hedge) is not int or rejected_hedge <= 0:
        raise ValueError("invalid rejected automatic hedge quantity")
    snapshot = port.auto_snapshot(at)
    if snapshot.account.cutoff != at or not snapshot.active_orders_available:
        raise ValueError("automatic fallback requires current active order facts")
    direction = "SHORT" if intent.side == "BUY" else "LONG"
    legs = [
        leg
        for leg in snapshot.account.legs
        if leg.symbol == intent.symbol and leg.direction == direction
    ]
    if len(legs) > 1:
        raise ValueError("duplicate fallback position bucket")
    held = _lots(legs[0].today_quantity) if legs else 0
    reserved = sum(
        _lots(row[5])
        for row in snapshot.active_orders
        if row[1] == intent.symbol and row[2] == intent.side and row[3] == "CLOSE_TODAY"
    )
    if reserved > held:
        raise ValueError("fallback pending closes exceed today's position")
    long_qty = sum(
        _lots(leg.today_quantity) + _lots(leg.yesterday_quantity)
        for leg in snapshot.account.legs
        if leg.symbol == intent.symbol and leg.direction == "LONG"
    )
    short_qty = sum(
        _lots(leg.today_quantity) + _lots(leg.yesterday_quantity)
        for leg in snapshot.account.legs
        if leg.symbol == intent.symbol and leg.direction == "SHORT"
    )
    pending_same_side = sum(
        _lots(row[5])
        for row in snapshot.active_orders
        if row[1] == intent.symbol and row[2] == intent.side
    )
    net = long_qty - short_qty
    net_room = (
        config.limits.net - net - pending_same_side
        if intent.side == "BUY"
        else config.limits.net + net - pending_same_side
    )
    return min(rejected_hedge, held - reserved, max(0, net_room))


def explicit_limit_reason(
    order: PhysicalOrder, port: IntradayReplayPort, at: datetime, config: OmsAutoConfig
) -> str | None:
    """Check an unchanged physical order against the opt-in worst-case limits."""
    snapshot = port.auto_snapshot(at)
    day = port.auto_trading_day(at)
    if snapshot.account.cutoff != at or not snapshot.active_orders_available:
        raise ValueError("physical limit check requires current account and order facts")
    legs = [leg for leg in snapshot.account.legs if leg.symbol == order.symbol]
    if any(leg.direction not in ("LONG", "SHORT") for leg in legs):
        raise ValueError("invalid physical limit position direction")
    if len({leg.direction for leg in legs}) != len(legs):
        raise ValueError("duplicate physical limit position direction")
    long_qty = sum(
        _lots(leg.today_quantity) + _lots(leg.yesterday_quantity)
        for leg in legs
        if leg.direction == "LONG"
    )
    short_qty = sum(
        _lots(leg.today_quantity) + _lots(leg.yesterday_quantity)
        for leg in legs
        if leg.direction == "SHORT"
    )
    pending = [row for row in snapshot.active_orders if row[1] == order.symbol]
    same_side = sum(_lots(row[5]) for row in pending if row[2] == order.side)
    quantity = _lots(order.quantity)
    net = long_qty - short_qty
    room = (
        config.limits.net - net - same_side
        if order.side == "BUY"
        else config.limits.net + net - same_side
    )
    if quantity > max(0, room):
        return "automatic physical limit: net"
    if order.offset == "OPEN":
        pending_buy = sum(_lots(row[5]) for row in pending if row[2] == "BUY" and row[3] == "OPEN")
        pending_sell = sum(
            _lots(row[5]) for row in pending if row[2] == "SELL" and row[3] == "OPEN"
        )
        if (
            long_qty + pending_buy > config.limits.long
            or short_qty + pending_sell > config.limits.short
        ):
            return "automatic physical limit: existing direction"
        pending_opposite = sum(_lots(row[5]) for row in pending if row[2] != order.side)
        opposite_extreme = (
            -net + pending_opposite if order.side == "BUY" else net + pending_opposite
        )
        if opposite_extreme > config.limits.net:
            return "automatic physical limit: existing net"
        direction = (
            config.limits.long - long_qty - pending_buy
            if order.side == "BUY"
            else config.limits.short - short_qty - pending_sell
        )
        if quantity > max(0, direction):
            return "automatic physical limit: direction"
        gross = config.limits.gross - long_qty - short_qty - pending_buy - pending_sell
        if quantity > max(0, gross):
            return "automatic physical limit: gross"
        opened = 0
        for fill in snapshot.fills:
            if fill.trading_date != day:
                raise ValueError("physical limit fill is outside the active trading day")
            if fill.symbol == order.symbol and fill.side == order.side and fill.offset == "OPEN":
                opened += _lots(fill.quantity)
        daily_limit = (
            config.limits.daily_buy_open if order.side == "BUY" else config.limits.daily_sell_open
        )
        reserved = pending_buy if order.side == "BUY" else pending_sell
        if quantity > max(0, daily_limit - opened - reserved):
            return "automatic physical limit: daily"
    return None
