"""Pure conservative planning of automatic futures offsets.

This function plans only. The owner remains responsible for every physical
admission, reservation, report and dispatch; an order plan is not permission.
"""

from typing import Any

_MAX = 2**64 - 1
_BUCKETS = ("long_today", "long_yesterday", "short_today", "short_yesterday")
_LIMITS = ("net", "long", "short", "gross", "daily_buy_open", "daily_sell_open")


def _amount(value: Any) -> int:
    if type(value) is not int or not 0 <= value <= _MAX:
        raise ValueError("automatic offset quantities and limits must be nonnegative integers")
    return value


def plan_automatic_offsets(request: dict[str, Any]) -> dict[str, Any]:
    """Plan explicit legs from one account/contract's confirmed state and commitments.

    Every pending order may fill independently. Closing orders reserve their
    bucket, but never fund or free the gross or directional opening limits.
    Net-opening limits also consider same-direction pending and planned closes.
    """
    if type(request) is not dict or set(request) != {
        "mode",
        "side",
        "quantity",
        "lots",
        "pending",
        "open_filled_today",
        "limits",
    }:
        raise ValueError("invalid automatic offset request")
    mode, side = request["mode"], request["side"]
    if mode not in ("normal", "yesterday_first", "no_close_today") or side not in ("BUY", "SELL"):
        raise ValueError("invalid automatic offset mode or side")
    quantity = _amount(request["quantity"])
    if not quantity:
        raise ValueError("automatic offset quantity must be positive")
    lots, pending, filled, limits = (
        request["lots"],
        request["pending"],
        request["open_filled_today"],
        request["limits"],
    )
    if (
        type(lots) is not dict
        or set(lots) != set(_BUCKETS)
        or type(pending) is not list
        or type(filled) is not dict
        or set(filled) != {"BUY", "SELL"}
        or type(limits) is not dict
        or set(limits) != set(_LIMITS)
    ):
        raise ValueError("invalid automatic offset state")
    holdings = {key: _amount(lots[key]) for key in _BUCKETS}
    opened = {key: _amount(filled[key]) for key in ("BUY", "SELL")}
    caps = {key: _amount(limits[key]) for key in _LIMITS}
    reserved = {key: 0 for key in _BUCKETS}
    pending_open = {"BUY": 0, "SELL": 0}
    for order in pending:
        if (
            type(order) is not dict
            or set(order) != {"side", "offset", "remaining"}
            or order["side"] not in ("BUY", "SELL")
            or order["offset"] not in ("OPEN", "CLOSE_TODAY", "CLOSE_YESTERDAY")
        ):
            raise ValueError("invalid automatic offset commitment")
        amount = _amount(order["remaining"])
        if not amount:
            raise ValueError("empty automatic offset commitment")
        direction, offset = order["side"], order["offset"]
        if offset == "OPEN":
            pending_open[direction] += amount
        else:
            bucket = ("short_" if direction == "BUY" else "long_") + (
                "today" if offset == "CLOSE_TODAY" else "yesterday"
            )
            reserved[bucket] += amount
    if any(reserved[key] > holdings[key] for key in _BUCKETS):
        raise ValueError("pending closes exceed confirmed position buckets")
    opposite = "short_" if side == "BUY" else "long_"
    available_today = holdings[opposite + "today"] - reserved[opposite + "today"]
    available_yesterday = holdings[opposite + "yesterday"] - reserved[opposite + "yesterday"]
    long_qty = holdings["long_today"] + holdings["long_yesterday"]
    short_qty = holdings["short_today"] + holdings["short_yesterday"]
    long_close = reserved["long_today"] + reserved["long_yesterday"]
    short_close = reserved["short_today"] + reserved["short_yesterday"]
    # Each close may fill independently, so it is also subject to the worst
    # possible resulting net position, even when it reduces gross exposure.
    close_room = max(
        0,
        caps["net"]
        - (
            long_qty + pending_open["BUY"] - short_qty + short_close
            if side == "BUY"
            else short_qty + pending_open["SELL"] - long_qty + long_close
        ),
    )
    order_of_buckets: tuple[str, ...] = (
        ("today", "yesterday") if mode == "normal" else ("yesterday", "today")
    )
    if mode == "no_close_today":
        order_of_buckets = ("yesterday",)
    remaining, legs, planned_close = quantity, [], 0
    for bucket in order_of_buckets:
        available = available_today if bucket == "today" else available_yesterday
        amount = min(remaining, available, close_room)
        if amount:
            legs.append(
                {
                    "offset": "CLOSE_TODAY" if bucket == "today" else "CLOSE_YESTERDAY",
                    "quantity": amount,
                    "kind": "close",
                }
            )
            remaining -= amount
            planned_close += amount
            close_room -= amount
    max_long = long_qty + pending_open["BUY"]
    max_short = short_qty + pending_open["SELL"]
    min_long = long_qty - long_close - (planned_close if side == "SELL" else 0)
    min_short = short_qty - short_close - (planned_close if side == "BUY" else 0)
    gross_room = caps["gross"] - max_long - max_short
    if side == "BUY":
        direction_room = caps["long"] - max_long
        net_room = caps["net"] - (max_long - min_short)
        opposite_net = max_short - min_long
        daily_room = caps["daily_buy_open"] - opened["BUY"] - pending_open["BUY"]
    else:
        direction_room = caps["short"] - max_short
        net_room = caps["net"] - (max_short - min_long)
        opposite_net = max_long - min_short
        daily_room = caps["daily_sell_open"] - opened["SELL"] - pending_open["SELL"]
    valid = max_long <= caps["long"] and max_short <= caps["short"] and opposite_net <= caps["net"]
    room = max(0, min(gross_room, direction_room, net_room, daily_room)) if valid else 0
    accepted = min(remaining, room)
    hedge = (
        min(accepted, max(0, available_today - pending_open[side]))
        if mode == "no_close_today"
        else 0
    )
    if hedge:
        legs.append({"offset": "OPEN", "quantity": hedge, "kind": "hedge_open"})
    if accepted > hedge:
        legs.append({"offset": "OPEN", "quantity": accepted - hedge, "kind": "new_open"})
    refused = remaining - accepted
    reason = "position_or_daily_open_limit" if refused else None
    return {"legs": legs, "refused_quantity": refused, "reason": reason}
