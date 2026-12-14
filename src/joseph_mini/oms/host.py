from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any, cast

from .protocols import (
    ALGO_FEATURES,
    BATCH_OWNER_FEATURES,
    OWNER_ENTRY_POINT_GROUP,
    OWNER_FEATURES,
    CheckedSessionPort,
    OrderOwner,
    PlanningPort,
)


class OrderOwnerError(Exception):
    pass


class OrderOwnerRefused(OrderOwnerError):
    pass


OwnerFactory = Callable[..., OrderOwner]


def discover_order_owners() -> dict[str, OwnerFactory]:
    entries = list(entry_points(group=OWNER_ENTRY_POINT_GROUP))
    names = [entry.name for entry in entries]
    if len(names) != len(set(names)):
        raise OrderOwnerError(f"duplicate owner entry points: {sorted(names)}")
    factories = {}
    for entry in entries:
        factory = entry.load()
        if not callable(factory):
            raise OrderOwnerError(f"owner {entry.name!r} is not callable")
        factories[entry.name] = cast(OwnerFactory, factory)
    return factories


def open_order_owner(
    name: str, *, session: CheckedSessionPort, planner: PlanningPort | None = None, **inputs: Any
) -> OrderOwner:
    if not isinstance(session, CheckedSessionPort):
        raise OrderOwnerError("session does not implement CheckedSessionPort")
    if planner is not None and not isinstance(planner, PlanningPort):
        raise OrderOwnerError("planner does not implement PlanningPort")
    factories = discover_order_owners()
    if name not in factories:
        raise OrderOwnerError(f"unknown order owner {name!r}; installed ids: {sorted(factories)}")
    factory = factories[name]
    owner = factory(session=session, planner=planner, **inputs)
    if not isinstance(owner, OrderOwner):
        raise OrderOwnerError(f"owner {name!r} does not implement OrderOwner")
    if type(owner.owner_id) is not str or not owner.owner_id:
        raise OrderOwnerError(f"owner {name!r} has invalid owner_id")
    if (
        type(owner.features) is not tuple
        or any(type(x) is not str or x not in OWNER_FEATURES for x in owner.features)
        or len(set(owner.features)) != len(owner.features)
    ):
        raise OrderOwnerError(f"owner {name!r} has invalid features")
    batch_features = getattr(owner, "batch_features", ())
    if (
        type(batch_features) is not tuple
        or any(type(x) is not str or x not in BATCH_OWNER_FEATURES for x in batch_features)
        or len(set(batch_features)) != len(batch_features)
    ):
        raise OrderOwnerError(f"owner {name!r} has invalid batch features")
    if batch_features != getattr(factory, "batch_features", ()):
        raise OrderOwnerError(f"owner {name!r} batch features differ from its factory")
    if "weight-target" in batch_features and not callable(
        getattr(owner, "admit_weight_targets", None)
    ):
        raise OrderOwnerError(f"owner {name!r} requires admit_weight_targets")
    if batch_features and (
        not callable(getattr(owner, "bind_batch_account", None))
        or not callable(getattr(owner, "unbind_batch_account", None))
    ):
        raise OrderOwnerError(
            f"owner {name!r} batch binding requires bind_batch_account and unbind_batch_account"
        )
    if (
        type(owner.admitted_gateways) is not tuple
        or any(type(x) is not str or not x for x in owner.admitted_gateways)
        or len(set(owner.admitted_gateways)) != len(owner.admitted_gateways)
    ):
        raise OrderOwnerError(f"owner {name!r} has invalid admitted_gateways")
    return owner


def validate_compatibility(
    *,
    owner: OrderOwner,
    gateway_id: str,
    algo_id: str,
    algo_features: tuple[str, ...],
    algo_owner_needs: tuple[str, ...],
    required_features: tuple[str, ...] = (),
    decision_timing: str | None = None,
) -> None:
    unknown = set(algo_features) - ALGO_FEATURES
    if unknown:
        raise OrderOwnerError(f"algorithm {algo_id!r} unknown features: {sorted(unknown)}")
    if ("single-physical" in algo_features) == ("split" in algo_features):
        raise OrderOwnerRefused(
            f"algorithm {algo_id!r} must have exactly one of single-physical and split"
        )
    if "split" in algo_features and "stepping" not in algo_owner_needs:
        raise OrderOwnerRefused(f"algorithm {algo_id!r} split requires stepping")
    if "gap-fill" in algo_features and (
        "split" not in algo_features or "deadline-cancel" not in algo_owner_needs
    ):
        raise OrderOwnerRefused(
            f"algorithm {algo_id!r} gap-fill requires split and deadline-cancel"
        )
    unknown_needs = set(algo_owner_needs) - OWNER_FEATURES
    if unknown_needs:
        raise OrderOwnerError(f"algorithm {algo_id!r} unknown owner needs: {sorted(unknown_needs)}")
    for feature in required_features:
        if feature not in algo_features:
            raise OrderOwnerRefused(f"algorithm {algo_id!r} lacks required feature {feature!r}")
    for need in algo_owner_needs:
        if need not in owner.features:
            raise OrderOwnerRefused(
                f"algorithm {algo_id!r}, owner {owner.owner_id!r} lacks {need!r}"
            )
    if gateway_id not in owner.admitted_gateways:
        raise OrderOwnerRefused(f"owner {owner.owner_id!r} does not admit gateway {gateway_id!r}")
    if "split" in algo_features and decision_timing == "same_close":
        raise OrderOwnerRefused(
            f"algorithm {algo_id!r} split does not admit timing {decision_timing!r}"
        )
