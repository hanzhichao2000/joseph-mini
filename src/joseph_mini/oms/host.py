from collections.abc import Callable
from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class CheckedOwnerDeclaration:
    factory: OwnerFactory
    name: str
    features: tuple[str, ...]
    batch_features: tuple[str, ...]
    admitted_gateways: tuple[str, ...]
    methods: tuple[tuple[str, Any], ...]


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


def preflight_checked_owner(name: str, gateway_id: str) -> CheckedOwnerDeclaration:
    """Validate declared checked-owner capabilities before opening a market source."""
    factory = discover_order_owners().get(name)
    if factory is None:
        raise OrderOwnerError(f"unknown owner {name!r}")
    if getattr(factory, "owner_id", None) != name:
        raise OrderOwnerError("checked owner identity is not declared")
    features = getattr(factory, "features", None)
    batch = getattr(factory, "batch_features", None)
    gateways = getattr(factory, "admitted_gateways", None)
    if (
        not isinstance(features, tuple)
        or "tick" not in features
        or any(type(item) is not str or item not in OWNER_FEATURES for item in features)
        or len(set(features)) != len(features)
        or not isinstance(batch, tuple)
        or "direct-quantity" not in batch
        or "tick" not in batch
        or any(type(item) is not str or item not in BATCH_OWNER_FEATURES for item in batch)
        or len(set(batch)) != len(batch)
        or getattr(factory, "coherent_risk", None) is not True
        or not isinstance(gateways, tuple)
        or any(type(item) is not str or not item for item in gateways)
        or len(set(gateways)) != len(gateways)
        or gateway_id not in gateways
    ):
        raise OrderOwnerRefused("checked owner capability or gateway is not declared")
    required = (
        "bind_batch_account",
        "unbind_batch_account",
        "bind_risk_session",
        "reconcile_reports",
        "report_progress",
        "dispatch_guard",
        "submit_physical",
        "submit_logical",
        "cancel_order",
        "step",
        "snapshot",
        "logical_status",
        "has_open_order",
        "checkpoint",
        "restore",
    )
    if any(not callable(getattr(factory, name, None)) for name in required):
        raise OrderOwnerRefused("checked owner methods are not declared")
    return CheckedOwnerDeclaration(
        factory,
        name,
        features,
        batch,
        gateways,
        tuple((method, getattr(factory, method)) for method in required),
    )


def open_order_owner(
    name: str,
    *,
    session: CheckedSessionPort,
    planner: PlanningPort | None = None,
    _verified_factory: CheckedOwnerDeclaration | None = None,
    **inputs: Any,
) -> OrderOwner:
    if not isinstance(session, CheckedSessionPort):
        raise OrderOwnerError("session does not implement CheckedSessionPort")
    if planner is not None and not isinstance(planner, PlanningPort):
        raise OrderOwnerError("planner does not implement PlanningPort")
    if _verified_factory is None:
        factories = discover_order_owners()
        if name not in factories:
            raise OrderOwnerError(
                f"unknown order owner {name!r}; installed ids: {sorted(factories)}"
            )
        factory = factories[name]
    else:
        factory = _verified_factory.factory
    owner = factory(session=session, planner=planner, **inputs)
    if not isinstance(owner, OrderOwner):
        raise OrderOwnerError(f"owner {name!r} does not implement OrderOwner")
    if type(owner.owner_id) is not str or not owner.owner_id:
        raise OrderOwnerError(f"owner {name!r} has invalid owner_id")
    if _verified_factory is not None and (
        name != _verified_factory.name
        or owner.owner_id != name
        or getattr(factory, "owner_id", None) != name
        or owner.features != _verified_factory.features
        or getattr(factory, "features", None) != _verified_factory.features
        or getattr(factory, "batch_features", None) != _verified_factory.batch_features
        or getattr(owner, "batch_features", None) != _verified_factory.batch_features
        or owner.admitted_gateways != _verified_factory.admitted_gateways
        or getattr(factory, "admitted_gateways", None) != _verified_factory.admitted_gateways
        or getattr(factory, "coherent_risk", None) is not True
        or getattr(owner, "coherent_risk", None) is not True
        or any(
            getattr(factory, method, None) is not original
            or not callable(getattr(owner, method, None))
            for method, original in _verified_factory.methods
        )
    ):
        raise OrderOwnerRefused("checked owner instance differs from its factory")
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
