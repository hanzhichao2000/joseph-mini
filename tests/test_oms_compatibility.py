from types import SimpleNamespace

import pytest

from joseph_mini.oms.host import OrderOwnerError, OrderOwnerRefused, validate_compatibility


def check(**changes):
    values = {
        "owner": SimpleNamespace(
            owner_id="owner",
            features=("stepping", "deadline-cancel", "tick"),
            admitted_gateways=("gw-tick",),
        ),
        "gateway_id": "gw-tick",
        "algo_id": "algo",
        "algo_features": ("split", "gap-fill"),
        "algo_owner_needs": ("stepping", "deadline-cancel", "tick"),
    }
    values.update(changes)
    validate_compatibility(**values)


def test_happy_paths():
    check()
    check(
        owner=SimpleNamespace(
            owner_id="bar", features=("bar",), admitted_gateways=("NaiveBarGateway",)
        ),
        gateway_id="NaiveBarGateway",
        algo_features=("single-physical",),
        algo_owner_needs=(),
    )


@pytest.mark.parametrize(
    "changes,error,terms",
    [
        ({"algo_features": ("unknown",)}, OrderOwnerError, ("algo", "unknown")),
        ({"algo_features": ()}, OrderOwnerRefused, ("algo", "single-physical", "split")),
        (
            {"algo_features": ("single-physical", "split")},
            OrderOwnerRefused,
            ("algo", "single-physical", "split"),
        ),
        (
            {"algo_features": ("split", "gap-fill"), "algo_owner_needs": ("stepping",)},
            OrderOwnerRefused,
            ("algo", "gap-fill", "split", "deadline-cancel"),
        ),
        (
            {"algo_features": ("split",), "algo_owner_needs": ()},
            OrderOwnerRefused,
            ("algo", "stepping"),
        ),
        (
            {"algo_features": ("single-physical", "gap-fill"), "algo_owner_needs": ()},
            OrderOwnerRefused,
            ("algo", "gap-fill", "split", "deadline-cancel"),
        ),
        (
            {"algo_owner_needs": ("stepping", "deadline-cancel", "nope")},
            OrderOwnerError,
            ("algo", "nope"),
        ),
        ({"required_features": ("missing",)}, OrderOwnerRefused, ("algo", "missing")),
        (
            {"algo_owner_needs": ("stepping", "deadline-cancel", "bar")},
            OrderOwnerRefused,
            ("algo", "owner", "bar"),
        ),
        ({"gateway_id": "bad-gw"}, OrderOwnerRefused, ("owner", "bad-gw")),
        ({"decision_timing": "same_close"}, OrderOwnerRefused, ("algo", "same_close")),
    ],
)
def test_refusals(changes, error, terms):
    with pytest.raises(error) as exc:
        check(**changes)
    assert all(term in str(exc.value) for term in terms)
