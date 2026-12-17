import json

import pytest

from joseph_mini.oms import digest, run_owner_vectors


def test_compatibility_case_validates_owner_capabilities(tmp_path):
    class Owner:
        owner_id = "test"
        features = ("bar",)
        admitted_gateways = ("NaiveBarGateway",)

    case = {
        "name": "unsupported",
        "kind": "compatibility",
        "required_features": [],
        "input": {
            "gateway_id": "NaiveBarGateway",
            "algo_id": "algo",
            "algo_features": ["split"],
            "algo_owner_needs": ["stepping"],
        },
        "expect": {"error_contains": ["stepping"]},
    }
    data = {
        "schema": 1,
        "suite": "baseline",
        "float_tolerance": {"abs_tol": 1e-9, "rel_tol": 1e-9},
        "cases": [case],
        "digests": {
            case["name"]: digest(
                {key: case[key] for key in ("kind", "required_features", "input", "expect")}
            )
        },
    }
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(data))
    assert [result.name for result in run_owner_vectors(path, lambda **kwargs: Owner())] == [
        "unsupported"
    ]


@pytest.mark.parametrize("content", ["null", "[]", "{invalid"])
def test_invalid_path_suite_raises_owner_error(tmp_path, content):
    from joseph_mini.oms import OrderOwnerError

    path = tmp_path / "invalid.json"
    path.write_text(content)
    with pytest.raises(OrderOwnerError):
        run_owner_vectors(path, lambda **kwargs: None)


def test_scenario_rejects_invalid_planner(tmp_path):
    from oms_test_owner import make_capable_owner

    from joseph_mini.oms import OrderOwnerError, load_vector_suite

    suite = load_vector_suite("extensions")
    case = next(c for c in suite["cases"] if c["name"] == "stepping_wakeup_and_event_order")
    case["input"]["planner"]["owner_needs"] = []
    suite["cases"] = [case]
    suite["digests"] = {
        case["name"]: digest(
            {key: case[key] for key in ("kind", "required_features", "input", "expect")}
        )
    }
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(suite))
    with pytest.raises(OrderOwnerError, match="split requires stepping"):
        run_owner_vectors(path, make_capable_owner, require_extensions=True)


def test_wakeup_planner_checks_visible_reports(tmp_path):
    from oms_test_owner import make_capable_owner

    from joseph_mini.oms import OrderOwnerError, load_vector_suite

    suite = load_vector_suite("extensions")
    case = next(c for c in suite["cases"] if c["name"] == "stepping_wakeup_and_event_order")
    case["input"]["planner"]["plans"][2]["expect_state"]["filled_quantity"] = 6
    suite["cases"] = [case]
    suite["digests"] = {
        case["name"]: digest(
            {key: case[key] for key in ("kind", "required_features", "input", "expect")}
        )
    }
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(suite))
    with pytest.raises(OrderOwnerError, match="planner state.filled_quantity"):
        run_owner_vectors(path, make_capable_owner, require_extensions=True)
