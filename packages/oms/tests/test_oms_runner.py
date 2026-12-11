import json

from joseph_oms import digest, run_owner_vectors


def test_compatibility_case_validates_owner_capabilities(tmp_path):
    class Owner:
        owner_id = "test"
        features = ("bar",)
        admitted_gateways = ("gw-bar",)

    case = {
        "name": "unsupported",
        "kind": "compatibility",
        "input": {
            "gateway_id": "gw-bar",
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
        "digests": {case["name"]: digest({"input": case["input"], "expect": case["expect"]})},
    }
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(data))
    assert [result.name for result in run_owner_vectors(path, lambda **kwargs: Owner())] == [
        "unsupported"
    ]
