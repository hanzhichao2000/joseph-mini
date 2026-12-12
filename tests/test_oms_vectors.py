import json
import os
import subprocess
import sys

import pytest
from oms_test_owner import make_baseline_owner, make_capable_owner


def test_canonicalize_uses_rfc8785_key_order_and_numbers():
    from joseph_mini.oms import canonicalize

    assert canonicalize({"z": 1.0, "a": [True, None]}) == b'{"a":[true,null],"z":1}'


def test_digest_is_sha256_of_canonical_json():
    from joseph_mini.oms import digest

    assert digest({}) == "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"


@pytest.mark.parametrize("name", ["baseline", "extensions"])
def test_vector_suites_are_packaged_and_valid(name):
    from joseph_mini.oms import load_vector_suite, verify_vector_digests

    suite = load_vector_suite(name)
    assert suite["suite"] == name
    verify_vector_digests(suite)


@pytest.mark.parametrize("factory", [make_baseline_owner, make_capable_owner])
def test_baseline_vectors_execute_against_owner(factory):
    from joseph_mini.oms import run_owner_vectors

    results = run_owner_vectors("baseline", factory)
    assert results
    assert all(not result.skipped_unsupported for result in results)
    assert {
        "book_six_quantities_larger_side",
        "book_six_quantities_sum_both_sides",
        "admission_refusals_and_allowance",
        "available_to_close_guard",
        "reports_partial_fill_cancel_and_duplicate",
        "report_fill_beyond_remainder",
        "report_fill_after_cancel",
        "report_unknown_order",
        "logical_status_and_direct_physical",
        "risk_recheck_cancels_latest_decision_first",
        "replay_day_checkpoint_and_restore",
    } <= {result.name for result in results}


def test_extension_vectors_baseline_owner_skips_only_unsupported_scenarios():
    from joseph_mini.oms import OrderOwnerError, run_owner_vectors

    results = run_owner_vectors("extensions", make_baseline_owner)
    assert any(result.skipped_unsupported for result in results)
    assert all(not result.skipped_unsupported for result in results if "refused" in result.name)
    with pytest.raises(OrderOwnerError):
        run_owner_vectors("extensions", make_baseline_owner, require_extensions=True)


def test_extension_vectors_capable_owner_runs_all():
    from joseph_mini.oms import run_owner_vectors

    results = run_owner_vectors("extensions", make_capable_owner, require_extensions=True)
    assert not any(result.skipped_unsupported for result in results)
    assert {
        "deadline_cancel_and_distinct_reasons",
        "deadline_delta_race_and_duplicate_confirm",
        "deadline_delta_refusals_and_abandonment",
        "stepping_wakeup_and_event_order",
        "unsupported_owner_capabilities_refused",
        "invalid_algo_and_timing_combinations_refused",
    } <= {result.name for result in results}


def test_vector_digest_rejects_changed_expectation():
    from joseph_mini.oms import OrderOwnerError, load_vector_suite, verify_vector_digests

    suite = load_vector_suite("baseline")
    suite["cases"][0]["expect"]["tampered"] = True
    with pytest.raises(OrderOwnerError):
        verify_vector_digests(suite)


@pytest.mark.parametrize(
    ("mutation", "suite"),
    [
        (name, "baseline")
        for name in (
            "wrong_margin_max",
            "wrong_estimated_long",
            "double_apply_fill",
            "skip_available_to_close",
            "wrong_logical_status",
            "drop_returned_fill",
            "duplicate_returned_fill",
        )
    ]
    + [(name, "extensions") for name in ("double_delta", "wrong_abandoned")],
)
def test_owner_mutations_are_detected(mutation, suite):
    from joseph_mini.oms import OrderOwnerError, run_owner_vectors

    def factory(*, session, planner, policy):
        return make_capable_owner(
            session=session,
            planner=planner,
            policy={**policy, "mutations": [*policy.get("mutations", ()), mutation]},
        )

    with pytest.raises(OrderOwnerError):
        run_owner_vectors(suite, factory, require_extensions=True)


@pytest.mark.parametrize(
    "mutation",
    [
        "input",
        "expect",
        "missing_digest",
        "extra_digest",
        "duplicate",
        "empty",
        "schema",
    ],
)
def test_invalid_vector_digests_are_rejected(mutation):
    from joseph_mini.oms import OrderOwnerError, load_vector_suite, verify_vector_digests

    suite = load_vector_suite("baseline")
    case = suite["cases"][0]
    if mutation in ("input", "expect"):
        case[mutation]["tampered"] = True
    elif mutation == "missing_digest":
        del suite["digests"][case["name"]]
    elif mutation == "extra_digest":
        suite["digests"]["extra"] = "0" * 64
    elif mutation == "duplicate":
        suite["cases"].append(case.copy())
    elif mutation == "empty":
        suite["cases"] = []
    else:
        suite["schema"] = 2
    with pytest.raises(OrderOwnerError):
        verify_vector_digests(suite)


def test_digest_determinism_in_fresh_processes():
    code = """
import json
from joseph_mini.oms import digest, load_vector_suite
result = {}
for name in ("baseline", "extensions"):
    suite = load_vector_suite(name)
    calculated = {c["name"]: digest({key: c[key] for key in ("kind", "required_features", "input", "expect")}) for c in suite["cases"]}
    assert calculated == suite["digests"]
    result[name] = calculated
print(json.dumps(result, sort_keys=True))
"""
    outputs = []
    for seed in ("1", "42"):
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONHASHSEED"] = seed
        outputs.append(json.loads(subprocess.check_output([sys.executable, "-c", code], env=env)))
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize(
    "field,value", [("kind", "compatibility"), ("required_features", ["tick"])]
)
def test_metadata_tampering_is_rejected(field, value):
    from joseph_mini.oms import OrderOwnerError, load_vector_suite, verify_vector_digests

    suite = load_vector_suite("baseline")
    suite["cases"][0][field] = value
    with pytest.raises(OrderOwnerError):
        verify_vector_digests(suite)


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        {
            "schema": 1,
            "suite": "baseline",
            "float_tolerance": {"abs_tol": 0, "rel_tol": 0},
            "cases": [None],
            "digests": {},
        },
    ],
)
def test_malformed_suite_raises_owner_error(value):
    from joseph_mini.oms import OrderOwnerError, verify_vector_digests

    with pytest.raises(OrderOwnerError):
        verify_vector_digests(value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("kind", "unknown"),
        ("required_features", "stepping"),
        ("required_features", [42]),
        ("required_features", ["unknown"]),
        ("input", []),
        ("expect", None),
    ],
)
def test_invalid_case_structure_raises_owner_error(field, value):
    from joseph_mini.oms import OrderOwnerError, load_vector_suite, verify_vector_digests

    suite = load_vector_suite("baseline")
    suite["cases"][0][field] = value
    with pytest.raises(OrderOwnerError):
        verify_vector_digests(suite)


def test_extension_vectors_accept_capable_non_bar_gateway_owner():
    from oms_test_owner import ContractTestOwner

    from joseph_mini.oms import run_owner_vectors

    def make_tick_owner(*, session, planner, policy):
        return ContractTestOwner(
            owner_id="tick-capable",
            features=("tick", "stepping", "deadline-cancel"),
            admitted_gateways=("gw-native",),
            session=session,
            planner=planner,
            policy=policy,
        )

    results = run_owner_vectors("extensions", make_tick_owner, require_extensions=True)
    assert len(results) == 11
    assert not any(result.skipped_unsupported for result in results)
