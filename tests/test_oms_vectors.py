import json
import os
import subprocess
import sys

import pytest
from oms_test_owner import make_baseline_owner, make_capable_owner

RUN_CLOCK_CASES = (
    "run_clock_same_clock_category_order",
    "run_clock_stable_source_ordinal_tie_break",
    "run_clock_timer_with_tick_no_retroactive_fill",
    "run_clock_future_events_do_not_change_past",
    "run_clock_period_end_at_last_tick",
    "run_clock_signal_then_next_bar_open_fill",
    "run_clock_mid_bar_timer_waits_for_next_open",
    "run_clock_late_bar_on_traded_contract",
    "run_clock_two_timers_disjoint_targets",
)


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
        *RUN_CLOCK_CASES,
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


def _single_case_suite(tmp_path, case, *, expect=None):
    from joseph_mini.oms import digest

    case = {**case, "expect": case["expect"] if expect is None else expect}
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
    path = tmp_path / f"{case['name']}.json"
    path.write_text(json.dumps(data))
    return path


def _baseline_case(name):
    from joseph_mini.oms import load_vector_suite

    return next(c for c in load_vector_suite("baseline")["cases"] if c["name"] == name)


def test_run_clock_queue_orders_by_key_and_never_rewinds():
    from datetime import datetime

    from joseph_mini.oms import RunClockError, RunClockQueue

    t, t1 = datetime(2025, 1, 2, 13, 1), datetime(2025, 1, 2, 13, 2)
    queue = RunClockQueue()
    for clock, category, sequence in [
        (t1, "tick", 43),
        (t, "timer", 3),
        (t, "bar-known-at", 0),
        (t, "tick", 42),
        (t, "tick", 41),
    ]:
        queue.push(clock, category, sequence, None)
    for bad in [(t, "tick", 41), (t, "tick", True), (t, "tick", -1), (t, "quote", 0)]:
        with pytest.raises(RunClockError):
            queue.push(*bad, None)
    trace = []
    queue.drain(
        lambda event: trace.append(event.key),
        lambda clock: trace.append((clock, "step")),
        until=t,
    )
    assert trace == [(t, 0, 41), (t, 0, 42), (t, 1, 0), (t, 2, 3), (t, "step")]
    assert queue.clock == t and len(queue) == 1
    for late in [(t, "timer", 9), (datetime(2025, 1, 2, 13, 0), "tick", 50)]:
        with pytest.raises(RunClockError, match="backwards"):
            queue.push(*late, None)
    assert queue.clock == t
    assert queue.pop().key == (t1, 0, 43)
    with pytest.raises(RunClockError, match="not after consumed"):
        queue.push(t1, "tick", 43, None)
    with pytest.raises(RunClockError):
        queue.push(datetime(2025, 1, 2, 13, 3).astimezone(), "tick", 44, None)


def test_retroactive_fill_against_consumed_tick_is_refused(tmp_path):
    from joseph_mini.oms import OrderOwnerError, run_owner_vectors

    case = json.loads(json.dumps(_baseline_case("run_clock_timer_with_tick_no_retroactive_fill")))
    schedule = case["input"]["events"][0]["schedule"]
    report = schedule[2].pop("reports")
    schedule[1]["reports"] = report
    with pytest.raises(OrderOwnerError, match="retroactive"):
        run_owner_vectors(_single_case_suite(tmp_path, case, expect={}), make_capable_owner)


def test_later_report_backdated_to_placement_clock_is_refused(tmp_path):
    from joseph_mini.oms import OrderOwnerError, run_owner_vectors

    case = json.loads(json.dumps(_baseline_case("run_clock_timer_with_tick_no_retroactive_fill")))
    schedule = case["input"]["events"][0]["schedule"]
    schedule[2]["reports"][0]["venue_clock"] = "2025-01-02T13:01:00"
    with pytest.raises(OrderOwnerError, match="retroactive"):
        run_owner_vectors(_single_case_suite(tmp_path, case, expect={}), make_capable_owner)


def _late_placement_cases():
    base = _baseline_case("run_clock_timer_with_tick_no_retroactive_fill")
    schedule = base["input"]["events"][0]["schedule"]
    timer = next(item for item in schedule if item["category"] == "timer")
    order = timer["submit_physical"][0]
    fill_tick = next(item for item in schedule if item.get("reports"))
    late = "2025-01-02T14:00:00"

    top_level = json.loads(json.dumps(base))
    events = top_level["input"]["events"]
    events.insert(0, {"op": "submit_physical", "at": late, "order": order})
    for item in events[1]["schedule"]:
        item.pop("submit_physical", None)

    earlier_schedule = json.loads(json.dumps(base))
    events = earlier_schedule["input"]["events"]
    placing = {**json.loads(json.dumps(timer)), "clock": late}
    events.insert(0, {"op": "run_schedule", "schedule": [placing]})
    events[1]["schedule"] = [json.loads(json.dumps(fill_tick))]
    return {"top_level": top_level, "earlier_schedule": earlier_schedule}


@pytest.mark.parametrize("variant", ["top_level", "earlier_schedule"])
def test_fill_before_placement_outside_schedule_is_refused(tmp_path, variant):
    from joseph_mini.oms import OrderOwnerError, run_owner_vectors

    case = _late_placement_cases()[variant]
    with pytest.raises(OrderOwnerError, match="retroactive"):
        run_owner_vectors(_single_case_suite(tmp_path, case, expect={}), make_capable_owner)


def _bar_item(case, item_id):
    schedule = case["input"]["events"][0]["schedule"]
    return next(item for item in schedule if item["id"] == item_id)


def test_mid_bar_order_filled_at_earlier_bar_open_is_refused(tmp_path):
    from joseph_mini.oms import OrderOwnerError, run_owner_vectors

    case = json.loads(json.dumps(_baseline_case("run_clock_mid_bar_timer_waits_for_next_open")))
    early = _bar_item(case, "bar-IF2506-13:02")
    later = _bar_item(case, "bar-IF2506-13:03")
    report = later.pop("reports")[0]
    early["reports"] = [{**report, "venue_clock": early["clock"], "price": early["bar"]["open"]}]
    with pytest.raises(OrderOwnerError, match="open eligibility"):
        run_owner_vectors(_single_case_suite(tmp_path, case, expect={}), make_capable_owner)


def test_next_open_fill_at_bar_close_is_refused(tmp_path):
    from joseph_mini.oms import OrderOwnerError, run_owner_vectors

    case = json.loads(json.dumps(_baseline_case("run_clock_signal_then_next_bar_open_fill")))
    fill_bar = _bar_item(case, "bar-IF2506-13:02")
    fill_bar["reports"][0]["price"] = fill_bar["bar"]["close"]
    with pytest.raises(OrderOwnerError, match="not the bar open"):
        run_owner_vectors(_single_case_suite(tmp_path, case, expect={}), make_capable_owner)


def test_changed_schedule_trace_is_detected(tmp_path):
    from joseph_mini.oms import OrderOwnerError, run_owner_vectors

    case = _baseline_case("run_clock_same_clock_category_order")
    trace = list(case["expect"]["schedule_trace"])
    trace[0], trace[1] = trace[1], trace[0]
    with pytest.raises(OrderOwnerError, match="schedule_trace"):
        run_owner_vectors(
            _single_case_suite(tmp_path, case, expect={"schedule_trace": trace}),
            make_capable_owner,
        )


def _records_until(records, boundary):
    return {
        "schedule_trace": [e for e in records["schedule_trace"] if e["clock"] <= boundary],
        "owner_calls": [c for c in records["owner_calls"] if c["at"] <= boundary],
        "reports": [r for r in records["reports"] if r["venue_clock"] <= boundary],
        "fills": [r for r in records["fills"] if r["venue_clock"] <= boundary],
    }


@pytest.mark.parametrize("factory", [make_baseline_owner, make_capable_owner])
def test_future_events_do_not_change_earlier_records(tmp_path, factory):
    from joseph_mini.oms import run_owner_vectors

    base = _baseline_case("run_clock_timer_with_tick_no_retroactive_fill")
    boundary = "2025-01-02T13:02:00"
    future = [
        {"category": "tick", "clock": "2025-01-02T13:02:30", "source_sequence": 99, "id": "x"},
        {
            "category": "timer",
            "clock": "2025-01-02T13:02:01",
            "source_sequence": 0,
            "id": "y",
            "submit_physical": [
                {
                    "order_id": "late",
                    "symbol": "IF2506",
                    "side": "SELL",
                    "offset": "OPEN",
                    "type": "MARKET",
                    "quantity": 2,
                    "as_of": "2025-01-02T13:02:01",
                }
            ],
        },
        {
            "category": "bar-known-at",
            "clock": "2025-01-02T13:05:00",
            "source_sequence": 0,
            "id": "z",
            "marks": {"IF2506": 1.0},
            "reports": [
                {
                    "report_id": "late-fill",
                    "order_id": "late",
                    "kind": "fill",
                    "gateway_id": "NaiveBarGateway",
                    "venue_clock": "2025-01-02T13:05:00",
                    "quantity": 2,
                    "price": 1.0,
                    "trading_day": "2025-01-02",
                }
            ],
        },
    ]
    records = []
    for extra in ([], future[:1], future, list(reversed(future))):
        case = json.loads(json.dumps(base))
        schedule = case["input"]["events"][0]["schedule"]
        case["input"]["events"][0]["schedule"] = extra + schedule
        path = _single_case_suite(tmp_path, case, expect={})
        (result,) = run_owner_vectors(path, factory)
        records.append(result.records)
    assert len(records[2]["schedule_trace"]) > len(records[0]["schedule_trace"])
    assert all(
        _records_until(item, boundary) == _records_until(records[0], boundary) for item in records
    )
    (packaged,) = [
        result.records
        for result in run_owner_vectors("baseline", factory)
        if result.name == "run_clock_future_events_do_not_change_past"
    ]
    assert _records_until(packaged, boundary) == _records_until(records[0], boundary)


def test_schedule_traces_identical_across_hash_seeds():
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    code = f"""
import json, sys
from datetime import datetime, timedelta
sys.path.insert(0, {tests_dir!r})
from oms_test_owner import make_capable_owner
from joseph_mini.oms import RunClockQueue, run_owner_vectors

queue = RunClockQueue()
start = datetime(2025, 1, 2, 13, 1)
names = {{f"event-{{i}}" for i in range(64)}}
for name in names:
    i = int(name.split("-")[1])
    category = ("tick", "bar-known-at", "timer")[i % 3]
    queue.push(start + timedelta(seconds=i % 4), category, i, name)
trace = []
queue.drain(lambda e: trace.append(e.payload), lambda c: trace.append(c.isoformat()))
records = {{
    r.name: r.records
    for r in run_owner_vectors("baseline", make_capable_owner)
    if r.name.startswith("run_clock_")
}}
print(json.dumps({{"insertion": list(names), "queue": trace, "vectors": records}}))
"""
    outputs = []
    for seed in ("0", "1", "4242"):
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONHASHSEED"] = seed
        outputs.append(json.loads(subprocess.check_output([sys.executable, "-c", code], env=env)))
    assert len({tuple(output["insertion"]) for output in outputs}) > 1
    assert outputs[0]["queue"] == outputs[1]["queue"] == outputs[2]["queue"]
    assert outputs[0]["vectors"] == outputs[1]["vectors"] == outputs[2]["vectors"]
    assert set(outputs[0]["vectors"]) == set(RUN_CLOCK_CASES)
