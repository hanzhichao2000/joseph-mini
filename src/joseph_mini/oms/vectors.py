import hashlib
import json
import math
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal, cast

import rfc8785
from joseph_api.execution import ExecutionReport, LogicalOrder, OrderCommand, PhysicalOrder

from .host import OrderOwnerError, validate_compatibility
from .protocols import OWNER_FEATURES, OrderOwner, PlanningState, PlanningTrigger, PlanResult
from .run_clock import RunClockQueue, ScheduledEvent


def canonicalize(value: object) -> bytes:
    return rfc8785.dumps(cast(Any, value))


def digest(value: object) -> str:
    return hashlib.sha256(canonicalize(value)).hexdigest()


@dataclass(frozen=True, slots=True)
class VectorResult:
    name: str
    suite: str
    skipped_unsupported: bool = False
    records: Mapping[str, Any] | None = field(default=None, compare=False, repr=False)


def load_vector_suite(suite: Literal["baseline", "extensions"]) -> dict[str, Any]:
    if suite not in {"baseline", "extensions"}:
        raise OrderOwnerError(f"unknown vector suite {suite!r}")
    try:
        result = json.loads(
            files("joseph_mini.oms")
            .joinpath("vectors", f"{suite}.json")
            .read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise OrderOwnerError(f"cannot load vector suite {suite!r}") from exc
    if not isinstance(result, dict):
        raise OrderOwnerError(f"invalid vector suite {suite!r}")
    return cast(dict[str, Any], result)


def verify_vector_digests(vector: Mapping[str, Any]) -> None:
    try:
        if not isinstance(vector, Mapping):
            raise TypeError("suite root")
        if type(vector["schema"]) is not int or vector["schema"] != 1:
            raise ValueError("schema")
        if vector["suite"] not in ("baseline", "extensions"):
            raise ValueError("suite")
        tolerance = vector["float_tolerance"]
        if not isinstance(tolerance, dict):
            raise TypeError("float_tolerance")
        for key in ("abs_tol", "rel_tol"):
            value = tolerance[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"float_tolerance.{key}")
        cases = vector["cases"]
        if not isinstance(cases, list) or not cases:
            raise ValueError("cases")
        digests = vector["digests"]
        if not isinstance(digests, dict):
            raise TypeError("digests")
        names: set[str] = set()
        for case in cases:
            if not isinstance(case, Mapping):
                raise TypeError("case")
            name = case["name"]
            if not isinstance(name, str) or not name or name in names:
                raise ValueError("case name")
            names.add(name)
            if not isinstance(case["input"], dict) or not isinstance(case["expect"], dict):
                raise TypeError(f"case {name}")
            if case["kind"] not in ("scenario", "compatibility"):
                raise ValueError(f"case {name} kind")
            features = case["required_features"]
            if not isinstance(features, list) or any(
                not isinstance(feature, str) or feature not in OWNER_FEATURES
                for feature in features
            ):
                raise ValueError(f"case {name} required_features")
            payload = {key: case[key] for key in ("kind", "required_features", "input", "expect")}
            if digest(payload) != digests[name]:
                raise ValueError(f"case {name} digest")
        if set(digests) != names:
            raise ValueError("digest keys")
    except (KeyError, TypeError, ValueError, OverflowError, rfc8785.CanonicalizationError) as exc:
        raise OrderOwnerError(f"invalid vector suite: {exc}") from exc


def run_owner_vectors(
    suite_or_path: Literal["baseline", "extensions"] | Path,
    owner_factory: Callable[..., OrderOwner],
    *,
    require_extensions: bool = False,
) -> list[VectorResult]:
    if isinstance(suite_or_path, Path):
        try:
            suite = json.loads(suite_or_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise OrderOwnerError(f"cannot load vector suite {suite_or_path}") from exc
    else:
        suite = load_vector_suite(suite_or_path)
    if not isinstance(suite, dict):
        raise OrderOwnerError("invalid vector suite root")
    verify_vector_digests(suite)
    results = []
    tolerance = suite["float_tolerance"]
    for case in suite["cases"]:
        name = case["name"]
        try:
            if case["kind"] == "scenario":
                result = _run_scenario_case(
                    case,
                    suite["suite"],
                    owner_factory,
                    tolerance["abs_tol"],
                    tolerance["rel_tol"],
                    require_extensions,
                )
            elif case["kind"] == "compatibility":
                _run_compatibility_case(case, owner_factory)
                result = VectorResult(name, suite["suite"])
            else:
                raise OrderOwnerError(f"case {name}: unknown kind {case['kind']!r}")
        except OrderOwnerError:
            raise
        except Exception as exc:
            raise OrderOwnerError(f"case {name}: {exc}") from exc
        results.append(result)
    return results


class _RecordingSession:
    def __init__(self) -> None:
        self.submitted: list[OrderCommand] = []
        self.cancelled: list[str] = []
        self.batches: deque[list[ExecutionReport]] = deque()

    def submit(self, command: OrderCommand) -> None:
        self.submitted.append(command)

    def cancel(self, order_id: str) -> None:
        self.cancelled.append(order_id)

    def reports(self) -> Iterator[ExecutionReport]:
        return iter(self.batches.popleft() if self.batches else ())


class _ScriptedPlanner:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self.algo_id = config.get("algo_id", "vector-algo")
        self.features = tuple(config.get("features", ("single-physical",)))
        self.owner_needs = tuple(config.get("owner_needs", ()))
        self.scripts: dict[tuple[str, str, int], Mapping[str, Any]] = {}
        for item in config.get("plans", []):
            key = (item["logical_order_id"], item["trigger"], item.get("call_index", 0))
            self.scripts[key] = item
        self.calls: dict[tuple[str, str], int] = defaultdict(int)
        self.delta_calls: list[tuple[str, float | None]] = []

    def plan(
        self,
        order: LogicalOrder,
        *,
        trigger: PlanningTrigger,
        at: datetime,
        state: PlanningState | None = None,
        remainder: float | None = None,
    ) -> PlanResult:
        key = (order.order_id, trigger)
        index = self.calls[key]
        self.calls[key] += 1
        if trigger == "delta":
            self.delta_calls.append((order.order_id, remainder))
        item = self.scripts.get((*key, index), {})
        if "expect_state" in item:
            _compare(state, item["expect_state"], field="planner state", abs_tol=1e-9, rel_tol=1e-9)
        wakeup = item.get("next_wakeup")
        return PlanResult(
            orders=tuple(PhysicalOrder.model_validate(value) for value in item.get("orders", [])),
            next_wakeup=datetime.fromisoformat(wakeup) if wakeup is not None else None,
        )


def _float_equal(actual: float, expected: float, *, rel_tol: float, abs_tol: float) -> bool:
    return (math.isnan(actual) and math.isnan(expected)) or math.isclose(
        actual, expected, rel_tol=rel_tol, abs_tol=abs_tol
    )


def _compare(actual: Any, expected: Any, *, field: str, rel_tol: float, abs_tol: float) -> None:
    if hasattr(actual, "model_dump"):
        actual = actual.model_dump(mode="json")
    elif is_dataclass(actual) and not isinstance(actual, type):
        actual = asdict(actual)
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise OrderOwnerError(f"{field}: expected object, got {actual!r}")
        for key, value in expected.items():
            if key.endswith("_contains"):
                source = actual.get(key.removesuffix("_contains"))
                texts = value if isinstance(value, list) else [value]
                if not isinstance(source, str) or any(text not in source for text in texts):
                    raise OrderOwnerError(f"{field}.{key}: {source!r} does not contain {value!r}")
            elif key not in actual:
                raise OrderOwnerError(f"{field}.{key}: missing")
            else:
                _compare(
                    actual[key], value, field=f"{field}.{key}", rel_tol=rel_tol, abs_tol=abs_tol
                )
    elif isinstance(expected, list):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            raise OrderOwnerError(f"{field}: expected {expected!r}, got {actual!r}")
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            _compare(left, right, field=f"{field}[{index}]", rel_tol=rel_tol, abs_tol=abs_tol)
    elif isinstance(expected, float) or (isinstance(actual, float) and type(expected) is int):
        if type(actual) not in (int, float) or not _float_equal(
            actual, expected, rel_tol=rel_tol, abs_tol=abs_tol
        ):
            raise OrderOwnerError(f"{field}: expected {expected!r}, got {actual!r}")
    elif type(actual) is not type(expected) or actual != expected:
        raise OrderOwnerError(f"{field}: expected {expected!r}, got {actual!r}")


def _run_scenario_case(
    case: Mapping[str, Any],
    suite_name: str,
    owner_factory: Callable[..., OrderOwner],
    abs_tol: float,
    rel_tol: float,
    require_extensions: bool,
) -> VectorResult:
    name = case["name"]
    config = case["input"]
    session = _RecordingSession()
    planner = _ScriptedPlanner(config.get("planner", {}))
    owner = owner_factory(session=session, planner=planner, policy=config.get("policy", {}))
    missing = set(case.get("required_features", ())) - set(owner.features)
    if missing:
        if require_extensions:
            raise OrderOwnerError(
                f"case {name}: owner {owner.owner_id!r} lacks required features {sorted(missing)}"
            )
        for feature in sorted(missing):
            try:
                validate_compatibility(
                    owner=owner,
                    gateway_id=next(iter(owner.admitted_gateways), "vector-probe"),
                    algo_id="vector-probe",
                    algo_features=("single-physical",),
                    algo_owner_needs=(feature,),
                )
            except OrderOwnerError as exc:
                if feature not in str(exc):
                    raise OrderOwnerError(f"case {name}: unsupported feature {feature}") from exc
            else:
                raise OrderOwnerError(f"case {name}: unsupported feature {feature} accepted")
        return VectorResult(name, suite_name, skipped_unsupported=True)
    if "planner" in config:
        validate_compatibility(
            owner=owner,
            gateway_id=next(iter(owner.admitted_gateways), "vector-probe"),
            algo_id=planner.algo_id,
            algo_features=planner.features,
            algo_owner_needs=planner.owner_needs,
        )
    admissions: list[Any] = []
    actions: list[Any] = []
    remainders: list[Any] = []
    fills: list[ExecutionReport] = []
    checkpoints: dict[str, object] = {}

    owner_calls: list[dict[str, Any]] = []
    delivered: list[ExecutionReport] = []
    schedule_trace: list[dict[str, Any]] = []

    # Clock at which each submitted command was placed, across the whole case.
    placed_at: dict[str, datetime] = {}

    def record_placements(at: datetime) -> None:
        for command in session.submitted:
            placed_at.setdefault(command.order_id, at)

    def check(actual: Any, expected: Any, field: str) -> None:
        _compare(actual, expected, field=f"case {name}: {field}", abs_tol=abs_tol, rel_tol=rel_tol)

    def submit(op: str, order: Mapping[str, Any], marks: Mapping[str, float], at: datetime) -> None:
        owner_calls.append({"call": op, "at": at.isoformat(), "order_id": order["order_id"]})
        try:
            if op == "submit_logical":
                result = owner.submit_logical(
                    LogicalOrder.model_validate(order), marks=marks, at=at
                )
            else:
                result = owner.submit_physical(
                    PhysicalOrder.model_validate(order), marks=marks, at=at
                )
        finally:
            record_placements(at)
        admissions.append(
            {
                "admitted": [order.order_id for order in result.admitted],
                "refused": [asdict(item) for item in result.refused],
            }
        )

    def step(at: datetime, marks: Mapping[str, float], window_end: bool) -> tuple[Any, ...]:
        owner_calls.append({"call": "step", "at": at.isoformat(), "window_end": window_end})
        try:
            result = owner.step(at=at, marks=marks, window_end=window_end)
        finally:
            record_placements(at)
        actions.extend(result.actions)
        remainders.extend(result.remainders)
        fills.extend(result.fills)
        return result.fills

    def run_schedule(event: Mapping[str, Any]) -> None:
        if session.batches:
            raise OrderOwnerError(f"case {name}: run_schedule with unconsumed report batches")
        queue: RunClockQueue[Mapping[str, Any]] = RunClockQueue()
        for item in event["schedule"]:
            queue.push(
                datetime.fromisoformat(item["clock"]),
                item["category"],
                item["source_sequence"],
                item,
            )
        period_end = event.get("period_end")
        until = datetime.fromisoformat(period_end) if period_end is not None else None
        marks: dict[str, float] = dict(event.get("marks", {}))
        pending: list[ExecutionReport] = []
        stepped: list[datetime] = []

        def effects(before: tuple[int, int]) -> dict[str, list[str]]:
            return {
                "commands": [c.order_id for c in session.submitted[before[0] :]],
                "cancels": list(session.cancelled[before[1] :]),
            }

        def on_event(scheduled: ScheduledEvent[Mapping[str, Any]]) -> None:
            item = scheduled.payload
            before = (len(session.submitted), len(session.cancelled))
            market = scheduled.category != "timer"
            if market and any(key in item for key in ("submit_logical", "submit_physical")):
                raise OrderOwnerError(f"case {name}: market event {item['id']} submits orders")
            if not market and "reports" in item:
                raise OrderOwnerError(f"case {name}: timer {item['id']} carries reports")
            marks.update(item.get("marks", {}))
            reports = [ExecutionReport.model_validate(r) for r in item.get("reports", [])]
            for report in reports:
                placed = placed_at.get(report.order_id)
                if (
                    placed is None
                    or placed >= scheduled.clock
                    or report.venue_clock != scheduled.clock
                ):
                    raise OrderOwnerError(
                        f"case {name}: report {report.report_id} at {scheduled.key!r} matches "
                        f"order {report.order_id} not placed before the event (retroactive fill)"
                    )
            bar = item.get("bar")
            if bar is not None:
                if scheduled.category != "bar-known-at":
                    raise OrderOwnerError(f"case {name}: {item['id']} declares a bar")
                symbols = {command.order_id: command.symbol for command in session.submitted}
                opened = datetime.fromisoformat(bar["open_time"])
                for report in reports:
                    if symbols.get(report.order_id) != bar["symbol"]:
                        continue
                    if placed_at[report.order_id] > opened:
                        raise OrderOwnerError(
                            f"case {name}: report {report.report_id} fills order "
                            f"{report.order_id} at the open of a bar that opened before the "
                            "order was placed (open eligibility)"
                        )
                    if bar.get("fill_at") == "open" and report.price != bar["open"]:
                        raise OrderOwnerError(
                            f"case {name}: report {report.report_id} price {report.price} is not "
                            f"the bar open {bar['open']}"
                        )
            pending.extend(reports)
            delivered.extend(reports)
            at = scheduled.clock
            for op in ("submit_logical", "submit_physical"):
                for order in item.get(op, []):
                    submit(op, order, marks, at)
            schedule_trace.append(
                {
                    "clock": at.isoformat(),
                    "category": scheduled.category,
                    "source_sequence": scheduled.source_sequence,
                    "id": item["id"],
                    "reports": [report.report_id for report in reports],
                    **effects(before),
                }
            )

        def on_step(at: datetime) -> None:
            before = (len(session.submitted), len(session.cancelled))
            session.batches.append(list(pending))
            pending.clear()
            window_end = until is not None and at == until
            stepped.append(at)
            step_fills = step(at, marks, window_end)
            schedule_trace.append(
                {
                    "clock": at.isoformat(),
                    "category": "owner-step",
                    "window_end": window_end,
                    **effects(before),
                    "fills": [report.report_id for report in step_fills],
                }
            )

        queue.drain(on_event, on_step, until=until)
        if until is not None and (not stepped or stepped[-1] != until):
            raise OrderOwnerError(f"case {name}: no scheduled event at period end {period_end}")

    for event in config["events"]:
        op = event["op"]
        at = datetime.fromisoformat(event["at"]) if "at" in event else None
        marks = event.get("marks", {})
        if op in ("submit_logical", "submit_physical"):
            if at is None:
                raise OrderOwnerError(f"case {name}: {op} missing at")
            submit(op, event["order"], marks, at)
        elif op == "queue_reports":
            session.batches.append(
                [ExecutionReport.model_validate(report) for report in event["reports"]]
            )
        elif op == "cancel_order":
            if at is None:
                raise OrderOwnerError(f"case {name}: cancel_order missing at")
            owner_calls.append(
                {"call": "cancel_order", "at": at.isoformat(), "order_id": event["order_id"]}
            )
            owner.cancel_order(event["order_id"], reason=event["reason"], at=at)
        elif op == "step":
            if at is None:
                raise OrderOwnerError(f"case {name}: step missing at")
            expected_error = event.get("expect_error_contains")
            try:
                step(at, marks, event.get("window_end", False))
            except Exception as exc:
                if expected_error is None or expected_error not in str(exc):
                    raise OrderOwnerError(f"case {name}: step: {exc}") from exc
            else:
                if expected_error is not None:
                    raise OrderOwnerError(f"case {name}: step expected error {expected_error!r}")
        elif op == "run_schedule":
            run_schedule(event)
        elif op == "checkpoint":
            checkpoints[event["label"]] = owner.checkpoint()
        elif op == "restore":
            owner.restore(checkpoints[event["label"]])
        elif op == "assert_snapshot":
            check(owner.snapshot(), event["expect"], "snapshot")
        elif op == "assert_logical_status":
            check(
                owner.logical_status(event["logical_order_id"]), event["expect"], "logical_status"
            )
        elif op == "assert_logical_status_missing":
            try:
                owner.logical_status(event["logical_order_id"])
            except (KeyError, OrderOwnerError):
                pass
            else:
                raise OrderOwnerError(f"case {name}: logical status unexpectedly present")
        elif op == "assert_has_open_order":
            check(owner.has_open_order(event["symbol"]), event["expect"], "has_open_order")
        else:
            raise OrderOwnerError(f"case {name}: unknown event {op!r}")
    expected = case["expect"]
    values = {
        "submitted_commands": session.submitted,
        "cancelled_order_ids": session.cancelled,
        "admissions": admissions,
        "actions": actions,
        "remainders": remainders,
        "fills": fills,
        "delta_calls": planner.delta_calls,
        "owner_calls": owner_calls,
        "reports": delivered,
        "schedule_trace": schedule_trace,
    }
    if "snapshot" in expected:
        values["snapshot"] = owner.snapshot()
    if "logical_statuses" in expected:
        values["logical_statuses"] = {
            key: owner.logical_status(key) for key in expected["logical_statuses"]
        }
    if "has_open_order" in expected:
        values["has_open_order"] = {
            key: owner.has_open_order(key) for key in expected["has_open_order"]
        }
    for key, value in expected.items():
        if key not in values:
            raise OrderOwnerError(f"case {name}: unknown expectation {key}")
        if key == "submitted_commands":
            actual_commands = [command.model_dump(mode="json") for command in session.submitted]
            if actual_commands != value:
                raise OrderOwnerError(
                    f"case {name}: submitted_commands: expected {value!r}, got {actual_commands!r}"
                )
        else:
            check(values[key], value, key)
    records = {
        "schedule_trace": schedule_trace,
        "owner_calls": owner_calls,
        "submitted_commands": [command.model_dump(mode="json") for command in session.submitted],
        "cancelled_order_ids": list(session.cancelled),
        "reports": [report.model_dump(mode="json") for report in delivered],
        "fills": [report.model_dump(mode="json") for report in fills],
    }
    return VectorResult(name, suite_name, records=records)


@dataclass(frozen=True, slots=True)
class _ProbeOwner:
    owner_id: str
    features: tuple[str, ...]
    admitted_gateways: tuple[str, ...]


def _run_compatibility_case(case: Mapping[str, Any], factory: Callable[..., OrderOwner]) -> None:
    config = case["input"]
    checks = config.get("checks", config)
    if isinstance(checks, dict):
        checks = [checks]
    for check in checks:
        target = config.get("target", check.get("target"))
        if target != "owner" and ("owner_features" in check or "admitted_gateways" in check):
            owner = cast(
                OrderOwner,
                _ProbeOwner(
                    check.get("owner_id", "vector-probe"),
                    tuple(check.get("owner_features", ("bar",))),
                    tuple(check.get("admitted_gateways", ("NaiveBarGateway",))),
                ),
            )
        else:
            owner = factory(session=_RecordingSession(), planner=None, policy={})
        expected = check.get("error_contains", case["expect"].get("error_contains", []))
        if isinstance(expected, str):
            expected = [expected]
        try:
            validate_compatibility(
                owner=owner,
                gateway_id=check.get("gateway_id")
                or next(iter(owner.admitted_gateways), "NaiveBarGateway"),
                algo_id=check.get("algo_id", "vector-algo"),
                algo_features=tuple(check.get("algo_features", ("single-physical",))),
                algo_owner_needs=tuple(check.get("algo_owner_needs", ())),
                required_features=tuple(check.get("required_features", ())),
                decision_timing=check.get("decision_timing"),
            )
        except OrderOwnerError as exc:
            if not expected or any(text not in str(exc) for text in expected):
                raise OrderOwnerError(f"case {case['name']}: compatibility: {exc}") from exc
        else:
            supported = (
                target == "owner"
                and set(check.get("algo_owner_needs", ())) <= set(owner.features)
                and (
                    check.get("gateway_id")
                    or next(iter(owner.admitted_gateways), "NaiveBarGateway")
                )
                in owner.admitted_gateways
            )
            if expected and not supported:
                raise OrderOwnerError(
                    f"case {case['name']}: expected compatibility refusal {expected}"
                )
