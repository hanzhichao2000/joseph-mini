"""Daily replay scheduler guards and call trace for direct, security and weight routes."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "src" / "joseph_mini"
REPLAY_ATTRS = {"replay_batch_day", "replay_target_day"}
PURE_ADAPTER_MODULES = {
    "daily_securities.py",
    "weight_types.py",
    "futures_plan.py",
    "futures_inputs.py",
    "futures_targets.py",
    "batch_weight_decisions.py",
}
ADAPTER_MODULES = PURE_ADAPTER_MODULES | {"batch_weight_replay.py"}
DAY_ENGINE_MODULE = "joseph_mini.trading.day_engine"
ALLOWED_SCHEDULER_ATTRS = {"run_day", "unfinished_contracts"}


def _replay_call_violations(source: str, module: str) -> list[str]:
    if module in {"batch_replay.py", "trading/day_engine.py"}:
        return []
    tree = ast.parse(source, filename=module)
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in REPLAY_ATTRS:
                violations.append(f"{module}:{node.lineno}:{node.func.attr}")
            elif isinstance(node.func, ast.Name) and node.func.id in REPLAY_ATTRS:
                violations.append(f"{module}:{node.lineno}:{node.func.id}")
    return violations


def _adapter_engine_violations(source: str, module: str) -> list[str]:
    if module not in ADAPTER_MODULES:
        return []
    tree = ast.parse(source, filename=module)
    violations = []
    engine_names = {"TradingDayEngine"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == DAY_ENGINE_MODULE or alias.name.startswith(
                    f"{DAY_ENGINE_MODULE}."
                ):
                    violations.append(f"{module}:{node.lineno}:import {alias.name}")
                    engine_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module == DAY_ENGINE_MODULE:
                for alias in node.names:
                    if alias.name == "TradingDayEngine":
                        violations.append(f"{module}:{node.lineno}:import TradingDayEngine")
                        engine_names.add(alias.asname or alias.name)
            elif node.module in {"joseph_mini.trading", "joseph_mini"}:
                for alias in node.names:
                    if alias.name == "day_engine":
                        violations.append(f"{module}:{node.lineno}:import day_engine")
                        engine_names.add(alias.asname or alias.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in engine_names:
            violations.append(f"{module}:{node.lineno}:{node.id} reference")
        elif isinstance(node, ast.Attribute) and node.attr in {"engine", "_engine"}:
            violations.append(f"{module}:{node.lineno}:.{node.attr} access")
        elif isinstance(node, ast.Attribute) and node.attr == "TradingDayEngine":
            violations.append(f"{module}:{node.lineno}:TradingDayEngine reference")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            if node.args.vararg is not None:
                args.append(node.args.vararg)
            if node.args.kwarg is not None:
                args.append(node.args.kwarg)
            for arg in args:
                if arg.arg in {"engine", "scheduler"}:
                    violations.append(f"{module}:{node.lineno}:{arg.arg} parameter")
                if arg.annotation is not None:
                    for name in ast.walk(arg.annotation):
                        if isinstance(name, ast.Name) and name.id in {
                            "TradingDayEngine",
                            "ReplayScheduler",
                            "Engine",
                        }:
                            violations.append(f"{module}:{node.lineno}:{name.id} parameter type")
    return violations


def _pure_adapter_scheduler_violations(source: str, module: str) -> list[str]:
    if module not in PURE_ADAPTER_MODULES:
        return []
    tree = ast.parse(source, filename=module)
    violations = []
    scheduler_names = {"ReplayScheduler", "create_replay_engine", "run_day"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "joseph_mini.batch_replay":
                    violations.append(f"{module}:{node.lineno}:import batch_replay")
                    scheduler_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "joseph_mini.batch_replay":
            for alias in node.names:
                if alias.name in {"ReplayScheduler", "create_replay_engine"}:
                    violations.append(f"{module}:{node.lineno}:import {alias.name}")
                    scheduler_names.add(alias.asname or alias.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in scheduler_names:
            violations.append(f"{module}:{node.lineno}:{node.id}")
        elif isinstance(node, ast.Attribute) and node.attr == "run_day":
            violations.append(f"{module}:{node.lineno}:.run_day")
    return violations


def _driver_scheduler_violations(source: str, module: str) -> list[str]:
    if module != "batch_weight_replay.py":
        return []
    tree = ast.parse(source, filename=module)
    violations = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "scheduler"
            and node.attr not in ALLOWED_SCHEDULER_ATTRS
        ):
            violations.append(f"{module}:{node.lineno}:scheduler.{node.attr}")
        if isinstance(node, ast.Attribute) and node.attr in {"engine", "_engine"}:
            violations.append(f"{module}:{node.lineno}:.{node.attr} access")
    for cls in (
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == "BatchDayPlanner"
    ):
        for node in ast.walk(cls):
            if isinstance(node, ast.Name) and node.id in {"scheduler", "engine"}:
                violations.append(f"{module}:{node.lineno}:planner reference to {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in {
                "engine",
                "_engine",
                "run_day",
                *REPLAY_ATTRS,
            }:
                violations.append(f"{module}:{node.lineno}:planner .{node.attr}")
    return violations


def test_only_the_daily_scheduler_calls_the_engine_day_replay():
    for path in SOURCE_ROOT.rglob("*.py"):
        module = path.relative_to(SOURCE_ROOT).as_posix()
        assert not _replay_call_violations(path.read_text(), module), path


def test_retired_weight_replay_has_no_production_entry():
    assert not (SOURCE_ROOT / "weights.py").exists()
    for path in SOURCE_ROOT.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert node.module not in ("joseph_mini.weights", "weights"), path
                if node.module in ("joseph_mini", None):
                    assert all(alias.name != "weights" for alias in node.names), path
            elif isinstance(node, ast.Import):
                assert all(alias.name != "joseph_mini.weights" for alias in node.names), path
            elif isinstance(node, ast.ClassDef):
                assert node.name != "WeightReplay", path


def test_asset_adapters_do_not_import_or_construct_the_engine():
    for path in SOURCE_ROOT.rglob("*.py"):
        module = path.relative_to(SOURCE_ROOT).as_posix()
        source = path.read_text()
        assert not _adapter_engine_violations(source, module), path
        assert not _pure_adapter_scheduler_violations(source, module), path
        assert not _driver_scheduler_violations(source, module), path


@pytest.mark.parametrize("method", sorted(REPLAY_ATTRS))
def test_guard_detects_a_planted_parallel_replay_path(method: str):
    source = f"def leaked(engine, day):\n    engine.{method}(trading_date=day)\n"
    assert _replay_call_violations(source, "daily_securities.py")
    assert _replay_call_violations(source, "futures_plan.py")
    assert not _replay_call_violations(source, "batch_replay.py")


@pytest.mark.parametrize(
    "source",
    [
        (
            "from joseph_mini.trading.day_engine import TradingDayEngine as Book\n"
            "def leak():\n    return Book\n"
        ),
        (
            "from joseph_mini.trading import day_engine as de\n"
            "def leak():\n    return de.TradingDayEngine\n"
        ),
        (
            "import joseph_mini.trading.day_engine as de\n"
            "def leak():\n    return de.TradingDayEngine\n"
        ),
        "from joseph_mini.batch_replay import ReplayScheduler as S\ndef leak():\n    return S\n",
    ],
)
def test_guard_detects_aliased_engine_imports(source: str):
    if "ReplayScheduler" in source:
        assert _pure_adapter_scheduler_violations(source, "daily_securities.py")
    else:
        assert _adapter_engine_violations(source, "daily_securities.py")
    assert not _adapter_engine_violations(source, "batch_replay.py")


def test_guard_detects_engine_or_scheduler_parameters_in_adapters():
    plain = "def leak(scheduler):\n    return scheduler.run_day(None)\n"
    assert _adapter_engine_violations(plain, "daily_securities.py")
    assert _pure_adapter_scheduler_violations(plain, "daily_securities.py")
    typed = (
        "from joseph_mini.batch_replay import ReplayScheduler\n"
        "def leak(book: ReplayScheduler):\n    return book.run_day(None)\n"
    )
    assert _adapter_engine_violations(typed, "futures_plan.py")
    assert _pure_adapter_scheduler_violations(typed, "futures_plan.py")


def test_guard_detects_scheduler_engine_access_but_allows_read_only_state():
    leaked = "def drive(scheduler):\n    return scheduler.engine.unfinished_contracts\n"
    assert _driver_scheduler_violations(leaked, "batch_weight_replay.py")
    allowed = (
        "def drive(scheduler, request):\n"
        "    state = scheduler.unfinished_contracts\n"
        "    return scheduler.run_day(request), state\n"
    )
    assert not _driver_scheduler_violations(allowed, "batch_weight_replay.py")
    planner_leak = (
        "class BatchDayPlanner:\n"
        "    def plan(self, scheduler):\n"
        "        return scheduler.run_day(None)\n"
    )
    assert _driver_scheduler_violations(planner_leak, "batch_weight_replay.py")
    assert not _adapter_engine_violations(allowed, "batch_replay.py")


def _direct_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from joseph_mini.batch import run_batch
    from joseph_mini.batch_config import load_config

    fixture = ROOT / "examples" / "batch-fixture"
    monkeypatch.syspath_prepend(str(fixture))
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(fixture / "rows.json"))
    xdg = tmp_path / "xdg-direct"
    marker = xdg / "joseph" / ".env"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
    marker.chmod(0o600)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    base = tmp_path / "direct-work"
    base.mkdir()
    config = load_config(fixture / "config.yaml", start="2025-01-02", end="2025-01-03")
    run_batch(config, base_dir=base, output=tmp_path / "direct")


def _weight_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_batch_weights import env_builder, rows

    from joseph_mini.batch import run_batch
    from joseph_mini.batch_config import load_config

    work = tmp_path / "weight-env"
    work.mkdir()
    build = env_builder(work, monkeypatch)
    config_path = build(rows())
    base = tmp_path / "weight-work"
    base.mkdir()
    run_batch(
        load_config(config_path, start="2025-01-02", end="2025-01-03"),
        base_dir=base,
        output=tmp_path / "weight",
    )


def _security_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from joseph_dal import CapabilityDeclaration
    from test_batch_weights import env_builder, local, rows
    from test_daily_securities import DAYS, SYMBOL, DailyETF

    from joseph_mini.batch import run_batch
    from joseph_mini.batch_config import load_config

    work = tmp_path / "security-env"
    work.mkdir()
    build = env_builder(work, monkeypatch)
    import batch_fixture

    provider = batch_fixture.FixtureProvider
    monkeypatch.setattr(
        provider,
        "capabilities",
        (
            *provider.capabilities,
            CapabilityDeclaration(
                capability_id="spot-bar",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    monkeypatch.setattr(
        provider,
        "validate_daily_universe",
        staticmethod(lambda config: [item["symbol"] for item in config["universe"]] == [SYMBOL]),
        raising=False,
    )
    monkeypatch.setitem(batch_fixture.STRATEGIES, "DailyETF", DailyETF)
    sample = rows()
    data = {
        "trading-calendar": sample["trading-calendar"],
        "execution-costs": [
            {**row, "symbol": SYMBOL, "rate": 0.0, "multiplier": 1.0}
            for row in sample["execution-costs"]
            if row["symbol"] == "CFFEX.IF2502"
        ],
        "spot-bar": [
            {
                "day": day,
                "subject": SYMBOL,
                "symbol": SYMBOL,
                "asset_type": "ETF",
                "timestamp": local(day, "21:00"),
                "known_at": local(day, "21:00"),
                "close": price,
                "volume": 1000,
                "tradable": True,
                "split": 1,
                "dividend": 0,
            }
            for day, price in zip(DAYS, (10, 10, 10, 20), strict=True)
        ],
    }
    inputs = dict(data)
    path = build(inputs, sources={key: ["fixture"] for key in inputs})
    config = yaml.safe_load(path.read_text())
    config.update(
        start=DAYS[0],
        end=DAYS[-1],
        plugins=["batch_fixture"],
        universe=[{"symbol": SYMBOL, "name": "Synthetic ETF"}],
        accounts=[{"id": "main", "initial_capital": 1000}],
        trading_gateway={
            "klass": "NaiveBarGateway",
            "params": {
                "participation": 1.0,
                "fill_timing": "same_close",
                "bar_class": "daily",
            },
        },
    )
    config["strategies"][0].update(klass="DailyETF", params={"weight": 1.0})
    config["portfolios"][0]["klass"] = "EqualNotional"
    path.write_text(yaml.safe_dump(config))
    base = tmp_path / "security-work"
    base.mkdir()
    run_batch(
        load_config(path, start=DAYS[0], end=DAYS[-1]),
        base_dir=base,
        output=tmp_path / "security",
    )


@pytest.mark.parametrize(
    ("route", "runner", "mode"),
    [
        ("direct", _direct_output, "direct"),
        ("weight", _weight_output, "weight"),
        ("security", _security_output, "security"),
    ],
)
def test_all_daily_routes_use_the_same_scheduler_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    runner: Any,
    mode: str,
) -> None:
    from joseph_mini.batch_replay import EngineDay, ReplayScheduler

    seen: list[EngineDay] = []
    original = ReplayScheduler.run_day

    def spy(self: ReplayScheduler, day: EngineDay) -> Any:
        seen.append(day)
        return original(self, day)

    monkeypatch.setattr(ReplayScheduler, "run_day", spy)
    target = tmp_path / route
    target.mkdir()
    runner(target, monkeypatch)
    assert seen, route
    if mode == "security":
        assert all(day.funded and not day.next_open and not day.next_close for day in seen)
    elif mode == "weight":
        assert all(not day.funded and day.decision_views is not None for day in seen)
    else:
        assert all(not day.funded and day.decision_views is None for day in seen)


def test_execution_input_binding_changes_fail_before_replay():
    from joseph_mini.batch_providers import BatchError
    from joseph_mini.batch_replay import ExecutionInputGuard

    guard = ExecutionInputGuard(("minute", "source-a", 5))
    guard.check(("minute", "source-a", 5))
    with pytest.raises(BatchError, match="execution input binding changed"):
        guard.check(("minute", "source-b", 5))
    with pytest.raises(BatchError, match="execution input binding changed"):
        guard.check(("daily", "source-a", 5))


def test_missing_daily_execution_admission_is_unknown():
    from types import SimpleNamespace

    from joseph_mini.batch_weight_replay import _execution_input_binding
    from joseph_mini.capabilities import FUTURE_BAR

    planner = SimpleNamespace(
        security=None,
        daily_close=True,
        daily_open=False,
        declaration=SimpleNamespace(clock="signal"),
        config=SimpleNamespace(dal=SimpleNamespace(sources={FUTURE_BAR: ["fixture"]})),
        inputs=SimpleNamespace(minute_interval=5, admitted={}, windows={}),
    )
    assert _execution_input_binding(planner)[0] is None


def test_replacing_an_admission_object_is_not_itself_a_binding_change():
    from types import SimpleNamespace

    from joseph_mini.batch_replay import ExecutionInputGuard
    from joseph_mini.batch_weight_replay import _execution_input_binding
    from joseph_mini.capabilities import FUTURE_BAR

    planner = SimpleNamespace(
        security=None,
        daily_close=True,
        daily_open=False,
        declaration=SimpleNamespace(clock="signal"),
        config=SimpleNamespace(dal=SimpleNamespace(sources={FUTURE_BAR: ["fixture"]})),
        inputs=SimpleNamespace(minute_interval=5, admitted={FUTURE_BAR: object()}, windows={}),
    )
    guard = ExecutionInputGuard(_execution_input_binding(planner))
    planner.inputs.admitted[FUTURE_BAR] = object()
    guard.check(_execution_input_binding(planner))


def test_mixed_memory_execution_scope_is_unknown():
    from datetime import UTC, date, datetime
    from types import SimpleNamespace

    from joseph_dal import CapabilityDeclaration, CoverageCell, admit_memory

    from joseph_mini.batch_weight_replay import _execution_input_binding
    from joseph_mini.capabilities import FUTURE_BAR_MINUTE

    day = date(2025, 1, 2)
    cells = {
        CoverageCell(FUTURE_BAR_MINUTE, day, "IF", 1),
        CoverageCell(FUTURE_BAR_MINUTE, day, "IF", 5),
    }

    class Memory:
        provider_id = "memory"
        availability = "assumed_session_close"
        declaration = CapabilityDeclaration(
            capability_id=FUTURE_BAR_MINUTE,
            source="synthetic",
            schema_version="1",
            history_mode="by_date",
        )

        def rows(self, demand):
            stamp = datetime(2025, 1, 2, 7, tzinfo=UTC)
            for cell in cells:
                yield cell, stamp, {"symbol": "IF", "interval": cell.interval}

    admitted = admit_memory(cells, Memory())
    planner = SimpleNamespace(
        security=None,
        daily_close=False,
        daily_open=False,
        declaration=SimpleNamespace(clock="signal"),
        config=SimpleNamespace(dal=SimpleNamespace(sources={FUTURE_BAR_MINUTE: ["memory"]})),
        inputs=SimpleNamespace(
            minute_interval=1, admitted={FUTURE_BAR_MINUTE: admitted}, windows={}
        ),
    )
    assert _execution_input_binding(planner)[0] is None


def test_missing_minute_execution_admission_is_unknown():
    from types import SimpleNamespace

    from joseph_mini.batch_weight_replay import _execution_input_binding
    from joseph_mini.capabilities import FUTURE_BAR_MINUTE

    planner = SimpleNamespace(
        security=None,
        daily_close=False,
        daily_open=False,
        declaration=SimpleNamespace(clock="signal"),
        config=SimpleNamespace(dal=SimpleNamespace(sources={FUTURE_BAR_MINUTE: ["fixture"]})),
        inputs=SimpleNamespace(minute_interval=5, admitted={}, windows={}),
    )
    assert _execution_input_binding(planner)[0] is None


def test_missing_security_execution_admission_is_unknown():
    from types import SimpleNamespace

    from joseph_mini.batch_weight_replay import _execution_input_binding

    planner = SimpleNamespace(
        security=object(),
        daily_close=True,
        daily_open=False,
        declaration=SimpleNamespace(clock="spot-bar"),
        config=SimpleNamespace(dal=SimpleNamespace(sources={"spot-bar": ["fixture"]})),
        inputs=SimpleNamespace(minute_interval=5, admitted={}, windows={}, cells={}),
    )
    assert _execution_input_binding(planner)[0] is None


def test_same_class_readmitted_memory_batch_keeps_compatible_binding():
    from datetime import UTC, date, datetime
    from types import SimpleNamespace

    from joseph_dal import CapabilityDeclaration, CoverageCell, admit_memory

    from joseph_mini.batch_replay import ExecutionInputGuard
    from joseph_mini.batch_weight_replay import _execution_input_binding
    from joseph_mini.capabilities import FUTURE_BAR_MINUTE

    cell = CoverageCell(FUTURE_BAR_MINUTE, date(2025, 1, 2), "IF", 5)

    class Memory:
        provider_id = "memory"
        availability = "assumed_session_close"
        declaration = CapabilityDeclaration(
            capability_id=FUTURE_BAR_MINUTE,
            source="synthetic",
            schema_version="1",
            history_mode="by_date",
        )

        def __init__(self, price):
            self.price = price

        def rows(self, demand):
            stamp = datetime(2025, 1, 2, 7, tzinfo=UTC)
            yield cell, stamp, {"symbol": "IF", "interval": 5, "close": self.price}

    first = admit_memory({cell}, Memory(10))
    second = admit_memory({cell}, Memory(11))
    planner = SimpleNamespace(
        security=None,
        daily_close=False,
        daily_open=False,
        uses_selector=False,
        config=SimpleNamespace(dal=SimpleNamespace(sources={FUTURE_BAR_MINUTE: ["memory"]})),
        inputs=SimpleNamespace(
            minute_interval=5,
            admitted={FUTURE_BAR_MINUTE: first},
            windows={},
            cells={FUTURE_BAR_MINUTE: {cell}},
        ),
    )
    initial = _execution_input_binding(planner)
    assert initial[0] == "minute"
    guard = ExecutionInputGuard(initial)
    planner.inputs.admitted[FUTURE_BAR_MINUTE] = second
    guard.check(_execution_input_binding(planner))


def test_unknown_open_session_does_not_fail_on_later_proven_class():
    from joseph_mini.batch_replay import ExecutionInputGuard

    guard = ExecutionInputGuard((None, 5))
    guard.check(("minute", 5))


def test_unknown_session_validates_a_later_observed_class():
    from joseph_mini.batch_providers import BatchError
    from joseph_mini.batch_replay import ExecutionInputGuard

    def reject_minute(bar_class):
        if bar_class == "minute":
            raise BatchError("invalid trading gateway execution")

    guard = ExecutionInputGuard((None, 5), validate_class=reject_minute)
    with pytest.raises(BatchError, match="invalid trading gateway execution"):
        guard.check(("minute", 5))


def test_scheduler_forwards_settled_callback() -> None:
    from datetime import date, datetime
    from typing import cast

    from joseph_mini.batch_replay import Engine, EngineDay, ReplayDay, ReplayScheduler

    class RecordingEngine:
        def replay_batch_day(self, **kwargs: Any) -> Any:
            assert kwargs["on_settled"] is callback
            assert kwargs["post_settlement_decision_times"] == [stamp]
            return sentinel

    stamp = datetime(2026, 1, 2, 16)
    sentinel = object()

    def callback(account: Any) -> None:
        pass

    plan = ReplayDay((), {}, {}, {}, stamp)
    request = EngineDay(
        trading_date=date(2026, 1, 2),
        plan=plan,
        finalize=False,
        on_settled=callback,
        post_settlement_decision_times=[stamp],
    )
    assert ReplayScheduler(cast(Engine, RecordingEngine()), {}, {}).run_day(request) is sentinel
