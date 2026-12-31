"""Spec-driven strategy account report: plan chapters, call only named components, emit artefacts.

The report spec is data owned by its publisher: ordered chapters, a metric dictionary whose
entries name the component that produces each metric, instrument profiles that vary the mechanism
by instrument type, an acceptance checklist and optional bindings. This module validates only what
planning needs and never computes a metric: a chapter cell calls the component its dictionary
entry names, a metric whose component is unavailable becomes an ``unavailable`` row naming the
upstream, and a generated cell that contains a metric formula fails :func:`check_cells`. Notebook
execution is injected, so the package imports no notebook tooling.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._canonical import canonical_json, value_for_json

GENERATOR_VERSION = "0.1.0"
DATA_PACKAGES = ("run_bundle", "spec")
PREDECLARATIONS = ("splits", "variants", "benchmarks", "scenarios", "stop_conditions")
INPUT_CLASSES = ("real_public", "real_private")
CHAPTER_CALLS = ("metric", "show", "na")

Component = Callable[..., Mapping[str, Any]]
Registry = Mapping[str, Component]


def digest(value: Any) -> str:
    """SHA-256 over the experimental canonical JSON (strict: non-finite floats are refused)."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _finite(value: Any) -> Any:
    """Map non-finite floats to None so rows compare equal and stay valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass(frozen=True)
class Chapter:
    id: str
    title: str
    stage: str
    layer: str
    metrics: tuple[str, ...]
    private_only: bool
    note: str | None


@dataclass(frozen=True)
class Profile:
    id: str
    title: str
    instrument: str
    fee_model: Mapping[str, Any]
    settlement: str
    t_plus_n: int
    benchmark: Mapping[str, Any]
    roll_method: str
    required: tuple[Chapter, ...]
    optional: tuple[Chapter, ...]
    na: Mapping[str, str]


@dataclass(frozen=True)
class Plan:
    profile: Profile
    chapters: tuple[Chapter, ...]
    na: Mapping[str, str]


def load_spec(directory: str | Path) -> dict[str, Any]:
    """Load ``spec.json``, ``dictionary.json`` and ``profiles/*.json`` into one spec mapping."""
    directory = Path(directory)
    spec: dict[str, Any] = json.loads((directory / "spec.json").read_text(encoding="utf-8"))
    dictionary = json.loads((directory / "dictionary.json").read_text(encoding="utf-8"))
    spec["metric_dictionary"] = dictionary["metric_dictionary"]
    spec["conventions"] = dictionary.get("conventions", {})
    spec["profiles"] = {}
    for path in sorted((directory / "profiles").glob("*.json")):
        profile = json.loads(path.read_text(encoding="utf-8"))
        if "id" not in profile:
            raise ValueError(f"{path}: profile without an id")
        if profile["id"] in spec["profiles"]:
            raise ValueError(f"{path}: duplicate profile id '{profile['id']}'")
        spec["profiles"][profile["id"]] = profile
    return spec


def _chapter(raw: Mapping[str, Any]) -> Chapter:
    return Chapter(
        id=str(raw["id"]),
        title=str(raw["title"]),
        stage=str(raw["stage"]),
        layer=str(raw["layer"]),
        metrics=tuple(str(m) for m in raw["metrics"]),
        private_only=bool(raw["private_only"]),
        note=None if raw.get("note") is None else str(raw["note"]),
    )


def _check_planning_needs(spec: Mapping[str, Any], profile_id: str) -> None:
    for key in (
        "spec_version",
        "dictionary_version",
        "visibility",
        "chapters",
        "metric_dictionary",
    ):
        if key not in spec:
            raise ValueError(f"spec lacks '{key}'")
    if profile_id not in spec["profiles"]:
        raise ValueError(f"unknown profile '{profile_id}'")
    chapter_ids = [str(c["id"]) for c in spec["chapters"]]
    duplicates = sorted({c for c in chapter_ids if chapter_ids.count(c) > 1})
    if duplicates:
        raise ValueError(f"spec declares chapters more than once: {duplicates}")
    visibility = spec["visibility"]
    if visibility not in ("private", "public"):
        raise ValueError(f"unknown visibility '{visibility}'")
    if visibility == "private" and spec.get("bindings") is None:
        raise ValueError(
            "a private spec carries bindings; a public spec sets visibility to 'public'"
        )
    if visibility == "public" and spec.get("bindings") is not None:
        raise ValueError("a public spec carries no bindings")


def plan(spec: Mapping[str, Any], profile_id: str) -> Plan:
    """Resolve a profile into the chapter set it renders, in spec order, with its N/A reasons."""
    _check_planning_needs(spec, profile_id)
    profile = spec["profiles"][profile_id]
    by_id = {c["id"]: _chapter(c) for c in spec["chapters"]}
    applicable = set(by_id)
    if spec["visibility"] == "public":
        applicable -= {c_id for c_id, c in by_id.items() if c.private_only}
    assigned: list[str] = []
    for section in ("required", "optional"):
        for chapter_id in profile["chapters"][section]:
            if chapter_id not in applicable:
                raise ValueError(
                    f"profile '{profile_id}' assigns unknown or private-only chapter '{chapter_id}'"
                )
            assigned.append(chapter_id)
    na = {str(k): str(v) for k, v in profile["chapters"]["na"].items()}
    for chapter_id in na:
        if chapter_id not in applicable:
            raise ValueError(f"profile '{profile_id}' marks unknown chapter '{chapter_id}' N/A")
    duplicates = sorted({c for c in [*assigned, *na] if [*assigned, *na].count(c) > 1})
    if duplicates:
        raise ValueError(f"profile '{profile_id}' assigns chapters more than once: {duplicates}")
    missing = sorted(applicable - set(assigned) - set(na))
    if missing:
        raise ValueError(f"profile '{profile_id}' leaves chapters unassigned: {missing}")
    order = [c["id"] for c in spec["chapters"]]
    required = tuple(by_id[c] for c in profile["chapters"]["required"])
    optional = tuple(by_id[c] for c in profile["chapters"]["optional"])
    chapters = tuple(sorted((*required, *optional), key=lambda c: order.index(c.id)))
    resolved = Profile(
        id=profile_id,
        title=str(profile["title"]),
        instrument=str(profile["instrument"]),
        fee_model=dict(profile["fee_model"]),
        settlement=str(profile["settlement"]),
        t_plus_n=int(profile["t_plus_n"]),
        benchmark=dict(profile["benchmark"]),
        roll_method=str(profile["roll_method"]),
        required=required,
        optional=optional,
        na=na,
    )
    return Plan(profile=resolved, chapters=chapters, na=na)


def check_bundle(bundle: Mapping[str, Any]) -> None:
    """Refuse a bundle without pre-declarations or with a non-real input class."""
    declared = bundle.get("predeclarations")
    if not isinstance(declared, Mapping):
        raise TypeError("run bundle predeclarations must be a mapping")
    missing = [key for key in PREDECLARATIONS if not declared.get(key)]
    if missing:
        raise ValueError(f"run bundle lacks pre-declared {missing}")
    input_class = (bundle.get("manifest") or {}).get("input_class")
    if input_class not in INPUT_CLASSES:
        raise ValueError(
            f"run bundle input_class must be one of {INPUT_CLASSES}; got {input_class!r}"
        )
    try:
        value_for_json(bundle)
    except (TypeError, ValueError) as error:
        raise ValueError(f"run bundle is not strict JSON: {error}") from None


def default_registry() -> dict[str, Component]:
    """Mini's own shared components keyed as ``<package>.<module>.<function>``; each returns a field mapping."""
    from datetime import date

    from .strategy_evaluation import evaluate_nav

    def nav_metrics(nav: Any, **_: Any) -> Mapping[str, Any]:
        series = (
            nav
            if not isinstance(nav, Mapping)
            else {date.fromisoformat(k) if isinstance(k, str) else k: v for k, v in nav.items()}
        )
        return dict(evaluate_nav(series).metrics[0])

    return {"joseph_mini.experimental.strategy_evaluation.evaluate_nav": nav_metrics}


def _data_lookup(
    package: str,
    component: str,
    field_name: str,
    spec: Mapping[str, Any],
    bundle: Mapping[str, Any],
) -> Any:
    if package == "run_bundle":
        return (bundle.get(component) or {}).get(field_name)
    return (spec.get(component) or {}).get(field_name)


@dataclass
class Runner:
    """Execute a plan against a run bundle: every metric comes from a named component or is unavailable."""

    spec: Mapping[str, Any]
    bundle: Mapping[str, Any]
    profile_id: str
    registry: Registry
    plan: Plan = field(init=False)
    tables: dict[str, list[dict[str, Any]]] = field(init=False, default_factory=dict)
    gaps: list[dict[str, str]] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        check_bundle(self.bundle)
        self.plan = plan(self.spec, self.profile_id)
        for chapter_id, reason in self.plan.na.items():
            self.gaps.append({"kind": "na", "item": chapter_id, "reason": reason})

    def metric(self, name: str) -> dict[str, Any]:
        entry = self.spec["metric_dictionary"].get(name)
        if entry is None:
            raise ValueError(f"unknown metric '{name}'")
        source = entry["source"]
        base = {
            "metric": name,
            "layer": entry["layer"],
            "convention_status": entry["convention_status"],
        }
        if "unavailable" in source:
            row = {**base, "status": "unavailable", "upstream": str(source["unavailable"])}
            self.gaps.append({"kind": "unavailable", "item": name, "reason": row["upstream"]})
            return row
        package, component, field_name = (
            str(source["package"]),
            str(source["component"]),
            str(source["field"]),
        )
        if package in DATA_PACKAGES:
            value = _data_lookup(package, component, field_name, self.spec, self.bundle)
        else:
            fn = self.registry.get(f"{package}.{component}")
            if fn is None:
                raise ValueError(f"no component registered for {package}.{component}")
            layer = entry["layer"]
            nav = (self.bundle.get("layers") or {}).get(layer)
            if nav is None:
                raise ValueError(f"run bundle carries no '{layer}' layer for metric '{name}'")
            value = fn(nav=nav)[field_name]
        row = {**base, "status": "ok", "value": _finite(value), "unit": entry["unit"]}
        if isinstance(value, float) and not math.isfinite(value):
            row["nan_rule"] = str(entry.get("nan_rule", ""))
        return row

    def show(self, chapter_id: str, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        self.tables[chapter_id] = [dict(r) for r in rows]
        return self.tables[chapter_id]

    def na(self, chapter_id: str) -> dict[str, str]:
        reason = self.plan.na.get(chapter_id)
        if reason is None:
            raise ValueError(f"chapter '{chapter_id}' is not N/A for profile '{self.profile_id}'")
        return {"chapter": chapter_id, "reason": reason}

    def stamps(self) -> dict[str, Any]:
        manifest = self.bundle.get("manifest") or {}
        return {
            "generator_version": GENERATOR_VERSION,
            "spec_version": self.spec["spec_version"],
            "dictionary_version": self.spec["dictionary_version"],
            "profile_id": self.profile_id,
            "run_bundle_sha256": digest(self.bundle),
            "input_class": manifest.get("input_class"),
            "claim": manifest.get("claim"),
        }

    def instance(self) -> dict[str, Any]:
        visibility = self.spec["visibility"]
        checklist = [
            {
                "id": i["id"],
                "level": i["level"],
                "applies_to": i["applies_to"],
                "status": i["status"],
            }
            for i in self.spec.get("acceptance_checklist", [])
            if visibility == "private" or i["applies_to"] != "private"
        ]
        return {
            "kind": "report_instance",
            "stamps": self.stamps(),
            "profile": {
                "id": self.plan.profile.id,
                "title": self.plan.profile.title,
                "instrument": self.plan.profile.instrument,
                "fee_model": dict(self.plan.profile.fee_model),
                "settlement": self.plan.profile.settlement,
                "t_plus_n": self.plan.profile.t_plus_n,
                "benchmark": dict(self.plan.profile.benchmark),
                "roll_method": self.plan.profile.roll_method,
            },
            "chapters": [
                {"id": c.id, "title": c.title, "layer": c.layer} for c in self.plan.chapters
            ],
            "tables": {k: list(v) for k, v in self.tables.items()},
            "gaps": list(self.gaps),
            "checklist": checklist,
            "bindings": dict(self.spec["bindings"]) if self.spec.get("bindings") else None,
        }


# --- generated cells ---------------------------------------------------------------------------

FORMULA_NODES = (
    ast.BinOp,
    ast.UnaryOp,
    ast.AugAssign,
    ast.Compare,
    ast.BoolOp,
    ast.IfExp,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _reject_formulas(tree: ast.AST) -> list[str]:
    return [
        f"node {type(node).__name__} at line {node.lineno}"
        for node in ast.walk(tree)
        if isinstance(node, FORMULA_NODES)
    ]


def _run_call(stmt: ast.stmt) -> ast.Call | None:
    """Return the call when ``stmt`` is a bare ``RUN.<attr>(...)`` or ``rows.append(RUN.<attr>(...))`` expression."""
    if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
        return None
    call = stmt.value
    func = call.func
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "RUN"
    ):
        return call
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "rows"
        and func.attr == "append"
        and len(call.args) == 1
    ):
        arg = call.args[0]
        if (
            isinstance(arg, ast.Call)
            and isinstance(arg.func, ast.Attribute)
            and isinstance(arg.func.value, ast.Name)
            and arg.func.value.id == "RUN"
        ):
            return arg
    return None


def _name_arg(call: ast.Call, index: int, name: str) -> bool:
    arg = call.args[index] if len(call.args) > index else None
    return isinstance(arg, ast.Name) and arg.id == name


def _literal_arg(call: ast.Call, index: int) -> bool:
    arg = call.args[index] if len(call.args) > index else None
    return isinstance(arg, ast.Constant) and isinstance(arg.value, str)


def _well_formed(call: ast.Call) -> bool:
    """``RUN.metric("<name>")``, ``RUN.na("<id>")`` or ``RUN.show("<id>", rows)`` with no keywords."""
    func = call.func
    if not (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "RUN"
    ):
        return False
    if call.keywords:
        return False
    if func.attr in ("metric", "na"):
        return len(call.args) == 1 and _literal_arg(call, 0)
    if func.attr == "show":
        return len(call.args) == 2 and _literal_arg(call, 0) and _name_arg(call, 1, "rows")
    return False


def _allowed_statement(stmt: ast.stmt, allowed_calls: Sequence[str]) -> list[str]:
    if (
        isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.List)
        and not stmt.value.elts
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == "rows"
    ):
        return []
    call = _run_call(stmt)
    func = call.func if call else None
    if (
        call is not None
        and isinstance(func, ast.Attribute)
        and func.attr in allowed_calls
        and _well_formed(call)
    ):
        return []
    return [f"statement {type(stmt).__name__} at line {stmt.lineno} is not a component call"]


def check_cells(cells: Sequence[str], *, kind: str) -> list[str]:
    """Return violations: a generated cell may only call components; a metric formula is a defect."""
    allowed = ("load",) if kind == "preamble" else CHAPTER_CALLS
    errors: list[str] = []
    for index, source in enumerate(cells):
        tree = ast.parse(source)
        errors.extend(f"cell {index}: formula {v}" for v in _reject_formulas(tree))
        for stmt in tree.body:
            if kind == "preamble":
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    continue
                if isinstance(stmt, ast.Assign) and isinstance(
                    stmt.value, (ast.Call, ast.Constant)
                ):
                    continue
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                    continue
                errors.append(
                    f"cell {index}: statement {type(stmt).__name__} at line {stmt.lineno} is not an import, constant or call"
                )
                continue
            errors.extend(f"cell {index}: {v}" for v in _allowed_statement(stmt, allowed))
    return errors


def parameters_cell(spec_dir: str, bundle_path: str, profile_id: str) -> str:
    return f"SPEC_DIR = {spec_dir!r}\nBUNDLE_PATH = {bundle_path!r}\nPROFILE = {profile_id!r}"


def preamble_cell() -> str:
    return (
        "import json\n"
        "from pathlib import Path\n"
        "from joseph_mini.experimental import report_generator as rg\n"
        "\n"
        "SPEC = rg.load_spec(SPEC_DIR)\n"
        "BUNDLE = json.loads(Path(BUNDLE_PATH).read_text(encoding='utf-8'))\n"
        "RUN = rg.Runner(SPEC, BUNDLE, PROFILE, registry=rg.default_registry())"
    )


def instance_cell() -> str:
    return "INSTANCE = RUN.instance()\nprint(json.dumps(INSTANCE, sort_keys=True, default=str))"


def chapter_cells(runner: Runner) -> list[str]:
    """One cell per planned chapter: an empty rows list, one ``RUN.metric`` call per metric, one ``RUN.show``."""
    cells: list[str] = []
    for chapter in runner.plan.chapters:
        lines = ["rows = []"]
        lines.extend(f'rows.append(RUN.metric("{name}"))' for name in chapter.metrics)
        lines.append(f'RUN.show("{chapter.id}", rows)')
        cells.append("\n".join(lines))
    return cells


# --- regeneration ------------------------------------------------------------------------------


def _table_diff(previous: Mapping[str, Any], current: Mapping[str, Any]) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    chapters = sorted({*previous.get("tables", {}), *current.get("tables", {})})
    for chapter in chapters:
        before = {r["metric"]: r for r in previous.get("tables", {}).get(chapter, [])}
        after = {r["metric"]: r for r in current.get("tables", {}).get(chapter, [])}
        added = sorted(set(after) - set(before))
        removed = sorted(set(before) - set(after))
        changed = sorted(m for m in set(before) & set(after) if before[m] != after[m])
        if added or removed or changed:
            diff[chapter] = {"added": added, "removed": removed, "changed": changed}
    return diff


def _definition_change(
    previous_spec: Mapping[str, Any], current_spec: Mapping[str, Any]
) -> dict[str, Any] | None:
    before, after = previous_spec.get("dictionary_version"), current_spec.get("dictionary_version")
    if before == after:
        return None
    old, new = previous_spec.get("metric_dictionary", {}), current_spec.get("metric_dictionary", {})
    affected = sorted(m for m in {*old, *new} if old.get(m) != new.get(m))
    return {"from": before, "to": after, "affected_metrics": affected}


def regenerate(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
    *,
    previous_spec: Mapping[str, Any],
    current_spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare a regenerated instance with its predecessor; the caller keeps the prior report."""
    return {
        "kind": "regeneration_record",
        "previous_stamps": previous.get("stamps"),
        "current_stamps": current.get("stamps"),
        "table_diff": _table_diff(previous, current),
        "tables_equal": not _table_diff(previous, current),
        "definition_change": _definition_change(previous_spec, current_spec),
    }
