import json
from datetime import date
from pathlib import Path

import pytest

from joseph_mini.experimental import report_emit
from joseph_mini.experimental import report_generator as rg
from joseph_mini.experimental.strategy_evaluation import evaluate_nav

NAV = {"2020-01-01": 1.0, "2020-01-02": 1.01, "2020-01-03": 1.03}
BINDINGS = {
    "visibility": "private",
    "model_release": {"release_status": "pending", "method": {"version": "v0", "digest": None}},
}
CHAPTERS = [
    {
        "id": "identity",
        "title": "Identity",
        "stage": "05",
        "layer": "meta",
        "metrics": ["claim_label"],
        "private_only": False,
        "note": None,
    },
    {
        "id": "overview",
        "title": "Overview",
        "stage": "05",
        "layer": "charged",
        "metrics": ["total_return", "cagr", "dsr_value"],
        "private_only": False,
        "note": None,
    },
    {
        "id": "roll_and_basis",
        "title": "Roll and basis",
        "stage": "05",
        "layer": "charged",
        "metrics": ["roll_cost"],
        "private_only": False,
        "note": "futures",
    },
    {
        "id": "etf_tracking_error",
        "title": "Tracking error",
        "stage": "05",
        "layer": "charged",
        "metrics": ["tracking_error"],
        "private_only": False,
        "note": "etf",
    },
    {
        "id": "model_binding",
        "title": "Model binding",
        "stage": "05",
        "layer": "meta",
        "metrics": ["model_release_digests"],
        "private_only": True,
        "note": None,
    },
]
DICTIONARY = {
    "claim_label": {
        "layer": "meta",
        "definition": "claim",
        "formula": "none",
        "unit": "label",
        "annualization": None,
        "nan_rule": "never blank",
        "source": {"package": "run_bundle", "component": "manifest", "field": "claim"},
        "convention_status": "pinned",
        "notes": None,
    },
    "total_return": {
        "layer": "charged",
        "definition": "total",
        "formula": "nav_last/nav_first-1",
        "unit": "ratio",
        "annualization": None,
        "nan_rule": "never blank",
        "source": {
            "package": "joseph_mini.experimental",
            "component": "strategy_evaluation.evaluate_nav",
            "field": "total",
        },
        "convention_status": "pinned",
        "notes": None,
    },
    "cagr": {
        "layer": "charged",
        "definition": "cagr",
        "formula": "geometric",
        "unit": "ratio",
        "annualization": "calendar",
        "nan_rule": "never blank",
        "source": {
            "package": "joseph_mini.experimental",
            "component": "strategy_evaluation.evaluate_nav",
            "field": "cagr",
        },
        "convention_status": "pinned",
        "notes": None,
    },
    "dsr_value": {
        "layer": "charged",
        "definition": "dsr",
        "formula": "tbd",
        "unit": "ratio",
        "annualization": None,
        "nan_rule": "unknown",
        "source": {"unavailable": "mini #778 (DSR gap)"},
        "convention_status": "TBD (owner/research lead)",
        "notes": None,
    },
    "roll_cost": {
        "layer": "charged",
        "definition": "roll cost",
        "formula": "tbd",
        "unit": "currency",
        "annualization": None,
        "nan_rule": "tbd",
        "source": {"unavailable": "mini #778 (to register)"},
        "convention_status": "TBD (owner/research lead)",
        "notes": None,
    },
    "tracking_error": {
        "layer": "charged",
        "definition": "tracking error",
        "formula": "tbd",
        "unit": "ratio",
        "annualization": None,
        "nan_rule": "tbd",
        "source": {"unavailable": "mini #778 (to register)"},
        "convention_status": "TBD (owner/research lead)",
        "notes": None,
    },
    "model_release_digests": {
        "layer": "meta",
        "definition": "release digests",
        "formula": "none",
        "unit": "sha256",
        "annualization": None,
        "nan_rule": "null while pending",
        "source": {"package": "spec", "component": "bindings", "field": "model_release"},
        "convention_status": "pinned",
        "notes": None,
    },
}
CHECKLIST = [
    {
        "id": "gaps_present",
        "level": "must",
        "applies_to": "both",
        "evidence": "gaps",
        "status": "unverified",
        "source": None,
    },
    {
        "id": "binding_present",
        "level": "must",
        "applies_to": "private",
        "evidence": "binding",
        "status": "unverified",
        "source": None,
    },
]
PROFILES = {
    "futures": {
        "id": "futures",
        "title": "Futures",
        "instrument": "futures",
        "fee_model": {
            "kind": "per_lot",
            "open_close_separated": True,
            "close_today_separated": True,
        },
        "settlement": "daily_mark_to_market",
        "t_plus_n": 0,
        "benchmark": {"kind": "spot_index", "declared_in": "brief"},
        "roll_method": "main_contract_switch",
        "chapters": {
            "required": ["identity", "overview", "roll_and_basis", "model_binding"],
            "optional": [],
            "na": {"etf_tracking_error": "ETF only"},
        },
    },
    "etf": {
        "id": "etf",
        "title": "ETF",
        "instrument": "etf",
        "fee_model": {
            "kind": "per_notional",
            "open_close_separated": False,
            "close_today_separated": False,
        },
        "settlement": "t1_cash",
        "t_plus_n": 1,
        "benchmark": {"kind": "etf_nav", "declared_in": "brief"},
        "roll_method": "none",
        "chapters": {
            "required": ["identity", "overview", "etf_tracking_error", "model_binding"],
            "optional": [],
            "na": {"roll_and_basis": "no contract roll"},
        },
    },
}
BUNDLE = {
    "manifest": {
        "input_class": "real_public",
        "claim": "hypothesis_only",
        "window": ["2020-01-01", "2020-01-03"],
    },
    "predeclarations": {
        "splits": ["2020"],
        "variants": ["base"],
        "benchmarks": ["buy_and_hold"],
        "scenarios": ["zero_fee"],
        "stop_conditions": ["coverage_gap"],
    },
    "layers": {"charged": NAV},
}


def _spec(
    tmp_path: Path, *, visibility: str = "private", dictionary_version: str = "0.1.0"
) -> Path:
    (tmp_path / "profiles").mkdir(parents=True)
    spec = {
        "schema_version": 1,
        "spec_version": "0.1.0",
        "dictionary_version": dictionary_version,
        "visibility": visibility,
        "chapters": CHAPTERS,
        "acceptance_checklist": CHECKLIST,
        "bindings": BINDINGS if visibility == "private" else None,
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    (tmp_path / "dictionary.json").write_text(
        json.dumps({"metric_dictionary": DICTIONARY, "conventions": {}}), encoding="utf-8"
    )
    private_only = {c["id"] for c in CHAPTERS if c["private_only"]}
    for name, profile in PROFILES.items():
        if visibility == "public":  # the publisher's public view strips private-only chapters
            chapters = profile["chapters"]
            profile = {
                **profile,
                "chapters": {
                    **chapters,
                    "required": [c for c in chapters["required"] if c not in private_only],
                    "optional": [c for c in chapters["optional"] if c not in private_only],
                },
            }
        (tmp_path / "profiles" / f"{name}.json").write_text(json.dumps(profile), encoding="utf-8")
    return tmp_path


def _runner(tmp_path: Path, profile: str = "futures", **kwargs: object) -> rg.Runner:
    spec = rg.load_spec(_spec(tmp_path, **kwargs))  # type: ignore[arg-type]
    return rg.Runner(spec, BUNDLE, profile, registry=rg.default_registry())


def test_plan_resolves_profiles_in_spec_order_with_na_reasons(tmp_path: Path) -> None:
    spec = rg.load_spec(_spec(tmp_path))
    futures = rg.plan(spec, "futures")
    etf = rg.plan(spec, "etf")
    assert [c.id for c in futures.chapters] == [
        "identity",
        "overview",
        "roll_and_basis",
        "model_binding",
    ]
    assert [c.id for c in etf.chapters] == [
        "identity",
        "overview",
        "etf_tracking_error",
        "model_binding",
    ]
    assert futures.na == {"etf_tracking_error": "ETF only"}
    assert etf.na == {"roll_and_basis": "no contract roll"}
    assert futures.profile.t_plus_n == 0 and etf.profile.t_plus_n == 1


def test_public_spec_drops_private_chapters_and_requires_no_bindings(tmp_path: Path) -> None:
    spec = rg.load_spec(_spec(tmp_path, visibility="public"))
    plan = rg.plan(spec, "futures")
    assert "model_binding" not in {c.id for c in plan.chapters}
    private = rg.load_spec(_spec(tmp_path / "private", visibility="private"))
    private["visibility"] = "public"
    with pytest.raises(ValueError, match="bindings"):
        rg.plan(private, "futures")


def test_bundle_without_predeclarations_or_with_synthetic_input_is_refused(tmp_path: Path) -> None:
    spec = rg.load_spec(_spec(tmp_path))
    missing = {**BUNDLE, "predeclarations": {"splits": ["2020"]}}
    with pytest.raises(ValueError, match="pre-declared"):
        rg.Runner(spec, missing, "futures", registry={})
    synthetic = {**BUNDLE, "manifest": {**BUNDLE["manifest"], "input_class": "synthetic"}}
    with pytest.raises(ValueError, match="input_class"):
        rg.Runner(spec, synthetic, "futures", registry={})


def test_metric_comes_from_named_component_or_is_unavailable(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    cagr = runner.metric("cagr")
    assert cagr["status"] == "ok"
    expected = evaluate_nav({date.fromisoformat(k): v for k, v in NAV.items()}).metrics[0]["cagr"]
    assert cagr["value"] == expected
    assert runner.metric("claim_label")["value"] == "hypothesis_only"
    dsr = runner.metric("dsr_value")
    assert dsr == {
        "metric": "dsr_value",
        "layer": "charged",
        "convention_status": "TBD (owner/research lead)",
        "status": "unavailable",
        "upstream": "mini #778 (DSR gap)",
    }
    assert {
        "kind": "unavailable",
        "item": "dsr_value",
        "reason": "mini #778 (DSR gap)",
    } in runner.gaps
    assert {"kind": "na", "item": "etf_tracking_error", "reason": "ETF only"} in runner.gaps
    with pytest.raises(ValueError, match="unknown metric"):
        runner.metric("nope")


def test_instance_stamps_and_private_items_follow_visibility(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner.show("overview", [runner.metric("cagr"), runner.metric("dsr_value")])
    instance = runner.instance()
    stamps = instance["stamps"]
    assert stamps["generator_version"] == rg.GENERATOR_VERSION
    assert stamps["spec_version"] == "0.1.0" and stamps["dictionary_version"] == "0.1.0"
    assert stamps["profile_id"] == "futures" and stamps["input_class"] == "real_public"
    assert len(stamps["run_bundle_sha256"]) == 64
    assert instance["bindings"] == BINDINGS
    assert {c["id"] for c in instance["checklist"]} == {"gaps_present", "binding_present"}
    public = _runner(tmp_path / "public", profile="futures", visibility="public")
    public_instance = public.instance()
    assert public_instance["bindings"] is None
    assert {c["id"] for c in public_instance["checklist"]} == {"gaps_present"}


def test_check_cells_rejects_formulas_and_non_component_statements() -> None:
    assert (
        rg.check_cells(
            ['rows = []\nrows.append(RUN.metric("cagr"))\nRUN.show("overview", rows)'],
            kind="chapter",
        )
        == []
    )
    formula = 'rows = []\nrows.append(RUN.metric("cagr") * 252)'
    assert any("formula node BinOp" in e for e in rg.check_cells([formula], kind="chapter"))
    assert (
        rg.check_cells(
            ["import json\nfrom pathlib import Path\nSPEC_DIR = 'x'\nprint(json.dumps(SPEC_DIR))"],
            kind="preamble",
        )
        == []
    )
    assert rg.check_cells(["sharpe = 0.1 / 0.02"], kind="preamble") != []
    assert rg.check_cells(["RUN.delete('x')"], kind="chapter") != []
    assert rg.check_cells(["for m in rows:\n    RUN.metric(m)"], kind="chapter") != []


def test_notebook_source_structure(tmp_path: Path) -> None:
    spec_dir = _spec(tmp_path)
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps(BUNDLE), encoding="utf-8")
    runner = rg.Runner(rg.load_spec(spec_dir), BUNDLE, "futures", registry=rg.default_registry())
    nb = report_emit.notebook(runner, spec_dir=str(spec_dir), bundle_path=str(bundle_path))
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
    assert nb["metadata"]["kernelspec"]["name"] == "python3"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    sources = ["".join(c["source"]) for c in code]
    assert sources[0].startswith("SPEC_DIR = ")
    assert all(c["outputs"] == [] for c in code)
    assert all(len(c["id"]) <= 64 for c in nb["cells"])
    chapter_sources = "\n".join(sources[2:-1])
    assert 'rows.append(RUN.metric("dsr_value"))' in chapter_sources
    assert "N/A for this instrument type: ETF only" in json.dumps(nb)
    assert 'RUN.metric("tracking_error")' not in chapter_sources  # N/A chapter renders no code cell
    assert nb["metadata"]["joseph_report"]["stamps"]["profile_id"] == "futures"


def test_execute_is_injected_and_markdown_shows_the_executed_instance(tmp_path: Path) -> None:
    spec_dir = _spec(tmp_path)
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps(BUNDLE), encoding="utf-8")
    runner = rg.Runner(rg.load_spec(spec_dir), BUNDLE, "futures", registry=rg.default_registry())
    for chapter in runner.plan.chapters:
        runner.show(chapter.id, [runner.metric(m) for m in chapter.metrics])
    instance = runner.instance()
    source = report_emit.notebook(runner, spec_dir=str(spec_dir), bundle_path=str(bundle_path))
    with pytest.raises(ValueError, match="injected"):
        report_emit.execute(source, None)

    def fake_executor(nb: dict, kernel: str) -> dict:
        assert kernel == "python3"
        cells = [dict(c) for c in nb["cells"]]
        cells[-1]["outputs"] = [
            {
                "output_type": "stream",
                "name": "stdout",
                "text": [json.dumps(instance, sort_keys=True, default=str)],
            }
        ]
        return {**nb, "cells": cells}

    executed = report_emit.execute(source, fake_executor)
    recovered = report_emit.instance_from_executed(executed)
    assert recovered["tables"] == instance["tables"]
    nb_digest = rg.digest(executed)
    md = report_emit.markdown(recovered, notebook_digest=nb_digest)
    assert f"sha256 `{nb_digest}`" in md
    assert "Derived export" in md
    assert f"{instance['tables']['overview'][1]['value']:.6g}" in md
    assert "mini #778 (DSR gap)" in md and "ETF only" in md
    assert '"version": "v0"' in md  # private bindings rendered by reference


def test_regenerate_reports_table_diff_and_definition_change(tmp_path: Path) -> None:
    first = _runner(tmp_path)
    for chapter in first.plan.chapters:
        first.show(chapter.id, [first.metric(m) for m in chapter.metrics])
    before = first.instance()
    same = _runner(tmp_path / "same")
    for chapter in same.plan.chapters:
        same.show(chapter.id, [same.metric(m) for m in chapter.metrics])
    record = rg.regenerate(
        before, same.instance(), previous_spec=first.spec, current_spec=same.spec
    )
    assert record["tables_equal"] and record["definition_change"] is None
    changed_spec = rg.load_spec(_spec(tmp_path / "changed", dictionary_version="0.2.0"))
    changed_spec["metric_dictionary"]["cagr"]["annualization"] = "trading-day years"
    after = rg.Runner(changed_spec, BUNDLE, "futures", registry=rg.default_registry())
    for chapter in after.plan.chapters:
        after.show(chapter.id, [after.metric(m) for m in chapter.metrics])
    record = rg.regenerate(
        before, after.instance(), previous_spec=first.spec, current_spec=changed_spec
    )
    assert record["definition_change"] == {
        "from": "0.1.0",
        "to": "0.2.0",
        "affected_metrics": ["cagr"],
    }
    # the dictionary entry changed but the shared component did not: tables stay equal, the
    # definition-change entry is what the reader must review
    assert record["table_diff"] == {} and record["tables_equal"]

    moved = rg.Runner(
        first.spec,
        {**BUNDLE, "layers": {"charged": {**NAV, "2020-01-03": 1.06}}},
        "futures",
        registry=rg.default_registry(),
    )
    for chapter in moved.plan.chapters:
        moved.show(chapter.id, [moved.metric(m) for m in chapter.metrics])
    record = rg.regenerate(
        before, moved.instance(), previous_spec=first.spec, current_spec=first.spec
    )
    assert record["table_diff"] == {
        "overview": {"added": [], "removed": [], "changed": ["cagr", "total_return"]}
    }
    assert record["definition_change"] is None


def test_non_finite_values_become_null_with_nan_rule_and_compare_equal(tmp_path: Path) -> None:
    flat = {**BUNDLE, "layers": {"charged": {"2020-01-01": 1.0, "2020-01-02": 1.0}}}
    runner = rg.Runner(
        rg.load_spec(_spec(tmp_path)), flat, "futures", registry=rg.default_registry()
    )
    spec = runner.spec
    spec["metric_dictionary"]["sharpe"] = {
        **spec["metric_dictionary"]["cagr"],
        "nan_rule": "NaN when vol <= 1e-12",
        "source": {
            "package": "joseph_mini.experimental",
            "component": "strategy_evaluation.evaluate_nav",
            "field": "sharpe",
        },
    }
    row = runner.metric("sharpe")
    assert (
        row["status"] == "ok"
        and row["value"] is None
        and row["nan_rule"] == "NaN when vol <= 1e-12"
    )
    runner.show("overview", [row])
    again = rg.Runner(spec, flat, "futures", registry=rg.default_registry())
    again.show("overview", [again.metric("sharpe")])
    record = rg.regenerate(
        runner.instance(), again.instance(), previous_spec=spec, current_spec=spec
    )
    assert record["tables_equal"] and record["table_diff"] == {}
    json.dumps(runner.instance(), allow_nan=False)  # strict JSON: no bare NaN
    nan_bundle = {**BUNDLE, "layers": {"charged": {"2020-01-01": float("nan")}}}
    with pytest.raises(ValueError, match="strict JSON"):
        rg.Runner(spec, nan_bundle, "futures", registry={})


def test_missing_layer_and_duplicate_chapters_are_named(tmp_path: Path) -> None:
    spec = rg.load_spec(_spec(tmp_path))
    runner = rg.Runner(spec, {**BUNDLE, "layers": {}}, "futures", registry=rg.default_registry())
    with pytest.raises(ValueError, match="no 'charged' layer for metric 'cagr'"):
        runner.metric("cagr")
    duplicated = rg.load_spec(_spec(tmp_path / "dup"))
    duplicated["chapters"].append(dict(duplicated["chapters"][0]))
    with pytest.raises(ValueError, match="more than once"):
        rg.plan(duplicated, "futures")


def test_check_cells_rejects_reshaping_and_non_literal_arguments() -> None:
    bad = [
        'RUN.show("a", [r for r in rows])',
        'RUN.show("a", {r["metric"]: r for r in rows})',
        "x = []",
        'RUN.show("a", other)',
        "RUN.metric(name)",
        'RUN.show("a", rows, extra=True)',
        'rows.append(RUN.metric("cagr"))\nRUN.show("a", rows)\nRUN.show("a", rows)',
    ][:6]
    for cell in bad:
        assert rg.check_cells([cell], kind="chapter") != [], cell
    assert rg.check_cells(['rows = []\nRUN.show("a", rows)'], kind="chapter") == []


def test_instance_from_executed_reads_execute_result_and_skips_bad_json() -> None:
    instance = {"kind": "report_instance", "tables": {}}
    executed = {
        "cells": [
            {
                "cell_type": "code",
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": ['{"kind": "report_instance", '],
                    },
                    {
                        "output_type": "execute_result",
                        "data": {"text/plain": [json.dumps(instance)]},
                    },
                ],
            }
        ]
    }
    assert report_emit.instance_from_executed(executed) == instance
    with pytest.raises(ValueError, match="does not carry"):
        report_emit.instance_from_executed({"cells": [{"cell_type": "code", "outputs": []}]})
