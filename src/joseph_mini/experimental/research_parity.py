"""Compare independently captured research and actual Batch traces by stage."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from joseph_mini.batch import run_batch
from joseph_mini.batch_config import BatchConfig
from joseph_mini.batch_results import PublishedBatch, read_results
from joseph_mini.decision_host import PARITY_CAPTURE
from joseph_mini.runtime import RuntimeContext

LAYERS = ("inputs", "selection", "clock", "values_state", "signal", "intent")


@dataclass(frozen=True)
class Difference:
    layer: str
    path: tuple[str | int, ...]
    research: Any
    batch: Any


@dataclass(frozen=True)
class ParityReport:
    checked_layers: tuple[str, ...]
    difference: Difference | None


def _difference(left: Any, right: Any, path: tuple[str | int, ...]) -> tuple[Any, ...] | None:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if any(not isinstance(key, str) for key in (*left.keys(), *right.keys())):
            raise ValueError("trace mappings require string keys")
        for key in sorted(left.keys() | right.keys()):
            if key not in left:
                return path + (key,), "<missing>", right[key]
            if key not in right:
                return path + (key,), left[key], "<missing>"
            result = _difference(left[key], right[key], path + (key,))
            if result is not None:
                return result
        return None
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        for index in range(max(len(left), len(right))):
            if index >= len(left):
                return path + (index,), "<missing>", right[index]
            if index >= len(right):
                return path + (index,), left[index], "<missing>"
            result = _difference(left[index], right[index], path + (index,))
            if result is not None:
                return result
        return None
    if type(left) is not type(right) or left != right:
        return path, left, right
    return None


def compare_traces(
    research: Mapping[str, Sequence[Any]],
    batch: Mapping[str, Sequence[Any]],
    *,
    layers: Sequence[str] = LAYERS,
) -> ParityReport:
    """Compare selected stages in canonical order, returning the first divergence.

    Callers explicitly select incomplete coverage. Both sides must supply nonempty
    records for every selected stage; weights and fills are not comparison stages.
    Values and record order compare exactly, with no implicit numeric tolerance.
    """
    selected = tuple(layers)
    if not selected or tuple(layer for layer in LAYERS if layer in selected) != selected:
        raise ValueError("layers must be a nonempty ordered subset of canonical layers")
    checked: list[str] = []
    for layer in selected:
        if layer not in research or layer not in batch:
            raise ValueError(f"missing trace layer: {layer}")
        left, right = research[layer], batch[layer]
        if not left or not right:
            raise ValueError(f"missing trace records: {layer}")
        checked.append(layer)
        result = _difference(left, right, ())
        if result is not None:
            path, research_value, batch_value = result
            return ParityReport(
                tuple(checked), Difference(layer, path, research_value, batch_value)
            )
    return ParityReport(tuple(checked), None)


@dataclass(frozen=True)
class BatchParity:
    report: ParityReport
    batch: PublishedBatch
    captured: tuple[dict[str, Any], ...]
    batch_evidence: dict[str, dict[str, Any]]


def run_batch_parity(
    config: BatchConfig,
    *,
    base_dir: Path,
    research_trace: Mapping[str, Sequence[Any]],
    adapt_batch: Callable[[Sequence[dict[str, Any]]], Mapping[str, Sequence[Any]]],
    layers: Sequence[str] = LAYERS,
    runtime: RuntimeContext | None = None,
    output: Path | None = None,
) -> BatchParity:
    """Run real in-process Batch, capture composed reviews and compare caller traces.

    The adapter defines compatible records for the declared fixture and must not
    synthesize missing Batch evidence. Result includes actual decisions and fills.
    """
    captured: list[dict[str, Any]] = []
    token = PARITY_CAPTURE.set(captured)
    try:
        result = run_batch(config, base_dir=base_dir, runtime=runtime, output=output)
    finally:
        PARITY_CAPTURE.reset(token)
    if result is None and output is not None:
        result = read_results(output)
    if not isinstance(result, PublishedBatch):
        raise TypeError("parity requires a published Batch result")
    if result.run is not None:
        for strategy in result.run.get("strategies", []):
            for item in strategy.get("universe", []):
                receipt = item.get("receipt")
                if isinstance(receipt, dict) and isinstance(receipt.get("selector"), str):
                    captured.append(
                        {
                            "kind": "futures_selection",
                            "strategy_id": strategy.get("id"),
                            "day": item.get("day"),
                            "selection": {receipt["selector"]: item.get("contract")},
                        }
                    )
    if not captured:
        raise ValueError("Batch produced no supported decision or selection trace")
    report = compare_traces(research_trace, adapt_batch(captured), layers=layers)
    evidence = {
        key: {
            "decisions": item.tables["decisions"].to_pylist(),
            "fill_count": item.summary["fill_count"],
        }
        for key, item in result.instances.items()
    }
    return BatchParity(report, result, tuple(captured), evidence)
