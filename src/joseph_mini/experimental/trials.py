"""Append-only research selection trial ledger."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from math import isfinite
from pathlib import Path
from typing import Literal

from joseph_mini.experimental._canonical import identity as _identity
from joseph_mini.experimental._ledger import append_jsonl, locked, read_jsonl
from joseph_mini.experimental.hypothesis import HypothesisError, HypothesisRegistry, _timestamp


def _nonempty(value: object, name: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"invalid {name}")


def _window(value: object) -> None:
    if (
        type(value) is not tuple
        or len(value) != 2
        or any(type(x) is not date for x in value)
        or value[0] > value[1]
    ):
        raise ValueError("invalid window")


@dataclass(frozen=True)
class SelectionTask:
    research_goal: str
    prediction_target: str
    data_scope: str
    holdout_window: tuple[date, date]
    related_history: tuple[str, ...]
    search_space: str
    budget: int

    def __post_init__(self) -> None:
        for name in ("research_goal", "prediction_target", "data_scope", "search_space"):
            _nonempty(getattr(self, name), name)
        _window(self.holdout_window)
        if type(self.related_history) is not tuple:
            raise TypeError("invalid related_history")
        for item in self.related_history:
            _nonempty(item, "related_history")
        if type(self.budget) is not int or self.budget <= 0:
            raise ValueError("invalid budget")

    @property
    def selection_task_id(self) -> str:
        return _identity(
            "sel_",
            {
                name: getattr(self, name)
                for name in (
                    "research_goal",
                    "prediction_target",
                    "data_scope",
                    "holdout_window",
                    "related_history",
                )
            },
        )


@dataclass(frozen=True)
class TrialResult:
    p_value: float | None
    t_stat: float | None
    outcome: str | None


@dataclass(frozen=True)
class Trial:
    hypothesis_id: str
    formula_hash: str
    params_hash: str
    direction: Literal["positive", "negative"]
    window: tuple[date, date]
    horizon: str
    batch: str
    run_id: str
    result: TrialResult | None
    prediction_target: str

    @property
    def p_value(self) -> float | None:
        return self.result.p_value if self.result else None

    @property
    def t_stat(self) -> float | None:
        return self.result.t_stat if self.result else None

    @property
    def outcome(self) -> str | None:
        return self.result.outcome if self.result else None

    def __post_init__(self) -> None:
        if self.t_stat is not None and (
            type(self.t_stat) not in (int, float) or not isfinite(self.t_stat)
        ):
            raise ValueError("invalid t_stat")
        for name in (
            "hypothesis_id",
            "formula_hash",
            "params_hash",
            "horizon",
            "batch",
            "run_id",
            "prediction_target",
        ):
            _nonempty(getattr(self, name), name)
        if self.direction not in ("positive", "negative") or type(self.direction) is not str:
            raise ValueError("invalid direction")
        _window(self.window)
        if self.p_value is not None and (
            type(self.p_value) not in (int, float)
            or not isfinite(self.p_value)
            or not 0 <= self.p_value <= 1
        ):
            raise ValueError("invalid p_value")
        if self.outcome is not None:
            _nonempty(self.outcome, "outcome")

    @property
    def trial_key(self) -> str:
        return _identity(
            "trl_",
            (
                self.hypothesis_id,
                self.formula_hash,
                self.params_hash,
                self.direction,
                self.window,
                self.horizon,
            ),
        )


@dataclass(frozen=True)
class TrialRecord:
    trial: Trial
    trial_key: str
    recorded_at: datetime
    duplicate_of: str | None
    submission_id: str
    completed_by: str | None = None
    completed_at: datetime | None = None


class TrialLedger:
    def __init__(
        self, root: Path, selection_task: SelectionTask, registry: HypothesisRegistry | None
    ):
        self.selection_task = selection_task
        self.registry = registry
        self.root = Path(root) / selection_task.selection_task_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.budget_path = self.root / "budget.jsonl"
        with self._lock():
            if not self.budget_path.exists():
                self._append(
                    self.budget_path,
                    {
                        "budget": selection_task.budget,
                        "reason": "initial",
                        "search_space": selection_task.search_space,
                    },
                )
            elif selection_task.budget < self._budget_locked():
                self._append(
                    self.budget_path,
                    {
                        "budget": self._budget_locked(),
                        "attempted_budget": selection_task.budget,
                        "reason": "lower declaration",
                        "search_space": selection_task.search_space,
                    },
                )

    @contextmanager
    def _lock(self) -> Iterator[None]:
        with locked(self.budget_path, self.root / "trials.jsonl"):
            yield

    @staticmethod
    def _append(path: Path, data: dict[str, object]) -> None:
        append_jsonl(path, data)

    def _history(self) -> list[TrialRecord]:
        with self._lock():
            return self._history_locked()

    def _history_locked(self) -> list[TrialRecord]:
        path = self.root / "trials.jsonl"
        records = []
        for data in read_jsonl(path):
            trial = data["trial"]
            trial["window"] = tuple(date.fromisoformat(d) for d in trial["window"])
            if trial["result"] is not None:
                trial["result"] = TrialResult(**trial["result"])
            records.append(
                TrialRecord(
                    Trial(**trial),
                    data["trial_key"],
                    datetime.fromisoformat(data["recorded_at"]),
                    data["duplicate_of"],
                    data["submission_id"],
                )
            )
        return records

    def record(self, trial: Trial, *, recorded_at: datetime) -> TrialRecord:
        when = _timestamp(recorded_at)
        if (trial.p_value is None) != (trial.t_stat is None):
            raise ValueError(f"incomplete_result:{trial.trial_key}")
        with self._lock():
            records = self._history_locked()
            first = next(
                (r for r in records if r.trial_key == trial.trial_key and r.duplicate_of is None),
                None,
            )
            if (
                first is None
                and sum(r.duplicate_of is None for r in records) >= self._budget_locked()
            ):
                raise ValueError(f"search_budget_exhausted:{self.selection_task.selection_task_id}")
            if self.registry is None:
                raise ValueError(f"hypothesis_not_registered:{trial.hypothesis_id}")
            self.registry.assert_registered_before_scoring(trial.hypothesis_id, scored_at=when)
            registered = next(
                r for r in self.registry.history() if r.record_id == trial.hypothesis_id
            )
            if registered.spec.prediction_target != self.selection_task.prediction_target:
                raise HypothesisError(f"task_target_mismatch:{trial.hypothesis_id}")
            for field in ("direction", "horizon", "prediction_target"):
                if getattr(trial, field) != getattr(registered.spec, field):
                    raise HypothesisError(
                        f"hypothesis_binding_mismatch:{trial.hypothesis_id}:{field}"
                    )
            submission_id = _identity(
                "sub_",
                {
                    "trial_key": trial.trial_key,
                    "batch": trial.batch,
                    "run_id": trial.run_id,
                    "recorded_at": when,
                },
            )
            record = TrialRecord(
                trial, trial.trial_key, when, first.trial_key if first else None, submission_id
            )
            self._append(self.root / "trials.jsonl", asdict(record))
            return record

    def _budget(self) -> int:
        with self._lock():
            return self._budget_locked()

    def _budget_locked(self) -> int:
        entries = read_jsonl(self.budget_path)
        return int(entries[-1]["budget"])

    def raise_budget(self, new_budget: int, reason: str) -> None:
        with self._lock():
            if (
                type(new_budget) is not int
                or new_budget <= self._budget_locked()
                or type(reason) is not str
                or not reason.strip()
            ):
                raise ValueError("invalid budget raise")
            self._append(
                self.budget_path,
                {
                    "budget": new_budget,
                    "reason": reason,
                    "search_space": self.selection_task.search_space,
                },
            )

    def selection_count(self) -> int:
        return sum(r.duplicate_of is None for r in self._history())

    def duplicates(self) -> list[TrialRecord]:
        return [r for r in self._history() if r.duplicate_of is not None]

    def _effective(self) -> list[TrialRecord]:
        records: dict[str, TrialRecord] = {}
        for record in self._history():
            if record.duplicate_of is None:
                records[record.trial_key] = record
                continue
            original = records[record.duplicate_of]
            if original.trial.p_value is None and record.trial.p_value is not None:
                records[record.duplicate_of] = replace(
                    original,
                    trial=replace(original.trial, result=record.trial.result),
                    completed_by=record.submission_id,
                    completed_at=record.recorded_at,
                )
        return list(records.values())

    def test_set(self) -> list[TrialRecord]:
        return [r for r in self._effective() if r.trial.p_value is not None]

    def excluded_from_test(self) -> list[TrialRecord]:
        return [r for r in self._effective() if r.trial.p_value is None]
