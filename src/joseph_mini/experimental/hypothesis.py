"""Content-addressed, append-only research hypothesis registry."""

from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from joseph_mini.experimental._canonical import identity
from joseph_mini.experimental._ledger import LedgerTruncated, append_jsonl, locked, read_jsonl

__all__ = [
    "HypothesisId",
    "HypothesisRecord",
    "HypothesisRegistry",
    "HypothesisSpec",
    "LedgerTruncated",
    "ScoringEvent",
]

HypothesisId = str


class HypothesisError(ValueError):
    pass


def _timestamp(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True)
class HypothesisSpec:
    mechanism: str
    field_semantics: tuple[str, ...]
    direction: Literal["positive", "negative"]
    prediction_target: str
    horizon: str
    baseline: str
    failure_criteria: tuple[str, ...]
    evidence_requirements: tuple[str, ...]

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            normalized: str | tuple[str, ...]
            tuple_fields = ("field_semantics", "failure_criteria", "evidence_requirements")
            if field.name not in tuple_fields and type(value) is str:
                normalized = " ".join(value.split())
                if not normalized:
                    raise ValueError(f"empty field: {field.name}")
            elif field.name in tuple_fields and type(value) is tuple:
                if not value or not all(type(item) is str and item.strip() for item in value):
                    raise ValueError(f"empty field: {field.name}")
                normalized = tuple(" ".join(item.split()) for item in value)
            else:
                raise TypeError(f"invalid field: {field.name}")
            object.__setattr__(self, field.name, normalized)
        if self.direction not in ("positive", "negative"):
            raise ValueError("invalid direction")

    @property
    def hypothesis_id(self) -> HypothesisId:
        return identity("cnt_", asdict(self))


@dataclass(frozen=True)
class HypothesisRecord:
    record_id: HypothesisId
    content_id: str
    spec: HypothesisSpec
    version: int
    registered_at: datetime
    parent: HypothesisId | None

    @property
    def hypothesis_id(self) -> HypothesisId:
        return self.record_id


@dataclass(frozen=True)
class ScoringEvent:
    hypothesis_id: HypothesisId
    scored_at: datetime


class HypothesisRegistry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def history(self) -> list[HypothesisRecord]:
        path = self.root / "hypotheses.jsonl"
        with locked(path):
            return self._history()

    def _history(self) -> list[HypothesisRecord]:
        path = self.root / "hypotheses.jsonl"
        result = []
        for data in read_jsonl(path):
            spec = data["spec"]
            for name in ("field_semantics", "failure_criteria", "evidence_requirements"):
                spec[name] = tuple(spec[name])
            result.append(
                HypothesisRecord(
                    data["record_id"],
                    data["content_id"],
                    HypothesisSpec(**spec),
                    data["version"],
                    datetime.fromisoformat(data["registered_at"]),
                    data["parent"],
                )
            )
        return result

    def register(
        self, spec: HypothesisSpec, *, registered_at: datetime, parent: HypothesisId | None = None
    ) -> HypothesisRecord:
        with locked(self.root / "hypotheses.jsonl"):
            return self._register(spec, registered_at=registered_at, parent=parent)

    def _register(
        self, spec: HypothesisSpec, *, registered_at: datetime, parent: HypothesisId | None
    ) -> HypothesisRecord:
        records = self._history()
        version = 1
        if parent is not None:
            previous = next((r for r in records if r.record_id == parent), None)
            if previous is None:
                raise ValueError(f"hypothesis_not_registered:{parent}")
            if previous.content_id == spec.hypothesis_id:
                raise ValueError(f"hypothesis_revision_unchanged:{parent}")
            version = previous.version + 1
        record_id = identity("hyp_", {"spec": asdict(spec), "parent": parent, "version": version})
        for record in records:
            if record.record_id == record_id:
                return record
        record = HypothesisRecord(
            record_id, spec.hypothesis_id, spec, version, _timestamp(registered_at), parent
        )
        data = asdict(record)
        data["registered_at"] = record.registered_at.isoformat()
        append_jsonl(self.root / "hypotheses.jsonl", data)
        return record

    def revise(
        self, parent_id: HypothesisId, spec: HypothesisSpec, *, registered_at: datetime
    ) -> HypothesisRecord:
        return self.register(spec, registered_at=registered_at, parent=parent_id)

    def record_scoring(self, hypothesis_id: HypothesisId, *, scored_at: datetime) -> ScoringEvent:
        with locked(self.root / "hypotheses.jsonl", self.root / "scoring.jsonl"):
            return self._record_scoring(hypothesis_id, scored_at=scored_at)

    def assert_registered_before_scoring(
        self, hypothesis_id: HypothesisId, scored_at: datetime
    ) -> None:
        with locked(self.root / "hypotheses.jsonl"):
            self._assert_registered_before_scoring(hypothesis_id, scored_at)

    def _assert_registered_before_scoring(
        self, hypothesis_id: HypothesisId, scored_at: datetime
    ) -> datetime:
        record = next((r for r in self._history() if r.hypothesis_id == hypothesis_id), None)
        if record is None:
            raise ValueError(f"hypothesis_not_registered:{hypothesis_id}")
        when = _timestamp(scored_at)
        if when < record.registered_at:
            raise ValueError(f"hypothesis_registered_after_scoring:{hypothesis_id}")
        return when

    def _record_scoring(self, hypothesis_id: HypothesisId, *, scored_at: datetime) -> ScoringEvent:
        when = self._assert_registered_before_scoring(hypothesis_id, scored_at)
        event = ScoringEvent(hypothesis_id, when)
        append_jsonl(
            self.root / "scoring.jsonl",
            {"hypothesis_id": hypothesis_id, "scored_at": when.isoformat()},
        )
        return event
