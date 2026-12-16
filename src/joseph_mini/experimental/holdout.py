"""Consumer-side discovery controls and one-time holdout confirmation.

Receipt files and the log are writable by the same user. Comparing them detects
inconsistent edits, not a deliberate forgery of both copies.
"""

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Generic, TypeVar

import numpy as np
from numpy.typing import NDArray

from joseph_mini.experimental._canonical import canonical_json, identity
from joseph_mini.experimental._ledger import append_jsonl, atomic_write, locked, read_jsonl
from joseph_mini.experimental.stats import select_survivors
from joseph_mini.experimental.trials import TrialRecord

T = TypeVar("T")


class HoldoutError(ValueError):
    pass


@dataclass(frozen=True)
class FamilySpec:
    research_goal: str
    prediction_target: str
    data_scope: str
    holdout_window: tuple[date, date]
    related_history: tuple[str, ...]

    @property
    def family_id(self) -> str:
        return identity("fam_", asdict(self))


@dataclass(frozen=True)
class Family:
    family_id: str
    spec: FamilySpec
    run_id: str
    defined_at: datetime


@dataclass(frozen=True)
class FrozenManifest:
    family_id: str
    candidates: object
    rules: object
    data_pins: object
    frozen_at: str
    manifest_hash: str
    population_digest: str | None = None
    source_fingerprint: str | None = None


def population_digest(population: Sequence[TrialRecord]) -> str:
    keys = sorted(record.trial_key for record in population)
    return hashlib.sha256(canonical_json(keys).encode()).hexdigest()[:32]


@dataclass(frozen=True)
class Receipt:
    family_id: str
    manifest_hash: str
    run_id: str
    opened_at: str
    confirmation_id: str
    recovered_from_log: bool = False


class HoldoutRegistry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def define(self, spec: FamilySpec, *, run_id: str, defined_at: datetime) -> Family:
        path = self.root / "families.jsonl"
        with locked(path):
            for data in read_jsonl(path):
                if data["family_id"] == spec.family_id:
                    return Family(
                        spec.family_id,
                        spec,
                        data["run_id"],
                        datetime.fromisoformat(data["defined_at"]),
                    )
            family = Family(spec.family_id, spec, run_id, defined_at)
            append_jsonl(path, asdict(family))
            return family

    def _require_defined(self, family_id: str) -> None:
        path = self.root / "families.jsonl"
        with locked(path):
            if not any(data["family_id"] == family_id for data in read_jsonl(path)):
                raise HoldoutError(f"holdout_not_defined:{family_id}")

    def _directory(self, family_id: str) -> Path:
        path = self.root / "families" / family_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def freeze(
        self,
        family_id: str,
        candidates: object,
        rules: object,
        data_pins: object,
        *,
        frozen_at: datetime,
        population: Sequence[TrialRecord] | None = None,
        source_fingerprint: str | None = None,
    ) -> FrozenManifest:
        self._require_defined(family_id)
        directory = self._directory(family_id)
        path = directory / "frozen.json"
        content = {"candidates": candidates, "rules": rules, "data_pins": data_pins}
        pop_digest = population_digest(population) if population is not None else None
        if pop_digest is not None:
            content["population_digest"] = pop_digest
        digest = hashlib.sha256(canonical_json(content).encode()).hexdigest()[:16]
        with locked(directory / "state"):
            if self._receipt_locked(family_id) is not None:
                raise HoldoutError(f"holdout_already_opened:{family_id}")
            if path.exists():
                existing = FrozenManifest(**json.loads(path.read_text(encoding="utf-8")))
                if existing.manifest_hash != digest:
                    raise HoldoutError(f"holdout_already_frozen:{family_id}")
                return existing
            manifest = FrozenManifest(
                family_id,
                candidates,
                rules,
                data_pins,
                frozen_at.isoformat(),
                digest,
                pop_digest,
                source_fingerprint,
            )
            atomic_write(path, asdict(manifest))
            return manifest

    def open(self, family_id: str, *, run_id: str, opened_at: datetime) -> Receipt:
        self._require_defined(family_id)
        directory = self._directory(family_id)
        with locked(directory / "state"):
            existing = self._receipt_locked(family_id)
            path = directory / "frozen.json"
            if not path.exists():
                code = "holdout_state_invalid" if existing else "holdout_not_frozen"
                raise HoldoutError(f"{code}:{family_id}")
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
                content = {key: manifest[key] for key in ("candidates", "rules", "data_pins")}
                if manifest.get("population_digest") is not None:
                    content["population_digest"] = manifest["population_digest"]
                manifest_hash = hashlib.sha256(canonical_json(content).encode()).hexdigest()[:16]
                if manifest["family_id"] != family_id or manifest["manifest_hash"] != manifest_hash:
                    raise ValueError("hash mismatch")
            except (ValueError, KeyError, TypeError) as exc:
                raise HoldoutError(f"holdout_manifest_tampered:{family_id}") from exc
            if existing is not None:
                if existing.family_id != family_id or existing.manifest_hash != manifest_hash:
                    raise HoldoutError(f"holdout_receipt_mismatch:{family_id}")
                return existing
            when = opened_at.isoformat()
            fields = {
                "family_id": family_id,
                "manifest_hash": manifest_hash,
                "opened_at": when,
                "run_id": run_id,
            }
            result = Receipt(family_id, manifest_hash, run_id, when, identity("cfm_", fields))
            log = self.root / "receipts.jsonl"
            with locked(log):
                append_jsonl(log, asdict(result))
            atomic_write(directory / "receipt.json", asdict(result))
            return result

    def replay(self, family_id: str, population: Sequence[TrialRecord]) -> list[TrialRecord]:
        self._require_defined(family_id)
        directory = self._directory(family_id)
        with locked(directory / "state"):
            path = directory / "frozen.json"
            if not path.exists():
                raise HoldoutError(f"holdout_not_frozen:{family_id}")
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("population_digest") != population_digest(population):
                raise HoldoutError(f"population_mismatch:{family_id}")
            content = {
                key: manifest[key]
                for key in ("candidates", "rules", "data_pins", "population_digest")
            }
            digest = hashlib.sha256(canonical_json(content).encode()).hexdigest()[:16]
            if manifest.get("family_id") != family_id or manifest.get("manifest_hash") != digest:
                raise HoldoutError(f"holdout_manifest_tampered:{family_id}")
            return select_survivors(population, **manifest["rules"])

    def _validate_receipt(self, family_id: str, data: object) -> Receipt:
        try:
            if not isinstance(data, dict):
                raise TypeError("invalid receipt")
            receipt = Receipt(**data)
            fields = {
                key: data[key] for key in ("family_id", "manifest_hash", "opened_at", "run_id")
            }
            if (
                any(type(value) is not str for value in fields.values())
                or receipt.family_id != family_id
                or receipt.confirmation_id != identity("cfm_", fields)
                or receipt.recovered_from_log is not False
            ):
                raise ValueError("invalid receipt")
            return receipt
        except (ValueError, KeyError, TypeError) as exc:
            raise HoldoutError(f"holdout_receipt_mismatch:{family_id}") from exc

    def _receipt_locked(self, family_id: str) -> Receipt | None:
        path = self.root / "families" / family_id / "receipt.json"
        stored = None
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                raise HoldoutError(f"holdout_receipt_mismatch:{family_id}") from exc
            stored = self._validate_receipt(family_id, data)
        log = self.root / "receipts.jsonl"
        with locked(log):
            entries = [entry for entry in read_jsonl(log) if entry.get("family_id") == family_id]
            if not entries:
                if stored is not None:
                    raise HoldoutError(f"holdout_receipt_mismatch:{family_id}")
                return None
            receipt = self._validate_receipt(family_id, entries[0])
            if (stored is not None and stored != receipt) or any(
                self._validate_receipt(family_id, entry) != receipt for entry in entries[1:]
            ):
                raise HoldoutError(f"holdout_receipt_mismatch:{family_id}")
            if stored is not None:
                return stored
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(path, asdict(receipt))
            return replace(receipt, recovered_from_log=True)

    def receipt(self, family_id: str) -> Receipt | None:
        directory = self.root / "families" / family_id
        if not directory.exists():
            return None
        with locked(directory / "state"):
            return self._receipt_locked(family_id)


class ScopedCache:
    def __init__(self, root: Path, *, namespace: str):
        self.root = Path(root) / hashlib.sha256(namespace.encode()).hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / hashlib.sha256(key.encode()).hexdigest()

    def put(self, key: str, value: bytes) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self._path(key).write_bytes(value)

    def get(self, key: str) -> bytes | None:
        path = self._path(key)
        return path.read_bytes() if path.exists() else None


def confirmation_namespace(family_id: str) -> str:
    return f"{family_id}:confirmation"


@dataclass(frozen=True)
class FetchReceipt:
    requested: tuple[date, date]
    served: tuple[date, date]
    clipped: bool


class DiscoveryView(Generic[T]):
    def __init__(
        self,
        registry: HoldoutRegistry,
        family: Family,
        fetch: Callable[[date, date], T],
        *,
        cache_dir: Path,
    ):
        self.registry = registry
        self.family = family
        self._fetch = fetch
        self.cache = ScopedCache(cache_dir, namespace=f"{family.family_id}:discovery")

    def fetch(self, start: date, end: date) -> tuple[T, FetchReceipt]:
        boundary = self.family.spec.holdout_window[0]
        if start >= boundary:
            raise HoldoutError(f"holdout_window_locked:{self.family.family_id}")
        served_end = min(end, boundary - timedelta(days=1))
        return self._fetch(start, served_end), FetchReceipt(
            (start, end), (start, served_end), served_end != end
        )


def drop_cross_boundary_labels(
    dates: Sequence[date], horizons: Sequence[date | timedelta], holdout_start: date
) -> tuple[NDArray[np.bool_], int]:
    if len(dates) != len(horizons):
        raise ValueError("inputs must be aligned")
    mask = np.array(
        [
            (h if isinstance(h, date) else d + h) < holdout_start
            for d, h in zip(dates, horizons, strict=True)
        ],
        dtype=np.bool_,
    )
    return mask, int((~mask).sum())
