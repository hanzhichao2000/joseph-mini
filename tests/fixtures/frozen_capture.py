"""Read frozen capture bytes; locator hashes do not authenticate the packet."""

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path


def capture_namespace(value: str) -> str:
    """Validate an externally supplied identifier without inferring it from the packet."""
    if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9]{0,31}", value):
        raise ValueError("invalid capture namespace")
    return value


@dataclass(frozen=True)
class Capture:
    receipt: bytes
    settlement: bytes
    margin: bytes
    receipt_hash: str
    settlement_hash: str
    margin_hash: str
    decisions: bytes
    mapping: bytes
    physical: bytes
    settlement_daily: bytes
    margin_rules: bytes
    metadata: bytes
    namespace: str = "example"


def _read_file(directory, name, limit=None):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("capture entry is not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read() if limit is None else stream.read(limit + 1)
        if limit is not None and len(data) > limit:
            raise ValueError("capture entry is too large")
        return data
    finally:
        os.close(fd)


def read_capture(path: Path, *, namespace: str = "example") -> Capture | None:
    """Check internal content bindings, not provenance or authentic evidence.

    The caller must ensure the directory is not concurrently modified. A trusted
    external anchor and evidence replay are required to authenticate a packet.
    """
    namespace = capture_namespace(namespace)
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError("capture directory must be an unaliased absolute path")
    if not re.fullmatch(r"[0-9a-f]{64}", path.name):
        raise ValueError("invalid demand")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        root = os.open(path, flags)
        try:
            try:
                os.stat("pending.json", dir_fd=root, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise ValueError("capture publication is pending")
            try:
                raw = _read_file(root, "current.json", 4096)
            except FileNotFoundError:
                if set(os.listdir(root)) <= {".lock"}:
                    return None
                raise ValueError("capture locator is missing") from None
            locator = json.loads(raw)
            fields = {
                "version",
                "demand",
                "generation",
                "receipt_hash",
                "settlement_hash",
                "margin_hash",
            }
            if not isinstance(locator, dict) or set(locator) != fields:
                raise ValueError("invalid locator fields")
            if (
                locator["version"] != f"{namespace}-frozen-capture/v1"
                or locator["demand"] != path.name
            ):
                raise ValueError("invalid locator identity")
            for field, length in (
                ("generation", 32),
                ("receipt_hash", 64),
                ("settlement_hash", 64),
                ("margin_hash", 64),
            ):
                value = locator[field]
                if not isinstance(value, str) or not re.fullmatch(rf"[0-9a-f]{{{length}}}", value):
                    raise ValueError("invalid locator value")
            generation = os.open(locator["generation"], flags, dir_fd=root)
            try:
                parts = []
                for directory, name in (
                    ("primary", "receipt.json"),
                    ("settlement", "manifest.json"),
                    ("margin", "manifest.json"),
                    ("primary", "decisions.parquet"),
                    ("primary", "mapping.json"),
                    ("primary", "physical.parquet"),
                    ("settlement", "daily.parquet"),
                    ("margin", "rules.json"),
                    ("primary", "metadata.json"),
                ):
                    child = os.open(directory, flags, dir_fd=generation)
                    try:
                        parts.append(_read_file(child, name))
                    finally:
                        os.close(child)
            finally:
                os.close(generation)
            for data, key in zip(parts[:3], ("receipt_hash", "settlement_hash", "margin_hash")):
                if hashlib.sha256(data).hexdigest() != locator[key]:
                    raise ValueError("locator hash mismatch")
            receipt, settlement, margin = (json.loads(data) for data in parts[:3])
            if not all(isinstance(item, dict) for item in (receipt, settlement, margin)):
                raise ValueError("capture documents must be objects")
            artifacts = receipt.get("artifacts")
            if not isinstance(artifacts, dict):
                raise ValueError("receipt artifacts missing")  # noqa: TRY004
            for name, data in zip(
                ("decisions.parquet", "mapping.json", "physical.parquet", "metadata.json"),
                (parts[3], parts[4], parts[5], parts[8]),
            ):
                if artifacts.get(name) != hashlib.sha256(data).hexdigest():
                    raise ValueError("receipt artifact hash mismatch")
            for manifest, path_key, hash_key, name, data in (
                (settlement, "daily_path", "daily_sha256", "daily.parquet", parts[6]),
                (margin, "rules_path", "rules_sha256", "rules.json", parts[7]),
            ):
                if (
                    manifest.get("primary_receipt_sha256") != locator["receipt_hash"]
                    or manifest.get(path_key) != name
                    or manifest.get(hash_key) != hashlib.sha256(data).hexdigest()
                ):
                    raise ValueError("supplement binding mismatch")
            return Capture(
                *parts[:3],
                locator["receipt_hash"],
                locator["settlement_hash"],
                locator["margin_hash"],
                *parts[3:],
                namespace=namespace,
            )
        finally:
            os.close(root)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("invalid frozen capture") from error
