"""Durable, locked JSONL storage helpers."""

import json
import os
import sys
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from joseph_mini.experimental._canonical import canonical_json
from joseph_mini.experimental._locks import LOCK_EX, flock


class LedgerTruncated(ValueError):
    pass


def _sync_directory(path: Path) -> None:
    # Windows cannot open directories for fsync; NTFS journals the rename itself.
    if sys.platform == "win32":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def locked(*paths: Path) -> Iterator[None]:
    with ExitStack() as stack:
        for path in sorted(paths):
            lock_path = path.with_name(path.name + ".lock")
            created = not lock_path.exists()
            stream = stack.enter_context(lock_path.open("a"))
            if created:
                _sync_directory(lock_path.parent)
            flock(stream, LOCK_EX)
        yield


def read_jsonl(path: Path) -> list[Any]:
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise LedgerTruncated(str(path))
    try:
        return [json.loads(line) for line in data.splitlines()]
    except (ValueError, UnicodeDecodeError) as exc:
        raise LedgerTruncated(str(path)) from exc


def append_jsonl(path: Path, data: dict[str, Any]) -> None:
    read_jsonl(path)
    created = not path.exists()
    with path.open("a", encoding="utf-8") as stream:
        stream.write(canonical_json(data) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    if created:
        _sync_directory(path.parent)


def atomic_write(path: Path, data: Any) -> None:
    payload = canonical_json(data)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".write-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(name):
            os.unlink(name)
