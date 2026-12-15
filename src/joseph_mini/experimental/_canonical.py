"""Strict canonical values for durable JSON and typed identities."""

import hashlib
import json
import math
from datetime import date, datetime
from typing import Any


def value_for_json(value: Any, *, typed: bool = False) -> Any:
    kind = type(value)
    if value is None or kind in (bool, int, str):
        result = value
    elif kind is float:
        if not math.isfinite(value):
            raise ValueError("non-finite float")
        result = value
    elif kind is datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("datetime must be timezone-aware")
        result = value.isoformat()
    elif kind is date:
        result = value.isoformat()
    elif kind in (tuple, list):
        result = [value_for_json(item, typed=typed) for item in value]
    elif kind is dict:
        if not all(type(key) is str for key in value):
            raise TypeError("JSON object keys must be strings")
        result = {key: value_for_json(item, typed=typed) for key, item in value.items()}
    else:
        raise TypeError(f"unsupported JSON type: {kind.__name__}")
    return ["sequence" if kind in (tuple, list) else kind.__name__, result] if typed else result


def canonical_json(value: Any, *, typed: bool = False) -> str:
    return json.dumps(
        value_for_json(value, typed=typed),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def identity(prefix: str, value: Any) -> str:
    return prefix + hashlib.sha256(canonical_json(value, typed=True).encode()).hexdigest()[:32]
