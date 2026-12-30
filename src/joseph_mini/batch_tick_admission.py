"""Fail-closed declarations for a bounded tick-capable batch host.

This module performs no data access and does not attach a replay engine.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from inspect import signature
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator


def reject_submicrosecond(value: object) -> object:
    """Reject textual timestamps which a datetime parser would truncate."""
    if isinstance(value, str):
        fractional = re.search(r"[.,](\d{7,})", value)
        if fractional is not None and len(fractional.group(1)) > 6:
            raise ValueError("tick timestamps require microsecond precision")
    return value


class TickReplayConfig(BaseModel):
    """Frozen input identity and clock requirements for a tick replay."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["tick", "mixed"]
    policy: Literal["next_fresh_tick"]
    resolution: Literal["microsecond", "nanosecond"]
    capability: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]*$", strict=True)]
    revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$", strict=True)]
    contracts: tuple[Annotated[str, StringConstraints(min_length=1, strict=True)], ...] = Field(
        min_length=1
    )
    window_start: datetime | None = None
    window_end: datetime | None = None
    terms_file: Annotated[str, StringConstraints(min_length=1, strict=True)] | None = None
    terms_sha256: (
        Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$", strict=True)] | None
    ) = None
    fee_revision: (
        Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$", strict=True)] | None
    ) = None

    @field_validator("window_start", "window_end", mode="before")
    @classmethod
    def check_clock_precision(cls, value: object) -> object:
        if value is not None and type(value) not in (str, datetime):
            raise ValueError("tick timestamps require explicit datetime or ISO text")
        return reject_submicrosecond(value)


@dataclass(frozen=True)
class TickHostCapabilities:
    """Independent proofs supplied by the host integration, not user configuration."""

    tick_batch: bool = False
    callback: Callable[..., object] | None = None
    input_identity: bool = False
    checked_session: bool = False
    account_binding: bool = False
    report_reconciliation: Callable[..., object] | None = None
    clock_queue: bool = False


def validate_tick_admission(config: TickReplayConfig, host: TickHostCapabilities) -> None:
    """Validate a profile and host proofs before any market-data admission.

    Success is a precondition only: the actual replay host must also bind and enforce
    every declared boundary. This function never opens a session or accepts input.
    """
    if config.mode != "tick":
        raise ValueError("mixed tick replay is not supported")
    if config.resolution != "microsecond":
        raise ValueError("tick replay requires microsecond resolution")
    # Use the same physical-contract identity rules as other Batch inputs.
    from joseph_mini.batch_config import canonical_physical_product

    if any(canonical_physical_product(c) is None for c in config.contracts):
        raise ValueError("tick contracts must be nonempty canonical identities")
    if len(set(config.contracts)) != len(config.contracts):
        raise ValueError("tick contracts must be unique")
    for field in (
        "tick_batch",
        "input_identity",
        "checked_session",
        "account_binding",
        "clock_queue",
    ):
        if getattr(host, field) is not True:
            raise ValueError(f"tick batch requires host {field}")

    for name, args, kwargs in (
        ("callback", (object(),), {}),
        ("report_reconciliation", (), {"at": object(), "marks": {}}),
    ):
        hook = getattr(host, name)
        if not callable(hook):
            raise ValueError(f"tick batch requires host {name}")  # noqa: TRY004
        try:
            signature(hook).bind(*args, **kwargs)
        except (TypeError, ValueError):
            raise ValueError(f"tick batch has incompatible host {name} signature") from None
