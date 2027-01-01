"""Fail-closed declarations for a bounded tick-capable batch host.

This module performs no data access and does not attach a replay engine.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from importlib import import_module
from inspect import signature
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    field_serializer,
    field_validator,
)


def reject_submicrosecond(value: object) -> object:
    """Reject textual timestamps which a datetime parser would truncate."""
    if isinstance(value, str):
        fractional = re.search(r"[.,](\d{7,})", value)
        if fractional is not None and len(fractional.group(1)) > 6:
            raise ValueError("tick timestamps require microsecond precision")
    return value


class AutoOffsetLimits(BaseModel):
    """Explicit whole-lot limits for each account and physical contract."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    net: int = Field(ge=0, le=2**53)
    long: int = Field(ge=0, le=2**53)
    short: int = Field(ge=0, le=2**53)
    gross: int = Field(ge=0, le=2**53)
    daily_buy_open: int = Field(ge=0, le=2**53)
    daily_sell_open: int = Field(ge=0, le=2**53)


class OmsAutoConfig(BaseModel):
    """Opt-in automatic conversion; no physical order is implicitly changed."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    mode: Literal["normal", "yesterday_first", "no_close_today"]
    limits: AutoOffsetLimits
    allow_close_today_fallback: bool = False


class TickReplayConfig(BaseModel):
    """Frozen input identity and clock requirements for a tick replay."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["tick", "mixed"]
    policy: Literal["current_book", "next_fresh_tick"]
    resolution: Literal["microsecond", "nanosecond"]
    research_mode: Literal["im-b"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    capability: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]*$", strict=True)]
    revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$", strict=True)] | None = (
        None
    )
    contracts: tuple[Annotated[str, StringConstraints(min_length=1, strict=True)], ...] = Field(
        default_factory=tuple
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
    def check_clock_precision(cls, value: object, info: ValidationInfo) -> object:
        if value is None:
            return None
        if info.data.get("resolution") == "nanosecond":
            try:
                exact = import_module("joseph_api.clock").EpochNanosecond
            except ImportError:
                raise ValueError("nanosecond API clock support is unavailable") from None
            if isinstance(value, exact):
                return value
            if isinstance(value, datetime):
                return exact.from_datetime(value)
            if isinstance(value, str):
                digits = re.search(r"[.,](\d+)", value)
                if digits and len(digits.group(1)) > 6:
                    return exact.parse(value)
                try:
                    return exact.from_datetime(datetime.fromisoformat(value))
                except ValueError:
                    raise ValueError("invalid nanosecond UTC timestamp") from None
            raise ValueError("tick timestamps require explicit datetime or ISO text")
        if type(value) not in (str, datetime):
            raise ValueError("tick timestamps require explicit datetime or ISO text")
        return reject_submicrosecond(value)

    @field_serializer("window_start", "window_end", when_used="json")
    def serialize_window(self, value: datetime | None) -> str | None:
        if value is None:
            return None
        if self.resolution == "nanosecond":
            return value.isoformat()
        from pydantic_core import to_jsonable_python

        return str(to_jsonable_python(value))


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
    exact_clock: bool = False


def validate_tick_admission(config: TickReplayConfig, host: TickHostCapabilities) -> None:
    """Validate a profile and host proofs before any market-data admission.

    Success is a precondition only: the actual replay host must also bind and enforce
    every declared boundary. This function never opens a session or accepts input.
    """
    if config.mode != "tick":
        raise ValueError("mixed tick replay is not supported")
    if config.resolution == "nanosecond" and host.exact_clock is not True:
        raise ValueError("tick batch requires host exact_clock")
    # Use the same physical-contract identity rules as other Batch inputs.
    from joseph_mini.batch_config import canonical_physical_product

    if not config.contracts or any(canonical_physical_product(c) is None for c in config.contracts):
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
