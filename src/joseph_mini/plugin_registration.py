"""Reject conflicting registrations before providers or strategies are activated."""

from collections.abc import Mapping, Sequence
from types import ModuleType


class RegistrationConflict(ValueError):
    """Two declared plugin modules export the same registration ID."""


def registration_conflict(modules: Sequence[ModuleType], module: ModuleType) -> str | None:
    for kind in ("STRATEGIES", "DAL_PROVIDERS", "DAILY_INPUTS"):
        current = vars(module).get(kind, {})
        if not isinstance(current, Mapping):
            continue
        for previous in modules:
            entries = vars(previous).get(kind, {})
            if not isinstance(entries, Mapping):
                continue
            for name in current:
                if name in entries:
                    return f"duplicate {kind} registration {name!r} from {previous.__name__} and {module.__name__}"
    return None
