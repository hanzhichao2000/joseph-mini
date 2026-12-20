"""In-memory admission for live DAL providers whose terms forbid persistence.

The host hands the provider its declared settings and validates the complete demand
through DAL ``admit_memory``. No cache root, work directory, revision or manifest is
touched, so nothing a provider returns can reach disk through this path.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, cast

import joseph_dal
from joseph_dal import CoverageCell
from joseph_dal.preflight import GapError, PreflightResult

MEMORY_CAPABILITIES = frozenset({"daily_bars", "trading_calendar"})


def registration(config: Any, capability: str, providers: Mapping[str, Any]) -> Any | None:
    """The single in-memory registration a source names, or None for file admission."""
    sources = config.dal.sources.get(capability, ())
    candidate = providers.get(sources[0]) if sources else None
    # An unregistered source stays with file admission, which reports the designed error.
    return candidate if getattr(candidate, "memory_batch", False) is True else None


def settings(config: Any, provider_id: str) -> dict[str, Any]:
    from joseph_mini.batch_providers import BatchError

    memory = config.dal.memory
    if memory is None or provider_id not in memory.providers:
        raise BatchError(
            f"provider {provider_id!r} serves data in memory only: declare its settings "
            "under dal.memory.providers"
        )
    return cast(dict[str, Any], memory.providers[provider_id].model_dump())


def admit(
    config: Any, capability: str, cells: Iterable[CoverageCell], registration: Any
) -> tuple[str, PreflightResult]:
    """Admit one capability's whole demand in memory; a gap is reported like file preflight."""
    from joseph_mini.batch_providers import BatchError, _insufficient_coverage

    if capability not in MEMORY_CAPABILITIES:
        raise BatchError(f"{capability} cannot be admitted from an in-memory provider")
    admit_memory = getattr(joseph_dal, "admit_memory", None)
    if not callable(admit_memory):
        raise BatchError("installed DAL lacks in-memory admission")
    requested = frozenset(cells)
    try:
        source = registration.memory_source(capability, settings(config, registration.provider_id))
        result = admit_memory(requested, source)
    except GapError as exc:
        raise _insufficient_coverage(capability, exc.gaps) from exc
    except BatchError:
        raise
    except Exception as exc:
        raise BatchError(f"data access failed for {capability}: {type(exc).__name__}") from exc
    return registration.provider_id, result


__all__ = ["MEMORY_CAPABILITIES", "admit", "registration", "settings"]
