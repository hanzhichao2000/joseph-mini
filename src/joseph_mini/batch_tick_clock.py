"""Pure tick event ordering for a host-provided checked session and day context.

This helper does not create a data source, ledger, owner, account, or result.
The caller owns input admission, session construction, day rollback, and publication.
"""

from collections.abc import Callable
from datetime import datetime
from inspect import signature
from typing import Any


def drain_tick_clock(
    queue: Any,
    *,
    session: Any,
    on_tick: Callable[[Any], None],
    reconcile: Callable[[datetime], None],
    step: Callable[[datetime], None],
    until: datetime | None = None,
) -> None:
    """Run a closed, pure-Tick clock through the host's reconciliation callbacks.

    A tick decision precedes activation of its group. Once the last tick at a
    clock has been delivered, the checked session activates visible groups and
    the host books their reports before the single owner step. The host's
    reconcile callback must consume reports, book fills and refresh its bound
    view atomically; calling an owner's reconcile method alone is not enough.
    Input groups queued here and in the checked source must be identical and
    admitted together by the caller. This helper cannot establish that identity.
    """
    drain = getattr(queue, "drain", None)
    advance = getattr(session, "advance", None)
    if not callable(drain) or not callable(advance):
        raise ValueError("tick clock requires a checked session and a clock queue")  # noqa: TRY004
    try:
        signature(drain).bind(
            on_tick, step, until=until, before_event=on_tick, after_ticks=reconcile
        )
        signature(advance).bind(until=until)
    except (TypeError, ValueError):
        raise ValueError("tick clock host does not support report ordering") from None
    if not all(callable(callback) for callback in (on_tick, reconcile, step)):
        raise ValueError("tick clock host callbacks are required")

    def before_event(event: Any) -> None:
        if event.category != "tick":
            raise ValueError("tick clock supports pure tick events only")
        reconcile(event.clock)

    def event_seen(event: Any) -> None:
        on_tick(event)

    def after_ticks(at: datetime) -> None:
        advance(until=at)
        reconcile(at)

    drain(event_seen, step, until=until, before_event=before_event, after_ticks=after_ticks)
