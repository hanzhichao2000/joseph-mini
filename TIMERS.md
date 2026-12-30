# Timer inputs

Direct-quantity and weight futures timers may declare `spot-bar-minute` as a data demand and name its
symbol and interval in `TimerSubscription.requires`. These rows are inputs to the timer,
not execution bars: they do not create order opportunities and a declared spot symbol cannot
be an order target. The clock and execution remain futures-based.

A required bar must end at the relevant period boundary and be known by the timer boundary.
For example, a 13:01 bar arriving at 13:02 is unavailable at 13:01; a later bar never fills
that gap. Missing input fails by default; `on_missing_input="skip"` skips the boundary. A
futures target produced at 13:01 is eligible for the next futures bar opening at or after
that time, subject to the normal execution rules. Spot data availability depends on the
chosen provider; a five-minute feed does not establish one-minute coverage.

## Event clock callbacks

`RunClockQueue` defaults to Python datetime's microsecond precision. A caller selecting
another precision is refused at construction, before it reads events. A host requiring
nanoseconds must reject this queue in its complete admission check rather than rounding.

For a complete watermarked bucket, `drain` accepts `before_event` to reconcile reports
already visible before each decision and `after_ticks` once after the last tick at a clock,
before any bar or timer there. These callbacks do not themselves schedule work; `on_step`
remains the single end-of-clock scheduling callback. For a tick-only clock, `after_ticks`
must reconcile reports already visible from matching before returning to `on_step`; a later
report waits until visible and cannot be backdated. Callbacks may push valid later events,
but cannot recursively drain or pop the queue. A host owns report visibility,
deduplication, accounting and session matching. A failed callback stops the queue. The
callbacks do not establish an installed execution or account integration on their own.
