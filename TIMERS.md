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
