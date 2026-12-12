from datetime import date, datetime

CALENDAR = (date(2026, 1, 9), date(2026, 1, 12), date(2026, 1, 13))
CUTS = tuple(
    datetime.fromisoformat(value)
    for value in (
        "2026-01-12T01:00:00+00:00",
        "2026-01-12T01:30:00+00:00",
        "2026-01-12T01:30:00+00:00",
        "2026-01-12T02:00:00+00:00",
    )
)


def fixture_events():
    def row(day, timestamp, **fields):
        return {"day": day.isoformat(), "timestamp": timestamp.isoformat(), **fields}

    return {
        "signal": [
            (CUTS[0], row(CALENDAR[1], CUTS[0], label="current")),
            (CUTS[1], row(CALENDAR[0], CUTS[1], label="interleaved")),
            (CUTS[1], row(CALENDAR[1], CUTS[1], label="same clock")),
        ],
        "contract-day": [
            (
                CUTS[0],
                row(
                    CALENDAR[0],
                    CUTS[0],
                    known_at=CUTS[0].isoformat(),
                    symbol="CFFEX.IF2601",
                    product="IF",
                    price=1,
                    settlement=2,
                    availability={"price": CUTS[0].isoformat(), "settlement": CUTS[-1].isoformat()},
                ),
            )
        ],
        "empty": [],
    }
