"""A settled roll must not knowingly carry expired lots beyond the last session."""

from dataclasses import replace
from datetime import date

import pytest
import test_daily_settled_batch as daily
import test_daily_settled_roll as roll

from joseph_mini.batch import BatchError
from joseph_mini.batch_replay import ReplayScheduler


@pytest.mark.parametrize("reduce_only", [True, False])
def test_expiry_before_gateway(tmp_path, monkeypatch, reduce_only):
    days = (*daily.MULTI_DAYS, "2025-01-07")
    expiry = days[2]
    monkeypatch.setattr(daily, "MULTI_DAYS", days)
    monkeypatch.setattr(roll, "MULTI_DAYS", days)
    # T+1 has neither a catalog member nor terms for the expired contract.
    # Delaying the interest crossover by one day leaves a one-lot reduction
    # against a two-lot position at the last opening, rather than a full exit.
    original = roll.sample_spec

    def register(provider_id, cap, key, fetch):
        def rows(cells):
            result = fetch(cells)
            kept = []
            for row in result.rows:
                if row["symbol"] == roll.OLD:
                    if cap in (roll.CAT, roll.TERMS) and row["day"] > expiry:
                        continue
                    if cap == roll.CAT:
                        row["maturity_date"] = date.fromisoformat(expiry)
                    if cap == roll.BAR and reduce_only and row["day"] == days[0]:
                        row["open_interest"] = 5000
                kept.append(row)
            return replace(result, rows=kept)

        return original(provider_id, cap, key, rows)

    monkeypatch.setattr(roll, "sample_spec", register)
    monkeypatch.setattr(
        roll.RollingOne,
        "demands",
        lambda self, start, end: [
            roll.CoverageCell(self.clock, day, roll.NEW) for day in self.sessions
        ],
    )
    replay = roll.roll_fixture(tmp_path, monkeypatch, single=True)
    run = ReplayScheduler.run_day
    checked = []

    def track(scheduler, request):
        if request.trading_date.isoformat() != expiry:
            return run(scheduler, request)
        engine = scheduler._engine
        session = engine._session_counter
        before = (session.calls, session.reports_seen, engine._feed.pushed)
        assert [(p.symbol, p.quantity) for p in engine._positions.get_all_positions()] == [
            (roll.OLD, 2)
        ]
        assert [
            order.quantity
            for order in engine.order_owner.working_orders()
            if order.symbol == roll.OLD
        ] == [1 if reduce_only else 2]
        try:
            return run(scheduler, request)
        finally:
            if reduce_only:
                assert (session.calls, session.reports_seen, engine._feed.pushed) == before
            checked.append(request.trading_date)

    monkeypatch.setattr(ReplayScheduler, "run_day", track)
    if reduce_only:
        with pytest.raises(
            BatchError,
            match="incomplete expiry exit for CFFEX.IF2502 on 2025-01-06 before 2025-01-07",
        ):
            replay("expiry")
        assert not (tmp_path / "expiry-out" / "run.json").exists()
    else:
        fills = replay("exit")["fills"].to_pylist()
        assert [
            (r["symbol"], r["offset"], r["fill_quantity"])
            for r in fills
            if str(r["trading_date"]) == expiry
        ] == [(roll.OLD, "CLOSE", 2), (roll.NEW, "OPEN", 1)]
    assert checked == [date.fromisoformat(expiry)]
