"""A settled roll must not knowingly carry expired lots beyond the last session."""

import json
from copy import deepcopy
from dataclasses import replace
from datetime import date

import pytest
import test_daily_settled_batch as daily
import test_daily_settled_roll as roll

from joseph_mini.batch import BatchError
from joseph_mini.batch_replay import ReplayScheduler


@pytest.mark.parametrize("reduce_only", [True, False])
def test_expiry_before_gateway(tmp_path, monkeypatch, reduce_only):
    _check_expiry(tmp_path, monkeypatch, reduce_only=reduce_only)


@pytest.mark.parametrize("reduce_only", [True, False])
def test_empty_decision_still_requires_full_expiry_exit(tmp_path, monkeypatch, reduce_only):
    _check_expiry(tmp_path, monkeypatch, reduce_only=reduce_only, empty=True)


@pytest.mark.parametrize("empty", [False, True])
def test_partial_expiry_exit_rejects_later_catalog_maturity(tmp_path, monkeypatch, empty):
    _check_expiry(tmp_path, monkeypatch, reduce_only=False, empty=empty, partial=True)


def _check_expiry(tmp_path, monkeypatch, *, reduce_only, empty=False, partial=False):
    days = (*daily.MULTI_DAYS, "2025-01-07")
    expiry = days[2]
    monkeypatch.setattr(daily, "MULTI_DAYS", days)
    monkeypatch.setattr(roll, "MULTI_DAYS", days)
    # On T+1 the old leg is missing, or (for partial fills) relisted with
    # valid terms and a later maturity that contradicts the opening proof.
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
                        if partial:
                            kept.append(row)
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
    if empty:
        decide = roll.RollingOne.decide

        def quiet(self, as_of, view):
            return [] if as_of.date().isoformat() == expiry else decide(self, as_of, view)

        monkeypatch.setattr(roll.RollingOne, "decide", quiet)
    if partial:
        path = tmp_path / "rows.json"
        data = json.loads(path.read_text())
        for row in data["futures_open"]:
            if row["symbol"] == roll.OLD and row["day"] == expiry:
                row["capacity"] = 2
        path.write_text(json.dumps(data))
    run = ReplayScheduler.run_day
    checked = []

    def track(scheduler, request):
        if request.trading_date.isoformat() != expiry:
            return run(scheduler, request)
        engine = scheduler._engine
        session = engine._session_counter
        before = (session.calls, session.reports_seen, engine._feed.pushed)
        positions = deepcopy(engine._positions.get_all_positions())
        ledger = engine._ledger.entries()
        assert [(p.symbol, p.quantity) for p in positions] == [(roll.OLD, 2)]
        assert request.admission_day == date.fromisoformat(days[3])
        if empty:
            assert request.post_settlement_decision_times is not None
            assert not request.post_settlement_decision_times
        assert [
            order.quantity
            for order in engine.order_owner.working_orders()
            if order.symbol == roll.OLD
        ] == [1 if reduce_only else 2]
        try:
            return run(scheduler, request)
        finally:
            if reduce_only or partial:
                assert engine._positions.get_all_positions() == positions
                assert engine._ledger.entries() == ledger
                assert engine._date == date.fromisoformat(days[1])
                if partial:
                    assert session.calls == before[0]
                    assert session.reports_seen > before[1]
                    assert engine._feed.pushed > before[2]
                    assert engine._failed
                else:
                    assert (session.calls, session.reports_seen, engine._feed.pushed) == before
            checked.append(request.trading_date)

    monkeypatch.setattr(ReplayScheduler, "run_day", track)
    if reduce_only or partial:
        reason = "incomplete expiry exit for CFFEX.IF2502 on 2025-01-06 before 2025-01-07"
        if partial:
            reason += ".*1 remaining after execution"
        with pytest.raises(BatchError, match=reason):
            replay("expiry")
        output = tmp_path / "expiry-out"
        assert not (output / "run.json").exists()
        assert not list(output.rglob("*.parquet"))
    else:
        fills = replay("exit")["fills"].to_pylist()
        assert [
            (r["symbol"], r["offset"], r["fill_quantity"])
            for r in fills
            if str(r["trading_date"]) == expiry
        ] == [(roll.OLD, "CLOSE", 2), (roll.NEW, "OPEN", 1)]
    assert checked == [date.fromisoformat(expiry)]
