from datetime import date, datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from joseph_mini import batch_weight_replay as replay
from joseph_mini.batch_futures_v2 import _HostMemberTerms
from joseph_mini.daily_futures import OPEN_CAPABILITY

FUTURE_BAR = replay.FUTURE_BAR


@pytest.mark.parametrize("missing", [None, "open", "member"])
@pytest.mark.parametrize("reselected", [False, True])
def test_prepare_checks_possible_carry_not_new_selection(
    tmp_path, monkeypatch, missing, reselected
):
    previous, first, roll, empty, after_expiry = (
        date(2025, 1, 1),
        date(2025, 1, 2),
        date(2025, 1, 3),
        date(2025, 1, 6),
        date(2025, 1, 7),
    )
    old, new = "CFFEX.IF2501", "CFFEX.IF2502"
    selected = {first: old, roll: old if reselected else new, empty: None, after_expiry: None}
    strategy = SimpleNamespace(
        sessions=[first, roll, empty, after_expiry],
        warmup_dates=[previous],
        primary_instrument="CFFEX.IF@1",
        products=("CFFEX.IF",),
        timezone="Asia/Shanghai",
    )
    instance = SimpleNamespace(
        strategy=strategy,
        declaration=SimpleNamespace(clock=FUTURE_BAR, lookback_sessions=0),
        security=None,
        settings=SimpleNamespace(timing="next_open"),
        daily_clock=True,
        minute_interval=5,
        strategy_cells={},
        expiry_schedule={},
    )
    config = SimpleNamespace(
        dal=SimpleNamespace(research_futures_catalog=True),
        settlement_cutoffs=None,
        session_close=None,
    )
    member_calls = []
    market_cells = []

    class State:
        def __init__(self):
            self.manifests = {}

        def admit_cached(self, capability, cells, **kwargs):
            market_cells.extend((capability, cell.day, cell.symbol) for cell in cells)
            if missing == "open" and any(
                capability == OPEN_CAPABILITY and cell.day == roll and cell.symbol == old
                for cell in cells
            ):
                raise replay.BatchError(f"missing open {old} on {roll}")
            return "synthetic", None

    class Terms(_HostMemberTerms):
        def __init__(self):
            self._prepared_maturities = {}

        def admit_day(self, day, symbols, cutoff, *, opening_symbols=None):
            assert cutoff == cutoffs[day]
            member_calls.append((day, set(symbols), opening_symbols))
            if missing == "member" and day == roll and old in opening_symbols:
                raise replay.BatchError(f"late member {old} on {roll}")
            for symbol in symbols:
                start = self._prepared_maturities.get(symbol, (day, day))[0]
                self._prepared_maturities[symbol] = (
                    start,
                    empty if symbol == old else after_expiry,
                )

        def validate(self, day, symbol, cutoff):
            assert cutoff == cutoffs[day]
            return {}

    def resolve(local, day, previous_day, cutoff, selector, *args):
        snapshot = SimpleNamespace(contract=selected[day], cutoff=cutoff)
        local._selector_snapshots[(day, selector)] = snapshot
        return snapshot

    monkeypatch.setattr(
        replay, "_admit_selector_inputs", lambda *args, **kwargs: (None, {}, {}, ())
    )
    monkeypatch.setattr(replay, "_resolve_snapshot", resolve)
    cutoffs = {
        day: datetime(day.year, day.month, day.day, 18, tzinfo=ZoneInfo("Asia/Shanghai"))
        for day in strategy.sessions
    }

    def prepare():
        replay.prepare_selector_coverage(
            config,
            instance,
            instance_id="strategy",
            day_cutoffs=cutoffs,
            work_dir=tmp_path,
            admission_cache=State(),
            universe_plugins={},
            cache=None,
            futures_terms=Terms(),
        )

    if missing:
        with pytest.raises(replay.BatchError, match=rf"{old} on {roll}"):
            prepare()
        assert member_calls[:2] == [
            (first, {old}, set()),
            (roll, {old} if reselected else {old, new}, {old}),
        ]
        return
    prepare()
    expected = [(first, {old}, set()), (roll, {old}, {old}), (empty, {old}, {old})]
    if not reselected:
        expected = [
            expected[0],
            (roll, {old, new}, {old}),
            (empty, {old, new}, {old, new}),
            (after_expiry, {new}, {new}),
        ]
    assert member_calls == expected
    assert (FUTURE_BAR, roll, old) in market_cells
    assert ((FUTURE_BAR, roll, new) in market_cells) is not reselected
    assert (OPEN_CAPABILITY, roll, old) in market_cells
    assert (OPEN_CAPABILITY, roll, new) not in market_cells
    assert (OPEN_CAPABILITY, after_expiry, old) not in market_cells


def test_settled_opening_scope_tracks_held_and_unfinished_even_on_empty_selection():
    strategy = SimpleNamespace(primary_instrument="CFFEX.IF*1")
    held, pending, new = "CFFEX.IF2501", "CFFEX.IF2502", "CFFEX.IF2503"
    carry = replay._carried_contracts(
        [SimpleNamespace(symbol=held, quantity=1), SimpleNamespace(symbol=new, quantity=0)],
        [pending],
    )
    for selected in (set(), {new}, {held}):
        assert replay._execution_contracts(strategy, selected, carry, settled_open=True) == (
            selected | {held, pending},
            {held, pending},
        )
    assert replay._execution_contracts(strategy, {new}, set(), (pending,), settled_open=True) == (
        {new, pending},
        set(),
    )
    assert replay._execution_contracts(strategy, {new}, carry) == ({held, pending, new}, None)
