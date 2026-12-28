from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest
from test_batch_futures_v2 import BAR, sample_row, stamped

from joseph_mini.batch_providers import BatchError
from joseph_mini.daily_futures import contract_day_bar

D = date(2022, 3, 7)
SYMBOL = "SHFE.rb2206"
Z = ZoneInfo("Asia/Shanghai")


def bar(clock, known, close_clock=None):
    row, _ = sample_row(BAR, D, SYMBOL)
    row["product"] = "SHFE.rb"
    row = stamped(row, D, SYMBOL, SYMBOL, known)
    row["timestamp"] = clock
    if close_clock is not None:
        row["availability"] = {"close": close_clock}
    return row


def test_visible_1500_bar():
    t = datetime(2022, 3, 7, 15, tzinfo=Z)
    result = contract_day_bar(bar(t, t, t), execution_close=True)
    assert result.close == 3000.0
    assert result.end.astimezone(Z) == t


def test_unavailable_1700_bar_rejected():
    t = datetime(2022, 3, 7, 17, tzinfo=Z)
    with pytest.raises(BatchError, match="daily bar unavailable at close"):
        contract_day_bar(bar(t, t, t), execution_close=True)


def test_late_row_with_early_field_rejected():
    t = datetime(2022, 3, 7, 17, tzinfo=Z)
    early = datetime(2022, 3, 7, 15, tzinfo=Z)
    with pytest.raises(BatchError, match="daily bar unavailable at close"):
        contract_day_bar(bar(t, t, early), execution_close=True)


def test_decision_row_keeps_later_visibility():
    t = datetime(2022, 3, 7, 17, tzinfo=Z)
    assert contract_day_bar(bar(t, t, t)).close == 3000.0
