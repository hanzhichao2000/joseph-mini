import gc
import weakref

import joseph_exec
import pytest
from joseph_exec_immediate import Immediate
from test_batch_weights import env_builder, rows, run

from joseph_mini import batch
from joseph_mini.batch import BatchError
from joseph_mini.trading.day_engine import TradingDayEngine


def test_retained_exception_releases_host_views_but_traceback_retains_context(
    tmp_path, monkeypatch
):
    """A retained algorithm traceback owns its context until the error itself is released."""

    class WeakView:
        def __init__(self, view):
            self.view = view

        def __getattr__(self, name):
            return getattr(self.view, name)

    original_view = batch._ParsedWindow.view_at
    monkeypatch.setattr(
        batch._ParsedWindow, "view_at", lambda *a, **k: WeakView(original_view(*a, **k))
    )
    refs = []
    engines = []
    day_maps = []
    translated_maps = []
    original_set = TradingDayEngine.set_decision_views
    original_ordered = batch._ordered_weight_days

    def set_views(engine, views):
        if not engines:
            engines.append(engine)
        if views:
            translated_maps.append(views)
        original_set(engine, views)

    def ordered(*args, **kwargs):
        generator = original_ordered(*args, **kwargs)
        try:
            for value in generator:
                if isinstance(value, tuple):
                    day_maps.append(value[1])
                yield value
        finally:
            generator.close()

    class Failing(Immediate):
        capabilities = ("example-bars",)

        def on_order(self, order, context):
            refs.append(weakref.ref(context.data))
            raise RuntimeError("retained probe failure")

    monkeypatch.setattr(TradingDayEngine, "set_decision_views", set_views)
    monkeypatch.setattr(batch, "_ordered_weight_days", ordered)
    monkeypatch.setattr(joseph_exec, "open_execution", lambda _: joseph_exec.Execution(Failing()))
    try:
        run(tmp_path, env_builder(tmp_path, monkeypatch)(rows()))
    except BatchError as caught:
        error = caught
    else:
        pytest.fail("expected BatchError")
    assert isinstance(error.__cause__, RuntimeError)
    assert error.__traceback__ is not None and error.__cause__.__traceback__ is not None
    assert engines and engines[0]._decision_views == {}
    assert day_maps and all(not mapping for mapping in day_maps)
    assert translated_maps and all(not mapping for mapping in translated_maps)
    assert refs and refs[0]() is not None
    del error
    gc.collect()
    assert refs[0]() is None


def test_install_failure_clears_all_view_mappings(tmp_path, monkeypatch):
    engines, translated, day_maps = [], [], []
    original_set = TradingDayEngine.set_decision_views
    original_ordered = batch._ordered_weight_days

    def set_views(engine, views):
        if not engines:
            engines.append(engine)
        original_set(engine, views)
        if views:
            translated.append(views)
            raise RuntimeError("installation failure")

    def ordered(*args, **kwargs):
        generator = original_ordered(*args, **kwargs)
        try:
            for value in generator:
                if isinstance(value, tuple):
                    day_maps.append(value[1])
                yield value
        finally:
            generator.close()

    class Probe(Immediate):
        capabilities = ("example-bars",)

    monkeypatch.setattr(TradingDayEngine, "set_decision_views", set_views)
    monkeypatch.setattr(batch, "_ordered_weight_days", ordered)
    monkeypatch.setattr(joseph_exec, "open_execution", lambda _: joseph_exec.Execution(Probe()))
    with pytest.raises(BatchError, match="replay failed"):
        run(tmp_path, env_builder(tmp_path, monkeypatch)(rows()))
    assert engines and engines[0]._decision_views == {}
    assert translated and all(not mapping for mapping in translated)
    assert day_maps and all(not mapping for mapping in day_maps)


@pytest.mark.parametrize("mode", ["standard", "incremental", "duplicate"])
def test_decision_build_failure_clears_retained_day_views(tmp_path, monkeypatch, mode):
    from contextlib import closing
    from datetime import datetime

    import weight_stub
    from joseph_dal import CoverageCell, verify
    from test_batch_weights import shanghai

    from joseph_mini._clock_admission import _ClockHistory

    data = rows()
    for row in data["example-bars"]:
        row["known_at"] = row["timestamp"]

    if mode == "incremental":

        def clock_request(self):
            return (
                {
                    CoverageCell(self.clock, day, "IF"): {
                        datetime.fromisoformat(shanghai(day.isoformat(), clock))
                        for clock in ("09:35", "15:00")
                    }
                    for day in self.sessions
                },
                {"close"},
            )

        monkeypatch.setattr(
            weight_stub.WeightStub, "incremental_clock_request", clock_request, raising=False
        )
        monkeypatch.setattr(verify, "replay_verification_covers", lambda revisions: True)

    class WeakView:
        def __init__(self, view):
            self.view = view

        def __getattr__(self, name):
            return getattr(self.view, name)

    original_view = batch._ParsedWindow.view_at
    original_history_view = _ClockHistory.view
    history_calls = []
    monkeypatch.setattr(
        batch._ParsedWindow, "view_at", lambda *a, **k: WeakView(original_view(*a, **k))
    )

    def history_view(*args, **kwargs):
        history_calls.append(True)
        return WeakView(original_history_view(*args, **kwargs))

    monkeypatch.setattr(_ClockHistory, "view", history_view)
    refs = []
    original_decide = weight_stub.WeightStub.decide

    def decide(self, stamp, view):
        refs.append(weakref.ref(view))
        if len(refs) == 2 and mode != "duplicate":
            raise RuntimeError("second decision failed")
        return original_decide(self, stamp, view)

    monkeypatch.setattr(weight_stub.WeightStub, "decide", decide)
    if mode == "duplicate":
        original_events = batch._weight_events

        def duplicate_events(inputs, capability, cells):
            stream = original_events(inputs, capability, cells)
            if capability != "example-bars" or len(cells) != 1:
                return stream

            def duplicate():
                with closing(stream):
                    for index, event in enumerate(stream):
                        yield event
                        if index == 0:
                            yield event

            return duplicate()

        monkeypatch.setattr(batch, "_weight_events", duplicate_events)

    class Probe(Immediate):
        capabilities = ("example-bars",)

    monkeypatch.setattr(joseph_exec, "open_execution", lambda _: joseph_exec.Execution(Probe()))
    try:
        run(tmp_path, env_builder(tmp_path, monkeypatch)(data))
    except BatchError as caught:
        error = caught
    else:
        pytest.fail("expected BatchError")

    assert error.__traceback__ is not None
    if mode == "duplicate":
        assert "duplicate decision view at" in str(error)
    else:
        assert str(error) == "weight strategy decision failed"
        assert isinstance(error.__cause__, RuntimeError)
        assert str(error.__cause__) == "second decision failed"
        assert error.__cause__.__traceback__ is not None
    assert bool(history_calls) is (mode == "incremental")
    tb = error.__traceback__
    while tb is not None and tb.tb_frame.f_code.co_name != "_ordered_weight_days":
        tb = tb.tb_next
    assert tb is not None
    day_views = tb.tb_frame.f_locals["day_views"]
    if mode == "incremental":
        assert tb.tb_frame.f_locals["view"] is None
    del tb
    assert len(refs) == 2
    assert day_views == {}
    gc.collect()
    assert refs[0]() is None
