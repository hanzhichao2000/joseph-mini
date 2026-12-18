import joseph_exec
import joseph_trading_gw
import pytest
from cost_stub import Costs
from joseph_exec import ChildOrder
from joseph_exec_immediate import Immediate
from test_batch_next_open import engine_bar
from test_batch_weights import env_builder, rows, run
from test_execution_routing import RecordingGateway, replay_target
from test_gateway_obligations import ScriptedSession, fill

from joseph_mini.batch import BatchError
from joseph_mini.trading.day_engine import TradingDayEngine


@pytest.mark.parametrize("alter", [True, False])
def test_batch_refuses_bad_children_before_gateway(tmp_path, monkeypatch, alter):
    sessions = []
    original_open = joseph_trading_gw.open_session

    def open_session(*args, **kwargs):
        session = RecordingGateway(original_open(*args, **kwargs))
        sessions.append(session)
        return session

    class Bad(Immediate):
        algo_id = "bad-child"

        def on_order(self, order, context):
            if alter:
                command = order.command
                context.sink.submit(
                    ChildOrder(
                        symbol=command.symbol,
                        side=command.side,
                        offset=command.offset,
                        type=command.type,
                        quantity=command.quantity + 1,
                        price=command.price,
                        timing=command.timing,
                        as_of=command.as_of,
                        after=command.after,
                    )
                )

    monkeypatch.setattr(joseph_trading_gw, "open_session", open_session)
    monkeypatch.setattr(joseph_exec, "open_execution", lambda name: joseph_exec.Execution(Bad()))
    with pytest.raises(BatchError) as error:
        run(tmp_path, env_builder(tmp_path, monkeypatch)(rows()))
    cause = error.value.__cause__
    assert isinstance(cause, joseph_exec.ExecutionRefused)
    assert "bad-child" in str(cause) and "target-2025-01-02-0-0" in str(cause)
    assert ("differs" if alter else "no child order") in str(cause)
    assert sessions and all(not session.commands for session in sessions)


def test_same_planned_command_for_different_gateway_fills():
    symbol = "CFFEX.IF2502"
    bar = engine_bar(2, "10:00", symbol)
    sessions = [
        ScriptedSession(
            on_submit=lambda command, price=price: [
                fill(command.order_id, command.quantity, command.as_of).model_copy(
                    update={"price": price}
                )
            ]
        )
        for price in (99.0, 101.0)
    ]
    results = []
    for session in sessions:
        engine = TradingDayEngine(
            initial_capital=1000,
            multiplier=1,
            margin_rate=1,
            cost_inputs=Costs(multiplier=1),
            gateway=session,
        )
        results.append(replay_target(engine, 2, symbol, 1, {symbol: bar}))
    assert sessions[0].commands and sessions[0].commands == sessions[1].commands
    assert results[0].fills[0].fill_price != results[1].fills[0].fill_price
