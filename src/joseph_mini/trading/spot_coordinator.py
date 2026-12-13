from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from datetime import datetime
from decimal import Decimal, localcontext
from math import isfinite
from typing import Protocol

from joseph_api.execution import ExecutionReport, ExecutionReportKind, OrderCommand

from joseph_mini.trading.models import Fill, Order
from joseph_mini.trading.oms import OrderManager
from joseph_mini.trading.spot_ledger import SpotLedger


class SpotTarget(Protocol):
    as_of: datetime
    product: str
    identity: str
    weight: float


class Session(Protocol):
    def submit(self, command: OrderCommand) -> None: ...

    def reports(self) -> Iterator[ExecutionReport]: ...

    def cancel(self, order_id: str) -> None: ...


class SpotBuyCoordinator:
    """Coordinate a weighted initial buy and exact-holdings rotations."""

    def __init__(
        self, *, session: Session, initial_cash: Decimal, gateway_id: str = "gw-bar"
    ) -> None:
        if not gateway_id:
            raise ValueError("gateway identity required")
        self.gateway_id = gateway_id
        self._submit_attempted = False
        self.session = session
        self.ledger = SpotLedger(initial_cash)
        self.oms = OrderManager()
        self.initial_cash = initial_cash
        self.target: SpotTarget | None = None
        self.command: OrderCommand | None = None
        self.execution_close: datetime | None = None
        self._reports: dict[str, ExecutionReport] = {}
        self._rotation_commands: dict[str, OrderCommand] = {}
        self._cash_commands: dict[str, OrderCommand] = {}
        self._reservations: dict[str, Decimal] = {}
        self._current_rotation: tuple[str, ...] = ()
        self._rotation_attempted = False
        self._failed = False
        self._closes: dict[str, datetime] = {}
        self._differences: list[tuple[str, str]] = []

    @property
    def reports(self) -> tuple[ExecutionReport, ...]:
        return tuple(report.model_copy(deep=True) for report in self._reports.values())

    @property
    def commands(self) -> tuple[OrderCommand, ...]:
        initial = (self.command,) if self.command is not None else ()
        return tuple(
            c.model_copy(deep=True)
            for c in (*initial, *self._cash_commands.values(), *self._rotation_commands.values())
        )

    @property
    def execution_differences(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._differences)

    def submit(
        self, *, target: SpotTarget, allocation: Decimal, order_id: str, execution_close: datetime
    ) -> OrderCommand:
        if self._failed or (self._submit_attempted and self.command is None):
            raise ValueError("previous submission failed")
        if any(c.order_id == order_id for c in self.commands):
            raise ValueError("duplicate order identity")
        if (
            not isinstance(allocation, Decimal)
            or not allocation.is_finite()
            or allocation <= 0
            or allocation > self.initial_cash
            or not isfinite(target.weight)
            or not 0 < target.weight <= 1
            or not target.product
            or not target.identity
            or execution_close.date() <= target.as_of.date()
        ):
            raise ValueError("invalid target, allocation or execution close")
        with localcontext() as context:
            context.prec = 256
            cap = allocation * Decimal(str(target.weight))
        if cap + sum(self._reservations.values(), Decimal(0)) > self.ledger.cash:
            raise ValueError("insufficient available cash")
        budget = float(cap)
        if not isfinite(budget) or budget <= 0 or Decimal(str(budget)) > cap:
            raise ValueError("cash budget cannot be represented safely")
        command = OrderCommand(
            order_id=order_id,
            symbol=target.identity,
            side="BUY",
            offset="OPEN",
            type="MARKET",
            cash_budget=budget,
            timing="next_close",
            as_of=target.as_of,
        )
        order = Order(
            timestamp=target.as_of,
            order_id=order_id,
            symbol=target.identity,
            side="BUY",
            offset="OPEN",
            quantity=None,
            cash_budget=budget,
        )
        staged = self.oms._fork()
        staged.submit(order)
        staged.accept(order_id)
        self._submit_attempted = True
        self._failed = True
        self.session.submit(command)
        self.oms = staged
        self._reservations[order_id] = cap
        if self.command is None:
            self.command = command
            self.target = target
            self.execution_close = execution_close
        else:
            self._cash_commands[order_id] = command
            self._closes[order_id] = execution_close
        self._failed = False
        return command

    def rotate(
        self,
        *,
        target: SpotTarget,
        sell_symbol: str,
        sell_order_id: str,
        buy_order_id: str,
        execution_close: datetime,
    ) -> tuple[OrderCommand, OrderCommand | None]:
        held = self.ledger.holding(sell_symbol)
        if (
            self._failed
            or (self._submit_attempted and self.command is None)
            or held <= 0
            or (
                target.weight == 1
                and (sell_symbol == target.identity or not target.product or not target.identity)
            )
            or not isfinite(target.weight)
            or target.weight not in (0, 1)
            or execution_close.date() <= target.as_of.date()
        ):
            raise ValueError("invalid rotation")
        active = [self._rotation_commands[order_id] for order_id in self._current_rotation]
        if self._rotation_attempted and (
            not active
            or any(self.oms.snapshot(c.order_id).status != "ACCEPTED" for c in active)
            or any(target.as_of <= c.as_of for c in active)
        ):
            raise ValueError("replacement requires a newer fully pending decision")
        quantity = float(held)
        exact = str(held)
        sell = OrderCommand(
            order_id=sell_order_id,
            symbol=sell_symbol,
            side="SELL",
            offset="CLOSE",
            type="MARKET",
            quantity=quantity,
            exact_quantity=exact,
            timing="next_close",
            as_of=target.as_of,
        )
        buy = (
            OrderCommand(
                order_id=buy_order_id,
                symbol=target.identity,
                side="BUY",
                offset="OPEN",
                type="MARKET",
                funding_order_ids=(sell_order_id,),
                timing="next_close",
                as_of=target.as_of,
            )
            if target.weight == 1
            else None
        )
        commands = (sell, buy) if buy is not None else (sell,)
        existing_ids = {command.order_id for command in self.commands}
        new_ids = [command.order_id for command in commands]
        if len(set(new_ids)) != len(new_ids) or any(
            order_id in existing_ids for order_id in new_ids
        ):
            raise ValueError("duplicate order identity")
        if active:
            self._failed = True
            for command in active:
                self.session.cancel(command.order_id)
            self.drain()
            if any(self.oms.snapshot(c.order_id).status != "CANCELLED" for c in active):
                raise ValueError("replacement cancellation unconfirmed")
        staged = self.oms._fork()
        for command in commands:
            staged.submit(
                Order(
                    timestamp=target.as_of,
                    order_id=command.order_id,
                    symbol=command.symbol,
                    side=command.side,
                    offset=command.offset,
                    quantity=command.quantity,
                    exact_quantity=command.exact_quantity,
                    funding_order_ids=command.funding_order_ids,
                )
            )
            staged.accept(command.order_id)
        self._rotation_attempted = True
        self._failed = True
        for command in commands:
            self.session.submit(command)
        self.oms = staged
        self._rotation_commands.update({command.order_id: command for command in commands})
        self._closes.update({command.order_id: execution_close for command in commands})
        self._current_rotation = tuple(command.order_id for command in commands)
        self._failed = False
        return sell, buy

    def apply_report(self, report: ExecutionReport) -> None:
        report = ExecutionReport.model_validate(report.model_dump())
        if report.gateway_id != self.gateway_id:
            raise ValueError("foreign gateway")
        previous = self._reports.get(report.report_id)
        if previous is not None:
            if previous != report:
                raise ValueError("conflicting report identity")
            return
        command = self._rotation_commands.get(report.order_id) or self._cash_commands.get(
            report.order_id
        )
        close = self._closes.get(report.order_id)
        if command is None:
            command = self.command
            close = self.execution_close
        if command is None or close is None or report.order_id != command.order_id:
            raise ValueError("unknown order")
        if command.funding_order_ids:
            commands = {item.order_id: item for item in self.commands}
            if command.side != "BUY" or any(
                (funding := commands.get(order_id)) is None
                or funding.side != "SELL"
                or funding.as_of != command.as_of
                or funding.timing != command.timing
                or self._closes.get(order_id) != close
                for order_id in command.funding_order_ids
            ):
                raise ValueError("invalid funding command")
        oms = self.oms._fork()
        ledger = deepcopy(self.ledger)
        if report.kind == ExecutionReportKind.PLACED:
            oms.mark_placed(report.order_id, report.venue_clock)
        elif report.kind == ExecutionReportKind.FILL:
            if (
                (
                    report.venue_clock < close
                    if report.order_id in self._rotation_commands
                    else report.venue_clock != close
                )
                or report.venue_clock.time() != close.time()
                or report.trading_day != report.venue_clock.date()
                or (command.side == "BUY" and report.terminal is not True)
                or (command.side == "SELL" and report.terminal is False)
                or report.exact_quantity is None
                or report.price is None
                or report.quantity is None
                or report.fee is None
            ):
                raise ValueError("invalid close fill")
            fill = Fill(
                timestamp=report.venue_clock,
                trading_date=report.trading_day,
                fill_id=report.report_id,
                order_id=report.order_id,
                symbol=command.symbol,
                side=command.side,
                offset=command.offset,
                fill_price=report.price,
                fill_quantity=report.quantity,
                exact_quantity=report.exact_quantity,
                terminal=True,
                fee=report.fee,
            )
            if command.side == "SELL" and Decimal(fill.exact_quantity or "0") != Decimal(
                command.exact_quantity or "0"
            ):
                raise ValueError("sell must fill exact holdings")
            if command.funding_order_ids and any(
                oms.snapshot(order_id).status != "FILLED" for order_id in command.funding_order_ids
            ):
                raise ValueError("funding sell not filled")
            if command.funding_order_ids and any(
                not any(
                    r.order_id == order_id
                    and r.kind == ExecutionReportKind.FILL
                    and r.venue_clock == report.venue_clock
                    for r in self._reports.values()
                )
                for order_id in command.funding_order_ids
            ):
                raise ValueError("funding sell filled at a different close")
            if command.funding_order_ids:
                funding_reports = [
                    r
                    for r in self._reports.values()
                    if r.order_id in command.funding_order_ids
                    and r.kind == ExecutionReportKind.FILL
                    and r.venue_clock == report.venue_clock
                ]
                with localcontext() as context:
                    context.prec = 256
                    proceeds = sum(
                        (
                            Decimal(r.exact_quantity or "0") * Decimal(str(r.price))
                            - Decimal(str(r.fee))
                            for r in funding_reports
                        ),
                        Decimal(0),
                    )
                    cost = Decimal(fill.exact_quantity or "0") * Decimal(
                        str(fill.fill_price)
                    ) + Decimal(str(fill.fee))
                    if cost > proceeds:
                        raise ValueError("fill exceeds funding proceeds")
            if command.cash_budget is not None and Decimal(fill.exact_quantity or "0") * Decimal(
                str(fill.fill_price)
            ) + Decimal(str(fill.fee)) > Decimal(str(command.cash_budget)):
                raise ValueError("fill exceeds budget")
            oms.apply_fill(fill)
            ledger.apply_fill(fill)
        elif report.kind == ExecutionReportKind.CANCEL:
            oms.cancel(report.order_id, report.reason)
        elif report.kind == ExecutionReportKind.REJECT:
            oms.reject(report.order_id, report.reason or "rejected")
        elif report.kind != ExecutionReportKind.RECEIVED:
            raise ValueError("unsupported report")
        self.oms = oms
        self.ledger = ledger
        self._reports[report.report_id] = report.model_copy(deep=True)
        if report.kind in (
            ExecutionReportKind.FILL,
            ExecutionReportKind.CANCEL,
            ExecutionReportKind.REJECT,
        ):
            self._reservations.pop(report.order_id, None)
        if (
            report.kind in (ExecutionReportKind.CANCEL, ExecutionReportKind.REJECT)
            and command.funding_order_ids
            and all(
                oms.snapshot(order_id).status == "FILLED" for order_id in command.funding_order_ids
            )
        ):
            self._differences.append((report.order_id, report.reason or "rejected"))

    def drain(self) -> tuple[ExecutionReport, ...]:
        fills = []
        for report in self.session.reports():
            self.apply_report(report)
            if report.kind == ExecutionReportKind.FILL:
                fills.append(report)
        return tuple(fills)
