"""Construct futures engine days from admitted inputs and record decision evidence."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time
from math import isclose, isfinite
from typing import TYPE_CHECKING, Any

from joseph_mini.futures_inputs import FuturesInputs
from joseph_mini.futures_targets import (
    TargetContext,
    _prepare_composite,
    _PreparedPhysicalTarget,
    _TargetView,
)
from joseph_mini.portfolio import Allocation, SettledLots, SettledSizing
from joseph_mini.trading.models import Bar, Position
from joseph_mini.trading.position import MarginRates
from joseph_mini.weight_types import (
    DailySnapshot,
    ReplayEvidence,
    WeightDecision,
    WeightStrategyError,
)

if TYPE_CHECKING:
    from joseph_mini.batch import TargetBuilder
    from joseph_mini.batch_replay import ReplayDay


def _opening_cutoffs(
    day: date,
    opportunities: Sequence[tuple[str, float, set[str], dict[str, Bar]]],
    unfinished: Iterable[str],
    bars_by_symbol: Mapping[str, Sequence[Bar]],
    aware: Any,
) -> dict[str, datetime]:
    cutoffs: dict[str, datetime] = {}
    for _, _, managed, bars in opportunities:
        for name in managed:
            bar = bars.get(name)
            if bar is None:
                raise WeightStrategyError(f"missing opening bar for {name} on {day}")
            at = aware(bar.open_time)
            cutoffs[name] = min(cutoffs.get(name, at), at)
    for name in unfinished:
        pending_bars = bars_by_symbol.get(name)
        if not pending_bars:
            raise WeightStrategyError(f"missing opening bar for {name} on {day}")
        at = aware(min(bar.open_time for bar in pending_bars))
        cutoffs[name] = min(cutoffs.get(name, at), at)
    return cutoffs


def _universe_evidence(
    snapshot: DailySnapshot | None,
) -> tuple[dict[str, str] | None, dict[str, Any] | None]:
    if snapshot is not None:
        receipt = snapshot.receipt
        if receipt is None:
            return None, None
        return {"name": receipt.rule, "version": receipt.plugin_version}, {
            "plugin": receipt.plugin,
            "rule": receipt.rule,
            "selector": receipt.selector,
            "instance": receipt.instance,
            "filters": dict(receipt.filters),
            "input_identities": list(receipt.input_identities),
            "day": receipt.day.isoformat(),
            "previous_day": receipt.previous_day.isoformat(),
            "cutoff": receipt.cutoff.isoformat(),
            "plugin_version": receipt.plugin_version,
        }
    return None, None


def _bars_of_the_day(day_bars: Mapping[str, Sequence[Bar]]) -> dict[datetime, dict[str, Bar]]:
    """Every bar of the day, by timestamp: the gateway fills a held order at its contract's next
    bar, not at the next decision, and an order can wait on a contract no decision names today."""
    grouped: dict[datetime, dict[str, Bar]] = {}
    for name in sorted(day_bars):
        for bar in day_bars[name]:
            grouped.setdefault(bar.timestamp, {})[name] = bar
    return grouped


@dataclass
class FuturesDayPlanner(ReplayEvidence):
    inputs: FuturesInputs
    allocation: Allocation
    builder: "TargetBuilder"
    opportunity_sizing: dict[tuple[date, int], tuple[str, float, float, float]] = field(
        default_factory=dict, init=False
    )
    _sizing_inputs: dict[str, tuple[str, float, float, float]] = field(
        default_factory=dict, init=False
    )

    def plan(
        self,
        day: date,
        decisions: Sequence[WeightDecision],
        positions: tuple[Position, ...],
        *,
        unfinished_contracts: Iterable[str] = (),
    ) -> "ReplayDay":
        """Build the engine's day using its prepared daily snapshot."""
        return self._plan(day, decisions, positions, unfinished_contracts)

    def _plan(
        self,
        day: date,
        decisions: Sequence[WeightDecision],
        positions: tuple[Position, ...],
        unfinished_contracts: Iterable[str],
        settled: "ReplayDay | None" = None,
    ) -> "ReplayDay":
        from joseph_mini.futures_host import FuturesHost

        post_close = (
            getattr(self.builder, "decision_timing", None) == "next_close"
            or self.inputs.settled_open
        )
        if self.inputs.settled_open:
            cutoff = (
                self.inputs.settlement_cutoffs.get(day) if self.inputs.settlement_cutoffs else None
            )
            if cutoff is None or cutoff.utcoffset() is None:
                raise WeightStrategyError(f"missing timezone-aware settlement cutoff for {day}")
            if any(
                decision.as_of.utcoffset() is None
                or decision.as_of < cutoff
                or self.inputs._local(decision.as_of).date() != day
                for decision in decisions
            ):
                raise WeightStrategyError("decision precedes settlement cutoff")
        if post_close:
            decisions = tuple(d for d in decisions if d.weights or d.composite)
        self.target_counts[day] = sum(
            len(decision.composite) if decision.composite is not None else len(decision.weights)
            for decision in decisions
        )
        has_day = self.inputs.has_day(day)
        snapshot = self.inputs.snapshot(day)
        # No contract-day rows today is legitimate only when the Universe resolved
        # nothing (the product is not listed yet), nothing is held, and no order
        # remains unfinished; otherwise missing rows must fail closed.
        unfinished_contracts = tuple(unfinished_contracts)
        if not has_day and (
            snapshot is None or snapshot.contract is not None or positions or unfinished_contracts
        ):
            raise WeightStrategyError(f"missing future-bar rows for {day}")
        if snapshot is None and decisions:
            raise WeightStrategyError("missing daily snapshot")
        held = {position.symbol for position in positions if position.quantity}
        # Overnight orders can fill before today's first target is executed.
        carried = held | set(unfinished_contracts)
        from joseph_mini.daily_futures import _physical_matches_product

        separate_legs: set[str] = set()
        for symbol in carried:
            matching_products = [
                product
                for product in self.inputs.products
                if _physical_matches_product(symbol, product)
            ]
            if not matching_products:
                raise WeightStrategyError(f"held contract {symbol} has no declared product")
            if len(matching_products) > 1:
                # The account can settle without assigning a carry to a strategy.
                # Repeated products require exact physical identities before trading.
                if (
                    self.inputs.settled_open
                    and isinstance(self.builder, FuturesHost)
                    and (
                        not decisions
                        or any(
                            current == day and item.contract == symbol
                            for (current, _), item in self.inputs.selector_history().items()
                        )
                    )
                ):
                    separate_legs.add(symbol)
                    continue
                raise WeightStrategyError(
                    f"held contract {symbol} requires explicit physical ownership"
                )
        opportunities: list[tuple[str, float, set[str], dict[str, Bar]]] = []
        opportunity_times: list[datetime] = []
        consumed = 0
        if snapshot is not None and any(
            decision.as_of.utcoffset() is None or decision.as_of < snapshot.cutoff
            for decision in decisions
        ):
            raise WeightStrategyError("decision precedes daily snapshot cutoff")
        decision_stamps = {self.inputs._local(decision.as_of) for decision in decisions}
        if (
            snapshot is not None
            and snapshot.contract is None
            and not (
                self.inputs.settled_open
                and any(
                    source_day == day and candidate.contract is not None
                    for (source_day, _), candidate in self.inputs.selector_history().items()
                )
            )
        ):
            if any(decision.composite for decision in decisions):
                from joseph_dal.universe_filter import Receipt

                receipt = snapshot.receipt
                if (
                    len(self.inputs.products) != 1
                    or not isinstance(receipt, Receipt)
                    or receipt.selector != snapshot.selector
                    or receipt.instance != (self.inputs.instance or self.inputs.identity)
                    or receipt.day != snapshot.day
                    or receipt.previous_day != snapshot.previous_day
                    or receipt.cutoff != snapshot.cutoff
                ):
                    raise WeightStrategyError("composite selector has no authoritative mapping")
                for decision in decisions:
                    for item in decision.composite or ():
                        if (
                            not isinstance(item, Mapping)
                            or set(item) != {"signal", "as_of", "selector", "weight"}
                            or not isinstance(item["signal"], str)
                            or not item["signal"]
                            or item["selector"] != snapshot.selector
                            or item["as_of"] != decision.as_of
                            or type(item["weight"]) not in (int, float)
                            or not isfinite(item["weight"])
                        ):
                            raise WeightStrategyError(
                                "composite selector has no authoritative mapping"
                            )
            from joseph_mini.daily_futures import _physical_matches_product

            selector_products = dict(
                zip(getattr(self.builder, "universe", ()), self.inputs.products, strict=False)
            )
            product = snapshot.declared_product or selector_products.get(snapshot.selector)
            if product is None and len(self.inputs.products) == 1:
                product = self.inputs.products[0]
            if product is None:
                raise WeightStrategyError("missing declared product for selector")
            known = {symbol for symbol in carried if _physical_matches_product(symbol, product)}
            if settled is None:
                rule, receipt = _universe_evidence(snapshot)
                self.universe.append(
                    {
                        "day": day.isoformat(),
                        "index": consumed,
                        "product": snapshot.selector,
                        "decision_id": None,
                        "version": None,
                        "status": "null",
                        "contract": None,
                        "gaps": [],
                        "rule": rule,
                        "receipt": receipt,
                    }
                )
            earliest = self.inputs._local(snapshot.cutoff)
            for symbol in sorted(carried & known):
                if self.inputs.settled_open and not decisions:
                    continue
                stamp = min(
                    (
                        bar.timestamp
                        for bar in self.inputs.bars_by_day.get(day, {}).get(symbol, ())
                        if bar.timestamp >= earliest
                    ),
                    default=None,
                )
                if self.inputs.settled_open:
                    stamp = self.inputs._local(decisions[0].as_of)
                if stamp is None:
                    continue
                opportunities.append(
                    (symbol, 0.0, {symbol}, self.inputs._opportunity(day, stamp, {symbol}))
                )
                opportunity_times.append(stamp)
            decisions = ()
        products_at_cutoff: dict[tuple[str, datetime], str] = {}
        for weight_decision in decisions:
            as_of, weights = weight_decision.as_of, weight_decision.weights
            stamp = self.inputs._local(as_of)
            context = TargetContext(
                self.inputs, day, as_of, snapshot, products_at_cutoff, policy=self.allocation
            )
            sources = None
            composite_targets = None
            if weight_decision.composite is not None:
                combined_weights, composite_targets, sources = _prepare_composite(
                    self.builder,
                    as_of,
                    weight_decision.composite,
                    context,
                    self.inputs.products,
                    deferred=self.inputs.settled_open,
                )
                weights = tuple(combined_weights)
            if not weights:
                continue
            # A resolved contract with no bar at the decision time cannot be priced; its
            # weight stays visible as a gap instead of reaching the builder.
            unpriced = {
                index
                for index, (product, _) in enumerate(weights)
                if (
                    resolved := (
                        composite_targets[index].contract
                        if composite_targets is not None
                        else context.main(product, as_of)
                    )
                )
                is not None
                and not self.inputs._has_price(day, stamp, resolved, as_of)
            }
            priced = [weight for index, weight in enumerate(weights) if index not in unpriced]
            if composite_targets is not None and unpriced:
                raise WeightStrategyError("composite contract has no admissible price")
            deferred = self.inputs.settled_open
            built = (
                composite_targets
                if composite_targets is not None
                else [
                    _PreparedPhysicalTarget(
                        contract := context.main(product, as_of),
                        0.0 if contract is not None else None,
                    )
                    for product, _ in priced
                ]
                if deferred
                else list(self.builder.build_targets(as_of, priced, _TargetView(context)))
                if priced
                else []
            )
            if len(built) != len(priced):
                raise WeightStrategyError("a target builder must return one target per weight")
            current_contracts = (
                {target.contract for target in composite_targets}
                if composite_targets is not None
                else set()
            )
            built = list(built)
            claimed_old: set[str] = set()
            for offset, (product, weight) in enumerate(weights):
                index = consumed + (
                    weight_decision.composite.index(sources[offset][0])
                    if sources is not None and weight_decision.composite is not None
                    else offset
                )
                if offset in unpriced:
                    resolved = context.main(product, as_of)
                    self.gaps.append(
                        {
                            "trading_date": day,
                            "decision_id": f"{day.isoformat()}#{index}",
                            "reason": f"no contract bar for {resolved} at the decision time",
                        }
                    )
                    continue
                target = built.pop(0)
                contract = getattr(target, "contract", None)
                quantity = getattr(target, "quantity", None)
                expected_contract = (
                    context.composite_identity(sources[offset][0]["selector"], as_of)[0]
                    if sources is not None
                    else context.main(product, as_of)
                )
                if contract != expected_contract:
                    raise WeightStrategyError(
                        "a target's contract must be the one the host resolved"
                    )
                if contract is not None and quantity is None:
                    raise WeightStrategyError("a sized target must carry the allocation's quantity")
                if contract is not None and quantity is not None and not deferred:
                    sizing = self._sizing_inputs.get(contract)
                    if sizing is None or sizing[:2] != (contract, weight):
                        sizing = (
                            contract,
                            weight,
                            context.price(contract, as_of),
                            context.multiplier(contract, as_of),
                        )
                        self._sizing_inputs[contract] = sizing
                    expected = self.allocation.sized(
                        product,
                        contract,
                        weight,
                        sizing[2],
                        sizing[3],
                        instance=self.inputs.instance,
                    )
                    if not isclose(quantity, expected):
                        raise WeightStrategyError(
                            "a target's quantity must come from the injected allocation"
                        )
                evidence_snapshot = snapshot if sources is None else None
                if self.inputs.settled_open and sources is None and contract is not None:
                    evidence_snapshot = context.snapshot_for_target(product, contract, as_of)
                rule, receipt = _universe_evidence(evidence_snapshot)
                receipts = []
                if sources is not None:
                    for item in sources[offset]:
                        source = self.inputs.selector_history().get((day, item["selector"]))
                        matching = (
                            [source]
                            if source is not None
                            else [
                                candidate
                                for (
                                    source_day,
                                    _,
                                ), candidate in self.inputs.selector_history().items()
                                if source_day == day and candidate.contract == contract
                            ]
                        )
                        for candidate in matching:
                            _, evidence = _universe_evidence(candidate)
                            if evidence is not None and evidence not in receipts:
                                receipts.append(evidence)
                self.universe.append(
                    {
                        "day": day.isoformat(),
                        "index": index,
                        "product": product,
                        "decision_id": None,
                        "version": None,
                        "status": "resolved",
                        "contract": contract,
                        "gaps": [],
                        "rule": rule,
                        "receipt": receipt,
                        **(
                            {
                                "contributions": [
                                    dict(item, as_of=item["as_of"].isoformat())
                                    for item in sources[offset]
                                ],
                                "receipts": receipts,
                            }
                            if sources is not None
                            else {}
                        ),
                    }
                )
                if contract is None or quantity is None:
                    self.gaps.append(
                        {
                            "trading_date": day,
                            "decision_id": f"{day.isoformat()}#{index}",
                            "reason": getattr(target, "reason", None)
                            or "universe gap: no effective main contract",
                        }
                    )
                    continue
                episode_share = self.allocation.episode_share(product, self.inputs.instance)
                self.opportunity_sizing[(day, len(opportunities))] = (
                    product,
                    weight,
                    context.price(contract, as_of),
                    context.multiplier(contract, as_of),
                )
                self.context[(day, len(opportunities))] = {
                    "share": episode_share,
                    "notional": episode_share * abs(weight),
                    "decision_id": f"{day.isoformat()}#{index}",
                }
                assert snapshot is not None
                from joseph_mini.daily_futures import _physical_matches_product

                old_contracts = {
                    symbol
                    for symbol in carried - current_contracts - claimed_old - separate_legs
                    if _physical_matches_product(symbol, product)
                }
                claimed_old.update(old_contracts)
                managed = {contract} | old_contracts
                opportunities.append(
                    (contract, quantity, managed, self.inputs._opportunity(day, stamp, managed))
                )
                opportunity_times.append(stamp)
            consumed += (
                len(weight_decision.composite)
                if weight_decision.composite is not None
                else len(weights)
            )
        # A futures slice is admitted in product order whatever order the
        # strategy listed it in; the engine itself keeps the order it is given.
        order = sorted(
            range(len(opportunities)),
            key=lambda i: (
                next(iter(opportunities[i][3].values())).timestamp,
                opportunities[i][0][6:-4],
                opportunities[i][0],
            ),
        )
        if order != list(range(len(opportunities))):
            for name in ("context", "opportunity_sizing"):
                table = getattr(self, name)
                setattr(
                    self,
                    name,
                    {
                        **{key: value for key, value in table.items() if key[0] != day},
                        **{
                            (day, new): table[(day, old)]
                            for new, old in enumerate(order)
                            if (day, old) in table
                        },
                    },
                )
            opportunities = [opportunities[i] for i in order]
            opportunity_times = [opportunity_times[i] for i in order]
        from joseph_mini.batch_replay import ReplayDay

        day_rows = tuple(self.inputs._day_rows(day))
        economics = {row["symbol"]: row for row in day_rows}
        stamps = {self.inputs._local(decision.as_of) for decision in decisions}
        stamps.update(
            bar.timestamp for bars in self.inputs.bars_by_day.get(day, {}).values() for bar in bars
        )
        required = carried | {name for _, _, managed, _ in opportunities for name in managed}
        # No opening or valuation exposure exists for a newly selected leg.
        # Its economics first become necessary at the post-settlement decision.
        first_use: dict[str, datetime] = {}
        if self.inputs.settled_open:
            for stamp, (_, _, managed, _) in zip(opportunity_times, opportunities, strict=True):
                for name in managed - carried:
                    first_use[name] = min(stamp, first_use.get(name, stamp))
        economic_updates = {}
        for stamp in stamps:
            due = {
                name
                for name, bars in self.inputs.bars_by_day.get(day, {}).items()
                if name in required
                and stamp >= first_use.get(name, stamp)
                and any(bar.timestamp == stamp for bar in bars)
            }
            for when, (_, _, managed, _) in zip(opportunity_times, opportunities, strict=True):
                if when == stamp:
                    due.update(managed)
            economic_updates[stamp] = {
                name: float(
                    self.inputs._economic_field(day, name, "multiplier", self.inputs._aware(stamp))
                )
                for name in due
            }
        for name in held | {opportunity[0] for opportunity in opportunities}:
            if name not in economics:
                raise WeightStrategyError(f"missing future-bar row for {name} on {day}")
        settlement_timestamp = self._settlement_time(
            day, day_rows, required, snapshot, stamps, decision_stamps, post_close
        )
        settlement_cutoff = self.inputs._aware(settlement_timestamp)
        # Do not re-read or report estimated settlement prices for the opening book.
        settled_prices = dict(settled.settlement_price) if settled is not None else {}
        settlement_prices = settled_prices | self.inputs._settlement_prices(
            day_rows, required - settled_prices.keys(), day, settlement_cutoff
        )
        default_fill_cutoff = self.inputs._aware(min(stamps, default=settlement_timestamp))
        fill_cutoffs: dict[str, datetime] = {}
        if (
            self.inputs.futures_terms is not None
            and getattr(self.builder, "decision_timing", None) == "next_open"
        ):
            fill_cutoffs = _opening_cutoffs(
                day,
                () if self.inputs.settled_open else opportunities,
                carried if self.inputs.settled_open else unfinished_contracts,
                self.inputs.bars_by_day.get(day, {}),
                self.inputs._aware,
            )
            # Settled openings are complete for carry. A decision-only leg has
            # no fill clock today, even if its valuation bar has an open_time.
            if not self.inputs.settled_open:
                opening_fallback = min(fill_cutoffs.values(), default=default_fill_cutoff)
                for name in required - fill_cutoffs.keys():
                    bars = self.inputs.bars_by_day.get(day, {}).get(name)
                    fill_cutoffs[name] = (
                        self.inputs._aware(min(bar.open_time for bar in bars))
                        if bars
                        else opening_fallback
                    )
        else:
            fill_cutoffs = dict.fromkeys(required, default_fill_cutoff)
        post_rates: dict[str, MarginRates] = {}
        if post_close and opportunity_times:
            index = self.inputs.calendar.index(day)
            if index + 1 < len(self.inputs.calendar):
                next_day = self.inputs.calendar[index + 1]
                decision_cutoff = self.inputs._aware(min(opportunity_times))
                # Resolve next-session terms for old legs only if still obligated
                # after today's fills, cancellations and settlement.
                planned = (
                    {name for name, _, _, _ in opportunities}
                    if self.inputs.settled_open
                    else required
                )
                post_rates = {
                    name: self.inputs._margin_rates(next_day, name, decision_cutoff)
                    for name in sorted(planned)
                }
        rates = {
            name: (
                post_rates[name]
                if post_close and name not in carried and name in post_rates
                else self.inputs._margin_rates(
                    day,
                    name,
                    self.inputs._aware(first_use[name]) if name in first_use else settlement_cutoff,
                )
            )
            for name in required
        }
        # Validate carry before multipliers. The same fill-time rates apply
        # whether or not the strategy makes its next decision after settlement.
        carry_rates = {
            name: self.inputs._margin_rates(day, name, fill_cutoffs[name])
            for name in required
            if name in carried
        }
        replay = ReplayDay(
            opportunities=opportunities,
            settlement_price=settlement_prices,
            margin_rates=rates,
            multiplier={
                name: float(
                    self.inputs._economic_field(
                        day,
                        name,
                        "multiplier",
                        self.inputs._aware(first_use[name])
                        if name in first_use
                        else settlement_cutoff,
                    )
                )
                for name in required
            },
            settlement_timestamp=settlement_timestamp,
            bars=list(_bars_of_the_day(self.inputs.bars_by_day.get(day, {})).values()),
            economic_updates=economic_updates,
            fill_margin_rates={
                name: (
                    carry_rates[name]
                    if name in carried
                    else rates[name]
                    if post_close
                    else self.inputs._margin_rates(day, name, fill_cutoffs[name])
                )
                for name in required
            },
            decision_times=opportunity_times if post_close else (),
            post_settlement_margin_rates=post_rates,
        )
        return replay

    def _settlement_time(
        self,
        day: date,
        day_rows: Sequence[Mapping[str, Any]],
        required: set[str],
        snapshot: DailySnapshot | None,
        stamps: set[datetime],
        decision_stamps: set[datetime],
        post_close: bool,
    ) -> datetime:
        """Resolve the account clock separately from price publication."""
        if self.inputs.settlement_cutoffs is not None:
            cutoff = self.inputs.settlement_cutoffs.get(day)
            if cutoff is None or cutoff.utcoffset() is None:
                raise WeightStrategyError(f"missing timezone-aware settlement cutoff for {day}")
            close = (
                self.inputs.session_close.get(day)
                if self.inputs.session_close is not None
                else None
            )
            if close is None or close.utcoffset() is None:
                raise WeightStrategyError(f"missing authoritative session close for {day}")
            session_end = self.inputs._local(close)
            settlement_timestamp = self.inputs._local(cutoff)
            if session_end.date() != day or settlement_timestamp <= session_end:
                raise WeightStrategyError(f"invalid settlement cutoff or session close for {day}")
            day_bars = self.inputs.bars_by_day.get(day, {})
            empty_universe = snapshot is not None and snapshot.contract is None and not required

            def physical_close(bar: Bar) -> datetime:
                row = self.inputs._bar_rows.get((day, bar.timestamp, bar.symbol), {})
                raw = row.get("physical_close")
                if raw is None:
                    return bar.timestamp
                if not self.inputs.settled_open or bar.execution_point != "valuation":
                    raise WeightStrategyError(f"invalid physical session close for {day}")
                actual = self.inputs._local(raw)
                if actual > bar.timestamp or actual.date() != day:
                    raise WeightStrategyError(f"invalid physical session close for {day}")
                return actual

            bars = [bar for values in day_bars.values() for bar in values]
            final_bar = max((physical_close(bar) for bar in bars), default=None)
            if final_bar != session_end and not (final_bar is None and empty_universe):
                raise WeightStrategyError(f"incomplete session close bars for {day}")
            if post_close:
                invalid_time = any(
                    bar.timestamp > settlement_timestamp
                    or (
                        bar.timestamp == settlement_timestamp
                        and not (
                            self.inputs.settled_open
                            and bar.execution_point == "valuation"
                            and physical_close(bar) == session_end
                        )
                    )
                    for bar in bars
                )
            else:
                invalid_time = any(
                    stamp >= settlement_timestamp for stamp in stamps | decision_stamps
                )
            if settlement_timestamp.date() != day or invalid_time:
                raise WeightStrategyError(f"invalid settlement cutoff for {day}")
        elif self.inputs.research:
            settlement_timestamp = datetime.combine(day, time(18))
            if any(
                bar.timestamp > settlement_timestamp
                for bars in self.inputs.bars_by_day.get(day, {}).values()
                for bar in bars
            ):
                raise WeightStrategyError(f"execution after research settlement cutoff for {day}")
        elif day_rows:
            settlement_timestamp = self.inputs._cutoff(day_rows)
            if settlement_timestamp.date() != day:
                raise WeightStrategyError(f"invalid settlement cutoff for {day}")
        else:
            # Empty day: the snapshot cutoff is when "nothing is listed" became known.
            assert snapshot is not None
            settlement_timestamp = self.inputs._local(snapshot.cutoff)
        return settlement_timestamp

    def build_settled_targets(
        self,
        day: date,
        as_of: datetime,
        weights: Mapping[str, float] | None,
        plan: "ReplayDay",
        equity: float,
        sizing: SettledSizing,
        composite: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Bind Portfolio results to real targets after the account settles."""
        results: dict[str, SettledLots] = {}
        contributions: dict[str, list[float]] = {}
        if composite is not None:
            resolution = TargetContext(self.inputs, day, as_of, self.inputs.snapshot(day), {})
            for signal in composite:
                contract, _ = resolution.composite_identity(signal["selector"], as_of)
                contributions.setdefault(contract, []).append(signal["weight"])
        for index, (contract, _, _, _) in enumerate(plan.opportunities):
            product, planned_weight, price, multiplier = self.opportunity_sizing[(day, index)]
            weight = planned_weight if weights is None else weights[product]
            if contract in results:
                raise WeightStrategyError("duplicate settled physical target")
            try:
                results[contract] = sizing.decide(
                    index,
                    product,
                    contract,
                    weight,
                    price,
                    multiplier,
                    equity,
                    contributions=tuple(contributions[contract]) if composite is not None else None,
                )
            except (KeyError, ValueError) as exc:
                raise WeightStrategyError(str(exc)) from exc
        if weights is not None and {result.product for result in results.values()} != set(weights):
            raise WeightStrategyError("settled feedback requires one opportunity per product")
        context = TargetContext(
            self.inputs, day, as_of, self.inputs.snapshot(day), {}, True, results, self.allocation
        )
        if composite is not None:
            _, targets, _ = _prepare_composite(
                self.builder, as_of, composite, context, self.inputs.products
            )
        else:
            ordered_weights = (
                list(weights.items())
                if weights is not None
                else [(result.product, result.weight) for result in results.values()]
            )
            targets = list(self.builder.build_targets(as_of, ordered_weights, _TargetView(context)))
        if len(targets) != len(results):
            raise WeightStrategyError("a target builder must return one target per physical leg")
        seen: set[str] = set()
        for target in targets:
            target_contract = getattr(target, "contract", None)
            if (
                not isinstance(target_contract, str)
                or target_contract not in results
                or target_contract in seen
            ):
                raise WeightStrategyError("a target's contract must be the one the host resolved")
            seen.add(target_contract)
            result = results[target_contract]
            price, multiplier = (
                context.price(target_contract, as_of),
                context.multiplier(target_contract, as_of),
            )
            if price != result.price or multiplier != result.multiplier:
                raise WeightStrategyError("settled target differs from prepared pricing")
            quantity = getattr(target, "quantity", None)
            if type(quantity) not in (int, float) or quantity != result.quantity:
                raise WeightStrategyError(
                    "a target's quantity must come from the injected allocation"
                )
        for index in range(len(plan.opportunities)):
            result = sizing.result(index)
            self.opportunity_sizing[(day, index)] = (
                result.product,
                result.weight,
                result.price,
                result.multiplier,
            )
