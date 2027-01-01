"""Resolve target identities against one decision cutoff and delegate sizing to Portfolio."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from math import isfinite
from typing import Any

from joseph_mini.futures_inputs import FuturesInputs
from joseph_mini.portfolio import Allocation, InstanceAllocation, SettledLots
from joseph_mini.weight_types import (
    DailySnapshot,
    WeightStrategyError,
)


@dataclass(frozen=True)
class _PreparedPhysicalTarget:
    contract: str | None
    quantity: float | None


@dataclass(frozen=True)
class _PreparedCompositeTarget:
    as_of: datetime
    contract: str
    product: str
    weight: float
    quantity: float = 0.0


def _prepare_composite(
    builder: Any,
    as_of: datetime,
    signals: Sequence[Mapping[str, Any]],
    context: Any,
    products: tuple[str, ...],
    *,
    deferred: bool = False,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Resolve all contributions before asking the strategy to allocate."""
    from joseph_alpha.identity import SignalTarget, compose_targets  # type: ignore[import-untyped]

    resolved = []
    product_map: dict[str, str] = {}
    source_map: dict[str, list[dict[str, Any]]] = {}
    for item in signals:
        if not isinstance(item, Mapping) or set(item) != {"signal", "as_of", "selector", "weight"}:
            raise WeightStrategyError("invalid composite signal")
        stamp, selector, weight = item["as_of"], item["selector"], item["weight"]
        if (
            not isinstance(stamp, datetime)
            or stamp.utcoffset() is None
            or stamp.astimezone(UTC) != as_of.astimezone(UTC)
            or not isinstance(selector, str)
            or not selector.strip()
            or isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not isfinite(weight)
        ):
            raise WeightStrategyError("invalid composite signal")
        contract, product = context.composite_identity(selector, as_of)
        if product not in products or (
            contract in product_map and product_map[contract] != product
        ):
            raise WeightStrategyError("ambiguous composite product mapping")
        product_map[contract] = product
        resolved.append(SignalTarget(item["signal"], stamp, contract, weight))
        source_map.setdefault(contract, []).append(dict(item))
    combined = compose_targets(resolved)
    for item in combined:
        price, multiplier = (
            context.price(item.contract, as_of),
            context.multiplier(item.contract, as_of),
        )
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) or v <= 0
            for v in (price, multiplier)
        ):
            raise WeightStrategyError("invalid composite sizing inputs")
    build = getattr(builder, "build_composite_targets", None)
    if not callable(build):
        raise WeightStrategyError("composite strategy requires build_composite_targets")
    pairs = (
        [
            (
                _PreparedCompositeTarget(
                    as_of, item.contract, product_map[item.contract], item.weight
                ),
                item,
            )
            for item in combined
        ]
        if deferred
        else list(build(as_of, resolved, product_map, _TargetView(context)))
    )
    if len(pairs) != len(combined):
        raise WeightStrategyError("invalid composite target count")
    weights, targets, sources = [], [], []
    for pair, expected in zip(pairs, combined, strict=True):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise WeightStrategyError("invalid composite target")
        target, actual = pair
        product = product_map[expected.contract]
        qty = getattr(target, "quantity", None)
        if (
            actual != expected
            or getattr(target, "as_of", None) != as_of
            or getattr(target, "contract", None) != expected.contract
            or getattr(target, "product", None) != product
            or getattr(target, "weight", None) != expected.weight
            or isinstance(qty, bool)
            or not isinstance(qty, (int, float))
            or not isfinite(qty)
        ):
            raise WeightStrategyError("invalid composite target")
        weights.append((product, expected.weight))
        targets.append(target)
        sources.append(source_map[expected.contract])
    return weights, targets, sources


@dataclass(frozen=True, slots=True)
class TargetContext:
    """Host-side target resolution and evidence bound to one decision cutoff."""

    inputs: FuturesInputs
    _day: date
    _as_of: datetime
    _snapshot: DailySnapshot | None = None

    _visible_products: dict[tuple[str, datetime], str] | None = None
    _settled_sizing: bool = False
    _settled_results: Mapping[str, SettledLots] | None = None

    policy: Allocation | None = None

    def _require_cutoff(self, as_of: datetime) -> None:
        if (
            not isinstance(as_of, datetime)
            or as_of.utcoffset() is None
            or as_of.astimezone(UTC) != self._as_of.astimezone(UTC)
        ):
            raise WeightStrategyError("TargetContext requires the host's decision cutoff")

    def snapshot_for_target(self, product: str, contract: str, as_of: datetime) -> DailySnapshot:
        """Bind a physical target to its unique same-day selection evidence."""
        from joseph_mini.daily_futures import _physical_matches_product

        self._require_cutoff(as_of)
        matches = [
            (selector, snapshot)
            for (day, selector), snapshot in self.inputs.selector_history().items()
            if day == self._day and snapshot.contract == contract
        ]
        if len(matches) != 1:
            raise WeightStrategyError(f"missing or ambiguous selection evidence for {contract}")
        selector, snapshot = matches[0]
        if (
            selector != snapshot.selector
            or snapshot.day != self._day
            or (
                self._snapshot is not None
                and (
                    snapshot.previous_day != self._snapshot.previous_day
                    or snapshot.cutoff != self._snapshot.cutoff
                )
            )
        ):
            raise WeightStrategyError(f"selection evidence has invalid session for {contract}")
        if snapshot.selector == contract and snapshot.receipt is None:
            if snapshot.cutoff > as_of or not _physical_matches_product(contract, product):
                raise WeightStrategyError(f"invalid fixed contract evidence for {contract}")
        else:
            resolved, resolved_product = self.composite_identity(snapshot.selector, as_of)
            if resolved != contract or (
                resolved_product != product and snapshot.selector != product
            ):
                raise WeightStrategyError(f"selection evidence conflicts with target {contract}")
        return snapshot

    def main(self, product: str, as_of: datetime) -> str | None:
        self._require_cutoff(as_of)
        if self.inputs.products.count(product) > 1:
            raise WeightStrategyError(f"ambiguous product {product} requires explicit selectors")
        if self.inputs.settled_open and self.inputs.selector_history():
            from joseph_mini.daily_futures import _physical_matches_product

            matches = set()
            for (day, selector), snapshot in self.inputs.selector_history().items():
                if day != self._day or snapshot.contract is None:
                    continue
                if selector == snapshot.contract and snapshot.receipt is None:
                    if snapshot.cutoff > as_of:
                        raise WeightStrategyError("fixed contract is not yet available")
                    if product in self.inputs.products and _physical_matches_product(
                        selector, product
                    ):
                        matches.add(selector)
                else:
                    contract, resolved_product = self.composite_identity(selector, as_of)
                    if resolved_product == product or selector == product:
                        matches.add(contract)
            if len(matches) > 1:
                raise WeightStrategyError(
                    f"ambiguous product {product} requires explicit selectors"
                )
            if matches:
                return next(iter(matches))
            return None
        if self._snapshot is not None:
            selector = self._snapshot.selector
            instrument = selector.rsplit(".", 1)[-1]
            suffix = instrument.removeprefix(product.rsplit(".", 1)[-1])
            if product != selector and not (
                product in self.inputs.products
                and suffix != instrument
                and suffix
                and (suffix[0].isdigit() or suffix[0] in "%@$*")
            ):
                return None
            return self._snapshot.contract
        return None

    def composite_identity(self, selector: str, as_of: datetime) -> tuple[str, str]:
        self._require_cutoff(as_of)
        snapshot = self.inputs.selector_history().get((self._day, selector))
        if snapshot is None and self._snapshot is not None:
            # Backward-compatible product alias is allowed only when exactly one
            # resolved selector is backed by an admitted product row.
            matches = []
            for (day, name), candidate in self.inputs.selector_history().items():
                if day == self._day and candidate.contract is not None:
                    try:
                        contract, product = self.composite_identity(name, as_of)
                    except WeightStrategyError:
                        continue
                    if selector == product:
                        matches.append((contract, product))
            if len(matches) == 1 and self.inputs.products.count(selector) == 1:
                return matches[0]
        if snapshot is None or snapshot.contract is None:
            raise WeightStrategyError("composite selector has no authoritative mapping")
        resolved_product = self._snapshot_product(snapshot, as_of)
        if snapshot.receipt is not None and snapshot.receipt.rule == "fixed":
            import json

            fields = dict(snapshot.receipt.filters)
            catalog_product = fields.get("catalog_product")
            try:
                peers = json.loads(fields["catalog_peers"])
            except (KeyError, ValueError, TypeError) as exc:
                raise WeightStrategyError("invalid fixed catalog receipt") from exc
            if (
                not isinstance(catalog_product, str)
                or not catalog_product
                or not isinstance(peers, list)
                or snapshot.contract not in peers
                or any(not isinstance(item, str) or not item for item in peers)
            ):
                raise WeightStrategyError("invalid fixed catalog receipt")
            for (snapshot_day, _), other in self.inputs.selector_history().items():
                if (
                    snapshot_day != self._day
                    or other is snapshot
                    or other.receipt is None
                    or other.contract is None
                ):
                    continue
                other_product = self._snapshot_product(other, as_of)
                if other.receipt.rule == "fixed":
                    other_catalog = dict(other.receipt.filters).get("catalog_product")
                    if not other_catalog:
                        raise WeightStrategyError("invalid fixed catalog receipt")
                    if (other_catalog == catalog_product) != (other_product == resolved_product):
                        raise WeightStrategyError(
                            "fixed contract product conflicts with catalog authority"
                        )
                elif (
                    other.contract in peers
                    and set(snapshot.receipt.input_identities).intersection(
                        other.receipt.input_identities
                    )
                    and other_product != resolved_product
                ):
                    raise WeightStrategyError(
                        "fixed contract product conflicts with catalog authority"
                    )
        return snapshot.contract, resolved_product

    def _snapshot_product(self, snapshot: DailySnapshot, as_of: datetime) -> str:
        if snapshot.contract is None or snapshot.cutoff > as_of:
            raise WeightStrategyError("composite selector is not yet available")
        receipt = snapshot.receipt
        if receipt is None and snapshot.declared_product is None:
            raise WeightStrategyError("composite selector lacks authority receipt")
        if receipt is not None and (
            receipt.day != snapshot.day
            or receipt.previous_day != snapshot.previous_day
            or receipt.selector != snapshot.selector
            or receipt.instance != (self.inputs.instance or self.inputs.identity)
            or receipt.cutoff != snapshot.cutoff
        ):
            raise WeightStrategyError("composite selector receipt conflicts with snapshot")
        # Reuse only validated product evidence from the same immutable input window.
        key = (snapshot.contract, snapshot.cutoff)
        if self._visible_products is not None and key in self._visible_products:
            cached_product = self._visible_products[key]
            if (
                snapshot.declared_product is not None
                and cached_product != snapshot.declared_product
            ):
                raise WeightStrategyError("invalid contract product evidence")
            return cached_product
        products = self.inputs.visible_products(snapshot.contract, self._day, snapshot.cutoff)
        if len(products) != 1:
            raise WeightStrategyError("missing or conflicting contract product evidence")
        product = next(iter(products))
        if (
            not isinstance(product, str)
            or product not in self.inputs.products
            or (snapshot.declared_product is not None and product != snapshot.declared_product)
        ):
            raise WeightStrategyError("invalid contract product evidence")
        if self._visible_products is not None:
            self._visible_products[key] = product
        return product

    def price(self, contract: str, as_of: datetime) -> float:
        self._require_cutoff(as_of)
        return self.inputs._bar(
            self._day, self.inputs._local(self._as_of), contract, self._as_of
        ).close

    def multiplier(self, contract: str, as_of: datetime) -> float:
        self._require_cutoff(as_of)
        return float(self.inputs._economic_field(self._day, contract, "multiplier", self._as_of))

    @property
    def allocation(self) -> InstanceAllocation:
        if self.policy is None:
            raise WeightStrategyError("allocation policy is unavailable")
        return InstanceAllocation(self.policy, self.inputs.instance, self._settled_results)


class _AllocationView:
    """Expose sizing without the portfolio's account or share controls."""

    __slots__ = ("_allocation",)

    def __init__(self, allocation: InstanceAllocation) -> None:
        self._allocation = allocation

    def target(
        self,
        product: str,
        contract: str,
        weight: float,
        price: float,
        multiplier: float,
    ) -> float:
        return self._allocation.target(product, contract, weight, price, multiplier)


class _TargetView:
    """The strategy's target protocol delegates all lookups to the same cutoff."""

    __slots__ = ("_context",)

    def __init__(self, context: TargetContext) -> None:
        self._context = context

    def main(self, product: str, as_of: datetime) -> str | None:
        return self._context.main(product, as_of)

    def price(self, contract: str, as_of: datetime) -> float:
        return self._context.price(contract, as_of)

    def multiplier(self, contract: str, as_of: datetime) -> float:
        return self._context.multiplier(contract, as_of)

    @property
    def allocation(self) -> _AllocationView:
        return _AllocationView(self._context.allocation)
