"""Settlement and intraday recovery for deterministic, isolated Tick simulations."""

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import date, datetime
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
from importlib.metadata import entry_points, version
from inspect import signature
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import ModuleType
from typing import Any, cast

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from joseph_mini.tick_strategy import TickCancelIntent, TickDecisionContext, TickOrderIntent


@dataclass(frozen=True)
class TickCheckpoint:
    """Save after settlement or a complete Tick group, or resume if neither is set."""

    path: Path
    after: date | None = None
    after_ticks: int | None = None

    @property
    def capturing(self) -> bool:
        return self.after is not None or self.after_ticks is not None

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path) or (
            self.after is not None and type(self.after) is not date
        ):
            raise ValueError("invalid tick checkpoint request")
        if self.after_ticks is not None and (
            self.after is not None or type(self.after_ticks) is not int or self.after_ticks <= 0
        ):
            raise ValueError("invalid tick checkpoint boundary")


def _json(value: Any, *, sort_keys: bool = False) -> bytes:
    return json.dumps(value, sort_keys=sort_keys, allow_nan=False, separators=(",", ":")).encode()


def _digest(value: Any) -> str:
    def encode(item: Any) -> Any:
        if isinstance(item, Fraction):
            return {
                "type": "fraction_v1",
                "numerator": str(item.numerator),
                "denominator": str(item.denominator),
            }
        if isinstance(item, datetime) and type(item).__module__ == "joseph_api.clock":
            return {"type": "epoch_ns_v1", "epoch_ns": str(cast(Any, item).epoch_ns)}
        if isinstance(item, BaseModel):
            return encode(item.model_dump(mode="python"))
        if is_dataclass(item) and not isinstance(item, type):
            return {field.name: encode(getattr(item, field.name)) for field in fields(item)}
        if isinstance(item, dict):
            return {key: encode(child) for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return [encode(child) for child in item]
        return item

    return sha256(
        _json(to_jsonable_python(encode(value), bytes_mode="base64"), sort_keys=True)
    ).hexdigest()


def json_object(value: Any) -> bytes:
    """Keep key order, rejecting implicit conversions such as tuple to list or date to str."""

    def validate(item: Any) -> None:
        if type(item) is dict:
            for key, child in item.items():
                if type(key) is not str:
                    raise ValueError("non-string checkpoint key")
                validate(child)
        elif type(item) is list:
            for child in item:
                validate(child)
        elif type(item) not in (str, int, float, bool, type(None)):
            raise ValueError("non-JSON checkpoint state")

    if type(value) is not dict:
        raise ValueError("expected a checkpoint state object")
    validate(value)
    return _json(value)


def implementation(modules: list[ModuleType], gateway: str, owner: str) -> list[Any]:
    """Bind the loaded plugin modules and installed execution distributions."""
    identity: list[Any] = [
        version(name) for name in ("joseph-mini", "joseph-api", "joseph-trading-gw")
    ]
    for module in modules:
        if not module.__file__:
            raise ValueError("checkpoint requires file-backed plugins")
        identity.append((module.__name__, sha256(Path(module.__file__).read_bytes()).hexdigest()))
    for group, name in (("joseph_trading_gw.gateways", gateway), ("joseph_oms.owners", owner)):
        (entry,) = entry_points(group=group, name=name)
        if entry.dist is None:
            raise ValueError("missing execution distribution")
        identity.append(
            (entry.value, entry.dist.name, entry.dist.version, entry.dist.read_text("RECORD"))
        )
    return identity


def write_checkpoint(path: Path, body: dict[str, Any]) -> None:
    """Publish one complete file without replacing an existing checkpoint."""
    encoded = _json(body)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(sha256(encoded).hexdigest().encode() + b"\n" + encoded)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _read(path: Path) -> dict[str, Any]:
    checksum, _, encoded = path.read_bytes().partition(b"\n")
    if checksum != sha256(encoded).hexdigest().encode():
        raise ValueError("damaged tick checkpoint")
    body = json.loads(encoded)
    if (
        type(body) is not dict
        or _json(body) != encoded
        or set(body) - {"feedback_format"}
        not in (
            {"binding", "day", "orders", "trace", "state"},
            {"binding", "after_ticks", "orders", "trace", "state"},
            {"binding", "day", "orders", "trace", "state", "clock_format"},
            {"binding", "after_ticks", "orders", "trace", "state", "clock_format"},
        )
        or body.get("feedback_format")
        not in (
            None,
            "checked_order_facts_v1",
            "checked_research_facts_v2",
            "checked_research_auto_v3",
        )
    ):
        raise ValueError("invalid tick checkpoint")
    return body


class TickJournal:
    """Replay only recorded strategy outputs through the ordinary validator and simulator."""

    def __init__(
        self,
        request: TickCheckpoint,
        strategy: Any,
        *,
        days: tuple[date, ...],
        identity: Any,
        precision: str = "microsecond",
        research: bool = False,
    ) -> None:
        self.strategy = strategy
        if precision not in ("microsecond", "nanosecond"):
            raise ValueError("unsupported tick checkpoint precision")
        self.precision = precision
        self.live: Callable[
            [TickDecisionContext], tuple[TickOrderIntent | TickCancelIntent, ...]
        ] = strategy.on_tick
        signature(strategy.checkpoint_state).bind()
        signature(strategy.restore_state).bind({})
        self.request = request
        self.restored = False
        self.trace = sha256()
        self.count = 0
        self.orders: dict[str, list[dict[str, Any]]] = {}
        self.saved = None
        self.include_feedback = request.capturing
        self.compact_facts = research and request.capturing
        self.auto_outcomes = False
        self._fact_digests: dict[str, tuple[tuple[Any, ...], str]] = {}
        self.day = request.after
        self.after_ticks = request.after_ticks
        if request.capturing:
            if request.path.exists() or request.path.is_symlink():
                raise FileExistsError("checkpoint already exists")
        else:
            self.saved = _read(request.path)
            feedback_format = self.saved.get("feedback_format")
            self.include_feedback = feedback_format is not None
            self.auto_outcomes = feedback_format == "checked_research_auto_v3"
            self.compact_facts = (
                self.auto_outcomes or feedback_format == "checked_research_facts_v2"
            )
            if self.compact_facts and not research:
                raise ValueError("research checkpoint requires its original mode")
            if self.saved.get("clock_format") != (
                "epoch_ns_v1" if precision == "nanosecond" else None
            ):
                raise ValueError("incompatible tick checkpoint clock format")
            if "after_ticks" in self.saved:
                self.after_ticks = self.saved["after_ticks"]
                if type(self.after_ticks) is not int or self.after_ticks <= 0:
                    raise ValueError("invalid tick checkpoint count")
            else:
                self.day = date.fromisoformat(self.saved["day"])
        if self.after_ticks is None:
            self.binding = _digest(
                ("tick-day-v2-ns" if precision == "nanosecond" else "tick-day-v1", identity, days)
            )
        else:
            self.binding = _digest(
                (
                    "tick-group-v2-ns" if precision == "nanosecond" else "tick-group-v1",
                    identity,
                    days,
                    self.after_ticks,
                )
            )
        if self.saved is not None:
            if self.saved["binding"] != self.binding or type(self.saved["orders"]) is not dict:
                raise ValueError("incompatible tick checkpoint")
            self.orders = self.saved["orders"]
        if self.after_ticks is None and self.day not in days[:-1]:
            raise ValueError("checkpoint requires a non-final trading day")

    def _fact_digest(self, key: str, values: tuple[Any, ...]) -> str:
        previous = self._fact_digests.get(key)
        if previous is not None and previous[0] == values:
            return previous[1]
        digest = _digest(values)
        self._fact_digests[key] = values, digest
        return digest

    def _account_facts(self, context: TickDecisionContext) -> dict[str, Any]:
        """Bind the same joined facts without serializing the whole report prefix per Tick."""
        if not self.compact_facts:
            account = asdict(context.account)
            for name in ("valuation", "margin_usage"):
                if account[name] is not None:
                    account[name].pop("binding_generation")
            return account
        facts = context.account
        if facts.valuation is None or facts.margin_usage is None:
            raise ValueError("research checkpoint requires joined account facts")
        account = {
            field.name: getattr(facts, field.name)
            for field in fields(facts)
            if field.name not in {"valuation", "margin_usage", "fills", "refusals"}
        }
        account["fills"] = self._fact_digest("fills", facts.fills)
        account["refusals"] = self._fact_digest("refusals", facts.refusals)
        joined = {
            "report_watermark": self._fact_digest(
                "report_watermark", facts.margin_usage.report_watermark
            ),
            "processed_fill_ids": self._fact_digest(
                "processed_fill_ids", facts.margin_usage.processed_fill_ids
            ),
        }
        for name in ("valuation", "margin_usage"):
            view = getattr(facts, name)
            account[name] = {
                **{
                    field.name: getattr(view, field.name)
                    for field in fields(view)
                    if field.name not in joined and field.name != "binding_generation"
                },
                **joined,
            }
        return account

    def decide(
        self, context: TickDecisionContext
    ) -> tuple[TickOrderIntent | TickCancelIntent, ...]:
        if self.restored:
            return self.live(context)
        # Hash each observation once, never the growing observation history.
        account = self._account_facts(context)
        # Binding generations are intentionally fresh for each replay session.
        # Their consistency is checked within a snapshot, not across sessions.
        for key in (
            "refusals",
            "active_orders",
            "cancellation_refusals",
            "active_orders_available",
        ):
            if not self.include_feedback or not account[key]:
                account.pop(key)
        self.trace.update(_digest((context.current, account)).encode())
        key = str(self.count)
        self.count += 1
        if self.saved is not None:

            def restore(item: dict[str, Any]) -> TickOrderIntent | TickCancelIntent:
                values = dict(item)
                if values.pop("_kind", None) == "cancel":
                    return TickCancelIntent(as_of=context.as_of, **values)
                if values.get("deadline") is not None:
                    if self.precision == "nanosecond":
                        tagged = values["deadline"]
                        if (
                            type(tagged) is not dict
                            or set(tagged) != {"type", "epoch_ns"}
                            or tagged["type"] != "epoch_ns_v1"
                        ):
                            raise ValueError("invalid exact deadline in checkpoint")
                        exact = import_module("joseph_api.clock").EpochNanosecond
                        raw = tagged["epoch_ns"]
                        if type(raw) is not str or str(int(raw)) != raw:
                            raise ValueError("invalid exact deadline in checkpoint")
                        values["deadline"] = exact(int(raw))
                    else:
                        values["deadline"] = datetime.fromisoformat(values["deadline"])
                return TickOrderIntent(as_of=context.as_of, **values)

            intents = tuple(restore(item) for item in self.orders.pop(key, []))
        else:
            intents = self.live(context)
        if intents and self.saved is None:
            self.orders[key] = []
            for intent in intents:
                values = {k: v for k, v in asdict(intent).items() if k != "as_of"}
                if isinstance(intent, TickCancelIntent):
                    values["_kind"] = "cancel"
                elif intent.deadline is None:
                    values.pop("deadline")
                else:
                    values["deadline"] = (
                        {
                            "type": "epoch_ns_v1",
                            "epoch_ns": str(cast(Any, intent.deadline).epoch_ns),
                        }
                        if self.precision == "nanosecond"
                        else intent.deadline.isoformat()
                    )
                self.orders[key].append(values)
        if intents:
            trace_intents = []
            for intent in intents:
                values = asdict(intent)
                if isinstance(intent, TickCancelIntent):
                    values["_kind"] = "cancel"
                elif intent.deadline is None:
                    values.pop("deadline")
                trace_intents.append(values)
            self.trace.update(_digest((key, trace_intents)).encode())
        return intents

    def record_auto(self, outcome: dict[str, Any]) -> None:
        """Bind actual dispatch results even when the parent is refused on the final Tick."""
        if self.restored or not self.compact_facts:
            return
        if self.request.capturing:
            self.auto_outcomes = True
        if self.auto_outcomes:
            self.trace.update(_digest(("auto_orders_v1", outcome)).encode())

    def settled(self, day: date, result: Any, engine: Any) -> bool:
        """Return true only when this process has saved its last settled day."""
        if self.restored:
            return False
        self.trace.update(_digest((day, result)).encode())
        if day != self.day:
            return False
        body = self._complete(engine, {"day": day.isoformat()})
        if body is None:
            return False
        write_checkpoint(self.request.path, body)
        return True

    def stepped(self, at: datetime, port: Any, engine: Any) -> dict[str, Any] | None:
        """Bind post-step facts before saving or re-enabling strategy callbacks."""
        if self.restored or self.count != self.after_ticks:
            raise ValueError("tick checkpoint group count changed")
        view = port.checkpoint_snapshot(at)
        self.trace.update(
            _digest(
                (
                    at,
                    view.account.ledger_revision,
                    view.account.valuation_revision,
                    view.fills,
                    engine.order_owner.snapshot(),
                )
            ).encode()
        )
        if self.include_feedback:
            self.trace.update(
                _digest(
                    tuple(
                        getattr(view, name, ())
                        for name in ("active_orders", "refusals", "cancellation_refusals")
                    )
                ).encode()
            )
        return self._complete(engine, {"after_ticks": self.count})

    def _complete(self, engine: Any, boundary: dict[str, Any]) -> dict[str, Any] | None:
        progress, fills = engine.order_owner.report_progress()
        if progress is None or fills is None:
            raise ValueError("missing checked report progress")
        self.trace.update(
            _digest((progress, sorted(fills), sorted(engine.unfinished_contracts))).encode()
        )
        if self.saved is None:
            return {
                "binding": self.binding,
                **({"clock_format": "epoch_ns_v1"} if self.precision == "nanosecond" else {}),
                "feedback_format": (
                    "checked_research_auto_v3"
                    if self.auto_outcomes
                    else "checked_research_facts_v2"
                    if self.compact_facts
                    else "checked_order_facts_v1"
                ),
                **boundary,
                "orders": self.orders,
                "trace": self.trace.hexdigest(),
                "state": json.loads(json_object(self.strategy.checkpoint_state())),
            }
        if self.orders or self.trace.hexdigest() != self.saved["trace"]:
            raise ValueError("tick checkpoint replay diverged")
        state = json_object(self.saved["state"])
        self.strategy.restore_state(json.loads(state))
        if json_object(self.strategy.checkpoint_state()) != state:
            raise ValueError("strategy failed to restore checkpoint")
        self.saved = None
        self.restored = True
        return None
