"""Day-boundary recovery for deterministic, isolated Tick simulations."""

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date
from hashlib import sha256
from importlib.metadata import entry_points, version
from inspect import signature
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import ModuleType
from typing import Any

from pydantic_core import to_jsonable_python

from joseph_mini.tick_strategy import TickDecisionContext, TickOrderIntent


@dataclass(frozen=True)
class TickCheckpoint:
    """Save after the indicated settlement, or resume from path when after is omitted."""

    path: Path
    after: date | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path) or (
            self.after is not None and type(self.after) is not date
        ):
            raise ValueError("invalid tick checkpoint request")


def _json(value: Any, *, sort_keys: bool = False) -> bytes:
    return json.dumps(value, sort_keys=sort_keys, allow_nan=False, separators=(",", ":")).encode()


def _digest(value: Any) -> str:
    return sha256(_json(to_jsonable_python(value, bytes_mode="base64"), sort_keys=True)).hexdigest()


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


def _write(path: Path, body: dict[str, Any]) -> None:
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
        or set(body) != {"binding", "day", "orders", "trace", "state"}
    ):
        raise ValueError("invalid tick checkpoint")
    return body


class TickJournal:
    """Replay only recorded strategy outputs through the ordinary validator and simulator."""

    def __init__(
        self, request: TickCheckpoint, strategy: Any, *, days: tuple[date, ...], identity: Any
    ) -> None:
        self.strategy = strategy
        self.live: Callable[[TickDecisionContext], tuple[TickOrderIntent, ...]] = strategy.on_tick
        signature(strategy.checkpoint_state).bind()
        signature(strategy.restore_state).bind({})
        self.request = request
        self.binding = _digest(("tick-day-v1", identity, days))
        self.restored = False
        self.trace = sha256()
        self.count = 0
        self.orders: dict[str, list[dict[str, Any]]] = {}
        self.saved = None
        if request.after is None:
            self.saved = _read(request.path)
            if self.saved["binding"] != self.binding or type(self.saved["orders"]) is not dict:
                raise ValueError("incompatible tick checkpoint")
            self.orders = self.saved["orders"]
            self.day = date.fromisoformat(self.saved["day"])
        else:
            if request.path.exists() or request.path.is_symlink():
                raise FileExistsError("checkpoint already exists")
            self.day = request.after
        if self.day not in days[:-1]:
            raise ValueError("checkpoint requires a non-final trading day")

    def decide(self, context: TickDecisionContext) -> tuple[TickOrderIntent, ...]:
        if self.restored:
            return self.live(context)
        # Hash each observation once, never the growing observation history.
        self.trace.update(_digest((context.current, context.account)).encode())
        key = str(self.count)
        self.count += 1
        if self.saved is not None:
            intents = tuple(
                TickOrderIntent(as_of=context.as_of, **item) for item in self.orders.pop(key, [])
            )
        else:
            intents = self.live(context)
        if intents and self.saved is None:
            self.orders[key] = [
                {k: v for k, v in asdict(intent).items() if k != "as_of"} for intent in intents
            ]
        if intents:
            self.trace.update(_digest((key, intents)).encode())
        return intents

    def settled(self, day: date, result: Any, engine: Any) -> bool:
        """Return true only when this process has saved its last settled day."""
        self.trace.update(_digest((day, result)).encode())
        if day != self.day:
            return False
        progress, fills = engine.order_owner.report_progress()
        if progress is None or fills is None:
            raise ValueError("missing checked report progress")
        self.trace.update(
            _digest((progress, sorted(fills), sorted(engine.unfinished_contracts))).encode()
        )
        if self.saved is None:
            _write(
                self.request.path,
                {
                    "binding": self.binding,
                    "day": day.isoformat(),
                    "orders": self.orders,
                    "trace": self.trace.hexdigest(),
                    "state": json.loads(json_object(self.strategy.checkpoint_state())),
                },
            )
            return True
        if self.orders or self.trace.hexdigest() != self.saved["trace"]:
            raise ValueError("tick checkpoint replay diverged")
        state = json_object(self.saved["state"])
        self.strategy.restore_state(json.loads(state))
        if json_object(self.strategy.checkpoint_state()) != state:
            raise ValueError("strategy failed to restore checkpoint")
        self.saved = None
        self.restored = True
        return False
