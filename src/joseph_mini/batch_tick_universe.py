"""Host-owned preparation of Tick Universe inputs and decisions."""

from collections.abc import Mapping
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any, NoReturn
from zoneinfo import ZoneInfo

from joseph_dal import CoverageCell
from joseph_dal.universe_filter import DataError, NormalNull, Resolved, activate_filters
from pydantic_core import to_jsonable_python

from joseph_mini.batch_admission import AdmissionState
from joseph_mini.batch_config import BatchConfig, canonical_physical_product
from joseph_mini.batch_providers import BatchError
from joseph_mini.batch_tick_admission import reject_submicrosecond
from joseph_mini.capabilities import FUTURE_BAR, FUTURE_CONTRACT_CATALOG, TRADING_CALENDAR


@dataclass(frozen=True)
class TickUniversePreflight:
    modules: list[ModuleType]
    providers: dict[str, Any]
    selector: str
    research: bool

    @classmethod
    def validate(
        cls,
        config: BatchConfig,
        modules: list[ModuleType],
        providers: dict[str, Any],
        memory: bool,
        selector: str,
    ) -> "TickUniversePreflight":
        dal = config.dal
        profile = config.tick_replay
        assert profile is not None
        research = profile.research_mode == "im-b"
        if research != dal.research_futures_catalog:
            raise BatchError("tick Universe research requires explicit research catalog admission")
        if research and (dal.manifest is None or dal.research_inputs is None):
            raise BatchError("tick Universe research requires a bound research input manifest")
        if not research and dal.research_inputs is not None:
            raise BatchError("strict tick Universe does not accept research input assumptions")
        if (
            memory
            or dal.memory_future_bars
            or dal.future_bar_roles is not None
            or dal.corporate_actions is not None
            or len(dal.sources) != 3
            or TRADING_CALENDAR not in dal.sources
            or FUTURE_CONTRACT_CATALOG not in dal.sources
            or FUTURE_BAR not in dal.sources
            or profile.capability in dal.sources
            or any(len(names) != 1 for names in dal.sources.values())
        ):
            raise BatchError("tick Universe requires one offline source per selection capability")
        for capability, (name,) in dal.sources.items():
            registration = providers[name]
            if registration.transports != ("file",):
                raise BatchError(f"tick Universe source for {capability} must be file-only")
            if dal.manifest is None:
                spec = getattr(registration.provider, "row_spec", None)
                settings = dal.providers.get(name, {})
                if (
                    capability not in dal.revisions
                    and capability not in dal.replay_manifests
                    and (
                        getattr(spec, "evidence_type", None) != "snapshot"
                        or not settings.get("pin")
                        or not settings.get("root")
                    )
                ):
                    raise BatchError(f"tick Universe requires a fixed input for {capability}")
        if not config.decision_cutoffs:
            raise BatchError("tick Universe requires explicit decision_cutoffs")
        return cls(modules, providers, selector, research)


@dataclass(frozen=True)
class _Decision:
    day: date
    previous_day: date
    cutoff: datetime
    inputs: dict[str, Any]
    filters: dict[str, Any]
    result: Resolved | NormalNull | DataError


@dataclass(frozen=True)
class _CalendarDay:
    trading: bool
    available_at: datetime
    source_at: datetime
    provenance: dict[str, Any]


@dataclass(frozen=True)
class _Admission:
    selector: str
    instance: str
    research: bool
    research_warning: dict[str, Any] | None
    calendar: dict[date, _CalendarDay]
    provenance: list[dict[str, Any]]
    decisions: tuple[_Decision, ...]

    def _error(self) -> str | None:
        for decision in self.decisions:
            result = decision.result
            if isinstance(result, DataError):
                return f"tick Universe {self.selector} on {decision.day}: {result.cause}"
        return None

    def prepare_report(self) -> dict[str, Any]:
        error = self._error()
        report = to_jsonable_python(
            {
                "status": "failed" if error else "prepared",
                "error": error,
                "warnings": [self.research_warning] if self.research_warning else [],
                "stages": [
                    {"name": "calendar-planning", "status": "completed"},
                    {"name": "universe-admission", "status": "failed" if error else "completed"},
                    {"name": "execution-cost-admission", "status": "deferred"},
                ],
                "universe": {
                    "selector": self.selector,
                    "instance": self.instance,
                    "policy": "im-b" if self.research else "strict",
                    "calendar": [
                        {"day": day, **asdict(row)} for day, row in sorted(self.calendar.items())
                    ],
                    "inputs": self.provenance,
                    "decisions": [
                        {
                            "day": item.day,
                            "previous_day": item.previous_day,
                            "cutoff": item.cutoff,
                            "result": type(item.result).__name__,
                            **asdict(item.result),
                        }
                        for item in self.decisions
                    ],
                },
            }
        )
        if not isinstance(report, dict):
            raise BatchError("tick Universe preparation must produce an object")
        return report

    def require_execution_binding(self) -> NoReturn:
        error = self._error()
        if error:
            raise BatchError(error)
        for decision in self.decisions:
            if isinstance(decision.result, NormalNull):
                raise BatchError(
                    f"tick Universe {self.selector} on {decision.day}: {decision.result.reason}"
                )
        raise BatchError("tick Universe requires a host-admitted physical contract binding")


def _calendar_clock(value: Any) -> datetime:
    if isinstance(value, str):
        reject_submicrosecond(value)
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("calendar clock missing or invalid")
    return value


def _calendar_availability(
    row: Mapping[str, Any], stamp: datetime, day: date, zone: ZoneInfo, research: bool
) -> tuple[datetime, datetime]:
    observed = [_calendar_clock(stamp), _calendar_clock(row.get("known_at"))]
    for key in ("availability", "field_known_at"):
        fields = row.get(key)
        if fields is not None:
            if not isinstance(fields, Mapping) or "is_trading" not in fields:
                raise ValueError("calendar trading-status clock missing")
            observed.append(_calendar_clock(fields["is_trading"]))
    published = [
        _calendar_clock(row[key])
        for key in ("published_at", "historical_known_at")
        if row.get(key) is not None
    ]
    source_at = max([*observed, *published])
    if not research:
        return source_at, source_at
    # A recorded publication can describe an earlier revision. The current
    # row is usable only after its event, field and publication clocks agree
    # that the trading status was visible. Without a recorded publication, the
    # explicit research assumption only advances that day's own calendar.
    assumed = datetime.combine(day, time(9), zone)
    return (source_at if published else min(assumed, source_at)), source_at


def admit_tick_universe(
    config: BatchConfig,
    prepared: TickUniversePreflight,
    *,
    base_dir: Path,
    work_dir: Path,
) -> _Admission:
    """Run the existing Mini selector admission once for each checked decision."""
    from joseph_dal import parse_selector

    from joseph_mini.batch import _merged_events, _read_provenance
    from joseph_mini.batch_weight_replay import _admit_selector_inputs

    profile = config.tick_replay
    assert profile is not None and profile.window_start is not None
    assert config.start is not None and config.end is not None
    assert config.trading_sessions is not None and config.decision_cutoffs is not None
    product, _, _ = parse_selector(prepared.selector)
    template = config.trading_sessions.template()
    if prepared.research and (
        product != "CFFEX.IM"
        or template.timezone != "Asia/Shanghai"
        or tuple((w.start, w.end, w.previous_evening) for w in template.windows)
        != ((time(9, 30), time(11, 30), False), (time(13), time(15), False))
    ):
        raise BatchError("IM-B tick Universe requires its declared CFFEX IM trading sessions")
    if any(w.previous_evening for w in template.windows):
        raise BatchError("tick Universe requires a same-day session template")
    zone = ZoneInfo(template.timezone)
    open_at = min(w.start for w in template.windows)
    for day, cutoff in config.decision_cutoffs.items():
        if not (
            config.start <= day <= config.end
            and cutoff.utcoffset() is not None
            and cutoff.astimezone(zone).date() == day
            and cutoff <= datetime.combine(day, open_at, zone)
            and (day != config.start or cutoff <= profile.window_start)
            and (not prepared.research or cutoff == datetime.combine(day, time(9), zone))
        ):
            raise BatchError(f"invalid tick Universe decision cutoff for {day}")
    manifests = {}
    if config.dal.replay_manifests:
        # Bundle manifests are handled by AdmissionState. Legacy capability
        # manifests require the same scoping as the existing weight path.
        import json

        for capability, path in config.dal.replay_manifests.items():
            try:
                doc = json.loads((base_dir / path).read_text(encoding="utf-8"))
                if not isinstance(doc, dict):
                    raise TypeError("expected an object")
            except (OSError, TypeError, ValueError) as exc:
                raise BatchError(f"invalid DAL replay manifest for {capability}") from exc
            manifests[capability] = doc
    cache = (
        None if (config.dal.manifest or config.dal.revisions or manifests) else work_dir / "cache"
    )
    dal = config.dal
    if dal.manifest is not None and not dal.manifest.path.is_absolute():
        manifest = dal.manifest.model_copy(update={"path": base_dir / dal.manifest.path})
        dal = dal.model_copy(update={"manifest": manifest})
    admission_config = config.model_copy(update={"dal": dal})
    state = AdmissionState(admission_config, prepared.providers, base_dir, cache, manifests)
    calendar: dict[date, _CalendarDay] = {}

    def calendar_day(day: date) -> _CalendarDay:
        if day in calendar:
            return calendar[day]
        capability = TRADING_CALENDAR
        cell = CoverageCell(capability, day, None)
        try:
            provider, admitted = state.admit_cached(
                capability,
                {cell},
                work_dir=work_dir / "calendar" / day.isoformat(),
                cache_dir=cache,
            )
            with closing(_merged_events(capability, admitted, {cell})) as events:
                (entry,) = tuple(events)
            stamp, row = entry
            if (
                not isinstance(row, Mapping)
                or str(row.get("trade_date", row.get("day"))) != day.isoformat()
                or ("day" in row and str(row["day"]) != day.isoformat())
                or type(row.get("is_trading")) is not bool
            ):
                raise ValueError("expected one unambiguous trading-calendar row")
            available, observed = _calendar_availability(row, stamp, day, zone, prepared.research)
            item = _CalendarDay(
                row["is_trading"],
                available,
                observed,
                _read_provenance(capability, provider, admitted, state),
            )
        except (BatchError, TypeError, ValueError) as exc:
            raise BatchError(f"tick Universe calendar admission failed for {day}: {exc}") from exc
        calendar[day] = item
        return item

    def visible(day: date, cutoff: datetime) -> bool:
        item = calendar_day(day)
        if item.available_at > cutoff:
            raise BatchError(
                f"tick Universe calendar unavailable at decision for {day}: "
                f"{item.available_at.isoformat()} is after {cutoff.isoformat()}"
            )
        return item.trading

    instance = config.strategies[0].id
    active = activate_filters(["futures"])
    options = config.filters.filters.get("futures", {}) if config.filters else {}
    provenance: list[dict[str, Any]] = []
    decisions: list[_Decision] = []
    for offset in range((config.end - config.start).days + 1):
        day = config.start + timedelta(days=offset)
        if day not in config.decision_cutoffs:
            if calendar_day(day).trading:
                raise BatchError(f"missing tick Universe decision cutoff for {day}")
            continue
        cutoff = config.decision_cutoffs[day]
        if not visible(day, cutoff):
            raise BatchError(f"tick Universe decision is on a non-trading day: {day}")
        for offset in range(1, 32):
            previous = day - timedelta(days=offset)
            if visible(previous, cutoff):
                break
        else:
            raise BatchError(f"tick Universe has no admitted prior trading session for {day}")
        if "min_sessions_before_expiry" in options:
            need = options["min_sessions_before_expiry"] + 1
            future = day
            while need:
                future += timedelta(days=1)
                need -= visible(future, cutoff)
        sessions = tuple(
            sorted(d for d, row in calendar.items() if row.trading and previous <= d <= day)
        )
        schedule = {d: (row.trading, row.available_at) for d, row in calendar.items()}
        plugin, inputs, settings, _ = _admit_selector_inputs(
            prepared.selector,
            day=day,
            previous_day=previous,
            cutoff=cutoff,
            config=config,
            instance_id=instance,
            universe_plugins=active,
            admission_cache=state,
            work_dir=work_dir / "selection",
            cache=cache,
            manifests=manifests,
            calendar=sessions,
            expiry_schedule=schedule,
            provenance=provenance,
        )
        inputs["cutoff"] = cutoff
        result = plugin.resolve(day, previous, inputs, prepared.selector, instance, settings)
        if not isinstance(result, (Resolved, NormalNull, DataError)) or (
            isinstance(result, Resolved) and canonical_physical_product(result.contract) != product
        ):
            raise BatchError(f"invalid DAL Universe outcome for {day}")
        if isinstance(result, (Resolved, NormalNull)):
            receipt = result.receipt
            if (
                receipt.selector != prepared.selector
                or receipt.instance != instance
                or receipt.day != day
                or receipt.previous_day != previous
                or receipt.cutoff != cutoff
            ):
                raise BatchError(f"DAL Universe receipt differs from its decision on {day}")
        decisions.append(_Decision(day, previous, cutoff, inputs, settings, result))
        if isinstance(result, DataError):
            break
    if not decisions:
        raise BatchError("tick Universe requires an admitted trading day")
    return _Admission(
        prepared.selector,
        instance,
        prepared.research,
        dal.research_inputs.warning() if dal.research_inputs is not None else None,
        calendar,
        provenance,
        tuple(decisions),
    )


def run_tick_universe(
    config: BatchConfig, prepared: TickUniversePreflight, base_dir: Path, prepare_only: bool
) -> dict[str, Any]:
    with TemporaryDirectory(prefix="joseph-tick-universe-") as temporary:
        admission = admit_tick_universe(
            config, prepared, base_dir=base_dir, work_dir=Path(temporary)
        )
        if prepare_only:
            return admission.prepare_report()
        admission.require_execution_binding()
