"""Trusted assembly of the opt-in Tick path for the standard Batch host."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from inspect import signature
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

from joseph_api import RevisionRecord
from joseph_dal import AdmissionRequest, BatchProviderRegistration, admit_capabilities

from joseph_mini.batch_config import BatchConfig, valid_instance_id, validate_tick_selection
from joseph_mini.batch_results import BatchInstanceResult
from joseph_mini.batch_tick_checkpoint import (
    TickCheckpoint,
    TickJournal,
    implementation,
    json_object,
    write_checkpoint,
)
from joseph_mini.batch_tick_costs import CheckedTickSessionFactory
from joseph_mini.batch_tick_day import drive_tick_day
from joseph_mini.batch_tick_terms import load_tick_terms
from joseph_mini.decision_host import registered_factory
from joseph_mini.oms.host import preflight_checked_owner
from joseph_mini.trading.day_engine import TradingDayEngine
from joseph_mini.trading.gateway_feed import GatewayFeed


class _Pause(Exception):
    """One host-owned signal. Keep private state out of clock errors and tracebacks."""

    body: dict[str, Any] | None = None

    def publish(self, path: Path) -> None:
        # The day engine re-raises the original signal chained from a failed restore.
        if self.__cause__ is not None:
            raise self.__cause__ from None
        if self.body is None:
            raise ValueError("missing intraday checkpoint")
        write_checkpoint(path, self.body)


@dataclass(frozen=True)
class _Preflight:
    modules: list[ModuleType]
    providers: dict[str, Any]
    provider: type[Any]
    encode: Callable[..., Any]
    mark: Callable[..., Any]
    factory: Callable[..., Any]
    account_id: str


def preflight_tick(config: BatchConfig, offline: dict[str, Any] | None = None) -> _Preflight:
    """Resolve actual host capabilities without opening any admitted input."""
    from joseph_trading_gw.host import discover_gateways

    from joseph_mini.batch import _load_plugins, batch_sources

    validate_tick_selection(config)
    profile = config.tick_replay
    if profile is None:
        raise ValueError("tick profile is required")
    if (
        len(config.strategies) != 1
        or len(config.accounts) != 1
        or config.decision_path is not None
        or config.factors
        or config.signal_generators
        or config.universe is not None
        or config.execution_params
        or config.execution != "immediate"
        or "execution" in config.model_fields_set
        or config.required_execution_features
        or any(
            name in config.model_fields_set or getattr(config, name) is not None
            for name in (
                "settlement_cutoffs",
                "decision_cutoffs",
                "close_confirmation_cutoffs",
                "session_close",
            )
        )
        or config.strategies[0].timers
        or config.trading_sessions is None
        or config.trading_gateway.params
        or config.accounts[0].fractional_diagnostic
        or config.accounts[0].leverage_limit is not None
        or config.strategies[0].accounts != [config.accounts[0].id]
    ):
        raise ValueError("tick batch requires one directly bound account and strategy")
    account = config.accounts[0]
    capital = account.initial_capital
    if (
        type(capital) not in (int, float)
        or not isfinite(capital)
        or capital <= 0
        or type(config.start) is not date
        or type(config.end) is not date
        or config.start > config.end
        or not valid_instance_id(config.strategies[0].id)
    ):
        raise ValueError("tick account, dates or strategy identity are invalid")
    config.trading_sessions.template()
    from joseph_mini.batch import CALENDAR

    required = {CALENDAR, profile.capability}
    if (
        len(required) != 2
        or set(config.dal.sources) != required
        or set(config.dal.revisions) != required
        or set(config.dal.expected_records) != required
        or config.dal.replay_manifests
        or config.dal.manifest is not None
        or config.dal.research_inputs is not None
        or config.dal.future_bar_roles is not None
        or config.dal.corporate_actions is not None
    ):
        raise ValueError("tick batch requires only independently pinned calendar and ticks")
    config.validate_routes()
    gateway_id = config.checked_gateway_id
    if not isinstance(gateway_id, str):
        raise TypeError("checked tick gateway id is unavailable")
    gateway = discover_gateways().get(gateway_id)
    if (
        not callable(gateway)
        or getattr(gateway, "gateway_id", None) != config.checked_gateway_id
        or getattr(gateway, "checked_tick_v1", None) is not True
    ):
        raise ValueError("checked tick gateway is unavailable")
    signature(gateway).bind(symbols=(), cost_inputs=object(), trading_day_at=lambda **_: None)
    preflight_checked_owner(config.order_owner, gateway_id)
    modules, registry = _load_plugins(config.plugins)
    factory = registered_factory(registry, config.strategies[0].klass)
    if not callable(factory):
        raise TypeError("tick strategy is not registered")
    signature(factory).bind(**config.strategies[0].params)
    providers, memory = batch_sources(config, modules, offline)
    names = config.dal.sources.get(profile.capability, [])
    if memory or len(names) != 1:
        raise ValueError("tick batch requires one published provider")
    registration = providers.get(names[0])
    provider = getattr(registration, "provider", None)
    encode = getattr(provider, "encode_tick", None)
    mark = getattr(provider, "mark_tick", None)
    if (
        not isinstance(provider, type)
        or getattr(provider, "provider_id", None) != names[0]
        or getattr(registration, "transports", None) != ("file",)
        or any(
            getattr(provider, flag, None) is not True
            for flag in ("published_only", "requires_expected_record", "tick_cell_v1")
        )
        or not callable(encode)
        or not callable(mark)
    ):
        raise ValueError("registered tick provider lacks its published encoding contract")
    signature(encode).bind({})
    signature(mark).bind(object())
    return _Preflight(modules, providers, provider, encode, mark, factory, config.accounts[0].id)


def assemble_tick_instance(
    config: BatchConfig,
    *,
    base_dir: Path,
    prepared: _Preflight,
    checkpoint: TickCheckpoint | None = None,
) -> BatchInstanceResult | None:
    """Use the normal day engine and checked owner to assemble one Batch result."""
    from joseph_trading_gw.checked import CheckedConfig

    from joseph_mini.batch import (
        CALENDAR,
        _admit_bound_published_ticks,
        _bind_tick_calendar,
        _calendar_cells,
        _TickDecisionBinding,
    )

    params = config.strategies[0].params
    if checkpoint is not None:
        # Bind the actual plugin arguments before a constructor can mutate them.
        settings = json_object({"strategy": params, "providers": config.dal.providers})
        params = deepcopy(params)
    strategy = prepared.factory(**params)
    history_limit = getattr(strategy, "tick_history_limit", None)
    callback = getattr(strategy, "on_tick", None)
    if not callable(callback):
        raise TypeError("registered tick strategy lacks on_tick")
    signature(callback).bind(object())
    profile = config.tick_replay
    assert (
        profile is not None and profile.window_start is not None and profile.window_end is not None
    )
    assert profile.terms_file is not None and profile.terms_sha256 is not None
    assert profile.fee_revision is not None and config.trading_sessions is not None
    assert config.start is not None and config.end is not None
    terms = load_tick_terms(
        path=base_dir / profile.terms_file,
        expected_sha256=profile.terms_sha256,
        expected_fee_revision=profile.fee_revision,
        window_start=profile.window_start,
        window_end=profile.window_end,
        contracts=profile.contracts,
        account_id=prepared.account_id,
    )
    names = config.dal.sources.get(CALENDAR, [])
    revisions = config.dal.revisions.get(CALENDAR, [])
    pin_path = config.dal.expected_records.get(CALENDAR)
    if len(names) != 1 or len(revisions) != 1 or pin_path is None:
        raise ValueError("tick calendar requires one independent published pin")
    registration = prepared.providers.get(names[0])
    calendar_provider = getattr(registration, "provider", None)
    if (
        not isinstance(registration, BatchProviderRegistration)
        or not isinstance(calendar_provider, type)
        or registration.transports != ("file",)
        or getattr(calendar_provider, "published_only", None) is not True
        or getattr(calendar_provider, "requires_expected_record", None) is not True
    ):
        raise ValueError("tick calendar provider is not published")
    expected = RevisionRecord.model_validate_json((base_dir / pin_path).read_bytes(), strict=True)
    template = config.trading_sessions.template()
    first = (
        config.start - timedelta(days=31)
        if any(w.previous_evening for w in template.windows)
        else config.start
    )
    cells = frozenset(_calendar_cells(first, config.end))
    request = AdmissionRequest(
        demands={CALENDAR: cells},
        sources={CALENDAR: names},
        work_dir=base_dir,
        providers={names[0]: registration},
        revisions={CALENDAR: revisions},
        expected_records={CALENDAR: pin_path},
        declared_capabilities={CALENDAR: registration.capabilities[CALENDAR]},
        base_dir=base_dir,
        read_policy="strict_local",
    )
    with TemporaryDirectory(prefix="tick-admission-") as temporary:
        from dataclasses import replace

        request = replace(request, work_dir=Path(temporary) / "calendar")
        calendar = admit_capabilities(request)
        binding = _bind_tick_calendar(
            calendar,
            expected_record=expected,
            config=config,
            planned_days=terms.days,
            window_start=profile.window_start,
            window_end=profile.window_end,
            base_dir=base_dir,
        )
        for day in binding.days:
            windows = tuple(w for w in binding.sessions if w.trading_day == day)
            if not windows or any(
                not windows[0].start <= stamp <= windows[-1].end
                for stamp in terms.settlement_known[day].values()
            ):
                raise ValueError("settlement was not known within its admitted day")
        ticks, source = _admit_bound_published_ticks(
            config,
            providers=prepared.providers,
            trusted_provider=prepared.provider,
            binding=binding,
            base_dir=base_dir,
            work_dir=Path(temporary) / "ticks",
            encode=prepared.encode,
        )
        queue = source.schedule()
        assert isinstance(config.checked_gateway_id, str)
        journal = None
        cut_clock = None
        if checkpoint is not None:
            journal = TickJournal(
                checkpoint,
                strategy,
                days=binding.days,
                identity=(
                    config.model_dump(mode="json"),
                    settings if history_limit is None else (settings, history_limit),
                    expected,
                    ticks.window(profile.capability).expected_record,
                    implementation(prepared.modules, config.checked_gateway_id, config.order_owner),
                ),
            )
            callback = journal.decide
            if journal.after_ticks is not None:
                cut_clock = source.checkpoint_clock(journal.after_ticks)
        checked = CheckedTickSessionFactory(
            gateway=config.checked_gateway_id,
            config=CheckedConfig(
                "tick", "next_fresh_tick", "microsecond", profile.window_start, profile.window_end
            ),
            source_factory=source,
            cost_inputs=terms.costs,
            symbols=profile.contracts,
            trading_day_at=binding.trading_day_at,
        )
        multipliers = {
            symbol: terms.costs.cost(symbol, binding.days[0], profile.window_start).multiplier
            for symbol in profile.contracts
        }
        engine = TradingDayEngine(
            initial_capital=config.accounts[0].initial_capital,
            multiplier=multipliers,
            margin_rate=terms.margins[binding.days[0]],
            cost_inputs=terms.costs,
            checked_session_factory=checked,
            checked_window_start=profile.window_start,
            checked_window_end=profile.window_end,
            checked_gateway_id=checked.gateway_id,
            order_owner=config.order_owner,
            feed=GatewayFeed(),
            route=False,
            account_id=prepared.account_id,
            owner_policy={"coherent_risk_terms": terms.risk},
        )
        decisions = _TickDecisionBinding(
            callback, contracts=profile.contracts, history_limit=history_limit
        )

        pause = _Pause()
        days = []
        for index, day in enumerate(binding.days):
            windows = tuple(w for w in binding.sessions if w.trading_day == day)
            start, end = windows[0].start, windows[-1].end
            queue.advance_watermark(end)
            final = index == len(binding.days) - 1

            def mark_for(event: Any) -> tuple[str, float, Any]:
                tick = event.payload
                detached = deepcopy(tick)
                value = prepared.mark(detached)
                if detached != tick:
                    raise ValueError("tick mark function modified its input")
                if (
                    type(value) not in (int, float)
                    or not isfinite(value)
                    or value <= 0
                    or (type(value) is int and int(float(value)) != value)
                ):
                    raise ValueError("invalid provider tick mark")
                return tick.symbol, float(value), tick.event_at

            def drive(
                port: Any,
                day: Any = day,
                start: Any = start,
                end: Any = end,
                final: bool = final,
                active_journal: TickJournal | None = journal,
            ) -> None:
                decisions.begin_day(day, port)

                def after_step(at: datetime) -> None:
                    if active_journal is not None and at == cut_clock:
                        body = active_journal.stepped(at, port, engine)
                        if body is not None:
                            pause.body = body
                            raise pause

                drive_tick_day(
                    queue,
                    port=port,
                    start=start,
                    end=end,
                    final_window=final,
                    mark_for=mark_for,
                    decide=decisions.decide,
                    after_step=after_step if cut_clock is not None else None,
                )

            try:
                result = engine.replay_day(
                    trading_date=day,
                    events=[],
                    settlement_price=terms.settlements[day],
                    settlement_timestamp=end,
                    margin_rates=terms.margins[day],
                    intraday_driver=drive,
                    intraday_start=start,
                    intraday_symbols=profile.contracts,
                    intraday_final_window=final,
                )
            except _Pause as signal:
                if signal is not pause:
                    raise
                break
            if journal is not None and journal.settled(day, result, engine):
                return None
            if journal is not None and journal.restored:
                journal = None
            days.append((day, result))
        if pause.body is not None:
            assert checkpoint is not None and checkpoint.capturing
            pause.publish(checkpoint.path)
            return None
        if journal is not None:
            raise ValueError("tick checkpoint boundary was not reached")
        provenance = [
            {
                "capability": CALENDAR,
                "provider": names[0],
                "receipt": expected.model_dump(mode="json"),
            },
            {
                "capability": profile.capability,
                "provider": config.dal.sources[profile.capability][0],
                "receipt": ticks.window(profile.capability).expected_record.model_dump(mode="json"),
            },
            {
                "fee_revision": profile.fee_revision,
                "fee_window_start": profile.window_start.isoformat(),
                "fee_window_end": profile.window_end.isoformat(),
                "terms_sha256": profile.terms_sha256,
            },
        ]
        return BatchInstanceResult(
            config.strategies[0].id,
            config.strategies[0].klass,
            tuple(days),
            provenance,
            None,
            None,
            sessions=binding.days,
        )
