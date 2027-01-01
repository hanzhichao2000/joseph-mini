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
from typing import Any, cast

from joseph_api import RevisionRecord
from joseph_dal import AdmissionRequest, BatchProviderRegistration, admit_capabilities

from joseph_mini.batch_config import (
    BatchConfig,
    tick_universe_selector,
    valid_instance_id,
    validate_tick_selection,
)
from joseph_mini.batch_results import BatchInstanceResult
from joseph_mini.batch_tick_checkpoint import (
    TickCheckpoint,
    TickJournal,
    implementation,
    json_object,
    write_checkpoint,
)
from joseph_mini.batch_tick_costs import CheckedTickSessionFactory
from joseph_mini.batch_tick_day import drive_tick_day, native_tick_driver
from joseph_mini.batch_tick_terms import load_research_tick_terms, load_tick_terms
from joseph_mini.batch_tick_universe import TickUniversePreflight
from joseph_mini.decision_host import registered_factory
from joseph_mini.oms.host import preflight_checked_owner
from joseph_mini.tick_strategy import TickDecisionContext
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
    factory: Callable[..., Any]
    account_id: str


def preflight_tick(
    config: BatchConfig, offline: dict[str, Any] | None = None
) -> _Preflight | TickUniversePreflight:
    """Resolve actual host capabilities without opening any admitted input."""
    from joseph_trading_gw.host import discover_gateways

    from joseph_mini.batch import _load_plugins, batch_sources

    validate_tick_selection(config)
    selector = tick_universe_selector(config)
    profile = config.tick_replay
    if profile is None:
        raise ValueError("tick profile is required")
    if profile.research_mode == "im-b" and profile.resolution != "nanosecond":
        raise ValueError("IM-B requires exact nanosecond clocks")
    if (
        len(config.strategies) != 1
        or len(config.accounts) != 1
        or config.decision_path is not None
        or config.factors
        or config.signal_generators
        or config.execution_params
        or config.execution != "immediate"
        or "execution" in config.model_fields_set
        or config.required_execution_features
        or (
            selector is None
            and (
                "decision_cutoffs" in config.model_fields_set or config.decision_cutoffs is not None
            )
        )
        or any(
            name in config.model_fields_set or getattr(config, name) is not None
            for name in (
                "settlement_cutoffs",
                "close_confirmation_cutoffs",
                "session_close",
            )
        )
        or config.strategies[0].timers
        or config.trading_sessions is None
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
    if selector is None and (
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
    params = config.trading_gateway.params
    mode = params.get("fill_mode")
    age = params.get("current_book_max_age_ns")
    if (
        set(params) - {"fill_mode", "current_book_max_age_ns"}
        or mode not in ("current_book", "next_fresh_tick")
        or mode != profile.policy
        or (mode == "current_book" and (type(age) is not int or age < 0))
        or (mode == "next_fresh_tick" and age is not None)
    ):
        raise ValueError("tick gateway requires an explicit matching fill_mode and valid book age")
    if (
        not callable(gateway)
        or getattr(gateway, "gateway_id", None) != config.checked_gateway_id
        or getattr(gateway, "checked_tick_v1", None) is not True
    ):
        raise ValueError("checked tick gateway is unavailable")
    policies = getattr(gateway, "checked_tick_fill_policies", None)
    if not isinstance(policies, frozenset) or mode not in policies:
        raise ValueError("checked tick gateway does not support the selected fill mode")
    if (
        profile.resolution == "nanosecond"
        and getattr(gateway, "checked_tick_ns_v1", None) is not True
    ):
        raise ValueError("checked tick gateway lacks nanosecond support")
    signature(gateway).bind(
        symbols=(),
        cost_inputs=object(),
        trading_day_at=lambda **_: None,
        fill_mode=mode,
        current_book_max_age_ns=age,
    )
    from joseph_trading_gw.checked import CheckedConfig

    checked_args: tuple[Any, ...] = (
        "tick",
        mode,
        profile.resolution,
        profile.window_start,
        profile.window_end,
        age,
    )
    if profile.research_mode is not None:
        checked_args = (*checked_args, profile.research_mode)
    signature(CheckedConfig).bind(*checked_args)
    cast(Any, CheckedConfig)(*checked_args)
    if mode == "current_book":
        from joseph_trading_gw.checked import CheckedSession

        advance_before = getattr(CheckedSession, "advance_before", None)
        if not callable(advance_before):
            raise ValueError("current book requires checked advance_before")
        signature(advance_before).bind(object(), before=profile.window_start)
    owner = preflight_checked_owner(config.order_owner, gateway_id)
    if config.oms_auto is not None and not callable(
        getattr(owner.factory, "plan_automatic_offsets", None)
    ):
        raise ValueError("checked owner lacks the automatic offset planner")
    if (
        config.oms_auto is not None
        and config.oms_auto.allow_close_today_fallback
        and not callable(getattr(owner.factory, "classify_automatic_refusal", None))
    ):
        raise ValueError("automatic close-today fallback requires typed risk refusal support")
    if (
        profile.resolution == "nanosecond"
        and getattr(owner.factory, "checked_tick_ns_v1", None) is not True
    ):
        raise ValueError("checked tick owner lacks nanosecond support")
    if selector is None and (
        profile.resolution == "nanosecond"
        or profile.policy == "current_book"
        or config.oms_auto is not None
        or "deadline-cancel" in owner.features
    ):
        native_tick_driver()
    modules, registry = _load_plugins(config.plugins)
    factory = registered_factory(registry, config.strategies[0].klass)
    if not callable(factory):
        raise TypeError("tick strategy is not registered")
    providers, memory = batch_sources(config, modules, offline)
    if selector is not None:
        return TickUniversePreflight.validate(config, modules, providers, memory, selector)
    signature(factory).bind(**config.strategies[0].params)
    names = config.dal.sources.get(profile.capability, [])
    if memory or len(names) != 1:
        raise ValueError("tick batch requires one published provider")
    registration = providers.get(names[0])
    provider = getattr(registration, "provider", None)
    encode = getattr(provider, "encode_tick", None)
    if (
        not isinstance(provider, type)
        or getattr(provider, "provider_id", None) != names[0]
        or getattr(registration, "transports", None) != ("file",)
        or any(
            getattr(provider, flag, None) is not True
            for flag in ("published_only", "requires_expected_record", "tick_cell_v1")
        )
        or not callable(encode)
    ):
        raise ValueError("registered tick provider lacks its published encoding contract")
    if (
        profile.resolution == "nanosecond"
        and getattr(provider, "checked_tick_ns_v1", None) is not True
    ):
        raise ValueError("checked tick provider lacks nanosecond support")
    signature(encode).bind({})
    return _Preflight(modules, providers, provider, encode, factory, config.accounts[0].id)


def assemble_tick_instance(
    config: BatchConfig,
    *,
    base_dir: Path,
    prepared: _Preflight,
    checkpoint: TickCheckpoint | None = None,
) -> BatchInstanceResult | None:
    """Use the normal day engine and checked owner to assemble one Batch result."""
    if tick_universe_selector(config) is not None:
        raise ValueError("tick Universe requires a host-admitted physical contract binding")
    from joseph_trading_gw.checked import CheckedConfig

    from joseph_mini.batch import (
        CALENDAR,
        _admit_bound_published_ticks,
        _bind_tick_calendar,
        _calendar_cells,
        _TickDecisionBinding,
    )

    if config.oms_auto is not None and checkpoint is not None:
        raise ValueError("automatic offset checkpoint replay is not yet supported")
    params = config.strategies[0].params
    if checkpoint is not None:
        # Bind the actual plugin arguments before a constructor can mutate them.
        settings = json_object({"strategy": params, "providers": config.dal.providers})
        params = deepcopy(params)
    profile = config.tick_replay
    assert (
        profile is not None and profile.window_start is not None and profile.window_end is not None
    )
    assert profile.terms_file is not None and profile.terms_sha256 is not None
    assert profile.fee_revision is not None and config.trading_sessions is not None
    assert config.start is not None and config.end is not None
    terms_path = base_dir / profile.terms_file
    terms = None
    research = None
    if profile.research_mode == "im-b":
        research = load_research_tick_terms(
            path=terms_path,
            expected_sha256=profile.terms_sha256,
            contracts=profile.contracts,
            account_id=prepared.account_id,
            precision=profile.resolution,
        )
        planned_days = tuple(sorted({item.day for item in research.records}))
    else:
        terms = load_tick_terms(
            path=terms_path,
            expected_sha256=profile.terms_sha256,
            contracts=profile.contracts,
            account_id=prepared.account_id,
            precision=profile.resolution,
            expected_fee_revision=profile.fee_revision,
            window_start=profile.window_start,
            window_end=profile.window_end,
        )
        planned_days = terms.days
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
            planned_days=planned_days,
            window_start=profile.window_start,
            window_end=profile.window_end,
            base_dir=base_dir,
        )
        if research is not None:
            from joseph_mini.batch_tick_research import bind_research_terms

            terms = bind_research_terms(
                research,
                terms_path=terms_path,
                binding=binding,
                fee_revision=profile.fee_revision,
                account_class=config.accounts[0].margin_class,
            )
        assert terms is not None
        settlement_clocks = {}
        for day in binding.days:
            windows = tuple(w for w in binding.sessions if w.trading_day == day)
            if not windows:
                raise ValueError("settlement day has no admitted trading session")
            if research is not None:
                settlement_clocks[day] = max(terms.settlement_known[day].values())
            elif any(
                not windows[0].start <= stamp <= windows[-1].end
                for stamp in terms.settlement_known[day].values()
            ):
                raise ValueError("settlement was not known within its admitted day")
            else:
                settlement_clocks[day] = windows[-1].end
        if research is not None and settlement_clocks[binding.days[-1]] != profile.window_end:
            raise ValueError("research window must end at the final settlement availability")
        last_prices: dict[tuple[Any, ...], tuple[float, str | None]] = {}
        ticks, source = _admit_bound_published_ticks(
            config,
            providers=prepared.providers,
            trusted_provider=prepared.provider,
            binding=binding,
            base_dir=base_dir,
            work_dir=Path(temporary) / "ticks",
            encode=prepared.encode,
            last_prices=last_prices,
        )
        strategy = prepared.factory(**params)
        history_limit = getattr(strategy, "tick_history_limit", None)
        callback = getattr(strategy, "on_tick", None)
        if not callable(callback):
            raise TypeError("registered tick strategy lacks on_tick")
        signature(callback).bind(object())
        queue = source.schedule()
        assert isinstance(config.checked_gateway_id, str)
        journal = None
        cut_clock = None
        if checkpoint is not None:
            journal = TickJournal(
                checkpoint,
                strategy,
                days=binding.days,
                precision=profile.resolution,
                research=research is not None,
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
            config=cast(Any, CheckedConfig)(
                "tick",
                profile.policy,
                profile.resolution,
                profile.window_start,
                profile.window_end,
                config.trading_gateway.params.get("current_book_max_age_ns"),
                *(() if profile.research_mode is None else (profile.research_mode,)),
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
        tick_trace: list[dict[str, Any]] | None = [] if research is not None else None
        from joseph_mini.batch_results import _TickAutoTrace

        auto_trace = (
            _TickAutoTrace() if tick_trace is not None and config.oms_auto is not None else None
        )

        def record_auto(outcome: dict[str, Any]) -> None:
            assert auto_trace is not None
            auto_trace.record(outcome)
            if journal is not None:
                journal.record_auto(outcome)

        drive_callback = callback
        current_day = binding.days[0]

        def recorded_decide(context: TickDecisionContext) -> tuple[Any, ...]:
            assert tick_trace is not None
            replaying = journal is not None and journal.saved is not None and not journal.restored
            intents = tuple(drive_callback(context))
            if replaying and tuple(strategy.on_tick(context)) != intents:
                raise ValueError("research strategy differs from its saved decision")
            tick = context.current
            usage = context.account.margin_usage
            if usage is None:
                raise ValueError("research decision lacks exact joined risk")
            clock_ns = cast(Any, context.as_of).epoch_ns
            previous = getattr(strategy, "last_trace", None)
            prediction = (
                previous
                if isinstance(previous, dict)
                and previous.get("sequence") == tick.sequence
                and previous.get("as_of_ns") == clock_ns
                else {}
            )
            tick_trace.append(
                {
                    "trading_date": current_day,
                    "symbol": tick.symbol,
                    "sequence": tick.sequence,
                    "event_ns": cast(Any, tick.event_at).epoch_ns,
                    "received_ns": cast(Any, tick.received_at).epoch_ns,
                    "available_ns": cast(Any, tick.available_at).epoch_ns,
                    "visible_ns": clock_ns,
                    "model_identity": prediction.get("model_identity"),
                    "prediction": prediction.get("prediction"),
                    "reason": prediction.get("reason", "NO_PREDICTION_OR_UNREPORTED_REASON"),
                    "order_ids": [item.order_id for item in intents],
                    "risk_funds_exact": str(usage.risk_funds),
                    "margin_max_exact": str(usage.margin_max),
                    "risk_level": usage.level,
                }
            )
            if auto_trace is not None:
                auto_trace.stage(tick_trace[-1], intents)
            return intents

        decisions = _TickDecisionBinding(
            recorded_decide if tick_trace is not None else drive_callback,
            contracts=profile.contracts,
            history_limit=history_limit,
            precision=profile.resolution,
            allow_auto=config.oms_auto is not None,
        )

        pause = _Pause()
        days = []
        for index, day in enumerate(binding.days):
            current_day = day
            windows = tuple(w for w in binding.sessions if w.trading_day == day)
            start, end = windows[0].start, settlement_clocks[day]
            queue.advance_watermark(end)
            final = index == len(binding.days) - 1

            def mark_for(event: Any) -> tuple[str, float, Any, str | None]:
                tick = event.payload
                key = (
                    tick.symbol,
                    tick.event_at,
                    tick.received_at,
                    tick.available_at,
                    tick.sequence,
                )
                try:
                    value, exact = last_prices[key]
                except KeyError:
                    raise ValueError("tick has no admitted last_price") from None
                return tick.symbol, value, tick.event_at, exact

            def drive(
                port: Any,
                day: Any = day,
                start: Any = start,
                end: Any = end,
                final: bool = final,
                active_journal: TickJournal | None = journal,
                session_windows: Any = windows,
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
                    record_auto=record_auto if auto_trace is not None else None,
                    after_step=after_step if cut_clock is not None else None,
                    deadline_supported="deadline-cancel" in engine.order_owner.features,
                    advance_before_tick=profile.policy == "current_book",
                    oms_auto=config.oms_auto,
                    deadline_allowed=lambda at, deadline: any(
                        window.start <= at < deadline <= window.end for window in session_windows
                    ),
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
            if auto_trace is not None and auto_trace.pending:
                raise ValueError("automatic tick order lacks a dispatch result")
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
                **(
                    {}
                    if research is None
                    else {
                        "research_mode": "im-b",
                        "terms_source_revision": research.source_revision,
                        "assumption": research.assumption_reason,
                        "settlement_clocks": {
                            str(day): at.isoformat() for day, at in settlement_clocks.items()
                        },
                    }
                ),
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
            tick_decisions=tick_trace,
        )
