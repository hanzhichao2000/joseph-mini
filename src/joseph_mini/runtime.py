import logging
import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from joseph_api.env import Declaration, Registry, config_path, read_shared_file
from pydantic import SecretStr
from pydantic.fields import Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="JOSEPH_MINI_", extra="forbid", frozen=True)

    mode: Literal["normal", "paper"] = Field(default="normal")
    access_key: SecretStr | None = None

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)


@dataclass(frozen=True, slots=True)
class RuntimeContext:
    settings: Settings
    values: Mapping[str, str] = field(repr=False)
    _redacted: Mapping[str, str] = field(repr=False)
    progress: str
    verification: object | None = field(default=None, repr=False)

    def redacted_config(self) -> dict[str, str]:
        return dict(self._redacted)


@contextmanager
def batch_verification(runtime: RuntimeContext | None) -> Iterator[None]:
    """Bind the host's frozen DAL settings when the installed DAL supports them."""
    from joseph_dal import verify

    scope = getattr(verify, "verification_scope", None)
    if scope is None:
        yield
        return
    with scope(getattr(runtime, "verification", None)):
        yield


def offline_values(runtime: RuntimeContext | None) -> dict[str, str] | None:
    if runtime is None:
        return None
    from joseph_dal import verify

    host_names = {item.name for item in getattr(verify, "VERIFICATION_DECLARATIONS", ())}
    return {k: v for k, v in runtime.values.items() if k not in host_names}


def bootstrap_context(
    controlled: bool = False,
    *,
    declarations: tuple[Declaration, ...] | list[Declaration] = (),
    reservations: tuple[tuple[str, str], ...] | list[tuple[str, str]] = (),
) -> RuntimeContext:
    from joseph_dal import verify

    registry = Registry()
    for item in getattr(verify, "VERIFICATION_DECLARATIONS", ()):
        registry.register(item)
    registry.register(Declaration(owner="mini", name="JOSEPH_MINI_MODE"))
    registry.register(Declaration(owner="mini", name="JOSEPH_MINI_ACCESS_KEY", sensitive=True))
    registry.register(Declaration.shared(owner="host", name="JOSEPH_PROGRESS"))
    for owner, prefix in reservations:
        registry.reserve(owner, prefix)
    registered: dict[str, Declaration] = {}
    for declaration in declarations:
        previous = registered.get(declaration.name)
        if previous is not None:
            if previous != declaration:
                raise ValueError(f"Conflicting declaration for {declaration.name}")
            continue
        registered[declaration.name] = declaration
        registry.register(declaration)
    registry.finalize()
    path = config_path(os.environ.get("XDG_CONFIG_HOME"), Path.home())
    file = read_shared_file(path, controlled=controlled)
    for declaration in declarations:
        if (
            declaration.required
            and declaration.name not in (file or {})
            and declaration.name not in os.environ
        ):
            raise ValueError(
                f"Missing required variable for {declaration.owner}: {declaration.name}"
            )
    values, diagnostics = registry.resolve_sources(file, os.environ, controlled=controlled)
    for diagnostic in diagnostics:
        logging.getLogger("joseph_mini").warning("configuration: %s", " ".join(diagnostic))
    settings = Settings.model_validate(
        {
            key.removeprefix("JOSEPH_MINI_").lower(): value
            for key, value in values.items()
            if key.startswith("JOSEPH_MINI_")
        }
    )
    parse = getattr(verify, "parse_verification", None)
    return RuntimeContext(
        verification=parse(values) if parse is not None else None,
        settings=settings,
        values=MappingProxyType(values),
        _redacted=MappingProxyType(registry.redacted(values)),
        progress=values.get("JOSEPH_PROGRESS", ""),
    )


def bootstrap(
    controlled: bool = False,
    *,
    declarations: tuple[Declaration, ...] | list[Declaration] = (),
    reservations: tuple[tuple[str, str], ...] | list[tuple[str, str]] = (),
) -> tuple[Settings, dict[str, str], str]:
    context = bootstrap_context(controlled, declarations=declarations, reservations=reservations)
    return context.settings, context.redacted_config(), context.progress


@contextmanager
def progress(enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    try:
        from rich.console import Console
        from rich.progress import Progress
    except ImportError:
        yield
        return
    console = Console(stderr=True, no_color=bool(os.environ.get("NO_COLOR")))
    with Progress(console=console, redirect_stdout=False, redirect_stderr=False) as display:
        display.add_task("runtime check", total=1, completed=1)
        yield


def progress_enabled(value: str) -> bool:
    return sys.stderr.isatty() and not os.environ.get("CI") and value.lower() != "off"
