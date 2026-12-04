"""Configuration shared by the JSON and YAML batch entry points."""

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", strict=True)]


ModuleName = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Za-z_][A-Za-z_0-9]*(\.[A-Za-z_][A-Za-z_0-9]*)*$", strict=True),
]


class StrategyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    klass: Name
    params: dict[str, Any] = Field(default_factory=dict)


class DalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sources: dict[Name, Annotated[list[Name], Field(min_length=1)]] = Field(min_length=1)
    cache_dir: Path | None = None
    revisions: dict[Name, Annotated[list[Path], Field(min_length=1)]] = Field(default_factory=dict)
    replay_manifests: dict[Name, Path] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_sources(self) -> Self:
        pinned = self.revisions.keys() | self.replay_manifests.keys()
        if self.revisions.keys() & self.replay_manifests.keys():
            raise ValueError("revisions and replay manifests are mutually exclusive")
        if pinned and (pinned != self.sources.keys() or self.cache_dir is not None):
            raise ValueError("explicit replay requires pins for all sources and no cache_dir")
        for capability, providers in self.sources.items():
            if len(providers) != len(set(providers)):
                raise ValueError("source priorities contain a duplicate")
            if capability in pinned and len(providers) != 1:
                raise ValueError("explicit replay requires one provider per demand")
        return self


class BatchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plugins: list[ModuleName] = Field(min_length=1)
    start: date | None = None
    end: date | None = None
    strategies: list[StrategyConfig] = Field(min_length=1)
    dal: DalConfig

    @field_validator("start", "end", mode="before")
    @classmethod
    def check_date_format(cls, value: object) -> date | None:
        if value is None or type(value) is date:
            return value
        if isinstance(value, str):
            parsed = date.fromisoformat(value)
            if parsed.isoformat() == value:
                return parsed
        raise ValueError("expected a date in YYYY-MM-DD format")

    @model_validator(mode="after")
    def check_window(self) -> Self:
        if len(self.plugins) != len(set(self.plugins)):
            raise ValueError("plugins contains a duplicate module name")
        if self.start is None or self.end is None:
            raise ValueError("start and end dates are required")
        if self.start > self.end:
            raise ValueError("start must be on or before end")
        return self


def load_config(path: Path, *, start: str | None = None, end: str | None = None) -> BatchConfig:
    suffix = path.suffix.lower()
    if suffix not in {".yaml", ".yml", ".json"}:
        raise ValueError("expected a YAML or JSON configuration")
    text = path.read_text(encoding="utf-8")
    data = json.loads(text) if suffix == ".json" else yaml.safe_load(text)
    if (start is None) != (end is None):
        raise ValueError("start and end must be supplied together")
    if start is not None and isinstance(data, dict):
        data = {**data, "start": start, "end": end}
    return BatchConfig.model_validate(data)
