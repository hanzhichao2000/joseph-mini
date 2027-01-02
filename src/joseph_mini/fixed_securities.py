"""Freeze explicitly supplied securities inputs through DAL's existing admission path."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from joseph_dal import (
    AdmissionRequest,
    admit_capabilities,
    role_from_preflight_manifest,
    write_bundle_manifest,
)
from joseph_dal.contract_binding import ManifestRef
from joseph_dal.coverage import CoverageCell
from joseph_dal.manifest_replay import _parse_scope

from joseph_mini.capabilities import securities_manifest_roles

_SECURITY_ROLES = securities_manifest_roles()


class FixedSelectionError(ValueError):
    """The supplied evidence does not establish one admissible fixed input."""


@dataclass(frozen=True)
class FixedCandidate:
    """One complete candidate; receipts are successful DAL preflight manifests."""

    roles: Mapping[str, Mapping[str, Any]]
    providers: Mapping[str, Any]
    provider_settings: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class FixedSelection:
    manifest: ManifestRef
    candidate: FixedCandidate


def _scope(capability: str, rows: Any) -> frozenset[CoverageCell]:
    try:
        return _parse_scope(rows, capability)
    except (ValueError, TypeError) as exc:
        raise FixedSelectionError(f"{capability}: invalid fixed scope") from exc


def _roles(
    candidate: FixedCandidate, sources: Mapping[str, Sequence[str]]
) -> tuple[dict[str, Any], dict[str, frozenset[CoverageCell]]]:
    if set(candidate.roles) != _SECURITY_ROLES:
        raise FixedSelectionError("all four securities roles are required")
    roles: dict[str, Any] = {}
    scopes: dict[str, frozenset[CoverageCell]] = {}
    for capability, supplied in candidate.roles.items():
        if not isinstance(supplied, Mapping):
            raise FixedSelectionError(f"{capability}: invalid role")
        if set(supplied) == {"root", "pin", "scope"}:
            role = dict(supplied)
            root = role["root"]
            if not isinstance(root, str) or not Path(root).is_absolute():
                raise FixedSelectionError(f"{capability}: snapshot root must be absolute")
            settings = candidate.provider_settings.get(sources[capability][0], {})
            if settings.get("root") != root or settings.get("pin") != role["pin"]:
                raise FixedSelectionError(f"{capability}: provider settings do not match fixed pin")
            scope = _scope(capability, role["scope"])
        elif supplied.get("status") == "success":
            try:
                role = role_from_preflight_manifest(supplied)
                scope_parts = []
                for revision in role["revisions"]:
                    if (
                        not isinstance(revision["root"], str)
                        or not Path(revision["root"]).is_absolute()
                    ):
                        raise ValueError("receipt root must be absolute")
                    scope_parts.append(_scope(capability, revision["scope"]))
                scope = frozenset().union(*scope_parts)
            except (KeyError, TypeError, ValueError) as exc:
                raise FixedSelectionError(f"{capability}: invalid successful receipt") from exc
        else:
            raise FixedSelectionError(f"{capability}: expected snapshot role or successful receipt")
        roles[capability] = role
        scopes[capability] = scope
    return roles, scopes


def freeze_securities_inputs(
    path: str | Path, request: AdmissionRequest, candidates: Sequence[FixedCandidate]
) -> FixedSelection:
    """Admit complete candidates and exclusively create the unique fixed DAL bundle.

    The caller supplies the complete demand, source policy, contexts, provider registrations,
    and a complete candidate set. This function never discovers or acquires data.
    """
    if set(request.demands) != _SECURITY_ROLES or set(request.sources) != _SECURITY_ROLES:
        raise FixedSelectionError("complete four-role demands and sources are required")
    demands = {cap: frozenset(cells) for cap, cells in request.demands.items()}
    for cap, cells in demands.items():
        if not cells or any(
            not isinstance(c, CoverageCell) or c.capability_id != cap for c in cells
        ):
            raise FixedSelectionError(f"{cap}: nonempty exact demand is required")
        ids = request.sources[cap]
        if isinstance(ids, (str, bytes)) or len(ids) != 1:
            raise FixedSelectionError(f"{cap}: exactly one provider is required")
    for cap in demands:
        context = request.capability_contexts.get(cap, request.context)
        if context.cutoff is None or context.cutoff.utcoffset() is None:
            raise FixedSelectionError(f"{cap}: timezone-aware cutoff evidence is required")
    if (
        request.manifest is not None
        or request.revisions
        or request.replay_manifests
        or request.expected_records
        or request.authority is not None
        or request.items is not None
        or request.physical_member_demands
    ):
        raise FixedSelectionError("fixed selection cannot mix existing pins or legacy bindings")
    target = Path(path).absolute()
    if target.exists():
        raise FileExistsError(target)
    if not target.parent.is_dir():
        raise FixedSelectionError("manifest parent directory must already exist")
    selected = []
    with TemporaryDirectory(prefix=".fixed-securities-", dir=target.parent) as tmp:
        for index, candidate in enumerate(candidates):
            roles, scopes = _roles(candidate, request.sources)
            if any(not demands[cap] <= scopes[cap] for cap in demands):
                continue
            ref = write_bundle_manifest(Path(tmp) / f"candidate-{index}.json", roles)
            try:
                # DAL validates manifest exclusivity when constructing the request.
                trial = replace(
                    request,
                    demands=demands,
                    providers=candidate.providers,
                    provider_settings=candidate.provider_settings,
                    manifest=ref,
                    read_policy="strict_local",
                    allow_partial=False,
                    required_demands=demands,
                    cache_dir=None,
                    persist_manifest=False,
                )
                admit_capabilities(trial)
            except Exception as exc:
                raise FixedSelectionError(
                    f"candidate {index}: admission evidence unavailable or invalid"
                ) from exc
            selected.append((candidate, ref))
        if len(selected) != 1:
            raise FixedSelectionError(f"expected one eligible candidate, found {len(selected)}")
        candidate, ref = selected[0]
        # The existing writer defines the bytes and digest; link gives exclusive creation.
        os.link(ref.path, target)
        return FixedSelection(ManifestRef(path=target, sha256=ref.sha256), candidate)
