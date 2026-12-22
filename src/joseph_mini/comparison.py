"""Authority checks for comparisons of published batches."""

from typing import Any

from joseph_api import RevisionRecord
from joseph_dal import capability_descriptor_for_receipt

from joseph_mini.batch_results import PublishedBatch, resolve_manifest_receipts


def _authority_descriptor(capability: Any) -> Any:
    if not isinstance(capability, str) or not capability:
        raise ValueError("contract authority not established")
    try:
        descriptor = capability_descriptor_for_receipt(capability)
    except ValueError:
        raise ValueError("contract authority not established") from None
    if not descriptor.policy.provider_flags.authority_receipt:
        raise ValueError("contract authority not established")
    return descriptor


def _require_pin(result: PublishedBatch, side: str) -> None:
    error = f"{side} contract authority not established"
    marker = (result.run or {}).get("contract_authority")
    if not isinstance(marker, dict) or marker.get("pinned") is not True:
        raise ValueError(error)
    marker_capability = marker.get("capability")
    try:
        descriptor = _authority_descriptor(marker_capability)
        marker_policy = descriptor.policy.resolve(legacy_capability_id=marker_capability)
    except ValueError as exc:
        raise ValueError(error) from exc
    try:
        receipt = RevisionRecord.model_validate(marker.get("receipt"), strict=False)
        manifest = resolve_manifest_receipts(result.manifest)
        receipt_descriptor = _authority_descriptor(receipt.capability_id)
    except ValueError as exc:
        raise ValueError(error) from exc
    if (
        receipt_descriptor.capability_id != descriptor.capability_id
        or (marker_policy.exact_expected_record and receipt.capability_id != marker_capability)
        or not receipt.revision_id
        or not receipt.files
        or receipt.content_digest
        != RevisionRecord.compute_content_digest(
            receipt.capability_id, receipt.schema_version, receipt.source, receipt.files
        )
        or not manifest.get("instances")
    ):
        raise ValueError(error)
    for instance in manifest["instances"]:
        authorities = [
            source
            for source in instance["provenance"]
            if source.get("capability") == marker["capability"]
        ]
        if (
            len(authorities) != 1
            or authorities[0].get("pinned") is not True
            or authorities[0].get("receipt") != marker["receipt"]
        ):
            raise ValueError(error)


def require_pinned_authorities(baseline: PublishedBatch, candidate: PublishedBatch) -> None:
    """Check both run markers against their own manifests before comparing results.

    Different channels may have distinct receipts. The caller checks the permitted
    differences in inputs separately. This does not re-admit the original files.
    """
    _require_pin(baseline, "baseline")
    _require_pin(candidate, "candidate")
