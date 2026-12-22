"""Authority checks for comparisons of published batches."""

from joseph_api import RevisionRecord

from joseph_mini.batch_results import PublishedBatch, resolve_manifest_receipts


def _require_pin(result: PublishedBatch, side: str) -> None:
    error = f"{side} contract authority not established"
    marker = (result.run or {}).get("contract_authority")
    if (
        not isinstance(marker, dict)
        or marker.get("capability") not in {"contract-authority", "future-contract-authority"}
        or marker.get("pinned") is not True
    ):
        raise ValueError(error)
    try:
        receipt = RevisionRecord.model_validate(marker.get("receipt"), strict=False)
        manifest = resolve_manifest_receipts(result.manifest)
    except ValueError as exc:
        raise ValueError(error) from exc
    if (
        receipt.capability_id not in {"contract-authority", "future-contract-authority"}
        or (
            marker["capability"] == "contract-authority"
            and receipt.capability_id != "contract-authority"
        )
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
