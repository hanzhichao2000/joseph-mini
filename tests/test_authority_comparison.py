from copy import deepcopy

import pytest
from joseph_api import RevisionFile, RevisionRecord

from joseph_mini.batch_results import PublishedBatch
from joseph_mini.comparison import require_pinned_authorities


def batch(revision="r1"):
    files = [RevisionFile(path="data", size=1, digest="a" * 64)]
    capability = "contract-authority"
    receipt = RevisionRecord(
        capability_id=capability,
        schema_version="1",
        source="example",
        revision_id=revision,
        files=tuple(files),
        content_digest=RevisionRecord.compute_content_digest(capability, "1", "example", files),
    ).model_dump(mode="json")
    marker = {"capability": capability, "pinned": True, "receipt": receipt}
    return PublishedBatch(
        {"instances": [{"provenance": [deepcopy(marker)]}]}, {}, {"contract_authority": marker}
    )


def test_pinned_references_and_distinct_channel_receipts():
    left, right = batch(), batch("r2")
    source = left.manifest["instances"][0]["provenance"][0]
    left.manifest.update(format_version="v3", receipts={"ref": source.pop("receipt")})
    source["receipt_ref"] = "ref"
    require_pinned_authorities(left, right)
    assert "receipt_ref" in source


@pytest.mark.parametrize("side", ["baseline", "candidate"])
@pytest.mark.parametrize("bad", [None, False, 1, "true"])
def test_reject_absent_or_unpinned(side, bad):
    pair = {"baseline": batch(), "candidate": batch()}
    if bad is None:
        pair[side].run.clear()
    else:
        pair[side].run["contract_authority"]["pinned"] = bad
    with pytest.raises(ValueError, match=side):
        require_pinned_authorities(**pair)


@pytest.mark.parametrize("problem", ["identity", "digest", "unpinned", "missing", "duplicate"])
def test_reject_inconsistent_provenance(problem):
    result = batch()
    sources = result.manifest["instances"][0]["provenance"]
    if problem == "identity":
        sources[0]["receipt"]["revision_id"] = "different"
    elif problem == "digest":
        result.run["contract_authority"]["receipt"]["content_digest"] = "b" * 64
        sources[0] = result.run["contract_authority"]
    elif problem == "unpinned":
        sources[0]["pinned"] = False
    elif problem == "duplicate":
        sources.append(sources[0])
    else:
        sources.clear()
    with pytest.raises(ValueError, match="baseline"):
        require_pinned_authorities(result, batch())


def test_canonical_marker_accepts_unchanged_historical_receipt():
    result = batch()
    result.run["contract_authority"]["capability"] = "future-contract-authority"
    result.manifest["instances"][0]["provenance"][0]["capability"] = "future-contract-authority"
    require_pinned_authorities(result, result)
    assert result.run["contract_authority"]["receipt"]["capability_id"] == "contract-authority"
