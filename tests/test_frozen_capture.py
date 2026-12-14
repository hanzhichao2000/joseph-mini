import hashlib
import json
from pathlib import Path

import pytest
from fixtures.frozen_capture import read_capture

DEMAND = "a" * 64
GENERATION = "b" * 32


def make_capture(tmp_path):
    root = tmp_path / DEMAND
    root.mkdir()
    locator = {
        "version": "example-frozen-capture/v1",
        "demand": DEMAND,
        "generation": GENERATION,
        "receipt_hash": "c" * 64,
        "settlement_hash": "d" * 64,
        "margin_hash": "e" * 64,
    }
    (root / "current.json").write_text(json.dumps(locator))
    for name, filename, data in (
        ("primary", "receipt.json", b"receipt"),
        ("primary", "decisions.parquet", b"decisions"),
        ("primary", "mapping.json", b"mapping"),
        (
            "primary",
            "metadata.json",
            b'{"2025-01-02:IC":[{"symbol":"CFFEX.IC2501","multiplier":200}]}',
        ),
        ("primary", "physical.parquet", b"physical"),
        ("settlement", "manifest.json", b'{"daily_path":"daily.parquet"}'),
        ("settlement", "daily.parquet", b"daily bytes"),
        ("margin", "manifest.json", b'{"rules_path":"rules.json"}'),
        ("margin", "rules.json", b"rules bytes"),
    ):
        directory = root / GENERATION / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / filename).write_bytes(data)
    seal_capture(root, locator)
    return root, locator


def seal_capture(root, locator):
    generation = root / GENERATION
    primary = generation / "primary"

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    names = ["decisions.parquet", "mapping.json", "physical.parquet", "metadata.json"]
    receipt = json.dumps(
        {"artifacts": {name: digest((primary / name).read_bytes()) for name in names}}
    ).encode()
    (primary / "receipt.json").write_bytes(receipt)
    locator["receipt_hash"] = digest(receipt)
    for role, file, path_key, hash_key in (
        ("settlement", "daily.parquet", "daily_path", "daily_sha256"),
        ("margin", "rules.json", "rules_path", "rules_sha256"),
    ):
        directory = generation / role
        manifest = json.dumps(
            {
                "primary_receipt_sha256": locator["receipt_hash"],
                path_key: file,
                hash_key: digest((directory / file).read_bytes()),
            }
        ).encode()
        (directory / "manifest.json").write_bytes(manifest)
        locator[f"{role}_hash"] = digest(manifest)
    (root / "current.json").write_text(json.dumps(locator))


@pytest.mark.parametrize(
    "relative",
    [
        "primary/receipt.json",
        "settlement/manifest.json",
        "margin/manifest.json",
        "primary/decisions.parquet",
        "primary/mapping.json",
        "primary/physical.parquet",
        "primary/metadata.json",
        "settlement/daily.parquet",
        "margin/rules.json",
    ],
)
def test_rejects_tampered_content(tmp_path, relative):
    root, _ = make_capture(tmp_path)
    path = root / GENERATION / relative
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError):
        read_capture(root)


@pytest.mark.parametrize("role", ["settlement", "margin"])
@pytest.mark.parametrize("field", ["primary_receipt_sha256", "path", "hash"])
def test_rejects_rehashed_invalid_supplement_binding(tmp_path, role, field):
    root, locator = make_capture(tmp_path)
    path = root / GENERATION / role / "manifest.json"
    manifest = json.loads(path.read_bytes())
    path_key, hash_key = (
        ("daily_path", "daily_sha256") if role == "settlement" else ("rules_path", "rules_sha256")
    )
    key = {"primary_receipt_sha256": "primary_receipt_sha256", "path": path_key, "hash": hash_key}[
        field
    ]
    manifest[key] = "../escape" if field == "path" else "f" * 64
    data = json.dumps(manifest).encode()
    path.write_bytes(data)
    locator[f"{role}_hash"] = hashlib.sha256(data).hexdigest()
    (root / "current.json").write_text(json.dumps(locator))
    with pytest.raises(ValueError):
        read_capture(root)


def test_reads_primary_recorded_artifact_bytes(tmp_path):
    root, locator = make_capture(tmp_path)
    primary = root / GENERATION / "primary"
    (primary / "decisions.parquet").write_bytes(b"decision parquet")
    (primary / "mapping.json").write_bytes(b'{"2025-01-02": {}}')
    (primary / "physical.parquet").write_bytes(b"market parquet")
    seal_capture(root, locator)

    result = read_capture(root)
    assert result.decisions == b"decision parquet"
    assert result.mapping == b'{"2025-01-02": {}}'
    assert result.physical == b"market parquet"
    assert json.loads(result.metadata) == {
        "2025-01-02:IC": [{"symbol": "CFFEX.IC2501", "multiplier": 200}]
    }


def test_reads_large_synthetic_artifact(tmp_path):
    root, locator = make_capture(tmp_path)
    data = b"x" * (16 * 1024 * 1024 + 1)
    (root / GENERATION / "primary" / "physical.parquet").write_bytes(data)
    seal_capture(root, locator)

    assert read_capture(root).physical == data


def test_reads_synthetic_capture_without_authenticating_it(tmp_path):
    root, locator = make_capture(tmp_path)
    result = read_capture(root)
    assert json.loads(result.receipt)["artifacts"]
    assert json.loads(result.settlement)["daily_path"] == "daily.parquet"
    assert json.loads(result.margin)["rules_path"] == "rules.json"
    assert result.settlement_daily == b"daily bytes"
    assert result.margin_rules == b"rules bytes"
    assert result.receipt_hash == locator["receipt_hash"]
    assert result.settlement_hash == locator["settlement_hash"]
    assert result.margin_hash == locator["margin_hash"]


def test_empty_demand_has_no_capture(tmp_path):
    root = tmp_path / DEMAND
    root.mkdir()
    (root / ".lock").touch()
    assert read_capture(root) is None


@pytest.mark.parametrize("kind", ["file", "dangling_symlink"])
def test_rejects_pending_publication(tmp_path, kind):
    root, _ = make_capture(tmp_path)
    pending = root / "pending.json"
    if kind == "file":
        pending.touch()
    else:
        pending.symlink_to("missing")
    with pytest.raises(ValueError):
        read_capture(root)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("demand", "f" * 64),
        ("generation", "../escape"),
        ("receipt_hash", "x" * 64),
        ("version", "wrong"),
        ("extra", "unexpected"),
    ],
)
def test_rejects_invalid_locator(tmp_path, field, value):
    root, locator = make_capture(tmp_path)
    locator[field] = value
    (root / "current.json").write_text(json.dumps(locator))
    with pytest.raises(ValueError):
        read_capture(root)


def test_rejects_nonempty_demand_without_locator(tmp_path):
    root = tmp_path / DEMAND
    root.mkdir()
    (root / "other").touch()
    with pytest.raises(ValueError):
        read_capture(root)


@pytest.mark.parametrize(
    "relative",
    [
        "current.json",
        f"{GENERATION}/primary",
        f"{GENERATION}/margin/manifest.json",
        f"{GENERATION}/settlement/daily.parquet",
        f"{GENERATION}/margin/rules.json",
        f"{GENERATION}/primary/decisions.parquet",
        f"{GENERATION}/primary/mapping.json",
        f"{GENERATION}/primary/metadata.json",
        f"{GENERATION}/primary/physical.parquet",
    ],
)
def test_rejects_symlink_components(tmp_path, relative):
    root, _ = make_capture(tmp_path)
    path = root / relative
    moved = path.with_name(path.name + "-real")
    path.rename(moved)
    path.symlink_to(moved, target_is_directory=moved.is_dir())
    with pytest.raises(ValueError):
        read_capture(root)


def test_rejects_relative_or_aliased_root(tmp_path, monkeypatch):
    root, _ = make_capture(tmp_path)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        read_capture(Path(DEMAND))
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError):
        read_capture(alias)


def test_rejects_oversized_locator(tmp_path):
    root, _ = make_capture(tmp_path)
    (root / "current.json").write_bytes(b" " * 4097)
    with pytest.raises(ValueError):
        read_capture(root)


@pytest.mark.parametrize("filename", ["receipt.json", "metadata.json"])
def test_rejects_missing_packet_file(tmp_path, filename):
    root, _ = make_capture(tmp_path)
    (root / GENERATION / "primary" / filename).unlink()
    with pytest.raises(ValueError):
        read_capture(root)


def test_archived_locator_requires_explicit_namespace_and_intact_hashes(tmp_path):
    root, locator = make_capture(tmp_path)
    locator["version"] = "archive1-frozen-capture/v1"
    (root / "current.json").write_text(json.dumps(locator))
    with pytest.raises(ValueError, match="invalid locator identity"):
        read_capture(root)
    with pytest.raises(ValueError, match="invalid locator identity"):
        read_capture(root, namespace="archive")
    assert read_capture(root, namespace="archive1").namespace == "archive1"
    locator["margin_hash"] = "0" * 64
    (root / "current.json").write_text(json.dumps(locator))
    with pytest.raises(ValueError, match="locator hash mismatch"):
        read_capture(root, namespace="archive1")


def test_namespace_does_not_relax_locator_version(tmp_path):
    root, locator = make_capture(tmp_path)
    locator["version"] = "archive1-frozen-capture/v2"
    (root / "current.json").write_text(json.dumps(locator))
    with pytest.raises(ValueError, match="invalid locator identity"):
        read_capture(root, namespace="archive1")


@pytest.mark.parametrize("namespace", ["", ".*", "a/b", "a-b", "A", "a" * 33])
def test_invalid_capture_namespace(tmp_path, namespace):
    root, _ = make_capture(tmp_path)
    with pytest.raises(ValueError, match="namespace"):
        read_capture(root, namespace=namespace)
