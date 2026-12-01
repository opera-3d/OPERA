"""Hugging Face hub-cache checks for a pinned conditioning model, at two assurance levels.

Layout written by huggingface_hub:
    models--<org>--<name>/snapshots/<revision>/<file> -> ../../blobs/<blob id>
where the blob id is the sha256 of the file for LFS files (e.g. *.safetensors)
and the git blob sha1 for small git-tracked files (e.g. config.json).

1. check_cache_consistency: CONSISTENCY ONLY. It shows that each file is a
   cache symlink whose bytes hash to its own blob id, inside a directory NAMED
   after the revision. It does NOT show that those bytes were published at that
   revision: any internally valid blob placed under that directory passes.

2. verify_pinned_inventory: IDENTITY. It compares every file against a committed
   expected inventory (relative name -> expected sha256 / git blob sha1). The
   inventory must come from authenticated hub metadata at the exact pinned
   revision, or from a separately audited, explicitly identified local
   conversion. Without an inventory, identity is unestablished and callers must
   fail closed.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .provenance import sha256_file

_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class SnapshotError(RuntimeError):
    pass


def git_blob_sha1(path: Path) -> str:
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_cache_consistency(snapshot_dir: Path, repo_id: str, revision: str, files: tuple[str, ...]) -> dict:
    """Consistency-only check (see module docstring). Returns per-file hashes; establishes no publication origin."""
    snapshot_dir = Path(snapshot_dir)
    expected_tail = (f"models--{repo_id.replace('/', '--')}", "snapshots", revision)
    if tuple(snapshot_dir.parts[-3:]) != expected_tail:
        raise SnapshotError(f"{snapshot_dir} is not the hub-cache snapshot {'/'.join(expected_tail)}")
    record = {}
    for name in files:
        link = snapshot_dir / name
        if not link.is_symlink():
            raise SnapshotError(f"{link} is not a hub-cache symlink (copied or converted files are not accepted)")
        blob = link.resolve()
        if blob.parent.name != "blobs" or not blob.is_file():
            raise SnapshotError(f"{link} does not resolve into the cache blobs directory")
        blob_id = blob.name
        if _HEX64.fullmatch(blob_id):
            digest = sha256_file(blob)
            if digest != blob_id:
                raise SnapshotError(f"{name}: sha256 {digest} != blob id {blob_id}")
            record[name] = {"sha256": digest, "blob_kind": "lfs_sha256"}
        elif _HEX40.fullmatch(blob_id):
            if git_blob_sha1(blob) != blob_id:
                raise SnapshotError(f"{name}: git blob sha1 mismatch for {blob_id}")
            record[name] = {"sha256": sha256_file(blob), "git_blob_sha1": blob_id, "blob_kind": "git_sha1"}
        else:
            raise SnapshotError(f"{name}: unrecognised blob id {blob_id!r}")
    return record


def verify_pinned_inventory(consistency_record: dict, inventory: dict, consumed: tuple[str, ...]) -> None:
    """Every CONSUMED file must have an inventory entry with a hash, and every entry must match.

    inventory: {relative name: {"sha256": 64-hex} and/or {"git_blob_sha1": 40-hex}}.
    Completeness is checked against `consumed`, so a partial inventory cannot pass.
    """
    if not inventory:
        raise SnapshotError("no expected file inventory: pinned identity is unestablished")
    uncovered = [n for n in consumed if n not in inventory]
    if uncovered:
        raise SnapshotError(f"inventory is incomplete: consumed files without an expected hash: {uncovered}")
    for name, expected in inventory.items():
        if not ({"sha256", "git_blob_sha1"} & set(expected)):
            raise SnapshotError(f"{name}: inventory entry has no hash")
        found = consistency_record.get(name)
        if found is None:
            raise SnapshotError(f"{name}: expected by the pinned inventory but not checked/present")
        for key in ("sha256", "git_blob_sha1"):
            if key in expected and found.get(key) != expected[key]:
                raise SnapshotError(f"{name}: {key} {found.get(key)} != pinned {expected[key]}")


def verify_plain_inventory(directory: Path, inventory: dict, consumed: tuple[str, ...]) -> dict:
    """Identity check for a plain (non hub-cache) directory, e.g. an identified local conversion.

    Every consumed file must exist and match its pinned sha256; returns the per-file record.
    """
    directory = Path(directory)
    record = {}
    for name in consumed:
        path = directory / name
        if not path.is_file():
            raise SnapshotError(f"{path} missing")
        record[name] = {"sha256": sha256_file(path), "size": path.stat().st_size}
    expected = {n: {k: v for k, v in e.items() if k == "sha256"} for n, e in inventory.items()}
    if any(not e for e in expected.values()):
        raise SnapshotError("plain inventory entries must carry sha256")
    verify_pinned_inventory(record, expected, consumed)
    return record
