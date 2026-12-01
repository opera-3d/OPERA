"""Development manifest: explicit object list, hashes, and refusal of legacy test objects.

CSV columns (header required, in any order):
    object_id, split, image_path, image_sha256, target_path, target_sha256

Relative paths resolve against the manifest's directory. Every row must be
split == "dev". Object lists are never generated here.

Object ids are always checked against the union of the two pinned ICLR cohorts
(legacy.py); extra lists can only extend that denial. ID denial is not content
deduplication, which remains a separate, required step.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from .legacy import pinned_legacy_ids, read_ids
from .provenance import sha256_file

REQUIRED_COLUMNS = ("object_id", "split", "image_path", "image_sha256", "target_path", "target_sha256")

RESEARCH_ROOT = Path(__file__).resolve().parents[4]
# Asset trees of the ICLR evaluation sets (GSO-30 and the Omni subsets).
LEGACY_TEST_ASSET_DIRS = (
    RESEARCH_ROOT / "Datasets" / "GSO30",
    RESEARCH_ROOT / "Datasets" / "OmniObject3D",
)


# Object ids become output file names: no separators, no leading dot, bounded length.
OBJECT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
SHA256_RE = re.compile(r"[0-9a-f]{64}")


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class DevObject:
    object_id: str
    image_path: Path
    image_sha256: str
    target_path: Path
    target_sha256: str


def read_id_list(path: Path) -> set[str]:
    ids = read_ids(Path(path))
    if not ids:
        raise ManifestError(f"legacy list {path} contains no ids")
    return ids


def _inside(path: Path, roots: tuple[Path, ...]) -> bool:
    resolved = path.resolve()
    return any(resolved == r or r in resolved.parents for r in (root.resolve() for root in roots))


def load_dev_manifest(
    manifest_path: Path,
    extra_legacy_lists: list[Path] = (),
    legacy_asset_dirs: tuple[Path, ...] = LEGACY_TEST_ASSET_DIRS,
    verify_hashes: bool = True,
) -> list[DevObject]:
    denied, _ = pinned_legacy_ids()
    for p in extra_legacy_lists:
        denied |= read_id_list(Path(p))

    manifest_path = Path(manifest_path)
    with manifest_path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ManifestError(f"manifest missing columns {missing}")
        rows = list(reader)
    if not rows:
        raise ManifestError("manifest has no rows")

    base = manifest_path.parent
    seen: set[str] = set()
    objects = []
    for i, row in enumerate(rows, start=2):
        oid = row["object_id"].strip()
        if not OBJECT_ID_RE.fullmatch(oid) or ".." in oid:
            raise ManifestError(f"line {i}: object_id {oid!r} must match {OBJECT_ID_RE.pattern} without '..'")
        if oid.lower() in seen:
            raise ManifestError(f"line {i}: duplicate object_id {oid!r} (case-insensitive)")
        seen.add(oid.lower())
        if row["split"].strip() != "dev":
            raise ManifestError(f"line {i}: split must be 'dev', got {row['split']!r}")
        if oid.lower() in denied:
            raise ManifestError(f"line {i}: {oid!r} is on a legacy test list; refusing")
        paths = {}
        for key in ("image", "target"):
            p = Path(row[f"{key}_path"])
            p = p if p.is_absolute() else base / p
            if _inside(p, legacy_asset_dirs):
                raise ManifestError(f"line {i}: {key}_path {p} lies inside a legacy test asset tree")
            if not p.is_file():
                raise ManifestError(f"line {i}: {key}_path {p} does not exist")
            expected = row[f"{key}_sha256"].strip().lower()
            if not SHA256_RE.fullmatch(expected):
                raise ManifestError(f"line {i}: {key}_sha256 is not a sha256 hex digest")
            if verify_hashes and sha256_file(p) != expected:
                raise ManifestError(f"line {i}: {key}_sha256 mismatch for {p}")
            paths[key] = (p, expected)
        objects.append(DevObject(oid, paths["image"][0], paths["image"][1], paths["target"][0], paths["target"][1]))
    return objects
