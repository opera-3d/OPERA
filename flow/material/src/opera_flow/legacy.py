"""The two ICLR evaluation cohorts, pinned as immutable local snapshots.

Built 2026-10-03 from Research/Projects/RQ2/configs (cross-checked against
Datasets/GSO30 and Knowledge/reports/.../omni100_groups.csv); full source paths
and hashes are in references/legacy_cohorts/PROVENANCE.json.

This is ID-level denial only. Content-level deduplication (assets, geometry,
images) against these cohorts and against backbone training data is still
required and is NOT performed here.
"""

from __future__ import annotations

from pathlib import Path

from .provenance import sha256_file

COHORT_DIR = Path(__file__).resolve().parents[2] / "references" / "legacy_cohorts"

# file name -> (sha256 of the snapshot, number of object ids)
PINNED_COHORTS = {
    "gso30.txt": ("845a950db386fec6cbc6ff3f874319ff8499ccadbfec28d45659dac08b867f6b", 30),
    "omni100.tsv": ("74beb15c766b69722dd9aedfa8b3a043fa8224e8b76e4c892f86ae143829ce17", 100),
}


class LegacyCohortError(RuntimeError):
    pass


def read_ids(path: Path) -> set[str]:
    """First whitespace-separated token of every non-empty, non-comment line, lower-cased."""
    ids = set()
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.add(line.split()[0].lower())
    return ids


def pinned_legacy_ids(cohort_dir: Path = COHORT_DIR) -> tuple[set[str], list[dict]]:
    """Union of both pinned cohorts, after verifying each snapshot's hash and count."""
    union: set[str] = set()
    record = []
    for name, (digest, count) in PINNED_COHORTS.items():
        path = cohort_dir / name
        if not path.is_file():
            raise LegacyCohortError(f"pinned legacy cohort {path} is missing")
        found = sha256_file(path)
        if found != digest:
            raise LegacyCohortError(f"{path}: sha256 {found} != pinned {digest}")
        ids = read_ids(path)
        if len(ids) != count:
            raise LegacyCohortError(f"{path}: {len(ids)} ids, pinned count {count}")
        union |= ids
        record.append({"file": name, "sha256": found, "count": count})
    return union, record
