"""The gso30_pilot protocol: the ONLY sanctioned path to GSO-30 assets in this project.

Owner authorisation (2026-10-03): GSO-30 may serve as an initial benchmark/pilot for the
Plan A campaign. It is an already-seen benchmark, not a held-out test. Development
manifests keep denying GSO-30 and Omni-100 (manifest.py); this module does not relax that.

Rules enforced here:
  * exactly the 30 pinned ids (legacy snapshot gso30.txt) and the pinned manifest sha256;
  * uses limited to "inference" and "evaluation"; calibration, tuning and training are refused;
  * GT assets (meshes, GT views, cameras, novel views) are withheld unless the caller asks
    for them (include_gt=True), which only oracle and evaluation code may do. The practical
    arm sees the input front image only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .legacy import COHORT_DIR, PINNED_COHORTS, read_ids
from .provenance import sha256_file

CAMPAIGN = "gso30_pilot"
MANIFEST_PATH = Path(__file__).resolve().parents[2] / "references" / "gso30_pilot" / "manifest.json"
PINNED_MANIFEST_SHA256 = "73099f40942dd92013147ddb75e4276045ce8e480340f2a83700b0e94481a6ef"
# "input_rendering": owner-approved 2026-10-03 known-camera re-render of GSO inputs from GT meshes,
# shared by every arm (render_job.py). Still no calibration/tuning/training.
ALLOWED_USES = ("inference", "evaluation", "input_rendering")
GT_SINGLE = ("gt_mesh_obj", "gt_mesh_mtl", "gt_mesh_texture", "gt6_cameras")
GT_LISTS = {"gt6_views": 6, "novel_views": 16}


class GsoPilotError(ValueError):
    pass


@dataclass(frozen=True)
class GsoAsset:
    path: Path
    sha256: str


@dataclass(frozen=True)
class GsoPilotObject:
    object_id: str
    front: GsoAsset
    gt: dict | None  # None unless include_gt=True


def _asset(rec: dict, where: str) -> GsoAsset:
    if not rec.get("present"):
        raise GsoPilotError(f"{where}: required asset missing ({rec.get('path')})")
    return GsoAsset(Path(rec["path"]), rec["sha256"])


def load_gso30_pilot(use: str, include_gt: bool = False, verify_files: bool = False,
                     manifest_path: Path = MANIFEST_PATH) -> list[GsoPilotObject]:
    if use not in ALLOWED_USES:
        raise GsoPilotError(f"GSO-30 use {use!r} refused: only {ALLOWED_USES} (no calibration/tuning/training)")
    digest = sha256_file(manifest_path)
    if digest != PINNED_MANIFEST_SHA256:
        raise GsoPilotError(f"{manifest_path}: sha256 {digest} != pinned {PINNED_MANIFEST_SHA256}")
    m = json.loads(Path(manifest_path).read_text())
    if m.get("campaign") != CAMPAIGN:
        raise GsoPilotError(f"manifest campaign {m.get('campaign')!r} != {CAMPAIGN!r}")
    pinned_sha, pinned_count = PINNED_COHORTS["gso30.txt"]
    if m["id_list"]["sha256"] != pinned_sha or m["id_list"]["count"] != pinned_count:
        raise GsoPilotError("manifest was not built from the pinned GSO-30 id snapshot")
    pinned_ids = read_ids(COHORT_DIR / "gso30.txt")
    if sha256_file(COHORT_DIR / "gso30.txt") != pinned_sha or set(m["objects"]) != pinned_ids:
        raise GsoPilotError("manifest object ids differ from the pinned GSO-30 snapshot")

    out = []
    for oid in sorted(m["objects"]):
        rec = m["objects"][oid]
        front = _asset(rec["front"], f"{oid}.front")
        if (rec["front"].get("mode"), rec["front"].get("width"), rec["front"].get("height")) != ("RGBA", 1024, 1024):
            raise GsoPilotError(f"{oid}.front is not the recorded 1024x1024 RGBA image")
        gt = None
        if include_gt:
            gt = {k: _asset(rec[k], f"{oid}.{k}") for k in GT_SINGLE}
            for k, n in GT_LISTS.items():
                if len(rec[k]) != n:
                    raise GsoPilotError(f"{oid}.{k}: expected {n} entries")
                gt[k] = [_asset(r, f"{oid}.{k}[{i}]") for i, r in enumerate(rec[k])]
        if verify_files:
            assets = [front]
            for v in (gt or {}).values():
                assets.extend(v if isinstance(v, list) else [v])
            for a in assets:
                if not a.path.is_file() or sha256_file(a.path) != a.sha256:
                    raise GsoPilotError(f"{oid}: {a.path} missing or changed since the manifest was built")
        out.append(GsoPilotObject(oid, front, gt))
    return out
