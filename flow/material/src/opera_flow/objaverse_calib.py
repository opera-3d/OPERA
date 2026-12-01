"""Disjoint-Objaverse calibration cohort (the ONLY data on which practical-arm settings are chosen).

Manifest built read-only on the cluster by scripts/build_objaverse_calib_manifest.py (rule fixed in that
script before any result), committed and pinned here. GT of these objects may be used for calibration
targets and oracles; GSO-30 is never used for calibration, tuning or training.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .legacy import pinned_legacy_ids
from .provenance import sha256_file

MANIFEST_PATH = Path(__file__).resolve().parents[2] / "references" / "objaverse_calib" / "manifest.json"
PINNED_MANIFEST_SHA256 = "33bedc8e022901a2c6ea93e0d6560457a9a0139285c18c963d6919e99be4ba30"
# Deterministic supplement (2026-10-04, after the fit common set was 58 < 60): scripts/build_objaverse_calib_ext.py
EXT_MANIFEST_PATH = MANIFEST_PATH.parent / "manifest_ext.json"
PINNED_EXT_MANIFEST_SHA256 = "b86c54ba6f0ee7a317bf3612dc523941f6a983d567df498ae2d48d15dac36795"
SPLITS = ("fit", "val", "fit_ext")


def local_glb_path(path: str) -> Path:
    """Remap the manifest's GLB location to a local mirror: OBJAVERSE_GLB_ROOT replaces everything up to and
    including the 'glbs' directory (manifest sha256 stays pinned; only the lookup location changes)."""
    root = os.environ.get("OBJAVERSE_GLB_ROOT")
    if not root:
        return Path(path)
    parts = Path(path).parts
    return Path(root).joinpath(*parts[parts.index("glbs") + 1:])


class CalibrationManifestError(ValueError):
    pass


def load_calibration_manifest(split: str, manifest_path: Path = MANIFEST_PATH,
                              verify_files: bool = False) -> dict[str, Path]:
    if split not in SPLITS:
        raise CalibrationManifestError(f"split must be one of {SPLITS}")
    digest = sha256_file(manifest_path)
    if digest != PINNED_MANIFEST_SHA256:
        raise CalibrationManifestError(f"{manifest_path}: sha256 {digest} != pinned {PINNED_MANIFEST_SHA256}")
    m = json.loads(Path(manifest_path).read_text())
    if split == "fit_ext":
        main_uids = {o["uid"] for o in m["objects"]}
        if sha256_file(EXT_MANIFEST_PATH) != PINNED_EXT_MANIFEST_SHA256:
            raise CalibrationManifestError(f"{EXT_MANIFEST_PATH} differs from the pinned supplement")
        m = json.loads(EXT_MANIFEST_PATH.read_text())
        if main_uids & {o["uid"] for o in m["objects"]}:
            raise CalibrationManifestError("supplement overlaps the calibration manifest")
    if m.get("campaign") != "objaverse_calib":
        raise CalibrationManifestError("not an objaverse_calib manifest")
    legacy, _ = pinned_legacy_ids()
    out = {}
    for o in m["objects"]:
        if o["uid"].lower() in legacy:
            raise CalibrationManifestError(f"{o['uid']} is a legacy evaluation id")
        if o["split"] != split:
            continue
        gp = local_glb_path(o["path"])
        if verify_files and (not gp.is_file() or sha256_file(gp) != o["sha256"]):
            raise CalibrationManifestError(f"{o['uid']}: {gp} missing or changed")
        out[o["uid"]] = gp
    return out
