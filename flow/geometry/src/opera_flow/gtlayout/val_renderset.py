"""Assemble a known-camera render set for the GT-layout VAL splits from the EXISTING GPAM renders (no new Blender run).

Why reuse: the VAL objects' DINOv3 conditioning (cond.npy) and MoGe-2 extraction were computed from the GPAM yaw-0
renders (exp_20261003_2322_gpam_data_v1), produced by the same known-camera protocol (fov 45, yaw 0, pitch 0, res 1024,
toolkit normalisation, Cycles). Re-rendering would risk pixel differences that break the extraction-provenance checks.
The evaluator (evaluate.py) only needs the layout below, which this module assembles and gates exactly as
render_job.render_one does after Blender: camera check, ss_coords64 (o_voxel), coords256, S2 frame validation.

  <out>/summary.json   dataset "objaverse_gpam", split "val_design" | "val_confirmation", protocol PROTOCOL_ID,
                       cohort_ids = the pinned split of references/gtlayout/pilot_v1.json, objects[uid] records,
                       set_gate
  <out>/inputs/<uid>/input.png            copied from render/<uid>/views/yaw_000.png (RGBA 1024^2), sha recorded
  <out>/gt/<uid>/{render.json, imported_vertices.npy, normalized_mesh.npz (copied), ss_coords64.npy, validation.json}

  python -m opera_flow.gtlayout.val_renderset --split val_design --gpam-render-root <.../gpam_data_v1/outputs> \
      --manifest references/gpam/manifest.json --out <RUN_EXP_DIR>/outputs/render_objaverse_gpam_val_design_job_task
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from .. import canonical
from .. import known_camera as kc
from ..provenance import sha256_file
from ..upstream import ensure_upstream_importable, upstream_commit

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PILOT_JSON = PROJECT_ROOT / "references" / "gtlayout" / "pilot_v1.json"
GT_FILES = ("render.json", "imported_vertices.npy", "normalized_mesh.npz", "ss_coords64.npy", "validation.json")
SPLITS = ("val_design", "val_confirmation", "pilot_train")


def load_gpam_split(split: str | None, pilot_json: Path = PILOT_JSON) -> list[str]:
    if split not in SPLITS:
        raise ValueError(f"objaverse_gpam split must be one of {SPLITS}, got {split!r}")
    return list(json.loads(pilot_json.read_text())[split])


def find_gpam_render(roots: list[Path], uid: str) -> Path | None:
    for root in roots:
        hits = sorted(Path(root).glob(f"*/render/{uid}"))
        if len(hits) > 1:
            raise RuntimeError(f"{uid}: render dir appears {len(hits)} times under {root}")
        if hits:
            return hits[0]
    return None


def assemble_one(rdir: Path, src_glb: Path, out: Path, uid: str) -> dict:
    """Mirror of render_job.render_one after Blender: copy artifacts, compute GT coords and the S2 validation."""
    from PIL import Image

    t0 = time.perf_counter()
    gdir, idir = out / "gt" / uid, out / "inputs" / uid
    gdir.mkdir(parents=True)
    idir.mkdir(parents=True)
    for name in ("render.json", "imported_vertices.npy", "normalized_mesh.npz"):
        shutil.copy2(rdir / name, gdir / name)
    shutil.copy2(rdir / "views" / "yaw_000.png", idir / "input.png")
    meta = json.loads((gdir / "render.json").read_text())
    recorded, declared = np.array(meta["transform_matrix"]), kc.blender_c2w()
    if not np.allclose(recorded, declared, atol=1e-4):
        raise RuntimeError("GPAM render camera differs from the declared protocol camera")
    for key, want in (("fov_deg", kc.FOV_DEG), ("yaw_deg", kc.YAW_DEG), ("pitch_deg", kc.PITCH_DEG),
                      ("resolution", kc.RESOLUTION)):
        if abs(float(meta[key]) - float(want)) > 1e-6:
            raise RuntimeError(f"GPAM render {key}={meta[key]} differs from the protocol ({want})")
    if abs(float(meta.get("pre_rot_z_deg", 0.0))) > 1e-9 or abs(float(meta.get("axis_fix_x_deg", 0.0))) > 1e-9:
        raise RuntimeError("GPAM render applied a front rotation or axis fix; protocol expects none for Objaverse")
    mesh = np.load(gdir / "normalized_mesh.npz")
    v, f = mesh["vertices"].astype(np.float64), mesh["faces"]
    coords = canonical.ss_coords_o_voxel(v, f)
    np.save(gdir / "ss_coords64.npy", coords)
    coords256 = canonical.ss_coords_o_voxel(v, f, res=256)
    cross = canonical.ss_coords_sampled(v, f)
    rgba = np.asarray(Image.open(idir / "input.png"))
    if rgba.shape != (kc.RESOLUTION, kc.RESOLUTION, 4):
        raise RuntimeError(f"unexpected render shape {rgba.shape}")
    val = canonical.validate_frame(v, f, coords, rgba[:, :, 3], kc.intrinsics(), kc.opencv_w2c(declared),
                                   coords256=coords256)
    val["raw_to_normalized"] = {"passed": True, "not_applicable": "non-OBJ source (glTF importer); S2 still gated"}
    val["diagnostics_not_gated"]["o_voxel_vs_sampled_iou64"] = canonical.grid_iou(canonical.dense(coords),
                                                                                  canonical.dense(cross))
    val["occupied_64"] = int(len(coords))
    val["occupied_32"] = int(len(canonical.cascade_coords(canonical.dense(coords))))
    val["assembled_from"] = str(rdir)
    (gdir / "validation.json").write_text(json.dumps(val, indent=1))
    return {"status": "rendered", "validation_passed": val["passed"], "seconds": round(time.perf_counter() - t0, 2),
            "source": str(src_glb), "source_sha256": sha256_file(src_glb) if src_glb.is_file() else None,
            "input_sha256": sha256_file(idir / "input.png"),
            "gt_sha256": {name: sha256_file(gdir / name) for name in GT_FILES}, "validation": val,
            "reused_render": str(rdir / "views" / "yaw_000.png"),
            "reused_render_sha256": sha256_file(rdir / "views" / "yaw_000.png")}


def main(argv=None, env=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--gpam-render-root", action="append", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--pilot", type=Path, default=PILOT_JSON)
    ap.add_argument("--objects", default="", help="comma-separated subset for smoke tests (default: whole split)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    environ = os.environ if env is None else env
    ensure_upstream_importable()
    cohort = sorted(load_gpam_split(a.split, a.pilot))
    requested = [x for x in a.objects.split(",") if x] or cohort
    if any(x not in cohort for x in requested):
        raise SystemExit("requested objects outside the split")
    man = {o["uid"]: o for o in json.loads(a.manifest.read_text())["objects"]}
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        raise SystemExit(f"{a.out} not empty")
    run_exp_dir = environ.get("RUN_EXP_DIR")
    run_exp_id = json.loads((Path(run_exp_dir) / "meta.json").read_text()).get("id") if run_exp_dir else None
    summary = {"protocol": kc.DATASET_PROTOCOL_IDS["objaverse_gpam"], "front_alignment": None,
               "dataset": "objaverse_gpam", "cohort_ids": cohort, "requested_ids": requested, "split": a.split,
               "run_exp_id": run_exp_id,
               "approval": "GT-layout guidance VAL (GPAM manifest VAL split, pilot_v1.json); renders reused from the"
                           " GPAM data build (same known-camera protocol), no new rendering",
               "pilot_json_sha256": sha256_file(a.pilot), "trellis2_commit": upstream_commit(),
               "gpam_render_roots": [str(r) for r in a.gpam_render_root],
               "camera": {"K": kc.intrinsics().tolist(), "c2w_blender": kc.blender_c2w().tolist(),
                          "w2c_opencv": kc.opencv_w2c(kc.blender_c2w()).tolist()},
               "manual_check_required": "visually inspect inputs/<id>/input.png front orientation before oracle use",
               "objects": {}}
    for uid in requested:
        try:
            rdir = find_gpam_render(a.gpam_render_root, uid)
            if rdir is None:
                raise FileNotFoundError("no GPAM render dir")
            summary["objects"][uid] = assemble_one(rdir, Path(man[uid]["path"]), a.out, uid)
        except Exception as e:  # noqa: BLE001 - every failure is recorded as a row, never dropped
            summary["objects"][uid] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(f"[val-renderset] {uid}: {summary['objects'][uid]['status']}", flush=True)
    gate = canonical.validate_set({k: v["validation"] for k, v in summary["objects"].items()
                                   if v.get("status") == "rendered"})
    gate["complete_cohort"] = all(summary["objects"].get(u, {}).get("status") == "rendered" for u in cohort)
    summary["set_gate"] = gate
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[val-renderset] DONE {len(requested)} objects; set_gate passed={gate.get('passed')} "
          f"failed={len(gate.get('failed', []))}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
