"""Build Plan A partial-view occupancy targets for one (dataset, seed) from the B0 baseline (GPU for DAV2).

    python -m opera_flow.make_targets --depth-kind dav2_relative_inverse|gt_render_z|teacher_z \
        --render-dir R --baseline-dir B [--dav2-source S --dav2-weights W] [--settings configs/practical/x.json]

Per cohort id, under $RUN_EXP_DIR/outputs/targets_<kind>_<dataset>_seed<s>_job<J>_task<T>/:
  <id>__target.npz   labels int8 (64,64,64) + meta JSON (targets.py partial_view contract, validated)
  summary.json       one row per cohort id (failures kept), sha256 of every target, binding to the render
                     set, the baseline generation set and the practical settings.

dav2_relative_inverse (practical arm g_depth): reads ONLY the input image, the declared global camera,
DAV2 on the stock TRELLIS.2 shared input and the B0 mesh of the same object/seed. No GT.
gt_render_z (labelled oracle arm g_gtdepth): additionally reads the GT normalized mesh (hash-checked
against the render provenance) to get the true camera z; everything else identical.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import practical_target as pt
from .provenance import sha256_file
from .upstream import PROJECT_ROOT


class TargetBuildError(RuntimeError):
    pass


def load_settings(path: Path | None) -> tuple[pt.PracticalSettings, dict]:
    if path is None:
        return pt.PracticalSettings(), {"path": None, "note": "PracticalSettings defaults"}
    d = json.loads(Path(path).read_text())
    s = pt.PracticalSettings(**d["practical"])
    return s, {"path": str(path), "sha256": sha256_file(path)}


def load_baseline(baseline_dir: Path, render_sha: str) -> dict:
    rec = json.loads((Path(baseline_dir) / "generation.json").read_text())
    if rec.get("arm") != "b0":
        raise TargetBuildError(f"baseline set is arm {rec.get('arm')!r}, expected b0")
    if rec.get("render_summary_sha256") != render_sha:
        raise TargetBuildError("baseline was generated from a different render set")
    if "summary" not in rec:
        raise TargetBuildError("baseline generation set has no final summary")
    return rec


def load_teacher_extract(extract_dir: Path, norm_dir: Path | None) -> dict:
    """A teacher extraction of THIS render set's input images (teacher_data extract, render source)."""
    from .gpam.teacher_data import load_norm

    rec = json.loads((Path(extract_dir) / "summary.json").read_text())
    crops = json.loads((Path(rec["crops_dir"]) / "crops.json").read_text())
    if "summary" not in rec or crops.get("source") != "render":
        raise TargetBuildError(f"{extract_dir}: incomplete or not a render-source extraction")
    if sha256_file(Path(rec["crops_dir"]) / "crops.json") != rec["crops_json_sha256"]:
        raise TargetBuildError("crops.json changed since extraction")
    norm = None
    if rec["teacher"] == "vggt":
        if norm_dir is None:
            raise TargetBuildError("vggt depth validity needs --teacher-norm (frozen tau)")
        norm = load_norm(norm_dir)
        if norm["teacher"] != "vggt":
            raise TargetBuildError("norm file is not the vggt one")
    return {"teacher": rec["teacher"], "rec": rec, "crops": crops, "norm": norm, "dir": str(extract_dir)}


def teacher_depth(tx: dict, oid: str, image_sha: str) -> tuple[np.ndarray, dict]:
    """Teacher camera z on the 518 grid of the input crop; NaN where the teacher's fixed mask is invalid."""
    o = tx["rec"]["objects"].get(oid, {})
    c = tx["crops"]["objects"].get(oid, {})
    if o.get("status") != "extracted":
        raise TargetBuildError(f"no teacher extraction ({o.get('status')})")
    if c["views"]["input"]["source_sha256"] != image_sha:
        raise TargetBuildError("teacher extraction was made from a different input image")
    d = Path(o["dir"])
    for k in ("depth518", "valid") if tx["teacher"] == "vggt" else ("depth518",):
        if sha256_file(d / f"{k}.npy") != o["sha256"][k]:
            raise TargetBuildError(f"{k}.npy changed since extraction")
    depth = np.load(d / "depth518.npy")[0].astype(np.float64)
    if tx["teacher"] == "vggt":
        depth = np.where(np.load(d / "valid.npy")[0].astype(np.float32) >= tx["norm"]["tau"], depth, np.nan)
    return depth, {"name": tx["teacher"], "extract_dir": tx["dir"], "depth_sha256": o["sha256"]["depth518"],
                   "tau": None if tx["norm"] is None else tx["norm"]["tau"],
                   "valid_fraction": float(np.isfinite(depth).mean())}


def build_one(oid: str, image_path: Path, image_sha: str, base: dict, kind: str, settings, render_dir: Path,
              render_rec: dict, extractor, commit: str, out: Path) -> dict:
    import trimesh
    from PIL import Image

    from .depth_perception import shared_input_image
    from .targets import validate_target

    t0 = time.perf_counter()
    if sha256_file(image_path) != image_sha:
        raise TargetBuildError("input image changed since it was recorded")
    if base.get("status") != "generated":
        raise TargetBuildError(f"no baseline mesh ({base.get('status')})")
    if base.get("input_sha256") != image_sha:
        raise TargetBuildError("baseline was generated from a different input image")
    if sha256_file(Path(base["mesh"])) != base["mesh_sha256"]:
        raise TargetBuildError("baseline mesh changed since generation")
    mesh = trimesh.load(base["mesh"], force="mesh", process=False)
    bv, bf = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces)
    rgba = Image.open(image_path)
    alpha = np.asarray(rgba)[:, :, 3]
    extra = {}
    if kind == "teacher_z":
        depth, extra["teacher"] = teacher_depth(extractor, oid, image_sha)
    elif kind == "dav2_relative_inverse":
        shared = shared_input_image(rgba)
        feat = extractor.extract(shared, image_sha)
        depth = feat.relative_inverse_depth.numpy().astype(np.float64)
        extra["dav2"] = {k: feat.provenance[k] for k in ("shared_input_pixel_sha256", "depth")}
    else:
        gdir = Path(render_dir) / "gt" / oid
        if sha256_file(gdir / "normalized_mesh.npz") != render_rec["gt_sha256"]["normalized_mesh.npz"]:
            raise TargetBuildError("normalized_mesh.npz differs from the render provenance")
        nm = np.load(gdir / "normalized_mesh.npz")
        depth = pt.gt_render_z(nm["vertices"].astype(np.float64), nm["faces"], alpha)
    labels, lmeta = pt.build_labels(alpha, depth, bv, bf, settings, depth_kind=kind,
                                    teacher=extractor["teacher"] if kind == "teacher_z" else None)
    if lmeta.get("status") != "ok":
        reason = lmeta.get("depth_fit", {}).get("reason", "")
        failed_gates = {k: g for k, g in lmeta.get("gates", {}).items() if not g["passed"]}
        raise TargetBuildError(f"target not built: {lmeta.get('status')} {reason} {failed_gates}")
    meta = pt.target_meta(oid, image_sha, commit, lmeta)
    validate_target(labels, meta, oid, image_sha)  # contract check before anything consumes it
    path = out / f"{oid}__target.npz"
    np.savez_compressed(path, labels=labels, meta=json.dumps(meta))
    return {"status": "built", "target": str(path), "target_sha256": sha256_file(path),
            "input_sha256": image_sha, "baseline_mesh_sha256": base["mesh_sha256"], "counts": lmeta["counts"],
            "pose": lmeta["pose"], "yaw_top8": lmeta["yaw_search"]["top8"],
            "yaw_silhouette_iou": lmeta["yaw_search"]["silhouette_iou"], "depth_fit": lmeta["depth_fit"],
            "baseline_zbuffer_coverage": lmeta["baseline_zbuffer_coverage"],
            "valid_depth_fraction": lmeta["valid_depth_fraction"], "gates": lmeta["gates"],
            "surface_points_outside_grid": lmeta["surface_points_outside_grid"],
            "seconds": round(time.perf_counter() - t0, 2), **extra}


def main(argv: list[str] | None = None, env: dict | None = None) -> int:
    from .generate import GenerateError, cohort_inputs, load_render_summary

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--depth-kind", required=True, choices=pt.DEPTH_KINDS)
    p.add_argument("--render-dir", required=True, type=Path)
    p.add_argument("--baseline-dir", required=True, type=Path)
    p.add_argument("--dav2-source", type=Path)
    p.add_argument("--dav2-weights", type=Path)
    p.add_argument("--settings", type=Path)
    p.add_argument("--teacher-extract", type=Path, help="teacher_z: teacher_data extraction dir of THIS render set")
    p.add_argument("--teacher-norm", type=Path, help="teacher_z with vggt: frozen norm dir (tau)")
    p.add_argument("--objects", default="")
    a = p.parse_args(argv)
    if a.depth_kind == "dav2_relative_inverse" and not (a.dav2_source and a.dav2_weights):
        p.error("dav2_relative_inverse needs --dav2-source and --dav2-weights")
    if (a.depth_kind == "teacher_z") != bool(a.teacher_extract):
        p.error("--teacher-extract is required for (and only for) teacher_z")

    from .runexp import RunExpError, wait_for_run_exp_meta
    from .upstream import ensure_upstream_importable

    try:
        exp_dir, meta = wait_for_run_exp_meta(PROJECT_ROOT, env=env)
        ensure_upstream_importable()
    except (RunExpError, RuntimeError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    environ = os.environ if env is None else env
    job = environ.get("SLURM_ARRAY_JOB_ID") or environ.get("SLURM_JOB_ID")
    task = environ.get("SLURM_ARRAY_TASK_ID", "0")
    try:
        summary = load_render_summary(a.render_dir)
        render_sha = sha256_file(a.render_dir / "summary.json")
        base = load_baseline(a.baseline_dir, render_sha)
        settings, settings_rec = load_settings(a.settings)
        ns = argparse.Namespace(input_protocol="known_camera", render_dir=a.render_dir, arm="b0")
        inputs = cohort_inputs(ns, [x for x in a.objects.split(",") if x], summary)
    except (GenerateError, TargetBuildError, OSError, ValueError, KeyError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    tag = summary["dataset"] + (f"_{summary['split']}" if summary.get("split") else "")
    bjob = Path(a.baseline_dir).name.rsplit("_job", 1)[-1]  # baseline identity (job_task) in the name (P1)
    stag = "default" if a.settings is None else settings_rec["sha256"][:8]
    btag = f"_{base['run_tag']}" if base.get("run_tag") else ""
    tx = load_teacher_extract(a.teacher_extract, a.teacher_norm) if a.depth_kind == "teacher_z" else None
    kname = a.depth_kind + (f"_{tx['teacher']}" if tx else "")
    out = exp_dir / "outputs" / (f"targets_{kname}_{tag}_seed{base['base_seed']}{btag}_b0job{bjob}"
                                 f"_set{stag}_job{job}_task{task}")
    if out.exists() and any(out.iterdir()):
        print(f"REFUSED: {out} not empty", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    record = {"depth_kind": a.depth_kind, "dataset": summary["dataset"], "split": summary.get("split"),
              "base_seed": base["base_seed"], "run_exp_id": meta.get("id"), "opera_flow_commit": meta["git"]["commit"],
              "render_dir": str(a.render_dir), "render_summary_sha256": render_sha,
              "baseline_dir": str(a.baseline_dir),
              "baseline_generation_sha256": sha256_file(a.baseline_dir / "generation.json"),
              "settings": asdict(settings), "settings_file": settings_rec, "generator": pt.GENERATOR_NAME,
              "gt_use": "GT normalized mesh depth (ORACLE)" if a.depth_kind == "gt_render_z"
              else "none (input image, declared camera, depth teacher, B0 mesh)", "objects": {}}
    extractor = None
    if tx is not None:
        extractor = tx
        record["teacher"] = {"name": tx["teacher"], "extract_dir": tx["dir"],
                             "extract_summary_sha256": sha256_file(Path(tx["dir"]) / "summary.json"),
                             "provenance": tx["rec"]["provenance"],
                             "norm": None if tx["norm"] is None
                             else {k: tx["norm"][k] for k in ("dir", "sha256", "tau")}}
    if a.depth_kind == "dav2_relative_inverse":
        from .depth_perception import DAV2Path3Extractor

        extractor = DAV2Path3Extractor(a.dav2_source, a.dav2_weights)
        record["dav2"] = {"source": extractor.source, "weights": extractor.weights}
    for oid, item in inputs.items():
        if isinstance(item, str):
            record["objects"][oid] = {"status": "input_unavailable", "error": item}
        else:
            try:
                record["objects"][oid] = build_one(
                    oid, item[0], item[1], base["objects"].get(oid, {"status": "absent"}), a.depth_kind, settings,
                    a.render_dir, summary["objects"][oid], extractor, meta["git"]["commit"], out)
            except Exception as e:  # every object keeps a row
                record["objects"][oid] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        (out / "summary.json").write_text(json.dumps(record, indent=1, default=str))
    failed = sorted(k for k, v in record["objects"].items() if v["status"] != "built")
    record["summary"] = {"requested": len(inputs), "built": len(inputs) - len(failed), "failed": failed}
    (out / "summary.json").write_text(json.dumps(record, indent=1, default=str))
    return 0 if not failed else 3


if __name__ == "__main__":
    sys.exit(main())
