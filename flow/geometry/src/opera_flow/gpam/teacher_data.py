"""Spatial-teacher data: stock crops, frozen teacher extraction, train-only normalisation (run_exp only).

    # stage crops   (trellis2 env, CPU): stock TRELLIS.2 alpha crops of every view / input image
    python -m opera_flow.gpam.teacher_data crops --source gpam --data-root R [--data-root R2] --chunk I --n-chunks N
    python -m opera_flow.gpam.teacher_data crops --source render --render-dir RD
    # stage extract (teacher env, GPU): reads ONE crops dir, writes teacher arrays next to it
    python -m opera_flow.gpam.teacher_data extract --teacher moge2|vggt|dav2 --crops DIR \
        --teacher-source S --teacher-ckpt C
    # stage norm    (CPU): train-only per-channel mu/sigma, the frozen VGGT tau, and the label masks of every object
    python -m opera_flow.gpam.teacher_data norm --teacher T --extract-root ROOT [--extract-root ...] \
        --data-root R --gso-render-dir G

Layouts (all new, immutable; one directory per job task; docs/SPATIAL_TEACHER_FOLLOWUP.md sec. 10.4):
  crops_<src>_chunk<I>of<N>_job<J>_task<T>/ crops/<id>/<view>.png   cropped RGBA (box = upstream preprocess box)
                                            crops.json  per id/view: box, crop sha256, shared-pixel sha256, source sha
  <crops dir>/teacher_<name>_job<J>_task<T>/ data/<id>/feat.npy  [V, C, 64, 64] f16 | alpha64.npy [V, 64, 64] f16
                                            valid.npy  moge2 [V, 64, 64] f16 frac | vggt [V, 518, 518] f16 conf
                                            depth518.npy [V, 518, 518] f32 (render source only)
                                            summary.json  provenance + sha256 of every file
  norm_<name>_job<J>_task<T>/  norm.npz (mu [C], sigma [C], tau) | masks/<uid>.npy [8, 64, 64] bool | summary.json
GT use: none (GPAM training objects are disjoint Objaverse; render-source inputs are the arms' own input images).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from ..provenance import sha256_file
from ..upstream import PROJECT_ROOT
from . import teachers as tch

VIEW_NAMES = tuple(f"yaw_{y:03d}" for y in range(0, 360, 45))
PILOT_MANIFEST = PROJECT_ROOT / "references" / "moge_pilot" / "manifest.json"


def load_pilot_manifest(path: Path = PILOT_MANIFEST) -> dict:
    """The fixed MoGe pilot manifest; its own content hash (over the object list) must match."""
    m = json.loads(Path(path).read_text())
    body = json.dumps(m["objects"], sort_keys=True).encode()
    if hashlib.sha256(body).hexdigest() != m["objects_sha256"]:
        raise RuntimeError(f"{path}: object list does not match its recorded sha256")
    return m


UP518 = (np.arange(tch.IN_RES) * tch.GRID) // tch.IN_RES     # 518-pixel -> 64-cell index (nearest cell)


def _job(env=None):
    environ = os.environ if env is None else env
    return (environ.get("SLURM_ARRAY_JOB_ID") or environ.get("SLURM_JOB_ID"), environ.get("SLURM_ARRAY_TASK_ID", "0"))


def _fresh(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"{out} not empty")
    out.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ crops


def gpam_views(data_roots: list[Path]) -> dict[str, dict]:
    """uid -> {"split", "views": {view: (png path, sha256)}} from complete GPAM data chunk summaries."""
    out = {}
    for root in data_roots:
        # every GPAM data build of a root: the manifest chunks and the pinned replacement build (2026-10-13)
        for summ in sorted(Path(root).glob("gpam_data_*_job*_task*/summary.json")):
            d = json.loads(summ.read_text())
            if "summary" not in d:
                raise RuntimeError(f"{summ}: chunk incomplete")
            for uid, r in d["objects"].items():
                if r["status"] != "built":
                    continue
                if uid in out:
                    raise RuntimeError(f"{uid} built twice")
                rdir = Path(r["render_dir"])
                out[uid] = {"split": r["split"], "views": {
                    f"yaw_{int(y):03d}": (rdir / "views" / f"yaw_{int(y):03d}.png", h)
                    for y, h in r["views_sha256"].items()}}
                if sorted(out[uid]["views"]) != sorted(VIEW_NAMES):
                    raise RuntimeError(f"{uid}: views {sorted(out[uid]['views'])}")
    return out


def crop_one(png: Path, sha: str) -> tuple[np.ndarray, dict]:
    """Cropped RGBA exactly as upstream preprocess_image crops; asserts premultiply(crop) == stock output."""
    from PIL import Image

    from ..depth_perception import pixel_sha256, shared_input_image
    from ..practical_target import crop_box

    if sha256_file(png) != sha:
        raise RuntimeError(f"{png} changed since it was recorded")
    rgba = Image.open(png)
    if rgba.mode != "RGBA" or max(rgba.size) > 1024:
        raise RuntimeError(f"{png}: expected RGBA <= 1024 (no upstream resize), got {rgba.mode} {rgba.size}")
    box = crop_box(np.asarray(rgba)[:, :, 3])
    crop = np.asarray(rgba.crop(box))
    stock = shared_input_image(rgba)
    if not np.array_equal(tch.premultiply(crop), np.asarray(stock)):
        raise RuntimeError(f"{png}: premultiplied crop differs from the stock preprocess_image output")
    return crop, {"box": list(box), "source_sha256": sha, "shared_pixel_sha256": pixel_sha256(stock)}


def stage_crops(a, exp_dir: Path, env=None) -> int:
    from PIL import Image

    job, task = _job(env)
    if a.source == "gpam":
        allv = gpam_views(a.data_root)
        ids = sorted(allv)
        size = -(-len(ids) // a.n_chunks)
        ids = ids[(a.chunk - 1) * size: a.chunk * size]
        items = {u: allv[u]["views"] for u in ids}
        splits = {u: allv[u]["split"] for u in ids}
        src = f"gpam_chunk{a.chunk}of{a.n_chunks}"
    elif a.source == "manifest":       # pilot manifest (docs/MOGE_INTERVENTION_PLANNING.md sec. 1)
        man = load_pilot_manifest(a.manifest)
        objs = [o for o in man["objects"] if a.split in ("all", o["split"])]
        size = -(-len(objs) // a.n_chunks)
        objs = objs[(a.chunk - 1) * size: a.chunk * size]
        items = {o["uid"]: {o["view"]: (Path(o["png"]), o["sha256"])} for o in objs}
        splits = {o["uid"]: o["split"] for o in objs}
        src = f"pilot_{a.split}_chunk{a.chunk}of{a.n_chunks}"
    else:
        from ..generate import cohort_inputs, load_render_summary

        summary = load_render_summary(a.render_dir)
        ns = argparse.Namespace(input_protocol="known_camera", render_dir=a.render_dir, arm="b0")
        inputs = cohort_inputs(ns, [], summary)
        items = {o: {"input": v} for o, v in inputs.items() if not isinstance(v, str)}
        splits = {o: summary["dataset"] for o in items}
        src = summary["dataset"] + (f"_{summary['split']}" if summary.get("split") else "")
    out = exp_dir / "outputs" / f"crops_{src}_job{job}_task{task}"
    _fresh(out)
    rec = {"stage": "crops", "source": a.source, "source_args": {k: str(v) for k, v in vars(a).items()},
           "n": len(items), "objects": {}}
    if a.source == "manifest":
        rec["manifest_sha256"] = sha256_file(a.manifest)
    if a.source == "render":
        rec["render_summary_sha256"] = sha256_file(Path(a.render_dir) / "summary.json")
    for oid, views in items.items():
        try:
            d = out / "crops" / oid
            d.mkdir(parents=True)
            vr = {}
            for v, (png, sha) in sorted(views.items()):
                crop, meta = crop_one(png, sha)
                Image.fromarray(crop, "RGBA").save(d / f"{v}.png")
                vr[v] = {**meta, "crop_sha256": sha256_file(d / f"{v}.png"), "source": str(png)}
            rec["objects"][oid] = {"status": "cropped", "split": splits[oid], "views": vr}
        except Exception as e:
            rec["objects"][oid] = {"status": "failed", "split": splits[oid], "error": f"{type(e).__name__}: {e}"}
    failed = sorted(k for k, v in rec["objects"].items() if v["status"] != "cropped")
    rec["summary"] = {"requested": len(items), "cropped": len(items) - len(failed), "failed": failed}
    (out / "crops.json").write_text(json.dumps(rec, indent=1))
    print(f"[teacher-crops] {out} {rec['summary']['cropped']}/{len(items)}", flush=True)
    return 0 if len(failed) <= 0.01 * max(len(items), 1) else 3


# ------------------------------------------------------------------ extract


def stage_extract(a, exp_dir: Path, env=None) -> int:
    """Writes ONLY into this run_exp experiment's outputs; the crops directory (possibly another experiment) is read
    only and bound by the sha256 of its crops.json. Teachers receive the FULL source image (hash-checked) and the
    recorded crop box."""
    import torch
    from PIL import Image

    job, task = _job(env)
    crops = json.loads((a.crops / "crops.json").read_text())
    if "summary" not in crops:
        raise RuntimeError(f"{a.crops}: crops incomplete")
    ctag = a.crops.name.split("_job")[0].removeprefix("crops_")
    out = exp_dir / "outputs" / f"teacher_{a.teacher}_{ctag}_job{job}_task{task}"
    _fresh(out)
    teacher = tch.build_teacher(a.teacher, a.teacher_source, a.teacher_ckpt)
    full_maps = crops["source"] != "gpam"      # pilot / render inputs keep full-resolution maps (one view each)
    rec = {"stage": "extract", "teacher": a.teacher, "crops_dir": str(a.crops),
           "crops_json_sha256": sha256_file(a.crops / "crops.json"), "crops_source": crops["source"],
           "provenance": teacher.provenance, "contract": tch.__doc__, "gpu": torch.cuda.get_device_name(0),
           "torch": torch.__version__, "objects": {}}
    t0 = time.perf_counter()
    for oid, o in crops["objects"].items():
        if o["status"] != "cropped":
            rec["objects"][oid] = {"status": "crop_unavailable", "split": o["split"]}
            continue
        try:
            arrs: dict[str, list] = {}
            vmeta = {}
            for v, vr in sorted(o["views"].items()):
                src = Path(vr["source"])
                if sha256_file(src) != vr["source_sha256"]:
                    raise RuntimeError(f"{src} changed since the crops were recorded")
                full = np.asarray(Image.open(src))
                to = teacher(full, tuple(vr["box"]))
                arrs.setdefault("feat", []).append(to.feat64.astype(np.float16))
                arrs.setdefault("alpha64", []).append(tch.alpha_frac64(full, tuple(vr["box"])).astype(np.float16))
                if to.valid is not None:
                    arrs.setdefault("valid", []).append(to.valid.astype(np.float16))
                if "z64" in to.extra:
                    arrs.setdefault("z64", []).append(to.extra["z64"].astype(np.float32))
                if full_maps:
                    arrs.setdefault("depth518", []).append(to.depth518.astype(np.float32))
                    for k in ("depth1024", "mask1024", "normal1024"):
                        if k in to.extra:
                            arrs.setdefault(k, []).append(to.extra[k])
                vmeta[v] = to.meta
            d = out / "data" / oid
            d.mkdir(parents=True)
            hashes = {}
            for k, v in arrs.items():
                np.save(d / f"{k}.npy", np.stack(v))
                hashes[k] = sha256_file(d / f"{k}.npy")
            rec["objects"][oid] = {"status": "extracted", "split": o["split"], "views": sorted(o["views"]),
                                   "boxes": {v: vr["box"] for v, vr in o["views"].items()},
                                   "source_sha256": {v: vr["source_sha256"] for v, vr in o["views"].items()},
                                   "dir": str(d), "sha256": hashes, "feat_shape": list(arrs["feat"][0].shape),
                                   "view_meta": vmeta}
        except Exception as e:
            rec["objects"][oid] = {"status": "failed", "split": o["split"], "error": f"{type(e).__name__}: {e}"}
        if len(rec["objects"]) % 25 == 0:
            (out / "summary.json").write_text(json.dumps(rec, indent=1, default=str))
    failed = sorted(k for k, v in rec["objects"].items() if v["status"] != "extracted")
    rec["summary"] = {"requested": len(crops["objects"]), "extracted": len(crops["objects"]) - len(failed),
                      "failed": failed, "seconds": round(time.perf_counter() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"[teacher-extract] {a.teacher} {out} {rec['summary']}", flush=True)
    return 0 if len(failed) <= 0.01 * max(len(crops["objects"]), 1) else 3


def collect_extract(roots: list[Path], teacher: str) -> dict[str, dict]:
    """uid -> extraction record (complete summaries only; duplicates refused)."""
    out = {}
    for root in roots:
        for summ in sorted(Path(root).glob(f"teacher_{teacher}_*_job*_task*/summary.json")):
            d = json.loads(summ.read_text())
            if "summary" not in d or d.get("teacher") != teacher:
                raise RuntimeError(f"{summ}: incomplete or wrong teacher")
            for uid, r in d["objects"].items():
                if r["status"] == "extracted":
                    if uid in out:
                        raise RuntimeError(f"{uid} extracted twice for {teacher}")
                    out[uid] = r
    return out


# ------------------------------------------------------------------ norm (train only)


def fit_norm(teacher: str, recs: dict[str, dict], train: list[str], all_ids: list[str], rng_seed: int = 0) -> dict:
    """tau (vggt), label masks for all ids, and per-channel mu/sigma over labelled cells of TRAIN ids only."""
    tau = None
    if teacher == "vggt":
        rng = np.random.default_rng(rng_seed)
        samples = []
        for u in train:
            conf = np.load(Path(recs[u]["dir"]) / "valid.npy", mmap_mode="r")
            alpha = np.load(Path(recs[u]["dir"]) / "alpha64.npy")
            for v in range(conf.shape[0]):
                c = np.asarray(conf[v], np.float32)
                fg = (alpha[v] >= tch.ALPHA_MIN_FRAC)[UP518[:, None], UP518[None, :]]   # alpha cells -> 518 px
                vals = c[fg]
                if len(vals):
                    samples.append(rng.choice(vals, size=min(2000, len(vals)), replace=False))
        tau = float(np.quantile(np.concatenate(samples), tch.VGGT_TAU_QUANTILE))
    masks = {}
    for u in all_ids:
        d = Path(recs[u]["dir"])
        alpha = np.load(d / "alpha64.npy").astype(np.float32)
        valid = np.load(d / "valid.npy") if (d / "valid.npy").exists() else [None] * len(alpha)
        masks[u] = np.stack([tch.label_mask(alpha[v], tch.teacher_frac64(teacher, valid[v], tau))
                             for v in range(len(alpha))])
    s1 = s2 = None
    n = 0
    for u in train:
        f = np.load(Path(recs[u]["dir"]) / "feat.npy").astype(np.float64)        # [V, C, 64, 64]
        m = masks[u][:, None]                                                     # [V, 1, 64, 64]
        x = np.where(m, f, 0.0)
        s1 = x.sum((0, 2, 3)) if s1 is None else s1 + x.sum((0, 2, 3))
        s2 = (x * x).sum((0, 2, 3)) if s2 is None else s2 + (x * x).sum((0, 2, 3))
        n += int(m.sum())
    if n == 0:
        raise RuntimeError("no labelled training cell")
    mu = s1 / n
    sigma = np.sqrt(np.maximum(s2 / n - mu * mu, 0.0))
    return {"mu": mu.astype(np.float32), "sigma": np.maximum(sigma, 1e-6).astype(np.float32), "tau": tau,
            "n_cells": n, "masks": masks,
            "train_ids_sha256": hashlib.sha256("\n".join(sorted(train)).encode()).hexdigest()}


def stage_norm(a, exp_dir: Path, env=None) -> int:
    from .train import collect_objects, near_duplicates

    job, task = _job(env)
    out = exp_dir / "outputs" / f"norm_{a.teacher}_job{job}_task{task}"
    _fresh(out)
    recs = collect_extract(a.extract_root, a.teacher)
    objs = collect_objects(a.data_root)
    from ..generate import load_render_summary

    gsum = load_render_summary(a.gso_render_dir)
    gso = {}
    for oid, r in gsum["objects"].items():
        if r.get("status") == "rendered":
            f = a.gso_render_dir / "gt" / oid / "ss_coords64.npy"
            if sha256_file(f) != r["gt_sha256"]["ss_coords64.npy"]:
                raise RuntimeError(f"{f} differs from the render provenance")
            gso[oid] = np.load(f)
    if len(gso) != 30:
        raise RuntimeError(f"near-duplicate rule needs all 30 GSO occupancies, got {len(gso)}")
    drops = near_duplicates(objs, gso)
    missing = sorted(u for u in objs if u not in recs)
    ids = sorted(u for u in objs if u in recs and u not in drops)
    train = [u for u in ids if objs[u]["split"] == "train"]
    fit = fit_norm(a.teacher, recs, train, ids)
    (out / "masks").mkdir()
    mask_sha, empty_views = {}, 0
    for u, m in fit.pop("masks").items():
        np.save(out / "masks" / f"{u}.npy", m)
        mask_sha[u] = sha256_file(out / "masks" / f"{u}.npy")
        empty_views += int((m.sum((1, 2)) == 0).sum())
    np.savez(out / "norm.npz", mu=fit["mu"], sigma=fit["sigma"], tau=np.float64(np.nan if fit["tau"] is None
                                                                                   else fit["tau"]))
    rec = {"teacher": a.teacher, "rule": "train-only, labelled cells only, frozen; applied once to prediction and "
                                         "target as (u - mu)/sigma", "tau_rule": f"vggt: quantile "
           f"{tch.VGGT_TAU_QUANTILE} of depth_conf over alpha cells of train views (2000 px/view sample, seed 0)",
           "n_train": len(train), "n_ids": len(ids), "near_duplicates_dropped": sorted(drops),
           "missing_teacher_data": missing, "n_cells": fit["n_cells"], "tau": fit["tau"],
           "train_ids_sha256": fit["train_ids_sha256"], "channels": int(len(fit["mu"])),
           "views_without_label": empty_views, "norm_sha256": sha256_file(out / "norm.npz"),
           "masks_sha256": hashlib.sha256(json.dumps(mask_sha, sort_keys=True).encode()).hexdigest(),
           "mask_files": mask_sha, "extract_roots": [str(r) for r in a.extract_root]}
    (out / "summary.json").write_text(json.dumps(rec, indent=1))
    print(f"[teacher-norm] {a.teacher} C={rec['channels']} tau={rec['tau']} n_train={len(train)} "
          f"missing={len(missing)} sha={rec['norm_sha256']}", flush=True)
    return 0 if len(missing) <= 0.02 * len(objs) else 3


def load_norm(norm_dir: Path) -> dict:
    """Frozen normalisation (hash-checked against its own summary)."""
    s = json.loads((Path(norm_dir) / "summary.json").read_text())
    if sha256_file(Path(norm_dir) / "norm.npz") != s["norm_sha256"]:
        raise RuntimeError(f"{norm_dir}/norm.npz differs from its summary")
    z = np.load(Path(norm_dir) / "norm.npz")
    tau = float(z["tau"])
    return {"teacher": s["teacher"], "mu": z["mu"], "sigma": z["sigma"], "tau": None if np.isnan(tau) else tau,
            "sha256": s["norm_sha256"], "dir": str(norm_dir), "summary": s}


def main(argv=None, env=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    c = sub.add_parser("crops")
    c.add_argument("--source", required=True, choices=("gpam", "render", "manifest"))
    c.add_argument("--manifest", type=Path, default=PILOT_MANIFEST)
    c.add_argument("--split", default="all", choices=("all", "train", "val"))
    c.add_argument("--data-root", type=Path, action="append", default=[])
    c.add_argument("--render-dir", type=Path)
    c.add_argument("--chunk", type=int, default=1)
    c.add_argument("--n-chunks", type=int, default=1)
    e = sub.add_parser("extract")
    e.add_argument("--teacher", required=True, choices=tch.TEACHERS)
    e.add_argument("--crops", type=Path, required=True)
    e.add_argument("--teacher-source", type=Path, required=True)
    e.add_argument("--teacher-ckpt", type=Path, required=True)
    n = sub.add_parser("norm")
    n.add_argument("--teacher", required=True, choices=tch.TEACHERS)
    n.add_argument("--extract-root", type=Path, action="append", required=True)
    n.add_argument("--data-root", type=Path, action="append", required=True)
    n.add_argument("--gso-render-dir", type=Path, required=True)
    a = p.parse_args(argv)
    if a.stage == "crops" and (a.source == "gpam") != bool(a.data_root) or a.stage == "crops" and (
            a.source == "render") != bool(a.render_dir):
        p.error("--source gpam needs --data-root; --source render needs --render-dir")
    from ..runexp import RunExpError, wait_for_run_exp_meta

    try:
        exp_dir, _meta = wait_for_run_exp_meta(PROJECT_ROOT, env=env)
    except RunExpError as err:
        print(f"REFUSED: {err}", file=sys.stderr)
        return 2
    if a.stage == "extract":
        return stage_extract(a, exp_dir, env)
    return stage_crops(a, exp_dir, env) if a.stage == "crops" else stage_norm(a, exp_dir, env)


if __name__ == "__main__":
    sys.exit(main())
