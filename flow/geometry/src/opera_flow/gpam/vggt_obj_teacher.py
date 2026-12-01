"""Flow-GPAM teacher T5' (owner request 2026-10-15): frozen VGGT-object aggregator patch tokens as the readout target,
replacing DAV2 path_3. Single image per call (B = 1, S = 1), ReconViaGen preprocessing (gtlayout/vggt_tokens.py, the
same code as the C2 cache), pinned checkpoint Stable-X/vggt-object-v0-1 @ aac569c2. No GT, no multi-view.

Target tensor (fixed before training, recorded in docs/FLOW_GPAM_RUN_LOG.md):
  * tokens of aggregator layers (4, 11, 17, 23) (the layers VGGT's own DPT heads consume), patch tokens only
    (patch_start 5), 37 x 37 grid over the 518 x 518 ReconViaGen crop, concatenated to 8,192 channels;
  * a frozen linear projection to 256 channels (= the DAV2 path_3 width, so the readout architecture and parameter
    count are identical to readout A): PCA (mean + top-256 eigenvectors) fitted ONCE on TRAIN objects only
    (first 200 TRAIN uids by sha256('opera-gpam-vggt-pca-v1:' + uid), all 8 views, 128 seeded patches per view);
  * resampled bilinearly (border padding) at the 64 x 64 cell centres of the stock TRELLIS.2 crop box
    (practical_target.crop_box of the view's alpha = the DAV2 crop), through the exact inverse of the ReconViaGen crop
    (gtlayout/vggt_depth.py mapping, round-trip tested).
Training and inference call the same `features_for_image`. The loss stays the legacy per-sample per-channel std_mse of
readout A (scale-free), so the DAV2 readout A is the matched reference (same data, draws, seed, budget, loss).

  python -m opera_flow.gpam.vggt_obj_teacher pca --data-root R ...
  python -m opera_flow.gpam.vggt_obj_teacher extract --data-root R --pca PCA.npz --chunk I --n-chunks N ...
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

PCA_DIM = 256
N_FIT_OBJ = 200
PATCHES_PER_VIEW = 128
GRID_TOK = 37
G = 64


def tokens_for_image(model, rgba: np.ndarray) -> np.ndarray:
    """RGBA (H, W, 4) uint8 -> [37, 37, 8192] float32 patch tokens of layers (4, 11, 17, 23)."""
    from ..gtlayout.vggt_tokens import extract_tokens, prepare_view

    t = extract_tokens(model, prepare_view(rgba))                   # [4, 1369, 2048] float16
    return np.ascontiguousarray(t.astype(np.float32).transpose(1, 0, 2).reshape(GRID_TOK, GRID_TOK, -1))


def crop_affine_for(rgba: np.ndarray) -> dict:
    import torch
    import torch.nn.functional as F

    from ..gtlayout.vggt_depth import crop_affine

    t = torch.from_numpy(np.ascontiguousarray(rgba)).float().permute(2, 0, 1)[None] / 255.0
    return crop_affine((F.interpolate(t[:, 3:4], 518, mode="nearest")[0, 0].numpy() > 0.5).astype(np.float32))


def to_crop_grid(tok: np.ndarray, aff: dict, box, img_wh) -> np.ndarray:
    """[37, 37, C] tokens on the ReconViaGen crop -> [C, 64, 64] at the TRELLIS crop-box cell centres."""
    import torch
    import torch.nn.functional as F

    W, H = img_wh
    x0, y0, x1, y1 = box
    cx = x0 + (np.arange(G) + 0.5) * (x1 - x0) / G
    cy = y0 + (np.arange(G) + 0.5) * (y1 - y0) / G
    gx, gy = np.meshgrid(cx, cy)
    ox = ((2 * (gx * 518.0 / W) + 1) / 518.0 - 1 - aff["trans_x"]) / aff["scale_x"]
    oy = ((2 * (gy * 518.0 / H) + 1) / 518.0 - 1 - aff["trans_y"]) / aff["scale_y"]
    grid = torch.from_numpy(np.stack([ox, oy], -1)[None]).float()
    m = torch.from_numpy(np.ascontiguousarray(tok.transpose(2, 0, 1))[None]).float()
    return F.grid_sample(m, grid, mode="bilinear", padding_mode="border", align_corners=False)[0].numpy()


def load_pca(path: Path) -> dict:
    d = np.load(path)
    return {"mean": d["mean"].astype(np.float32), "W": d["W"].astype(np.float32), "sha256": sha256_file(path)}


def features_for_image(model, pca: dict, rgba: np.ndarray) -> np.ndarray:
    """The ONE feature function of training and inference: [256, 64, 64] float32 on the stock TRELLIS crop grid."""
    from ..practical_target import crop_box

    tok = tokens_for_image(model, rgba)
    proj = (tok.reshape(-1, tok.shape[-1]) - pca["mean"]) @ pca["W"]
    proj = proj.reshape(GRID_TOK, GRID_TOK, -1)
    return to_crop_grid(proj, crop_affine_for(rgba), crop_box(rgba[:, :, 3]), (rgba.shape[1], rgba.shape[0]))


def index_features(roots: list[Path]) -> dict[str, dict]:
    """uid -> {"dir", "sha256"} over complete extract chunks (duplicates refused)."""
    out = {}
    for r in roots:
        for s in sorted(Path(r).glob("vggt_obj_feat_chunk*_job*_task*/summary.json")):
            d = json.loads(s.read_text())
            if "summary" not in d:
                raise RuntimeError(f"{s}: extract chunk incomplete")
            for uid, o in d["objects"].items():
                if o["status"] != "ok":
                    continue
                if uid in out:
                    raise RuntimeError(f"{uid} extracted twice")
                out[uid] = {"dir": o["dir"], "sha256": o["feat_sha256"], "pca_sha256": d["pca"]["sha256"]}
    return out


def _views(data_roots):
    from .teacher_data import gpam_views

    return gpam_views(data_roots)


def main(argv=None, env=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("pca", "extract"))
    p.add_argument("--data-root", type=Path, action="append", required=True)
    p.add_argument("--reconviagen-root", type=Path, required=True)
    p.add_argument("--vggt-ckpt-dir", type=Path, required=True)
    p.add_argument("--vggt-sha256", required=True)
    p.add_argument("--pca", type=Path, help="extract: the frozen TRAIN PCA (pca stage output)")
    p.add_argument("--c2-token-root", type=Path, action="append", default=[],
                   help="extract integrity check: compare raw tokens with the C2 VGGT cache where views overlap")
    p.add_argument("--chunk", type=int, default=1)
    p.add_argument("--n-chunks", type=int, default=1)
    a = p.parse_args(argv)
    from PIL import Image

    from ..gtlayout.vggt_tokens import LAYERS, load_vggt
    from ..runexp import RunExpError, wait_for_run_exp_meta
    from . import geometry as gg

    try:
        exp_dir, meta = wait_for_run_exp_meta(PROJECT_ROOT, env=env)
    except RunExpError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    environ = os.environ if env is None else env
    job = environ.get("SLURM_ARRAY_JOB_ID") or environ.get("SLURM_JOB_ID")
    task = environ.get("SLURM_ARRAY_TASK_ID", "0")
    got = sha256_file(a.vggt_ckpt_dir / "model.safetensors")
    if got != a.vggt_sha256:
        raise SystemExit(f"VGGT checkpoint sha {got} != pinned {a.vggt_sha256}")
    views = _views(a.data_root)
    model = load_vggt(a.reconviagen_root, a.vggt_ckpt_dir)
    names = [f"yaw_{y:03d}" for y in gg.YAWS]
    t0 = time.time()

    def rgba_of(uid, vn):
        png, sha = views[uid]["views"][vn]
        if sha256_file(png) != sha:
            raise RuntimeError(f"{uid} {vn}: image changed since the data build")
        return np.asarray(Image.open(png).convert("RGBA"))

    if a.stage == "pca":
        train = sorted((u for u, v in views.items() if v["split"] == "train"),
                       key=lambda u: hashlib.sha256(("opera-gpam-vggt-pca-v1:" + u).encode()).hexdigest())[:N_FIT_OBJ]
        rng = np.random.default_rng(0)
        D = 8192
        s1, s2, n = np.zeros(D), np.zeros((D, D)), 0
        for uid in train:
            for vn in names:
                rgba = rgba_of(uid, vn)
                tok = tokens_for_image(model, rgba).reshape(-1, D)
                # all 1,369 patches of the ReconViaGen crop are eligible (the crop is the padded object box);
                # a fixed seeded subsample per view keeps the covariance pass bounded
                idx = rng.choice(len(tok), size=min(PATCHES_PER_VIEW, len(tok)), replace=False)
                x = tok[idx].astype(np.float64)
                s1 += x.sum(0)
                s2 += x.T @ x
                n += len(x)
        mean = s1 / n
        cov = s2 / n - np.outer(mean, mean)
        w, v = np.linalg.eigh(cov)
        order = np.argsort(w)[::-1][:PCA_DIM]
        out = exp_dir / "outputs" / f"vggt_obj_pca_job{job}_task{task}"
        out.mkdir(parents=True, exist_ok=False)
        np.savez(out / "pca.npz", mean=mean.astype(np.float32), W=v[:, order].astype(np.float32),
                 eigvals=w[order].astype(np.float64))
        rec = {"stage": "pca", "layers": list(LAYERS), "dim_in": D, "dim_out": PCA_DIM, "n_fit_objects": len(train),
               "fit_uids_sha256": hashlib.sha256("\n".join(train).encode()).hexdigest(), "n_samples": n,
               "explained_variance_fraction": float(w[order].sum() / w.sum()), "model_sha256": got,
               "pca_sha256": sha256_file(out / "pca.npz"), "seconds": time.time() - t0, "run_exp_id": meta.get("id"),
               "opera_flow_commit": meta["git"]["commit"], "split_rule": "TRAIN objects only"}
        (out / "summary.json").write_text(json.dumps(rec, indent=1))
        print(json.dumps({k: rec[k] for k in ("n_samples", "explained_variance_fraction", "seconds")}), flush=True)
        return 0

    if a.pca is None:
        raise SystemExit("extract needs --pca")
    pca = load_pca(a.pca)
    uids = sorted(views)
    size = -(-len(uids) // a.n_chunks)
    uids = uids[(a.chunk - 1) * size: a.chunk * size]
    out = exp_dir / "outputs" / f"vggt_obj_feat_chunk{a.chunk}of{a.n_chunks}_job{job}_task{task}"
    out.mkdir(parents=True, exist_ok=False)
    c2 = {}
    if a.c2_token_root:
        from ..gtlayout.vggt_tokens import index_tokens

        c2 = index_tokens(a.c2_token_root)
    rec = {"stage": "extract", "pca": {"path": str(a.pca), "sha256": pca["sha256"]}, "model_sha256": got,
           "layers": list(LAYERS), "views": names, "run_exp_id": meta.get("id"),
           "opera_flow_commit": meta["git"]["commit"], "integrity": {"c2_token_checks": [], "box_checks": 0},
           "objects": {}}
    from ..gtlayout.vggt_tokens import load_view_tokens
    from .train import collect_objects

    data_dirs = {u: Path(o["dir"]) for u, o in collect_objects(a.data_root).items()}
    for uid in uids:
        try:
            d = out / "data" / uid
            d.mkdir(parents=True)
            boxes = None
            feats = []
            for k, vn in enumerate(names):
                rgba = rgba_of(uid, vn)
                tok = tokens_for_image(model, rgba)
                if uid in c2 and len(rec["integrity"]["c2_token_checks"]) < 12:
                    try:
                        ref = load_view_tokens(c2[uid], vn, expect_input_sha=views[uid]["views"][vn][1])
                        ref = ref[0].float().numpy().transpose(1, 0, 2).reshape(GRID_TOK, GRID_TOK, -1)
                        rel = float(np.abs(tok - ref).max() / (np.abs(ref).max() + 1e-6))
                        rec["integrity"]["c2_token_checks"].append({"uid": uid, "view": vn, "max_rel_diff": rel})
                    except KeyError:
                        pass
                f = (tok.reshape(-1, tok.shape[-1]) - pca["mean"]) @ pca["W"]
                from ..practical_target import crop_box

                box = crop_box(rgba[:, :, 3])
                if boxes is None:
                    boxes = np.load(data_dirs[uid] / "boxes.npy")
                if tuple(int(x) for x in boxes[k]) != tuple(box):        # same crop as the DAV2 labels
                    raise RuntimeError(f"{vn}: crop box {box} != data boxes.npy {tuple(boxes[k])}")
                rec["integrity"]["box_checks"] += 1
                feats.append(to_crop_grid(f.reshape(GRID_TOK, GRID_TOK, -1), crop_affine_for(rgba), box,
                                          (rgba.shape[1], rgba.shape[0])))
            arr = np.stack(feats).astype(np.float16)
            if not np.isfinite(arr).all():
                raise RuntimeError("non-finite features")
            np.save(d / "feat.npy", arr)
            rec["objects"][uid] = {"status": "ok", "dir": str(d), "feat_sha256": sha256_file(d / "feat.npy"),
                                   "split": views[uid]["split"]}
        except Exception as e:  # noqa: BLE001
            rec["objects"][uid] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        (out / "summary.json").write_text(json.dumps(rec, indent=1, default=float))
    bad = [u for u, o in rec["objects"].items() if o["status"] != "ok"]
    rec["summary"] = {"requested": len(uids), "ok": len(uids) - len(bad), "failed": bad, "seconds": time.time() - t0}
    (out / "summary.json").write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec["summary"]), flush=True)
    return 0 if not bad else 3


if __name__ == "__main__":
    sys.exit(main())
