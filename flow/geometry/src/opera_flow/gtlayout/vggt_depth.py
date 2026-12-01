"""VGGT-object single-image depth + confidence on the TRELLIS.2 crop grid (CA-1 step A, decision log 2026-10-14).

The pinned VGGT-object checkpoint (Stable-X/vggt-object-v0-1 @ aac569c2) contains depth_head weights, but ReconViaGen
deletes depth_head / point_head in its own training, so the head is NOT assumed validated: this module only extracts
it (B = 1, S = 1: the "world" frame is the input camera), maps it to the 64 x 64 TRELLIS crop grid and records it; the
DEV check against GT decides whether it may be used. No GT is read here.

  python -m opera_flow.gtlayout.vggt_depth --render-dir RD [--render-dir RD2] --ids-json split_v1.json \
      --box-root MOGE_EXTRACT_ROOT [...] --reconviagen-root R --vggt-ckpt-dir C --vggt-sha256 S

Mapping (exact inverse of prepare_view = resize 1024 -> 518, then ReconViaGen's affine crop): a crop-grid cell centre
(x, y) in full-image pixels -> resized pixel x * 518 / W -> normalised input coordinate (2 x_r + 1) / 518 - 1 -> output
coordinate (ix - trans) / scale, sampled bilinearly (align_corners=False) from the 518 x 518 depth / confidence maps.
Cells whose centre falls outside the crop, or whose alpha fraction < 0.5, are invalid.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from ..provenance import sha256_file
from ..upstream import PROJECT_ROOT

G = 64


def crop_affine(alpha518: "np.ndarray", res: int = 518, pad: float = 1.1) -> dict:
    """The (scale, trans) of ReconViaGen prepare_batch_images for one mask, in normalised coordinates."""
    ys, xs = np.nonzero(alpha518 > 0.5)
    H = W = res
    if len(ys) == 0:
        y0, x0, y1, x1 = 0.0, 0.0, H - 1.0, W - 1.0
    else:
        y0, x0, y1, x1 = float(ys.min()), float(xs.min()), float(ys.max()), float(xs.max())
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    side = max(y1 - y0, x1 - x0) * pad
    y0n, y1n = np.clip(cy - side / 2, 0, H - 1), np.clip(cy + side / 2, 0, H - 1)
    x0n, x1n = np.clip(cx - side / 2, 0, W - 1), np.clip(cx + side / 2, 0, W - 1)
    return {"scale_x": (x1n - x0n) / (W - 1), "scale_y": (y1n - y0n) / (H - 1),
            "trans_x": (x0n + x1n - (W - 1)) / (W - 1), "trans_y": (y0n + y1n - (H - 1)) / (H - 1)}


def to_crop_grid(depth518, conf518, aff: dict, box, img_wh: tuple[int, int], alpha_full) -> dict:
    """Sample the VGGT output maps at the centres of the G x G cells of the TRELLIS crop box."""
    import torch
    import torch.nn.functional as F

    W, H = img_wh
    x0, y0, x1, y1 = box
    w = (x1 - x0) / G
    u = np.arange(G)
    cx = x0 + (u + 0.5) * w
    cy = y0 + (u + 0.5) * ((y1 - y0) / G)
    gx, gy = np.meshgrid(cx, cy)                                  # [v, u] full-image pixel centres
    ixn = (2 * (gx * 518.0 / W) + 1) / 518.0 - 1                  # normalised coordinate of the resized input
    iyn = (2 * (gy * 518.0 / H) + 1) / 518.0 - 1
    ox = (ixn - aff["trans_x"]) / aff["scale_x"]
    oy = (iyn - aff["trans_y"]) / aff["scale_y"]
    inside = (np.abs(ox) <= 1) & (np.abs(oy) <= 1)
    grid = torch.from_numpy(np.stack([ox, oy], -1)[None]).float()
    maps = torch.from_numpy(np.stack([depth518, conf518])[None]).float()
    s = F.grid_sample(maps, grid, mode="bilinear", align_corners=False)[0].numpy()
    # alpha fraction per cell from the full-resolution alpha
    a = np.zeros((G, G))
    for v in range(G):
        for k in range(G):
            ya, yb = int(round(y0 + v * (y1 - y0) / G)), int(round(y0 + (v + 1) * (y1 - y0) / G))
            xa, xb = int(round(x0 + k * w)), int(round(x0 + (k + 1) * w))
            a[v, k] = (alpha_full[ya:yb, xa:xb] > 127).mean() if yb > ya and xb > xa else 0.0
    valid = inside & (a >= 0.5) & np.isfinite(s[0]) & (s[0] > 0)
    return {"z64": np.where(valid, s[0], np.nan).astype(np.float32), "conf64": np.where(valid, s[1], np.nan)
            .astype(np.float32), "valid64": valid, "alpha64": a.astype(np.float32)}


def main(argv=None, env=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--render-dir", type=Path, action="append", required=True)
    p.add_argument("--ids-json", type=Path, required=True, help="split file with 'dev' and 'holdout' id lists")
    p.add_argument("--box-root", type=Path, action="append", required=True,
                   help="MoGe-2 extraction roots: only their recorded TRELLIS crop boxes and input shas are read")
    p.add_argument("--reconviagen-root", type=Path, required=True)
    p.add_argument("--vggt-ckpt-dir", type=Path, required=True)
    p.add_argument("--vggt-sha256", required=True)
    a = p.parse_args(argv)
    import torch
    from PIL import Image

    from ..generate import cohort_inputs, load_render_summary
    from ..gpam.collect_interventions import find_moge
    from ..runexp import RunExpError, wait_for_run_exp_meta
    from .vggt_tokens import load_vggt, prepare_view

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
    split = json.loads(a.ids_json.read_text())
    ids = sorted(split["dev"] + split["holdout"])
    boxes = find_moge(a.box_root)
    inputs = {}
    for rd in a.render_dir:
        summ = load_render_summary(rd)
        ns = argparse.Namespace(arm="b0", input_protocol="known_camera", render_dir=rd)
        mine = [o for o in ids if o in summ["objects"]]
        inputs.update(cohort_inputs(ns, mine, summ))
    out = exp_dir / "outputs" / f"vggt_depth_job{job}_task{task}"
    out.mkdir(parents=True, exist_ok=False)
    model = load_vggt(a.reconviagen_root, a.vggt_ckpt_dir)
    rec = {"model": {"repo": "Stable-X/vggt-object-v0-1", "safetensors_sha256": got, "head": "depth_head (depth, "
                     "depth_conf), B = 1, S = 1", "validated": "NO (ReconViaGen deletes depth_head in training); "
                     "decided by the CA-1 DEV check"}, "ids_json": str(a.ids_json),
           "ids_sha256": sha256_file(a.ids_json), "run_exp_id": meta.get("id"),
           "opera_flow_commit": meta["git"]["commit"], "gt_use": "none", "objects": {}}
    t0 = time.time()
    for oid in ids:
        try:
            item = inputs.get(oid)
            if item is None or isinstance(item, str):
                raise RuntimeError(f"input unavailable: {item}")
            png, sha = item
            if sha256_file(png) != sha:
                raise RuntimeError("input image changed")
            br = boxes.get(oid)
            if br is None:
                raise RuntimeError("no recorded crop box")
            (view,) = br["views"]
            if br["source_sha256"][view] != sha:
                raise RuntimeError("crop box recorded for a different input image")
            box = tuple(br["boxes"][view])
            rgba = np.asarray(Image.open(png).convert("RGBA"))
            x = prepare_view(rgba)[None].cuda()                       # (1, 1, 3, 518, 518)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)
            depth = pred["depth"][0, 0, :, :, 0].float().cpu().numpy()
            conf = pred["depth_conf"][0, 0].float().cpu().numpy()
            import torch.nn.functional as F

            t = torch.from_numpy(np.ascontiguousarray(rgba)).float().permute(2, 0, 1)[None] / 255.0
            alpha518 = (F.interpolate(t[:, 3:4], 518, mode="nearest")[0, 0].numpy() > 0.5).astype(np.float32)
            aff = crop_affine(alpha518)
            g = to_crop_grid(depth, conf, aff, box, (rgba.shape[1], rgba.shape[0]), rgba[:, :, 3])
            d = out / "data" / oid
            d.mkdir(parents=True)
            np.save(d / "depth518.npy", depth.astype(np.float32))
            np.save(d / "conf518.npy", conf.astype(np.float32))
            for k, v in g.items():
                np.save(d / f"{k}.npy", v)
            rec["objects"][oid] = {"status": "ok", "box": list(box), "affine": aff, "input_sha256": sha,
                                   "n_valid64": int(g["valid64"].sum()),
                                   "sha256": {f: sha256_file(d / f) for f in sorted(os.listdir(d))}}
        except Exception as e:  # noqa: BLE001 - recorded per object
            rec["objects"][oid] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        (out / "summary.json").write_text(json.dumps(rec, indent=1, default=float))
    rec["seconds"] = time.time() - t0
    rec["summary"] = {"requested": len(ids), "ok": sum(v["status"] == "ok" for v in rec["objects"].values())}
    (out / "summary.json").write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec["summary"]), flush=True)
    return 0 if rec["summary"]["ok"] == len(ids) else 3


if __name__ == "__main__":
    sys.exit(main())
