"""Frozen object-adapted VGGT aggregator tokens, ONE image at a time (C2-1K arm "vggt"; owner decision 2026-10-13).

Model: Stable-X/vggt-object-v0-1 (the checkpoint ReconViaGen's train_ss.py loads), revision and model.safetensors
sha256 pinned by the caller; code: the VGGT package vendored in the ReconViaGen clone (wheels/vggt, commit pinned by
the caller). Preprocessing, identical to ReconViaGen train_ss.py (commit f6720923): RGB in [0, 1] and alpha resized to
518 (bilinear / nearest), then ``prepare_batch_images`` (foreground crop on black, square pad, padding factor 1.1,
resize to 518); the aggregator normalises with its own ResNet mean / std. Tokens: the aggregator outputs of layers (4,
11, 17, 23) (the layers ReconViaGen's ModulatedMultiViewCond reads), patch tokens only (patch_start_idx 5 dropped:
camera + 4 registers), 37 x 37 = 1,369 tokens of width 2,048 (frame + global attention outputs concatenated) per
layer, stored float16 as [views, 4, 1369, 2048] per object. SINGLE-IMAGE: every view is run as B = 1, S = 1 (never
several views of an object in one call), at training and inference alike.

Departure from ReconViaGen (declared): ReconViaGen concatenates each VGGT layer with DINOv2 patch tokens and builds the
SS condition with 4 cross-attention blocks over learned queries (multi-view, N = 1..4 views); here the native TRELLIS.2
DINOv3 condition is kept unchanged and the four VGGT layers (concatenated along channels, 8,192 per token, 2-D patch
positions) feed the C2 pooler + gated teacher branches + LoRA, single image only.

  python -m opera_flow.gtlayout.vggt_tokens --data-root <gpam data roots> --manifest train1000_v1.json \
      --heldout pilot_v1.json --reconviagen-root <clone> --vggt-ckpt-dir <hf snapshot> --vggt-sha256 <sha> \
      --chunk I --n-chunks N --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

LAYERS = (4, 11, 17, 23)
PATCH_START = 5
RES = 518
PAD = 1.1
GRID = 37
D_LAYER = 2048
D_TOKEN = D_LAYER * len(LAYERS)
TRAIN_VIEWS = ("yaw_000", "yaw_090", "yaw_180", "yaw_270")
INFER_VIEW = "yaw_000"


def prepare_batch_images(imgs: torch.Tensor, masks: torch.Tensor, resolution: int = RES, no_background: bool = True,
                         padding_factor: float = PAD) -> torch.Tensor:
    """Verbatim port of ReconViaGen dataset.prepare_batch_images (commit f6720923, MIT licence, (c) 2025 estheryang11):
    vectorised foreground crop + square pad + resize; imgs (B, 3, H, W) and masks (B, 1, H, W) in [0, 1]."""
    B, C, H, W = imgs.shape
    assert C == 3 and masks.shape == (B, 1, H, W)
    if no_background:
        imgs = imgs * masks
    inf = torch.tensor(1e5, device=imgs.device, dtype=torch.long)
    mask_bool = (masks[:, 0] > 0.5)
    ys = torch.arange(H, device=imgs.device).view(1, H, 1).expand(B, H, W)
    xs = torch.arange(W, device=imgs.device).view(1, 1, W).expand(B, H, W)
    y0 = torch.where(mask_bool, ys, inf).flatten(1).min(1)[0].clamp(max=H - 1).float()
    x0 = torch.where(mask_bool, xs, inf).flatten(1).min(1)[0].clamp(max=W - 1).float()
    y1 = torch.where(mask_bool, ys, torch.zeros_like(ys) - inf).flatten(1).max(1)[0].clamp(min=0).float()
    x1 = torch.where(mask_bool, xs, torch.zeros_like(xs) - inf).flatten(1).max(1)[0].clamp(min=0).float()
    no_fg = (mask_bool.sum(dim=[1, 2]) == 0)
    y0 = torch.where(no_fg, torch.zeros_like(y0), y0)
    x0 = torch.where(no_fg, torch.zeros_like(x0), x0)
    y1 = torch.where(no_fg, torch.full_like(y1, H - 1), y1)
    x1 = torch.where(no_fg, torch.full_like(x1, W - 1), x1)
    cy = (y0 + y1) * 0.5
    cx = (x0 + x1) * 0.5
    side = torch.max(y1 - y0, x1 - x0) * padding_factor
    y0n = (cy - side / 2).clamp(0, H - 1)
    y1n = (cy + side / 2).clamp(0, H - 1)
    x0n = (cx - side / 2).clamp(0, W - 1)
    x1n = (cx + side / 2).clamp(0, W - 1)
    scale_y = (y1n - y0n) / (H - 1)
    scale_x = (x1n - x0n) / (W - 1)
    trans_y = (y0n + y1n - (H - 1)) / (H - 1)
    trans_x = (x0n + x1n - (W - 1)) / (W - 1)
    A = torch.zeros(B, 2, 3, device=imgs.device, dtype=imgs.dtype)
    A[:, 0, 0] = scale_x
    A[:, 1, 1] = scale_y
    A[:, 0, 2] = trans_x
    A[:, 1, 2] = trans_y
    grid = F.affine_grid(A, [B, C, resolution, resolution], align_corners=False)
    return F.grid_sample(imgs, grid, mode="bilinear", align_corners=False, padding_mode="zeros")


def prepare_view(rgba: np.ndarray) -> torch.Tensor:
    """RGBA uint8 (H, W, 4) -> (1, 3, 518, 518) float in [0, 1], as ReconViaGen train_ss.get_input."""
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"expected RGBA (H, W, 4), got {rgba.shape}")
    t = torch.from_numpy(np.ascontiguousarray(rgba)).float().permute(2, 0, 1)[None] / 255.0
    img = F.interpolate(t[:, :3], RES, mode="bilinear", align_corners=False)
    alpha = F.interpolate(t[:, 3:4], RES, mode="nearest")
    return prepare_batch_images(img, (alpha > 0.5).float(), RES, True, PAD)


def load_vggt(reconviagen_root: Path, ckpt_dir: Path, device: str = "cuda"):
    sys.path.insert(0, str(Path(reconviagen_root) / "wheels" / "vggt"))   # the vendored package imports "vggt.*"
    from vggt.models.vggt import VGGT

    model = VGGT.from_pretrained(str(ckpt_dir)).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def extract_tokens(model, img: torch.Tensor) -> np.ndarray:
    """ONE image -> float16 [4, 1369, 2048]; asserts B = 1, S = 1 and finite outputs."""
    x = img[None].to(next(model.parameters()).device)
    if tuple(x.shape) != (1, 1, 3, RES, RES):
        raise ValueError(f"single-image guard: expected (1, 1, 3, {RES}, {RES}), got {tuple(x.shape)}")
    dtype = torch.bfloat16 if x.is_cuda else torch.float32
    with torch.autocast(device_type=x.device.type, dtype=dtype, enabled=x.is_cuda):
        toks, patch_start = model.aggregator(x)
    if patch_start != PATCH_START:
        raise RuntimeError(f"patch_start_idx {patch_start} != {PATCH_START}")
    out = []
    for li in LAYERS:
        t = toks[li]
        if t.shape[0] != 1 or t.shape[1] != 1:
            raise RuntimeError(f"layer {li}: batch / frame dims {tuple(t.shape[:2])} != (1, 1)")
        t = t[0, 0, PATCH_START:].float()
        if tuple(t.shape) != (GRID * GRID, D_LAYER) or not torch.isfinite(t).all():
            raise RuntimeError(f"layer {li}: shape {tuple(t.shape)} or non-finite")
        out.append(t.half().cpu().numpy())
    return np.stack(out)


def vggt_token_set(tokens: torch.Tensor):
    """[B, 4, 1369, 2048] -> TokenSet of 1,369 tokens (layers concatenated along channels, 8,192) at the 37 x 37 patch
    centres in [-0.5, 0.5]^2 (x right, y down), all valid."""
    from .tokens import TokenSet

    B, L, N, D = tokens.shape
    if (L, N, D) != (len(LAYERS), GRID * GRID, D_LAYER):
        raise ValueError(f"VGGT tokens {tuple(tokens.shape)}")
    feats = tokens.float().permute(0, 2, 1, 3).reshape(B, N, L * D)
    v, u = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
    xy = torch.stack([(u.reshape(-1) + 0.5) / GRID - 0.5, (v.reshape(-1) + 0.5) / GRID - 0.5], -1)
    pos = torch.cat([xy, torch.zeros(N, 1)], -1).to(tokens.device)[None].expand(B, N, 3).contiguous()
    return TokenSet(feats, pos, torch.ones(B, N, dtype=torch.bool, device=tokens.device), "vggt")


def index_tokens(roots: list[Path], uids: set[str] | None = None) -> dict[str, Path]:
    """uid -> object dir holding vggt_tokens.npy + vggt_meta.json; duplicates across roots refused."""
    out: dict[str, Path] = {}
    for root in roots:
        for d in sorted(Path(root).glob("vggt_tokens_*/data/*")):
            if not (d / "vggt_tokens.npy").is_file() or not (d / "vggt_meta.json").is_file():
                continue
            if uids is not None and d.name not in uids:
                continue
            if d.name in out:
                raise RuntimeError(f"VGGT tokens of {d.name} in two places: {out[d.name]} and {d}")
            out[d.name] = d
    return out


def load_view_tokens(obj_dir: Path, view: str, expect_input_sha: str | None = None) -> torch.Tensor:
    """[1, 4, 1369, 2048] float16 of one view (memory-mapped read); the recorded input sha must match when given."""
    meta = json.loads((obj_dir / "vggt_meta.json").read_text())
    if view not in meta["views"]:
        raise KeyError(f"{obj_dir.name}: view {view} not extracted ({meta['views']})")
    i = meta["views"].index(view)
    if expect_input_sha is not None and meta["input_sha256"][i] != expect_input_sha:
        raise RuntimeError(f"{obj_dir.name} {view}: VGGT tokens were extracted from a different image")
    arr = np.load(obj_dir / "vggt_tokens.npy", mmap_mode="r")
    return torch.from_numpy(np.array(arr[i], dtype=np.float16))[None]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", action="append", default=[], type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--split", default="train_full")
    ap.add_argument("--heldout", type=Path, help="pilot_v1.json: val_design objects get the yaw-0 view")
    ap.add_argument("--render-dir", type=Path,
                    help="known-camera render set (e.g. GSO-30 ICLR-front): instead of the GPAM data, extract the "
                         "single input image of every authorised object exactly as generation reads it (same path, "
                         "same recorded sha), stored under the inference view name")
    ap.add_argument("--reconviagen-root", required=True, type=Path)
    ap.add_argument("--vggt-ckpt-dir", required=True, type=Path)
    ap.add_argument("--vggt-sha256", required=True)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--n-chunks", type=int, default=1)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    from ..gpam.teacher_data import gpam_views
    from ..provenance import sha256_file

    t0 = time.time()
    st = a.vggt_ckpt_dir / "model.safetensors"
    got = sha256_file(st)
    if got != a.vggt_sha256:
        raise SystemExit(f"VGGT checkpoint sha {got} != pinned {a.vggt_sha256}")
    if a.render_dir is not None:
        if a.manifest or a.heldout or a.data_root:
            raise SystemExit("--render-dir excludes --manifest / --heldout / --data-root")
        from ..generate import cohort_inputs, load_render_summary

        ns = argparse.Namespace(arm="b0", input_protocol="known_camera", render_dir=a.render_dir)
        inputs = cohort_inputs(ns, [], load_render_summary(a.render_dir))
        bad = {o: it for o, it in inputs.items() if isinstance(it, str)}
        if bad:
            raise SystemExit(f"{len(bad)} render-set inputs unavailable: {dict(list(bad.items())[:3])}")
        views = {o: {"views": {INFER_VIEW: (Path(it[0]), it[1])}} for o, it in inputs.items()}
        jobs = sorted((u, (INFER_VIEW,)) for u in views)
    else:
        if not (a.manifest and a.heldout and a.data_root):
            raise SystemExit("--manifest, --heldout and --data-root are required without --render-dir")
        man = json.loads(a.manifest.read_text())
        held = json.loads(a.heldout.read_text())
        jobs = sorted([(u, TRAIN_VIEWS) for u in man[a.split]] + [(u, (INFER_VIEW,)) for u in held["val_design"]])
        views = gpam_views(a.data_root)
    size = -(-len(jobs) // a.n_chunks)
    jobs = jobs[(a.chunk - 1) * size: a.chunk * size]
    missing = [u for u, _ in jobs if u not in views]
    if missing:
        raise SystemExit(f"{len(missing)} objects without input views, e.g. {missing[:3]}")
    model = load_vggt(a.reconviagen_root, a.vggt_ckpt_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    rec = {"model": {"repo": "Stable-X/vggt-object-v0-1", "ckpt_dir": str(a.vggt_ckpt_dir), "safetensors_sha256": got},
           "code": {"reconviagen_root": str(a.reconviagen_root)},
           "preprocess": {"resize": RES, "crop": "ReconViaGen prepare_batch_images", "padding_factor": PAD,
                          "background": "black (no_background=True)",
                          "normalisation": "VGGT aggregator ResNet mean/std"},
           "tokens": {"layers": list(LAYERS), "patch_start_idx": PATCH_START, "grid": GRID, "width": D_LAYER,
                      "dtype": "float16", "single_image": "B=1, S=1 per view"},
           "chunk": a.chunk, "n_chunks": a.n_chunks, "objects": {},
           "source": {"render_dir": str(a.render_dir)} if a.render_dir else {"split": a.split}}
    from PIL import Image

    for uid, vnames in jobs:
        d = a.out / "data" / uid
        d.mkdir(parents=True, exist_ok=True)
        toks, shas = [], []
        for vn in vnames:
            png, sha = views[uid]["views"][vn]
            if sha256_file(png) != sha:
                raise SystemExit(f"{uid} {vn}: image changed since the data build")
            toks.append(extract_tokens(model, prepare_view(np.asarray(Image.open(png).convert("RGBA")))))
            shas.append(sha)
        arr = np.stack(toks)
        np.save(d / "vggt_tokens.npy", arr)
        meta = {"uid": uid, "views": list(vnames), "input_sha256": shas, "shape": list(arr.shape),
                "tokens_sha256": hashlib.sha256((d / "vggt_tokens.npy").read_bytes()).hexdigest(),
                "model_sha256": got, "layers": list(LAYERS)}
        (d / "vggt_meta.json").write_text(json.dumps(meta, indent=1))
        rec["objects"][uid] = {"views": list(vnames), "tokens_sha256": meta["tokens_sha256"]}
    rec["seconds"] = time.time() - t0
    rec["n_views"] = sum(len(v) for _, v in jobs)
    (a.out / "summary.json").write_text(json.dumps(rec, indent=1))
    print(f"[vggt-tokens] chunk {a.chunk}/{a.n_chunks}: {len(jobs)} objects, {rec['n_views']} views, "
          f"{rec['seconds']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
