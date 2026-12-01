"""Inference side of the RGB head (frozen head; single input image; no GT).

Order of operations (fail closed, nothing read or built before the checks pass):
  1. check_learned_args(args)   — GT / evaluation-only fields are refused before any read; --material_head is required
  2. load_inference_head(ckpt)  — strict state_dict load of trunk + RGB head; refuses a Q in the inference state and a checkpoint
                                  that is not an input-RGB head of the current format
  3. RGBEnergy(head, photo, pos, surf_in) — E = L_align only: the head's predicted RGB grid vs the input photo pooled to the same grid

The energy is evaluated on the SAME input-view surface sampler as the head's training (pfs.render.SurfaceSampler on the decoded
support), restricted to the surface pixels inside the photo silhouette (targets.use_mask: rendered mask AND photo alpha > 0.9,
eroded by 1) so that a mis-fitted camera does not put surface pixels on a transparent background. Training uses all surface pixels of
the GT camera (alpha is not stored there; they lie inside the silhouette).
"""
from __future__ import annotations

import hashlib

import torch

from pfs.material_head import MaterialReadout, TARGET_NAME, reject_gt_fields, rgb_grid_target
from pfs.targets import use_mask

CKPT_VERSION = 5


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_learned_args(args_dict: dict) -> None:
    """Entry-time boundary (run.py calls it right after argument parsing, before any model or data work)."""
    reject_gt_fields(args_dict)
    if not args_dict.get("material_head"):
        raise SystemExit("--eta > 0 needs --material_head (the trained RGB head checkpoint)")


def load_inference_head(ckpt_path: str, device="cuda", allow_feature: bool = False):
    """The RGB head (MaterialReadout); with allow_feature also a stage-1 decoded-material DINOv3 feature head (dispatched on the
    checkpoint's target; meta['kind'] = 'material_feature'). RGB-only callers (the combined sampler's RGB head) keep the default."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    from pfs import material_feature_head as MF
    if ck.get("target") == MF.TARGET_NAME:
        if not allow_feature:
            raise SystemExit(f"{ckpt_path}: a decoded-material feature head where an RGB head is required")
        return MF.load_material_feature_head(ckpt_path, ck, sha256_file(ckpt_path), device)
    if ck.get("target") != TARGET_NAME:
        raise SystemExit(f"{ckpt_path}: not an input-RGB head checkpoint (target={ck.get('target')!r})")
    if ck.get("version", 0) < CKPT_VERSION:
        raise SystemExit(f"{ckpt_path}: checkpoint version {ck.get('version')} < {CKPT_VERSION}")
    if any(k.startswith("qhead.") for k in ck["state_dict"]):
        raise SystemExit("checkpoint carries the auxiliary branch in its inference state_dict: refused")
    m = MaterialReadout(d=ck["d_shared"], aux=False)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    return m, {**{k: ck.get(k) for k in ("identity", "mult", "lambda", "step", "version", "d_shared", "target")},
               "ckpt": ckpt_path, "ckpt_sha256": sha256_file(ckpt_path), "kind": "rgb"}


def photo_of(ictx) -> dict:
    """The input photo the energy compares with: InputContext.rgb (res, res, 3), .alpha (res, res), .res."""
    return {"rgb": ictx.rgb, "alpha": ictx.alpha, "res": ictx.res}


class RGBEnergy:
    """E = coverage-weighted L1 between the head's predicted RGB grid and the input photo pooled to the same grid; nothing else."""

    def __init__(self, head: MaterialReadout, photo: dict, pos_vox: torch.Tensor, surf_in):
        self.head, self.surf, self.pos = head, surf_in, pos_vox.float()
        dev = photo["rgb"].device
        sel = use_mask(photo["alpha"], surf_in.mask).reshape(-1)[surf_in.pix]
        if int(sel.sum()) == 0:
            raise RuntimeError("no surface pixel inside the photo silhouette: empty RGB target")
        pix = surf_in.pix[sel]
        self.target = rgb_grid_target(photo["rgb"].reshape(-1, 3)[pix], pix, photo["res"])
        self.t = torch.zeros(1, device=dev)
        self.n = int(sel.sum())                          # surface pixels in the target (the sampler logs n_px per energy)

    def set_time(self, t: float) -> None:
        self.t = torch.full((1,), float(t), device=self.target.device)

    def __call__(self, attrs: torch.Tensor):
        loss = self.head.align_loss(attrs.float(), self.pos, self.t, self.surf, self.target)
        return loss, {"material_align": loss.detach()}
