"""Learned RGB material head ("rgb_head") for the TRELLIS.2 texture-SLat guidance.

Declared method, in one line: an ENDPOINT readout on the DECODED material state a = D_tex(x0_hat) of the frozen texture decoder,
time-conditioned, with a shared voxel-level representation Z. Inference energy E = L_align = coverage-weighted L1 between the
head's predicted RGB grid and the input photo pooled to the same grid, and NOTHING else. Training only: an auxiliary branch Q reads
the same Z at the surface points of GT novel views and predicts their rendered RGB (the oracle loss L_aux). Both losses train the
shared trunk theta, which stays on the inference gradient path (E -> Z -> a -> D_tex -> x0_hat). Frozen: texture DiT, decoders,
DINOv3. Q is never part of the inference state.

Shapes (per item):  a in [0,1]^{N x 6} (base_color 0:3, metallic 3, roughness 4, alpha 5), p in [-0.5,0.5]^{N x 3} voxel
centres (fixed), t in [0, 1] the flow time of the state (sinusoidal embedding).
  Z = f_theta([a, p], t) in R^{N x D};  S_in Z in R^{P x D} at the P visible surface points of the INPUT camera (the guidance's own
  trilinear SurfaceSampler); scatter to the res x res crop frame, avg-pool to 64 x 64 (+ coverage) -> A_phi -> RGB_hat in R^{3 x 64 x 64}.
  Target T = rgb_grid_target: per 64 x 64 cell the mean display RGB of the input photo over the surface pixels of the cell, plus the
  fraction of the cell's pixels that are surface pixels (coverage).
  L_align = rgb_l1(RGB_hat, T): coverage-weighted L1 over covered cells, absolute colour (no standardisation: a per-channel
  standardised loss is invariant to scale and offset of the prediction and cannot correct the absolute colour).
  L_aux = mean_k L1(Q_psi([S_k Z, d_k]), R_k) over K GT novel views k (training only).
  L = L_align + lambda L_aux, lambda = mult x lambda_bal (gradient-norm balance on theta at the shared init; mult 0 = control:
  Q built and evaluated, no gradient, update = the pure L_align update).

Memory: SharedTrunk runs under activation checkpointing when gradients are enabled. A training step holds the graphs of batch x 2 trunk
calls on up to millions of decoded voxels each; checkpointing keeps only the trunk output and recomputes the MLP in backward (same loss,
same gradients: no dropout, deterministic Linear / GELU), at the cost of one extra trunk forward.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ATTR_CH = 6
POS_CH = 3
D_SHARED = 64
TEMB = 64
GRID = 64                       # RGB grid on the TRELLIS crop grid, 64 x 64
RGB_CH = 3
TARGET_NAME = "input_rgb_cell_l1"
# evaluation-only / GT inputs the inference path refuses when SET (inert argparse defaults are not "set")
GT_FIELDS = ("oracle_views", "gt_eval_dir", "gt_at_inference_bound", "novel", "gt_views", "gt_camera", "eval_dir",
             "align_path", "transforms_novel", "T_pred_to_gt")


def rgb_grid_target(rgb_pts: torch.Tensor, pix: torch.Tensor, res: int, grid: int = GRID) -> torch.Tensor:
    """(P, 3) photo RGB at the flat pixel indices `pix` of a res x res crop frame -> (4, grid, grid):
    channels 0:3 = mean RGB over the selected pixels of each cell (0 where none), channel 3 = their fraction of the cell."""
    img = torch.zeros(res * res, 4, device=rgb_pts.device, dtype=torch.float32)
    img[pix, :3] = rgb_pts.float()
    img[pix, 3] = 1.0
    img = img.reshape(1, res, res, 4).permute(0, 3, 1, 2)
    pooled = (F.adaptive_avg_pool2d(img, grid) if res != grid else img)[0]
    cov = pooled[3:4]
    return torch.cat([pooled[:3] / cov.clamp_min(1e-6) * (cov > 0), cov])


def rgb_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """pred (1, 3, G, G), target (4, G, G) from rgb_grid_target -> coverage-weighted mean absolute error over channels and cells."""
    t = target[None] if target.dim() == 3 else target
    w = t[:, 3:4]
    return ((pred.float() - t[:, :3]).abs() * w).sum() / (RGB_CH * w.sum()).clamp_min(1e-6)


def timestep_embedding(t: torch.Tensor, dim: int = TEMB) -> torch.Tensor:
    """Sinusoidal embedding of t in [0, 1] scaled by 1000 (the structure heads' convention)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (1000.0 * t.float()).reshape(-1, 1) * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], -1)


class SharedTrunk(nn.Module):
    """f_theta: per-voxel MLP on [attributes, position] + time embedding -> Z (N, D). The ONLY module both losses train."""

    def __init__(self, d: int = D_SHARED, hidden: int = 96, checkpointing: bool = True):
        super().__init__()
        self.inp = nn.Linear(ATTR_CH + POS_CH, hidden)
        self.temb = nn.Linear(TEMB, hidden)
        self.net = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.checkpointing = checkpointing

    def _forward(self, attrs: torch.Tensor, pos: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.inp(torch.cat([attrs.float(), pos.float()], -1)) + self.temb(timestep_embedding(t.reshape(1)))
        return self.net(h)

    def forward(self, attrs: torch.Tensor, pos: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.checkpointing and torch.is_grad_enabled():
            return checkpoint(self._forward, attrs, pos, t, use_reentrant=False)
        return self._forward(attrs, pos, t)


class RGBHead(nn.Module):
    """A_phi: input-view surface Z on the 64 x 64 grid (+ coverage channel) -> predicted RGB grid (3 channels)."""

    def __init__(self, d: int = D_SHARED, width: int = 128):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(d + 1, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, width, 3, padding=1),
                                  nn.GELU(), nn.Conv2d(width, RGB_CH, 1))

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        return self.conv(grid)


class AuxRGBHead(nn.Module):
    """Q_psi (training only): [Z at a surface point, view direction] -> display RGB in [0, 1] of a GT novel view."""

    def __init__(self, d: int = D_SHARED, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + POS_CH, hidden), nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, z_pts: torch.Tensor, view_dir: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(torch.cat([z_pts, view_dir.float()], -1)))


def scatter_to_grid(z_pts: torch.Tensor, surf, grid: int = GRID) -> torch.Tensor:
    """(P, D) values at the surface pixels of a res x res crop frame -> [1, D + 1, grid, grid] (channel D = coverage);
    the res/grid x res/grid pixels of a cell are averaged; pixels without surface contribute zeros."""
    if z_pts.shape[0] == 0:
        raise RuntimeError("empty surface: the input camera sees no voxel of the decoded support")
    res = surf.res
    img = torch.zeros(res * res, z_pts.shape[1] + 1, device=z_pts.device, dtype=z_pts.dtype)
    img[surf.pix, :-1] = z_pts
    img[surf.pix, -1] = 1.0
    img = img.reshape(1, res, res, -1).permute(0, 3, 1, 2)
    return F.adaptive_avg_pool2d(img, grid) if res != grid else img


class MaterialReadout(nn.Module):
    """Shared trunk + RGB head (+ auxiliary branch when aux=True; training only)."""

    def __init__(self, d: int = D_SHARED, aux: bool = False):
        super().__init__()
        self.trunk, self.feat = SharedTrunk(d), RGBHead(d)
        self.qhead = AuxRGBHead(d) if aux else None

    def predict_rgb(self, attrs, pos_vox, t, surf_in):
        z = self.trunk(attrs, pos_vox, t)
        grid = scatter_to_grid(surf_in.sample(z), surf_in)
        return self.feat(grid), grid[:, -1:]

    def align_loss(self, attrs, pos_vox, t, surf_in, target: torch.Tensor) -> torch.Tensor:
        rgb_hat, _ = self.predict_rgb(attrs, pos_vox, t, surf_in)
        return rgb_l1(rgb_hat, target)

    def multiview_align_loss(self, attrs, pos_vox, t, samplers, targets) -> torch.Tensor:
        """RGB-4V (docs/RGB4V_FEATURE_DESIGN_ROUND2.md): the SAME head, target and coverage-weighted L1 as align_loss, on several GT
        views of one decoded state; trunk evaluated once, equal weight 1 / len(samplers) per view."""
        if len(samplers) != len(targets) or not samplers:
            raise ValueError("multiview_align_loss needs one target per sampler")
        z = self.trunk(attrs, pos_vox, t)
        return torch.stack([rgb_l1(self.feat(scatter_to_grid(s.sample(z), s)), tg) for s, tg in zip(samplers, targets)]).mean()

    def aux_loss(self, attrs, pos_vox, t, novel_samplers, novel_rgb, view_dirs) -> torch.Tensor:
        assert self.qhead is not None, "auxiliary branch not built"
        z = self.trunk(attrs, pos_vox, t)
        return torch.stack([(self.qhead(s.sample(z), d) - r.float()).abs().mean()
                            for s, r, d in zip(novel_samplers, novel_rgb, view_dirs)]).mean()

    def inference_state_dict(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("qhead.")}


def shared_params(m: MaterialReadout) -> list:
    return list(m.trunk.parameters())


def head_only_params(m: MaterialReadout) -> list:
    return list(m.feat.parameters())


def lambda_balanced(m: MaterialReadout, batches) -> dict:
    """lambda_bal = mean ||grad_theta L_align|| / mean ||grad_theta L_aux|| on fixed calibration batches at the shared init
    (the structure campaign's rule), asserting the gradient contract on EVERY batch: both losses finite; L_aux reaches
    theta and Q but no RGB-head parameter; L_align reaches theta and phi. `batches` may be a generator: batches are
    consumed one at a time and released (streaming; no decoded item is retained)."""
    nf, nl, cos = [], [], []
    sh, fo = shared_params(m), head_only_params(m)
    for b in batches:
        la = m.align_loss(b["attrs"], b["pos"], b["t"], b["surf_in"], b["target"])
        lx = m.aux_loss(b["attrs"], b["pos"], b["t"], b["novel_samplers"], b["novel_rgb"], b["view_dirs"])
        if not (torch.isfinite(la) and torch.isfinite(lx)):
            raise RuntimeError("non-finite calibration loss")
        ga = torch.autograd.grad(la, sh + fo, retain_graph=True, allow_unused=True)
        gl = torch.autograd.grad(lx, sh + fo + list(m.qhead.parameters()), retain_graph=True, allow_unused=True)
        if any(g is not None and bool(g.abs().sum() > 0) for g in gl[len(sh): len(sh) + len(fo)]):
            raise RuntimeError("gradient contract violated: L_aux reaches an RGB-head parameter")
        if any(g is None or not bool(g.abs().sum() > 0) for g in gl[len(sh) + len(fo):]):
            raise RuntimeError("gradient contract violated: L_aux does not reach Q")
        va = torch.cat([g.flatten() for g in ga[: len(sh)] if g is not None])
        vl = torch.cat([torch.zeros_like(p).flatten() if g is None else g.flatten() for g, p in zip(gl[: len(sh)], sh)])
        if any(g is None or not bool(g.abs().sum() > 0) for g in ga):
            raise RuntimeError("gradient contract violated: L_align does not reach the trunk and the RGB head")
        if float(vl.norm()) <= 1e-12 or float(va.norm()) <= 1e-12:
            raise RuntimeError("gradient contract violated: a loss has no gradient on the shared trunk")
        nf.append(float(va.norm())), nl.append(float(vl.norm())), cos.append(float(F.cosine_similarity(va, vl, 0)))
    if not nf:
        raise RuntimeError("no calibration batches")
    raw = (sum(nf) / len(nf)) / (sum(nl) / len(nl))
    return {"lambda_balanced_raw": raw, "lambda_balanced": float(f"{raw:.2g}"), "grad_norm_align_mean": sum(nf) / len(nf),
            "grad_norm_aux_mean": sum(nl) / len(nl), "grad_cosine_mean": sum(cos) / len(cos), "n_batches": len(nf)}


def material_gradient_diagnostics(m: MaterialReadout, b: dict) -> dict:
    """Trained-state diagnostics (logged, not a claim): share of the energy gradient on the material channels vs the
    position-independent total, and the change of RGB_hat when the material attributes are permuted across voxels (geometry,
    camera, target fixed). A trunk that ignores material gives base_color share ~ 0 and permutation delta ~ 0."""
    attrs = b["attrs"].detach().clone().requires_grad_(True)
    loss = m.align_loss(attrs, b["pos"], b["t"], b["surf_in"], b["target"])
    g, = torch.autograd.grad(loss, attrs)
    with torch.no_grad():
        f0, _ = m.predict_rgb(b["attrs"], b["pos"], b["t"], b["surf_in"])
        perm = torch.randperm(b["attrs"].shape[0], generator=torch.Generator(device="cpu").manual_seed(0)).to(b["attrs"].device)
        f1, _ = m.predict_rgb(b["attrs"][perm], b["pos"], b["t"], b["surf_in"])
    tot = float(g.abs().sum()) or 1.0
    return {"grad_share_base_color": float(g[:, :3].abs().sum()) / tot, "grad_share_metallic_roughness": float(g[:, 3:5].abs().sum()) / tot,
            "grad_share_alpha": float(g[:, 5].abs().sum()) / tot, "permuted_material_rgb_delta": float((f0 - f1).abs().mean()),
            "rgb_scale": float(f0.abs().mean()), "finite": bool(torch.isfinite(g).all() and torch.isfinite(loss))}


def reject_gt_fields(args_dict: dict) -> None:
    """Inference boundary: a single input image and the permitted inference inputs only. Any GT / evaluation-only field that is
    SET is a hard error (fail closed) — checked BEFORE any file is read or any energy is built. Inert argparse defaults are not
    inputs and are not refused."""
    bad = [k for k in GT_FIELDS if args_dict.get(k) not in (None, False, [], "", ())]
    if bad:
        raise SystemExit(f"material head inference refuses GT / evaluation-only inputs: {bad}")
