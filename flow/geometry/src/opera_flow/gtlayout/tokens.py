"""Shared condition interface (docs/SEVEN_GUIDANCE_SOLUTIONS.md §3 "Condition interface", Codex audit item 4).

Every condition enters a module through the SAME path: a token set (features, 3-D positions, validity mask) ->
linear projection to width d + Fourier positional embedding of the position + one learned source embedding ->
a K-query attention pooler -> K tokens read by the module's cross-attention. The variants differ only in the token
set that is built:

  c-2D   DINOv3 patch tokens of the conditioning image, positions = patch centres on the image plane (x, y, 0)
  P-2D   MoGe-2 feature map on the 64x64 crop grid, 2x pooled to 32x32 tokens, positions = pixel centres (x, y, 0)
  P-3D   the SAME MoGe-2 tokens with positions = the pixel's lifted 3-D point in the generator (render) frame

so P-2D vs P-3D isolates the geometric lifting from the feature content (a labelled confound), and c-2D is the
matched control. Parameter counts are equal up to the input projection widths (1024 for DINOv3, 256 for MoGe-2),
which ``CondInterface.param_report`` prints.

Lifting (P-3D) uses NO ground truth and no fit to a GT or B0 frame: the known camera intrinsics fix the rays, MoGe-2's
predicted depth fixes the point along each ray, and the global scale is set by a dataset constant kappa (the rms
lateral extent of visible GT surfaces on TRAIN, computed once in stage 0): the point cloud is scaled about the
camera centre so that its lateral rms extent equals kappa. This models the monocular scale ambiguity (a scene scaled
about the camera centre produces the same image) and leaves a depth-offset error that the frame audit measures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import known_camera as kc
from ..gpam.geometry import crop_intrinsics

DINO_PATCH_GRID = 32          # 512 / 16 patches per side for the stock DINOv3 conditioning
MOGE_GRID = 64                # MoGe-2 features and depth live on a 64 x 64 grid over the stock crop
MOGE_POOL = 2                 # 64 -> 32 so that P-2D / P-3D have 1024 tokens like c-2D
KAPPA_DEFAULT = 0.291         # TRAIN median lateral rms extent of the GT occupancy (150 pilot objects, audit 260070)
X_VIS_DEFAULT = 0.1978        # TRAIN median render-frame depth (x, camera at +X) of the visible GT surface centroid;
                              # p10 0.068, p90 0.374 = the per-object residual depth error of the depth anchor
LIFT_MODES = ("depth", "lateral", "metric")   # metric: a fixed global scale on MoGe-2's own metric depth


@dataclass
class TokenSet:
    feats: torch.Tensor   # [B, N, d_in]
    pos: torch.Tensor     # [B, N, 3]   positions in the generator (state) frame, or (x, y, 0) for 2-D tokens
    mask: torch.Tensor    # [B, N] bool, True = valid token
    kind: str             # "c2d" | "p2d" | "p3d"


# --------------------------------------------------------------------------- token sets


def dino_patch_tokens(cond: torch.Tensor, grid: int = DINO_PATCH_GRID) -> TokenSet:
    """DINOv3 conditioning tokens [B, L, 1024] -> the last grid*grid tokens as the patch grid (x, y, 0) positions.

    The stock extractor returns L = n_special + grid*grid tokens with the special tokens first (upstream
    DinoV3FeatureExtractor returns patchtokens incl. cls/registers; L = 1029 = 5 + 1024 for the pinned model).
    Patch centres are mapped to [-0.5, 0.5]^2 with image x to the right and y down.
    """
    B, L, D = cond.shape
    n = grid * grid
    if L < n:
        raise ValueError(f"cond has {L} tokens, fewer than the {n} patch tokens of a {grid}x{grid} grid")
    feats = cond[:, L - n:, :].float()
    v, u = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    xy = torch.stack([(u.reshape(-1) + 0.5) / grid - 0.5, (v.reshape(-1) + 0.5) / grid - 0.5], -1)
    pos = torch.cat([xy, torch.zeros(n, 1)], -1).to(cond.device)[None].expand(B, n, 3).contiguous()
    return TokenSet(feats, pos, torch.ones(B, n, dtype=torch.bool, device=cond.device), "c2d")


def _pool_moge(feat: torch.Tensor, valid: torch.Tensor, pool: int = MOGE_POOL) -> tuple[torch.Tensor, torch.Tensor]:
    """feat [B, C, 64, 64], valid [B, 64, 64] -> per-block mean over valid pixels (pool^2 blocks), block validity."""
    v = valid.float()[:, None]
    num = F.avg_pool2d(feat.float() * v, pool)
    den = F.avg_pool2d(v, pool)
    pooled = num / den.clamp_min(1e-6)
    return pooled, den[:, 0] > 0


def moge_tokens_2d(feat: torch.Tensor, valid: torch.Tensor, pool: int = MOGE_POOL) -> TokenSet:
    """MoGe-2 features [B, C, 64, 64] with validity [B, 64, 64] -> (64/pool)^2 tokens with image-plane positions."""
    pooled, vmask = _pool_moge(feat, valid, pool)
    B, C, g, _ = pooled.shape
    feats = pooled.flatten(2).transpose(1, 2)
    v, u = torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij")
    xy = torch.stack([(u.reshape(-1) + 0.5) / g - 0.5, (v.reshape(-1) + 0.5) / g - 0.5], -1)
    pos = torch.cat([xy, torch.zeros(g * g, 1)], -1).to(feat.device)[None].expand(B, g * g, 3).contiguous()
    return TokenSet(feats, pos, vmask.reshape(B, g * g), "p2d")


METRIC_SCALE_DEFAULT = 0.563   # TRAIN-10 median of the per-object true scale of MoGe-2 depth (reprojection audit D)


def lift_points(z64: np.ndarray, valid: np.ndarray, box, kappa: float = KAPPA_DEFAULT,
                grid: int = MOGE_GRID, to_frame_yaw: float = 0.0, mode: str = "depth",
                x_vis: float = X_VIS_DEFAULT, metric_scale: float = METRIC_SCALE_DEFAULT
                ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Back-project MoGe-2 depth on the crop grid into the generator (render) frame; no GT, no B0 fit.

    z64 [64, 64] camera-z depth per pixel of the stock crop ``box``; valid [64, 64] bool. Returns points (64*64, 3)
    in the render frame (invalid pixels zero), the flat validity mask, and a diagnostic dict (scale applied,
    lateral rms before scaling). Scale: points are scaled about the camera centre so that the lateral (image-plane)
    rms extent of the valid points equals kappa; the camera-to-render transform is the known protocol camera.
    """
    K = crop_intrinsics(box, grid)
    if abs(float(K[0, 1])) > 1e-9 or abs(float(K[2, 0])) > 1e-9 or abs(float(K[2, 1])) > 1e-9:
        raise ValueError("crop intrinsics must be skew-free and affine")
    v, u = np.mgrid[0:grid, 0:grid]
    dirs = np.stack([(u.reshape(-1) + 0.5 - K[0, 2]) / K[0, 0], (v.reshape(-1) + 0.5 - K[1, 2]) / K[1, 1],
                     np.ones(grid * grid, dtype=np.float64)], -1)   # camera rays with z = 1 (no BLAS call)
    z = np.asarray(z64, np.float64).reshape(-1, 1)
    m = np.asarray(valid, bool).reshape(-1) & np.isfinite(z[:, 0]) & (z[:, 0] > 0)
    z = np.where(m[:, None], z, 1.0)                     # invalid pixels get a finite dummy depth, zeroed below
    pc = dirs * z                                        # camera frame (OpenCV: x right, y down, z forward)
    if mode not in LIFT_MODES:
        raise ValueError(f"mode must be one of {LIFT_MODES}")
    # mode "depth" (frame audit 260070): scale about the camera centre so that the mean render-frame depth (x, camera
    # at +X looking at the origin) of the valid points equals x_vis, the TRAIN-median visible-surface depth: uses the
    # protocol fact (object centred at the origin, camera at the known radius) plus one dataset constant, no per-object
    # GT. mode "lateral": the earlier kappa rule (lateral rms extent = kappa), kept as a diagnostic.
    diag = {"n_valid": int(m.sum()), "scale": 1.0, "lateral_rms": float("nan"), "mode": mode}
    w2c = kc.opencv_w2c(kc.blender_c2w())
    R, t = w2c[:3, :3], w2c[:3, 3]
    if m.sum() >= 8:
        lat = pc[m, :2] - pc[m, :2].mean(0, keepdims=True)
        lateral_rms = float(np.sqrt((lat ** 2).sum(1).mean()))
        diag["lateral_rms"] = lateral_rms
        if mode == "lateral" and lateral_rms > 0:
            s = kappa / lateral_rms
        elif mode == "metric":
            # one global constant on the teacher's own metric depth (no per-object quantity at all); the constant is a
            # TRAIN statistic (reprojection audit) and is recorded in the diagnostics
            s = float(metric_scale)
        else:
            # render-frame x of a point is affine in the scale s: x(s) = s * a + b, a = mean((R^T p_cam)_x), b = (-R^T
            # t)_x
            a = float((pc[m] @ R).mean(0)[0])
            b = float((-(t @ R))[0])
            s = (x_vis - b) / a if abs(a) > 1e-9 else 1.0
            diag["x_vis_target"] = float(x_vis)
        pc = pc * s
        diag["scale"] = float(s)
    pts = ((pc - t)[:, :, None] * R[None]).sum(1)        # camera -> render frame (R orthonormal); elementwise
    if m.sum() >= 8:
        diag["mean_x_render"] = float(pts[m, 0].mean())
    if abs(float(to_frame_yaw)) > 1e-12:
        # into the GT frame of the view: under the canonical convention a training render at yaw psi needs +psi
        # (p_T = Rz(psi) p_R, geometry.py frames); the yaw is a KNOWN camera quantity, not GT geometry; at inference
        # the protocol camera sits at yaw 0 and no rotation is applied
        from ..gpam.geometry import rz

        Rz = rz(float(to_frame_yaw))
        pts = (pts[:, :, None] * Rz.T[None]).sum(1)      # p_frame = Rz(yaw) p_render, elementwise (no BLAS)
        diag["to_frame_yaw"] = float(to_frame_yaw)
    pts[~m] = 0.0
    return pts.astype(np.float32), m, diag


def moge_tokens_3d(feat: torch.Tensor, valid: torch.Tensor, points: torch.Tensor, pool: int = MOGE_POOL) -> TokenSet:
    """Same tokens as P-2D, positions = mean lifted 3-D point of the valid pixels in each pool^2 block.

    points [B, 64*64, 3] from ``lift_points`` (render frame; invalid pixels zero, masked by ``valid``).
    """
    pooled, vmask = _pool_moge(feat, valid, pool)
    B, C, g, _ = pooled.shape
    feats = pooled.flatten(2).transpose(1, 2)
    v = valid.float()[:, None]
    p = points.float().reshape(B, MOGE_GRID, MOGE_GRID, 3).permute(0, 3, 1, 2)
    num = F.avg_pool2d(p * v, pool)
    den = F.avg_pool2d(v, pool)
    pos = (num / den.clamp_min(1e-6)).flatten(2).transpose(1, 2)
    pos = torch.where(vmask.reshape(B, g * g, 1), pos, torch.zeros_like(pos))
    return TokenSet(feats, pos, vmask.reshape(B, g * g), "p3d")


def latent_cell_centres(res: int = 16, device=None) -> torch.Tensor:
    """(res^3, 3) centres of the SS latent cells in the state cube [-0.5, 0.5]^3: ((i,j,k) + 0.5)/res - 0.5."""
    i, j, k = torch.meshgrid(torch.arange(res), torch.arange(res), torch.arange(res), indexing="ij")
    return (torch.stack([i, j, k], -1).reshape(-1, 3).float() + 0.5) / res - 0.5


# --------------------------------------------------------------------------- interface modules


class FourierPos(nn.Module):
    """Fourier features of a 3-D position (shared by all token kinds and by the latent-grid queries)."""

    def __init__(self, d: int, n_freq: int = 8, max_freq: float = 16.0):
        super().__init__()
        freqs = torch.exp(torch.linspace(0.0, math.log(max_freq), n_freq))
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Linear(3 * 2 * n_freq, d)

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        ang = pos[..., None] * self.freqs * (2 * math.pi)          # [..., 3, F]
        emb = torch.cat([ang.sin(), ang.cos()], -1).flatten(-2)    # [..., 6F]
        return self.proj(emb)


class CondInterface(nn.Module):
    """Token set -> K pooled tokens of width d. Identical for every condition kind except the input width d_in."""

    def __init__(self, d_in: int, d: int = 128, n_queries: int = 256, heads: int = 4):
        super().__init__()
        self.proj_in = nn.Linear(d_in, d)
        self.pe = FourierPos(d)
        self.source = nn.Parameter(torch.zeros(d))
        self.queries = nn.Parameter(torch.randn(n_queries, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm_q = nn.LayerNorm(d)
        self.norm_kv = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, ts: TokenSet) -> torch.Tensor:
        kv = self.norm_kv(self.proj_in(ts.feats) + self.pe(ts.pos) + self.source)
        B = kv.shape[0]
        q = self.norm_q(self.queries)[None].expand(B, -1, -1)
        pooled, _ = self.attn(q, kv, kv, key_padding_mask=~ts.mask)
        pooled = pooled + q
        return pooled + self.mlp(pooled)

    def param_report(self) -> dict:
        n_in = sum(p.numel() for p in self.proj_in.parameters())
        n_all = sum(p.numel() for p in self.parameters())
        return {"input_projection": n_in, "shared": n_all - n_in, "total": n_all}


def build_token_set(kind: str, *, cond: Optional[torch.Tensor] = None, feat: Optional[torch.Tensor] = None,
                    valid: Optional[torch.Tensor] = None, points: Optional[torch.Tensor] = None) -> TokenSet:
    """Dispatch by condition kind: 'c2d' needs cond; 'p2d' needs feat + valid; 'p3d' needs feat + valid + points."""
    if kind == "c2d":
        if cond is None:
            raise ValueError("c2d needs cond")
        return dino_patch_tokens(cond)
    if kind == "p2d":
        if feat is None or valid is None:
            raise ValueError("p2d needs feat and valid")
        return moge_tokens_2d(feat, valid)
    if kind == "p3d":
        if feat is None or valid is None or points is None:
            raise ValueError("p3d needs feat, valid and points")
        return moge_tokens_3d(feat, valid, points)
    raise ValueError(f"unknown condition kind {kind!r}")
