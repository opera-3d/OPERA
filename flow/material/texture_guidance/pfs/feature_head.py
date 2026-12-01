"""VGGT-feature readout of the texture-flow backbone (owner experiment 2026-10-27: does guidance that aligns INTERNAL generative-backbone
features with perception features help the material stage?). Structure-stage parity: opera_flow.gpam (HiddenReadout on DiT block
outputs, VGGT-object teacher, std_mse, Flow-GPAM Option 1). Specification (docs/VGGT_FEATURE_ALIGN_RUNBOOK.md):

  teacher  frozen VGGT-object (Stable-X/vggt-object-v0-1, sha 65c4803e...) aggregator patch tokens of layers (4, 11, 17, 23), 37 x 37
           over the 518 ReconViaGen crop, PCA 8192 -> 256 (models/vggt_obj_pca.npz, sha 1b74e6ba..., TRAIN-fitted), bilinear at the
           64 x 64 cell centres of the stock TRELLIS crop box: opera_flow.gpam.vggt_obj_teacher.features_for_image, unchanged.
  student  texture-SLat flow DiT (SLatFlowModel, 30 blocks, width 1536) block outputs at LAYERS = (12, 20, 27), conditional branch, at
           the guided state x_t and time t (pfs.tex_hooks). Correction 2026-10-29: these were chosen as "the structure stage's (10, 16, 22)
           of 24, scaled"; the structure SS-flow DiT (ss_flow_img_dit_1_3B_64) actually has 30 blocks and the trained structure readouts
           (job 270006, checkpoint "layers") use blocks (16, 22, 28). The material layers stay (12, 20, 27): the baseline readout uses them.
  readout  per layer Linear 1536 -> 96, softmax layer mix (as HiddenReadout) on the TOKENS; the token feature of a visible surface point
           of the input camera is gathered through the decoded-support voxel neighbourhood of that point (SurfaceSampler idx / w, the
           RGB head's verified pixel <-> voxel correspondence) and the token of a decoded voxel (decoded coord // 16 = latent coord); the
           points are scattered to the 256 x 256 crop frame and average-pooled to 64 x 64 with a coverage channel
           (material_head.scatter_to_grid); opera_flow.gpam.readout.Head2D (time-embedded) maps the 97 channels to 256.
  loss     per-channel standardised MSE (the structure std_mse) over the cells with coverage >= COV_MIN (texture tokens exist only on the
           visible surface; masking is the declared difference from the structure loss). Training: feature-only (no auxiliary loss).
  energy   the same loss at inference against the VGGT features of the input image, fitted camera (VGGT depth + silhouette); its
           gradient reaches x_t through the readout and DiT blocks 0..27 (no detach on the state path).
No GT enters inference (material_head.reject_gt_fields applies).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from pfs.material_head import scatter_to_grid

LAYERS = (12, 20, 27)
WIDTH = 1536
RED = 96
OUT_CH = 256
GRID = 64
COV_MIN = 0.5
LAT_RES = 64
VERSION = 1
TARGET_NAME = "vggt_obj_pca256_masked_std_mse"
# Perception teachers of the readout (owner decision 2026-10-28, docs/DINOV3_TARGET_ROUND1.md): only the target and the width of the final
# 1x1 projection differ. vggt = the original experiment (targets [256, 64, 64] already on the student cell grid, .npy); dinov3 = official
# DINOv3 ViT-L/16 LVD-1689M final-block patch tokens with the learned final norm, [1024, 32, 32] on the TEACHER crop (the PIL-rounded
# preprocess_image crop resized to 512), resampled to the student cells at load (teacher_to_student; .npz with both boxes).
TEACHERS = {"vggt": {"out_ch": OUT_CH, "target": TARGET_NAME},
            "dinov3": {"out_ch": 1024, "target": "dinov3_vitl16_lvd1689m_patch1024_crop512_masked_std_mse"}}


def token_of_decoded(dec_coords: torch.Tensor, lat_coords: torch.Tensor, dec_res: int, lat_res: int = LAT_RES) -> torch.Tensor:
    """Index into the latent tokens of every decoded voxel (decoded coord // (dec_res / lat_res) must be a latent coord; refused otherwise)."""
    f = dec_res // lat_res
    assert f * lat_res == dec_res, (dec_res, lat_res)
    key = lambda c: (c[:, 0].long() * lat_res + c[:, 1].long()) * lat_res + c[:, 2].long()     # noqa: E731
    lk = key(lat_coords)
    order = torch.argsort(lk)
    lks = lk[order]
    q = key(torch.div(dec_coords, f, rounding_mode="floor"))
    pos = torch.searchsorted(lks, q).clamp_max(len(lks) - 1)
    if not bool((lks[pos] == q).all()):
        raise RuntimeError(f"{int((lks[pos] != q).sum())} decoded voxels have no latent token (decoded // {f} not in the latent coords)")
    return order[pos]


def teacher_to_student(feat: torch.Tensor, box_teacher, box_student, grid: int = GRID) -> torch.Tensor:
    """feat [C, h, w] on the teacher crop box_teacher = (x0, y0, x1, y1) in full-image pixels (patch k spans x0 + [k, k + 1] (x1 - x0) / w)
    -> [C, grid, grid] at the student cell centres of box_student (cell j centre x = sx0 + (j + 0.5) (sx1 - sx0) / grid), bilinear between
    patch centres, border-clamped outside them (grid_sample, align_corners=False). A resampling of the teacher grid: it adds no detail."""
    f = feat.float()[None]
    tx0, ty0, tx1, ty1 = (float(v) for v in box_teacher)
    sx0, sy0, sx1, sy1 = (float(v) for v in box_student)
    c = (torch.arange(grid, dtype=torch.float64) + 0.5) / grid
    gx = 2 * (sx0 + c * (sx1 - sx0) - tx0) / (tx1 - tx0) - 1
    gy = 2 * (sy0 + c * (sy1 - sy0) - ty0) / (ty1 - ty0) - 1
    g = torch.stack([gx[None, :].expand(grid, grid), gy[:, None].expand(grid, grid)], -1)[None].to(f)
    return F.grid_sample(f, g, mode="bilinear", padding_mode="border", align_corners=False)[0]


def load_target(path, device="cpu", expect_ch: int | None = None) -> torch.Tensor:
    """A cached target on the student cell grid: .npy (vggt; already [.., C, 64, 64], returned as stored) or .npz (dinov3: feat
    [V, C, h, w] or [C, h, w] + box_teacher / box_student [V, 4] or [4]; resampled per view with teacher_to_student, float32).
    Refuses a wrong channel count / grid, non-finite values, and (npz) a teacher box that is not the PIL rounding of the student box
    or a stored crop size that does not match it."""
    import numpy as np
    if str(path).endswith(".npy"):
        t = torch.as_tensor(np.load(path))
        if t.shape[-2:] != (GRID, GRID) or (expect_ch is not None and t.shape[-3] != expect_ch) or not bool(torch.isfinite(t).all()):
            raise ValueError(f"{path}: target {tuple(t.shape)} is not [.., {expect_ch}, {GRID}, {GRID}] or not finite")
        return t.to(device)
    z = np.load(path)
    feat, bt, bs = torch.as_tensor(z["feat"]), np.asarray(z["box_teacher"], np.float64), np.asarray(z["box_student"], np.float64)
    src = np.asarray(z["src_size"])
    one = feat.dim() == 3
    fv, btv, bsv, srcv = (feat[None], bt[None], bs[None], src[None]) if one else (feat, bt, bs, src)
    if fv.dim() != 4 or (expect_ch is not None and fv.shape[1] != expect_ch) or btv.shape != (fv.shape[0], 4) or bsv.shape != btv.shape:
        raise ValueError(f"{path}: feat {tuple(feat.shape)} / boxes {bt.shape} {bs.shape} do not match (channels {expect_ch})")
    if not bool(torch.isfinite(fv).all()):
        raise ValueError(f"{path}: non-finite target")
    if not np.array_equal(btv, np.round(bsv)) or not np.array_equal(srcv, np.stack([btv[:, 2] - btv[:, 0], btv[:, 3] - btv[:, 1]], 1)):
        raise ValueError(f"{path}: teacher box is not the rounded student box, or the stored crop size differs from it")
    out = torch.stack([teacher_to_student(fv[v].to(device), btv[v], bsv[v]) for v in range(fv.shape[0])])
    return out[0] if one else out


def masked_std_mse(u: torch.Tensor, s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """u, s [C, G, G]; mask [G, G] bool. Per-channel standardisation over the masked cells, then the mean squared difference there."""
    m = mask.reshape(-1)
    n = int(m.sum())
    if n < 2:
        raise RuntimeError(f"feature energy: only {n} covered cells")
    def _std(t):
        flat = t.float().reshape(t.shape[0], -1)[:, m]
        mu = flat.mean(-1, keepdim=True)
        sd = flat.std(-1, keepdim=True).clamp_min(1e-5)
        return (flat - mu) / sd
    return (_std(u) - _std(s)).pow(2).mean()


class FeatureReadout(nn.Module):
    def __init__(self, layers: tuple[int, ...] = LAYERS, width: int = WIDTH, red: int = RED, out_ch: int = OUT_CH):
        super().__init__()
        self.out_ch = out_ch
        from opera_flow.gpam.readout import Head2D
        self.layers = tuple(layers)
        self.reduce = nn.ModuleList([nn.Linear(width, red) for _ in self.layers])
        self.mix = nn.Parameter(torch.zeros(len(self.layers)))
        self.head = Head2D(red + 1, out_ch=out_ch)

    def tokens(self, hidden: dict) -> torch.Tensor:
        w = torch.softmax(self.mix, 0)
        return sum(w[i] * self.reduce[i](hidden[l].float()) for i, l in enumerate(self.layers))

    def forward(self, hidden: dict, surf, tok_of_dec: torch.Tensor, t: torch.Tensor):
        """hidden {layer: (N, width)}; surf: pix / idx / w / res of the visible surface (idx into the DECODED support);
        tok_of_dec (N_dec,) latent token of each decoded voxel; t (1,) flow time. Returns (pred [256, G, G], coverage [G, G])."""
        return self.forward_tokens(self.tokens(hidden), surf, tok_of_dec, t)

    def forward_tokens(self, f: torch.Tensor, surf, tok_of_dec: torch.Tensor, t: torch.Tensor):
        """The feature branch on precomputed shared token features f = tokens(hidden) (N_tok, red); same output as forward."""
        pts = (f[tok_of_dec[surf.idx]] * surf.w[..., None].float()).sum(1)  # (P, red)
        grid = scatter_to_grid(pts, surf, GRID)                            # [1, red + 1, G, G], channel red = coverage
        return self.head(grid, t.reshape(1).float())[0], grid[0, -1]

    def loss(self, hidden, surf, tok_of_dec, t, target: torch.Tensor):
        pred, cov = self(hidden, surf, tok_of_dec, t)
        return masked_std_mse(pred, target, cov >= COV_MIN), cov

    def loss_tokens(self, f, surf, tok_of_dec, t, target: torch.Tensor):
        pred, cov = self.forward_tokens(f, surf, tok_of_dec, t)
        return masked_std_mse(pred, target, cov >= COV_MIN), cov


# ---------------------------------------------------------------- training-only RGB auxiliary on the shared tokens (owner 2026-10-29,
# docs/FEATURE_RGB_AUX_ROUND1.md). Structure analogue: opera_flow.gpam.train layout_losses / grad_balance (shared reduce + mix, auxiliary
# head Q on the same Z, L = L_feature + lambda L_aux, lambda = mult x gradient-norm balance on the shared parameters at init; Q never at
# inference). Targets: the build's GT renders of the four canonical cardinal views v = yaw / 45 in AUX_VIEWS (protocol frame yaw 0 / 90 /
# 180 / 270 about +Z, yaw 0 on +X; NOT a semantic front: Objaverse assets are not front-aligned), display RGB (absolute, no
# standardisation) at every stored surface pixel of that view. Mask = the build's SurfaceSampler of the view: pixels where the mesh
# DECODED from the GT-encoded shape latent is visible and has a decoded-voxel neighbourhood (not the exact GT mesh).
AUX_VIEWS = (0, 2, 4, 6)
AUX_HIDDEN = 64
AUX_MIN_PIX = 100
AUX_TARGET = "gt4_cardinal_display_rgb_point_l1_equal_view"


class AuxRGBQ(nn.Module):
    """Q (training only): [shared token feature at a surface point of view k, view direction, time embedding] -> display RGB in [0, 1]."""

    def __init__(self, red: int = RED, hidden: int = AUX_HIDDEN):
        super().__init__()
        from pfs.material_head import TEMB
        self.net = nn.Sequential(nn.Linear(red + 3 + TEMB, hidden), nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, z_pts: torch.Tensor, view_dir: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        from pfs.material_head import timestep_embedding
        te = timestep_embedding(t.reshape(1)).expand(z_pts.shape[0], -1)
        return torch.sigmoid(self.net(torch.cat([z_pts.float(), view_dir.float(), te], -1)))


def view_points(f: torch.Tensor, tok_of_dec: torch.Tensor, surf) -> torch.Tensor:
    """(P, red) shared token features at the P stored surface pixels of ONE view, through that view's own decoded-voxel neighbourhoods
    (any token visible in that view, whatever the input view). Refuses a view with fewer than AUX_MIN_PIX pixels: no fallback."""
    if int(surf.pix.numel()) < AUX_MIN_PIX:
        raise RuntimeError(f"aux view has {int(surf.pix.numel())} surface pixels (< {AUX_MIN_PIX})")
    return (f[tok_of_dec[surf.idx]] * surf.w[..., None].float()).sum(1)


def aux_rgb_loss(f: torch.Tensor, tok_of_dec: torch.Tensor, views, q: AuxRGBQ, t: torch.Tensor):
    """views: sequence of (surf, rgb (P, 3), dir (P, 3)), one per aux view. L = (1 / V) sum_k mean_p (1 / 3) |Q - RGB_k(p)|_1: equal weight
    per view, independent of its pixel count. Returns (L, per-view losses)."""
    if len(views) != len(AUX_VIEWS):
        raise RuntimeError(f"{len(views)} aux views, expected {len(AUX_VIEWS)}")
    per = []
    for surf, rgb, d in views:
        if rgb.shape[0] != surf.pix.numel() or d.shape[0] != surf.pix.numel():
            raise RuntimeError("aux view arrays have inconsistent lengths")
        per.append((q(view_points(f, tok_of_dec, surf), d, t) - rgb.float()).abs().mean())
    per = torch.stack(per)
    return per.mean(), per


class FeatureEnergy:
    """Inference energy of one item: fixed target (VGGT features of the input image, [256, G, G]), surface sampler of the fitted camera,
    decoded-voxel -> token map. __call__(hidden, t) -> scalar energy (differentiable in hidden)."""

    def __init__(self, head: FeatureReadout, target: torch.Tensor, surf, tok_of_dec: torch.Tensor):
        self.head, self.target, self.surf, self.tok = head, target.float(), surf, tok_of_dec
        self.n = int(surf.pix.numel())

    def __call__(self, hidden: dict, t: float):
        l, cov = self.head.loss(hidden, self.surf, self.tok, torch.tensor([t], device=self.target.device), self.target)
        self.n_cells = int((cov >= COV_MIN).sum())
        return l
