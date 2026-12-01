"""Shared, frozen outcome space q for the MoGe-2 intervention pilot (docs/MOGE_INTERVENTION_PLANNING.md sec. 2, 4).

The SAME operators produce the target q_I (registered MoGe-2 camera z of the input image) and every outcome q_u
(the generated geometry of a branch, rendered under the B0 P_fit pose). Everything lives on the 64-cell grid of the
stock TRELLIS.2 crop with exact intrinsics K = geometry.crop_intrinsics(box, 64), OpenCV camera of the declared
protocol camera:
  points   P(v, u) = z(v, u) K^-1 [u + 1/2, v + 1/2, 1]^T
  normals  derived from z by central differences of P (cross(dP/du, dP/dv)), unit, oriented to face the camera,
           valid where the cell and its 4 neighbours are valid. Never taken from a teacher's normal head.
  maps     [valid, z_std, n_x, n_y, n_z]; z_std = (z - mu_z) / sigma_z with TRAIN-only frozen stats; invalid = 0
  patches  16 x 16 patches of 4 x 4 cells
  D        target mismatch with fixed known-cell mask, missing-surface penalty and silhouette term (see mismatch)
No metric here is an evaluation metric: D is the planning score; final comparisons stay ICLR CD/IoU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import known_camera as kc
from . import geometry as gg

G = 64
PATCH = 4
LAMBDA_MISS = 4.0
LAMBDA_SIL = 1.0
MIN_FRAC = 0.5
SUPER = 4
_L = (-0.5, -0.25, 0.0, 0.25, 0.5)
LATTICE = np.array([(a, b, c) for a in _L for b in _L for c in _L])


def K_of(box) -> np.ndarray:
    return gg.crop_intrinsics(tuple(box), G)


def points_from_z(z: np.ndarray, K: np.ndarray) -> np.ndarray:
    v, u = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    pix = np.stack([u + 0.5, v + 0.5, np.ones_like(u, dtype=np.float64)], -1)
    return (pix @ np.linalg.inv(K).T) * np.asarray(z, np.float64)[..., None]


def normals_from_z(z: np.ndarray, valid: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n [G,G,3] NaN where invalid, nvalid [G,G])."""
    P = points_from_z(np.where(valid, z, np.nan), K)
    n = np.full(P.shape, np.nan)
    du = P[1:-1, 2:] - P[1:-1, :-2]
    dv = P[2:, 1:-1] - P[:-2, 1:-1]
    c = np.cross(du, dv)
    norm = np.linalg.norm(c, axis=-1, keepdims=True)
    c = c / np.where(norm > 0, norm, np.nan)
    flip = np.sum(c * P[1:-1, 1:-1], -1, keepdims=True) > 0          # face the camera (camera at the origin)
    n[1:-1, 1:-1] = np.where(flip, -c, c)
    n[~np.asarray(valid, bool)] = np.nan                               # the cell itself must be valid too
    nvalid = np.isfinite(n).all(-1)
    return n, nvalid


def render_points_z(points_render: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
    """Camera z of dense surface points on the 64 crop grid with the TARGET's cell rule: z-buffer on the
    SUPER-sampled crop grid (SUPER * 64, exact intrinsics, 3 x 3 minimum), then per 64-cell: valid iff >= MIN_FRAC
    of its sub-pixels are covered, z = mean over covered sub-pixels (as teachers.cell_mean for the MoGe target)."""
    from ..practical_target import zbuffer

    hi = G * SUPER
    zb = zbuffer(points_render, gg.crop_intrinsics(tuple(box), hi), kc.opencv_w2c(kc.blender_c2w()), hi)
    cov = np.isfinite(zb).reshape(G, SUPER, G, SUPER)
    frac = cov.mean((1, 3))
    zs = np.where(cov, zb.reshape(G, SUPER, G, SUPER), 0.0).sum((1, 3)) / np.maximum(cov.sum((1, 3)), 1)
    valid = frac >= MIN_FRAC
    return np.where(valid, zs, np.nan).astype(np.float32), valid


def render_layout_z(coords64: np.ndarray, pose, box) -> tuple[np.ndarray, np.ndarray]:
    """Outcome geometry of a 64^3 layout: points on a 5^3 lattice inside every occupied voxel, B0 pose
    (practical_target.Pose: canonical -> render), declared camera, render_points_z."""
    c = np.asarray(coords64, np.float64)
    if len(c) == 0:
        return np.full((G, G), np.nan, np.float32), np.zeros((G, G), bool)
    p = ((c[:, None, :] + 0.5 + LATTICE[None]) / 64.0 - 0.5).reshape(-1, 3)
    return render_points_z(pose.to_render(p), box)


@dataclass(frozen=True)
class QStats:
    mu_z: float
    sigma_z: float


def q_maps(z: np.ndarray, valid: np.ndarray, box, stats: QStats) -> np.ndarray:
    """[5, G, G] float32: valid, z_std, n (0 where invalid)."""
    valid = np.asarray(valid, bool) & np.isfinite(z)
    n, nvalid = normals_from_z(z, valid, K_of(box))
    out = np.zeros((5, G, G), np.float32)
    out[0] = valid
    out[1] = np.where(valid, (np.nan_to_num(z) - stats.mu_z) / stats.sigma_z, 0.0)
    out[2:] = np.where(nvalid[None], np.nan_to_num(np.moveaxis(n, -1, 0)), 0.0)
    return out


def nvalid_of(q: np.ndarray) -> np.ndarray:
    return np.abs(q[2:]).sum(0) > 0


def _patch_sum(x: np.ndarray) -> np.ndarray:
    return x.reshape(G // PATCH, PATCH, G // PATCH, PATCH, *x.shape[2:]).sum((1, 3))


@dataclass
class Target:
    q: np.ndarray        # [5, G, G] maps of the registered MoGe target
    known: np.ndarray    # [G, G] K_I = alpha >= 1/2 and MoGe valid >= 1/2 (fixed)
    sil: np.ndarray      # [G, G] alpha >= 1/2 (fixed)


def mismatch_parts(q: np.ndarray, tgt: Target) -> dict:
    """The terms of D(q, q_I) (see mismatch): per-patch errors e [G/P, G/P], the patch set P_I (bool), and the
    silhouette term. mismatch(q, tgt) == e[pi].mean() + LAMBDA_SIL * sil."""
    known, sil = tgt.known.astype(bool), tgt.sil.astype(bool)
    qv = q[0] > 0.5
    area = PATCH * PATCH
    nk = _patch_sum(known.astype(np.float64))
    pi = nk >= MIN_FRAC * area
    if not pi.any():
        raise ValueError("target has no known patch")
    cov = _patch_sum((known & qv).astype(np.float64))
    zq = _patch_sum(np.where(known & qv, q[1], 0.0)) / np.maximum(cov, 1)
    zi = _patch_sum(np.where(known, tgt.q[1], 0.0)) / np.maximum(nk, 1)
    nq_ok, ni_ok = known & qv & nvalid_of(q), known & nvalid_of(tgt.q)
    cq, ci = _patch_sum(nq_ok.astype(np.float64)), _patch_sum(ni_ok.astype(np.float64))
    nq = np.stack([_patch_sum(np.where(nq_ok, q[2 + k], 0.0)) for k in range(3)], -1) / np.maximum(cq, 1)[..., None]
    ni = np.stack([_patch_sum(np.where(ni_ok, tgt.q[2 + k], 0.0)) for k in range(3)], -1) / np.maximum(ci, 1)[..., None]
    nterm = np.where((cq > 0) & (ci > 0), 0.5 * ((nq - ni) ** 2).sum(-1), 0.0)
    e = np.where(cov >= MIN_FRAC * nk, (zq - zi) ** 2 + nterm, LAMBDA_MISS)
    vq = _patch_sum(qv.astype(np.float64)) / area
    a = _patch_sum(sil.astype(np.float64)) / area
    return {"e": e, "pi": pi, "sil": float(((vq - a) ** 2).mean())}


def mismatch(q: np.ndarray, tgt: Target) -> float:
    """D(q, q_I) = mean_{p in P_I} e_p + LAMBDA_SIL * mean_p (v_q,p - a_p)^2.
    P_I: patches with >= 50% known cells. On p: cells C = known & p. If q is valid on >= 50% of C,
    e_p = (mean_{C, q valid} z_q - mean_C z_I)^2 + 1/2 ||mean n_q - mean n_I||^2 (normal means over normal-valid
    cells of each; the normal term is 0 when either side has none); otherwise e_p = LAMBDA_MISS.
    Shrinking q's valid region can only trade a fitted patch for LAMBDA_MISS and a silhouette error."""
    known, sil = tgt.known.astype(bool), tgt.sil.astype(bool)
    qv = q[0] > 0.5
    area = PATCH * PATCH
    nk = _patch_sum(known.astype(np.float64))
    pi = nk >= MIN_FRAC * area
    if not pi.any():
        raise ValueError("target has no known patch")
    cov = _patch_sum((known & qv).astype(np.float64))
    zq = _patch_sum(np.where(known & qv, q[1], 0.0)) / np.maximum(cov, 1)
    zi = _patch_sum(np.where(known, tgt.q[1], 0.0)) / np.maximum(nk, 1)
    nq_ok, ni_ok = known & qv & nvalid_of(q), known & nvalid_of(tgt.q)
    cq, ci = _patch_sum(nq_ok.astype(np.float64)), _patch_sum(ni_ok.astype(np.float64))
    nq = np.stack([_patch_sum(np.where(nq_ok, q[2 + k], 0.0)) for k in range(3)], -1) / np.maximum(cq, 1)[..., None]
    ni = np.stack([_patch_sum(np.where(ni_ok, tgt.q[2 + k], 0.0)) for k in range(3)], -1) / np.maximum(ci, 1)[..., None]
    nterm = np.where((cq > 0) & (ci > 0), 0.5 * ((nq - ni) ** 2).sum(-1), 0.0)
    e = np.where(cov >= MIN_FRAC * nk, (zq - zi) ** 2 + nterm, LAMBDA_MISS)
    vq = _patch_sum(qv.astype(np.float64)) / area
    a = _patch_sum(sil.astype(np.float64)) / area
    return float(e[pi].mean() + LAMBDA_SIL * ((vq - a) ** 2).mean())


def registered_target(z64_teacher: np.ndarray, valid_frac64: np.ndarray, alpha64: np.ndarray, fit: dict, box,
                      stats: QStats) -> Target:
    """q_I from the teacher's 64-grid camera z, registered with the SAME (alpha, beta) z-affine fitted on the 518 grid
    against the B0 z-buffer; normals derived AFTER registration."""
    if not fit.get("ok"):
        raise ValueError(f"registration failed: {fit.get('reason')}")
    known = (np.asarray(valid_frac64) >= MIN_FRAC) & (np.asarray(alpha64) >= MIN_FRAC) & np.isfinite(z64_teacher)
    z = np.where(known, fit["alpha"] * np.nan_to_num(z64_teacher) + fit["beta"], np.nan)
    return Target(q_maps(z, known, box, stats), known, np.asarray(alpha64) >= MIN_FRAC)
