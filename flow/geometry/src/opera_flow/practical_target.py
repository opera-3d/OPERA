"""Plan A practical target: occupied/free/unknown 64^3 labels from the INPUT IMAGE and the BASELINE only.

Allowed inputs (practical arm): the arm's input RGBA image, the DECLARED GLOBAL camera of the
known-camera protocol (identical for every object), DAV2 relative inverse depth of the shared
TRELLIS.2 input crop, and the B0 baseline mesh of the same object. GT meshes, GT render metadata
(normalize scale/offset), GT occupancy and per-object camera files are NEVER read here.

Pipeline (Plan A sec. 3.1-3.2, our implementation):
  1. pose (P_fit): yaw about +Z by baseline-silhouette IoU against the input alpha under the declared
     camera (pose_fit.estimate_yaw); scale/centre = the rotated baseline's bbox normalization.
     Pitch is the protocol's declared 0. Symmetric objects can be ambiguous: top-8 yaws recorded.
  2. depth registration: DAV2 gives d = RELATIVE inverse depth (unknown scale/shift). Fit
     1/z = alpha * d + beta on mask pixels against the baseline's z-buffer (robust, iterated
     MAD trimming). This borrows the baseline's scale; the result is a registered depth in the
     render frame, NOT a metric measurement.
  3. labels: surface (1) = unprojected eroded-mask pixels; free (0) = samples along each mask ray
     from the cube entry to (registered depth - margin), plus whole rays outside the DILATED mask;
     unknown (-1) elsewhere. Surface overrides free. Voxelised in the canonical grid via the
     inverse of step 1.
Not implemented (remaining Plan A pieces): silhouette loss L_sil, the top-k pose re-selection by
depth, pose-head training (only if calibration shows P_fit fails), G3+ alternation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from . import known_camera as kc
from . import pose_fit as pf

GENERATOR_NAME = "opera-flow-practical-depth-v1"
DAV2_GRID = 518
SS_RES = 64


@dataclass(frozen=True)
class PracticalSettings:
    """DEFAULTS pending Objaverse calibration (docs/CALIBRATION_PLAN.md). Never tuned on GSO."""

    erode_px: int = 2          # surface pixels: eroded mask on the 518 grid (protect thin borders)
    dilate_px: int = 4         # free rays: only outside the DILATED mask
    free_margin_vox: float = 2.0  # free space stops this many canonical voxels before the surface
    ray_stride: int = 2        # every n-th pixel of the 518 grid casts a free-space ray
    robust_k: float = 2.5      # MAD trimming factor in the depth fit
    min_fit_pixels: int = 500


# Target sanity gates, declared 2026-10-03 before any target exists (not tuned on results). A target that
# misses one is NOT built (the object's guided row fails explicitly; it is never silently mis-steered).
GATE_MIN_VALID_DEPTH_FRACTION = 0.5   # mask pixels whose registered depth lies inside the unit-cube depth range
GATE_MIN_POSE_SILHOUETTE_IOU = 0.5    # P_fit best silhouette IoU
GATE_MIN_BASELINE_COVERAGE = 0.5      # mask pixels covered by the baseline z-buffer
GATE_MIN_OCCUPIED_VOXELS = 30


@dataclass(frozen=True)
class Pose:
    yaw_deg: float
    center: tuple   # canonical->render: p_R = (Rz(yaw) p_T - center) / extent
    extent: float

    def to_render(self, p: np.ndarray) -> np.ndarray:
        return (p @ pf.rz(self.yaw_deg).T - np.asarray(self.center)) / self.extent

    def to_canonical(self, p: np.ndarray) -> np.ndarray:
        return (p * self.extent + np.asarray(self.center)) @ pf.rz(self.yaw_deg)


def crop_box(alpha: np.ndarray) -> tuple[int, int, int, int]:
    """Exactly the box upstream preprocess_image crops (trellis2_image_to_3d.py:150-158), with
    PIL's rounding of a float box (Image.crop rounds each coordinate with Python's round)."""
    yx = np.argwhere(alpha > 0.8 * 255)
    if len(yx) == 0:
        raise ValueError("empty alpha mask")
    x0, y0, x1, y1 = yx[:, 1].min(), yx[:, 0].min(), yx[:, 1].max(), yx[:, 0].max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    size = int(max(x1 - x0, y1 - y0) * 1)
    box = (cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2)
    return tuple(int(round(b)) for b in box)


def original_to_grid(box: tuple[int, int, int, int], grid: int = DAV2_GRID) -> np.ndarray:
    """3x3 affine from original-image pixels to the DAV2 grid (crop, then resize to grid x grid)."""
    x0, y0, x1, y1 = box
    sx, sy = grid / (x1 - x0), grid / (y1 - y0)
    return np.array([[sx, 0.0, -x0 * sx], [0.0, sy, -y0 * sy], [0.0, 0.0, 1.0]])


def grid_mask(alpha: np.ndarray, box) -> np.ndarray:
    """Input alpha cropped like upstream and resized (nearest) to the DAV2 grid, as a boolean mask."""
    x0, y0, x1, y1 = box
    h, w = alpha.shape
    pad = np.zeros((y1 - y0, x1 - x0), dtype=alpha.dtype)  # crop may extend past the image (PIL pads 0)
    ys, xs = slice(max(y0, 0), min(y1, h)), slice(max(x0, 0), min(x1, w))
    pad[ys.start - y0: ys.stop - y0, xs.start - x0: xs.stop - x0] = alpha[ys, xs]
    iy = (np.arange(DAV2_GRID) + 0.5) * (y1 - y0) / DAV2_GRID
    ix = (np.arange(DAV2_GRID) + 0.5) * (x1 - x0) / DAV2_GRID
    return pad[iy.astype(int)[:, None], ix.astype(int)[None, :]] > 127


def _morph(m: np.ndarray, n: int, grow: bool) -> np.ndarray:
    for _ in range(n):
        g = m.copy()
        for sl_a, sl_b in (((slice(1, None),), (slice(None, -1),)), ((slice(None, -1),), (slice(1, None),))):
            if grow:
                g[sl_a] |= m[sl_b]
            else:
                g[sl_a] &= m[sl_b]
        for sl_a, sl_b in (((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                           ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
            if grow:
                g[sl_a] |= m[sl_b]
            else:
                g[sl_a] &= m[sl_b]
        if not grow:
            g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = False
        m = g
    return m


def pose_from_baseline(v_canonical: np.ndarray, faces: np.ndarray, alpha: np.ndarray) -> tuple[Pose, dict]:
    yaw = pf.estimate_yaw(v_canonical, faces, alpha)
    vr = v_canonical @ pf.rz(yaw["yaw_deg"]).T
    vmin, vmax = vr.min(0), vr.max(0)
    return Pose(yaw["yaw_deg"], tuple((vmin + vmax) / 2), float((vmax - vmin).max())), yaw


ZBUFFER_SAMPLES = 2_000_000


def zbuffer(points_render: np.ndarray, K: np.ndarray, w2c: np.ndarray, res: int) -> np.ndarray:
    """Point-splat z-buffer with a 3x3 neighbourhood minimum. Sparse splats otherwise leave pixels hit
    only by BACK-surface samples (found on a synthetic sphere: front coverage ~1.6 samples/pixel)."""
    uv, z = kc.project(points_render, K, w2c)
    ij = np.floor(uv).astype(np.int64)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < res) & (ij[:, 1] >= 0) & (ij[:, 1] < res) & (z > 0)
    zb = np.full((res, res), np.inf)
    np.minimum.at(zb, (ij[ok, 1], ij[ok, 0]), z[ok])
    pad = np.pad(zb, 1, constant_values=np.inf)
    nb = np.min([pad[1 + dy: 1 + dy + res, 1 + dx: 1 + dx + res] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
    return np.where(np.isfinite(zb), nb, np.inf)  # keep coverage of the original splat


def fit_inverse_depth(d: np.ndarray, z_ref: np.ndarray, valid: np.ndarray, s: PracticalSettings) -> dict:
    """Robust fit 1/z = alpha*d + beta on valid pixels (registers relative depth to the baseline)."""
    x, y = d[valid].astype(np.float64), 1.0 / z_ref[valid]
    if len(x) < s.min_fit_pixels:
        return {"ok": False, "reason": f"only {len(x)} pixels with both depth and baseline coverage"}

    def robust_range(u):
        med = np.median(u)
        mad = np.median(np.abs(u - med)) * 1.4826 + 1e-12
        return np.abs(u - med) <= 5 * s.robust_k * mad

    keep = robust_range(x) & robust_range(y)  # drop high-leverage outliers before the first LS pass
    for _ in range(5):
        if keep.sum() < s.min_fit_pixels:
            return {"ok": False, "reason": f"only {int(keep.sum())} inliers", "pixels": int(len(x))}
        if np.ptp(x[keep]) <= 1e-9 * max(1.0, float(np.abs(x[keep]).max())):
            return {"ok": False, "reason": "degenerate depth: no variation over the fitted pixels",
                    "pixels": int(len(x))}
        A = np.stack([x[keep], np.ones(keep.sum())], 1)
        (alpha, beta), *_ = np.linalg.lstsq(A, y[keep], rcond=None)
        if not (np.isfinite(alpha) and np.isfinite(beta)):
            return {"ok": False, "reason": "non-finite fit", "pixels": int(len(x))}
        r = y - (alpha * x + beta)
        mad = np.median(np.abs(r[keep] - np.median(r[keep]))) * 1.4826 + 1e-12
        keep = np.abs(r) <= s.robust_k * mad
    ok = bool(alpha > 0 and keep.sum() >= s.min_fit_pixels)
    return {"ok": ok, "alpha": float(alpha), "beta": float(beta), "inliers": int(keep.sum()), "pixels": int(len(x)),
            "residual_mad": float(mad), "reason": "" if ok else "non-positive scale or too few inliers"}


def _to_voxels(p_canonical: np.ndarray) -> np.ndarray:
    ijk = np.floor((p_canonical + 0.5) * SS_RES).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < SS_RES), axis=1)
    return ijk[ok]


DEPTH_KINDS = ("dav2_relative_inverse", "gt_render_z", "teacher_z")


def fit_z_affine(d: np.ndarray, z_ref: np.ndarray, valid: np.ndarray, s: PracticalSettings) -> dict:
    """Robust fit z_ref = alpha*d + beta on valid pixels: affine z-registration of a spatial teacher's camera z
    (MoGe-2 metric depth or VGGT S=1 depth) to the B0 z-buffer (plan sec. 9A primary registration). Same trimming
    loop as fit_inverse_depth, in z instead of 1/z."""
    x, y = d[valid].astype(np.float64), z_ref[valid].astype(np.float64)
    if len(x) < s.min_fit_pixels:
        return {"ok": False, "reason": f"only {len(x)} pixels with both depth and baseline coverage"}

    def robust_range(u):
        med = np.median(u)
        mad = np.median(np.abs(u - med)) * 1.4826 + 1e-12
        return np.abs(u - med) <= 5 * s.robust_k * mad

    keep = robust_range(x) & robust_range(y)
    for _ in range(5):
        if keep.sum() < s.min_fit_pixels:
            return {"ok": False, "reason": f"only {int(keep.sum())} inliers", "pixels": int(len(x))}
        if np.ptp(x[keep]) <= 1e-9 * max(1.0, float(np.abs(x[keep]).max())):
            return {"ok": False, "reason": "degenerate depth: no variation over the fitted pixels",
                    "pixels": int(len(x))}
        A = np.stack([x[keep], np.ones(keep.sum())], 1)
        (alpha, beta), *_ = np.linalg.lstsq(A, y[keep], rcond=None)
        if not (np.isfinite(alpha) and np.isfinite(beta)):
            return {"ok": False, "reason": "non-finite fit", "pixels": int(len(x))}
        r = y - (alpha * x + beta)
        mad = np.median(np.abs(r[keep] - np.median(r[keep]))) * 1.4826 + 1e-12
        keep = np.abs(r) <= s.robust_k * mad
    ok = bool(alpha > 0 and keep.sum() >= s.min_fit_pixels)
    return {"ok": ok, "alpha": float(alpha), "beta": float(beta), "inliers": int(keep.sum()), "pixels": int(len(x)),
            "residual_mad": float(mad), "space": "z", "reason": "" if ok else "non-positive scale or too few inliers"}


def gt_render_z(norm_vertices: np.ndarray, faces: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """ORACLE ONLY (g_gtdepth arm): camera z of the GT normalized mesh on the DAV2 grid of the input crop,
    under the declared camera. inf where the GT surface is not hit."""
    box = crop_box(alpha)
    K = original_to_grid(box) @ kc.intrinsics()
    pts = kc.sample_surface(norm_vertices, faces, ZBUFFER_SAMPLES, seed=0)
    return zbuffer(pts, K, kc.opencv_w2c(kc.blender_c2w()), DAV2_GRID)


def build_labels(alpha: np.ndarray, depth: np.ndarray, baseline_v: np.ndarray, baseline_f: np.ndarray,
                 settings: PracticalSettings | None = None,
                 depth_kind: str = "dav2_relative_inverse", teacher: str | None = None) -> tuple[np.ndarray, dict]:
    """Return int8 (64,64,64) labels in the canonical grid and a diagnostics/meta record.

    depth_kind "dav2_relative_inverse": `depth` is DAV2 relative inverse depth on the 518 grid; it is
    affinely registered to the baseline z-buffer (practical arm).
    depth_kind "gt_render_z": `depth` is GT camera z in the render frame (gt_render_z); no fit
    (labelled oracle arm, isolates perception error).
    depth_kind "teacher_z": `depth` is a spatial teacher's camera z on the 518 grid, NaN where the teacher is
    invalid (its fixed mask); affinely registered in z to the baseline z-buffer (spatial-teacher arms G/FG)."""
    settings = settings or PracticalSettings()
    if depth_kind not in DEPTH_KINDS:
        raise ValueError(f"depth_kind must be one of {DEPTH_KINDS}")
    if depth.shape != (DAV2_GRID, DAV2_GRID):
        raise ValueError(f"depth must be {DAV2_GRID}x{DAV2_GRID}, got {depth.shape}")
    if not np.isfinite(baseline_v).all() or len(baseline_f) == 0:
        raise ValueError("baseline mesh must be finite and non-empty")
    pose, yaw = pose_from_baseline(baseline_v, baseline_f, alpha)
    K_in, w2c = kc.intrinsics(), kc.opencv_w2c(kc.blender_c2w())
    box = crop_box(alpha)
    A = original_to_grid(box)
    K = A @ K_in  # intrinsics on the 518 DAV2 grid
    mask = grid_mask(alpha, box)
    surf_mask, free_out = _morph(mask, settings.erode_px, grow=False), ~_morph(mask, settings.dilate_px, grow=True)

    pts = kc.sample_surface(pose.to_render(baseline_v), baseline_f, ZBUFFER_SAMPLES, seed=0)
    zb = zbuffer(pts, K, w2c, DAV2_GRID)
    if depth_kind == "dav2_relative_inverse":
        if not np.isfinite(depth).all():
            raise ValueError("non-finite DAV2 depth")
        fit = fit_inverse_depth(depth, zb, mask & np.isfinite(zb) & (depth > 0), settings)
    elif depth_kind == "teacher_z":   # NaN = teacher-invalid pixel: it is never fitted and never labelled
        fit = fit_z_affine(depth, zb, mask & np.isfinite(zb) & np.isfinite(depth) & (depth > 0), settings)
    else:
        fit = {"ok": True, "alpha": None, "beta": None, "reason": "", "source": "GT render z (oracle); no fit"}
    labels = np.full((SS_RES,) * 3, -1, dtype=np.int8)
    meta = {"pose": asdict(pose), "yaw_search": yaw, "depth_fit": fit, "crop_box": list(box),
            "settings": asdict(settings), "K_grid": K.tolist(), "depth_kind": depth_kind, "teacher": teacher,
            "baseline_zbuffer_coverage": float((mask & np.isfinite(zb)).sum() / max(mask.sum(), 1))}
    if not fit["ok"]:
        meta["status"] = "registration_failed"
        return labels, meta

    if depth_kind == "dav2_relative_inverse":
        inv = fit["alpha"] * depth + fit["beta"]
        z = np.where(inv > 1e-6, 1.0 / np.maximum(inv, 1e-6), np.nan)
    elif depth_kind == "teacher_z":
        z = np.where(np.isfinite(depth), fit["alpha"] * depth + fit["beta"], np.nan)
    else:
        z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    z = np.where(mask, z, np.nan)  # depth is only used inside the input silhouette
    near, far = kc.RADIUS - 0.9, kc.RADIUS + 0.9  # the unit cube (render frame) lies within these camera depths
    in_range = np.isfinite(z) & (z >= near) & (z <= far)
    # Pixels whose registered depth falls outside the cube carry NO labels (no surface, no free ray):
    # otherwise a ray "stopping" beyond the far plane would mark the whole object free (review finding 1).
    z = np.where(in_range, z, np.nan)
    valid_fraction = float(in_range.sum() / max(mask.sum(), 1))
    meta["valid_depth_fraction"] = valid_fraction
    gates = {"valid_depth_fraction": (valid_fraction, GATE_MIN_VALID_DEPTH_FRACTION),
             "pose_silhouette_iou": (float(yaw["silhouette_iou"]), GATE_MIN_POSE_SILHOUETTE_IOU),
             "baseline_zbuffer_coverage": (meta["baseline_zbuffer_coverage"], GATE_MIN_BASELINE_COVERAGE)}
    meta["gates"] = {k: {"value": v, "min": m, "passed": v >= m} for k, (v, m) in gates.items()}
    if not all(g["passed"] for g in meta["gates"].values()):
        meta["status"] = "gate_failed"
        return labels, meta
    R, t = w2c[:3, :3], w2c[:3, 3]
    Kinv = np.linalg.inv(K)

    def unproject(v_idx, u_idx, depth):
        pix = np.stack([u_idx + 0.5, v_idx + 0.5, np.ones_like(depth)], 1)
        pc = (pix @ Kinv.T) * depth[:, None]
        return pose.to_canonical((pc - t) @ R)  # camera -> render -> canonical

    vs, us = np.nonzero(surf_mask & np.isfinite(z))
    surf_pts = unproject(vs, us, z[vs, us])
    surface = _to_voxels(surf_pts)
    meta["surface_points"] = int(len(surf_pts))
    meta["surface_points_outside_grid"] = int(len(surf_pts) - len(surface))

    voxel_render = (1.0 / SS_RES) / pose.extent
    step = voxel_render / 2
    free = []
    grid = np.zeros((DAV2_GRID, DAV2_GRID), dtype=bool)
    grid[:: settings.ray_stride, :: settings.ray_stride] = True
    for sel, stop in ((grid & mask & np.isfinite(z), None), (grid & free_out, far)):
        vv, uu = np.nonzero(sel)
        stops = (z[vv, uu] - settings.free_margin_vox * voxel_render) if stop is None else np.full(len(vv), far)
        n_steps = int(np.ceil((far - near) / step))
        for k in range(n_steps):
            depth = near + k * step
            live = depth < stops
            if not live.any():
                break
            free.append(_to_voxels(unproject(vv[live], uu[live], np.full(live.sum(), depth))))
    if free:
        f = np.concatenate(free)
        labels[f[:, 0], f[:, 1], f[:, 2]] = 0
    labels[surface[:, 0], surface[:, 1], surface[:, 2]] = 1
    if int((labels == 1).sum()) < GATE_MIN_OCCUPIED_VOXELS or not (labels == 0).any():
        meta["status"] = "empty_target"
        meta["gates"]["occupied_voxels"] = {"value": int((labels == 1).sum()), "min": GATE_MIN_OCCUPIED_VOXELS,
                                            "passed": False}
        return labels, meta
    meta.update({"status": "ok", "counts": {"occupied": int((labels == 1).sum()), "free": int((labels == 0).sum()),
                                           "unknown": int((labels == -1).sum())}})
    return labels, meta


def target_meta(object_id: str, image_sha256: str, generator_commit: str, labels_meta: dict) -> dict:
    """Meta for the targets.py partial_view contract. Camera = declared global protocol camera in the
    render frame; canonical_to_render = the image-only pose p_R = (Rz(yaw) p_T - center) / extent.
    Depth is camera z in the render frame (registered DAV2: mode 'estimated'; GT z: mode 'gt_oracle')."""
    gt = labels_meta.get("depth_kind") == "gt_render_z"
    from .targets import GRID_FRAME, PREPROCESSING_ID

    p = labels_meta["pose"]
    box = labels_meta["crop_box"]
    return {
        "object_id": object_id, "image_sha256": image_sha256, "mode": "gt_oracle" if gt else "estimated",
        "kind": "partial_view",
        "grid_frame": GRID_FRAME, "preprocessing": PREPROCESSING_ID,
        "generator": {"name": GENERATOR_NAME, "commit": generator_commit},
        "camera": {"convention": "opencv", "intrinsics": kc.intrinsics().tolist(),
                   "world_to_camera": kc.opencv_w2c(kc.blender_c2w()).tolist(),
                   "image_size": [kc.RESOLUTION, kc.RESOLUTION],
                   "source": f"declared global protocol camera ({kc.PROTOCOL_ID}); image-only yaw/scale from baseline"},
        "crop": {"original_to_cond": original_to_grid(tuple(box)).tolist()},
        "depth": {"convention": "z_depth", "units": "render_frame",
                  "source": ("GT normalized mesh z-buffer under the declared camera (ORACLE)" if gt else
                             f"spatial teacher {labels_meta.get('teacher')} camera z, affine z-registered to the "
                             "B0 baseline z-buffer" if labels_meta.get("depth_kind") == "teacher_z" else
                             "DAV2 ViT-L relative inverse depth, affine-registered to the B0 baseline z-buffer")},
        "canonical_to_render": {"yaw_deg": p["yaw_deg"], "center": list(p["center"]), "extent": p["extent"]},
        "settings": labels_meta["settings"],
    }
