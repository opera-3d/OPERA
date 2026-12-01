"""Image-only pose fit (P_fit) of a canonical TRELLIS.2 mesh to the input silhouette.

METHOD COMPONENT of the practical arm only (practical_target.py). It is NOT part of evaluation:
owner decision 2026-10-03 ("Chi dung evaluator ICLR") - new results are scored with the unchanged
ICLR metrics_v2 alignment, and eval_adapter.py applies only the deterministic inverse render
transform plus the evaluator's fixed pre-rotations.

Inputs: a mesh and the input image's alpha under the DECLARED GLOBAL camera (known_camera). No GT.
"""

from __future__ import annotations

import math

import numpy as np

from . import known_camera as kc

YAW_CANDIDATES_DEG = tuple(float(d) for d in range(0, 360, 5))  # 72 candidates
YAW_SAMPLES = 200_000
YAW_RES = 256


def rz(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def bbox_normalize(v: np.ndarray) -> np.ndarray:
    """toolkit normalize_scene: bbox centred at the origin, max extent 1."""
    vmin, vmax = v.min(0), v.max(0)
    return (v - (vmin + vmax) / 2) / (vmax - vmin).max()


def input_mask(alpha: np.ndarray, res: int = YAW_RES) -> np.ndarray:
    h = alpha.shape[0] // res
    return (alpha[: res * h, : res * h] > 127).reshape(res, h, res, h).mean(axis=(1, 3)) >= 0.5


def silhouette_points(pts: np.ndarray, res: int = YAW_RES) -> np.ndarray:
    uv, _ = kc.project(pts, kc.intrinsics(resolution=res), kc.opencv_w2c(kc.blender_c2w()))
    return kc.splat_mask(uv, res, dilate=1)


def estimate_yaw(v_canonical: np.ndarray, f: np.ndarray, alpha: np.ndarray) -> dict:
    """argmax silhouette IoU over YAW_CANDIDATES_DEG under the declared camera; ties -> smallest yaw.

    The mesh is bbox-normalized after each rotation (the render protocol normalizes the object), so
    scale/centre come with the yaw. Returns the top-8 candidates for symmetric-object diagnostics."""
    if not np.isfinite(v_canonical).all() or len(f) == 0:
        raise ValueError("pose fit needs a finite, non-empty mesh")
    mask = input_mask(alpha)
    if not mask.any():
        raise ValueError("pose fit needs a non-empty input mask")
    pts0 = kc.sample_surface(v_canonical, f, YAW_SAMPLES, seed=0)  # rotation commutes with sampling
    scores = []
    for yaw in YAW_CANDIDATES_DEG:
        R = rz(yaw)
        vr = v_canonical @ R.T
        vmin, vmax = vr.min(0), vr.max(0)
        pts = (pts0 @ R.T - (vmin + vmax) / 2) / (vmax - vmin).max()
        scores.append((kc.mask_iou(silhouette_points(pts), mask), yaw))
    best_iou, best_yaw = max(scores, key=lambda s: (s[0], -s[1]))
    top = sorted(scores, key=lambda s: (-s[0], s[1]))[:8]
    return {"yaw_deg": best_yaw, "silhouette_iou": best_iou, "top8": [[y, i] for i, y in top],
            "rule": "argmax silhouette IoU over 72 yaws, declared global camera, input alpha only; no GT"}
