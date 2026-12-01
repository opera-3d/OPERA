"""C8 alignment oracle (contract Q3, SEVEN_GUIDANCE_SOLUTIONS.md C8 item 9): the best global 6-parameter alignment of a
decoded 64^3 layout to the GT occupancy. TRAIN diagnostic only: it uses GT and is never a deployable arm.

Transform (grid axes of the TRELLIS.2 64^3 layout): y = m + exp(log_s) * (x - m) + c, with m the centroid of the
source layout, per-axis log scale log_s and centre offset c in voxels (6 parameters). Resampling: nearest neighbour by
inverse mapping (a target voxel y is occupied iff the source voxel nearest to m + (y - m - c) / exp(log_s) is), so the
identity parameters return the source grid exactly. The oracle maximises the voxel IoU with the GT occupancy:
starts = identity, the moment match (per-axis std and centroid) and the bounding-box match; Nelder-Mead from the best
start; the result is never worse than identity (identity is kept when nothing improves on it).
"""

from __future__ import annotations

import numpy as np

RES = 64


def warp(grid: np.ndarray, params: np.ndarray, centre: np.ndarray | None = None) -> np.ndarray:
    params = np.asarray(params, dtype=np.float64)
    if not np.any(params):
        return grid.copy()
    m = _centroid(grid) if centre is None else centre
    s = np.exp(params[:3])
    c = params[3:]
    idx = np.indices(grid.shape).reshape(3, -1).T.astype(np.float64)
    src = m + (idx - m - c) / s
    src = np.rint(src).astype(np.int64)
    ok = np.all((src >= 0) & (src < np.array(grid.shape)), axis=1)
    out = np.zeros(grid.size, dtype=bool)
    out[ok] = grid[src[ok, 0], src[ok, 1], src[ok, 2]]
    return out.reshape(grid.shape)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def _centroid(grid: np.ndarray) -> np.ndarray:
    pts = np.argwhere(grid)
    return pts.mean(0) if len(pts) else np.full(3, (RES - 1) / 2.0)


def fit_alignment(src: np.ndarray, gt: np.ndarray, maxiter: int = 600) -> dict:
    """Best 6-parameter alignment of ``src`` to ``gt`` by voxel IoU (oracle)."""
    from scipy.optimize import minimize

    if not src.any() or not gt.any():
        return {"params": [0.0] * 6, "iou_before": iou(src, gt), "iou_after": iou(src, gt), "start": "identity",
                "note": "empty grid"}
    m = _centroid(src)
    ps, pg = np.argwhere(src), np.argwhere(gt)
    sd_s, sd_g = ps.std(0) + 0.5, pg.std(0) + 0.5
    moment = np.concatenate([np.log(sd_g / sd_s), pg.mean(0) - m])
    ext_s = ps.max(0) - ps.min(0) + 1.0
    ext_g = pg.max(0) - pg.min(0) + 1.0
    box = np.concatenate([np.log(ext_g / ext_s), (pg.max(0) + pg.min(0)) / 2.0 - (ps.max(0) + ps.min(0)) / 2.0])

    def neg(p):
        return -iou(warp(src, p, m), gt)

    starts = {"identity": np.zeros(6), "moment": moment, "box": box}
    vals = {k: -neg(v) for k, v in starts.items()}
    best_start = max(vals, key=vals.get)
    simplex = np.vstack([starts[best_start]] + [starts[best_start] + d for d in
                                               np.diag([0.08, 0.08, 0.08, 1.5, 1.5, 1.5])])
    res = minimize(neg, starts[best_start], method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-6, "initial_simplex": simplex})
    cand = {"identity": (np.zeros(6), vals["identity"]), best_start: (starts[best_start], vals[best_start]),
            "nelder_mead": (np.asarray(res.x), -float(res.fun))}
    name = max(cand, key=lambda k: cand[k][1])
    p, v = cand[name]
    return {"params": [float(x) for x in p], "centre": [float(x) for x in m], "iou_before": vals["identity"],
            "iou_after": float(v), "start": best_start, "chosen": name, "start_ious": vals,
            "nm_evals": int(res.nfev)}
