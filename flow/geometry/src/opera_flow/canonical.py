"""TRELLIS.2 canonical frame, GT surface occupancy, and frame/axis validation.

Canonical frame (traced from source, docs/GSO30_PLAN_A_CAMPAIGN.md):
  * training meshes are Blender-world coordinates after the toolkit import + normalize_scene
    (blender_script/dump_mesh.py:176-226), re-centred and scaled by 0.99999/extent into [-0.5,0.5]^3
    (data_toolkit/dual_grid.py:50-54), then voxelised by o_voxel at 1024 (dual_grid.py:58-62);
  * SS ground truth is the 1024 voxel set downsampled 16x to 64^3 (encode_ss_latent.py:115-121 reads
    the 64-res shape-latent coords; the sparse encoder downsamples 1024 -> 64);
  * voxel index (i, j, k) <-> world (x, y, z): MeshWithVoxel uses (xyz - origin) / voxel_size
    (trellis2/representations/mesh/base.py:223), origin = -0.5;
  * the 1024_cascade pipeline max-pools the 64^3 layout to 32^3 (trellis2_image_to_3d.py:230-233).

The O-layout oracle built from this is DIRECT COORDINATE REPLACEMENT of the SS output. It bypasses
the SS flow and the SS decoder entirely; it is not endpoint guidance.
"""

from __future__ import annotations

import numpy as np

from . import known_camera as kc

SS_RES = 64
CASCADE_RES = 32
O_VOXEL_RES = 1024


def toolkit_grid_normalize(vertices: np.ndarray) -> np.ndarray:
    """dual_grid.py:50-54: centre the bbox, scale the max extent to 0.99999."""
    vmin, vmax = vertices.min(0), vertices.max(0)
    return ((vertices - (vmin + vmax) / 2) * (0.99999 / (vmax - vmin).max())).astype(np.float32)


def ss_coords_o_voxel(vertices: np.ndarray, faces: np.ndarray, res: int = SS_RES) -> np.ndarray:
    """Upstream path: o_voxel dual-grid voxels at 1024, unique(idx // (1024/res)) -> (N, 3) int coords at res
    (res = 64 is the SS layout; res = 256 is used only for the S2 discretization diagnostic).

    Requires o_voxel (CUDA build; import works on GPU nodes only on this cluster)."""
    import o_voxel
    import torch

    v = torch.from_numpy(toolkit_grid_normalize(vertices)).float()
    f = torch.from_numpy(np.asarray(faces)).int()
    idx, _, _ = o_voxel.convert.mesh_to_flexible_dual_grid(
        v, f, grid_size=O_VOXEL_RES, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]])
    coords = torch.unique(idx.long().cpu() // (O_VOXEL_RES // res), dim=0).numpy()
    return coords.astype(np.int64)


def ss_coords_sampled(vertices: np.ndarray, faces: np.ndarray, n: int = 2_000_000, seed: int = 0) -> np.ndarray:
    """Independent cross-check: cells hit by dense uniform surface samples (under-covers tiny faces)."""
    v = toolkit_grid_normalize(vertices)
    pts = kc.sample_surface(v, np.asarray(faces), n, seed=seed)
    ijk = np.clip(np.floor((pts + 0.5) * SS_RES).astype(np.int64), 0, SS_RES - 1)
    return np.unique(ijk, axis=0)


def dense(coords: np.ndarray, res: int = SS_RES) -> np.ndarray:
    grid = np.zeros((res, res, res), dtype=bool)
    grid[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    return grid


def cascade_coords(grid64: np.ndarray) -> np.ndarray:
    """max_pool3d(2) as trellis2_image_to_3d.py:230-233; returns (N, 4) int32 [batch=0, i, j, k]."""
    g = grid64.reshape(CASCADE_RES, 2, CASCADE_RES, 2, CASCADE_RES, 2).any(axis=(1, 3, 5))
    ijk = np.argwhere(g)
    out = np.concatenate([np.zeros((len(ijk), 1), dtype=np.int64), ijk], axis=1).astype(np.int32)
    return np.ascontiguousarray(out)   # argwhere is F-ordered; flex_gemm sparse conv requires C-contiguous coords


def voxel_centers(coords: np.ndarray, res: int) -> np.ndarray:
    return (coords[:, -3:].astype(np.float64) + 0.5) / res - 0.5


def grid_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else float("nan")


# ---------------------------------------------------------------- validation
# S2 (Plan A reference, Phase 0): project the GT voxels with the saved camera; IoU with the GT mask
# >= 0.95 on every view. Implemented literally: every occupied 64^3 voxel is rasterised as the bounding
# square of its 8 projected corners (conservative), at the render resolution, against alpha > 0.5.
S2_VOXEL_SILHOUETTE_IOU_MIN = 0.95
RAW_TRANSFORM_TOL = 1e-4  # max abs error (normalized units) of the declared raw -> normalized transform


def voxel_silhouette(coords64: np.ndarray, grid_to_render: float, K: np.ndarray, w2c: np.ndarray,
                     res: int, vox_res: int = SS_RES) -> np.ndarray:
    """Union of projected voxel bounding squares. grid_to_render maps toolkit-grid coords to the render frame."""
    corners = np.array([[dx, dy, dz] for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)], dtype=np.float64)
    pts = ((coords64[:, None, :] + corners[None]) / vox_res - 0.5) * grid_to_render  # (N, 8, 3)
    uv, _ = kc.project(pts.reshape(-1, 3), K, w2c)
    uv = uv.reshape(-1, 8, 2)
    lo = np.clip(np.floor(uv.min(1)).astype(np.int64), 0, res)
    hi = np.clip(np.ceil(uv.max(1)).astype(np.int64), 0, res)
    m = np.zeros((res, res), dtype=bool)
    for (x0, y0), (x1, y1) in zip(lo, hi, strict=True):
        m[y0:y1, x0:x1] = True
    return m


def validate_frame(norm_vertices: np.ndarray, faces: np.ndarray, coords64: np.ndarray, alpha: np.ndarray,
                   K: np.ndarray, w2c: np.ndarray, coords256: np.ndarray | None = None) -> dict:
    """S2 voxel-silhouette round trip (gated) plus separately labelled diagnostics (not gated)."""
    res = alpha.shape[0]
    mask = alpha > 127
    grid_to_render = 1.0 / (0.99999 / (norm_vertices.max(0) - norm_vertices.min(0)).max())
    s2 = kc.mask_iou(voxel_silhouette(coords64, grid_to_render, K, w2c, res), mask)

    pts = kc.sample_surface(norm_vertices, faces, 400_000, seed=0)
    uv, _ = kc.project(pts, K, w2c)
    mesh_iou = kc.mask_iou(kc.splat_mask(uv, res, dilate=1), mask)

    def inside(c):
        uvc, _ = kc.project(c, K, w2c)
        ij = np.floor(uvc).astype(np.int64)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < res) & (ij[:, 1] >= 0) & (ij[:, 1] < res)
        hit = np.zeros(len(c), dtype=bool)
        hit[ok] = mask[ij[ok, 1], ij[ok, 0]]
        return float(hit.mean())

    centers = voxel_centers(coords64, SS_RES) * grid_to_render
    out = {"s2_voxel_silhouette_iou": s2, "s2_threshold": S2_VOXEL_SILHOUETTE_IOU_MIN,
           "diagnostics_not_gated": {
               "mesh_projection_iou": mesh_iou,
               "voxel_center_inside_mask_fraction": inside(centers),
               "axis_swap_xy_inside_fraction": inside(centers[:, [1, 0, 2]]),
           }}
    if coords256 is not None:  # discretization diagnostic (owner 2026-10-04), same raster at 256^3; not a gate
        out["diagnostics_not_gated"]["s2_voxel_silhouette_iou_256"] = kc.mask_iou(
            voxel_silhouette(coords256, grid_to_render, K, w2c, res, vox_res=256), mask)
    out["problems"] = [] if s2 >= S2_VOXEL_SILHOUETTE_IOU_MIN else ["S2 voxel silhouette IoU below 0.95"]
    out["passed"] = not out["problems"]
    return out


def verify_raw_to_normalized(native: np.ndarray, imported: np.ndarray, normalized: np.ndarray,
                             scale: float, offset, axis_fix_x_deg: float, pre_rot_z_deg: float = 0.0) -> dict:
    """Demonstrate, not assume, the frame chain: Blender legacy OBJ import maps native (x,y,z) to (x,-z,y);
    the axis fix Rx(axis_fix) and toolkit normalize (s, o) then give normalized = s * R(imported) + o.
    For GSO (axis fix -90) the chain must reduce to normalized = s * native + o. Compared as point SETS
    (the importer may split/merge vertices): bounding boxes plus exact nearest neighbours of 2,000
    deterministic samples from each side against the full other set (numpy, no scipy)."""
    a, b = np.radians(axis_fix_x_deg), np.radians(pre_rot_z_deg)
    Rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    R = Rz @ np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    importer = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)  # native -> imported

    def nn_max(q, ref, chunk=4096):
        """max over q of the distance to the nearest point of ref (exact, chunked brute force)."""
        best = 0.0
        for i in range(0, len(q), chunk):
            d2 = ((q[i:i + chunk, None, :] - ref[None, :, :]) ** 2).sum(-1) if len(ref) <= 20_000 else None
            if d2 is None:  # large reference: scan it in blocks
                m = np.full(len(q[i:i + chunk]), np.inf)
                for j in range(0, len(ref), 20_000):
                    m = np.minimum(m, ((q[i:i + chunk, None, :] - ref[None, j:j + 20_000, :]) ** 2).sum(-1).min(1))
                best = max(best, float(np.sqrt(m.max())))
            else:
                best = max(best, float(np.sqrt(d2.min(1).max())))
        return best

    def set_err(x, y):
        rng = np.random.default_rng(0)
        xs = x[rng.choice(len(x), min(len(x), 2_000), replace=False)]
        ys = y[rng.choice(len(y), min(len(y), 2_000), replace=False)]
        return float(max(nn_max(xs, y), nn_max(ys, x),
                         np.abs(x.min(0) - y.min(0)).max(), np.abs(x.max(0) - y.max(0)).max()))

    o = np.asarray(offset, dtype=np.float64)
    out = {
        "importer_axis_map_err": set_err(native @ importer.T, imported),
        "chain_err": set_err(scale * (imported @ R.T) + o, normalized),
        "native_to_normalized_err": set_err(scale * (native @ Rz.T) + o, normalized),
        "tolerance": RAW_TRANSFORM_TOL,
    }
    out["passed"] = all(v <= RAW_TRANSFORM_TOL * max(1.0, scale) for k, v in out.items() if k.endswith("_err"))
    return out


def validate_set(per_object: dict[str, dict]) -> dict:
    """Set gate before ANY oracle result is interpreted: every object passes S2 and the raw transform check.
    Axis mapping is validated by a synthetic asymmetric test (tests/), not by GSO object symmetry."""
    failed = sorted(k for k, v in per_object.items() if not v.get("passed"))
    return {"objects": len(per_object), "failed": failed, "passed": bool(per_object) and not failed}
