"""Learned Flow-GPAM geometry: exact voxel rotations and the camera ray sampler (docs/FLOW_GPAM_DESIGN.md sec. 2).

Frames:
  state frame T  - the SS grid frame; voxel (i,j,k) <-> p = ((i,j,k)+0.5)/64 - 0.5
  render frame R - the declared protocol camera sits at yaw 0 (+X), elevation 0, radius known_camera.RADIUS
  pose (gamma, c, e):  p_R = (Rz(gamma) p_T - c) / e   <=>   p_T = Rz(gamma)^T (e p_R + c)
A camera at yaw psi in the state frame is pose (gamma=-psi, c=0, e=1).
"""

from __future__ import annotations

import math

import numpy as np

from .. import known_camera as kc

GRID = 64          # perception map resolution (DAV2 path_3 pooled grid over the crop)
N_RAY = 48         # samples per pixel ray
RAY_HALF = 0.9     # camera depths RADIUS +- 0.9 cover the unit cube
YAWS = tuple(range(0, 360, 45))   # rendered training views
ROTS = (0, 90, 180, 270)          # exact state rotations about +Z


def rotate_coords(coords: np.ndarray, rot_deg: int, res: int) -> np.ndarray:
    """Rotate integer voxel coords (N,3) by rot_deg (multiple of 90) about +Z, exactly.
    Rz(90): (x, y) -> (-y, x)  =>  (i, j) -> (res-1-j, i)."""
    if rot_deg % 90:
        raise ValueError("only multiples of 90 deg are exact on the voxel grid")
    c = np.asarray(coords, dtype=np.int64).copy()
    for _ in range((rot_deg // 90) % 4):
        c = np.stack([res - 1 - c[:, 1], c[:, 0], c[:, 2]], axis=1)
    return c


def label_view(psi_deg: int, rot_deg: int) -> int:
    """A camera at yaw psi looking at the object rotated by r sees the unrotated object from yaw psi - r."""
    return int((psi_deg - rot_deg) % 360)


def crop_intrinsics(box, grid: int = GRID) -> np.ndarray:
    """Pixel intrinsics on the grid x grid map of the alpha-bbox square crop (stock preprocess_image crop)."""
    x0, y0, x1, y1 = box
    sx, sy = grid / (x1 - x0), grid / (y1 - y0)
    A = np.array([[sx, 0.0, -x0 * sx], [0.0, sy, -y0 * sy], [0.0, 0.0, 1.0]])
    return A @ kc.intrinsics()


def ray_points_render(K: np.ndarray, grid: int = GRID, n: int = N_RAY) -> np.ndarray:
    """(grid, grid, n, 3) render-frame points along every pixel-centre ray, camera depth RADIUS +- RAY_HALF.
    Pixel (v, u) -> image coordinates (u + 0.5, v + 0.5) (OpenCV, y down)."""
    w2c = kc.opencv_w2c(kc.blender_c2w())
    R, t = w2c[:3, :3], w2c[:3, 3]
    v, u = np.mgrid[0:grid, 0:grid]
    pix = np.stack([u + 0.5, v + 0.5, np.ones_like(u, dtype=np.float64)], -1)
    dirs = pix @ np.linalg.inv(K).T                        # camera-frame rays with z = 1
    depths = np.linspace(kc.RADIUS - RAY_HALF, kc.RADIUS + RAY_HALF, n)
    pc = dirs[:, :, None, :] * depths[None, None, :, None]  # (g, g, n, 3) camera frame
    return (pc - t) @ R                                     # camera -> render (R orthonormal)


def rz(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def render_to_state(p_render: np.ndarray, gamma_deg: float, center=(0.0, 0.0, 0.0), extent: float = 1.0):
    return (p_render * extent + np.asarray(center)) @ rz(gamma_deg)   # = Rz(gamma)^T (e p + c), row vectors


def sample_grid(K: np.ndarray, gamma_deg: float, center=(0.0, 0.0, 0.0), extent: float = 1.0,
                grid: int = GRID, n: int = N_RAY) -> np.ndarray:
    """grid_sample coordinates (n, grid, grid, 3) for a feature volume F[C, i, j, k] laid out as (D=i, H=j, W=k):
    the last dim is (x_W, y_H, z_D) = (k, j, i) normalised so that p in [-0.5, 0.5] maps to [-1, 1]
    (align_corners=False: -1 / +1 are the outer faces of the edge voxels)."""
    p = render_to_state(ray_points_render(K, grid, n), gamma_deg, center, extent)  # (g, g, n, 3) state xyz
    g = np.stack([p[..., 2], p[..., 1], p[..., 0]], -1) * 2.0                         # (k, j, i) order
    return np.transpose(g, (2, 0, 1, 3)).astype(np.float32)                           # (n, g, g, 3)
