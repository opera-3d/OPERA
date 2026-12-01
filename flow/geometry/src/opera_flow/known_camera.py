"""Known-camera input protocol (owner-approved 2026-10-03: "Duyệt bộ ảnh mới có camera xác định").

One fixed, predeclared camera for every object, following the TRELLIS.2 data-toolkit
conditioning renderer (data_toolkit/render_cond.py:34-47, blender_script/render_cond.py:83-92,
394-405, 314-349):

  * object: imported by the toolkit importer, a DATASET-LEVEL axis fix applied (GSO OBJ files are
    Z-up; Blender's legacy OBJ importer assumes Y-up, so rotate_x = -90 restores native Z-up, the
    same global correction the existing GSO renderers used), then the toolkit's normalize_scene
    (bbox centred at the origin, max extent 1).
  * camera: perspective, FoV 45 deg, yaw 0 / pitch 0 (on +X, looking at the origin, world +Z up),
    radius = (sqrt(3)/2) / sin(fov/2) (toolkit formula: the unit cube's bounding sphere fills the FoV),
    32 mm sensor, lens = 16 / tan(fov/2), 1024x1024, CYCLES.

These constants are GLOBAL (identical for every object). The practical arm may use them as a
declared camera convention; it must never read per-object GT files (meshes, transforms.json
scale/offset, normalized GT mesh). Per-object render metadata is for validation, oracle and
evaluation only.
"""

from __future__ import annotations

import math

import numpy as np

PROTOCOL_ID = "opera-flow-known-camera-v1:fov45:yaw0:pitch0:res1024:toolkit-normalize:gso-axis-rx-90"
# Owner decision 2026-10-04 ("ICLR front"): every GSO object is first turned so that its ICLR/IPS3D front faces the
# camera at yaw 0. front yaw = IPS3D base_angle = 90 - gt_rot_z (metrics_v2 table, sha256 cf04c60f...), verified on
# the historical fronts by silhouette matching (docs/PLAN_A_RUN_LOG.md). The object is rotated by Rz(-front_yaw)
# after the axis fix and before toolkit normalisation; the camera stays the single global yaw-0 camera.
GSO_PROTOCOL_ID = PROTOCOL_ID + ":gso-iclr-front"
DATASET_PROTOCOL_IDS = {"gso30": GSO_PROTOCOL_ID, "objaverse_calib": PROTOCOL_ID,
                        "objaverse_gpam": PROTOCOL_ID,
                        "toys4k": PROTOCOL_ID, "omni100": PROTOCOL_ID, "custom": PROTOCOL_ID}  # prospective benchmark cohorts (data prep)  # GT-layout VAL sets (pilot_v1.json splits), same protocol
# metrics_v2 _GT_ROT_Z for the 30 pinned GSO ids (default +90 for unlisted ones) -> front yaw = 90 - rot_z.
_GSO_GT_ROT_Z = {**{o: -180.0 for o in ("alarm", "backpack", "blocks", "chicken", "grandfather", "grandmother", "lion",
                                         "lunch_bag", "mario", "oil", "soap", "sofa")},
                 **{o: -135.0 for o in ("school_bus2", "shoe", "train", "turtle")},
                 "elephant": -90.0, "school_bus1": -90.0, "sorter": -22.5}
GSO_GT_ROT_Z_DEFAULT = 90.0


def gso_front_yaw(object_id: str) -> float:
    return (90.0 - _GSO_GT_ROT_Z.get(object_id, GSO_GT_ROT_Z_DEFAULT)) % 360.0
FOV_DEG = 45.0
YAW_DEG = 0.0
PITCH_DEG = 0.0
RESOLUTION = 1024
SENSOR_MM = 32.0
GSO_AXIS_FIX_X_DEG = -90.0  # dataset-level, not per object
RADIUS = (math.sqrt(3) / 2) / math.sin(math.radians(FOV_DEG) / 2)  # ~2.2630


def camera_dir(yaw_deg: float = YAW_DEG, pitch_deg: float = PITCH_DEG) -> np.ndarray:
    """Toolkit cam_dir (blender_script/render_cond.py:394-398)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    return np.array([math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), math.sin(p)])


def blender_c2w(yaw_deg: float = YAW_DEG, pitch_deg: float = PITCH_DEG, radius: float = RADIUS) -> np.ndarray:
    """4x4 camera-to-world in Blender's camera convention (x right, y up, z backward),
    for a TRACK_TO(-Z, up Y) constraint aimed at the origin. Matches the toolkit's transform_matrix."""
    pos = radius * camera_dir(yaw_deg, pitch_deg)
    z = pos / np.linalg.norm(pos)
    up = np.array([0.0, 0.0, 1.0])
    y = up - np.dot(up, z) * z
    if np.linalg.norm(y) < 1e-9:
        raise ValueError("camera looking straight up/down: up vector undefined")
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, pos
    return c2w


def opencv_w2c(c2w_blender: np.ndarray) -> np.ndarray:
    """World-to-camera in OpenCV convention (x right, y down, z forward)."""
    R_bl = c2w_blender[:3, :3]
    R_cv = np.stack([R_bl[:, 0], -R_bl[:, 1], -R_bl[:, 2]], axis=0)  # rows = camera axes in world
    w2c = np.eye(4)
    w2c[:3, :3] = R_cv
    w2c[:3, 3] = -R_cv @ c2w_blender[:3, 3]
    return w2c


def intrinsics(fov_deg: float = FOV_DEG, resolution: int = RESOLUTION) -> np.ndarray:
    """Pixel intrinsics for the toolkit camera: f = W / (2 tan(fov/2)), principal point at the centre."""
    f = resolution / (2 * math.tan(math.radians(fov_deg) / 2))
    return np.array([[f, 0.0, resolution / 2], [0.0, f, resolution / 2], [0.0, 0.0, 1.0]])


def project(points: np.ndarray, K: np.ndarray, w2c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points (N,3) -> pixel coords (N,2) and camera depth z (N,), OpenCV convention."""
    pc = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    uv = (pc[:, :2] / z[:, None]) * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
    return uv, z


def splat_mask(uv: np.ndarray, resolution: int, dilate: int = 1) -> np.ndarray:
    """Binary silhouette from dense projected surface samples (pixel i covers [i, i+1))."""
    m = np.zeros((resolution, resolution), dtype=bool)
    ij = np.floor(uv).astype(np.int64)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < resolution) & (ij[:, 1] >= 0) & (ij[:, 1] < resolution)
    m[ij[ok, 1], ij[ok, 0]] = True
    for _ in range(dilate):
        g = m.copy()
        g[1:] |= m[:-1]
        g[:-1] |= m[1:]
        g[:, 1:] |= m[:, :-1]
        g[:, :-1] |= m[:, 1:]
        m = g
    return m


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else float("nan")


def sample_surface(vertices: np.ndarray, faces: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Area-weighted uniform surface samples (deterministic for a given seed)."""
    rng = np.random.default_rng(seed)
    tri = vertices[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if area.sum() <= 0:
        raise ValueError("mesh has zero surface area")
    idx = rng.choice(len(faces), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    a, b, c = 1 - s, s * (1 - r2), s * r2
    t = tri[idx]
    return a[:, None] * t[:, 0] + b[:, None] * t[:, 1] + c[:, None] * t[:, 2]
