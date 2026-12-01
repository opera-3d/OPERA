"""Strict contract for externally supplied occupancy targets, and its readiness gate.

This project does NOT build targets. A target is produced elsewhere and handed
over as  <target>.npz  with
    labels : int8 (64, 64, 64), values in {-1, 0, 1}
             1 = occupied, 0 = free, -1 = unknown (no loss); indexed like dims 2..4
             of the SS decoder output (trellis2_image_to_3d.py:227-233)
    meta   : JSON string (keys below)

Common meta keys (all required):
    object_id, image_sha256  - must equal the manifest row (binds target to the exact input image)
    mode                     - "gt_oracle" | "estimated"   (never pooled)
    kind                     - "full_occupancy" | "partial_view"
    grid_frame               - must equal GRID_FRAME
    preprocessing            - must equal PREPROCESSING_ID
    generator                - {"name": str, "commit": 40-hex}

kind = "full_occupancy"  (whole-object GT occupancy; no unknown voxels allowed)
    mode must be "gt_oracle"; requires gt_source_sha256 and voxelizer (str).
kind = "partial_view"    (observed surface / free space, unknown elsewhere)
    requires camera, crop and depth blocks, validated numerically:
      camera.convention          "opencv" (x right, y down, z forward)
      camera.intrinsics          3x3, finite, [0,0,1] last row, fx, fy > 0
      camera.world_to_camera     4x4, finite, [0,0,0,1] last row, rotation orthonormal with det +1
      camera.image_size          [W, H] positive integers (the image the intrinsics refer to)
      crop.original_to_cond      3x3 affine pixel map original -> preprocessed image, invertible
      depth.convention           "z_depth" | "ray_distance";  depth.units "grid_frame" | "render_frame"
      (render_frame requires canonical_to_render {yaw_deg, center[3], extent>0}: the image-only pose)
    mode "estimated" additionally requires depth.source and camera.source.

Passing this contract proves the file is well-formed and bound to its input. It
does NOT prove the camera, depth or axis conventions are correct. That needs an
audited generator; until one is listed in AUDITED_TARGET_GENERATORS, targets are
usable for mechanism checks only and quality execution is refused.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

GRID_SHAPE = (64, 64, 64)
# Claimed SS grid frame. Its axis mapping is NOT yet verified against upstream voxelisation.
GRID_FRAME = "trellis2_ss64:aabb=[-0.5,0.5]^3:index_order=decoder_dims_2_3_4"
PREPROCESSING_ID = "trellis2@75fbf0183001ed9876c8dbb35de6b68552ee08bd:preprocess_image+get_cond(512)"
MODES = ("gt_oracle", "estimated")
KINDS = ("full_occupancy", "partial_view")
DEPTH_CONVENTIONS = ("z_depth", "ray_distance")

# Generators whose output conventions have been audited end to end. Empty on purpose.
AUDITED_TARGET_GENERATORS: frozenset[tuple[str, str]] = frozenset()

_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class TargetContractError(ValueError):
    pass


@dataclass(frozen=True)
class OccupancyTarget:
    object_id: str
    mode: str
    kind: str
    labels: np.ndarray
    meta: dict

    @property
    def counts(self) -> dict:
        return {
            "occupied": int((self.labels == 1).sum()),
            "free": int((self.labels == 0).sum()),
            "unknown": int((self.labels == -1).sum()),
        }

    @property
    def generator(self) -> tuple[str, str]:
        g = self.meta["generator"]
        return (g["name"], g["commit"])

    @property
    def quality_ready(self) -> bool:
        return self.generator in AUDITED_TARGET_GENERATORS


def _matrix(value, shape: tuple[int, int], name: str) -> np.ndarray:
    try:
        m = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise TargetContractError(f"{name} is not numeric") from e
    if m.shape != shape:
        raise TargetContractError(f"{name} shape {m.shape} != {shape}")
    if not np.isfinite(m).all():
        raise TargetContractError(f"{name} has non-finite entries")
    return m


def _validate_camera(meta: dict, mode: str) -> None:
    cam, crop, depth = meta.get("camera"), meta.get("crop"), meta.get("depth")
    if not all(isinstance(b, dict) for b in (cam, crop, depth)):
        raise TargetContractError("partial_view requires camera, crop and depth blocks")
    if cam.get("convention") != "opencv":
        raise TargetContractError(f"camera.convention must be 'opencv', got {cam.get('convention')!r}")
    k = _matrix(cam.get("intrinsics"), (3, 3), "camera.intrinsics")
    if not np.allclose(k[2], [0, 0, 1]) or k[0, 0] <= 0 or k[1, 1] <= 0 or abs(k[1, 0]) > 0:
        raise TargetContractError("camera.intrinsics must be upper-triangular with fx, fy > 0 and last row [0,0,1]")
    w2c = _matrix(cam.get("world_to_camera"), (4, 4), "camera.world_to_camera")
    if not np.allclose(w2c[3], [0, 0, 0, 1]):
        raise TargetContractError("camera.world_to_camera last row must be [0,0,0,1]")
    rot = w2c[:3, :3]
    if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rot), 1.0, atol=1e-5):
        raise TargetContractError("camera.world_to_camera rotation must be orthonormal with det +1")
    size = cam.get("image_size")
    if (not isinstance(size, list) or len(size) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in size)):
        raise TargetContractError("camera.image_size must be [W, H] positive integers")
    a = _matrix(crop.get("original_to_cond"), (3, 3), "crop.original_to_cond")
    if not np.allclose(a[2], [0, 0, 1]) or abs(np.linalg.det(a)) < 1e-12:
        raise TargetContractError("crop.original_to_cond must be an invertible affine map with last row [0,0,1]")
    if depth.get("convention") not in DEPTH_CONVENTIONS:
        raise TargetContractError(f"depth.convention must be one of {DEPTH_CONVENTIONS}")
    if depth.get("units") not in ("grid_frame", "render_frame"):
        raise TargetContractError("depth.units must be 'grid_frame' or 'render_frame'")
    if depth.get("units") == "render_frame":
        c2r = meta.get("canonical_to_render")
        if not isinstance(c2r, dict):
            raise TargetContractError("render_frame depth requires canonical_to_render {yaw_deg, center, extent}")
        center = _matrix([c2r.get("center")], (1, 3), "canonical_to_render.center")
        yaw, extent = c2r.get("yaw_deg"), c2r.get("extent")
        if not (isinstance(yaw, (int, float)) and np.isfinite(yaw) and isinstance(extent, (int, float))
                and np.isfinite(extent) and extent > 0 and center.size == 3):
            raise TargetContractError("canonical_to_render needs finite yaw_deg and extent > 0")
    if mode == "estimated" and not (depth.get("source") and cam.get("source")):
        raise TargetContractError("estimated partial_view requires depth.source and camera.source")


def validate_target(labels: np.ndarray, meta: dict, expected_object_id: str,
                    expected_image_sha256: str) -> OccupancyTarget:
    if not isinstance(labels, np.ndarray) or labels.dtype != np.int8:
        raise TargetContractError(f"labels must be an int8 ndarray, got {getattr(labels, 'dtype', type(labels))}")
    if labels.shape != GRID_SHAPE:
        raise TargetContractError(f"labels shape {labels.shape} != {GRID_SHAPE}")
    bad = np.setdiff1d(np.unique(labels), np.array([-1, 0, 1], dtype=np.int8))
    if bad.size:
        raise TargetContractError(f"labels contain values outside {{-1,0,1}}: {bad.tolist()}")
    if not (labels == 1).any():
        raise TargetContractError("target has no occupied voxels")
    if not (labels == 0).any():
        raise TargetContractError("target has no free voxels")
    if not isinstance(meta, dict):
        raise TargetContractError("meta must be a JSON object")
    if meta.get("object_id") != expected_object_id:
        raise TargetContractError(f"meta.object_id {meta.get('object_id')!r} != manifest {expected_object_id!r}")
    if meta.get("image_sha256") != expected_image_sha256:
        raise TargetContractError("meta.image_sha256 does not match the manifest image")
    mode, kind = meta.get("mode"), meta.get("kind")
    if mode not in MODES:
        raise TargetContractError(f"meta.mode must be one of {MODES}, got {mode!r}")
    if kind not in KINDS:
        raise TargetContractError(f"meta.kind must be one of {KINDS}, got {kind!r}")
    if meta.get("grid_frame") != GRID_FRAME:
        raise TargetContractError(f"meta.grid_frame must be {GRID_FRAME!r}")
    if meta.get("preprocessing") != PREPROCESSING_ID:
        raise TargetContractError(f"meta.preprocessing must be {PREPROCESSING_ID!r}")
    gen = meta.get("generator")
    if not (isinstance(gen, dict) and gen.get("name") and _HEX40.fullmatch(str(gen.get("commit", "")))):
        raise TargetContractError("meta.generator must be {name, commit (40-hex)}")

    if kind == "full_occupancy":
        if mode != "gt_oracle":
            raise TargetContractError("full_occupancy targets must be gt_oracle")
        if (labels == -1).any():
            raise TargetContractError("full_occupancy targets must not contain unknown voxels")
        if not _HEX64.fullmatch(str(meta.get("gt_source_sha256", ""))) or not meta.get("voxelizer"):
            raise TargetContractError("full_occupancy requires gt_source_sha256 (64-hex) and voxelizer")
    else:
        _validate_camera(meta, mode)
    return OccupancyTarget(expected_object_id, mode, kind, labels, meta)


def load_target(path: Path, expected_object_id: str, expected_image_sha256: str) -> OccupancyTarget:
    try:
        with np.load(path, allow_pickle=False) as data:
            labels = data["labels"]
            meta = json.loads(str(data["meta"]))
    except (OSError, KeyError, ValueError) as e:
        raise TargetContractError(f"unreadable target {path}: {e}") from e
    return validate_target(labels, meta, expected_object_id, expected_image_sha256)


class MaskedOccupancyBCE:
    """BCE-with-logits on labelled voxels only; unknown voxels carry no loss.

    Occupied and free terms are averaged separately and summed, so a large free
    region cannot drown the occupied term.
    """

    def __init__(self, target: OccupancyTarget, device: torch.device | str = "cpu",
                 w_occupied: float = 1.0, w_free: float = 1.0):
        labels = torch.from_numpy(target.labels.astype(np.int64)).to(device)
        self.occ = (labels == 1)[None, None]
        self.free = (labels == 0)[None, None]
        self.w_occupied = w_occupied
        self.w_free = w_free

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.shape[-3:] != GRID_SHAPE or logits.shape[1] != 1:
            raise TargetContractError(f"decoder logits shape {tuple(logits.shape)} incompatible with {GRID_SHAPE}")
        logits = logits.float()
        occ = logits[self.occ.expand_as(logits)]
        free = logits[self.free.expand_as(logits)]
        occ_loss = F.binary_cross_entropy_with_logits(occ, torch.ones_like(occ))
        free_loss = F.binary_cross_entropy_with_logits(free, torch.zeros_like(free))
        return self.w_occupied * occ_loss + self.w_free * free_loss
