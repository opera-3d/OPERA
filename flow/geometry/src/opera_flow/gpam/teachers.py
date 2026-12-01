"""Frozen spatial teachers for the spatial-teacher campaign (docs/SPATIAL_TEACHER_FOLLOWUP.md sec. 10.3-10.5).

Every teacher is called with the FULL known-camera input (RGBA, 1024^2, declared camera: FoV 45, centred principal
point) and the stock TRELLIS.2 crop box b (the square crop whose 512 resize conditions DINOv3). All outputs are
delivered on grids over that crop. The crop stage asserts that premultiply(crop) equals the upstream
preprocess_image output pixel for pixel.

MoGe-2 (the active teacher, docs/MOGE_INTERVENTION_PLANNING.md sec. 2) runs on the FULL image with fov_x = 45 and the
true centred principal point; nothing is approximated by a centred camera on the off-centre crop. Its full-resolution
camera z / mask are mapped to the crop grids EXACTLY: cell (v, u) of a G-grid covers original pixels
[x0 + u w, x0 + (u+1) w) x [y0 + v w, y0 + (v+1) w), w = (x1 - x0)/G (crop_cells); means are over valid pixels of
that footprint; centre samples are at (x0 + (u + 1/2) w, y0 + (v + 1/2) w); features are bilinearly sampled at the
centres. Points are z K_G^-1 [u+1/2, v+1/2, 1] with K_G = geometry.crop_intrinsics(b, G); normals are DERIVED later
from (registered) z by one common operator (outcome_space), never transported from the MoGe normal head (saved for
the record only).
DAV2 keeps its historical crop contract (no camera model). VGGT (deprioritised, not launched) still uses the crop
and must receive the same full-image treatment before any use.

  teacher  image fed                                          feature tensor (frozen; then adaptive_avg_pool -> 64)
  dav2     premultiplied crop, PIL-bilinear 518 (existing      depth_head.scratch.refinenet3 (path_3) [256, 74, 74]
           DAV2Path3Extractor, unchanged)
  moge2    FULL 1024^2 input premultiplied on black, fov_x 45  neck output level 1 (2 x base tokens: 120 x 120 over
           (true camera); infer(), resolution level 9          the full image) sampled at the 64 crop-cell centres
  vggt     crop composited on WHITE (its own loader's RGBA     depth_head.scratch.refinenet3 (path_3) [256, 74, 74],
           rule), bicubic 518, S = 1, bf16 autocast            S = 1 so the "world" frame is the camera frame

Validity (fixed per teacher, declared before any extraction):
  alpha    fraction of crop pixels with alpha > 127, per 64-grid cell (adaptive_avg_pool of the crop mask)
  dav2     no teacher mask (all valid)
  moge2    infer() mask (sigmoid > 0.5 and depth > 0), fraction per 64-grid cell
  vggt     depth_conf >= tau_vggt, fraction per cell; tau_vggt = the 10th percentile of depth_conf over alpha
           pixels of TRAIN views only, frozen in the normalisation file (teacher_data.py --stage norm)
  label    cell labelled iff alpha fraction >= 0.5 AND teacher fraction >= 0.5; everything else is UNKNOWN
Depth for geometry targets: camera z on the 518 grid of the crop (moge2: metric-scaled infer depth; vggt: S=1 depth
head output), NaN where the teacher is invalid. dav2 keeps its relative inverse depth (existing registration).
MoGe-2 assumes a centred principal point; the crop's is not centred. Depth is affine-registered to the B0 z-buffer
before use, which absorbs scale and shift but not this approximation (recorded).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import known_camera as kc
from ..provenance import sha256_file

TEACHERS = ("dav2", "moge2", "vggt")
GRID = 64
IN_RES = 518
ALPHA_MIN_FRAC = 0.5
TEACHER_MIN_FRAC = 0.5
VGGT_TAU_QUANTILE = 0.10

MOGE_PIN = {"repo": "https://github.com/microsoft/MoGe.git", "commit": "07444410f1e33f402353b99d6ccd26bd31e469e8",
            "hf_repo": "Ruicheng/moge-2-vitl-normal", "hf_revision": "cb0e8bbd6b1e243589717c78e750b1ba4c093acf",
            "file": "model.pt", "size": 1323815904,
            "sha256": "280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01",
            "utils3d": "git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183"}
VGGT_PIN = {"repo": "https://github.com/facebookresearch/vggt.git",
            "commit": "a288dd0f14786c93483e45524328726ab7b1b4ce",
            "hf_repo": "facebook/VGGT-1B", "hf_revision": "860abec7937da0a4c03c41d3c269c366e82abdf9",
            "file": "model.safetensors", "size": 5026367224,
            "sha256": "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e",
            "license": "CC-BY-NC-4.0 (research use)"}
MOGE_RESOLUTION_LEVEL = 9
MOGE_NECK_LEVEL = 1
HOOK_DPT = "depth_head.scratch.refinenet3"


class TeacherResourceError(RuntimeError):
    """A pinned teacher source/checkpoint is absent or does not match its pin. Nothing was extracted."""


# ------------------------------------------------------------------ input contract (pure; tested on CPU)


def premultiply(crop_rgba: np.ndarray) -> np.ndarray:
    """The stock preprocess_image tail (trellis2_image_to_3d.py:159-161) on an already-cropped RGBA uint8 array."""
    out = crop_rgba.astype(np.float32) / 255
    out = out[:, :, :3] * out[:, :, 3:4]
    return (out * 255).astype(np.uint8)


def white_composite(crop_rgba: np.ndarray) -> np.ndarray:
    """VGGT load_and_preprocess_images RGBA rule: alpha-composite onto opaque white, then RGB."""
    from PIL import Image

    bg = Image.new("RGBA", (crop_rgba.shape[1], crop_rgba.shape[0]), (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, Image.fromarray(crop_rgba, "RGBA")).convert("RGB"))


def frac_pool(mask: np.ndarray, grid: int = GRID) -> np.ndarray:
    """Fraction of True pixels per grid cell (adaptive average pooling, as the feature maps are pooled)."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))[None, None]
    return F.adaptive_avg_pool2d(t, (grid, grid))[0, 0].numpy()


def alpha_frac64(full_rgba: np.ndarray, box) -> np.ndarray:
    """Fraction of each 64 crop cell's footprint covered by alpha > 127 (exact footprint, as every teacher map)."""
    m = full_rgba[:, :, 3] > 127
    return cell_mean(np.ones(m.shape, np.float32), m, box, GRID)[1]


def teacher_frac64(teacher: str, valid: np.ndarray | None, tau: float | None = None) -> np.ndarray:
    """Teacher validity fraction per 64-cell. valid: None (dav2), moge2 frac64 array, or vggt conf518."""
    if teacher == "dav2":
        return np.ones((GRID, GRID), np.float32)
    if teacher == "moge2":
        return np.asarray(valid, np.float32)
    if teacher == "vggt":
        if tau is None:
            raise ValueError("vggt validity needs the frozen tau")
        return frac_pool(np.asarray(valid, np.float32) >= tau)
    raise ValueError(f"unknown teacher {teacher}")


def crop_cells(box, shape: tuple[int, int], grid: int) -> tuple[np.ndarray, np.ndarray]:
    """For every original pixel inside the crop footprint: (flat pixel index, flat cell index v*G+u). Pixels of the
    image outside the box are excluded; parts of the box outside the image simply have no pixels."""
    x0, y0, x1, y1 = box
    h, w = shape
    ys, xs = np.arange(max(y0, 0), min(y1, h)), np.arange(max(x0, 0), min(x1, w))
    cv = np.floor((ys - y0) * grid / (y1 - y0)).astype(np.int64)
    cu = np.floor((xs - x0) * grid / (x1 - x0)).astype(np.int64)
    pix = (ys[:, None] * w + xs[None, :]).ravel()
    cell = (cv[:, None] * grid + cu[None, :]).ravel()
    return pix, cell


def cell_mean(values: np.ndarray, valid: np.ndarray, box, grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Masked mean of a full-resolution map over each crop cell's footprint, and the valid fraction of the FULL
    footprint area (pixels outside the image count as invalid). Returns (mean [G,G] NaN where no valid pixel,
    frac [G,G])."""
    pix, cell = crop_cells(box, values.shape, grid)
    vv = np.asarray(valid, bool).ravel()[pix]
    x = np.asarray(values, np.float64).ravel()[pix]
    n_ok = np.bincount(cell[vv], minlength=grid * grid)
    s = np.bincount(cell[vv], weights=x[vv], minlength=grid * grid)
    area = ((box[2] - box[0]) / grid) * ((box[3] - box[1]) / grid)
    mean = np.where(n_ok > 0, s / np.maximum(n_ok, 1), np.nan).reshape(grid, grid)
    return mean.astype(np.float32), (n_ok / area).reshape(grid, grid).astype(np.float32)


def centre_xy(box, grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Original-image pixel coordinates (continuous; pixel i spans [i, i+1)) of the crop-cell centres."""
    x0, y0, x1, y1 = box
    return (x0 + (np.arange(grid) + 0.5) * (x1 - x0) / grid, y0 + (np.arange(grid) + 0.5) * (y1 - y0) / grid)


def centre_sample(values: np.ndarray, box, grid: int, fill=np.nan) -> np.ndarray:
    """Nearest sample of a full-resolution map at the crop-cell centres (fill outside the image)."""
    cx, cy = centre_xy(box, grid)
    ix, iy = np.floor(cx).astype(np.int64), np.floor(cy).astype(np.int64)
    h, w = values.shape[:2]
    ok = (iy[:, None] >= 0) & (iy[:, None] < h) & (ix[None, :] >= 0) & (ix[None, :] < w)
    out = np.full((grid, grid) + values.shape[2:], fill, dtype=np.float32)
    out[ok] = np.asarray(values)[np.clip(iy, 0, h - 1)[:, None], np.clip(ix, 0, w - 1)[None, :]][ok]
    return out


def feature_at_centres(feat, box, image_hw: tuple[int, int], grid: int = GRID):
    """Bilinear sample of a feature map covering the WHOLE image [1, C, h, w] at the crop-cell centres.
    align_corners=False: normalised x = 2 * px / W - 1 with px the continuous pixel coordinate."""
    import torch
    import torch.nn.functional as F

    cx, cy = centre_xy(box, grid)
    H, W = image_hw
    gx = torch.as_tensor(2 * cx / W - 1, dtype=torch.float32)
    gy = torch.as_tensor(2 * cy / H - 1, dtype=torch.float32)
    g = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], -1)[None].to(feat.device)   # [1, G, G, 2] (x, y)
    return F.grid_sample(feat.float(), g, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def label_mask(alpha_f: np.ndarray, teacher_f: np.ndarray) -> np.ndarray:
    return (np.asarray(alpha_f) >= ALPHA_MIN_FRAC) & (np.asarray(teacher_f) >= TEACHER_MIN_FRAC)


# ------------------------------------------------------------------ pins


def verify_git_source(src: Path, pin: dict) -> dict:
    src = Path(src)
    if not (src / ".git").exists():
        raise TeacherResourceError(f"source checkout missing at {src} (need {pin['repo']} @ {pin['commit']})")

    def git(*a):
        return subprocess.run(["git", "-C", str(src), *a], check=True, capture_output=True, text=True).stdout.strip()

    head = git("rev-parse", "HEAD")
    if head != pin["commit"]:
        raise TeacherResourceError(f"{src} at {head}, pinned {pin['commit']}")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise TeacherResourceError(f"{src} has tracked modifications")
    return {"repo": pin["repo"], "commit": head, "dir": str(src)}


def verify_checkpoint(path: Path, pin: dict) -> dict:
    path = Path(path)
    if not path.is_file():
        raise TeacherResourceError(f"checkpoint missing at {path}")
    if path.stat().st_size != pin["size"]:
        raise TeacherResourceError(f"{path} size {path.stat().st_size} != pinned {pin['size']}")
    h = sha256_file(path)
    if h != pin["sha256"]:
        raise TeacherResourceError(f"{path} sha256 {h} != pinned {pin['sha256']}")
    return {"hf_repo": pin["hf_repo"], "hf_revision": pin["hf_revision"], "file": pin["file"], "path": str(path),
            "sha256": h}


def _import_from(src: Path, module: str):
    import importlib
    import sys

    root = Path(src).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    mod = importlib.import_module(module)
    if root not in Path(mod.__file__).resolve().parents:
        raise TeacherResourceError(f"{module} imported from {mod.__file__}, not from {root}")
    return mod


# ------------------------------------------------------------------ extractors (GPU; cluster only)


@dataclass
class TeacherOutput:
    feat64: np.ndarray                 # [C, 64, 64] float32
    valid: np.ndarray | None           # moge2: frac64 [64,64]; vggt: conf518 [518,518]; dav2: None
    depth518: np.ndarray               # moge2/vggt: camera z (NaN invalid); dav2: relative inverse depth
    meta: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)  # moge2: z64, depth1024, mask1024, normal1024 (saved by extract)


def _pool64(feat):
    import torch.nn.functional as F

    f = F.adaptive_avg_pool2d(feat.float(), (GRID, GRID))[0].cpu().numpy()
    if not np.isfinite(f).all():
        raise FloatingPointError("non-finite teacher features")
    return f


class DAV2Teacher:
    name = "dav2"

    def __init__(self, source: Path, weights: Path, device="cuda"):
        from ..depth_perception import DAV2Path3Extractor

        self.ex = DAV2Path3Extractor(source, weights, device)
        self.provenance = {"source": self.ex.source, "weights": self.ex.weights, "hook": HOOK_DPT}

    def __call__(self, full_rgba: np.ndarray, box) -> TeacherOutput:
        from PIL import Image

        crop_rgba = np.asarray(Image.fromarray(full_rgba, "RGBA").crop(tuple(box)))
        shared = Image.fromarray(premultiply(crop_rgba), "RGB")
        out = self.ex.extract(shared, "crop")
        return TeacherOutput(out.features[0].numpy().astype(np.float32), None,
                             out.relative_inverse_depth.numpy().astype(np.float32),
                             {"input": "premultiplied crop, PIL bilinear 518", "raw_shape": [256, 74, 74]})


class MoGe2Teacher:
    name = "moge2"

    def __init__(self, source: Path, ckpt: Path, device="cuda"):
        import torch

        self.provenance = {"source": verify_git_source(source, MOGE_PIN),
                           "checkpoint": verify_checkpoint(ckpt, MOGE_PIN)}
        v2 = _import_from(source, "moge.model.v2")
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        model = v2.MoGeModel(**ck["model_config"])
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)   # upstream loads with strict=False
        if missing or unexpected:
            raise TeacherResourceError(f"MoGe-2 state mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
        self.model = model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device, self._neck = device, None
        self.model.neck.register_forward_hook(lambda m, i, o: setattr(self, "_neck", o))
        self.provenance.update({"model_config": ck["model_config"], "neck_level": MOGE_NECK_LEVEL,
                                "resolution_level": MOGE_RESOLUTION_LEVEL})

    def __call__(self, full_rgba: np.ndarray, box) -> TeacherOutput:
        import torch

        if full_rgba.shape[:2] != (kc.RESOLUTION, kc.RESOLUTION) or full_rgba.shape[2] != 4:
            raise ValueError(f"MoGe-2 needs the full {kc.RESOLUTION}^2 RGBA input, got {full_rgba.shape}")
        x = torch.from_numpy(premultiply(full_rgba).astype(np.float32) / 255).permute(2, 0, 1).to(self.device)
        self._neck = None
        out = self.model.infer(x, resolution_level=MOGE_RESOLUTION_LEVEL, fov_x=kc.FOV_DEG, use_fp16=True,
                               force_projection=True, apply_mask=True)
        neck = self._neck
        if not isinstance(neck, (list, tuple)) or len(neck) <= MOGE_NECK_LEVEL:
            raise RuntimeError(f"MoGe neck hook produced {type(neck)}")
        lvl = neck[MOGE_NECK_LEVEL]
        mask = out["mask"].cpu().numpy().astype(bool)
        depth = out["depth"].float().cpu().numpy()
        mask &= np.isfinite(depth) & (depth > 0)
        depth = np.where(mask, depth, np.nan).astype(np.float32)
        z64, frac64 = cell_mean(depth, mask, box, GRID)
        feat = feature_at_centres(lvl, box, depth.shape, GRID).cpu().numpy()
        if not np.isfinite(feat).all():
            raise FloatingPointError("non-finite MoGe features")
        fx_est = float(out["intrinsics"][0, 0]) * depth.shape[1]
        extra = {"z64": z64, "depth518": centre_sample(depth, box, 518), "depth1024": depth, "mask1024": mask,
                 "normal1024": out["normal"].float().cpu().numpy().astype(np.float16)}
        return TeacherOutput(feat.astype(np.float32), frac64, extra["depth518"],
                             {"input": "full 1024^2 known-camera image premultiplied on black, fov_x 45",
                              "neck_level_shape": list(lvl.shape[1:]), "mask_fraction": float(mask.mean()),
                              "fx_used_px": fx_est, "fx_declared_px": float(kc.intrinsics()[0, 0])}, extra)


class VGGTTeacher:
    name = "vggt"

    def __init__(self, source: Path, ckpt: Path, device="cuda"):
        import torch
        from safetensors.torch import load_file

        self.provenance = {"source": verify_git_source(source, VGGT_PIN),
                           "checkpoint": verify_checkpoint(ckpt, VGGT_PIN), "hook": HOOK_DPT, "S": 1}
        mod = _import_from(source, "vggt.models.vggt")
        model = mod.VGGT()
        model.load_state_dict(load_file(str(ckpt)), strict=True)
        self.model = model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device, self._feat = device, None
        self.model.depth_head.scratch.refinenet3.register_forward_hook(lambda m, i, o: setattr(self, "_feat", o))
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    def __call__(self, full_rgba: np.ndarray, box) -> TeacherOutput:
        import torch
        from PIL import Image

        crop_rgba = np.asarray(Image.fromarray(full_rgba, "RGBA").crop(tuple(box)))
        img = Image.fromarray(white_composite(crop_rgba), "RGB").resize((IN_RES, IN_RES), Image.Resampling.BICUBIC)
        x = torch.from_numpy(np.asarray(img, np.float32) / 255).permute(2, 0, 1)[None].to(self.device)  # [S=1,3,H,W]
        self._feat = None
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=self.dtype):
            pred = self.model(x)
        feat = self._feat
        if feat is None or tuple(feat.shape[-3:]) != (256, 74, 74):
            raise RuntimeError(f"VGGT path_3 hook produced {None if feat is None else tuple(feat.shape)}")
        depth = pred["depth"].float().reshape(IN_RES, IN_RES).cpu().numpy()
        conf = pred["depth_conf"].float().reshape(IN_RES, IN_RES).cpu().numpy()
        if not (np.isfinite(depth).all() and np.isfinite(conf).all()):
            raise FloatingPointError("non-finite VGGT depth/conf")
        return TeacherOutput(_pool64(feat[-1:]), conf.astype(np.float32), np.where(depth > 0, depth, np.nan),
                             {"input": "crop composited on white, bicubic 518, S=1", "raw_shape": [256, 74, 74],
                              "conf_median": float(np.median(conf))})


def build_teacher(name: str, source: Path, ckpt: Path, device="cuda"):
    return {"dav2": DAV2Teacher, "moge2": MoGe2Teacher, "vggt": VGGTTeacher}[name](source, ckpt, device)
