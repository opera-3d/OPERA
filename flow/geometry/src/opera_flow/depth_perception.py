"""Depth-perception target extraction: frozen Depth Anything V2 (ViT-L) DPT path_3 features.

This reproduces the ORIGINAL OPERA depth target location and DAV2-side
preprocessing, read from source (docs/DEPTH_FIRST.md):
    Projects/RQ2/src/train_era3d_perceptual_v5.py:89-127 and
    Projects/RQ2/src/train_perceptual_v5.py:73-97 (identical extractor), i.e.
    hook on depth_head.scratch.refinenet3  (= path_3, DAV2 dpt.py:142)
    RGB resized to 518x518 with PIL BILINEAR, /255, ImageNet mean/std
    -> path_3 [1, 256, 74, 74] -> adaptive_avg_pool2d -> [1, 256, 64, 64] float32

What changes for OPERA-Flow is only the image fed in: the SHARED input image is
the stock TRELLIS.2 preprocessed image (trellis2_image_to_3d.py:127-162, square
alpha-bbox crop, RGB premultiplied on black), the same image whose 512 resize
conditions DINOv3. The DAV2 resize to 518 happens afterwards.

The features are a frozen perception TARGET for a future time-conditioned
Flow-GPAM. They are not a depth map, not metric, and nothing here back-projects
them into 3D. Old U-Net GPAM weights are not used and do not transfer to a DiT.

Execution status: NOT EXECUTED. No DAV2 source or weights are on this Mac;
the pinned resources were verified read-only on the cluster (2026-10-03).
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .provenance import sha256_file

# --- Source pin: github.com/DepthAnything/Depth-Anything-V2 -------------------
DAV2_SOURCE_REPO = "https://github.com/DepthAnything/Depth-Anything-V2.git"
DAV2_SOURCE_COMMIT = "a561b849ebae10a6f5ef49e26c83cbbcd36c71bf"
# sha256 of every tracked file under depth_anything_v2/ at that commit (cluster checkout, 2026-10-03).
DAV2_SOURCE_FILES = {
    "depth_anything_v2/dinov2.py": "d22df8d0da44c8525ebed898fd9c33b3acfcda919a84d577cc2a08bfd3d50ac1",
    "depth_anything_v2/dinov2_layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
    "depth_anything_v2/dinov2_layers/attention.py": "0d2410ce8b8b4499a6b0cdab939ae2bceab8971efd8660d999b0f3088f28cbf7",
    "depth_anything_v2/dinov2_layers/block.py": "093266ea08084c7cce7b8ddd779ecfaaa13055735faa8a7d68b5924f385b395b",
    "depth_anything_v2/dinov2_layers/drop_path.py": "949100aac4d9c19c9d65319dbd362886c5d46a72d7586ba4fd500e9f1d51570c",
    "depth_anything_v2/dinov2_layers/layer_scale.py":
        "356817b5d1390737128cbcc03a5333fd3060b73beae478772282ccb851d0ef85",
    "depth_anything_v2/dinov2_layers/mlp.py": "c18c5b3f021408597a473bb710070ec3fb3b39f5a2e42e88ae83ced425a608b5",
    "depth_anything_v2/dinov2_layers/patch_embed.py":
        "b3f82e19926c9cfb63f10136aca5e8a723bde1ad62dae1d04f90d405f9439baf",
    "depth_anything_v2/dinov2_layers/swiglu_ffn.py": "df81d9901240214edc1831ce1b77558dcd6227b29a2f000fc5f546df55d2d09a",
    "depth_anything_v2/dpt.py": "7cc9a29b41d31e1628e5c8b8705e25ae95bc6490f779dbb695297ce2341566f5",
    "depth_anything_v2/util/blocks.py": "351aa24b8af4bef923ebe3bed5e5e8503b08e39bf06ee045d6444a485a2036a8",
    "depth_anything_v2/util/transform.py": "a97df1dbb687457a40c387fdc3482edee7ddc5c142c7d2735ca6235a8ae2885f",
}

# --- Weight pin: huggingface.co/depth-anything/Depth-Anything-V2-Large ---------
# sha256 published (X-Linked-Etag, public repo) at the revision below AND recomputed on the
# cluster file the original OPERA scripts load (DA_V2_CKPT), 2026-10-03.
DAV2_WEIGHTS_REPO = "depth-anything/Depth-Anything-V2-Large"
DAV2_WEIGHTS_REVISION = "cbbb86a30ce19b5684b7a05155dc7e6cbc7685b9"
DAV2_WEIGHTS_FILE = "depth_anything_v2_vitl.pth"
DAV2_WEIGHTS_SHA256 = "a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345"
DAV2_WEIGHTS_SIZE = 1341395338

# --- Feature contract (original OPERA v5 location, reused deliberately) -------
DAV2_MODEL_ARGS = {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]}
HOOK_MODULE = "depth_head.scratch.refinenet3"  # output = path_3 (dpt.py:142)
DAV2_INPUT_SIZE = 518                           # PIL.Image.BILINEAR, square, aspect not preserved
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RAW_SHAPE = (1, 256, 74, 74)                    # 518 / 14 = 37 tokens; layer_2 ConvTranspose x2 -> 74
TARGET_SHAPE = (1, 256, 64, 64)                 # adaptive_avg_pool2d, float32
DEPTH_EXTRACTOR_ID = (
    f"dav2-vitl@{DAV2_SOURCE_COMMIT[:12]}+w{DAV2_WEIGHTS_SHA256[:12]}"
    f":{HOOK_MODULE}:pil-bilinear-{DAV2_INPUT_SIZE}:imagenet-norm:avgpool-64"
)
# The shared input is the stock TRELLIS.2 preprocessed image (see targets.PREPROCESSING_ID).
SHARED_INPUT_ID = "trellis2@75fbf0183001ed9876c8dbb35de6b68552ee08bd:preprocess_image(rgba-alpha)"


class DepthResourceMissing(RuntimeError):
    """A pinned DAV2 source/weight resource is absent or does not match its pin. Nothing was extracted."""


def verify_dav2_source(source_dir: Path) -> dict:
    source_dir = Path(source_dir)
    if not (source_dir / ".git").exists():
        raise DepthResourceMissing(f"DAV2 source checkout not found at {source_dir} "
                                   f"(need {DAV2_SOURCE_REPO} @ {DAV2_SOURCE_COMMIT})")

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(source_dir), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    head = git("rev-parse", "HEAD")
    if head != DAV2_SOURCE_COMMIT:
        raise DepthResourceMissing(f"DAV2 source at {head}, pinned {DAV2_SOURCE_COMMIT}")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise DepthResourceMissing("DAV2 source has tracked modifications")
    for rel, digest in DAV2_SOURCE_FILES.items():
        path = source_dir / rel
        if not path.is_file() or sha256_file(path) != digest:
            raise DepthResourceMissing(f"DAV2 source file {rel} missing or not matching its pinned sha256")
    return {"repo": DAV2_SOURCE_REPO, "commit": head, "dir": str(source_dir), "files_verified": len(DAV2_SOURCE_FILES)}


def verify_dav2_weights(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise DepthResourceMissing(f"DAV2 weights not found at {path} "
                                   f"(need {DAV2_WEIGHTS_REPO}@{DAV2_WEIGHTS_REVISION}/{DAV2_WEIGHTS_FILE})")
    size = path.stat().st_size
    if size != DAV2_WEIGHTS_SIZE:
        raise DepthResourceMissing(f"DAV2 weights size {size} != pinned {DAV2_WEIGHTS_SIZE}")
    digest = sha256_file(path)
    if digest != DAV2_WEIGHTS_SHA256:
        raise DepthResourceMissing(f"DAV2 weights sha256 {digest} != pinned {DAV2_WEIGHTS_SHA256}")
    return {"repo": DAV2_WEIGHTS_REPO, "revision": DAV2_WEIGHTS_REVISION, "file": DAV2_WEIGHTS_FILE,
            "path": str(path), "sha256": digest}


def shared_input_image(rgba):
    """Stock TRELLIS.2 preprocessing, called from the pinned upstream code (no reimplementation).

    Requires RGBA with a real alpha mask, so the upstream rembg branch is never taken.
    Returns the square RGB image (premultiplied on black) that both DINOv3 and DAV2 consume.
    """
    from .upstream import ensure_upstream_importable

    if getattr(rgba, "mode", None) != "RGBA" or bool(np.all(np.asarray(rgba)[:, :, 3] == 255)):
        raise ValueError("shared input must be RGBA with a real alpha mask (rembg is not used)")
    ensure_upstream_importable()
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

    class _NoRembg:  # the alpha branch never touches self; any access is a contract violation
        def __getattr__(self, name):
            raise RuntimeError(f"stock preprocessing tried to use {name!r}; input must carry alpha")

    return Trellis2ImageTo3DPipeline.preprocess_image(_NoRembg(), rgba)


def pixel_sha256(img) -> str:
    """Hash of the exact pixels (mode, size and bytes) fed to the extractor."""
    arr = np.asarray(img)
    h = hashlib.sha256(f"{img.mode}|{arr.shape}|{arr.dtype}|".encode())
    h.update(arr.tobytes())
    return h.hexdigest()


@dataclass
class DepthFeatureTarget:
    features: object                      # torch.Tensor, TARGET_SHAPE, float32, CPU
    provenance: dict = field(default_factory=dict)
    # DAV2's FINAL output for the same pass: relu'd RELATIVE INVERSE depth on the 518x518 grid of the
    # resized shared image (dpt.py:181-184). Affine-ambiguous (unknown scale and shift); never metric.
    relative_inverse_depth: object = None  # torch.Tensor (518, 518) float32, CPU


class DAV2Path3Extractor:
    """Frozen, eval-mode DAV2 ViT-L; returns pooled path_3 features for one shared-input image.

    UNEXECUTED: construct only where the pinned source and weights exist (cluster).
    """

    def __init__(self, source_dir: Path, weights_path: Path, device: str = "cuda"):
        import torch

        self.source = verify_dav2_source(source_dir)
        self.weights = verify_dav2_weights(weights_path)
        root = Path(source_dir).resolve()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        import depth_anything_v2.dpt as dpt  # may be a previously imported module; checked next

        if root not in Path(dpt.__file__).resolve().parents:
            raise DepthResourceMissing(f"depth_anything_v2 imported from {dpt.__file__}, not from {root}")
        model = dpt.DepthAnythingV2(**DAV2_MODEL_ARGS)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model = model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model, self.device, self._feat = model, device, None
        model.depth_head.scratch.refinenet3.register_forward_hook(self._capture)
        self._mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def _capture(self, module, inputs, output):
        self._feat = output if not isinstance(output, (tuple, list)) else output[0]

    def extract(self, shared_rgb, source_image_sha256: str) -> DepthFeatureTarget:
        import torch
        import torch.nn.functional as F
        from PIL import Image

        if getattr(shared_rgb, "mode", None) != "RGB" or shared_rgb.width != shared_rgb.height:
            raise ValueError("expected the square RGB output of shared_input_image()")
        resized = shared_rgb.resize((DAV2_INPUT_SIZE, DAV2_INPUT_SIZE), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        x = (torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device) - self._mean) / self._std
        self._feat = None
        with torch.no_grad():
            depth = self.model(x)
        raw = self._feat
        if raw is None or tuple(raw.shape) != RAW_SHAPE:
            got = None if raw is None else tuple(raw.shape)
            raise RuntimeError(f"path_3 hook produced {got}, expected {RAW_SHAPE}")
        feats = F.adaptive_avg_pool2d(raw.float(), TARGET_SHAPE[-2:]).cpu()
        if not torch.isfinite(feats).all():
            raise FloatingPointError("non-finite DAV2 features")
        depth = depth.float().reshape(DAV2_INPUT_SIZE, DAV2_INPUT_SIZE).cpu()
        if not torch.isfinite(depth).all():
            raise FloatingPointError("non-finite DAV2 depth")
        return DepthFeatureTarget(feats, {
            "extractor_id": DEPTH_EXTRACTOR_ID,
            "shared_input_id": SHARED_INPUT_ID,
            "source_image_sha256": source_image_sha256,
            "shared_input_pixel_sha256": pixel_sha256(shared_rgb),
            "dav2_source": self.source,
            "dav2_weights": self.weights,
            "torch": torch.__version__,
            "device": str(self.device),
            "shape": list(feats.shape),
            "depth": {"kind": "relative inverse depth (affine-invariant, NOT metric)",
                      "grid": f"{DAV2_INPUT_SIZE}x{DAV2_INPUT_SIZE} PIL-bilinear resize of the shared input",
                      "source": "DepthAnythingV2.forward output (dpt.py:181-184)"},
        }, depth)
