"""Offline loading of the TRELLIS.2 pipeline and the input crop box (extract of opera3d/baseline_gso30.py, unchanged).

Importing this module substitutes the pipeline's default background-removal model (briaai/RMBG-2.0, gated) with a cached
BiRefNet so that Trellis2ImageTo3DPipeline.from_pretrained works on offline nodes. The inputs are RGBA, so
preprocess_image uses their alpha and never calls the model; it only fills the slot. Import it before building the
pipeline.
"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.environ.get('TRELLIS2_ROOT') or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', 'third_party', 'TRELLIS.2'))
from trellis2.pipelines import rembg  # noqa: E402


class _CachedBiRefNet(rembg.BiRefNet):
    """briaai/RMBG-2.0 (pipeline default) is gated and not cached; GPU nodes are offline. The inputs are
    RGBA, so preprocess_image uses their alpha and never calls rembg; the cached BiRefNet only fills the slot."""

    def __init__(self, model_name=None):
        super().__init__('ZhengPeng7/BiRefNet')


rembg.BiRefNet = _CachedBiRefNet


def crop_box(image: Image.Image):
    """Square crop that Trellis2ImageTo3DPipeline.preprocess_image applies to an RGBA input."""
    alpha = np.array(image)[:, :, 3]
    ys, xs = np.nonzero(alpha > 0.8 * 255)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    size = max(x1 - x0, y1 - y0)
    return [float(cx - size // 2), float(cy - size // 2), float(cx + size // 2), float(cy + size // 2)]

