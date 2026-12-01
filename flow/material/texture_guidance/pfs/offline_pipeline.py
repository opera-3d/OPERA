"""Offline loading of the pinned TRELLIS.2 pipeline for the data build and the head trainer (no image preprocessing by rembg).

Two properties of the snapshot's pipeline.json need handling on offline GPU nodes:
  * rembg: pipeline.json names the gated briaai/RMBG-2.0, absent from an offline cache, so Trellis2ImageTo3DPipeline.from_pretrained would
    fail. The build and the trainer never remove a background (the inputs are RGBA with a real alpha), so the rembg class is replaced
    by a stub that raises if it is ever called.
  * devices: pipeline.json sets low_vram=True, under which pipeline.cuda() moves NO model (they stay on the CPU), but the build and the
    trainer call the texture decoder, the texture flow and the shape decoder directly on CUDA tensors.
    `keep` set (trainer): only those models are kept, low_vram is set to False and pipeline.cuda() places them.
    `tex_dec_cuda` (build, views stage): the texture decoder is moved to CUDA after from_pretrained; low_vram stays True.
Weights and pins are unchanged (the build and the trainer pin the checkpoint FILE shas and the DINOv3 state sha).

DINOv3 source (`redirect_cond`): pipeline.json names the hub repo facebook/dinov3-vitl16-pretrain-lvd1689m. On a cluster where only the
identified local conversion exists (the conditioning the DEV32 generation used: opera_flow.generate, cond_kind local_conversion), env
TRELLIS2_COND_PATH points the extractor at that directory; its files are verified by opera_flow.inventory.verify_conditioning
(weights sha256 = the official file). Only that one model name is replaced; any other name is an error.
"""
from __future__ import annotations

import os

import trellis2.pipelines.rembg as _rembg
from trellis2.pipelines import Trellis2ImageTo3DPipeline


class _NoRembg:
    def __init__(self, *args, **kw):
        pass

    def to(self, device):
        pass

    def cuda(self):
        pass

    def cpu(self):
        pass

    def __call__(self, image):
        raise RuntimeError("rembg called: the data build / trainer do not remove backgrounds")


PINNED_COND_NAME = "facebook/dinov3-vitl16-pretrain-lvd1689m"


def redirect_cond(cond_path=None):
    """Point the pipeline's DinoV3FeatureExtractor at the local conversion (TRELLIS2_COND_PATH); returns the verification record or None."""
    cond_path = cond_path or os.environ.get("TRELLIS2_COND_PATH")
    if not cond_path:
        return None
    import sys
    from pathlib import Path
    src = str(Path(__file__).resolve().parents[2] / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from opera_flow.inventory import verify_conditioning
    rec = verify_conditioning("local_conversion", Path(cond_path))
    if not rec.get("weights_sha256_equals_official"):
        raise SystemExit(f"TRELLIS2_COND_PATH {cond_path}: weights differ from the official DINOv3 file")
    import trellis2.modules.image_feature_extractor as ife
    cls = ife.DinoV3FeatureExtractor
    if not getattr(cls, "_opera_redirected", False):
        orig = cls.__init__

        def init(self, model_name, *a, **kw):
            if model_name != PINNED_COND_NAME:
                raise SystemExit(f"DINOv3 redirect: unexpected model name {model_name!r}")
            orig(self, str(cond_path), *a, **kw)
        cls.__init__ = init
        cls._opera_redirected = True
    return rec


def load_pipeline(snapshot, keep: set | None = None, tex_dec_cuda: bool = False):
    _rembg.BiRefNet = _NoRembg
    redirect_cond()
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(str(snapshot))
    if keep is not None:
        for k in [k for k in pipe.models if k not in keep]:
            del pipe.models[k]
        pipe.low_vram = False
    if tex_dec_cuda:
        pipe.models["tex_slat_decoder"].cuda()
    return pipe
