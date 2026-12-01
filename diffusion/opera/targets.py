"""Perceptual target extraction (OPERA, Appendix "Perceptual Target Extraction").

Each target is computed ONCE per input image, from the preprocessed input, by a frozen perception
model. None of these weights are bundled; see README.md for the official sources and set the paths
in assets.example.json.

    depth          DepthAnything-V2 ViT-L: hook the depth head's refinenet3 stage of a 518x518
                   ImageNet-normalised forward, adaptive-average-pool to 64x64 -> [1, 256, 64, 64]
    spatial DINO   DINOv3 ViT-L/16 (LVD-1689M): final-block PATCH tokens of a 512x512
                   ImageNet-normalised forward, reshaped to the 32x32 grid, no CLS and no storage
                   tokens, no pooling -> [1, 1024, 32, 32]
    Caption-T5     a caption of the input image -> T5-base encoder -> mean over the token sequence
                   -> L2-normalise -> [768]

The caption used in the reported runs is produced by a vision-language model from the input's front
view (greedy decoding, one fixed prompt; see README.md). Captioning is not reimplemented here: pass
the caption text, or a precomputed embedding, to t5_target().
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DAV2_INPUT_RES = 518
DAV2_TARGET_RES = 64
DAV2_DIM = 256

DINOV3_INPUT_RES = 512
DINOV3_PATCH = 16
DINOV3_RES = 32          # 512 / 16
DINOV3_DIM = 1024

T5_DIM = 768
T5_MAX_LENGTH = 512


def _normalise(x: torch.Tensor, device: str) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


class DepthTarget:
    """DepthAnything-V2 ViT-L refinenet3 activations, pooled to 64x64.

    depth_anything_v2_repo must be the official repository (importable as depth_anything_v2), and
    checkpoint the official depth_anything_v2_vitl.pth.
    """

    def __init__(self, checkpoint: str, repo_path: str, device: str = "cuda"):
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        from depth_anything_v2.dpt import DepthAnythingV2
        self.model = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.model = self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self._feat = None
        self.model.depth_head.scratch.refinenet3.register_forward_hook(
            lambda m, i, o: setattr(self, "_feat", o if isinstance(o, torch.Tensor) else o[0]))
        self.device = device

    @torch.no_grad()
    def __call__(self, img: Image.Image) -> torch.Tensor:
        arr = np.array(img.resize((DAV2_INPUT_RES, DAV2_INPUT_RES), Image.BILINEAR), dtype=np.float32) / 255.0
        inp = _normalise(torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device), self.device)
        self.model(inp)
        return F.adaptive_avg_pool2d(self._feat.float(), (DAV2_TARGET_RES, DAV2_TARGET_RES))


class SpatialDinoTarget:
    """DINOv3 ViT-L/16 final-block patch tokens as a [1, 1024, 32, 32] grid.

    dinov3_repo must be the official repository; weights the official
    dinov3_vitl16_pretrain_lvd1689m checkpoint. The 512-pixel input is what makes the patch grid
    32x32 and match the mapping head's output resolution.
    """

    def __init__(self, weights: str, repo_path: str, device: str = "cuda"):
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        from dinov3.hub.backbones import dinov3_vitl16
        m = dinov3_vitl16(pretrained=True, weights=weights)
        assert m.embed_dim == DINOV3_DIM and m.patch_size == DINOV3_PATCH
        assert DINOV3_INPUT_RES // DINOV3_PATCH == DINOV3_RES
        self.model = m.to(device).eval().requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def __call__(self, img: Image.Image) -> torch.Tensor:
        p = img.convert("RGB").resize((DINOV3_INPUT_RES, DINOV3_INPUT_RES), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(p, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        f = self.model.get_intermediate_layers(_normalise(x, self.device), n=1, reshape=True,
                                               return_class_token=False)[0]
        assert f.shape[1:] == (DINOV3_DIM, DINOV3_RES, DINOV3_RES), f.shape
        return f


@torch.no_grad()
def t5_target(caption: str, model_id: str = "google-t5/t5-base", device: str = "cpu") -> torch.Tensor:
    """Caption -> T5 encoder -> mean over tokens -> L2-normalise -> [768]."""
    from transformers import AutoTokenizer, T5EncoderModel
    tok = AutoTokenizer.from_pretrained(model_id)
    enc = T5EncoderModel.from_pretrained(model_id).to(device).eval()
    ids = tok(caption, return_tensors="pt", max_length=T5_MAX_LENGTH, truncation=True, padding=False).to(device)
    seq = enc(**ids).last_hidden_state.squeeze(0)     # [n_tokens, 768]
    return F.normalize(seq.mean(dim=0), dim=0)


def load_t5_embedding(path: str, device: str = "cuda") -> torch.Tensor:
    """Load a precomputed [768] embedding and L2-normalise it, as the reported runs do."""
    emb = torch.load(path, map_location=device).float()
    if emb.dim() > 1:
        emb = emb.squeeze(0)
    return F.normalize(emb, dim=0)
