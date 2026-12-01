"""Feature extraction and aggregation for the Era3D backbone (OPERA, Section "Feature Aggregation").

The backbone U-Net is frozen. Forward hooks on the last three decoder stages capture activations;
an aggregation network projects each stage to a common channel width, resizes to a common grid and
combines the stages with softmax-normalised learned per-stage weights.

Shapes (Era3D, 512x512 images, 64x64 latents, V = 6 views, D = 2 domains: normal and colour):

    hooked stage        output channels   spatial     tensor at the hook (cond-only forward)
    up_blocks[1]              1280         32 x 32     [D*V, 1280, 32, 32]
    up_blocks[2]               640         64 x 64     [D*V,  640, 64, 64]
    up_blocks[3]               320         64 x 64     [D*V,  320, 64, 64]

Row layout inside the U-Net batch (domain-major):
    cond-only (training and the guidance forward): [normal(V), colour(V)]        = 2V rows
    classifier-free guidance (the denoising forward): [normal_uncond(V), normal_cond(V),
                                                      colour_uncond(V), colour_cond(V)] = 4V rows

Two extractors are provided and differ in exactly one line: the training extractor detaches the
captured activations, the guidance extractor does not, so that d(loss)/d(latent) can flow back
through the frozen U-Net to the sampling state.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

HOOK_BLOCK_INDICES = [1, 2, 3]
HOOK_CHANNELS = [1280, 640, 320]
AGGREGATED_CHANNELS = 128       # per domain; the perception mapping receives 2 * this after concat
TARGET_SIZE = 64                # common grid of the aggregated representation
NUM_VIEWS = 6
LATENT_SIZE = 64


class AggregationNetwork(nn.Module):
    """Per-stage projection + softmax-weighted combination.

    One instance per GPAM. Within a GPAM the same instance is applied to the normal-domain stack and
    to the colour-domain stack, so its parameters are shared across domains, views and timesteps.
    The per-stage blocks are not shared across stages.

    Per stage l with input [N, C_l, H_l, W_l]:
        GroupNorm(min(32, C_l // 4), C_l) -> Conv2d(C_l -> out_channels, 1x1, bias=False) -> GELU
        -> bilinear resize to (target_size, target_size)
    then  sum_l softmax(layer_logits)_l * x_l   ->  [N, out_channels, target_size, target_size]
    """

    def __init__(
        self,
        in_channels: List[int] = HOOK_CHANNELS,
        out_channels: int = AGGREGATED_CHANNELS,
        target_size: int = TARGET_SIZE,
        use_timestep_conditioning: bool = False,
        timestep_emb_dim: int = 1280,
    ):
        super().__init__()
        self.target_size = target_size
        self.use_timestep_conditioning = use_timestep_conditioning
        n_layers = len(in_channels)
        self.bottlenecks = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(min(32, c // 4), c),
                nn.Conv2d(c, out_channels, kernel_size=1, bias=False),
                nn.GELU(),
            )
            for c in in_channels
        ])
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        # The Era3D GPAMs are trained and run with timestep conditioning OFF; the branch is kept so
        # that checkpoints and the reported behaviour match exactly (no timestep_mlp tensors exist).
        if use_timestep_conditioning:
            self.timestep_mlp = nn.Sequential(
                nn.Linear(timestep_emb_dim, 256), nn.SiLU(), nn.Linear(256, n_layers),
            )
        else:
            self.timestep_mlp = None

    def forward(self, features: List[torch.Tensor],
                timestep_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        assert len(features) == len(self.bottlenecks)
        processed = []
        for feat, bottleneck in zip(features, self.bottlenecks):
            x = bottleneck(feat)
            x = F.interpolate(x, size=(self.target_size, self.target_size),
                              mode="bilinear", align_corners=False)
            processed.append(x)
        weights = self.layer_logits.unsqueeze(0)
        if self.timestep_mlp is not None and timestep_emb is not None:
            weights = weights + self.timestep_mlp(timestep_emb)
        weights = torch.softmax(weights, dim=-1)
        stacked = torch.stack(processed, dim=1)
        if weights.dim() == 1:
            weights = weights.view(1, -1, 1, 1, 1)
        else:
            weights = weights.view(weights.shape[0], -1, 1, 1, 1)
        return (stacked * weights).sum(dim=1)


class FeatureExtractor:
    """Context manager attaching forward hooks to the last three decoder stages.

        extractor = FeatureExtractor(pipe.unet, num_views=6)
        with extractor:
            pipe.unet(latent_model_input, t, encoder_hidden_states=..., class_labels=...)
        normal_feats = extractor.get_normal_features(batch_size=1, use_cfg=False)
        colour_feats = extractor.get_colour_features(batch_size=1, use_cfg=False)

    This subclass DETACHES the activations and is used for GPAM training, where the U-Net is run
    under torch.no_grad() and only the GPAM parameters receive gradients.
    """

    detach = True

    def __init__(self, unet: nn.Module, num_views: int = NUM_VIEWS):
        self.unet = unet
        self.num_views = num_views
        self._hooks: List = []
        self._raw: Dict[int, torch.Tensor] = {}

    def __enter__(self):
        self._raw.clear(); self._hooks.clear()
        for idx in HOOK_BLOCK_INDICES:
            self._hooks.append(self.unet.up_blocks[idx].register_forward_hook(self._make_hook(idx)))
        return self

    def __exit__(self, *args):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _make_hook(self, block_idx: int):
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            self._raw[block_idx] = hidden.detach() if self.detach else hidden
        return hook

    def get_normal_features(self, batch_size: int = 1, use_cfg: bool = False) -> List[torch.Tensor]:
        B, V = batch_size, self.num_views
        return [self._raw[i][B * V: 2 * B * V] if use_cfg else self._raw[i][0: B * V]
                for i in HOOK_BLOCK_INDICES]

    def get_colour_features(self, batch_size: int = 1, use_cfg: bool = False) -> List[torch.Tensor]:
        B, V = batch_size, self.num_views
        return [self._raw[i][3 * B * V: 4 * B * V] if use_cfg else self._raw[i][B * V: 2 * B * V]
                for i in HOOK_BLOCK_INDICES]


class GuidanceFeatureExtractor(FeatureExtractor):
    """Identical, except the activations keep their autograd graph so that the alignment loss can be
    differentiated with respect to the sampling latents through the frozen U-Net."""

    detach = False


def select_views(features: List[torch.Tensor], views: List[int]) -> List[torch.Tensor]:
    """Keep the given view slots of each stage, in the given order, as the batch dimension.

    Row r of the result corresponds to views[r]; the alignment objectives index these rows
    positionally, so the order is load-bearing.
    """
    return [torch.cat([f[v:v + 1] for v in views], dim=0) for f in features]
