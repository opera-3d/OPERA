"""Perception Mapping modules (OPERA, Section "Perception Mapping").

Both mappings consume the concatenation of the aggregated normal-domain and colour-domain
representations, [V_sel, 2 * AGGREGATED_CHANNELS, 64, 64], where V_sel is the number of views
supplied to the GPAM (three for the reported Era3D configurations: front, front_right, front_left).

    SpatialMappingHead  -> [V_sel, out_dim, out_res, out_res]   (depth and spatial DINO)
    GlobalMappingHead   -> [1, t5_dim]                          (Caption-T5)

Reported Era3D instantiations:
    depth          SpatialMappingHead(in=256, out_dim=256,  in_res=64, out_res=64)  -> resize = Identity
    spatial DINOv3 SpatialMappingHead(in=256, out_dim=1024, in_res=64, out_res=32)  -> AdaptiveAvgPool
    Caption-T5     GlobalMappingHead(in=256, t5_dim=768)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SpatialMappingHead(nn.Module):
    """Conv3x3 -> GroupNorm(8) -> SiLU -> resize -> Conv1x1.

    The resize sits BETWEEN the activation and the final 1x1 convolution, and is
    Upsample(scale_factor) when out_res > in_res, AdaptiveAvgPool2d when out_res < in_res, and
    Identity when they are equal.
    """

    def __init__(self, input_dim: int = 256, output_dim: int = 256,
                 input_res: int = 64, output_res: int = 64):
        super().__init__()
        if output_res > input_res:
            self.resize = nn.Upsample(scale_factor=output_res // input_res,
                                      mode="bilinear", align_corners=False)
        elif output_res < input_res:
            self.resize = nn.AdaptiveAvgPool2d((output_res, output_res))
        else:
            self.resize = nn.Identity()
        self.conv1 = nn.Conv2d(input_dim, input_dim, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, input_dim)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2d(input_dim, output_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.norm1(self.conv1(x)))
        x = self.resize(x)
        return self.conv2(x)


class GlobalMappingHead(nn.Module):
    """Spatial mean -> mean over the supplied views -> Linear -> GELU -> Linear.

    Input  [V_sel, input_dim, H, W]
    Output [1, t5_dim]   (not normalised inside the module; the objective normalises both sides)
    """

    def __init__(self, input_dim: int = 256, t5_dim: int = 768):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, t5_dim),
            nn.GELU(),
            nn.Linear(t5_dim, t5_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=[-2, -1])              # [V_sel, input_dim]
        pooled = pooled.mean(dim=0, keepdim=True)  # [1, input_dim]
        return self.mlp(pooled)                    # [1, t5_dim]
