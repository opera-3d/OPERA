"""Learned Flow-GPAM readouts (docs/FLOW_GPAM_DESIGN.md sec. 2-3).

  RayProjector  F[B,C,D,H,W] (state frame) + per-sample ray grid -> [B, C', 64, 64] via learned softmax
                aggregation over the N ray samples (explicit camera; no token-index matching)
  HiddenReadout Option 1/3: DiT block outputs H^l [B, 4096, 1536] (one or more layers) -> u [B, 256, 64, 64]
  EndpointReadout Option 2: SS decoder pre-output features [B, 32, 64^3] + logits [B, 1, 64^3] -> u
  CondOnlyReadout control C-cond: DINOv3 condition tokens + camera only (no state) -> u
  std_mse        per-channel standardised MSE (original OPERA training loss)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

PERC_CH = 256
GRID = 64


def up(t: torch.Tensor) -> torch.Tensor:
    """At least float32 (keeps float64 for numerical tests)."""
    return t if t.dtype == torch.float64 else t.float()


def std_mse(u: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """mean_c || std_c(u) - std_c(s) ||^2 per sample, averaged; maps [B, C, H, W]. Per-channel over space."""
    def _std(t):
        flat = t.flatten(2)
        mu = flat.mean(-1, keepdim=True)
        sd = flat.std(-1, keepdim=True).clamp_min(1e-5)
        return ((flat - mu) / sd)
    return (_std(up(u)) - _std(up(s))).pow(2).mean()


def timestep_embedding(t: torch.Tensor, dim: int = 128) -> torch.Tensor:
    """Sinusoidal embedding of t in [0, 1] (scaled by 1000 like the flow model)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (1000.0 * t.float())[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], -1)


class RayProjector(nn.Module):
    """Sample a state-frame feature volume along camera rays and aggregate with learned softmax weights."""

    def __init__(self, in_ch: int, out_ch: int = 96, hidden: int = 96):
        super().__init__()
        self.value = nn.Sequential(nn.Linear(in_ch + 16, hidden), nn.GELU(), nn.Linear(hidden, out_ch))
        self.logit = nn.Sequential(nn.Linear(in_ch + 16, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.out_ch = out_ch

    def forward(self, vol: torch.Tensor, ray_grid: torch.Tensor) -> torch.Tensor:
        # vol: [B, C, D, H, W]; ray_grid: [B, N, G, G, 3] -> [B, out_ch, G, G]
        B, N, G = ray_grid.shape[0], ray_grid.shape[1], ray_grid.shape[2]
        smp = F.grid_sample(up(vol), ray_grid.to(up(vol).dtype), mode="bilinear", padding_mode="zeros",
                            align_corners=False)                       # [B, C, N, G, G]
        inside = ((ray_grid.abs() <= 1).all(-1)).to(smp.dtype)               # [B, N, G, G]
        smp = smp.permute(0, 3, 4, 2, 1)                                # [B, G, G, N, C]
        depth = torch.linspace(0, 1, N, device=vol.device, dtype=smp.dtype)
        pe = torch.cat([torch.sin(depth[:, None] * math.pi * 2 ** torch.arange(8, device=vol.device)),
                        torch.cos(depth[:, None] * math.pi * 2 ** torch.arange(8, device=vol.device))], -1)
        x = torch.cat([smp, pe[None, None, None].expand(B, G, G, N, 16)], -1)
        logit = self.logit(x).squeeze(-1) + torch.log(inside.permute(0, 2, 3, 1) + 1e-6)
        w = torch.softmax(logit, dim=-1)                                # [B, G, G, N]
        out = (w[..., None] * self.value(x)).sum(-2)                    # [B, G, G, out]
        return out.permute(0, 3, 1, 2).contiguous()


class Head2D(nn.Module):
    def __init__(self, in_ch: int, width: int = 128, temb: bool = True, out_ch: int = PERC_CH):
        super().__init__()
        self.temb = temb
        self.c1 = nn.Conv2d(in_ch, width, 3, padding=1)
        self.c2 = nn.Conv2d(width, width, 3, padding=1)
        self.c3 = nn.Conv2d(width, out_ch, 1)
        self.n1, self.n2 = nn.GroupNorm(8, width), nn.GroupNorm(8, width)
        if temb:
            self.film = nn.Sequential(nn.Linear(128, width * 2), nn.GELU(), nn.Linear(width * 2, width * 2))

    def forward(self, x: torch.Tensor, t: torch.Tensor | None) -> torch.Tensor:
        h = F.gelu(self.n1(self.c1(x)))
        if self.temb:
            scale, shift = self.film(timestep_embedding(t)).chunk(2, -1)
            h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = F.gelu(self.n2(self.c2(h)))
        return self.c3(h)


class HiddenReadout(nn.Module):
    """Option 1/3 readout A_phi on DiT hidden states of selected blocks (softmax-weighted, as GPAM)."""

    def __init__(self, layers: tuple[int, ...], width: int = 1536, red: int = 96, out_ch: int = PERC_CH):
        super().__init__()
        self.layers = tuple(layers)
        self.reduce = nn.ModuleList([nn.Conv3d(width, red, 1) for _ in layers])
        self.mix = nn.Parameter(torch.zeros(len(layers)))
        self.proj = RayProjector(red)
        self.head = Head2D(self.proj.out_ch, temb=True, out_ch=out_ch)

    def volume(self, hidden: list[torch.Tensor]) -> torch.Tensor:
        """Shared learned 3D volume Z [B, red, 16, 16, 16] in the latent's (i, j, k) frame: the Conv3d reductions and
        the softmax layer mix, before the RayProjector. The feature branch and the auxiliary layout head both read it."""
        # hidden[i]: [B, 4096, 1536] token order n = 256 i + 16 j + k  ->  [B, 1536, 16, 16, 16]
        w = torch.softmax(self.mix, 0)
        vol = 0
        for wi, h, red in zip(w, hidden, self.reduce, strict=True):
            B = h.shape[0]
            v = up(h).permute(0, 2, 1).reshape(B, h.shape[-1], 16, 16, 16)
            vol = vol + wi * red(v)
        return vol

    def forward(self, hidden: list[torch.Tensor], ray_grid: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.head(self.proj(self.volume(hidden), ray_grid), t)


class LayoutHead(nn.Module):
    """Auxiliary TRAINING-ONLY head Q(Z, t): continuous surface-support logits [B, 1, 32, 32, 32] from the shared volume
    Z of HiddenReadout (16^3 -> 32^3, time-conditioned by FiLM). Never used at inference: guidance reads only the
    feature branch, and the shape stage only ever receives the structure flow + decoder coordinates."""

    def __init__(self, in_ch: int = 96, width: int = 48):
        super().__init__()
        self.c1 = nn.Conv3d(in_ch, width, 3, padding=1)
        self.n1 = nn.GroupNorm(8, width)
        self.film = nn.Sequential(nn.Linear(128, 2 * width), nn.GELU(), nn.Linear(2 * width, 2 * width))
        self.upc = nn.ConvTranspose3d(width, width // 2, 2, stride=2)
        self.n2 = nn.GroupNorm(8, width // 2)
        self.out = nn.Conv3d(width // 2, 1, 1)

    def forward(self, vol: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.n1(self.c1(vol)))
        sc, sh = self.film(timestep_embedding(t).to(h.dtype)).chunk(2, -1)
        h = h * (1 + sc[:, :, None, None, None]) + sh[:, :, None, None, None]
        return self.out(F.gelu(self.n2(self.upc(h))))


def balanced_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Positive/negative-balanced BCE-with-logits on surface support, per item: 0.5 mean over occupied cells + 0.5 mean
    over empty cells, then the batch mean. No threshold or selection is applied to the prediction."""
    lg, y = up(logits).flatten(1), target.flatten(1).to(torch.float32)
    bce = F.binary_cross_entropy_with_logits(lg, y, reduction="none")
    pos, neg = y.sum(1), (1 - y).sum(1)
    if (pos == 0).any() or (neg == 0).any():
        raise ValueError("layout target without occupied or without empty cells")
    return (0.5 * (bce * y).sum(1) / pos + 0.5 * (bce * (1 - y)).sum(1) / neg).mean()


class EndpointReadout(nn.Module):
    """Option 2 readout B_psi on SS decoder pre-output features + logits of an endpoint latent (no t, no y)."""

    def __init__(self, in_ch: int = 33, red: int = 48):
        super().__init__()
        self.reduce = nn.Conv3d(in_ch, red, 1)
        self.proj = RayProjector(red)
        self.head = Head2D(self.proj.out_ch, temb=False)

    def forward(self, feats: torch.Tensor, ray_grid: torch.Tensor) -> torch.Tensor:
        return self.head(self.proj(self.reduce(up(feats)), ray_grid), None)


class CondOnlyReadout(nn.Module):
    """Control C-cond: DINOv3 tokens of the conditioning image + camera embedding, no state."""

    def __init__(self, cond_ch: int = 1024, width: int = 128, out_ch: int = PERC_CH):
        super().__init__()
        self.inp = nn.Linear(cond_ch, width)
        self.cam = nn.Linear(4, width)
        self.q = nn.Parameter(torch.randn(GRID * GRID // 16, width) * 0.02)  # 16x16 queries, upsampled x4
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.head = Head2D(width, temb=True, out_ch=out_ch)

    def forward(self, cond: torch.Tensor, cam: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # cond [B, L, 1024]; cam [B, 4] = (cos psi, sin psi, crop scale, 1)
        k = self.inp(cond.float())
        q = self.q[None].expand(cond.shape[0], -1, -1) + self.cam(cam.float())[:, None]
        h, _ = self.attn(q, k, k)
        h = h.transpose(1, 2).reshape(cond.shape[0], -1, GRID // 4, GRID // 4)
        return self.head(F.interpolate(h, scale_factor=4, mode="bilinear", align_corners=False), t)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
