"""Alignment objectives (OPERA, Eq. global/spatial losses).

Spatial objective:
    L_spatial(s, u) = l2_std(s, u^(0)) + sum_{v in A} w_v * l_CKA(s, u^(v)),  w_v = 1 / |A|

Global objective:
    L_global(s, u)  = 1 - cos(s, u)

TWO standardisation axes exist in the reported implementations and are NOT unified here, because
they change the numbers. Which one a configuration uses is fixed in opera/config.py and is the
"Front MSE standardisation" column of the manuscript's latent-update table:

    l2_std_per_channel   standardise each (sample, channel) over its H*W positions   ("H,W")
    l2_std_whole_map     standardise each sample over all C*H*W elements             ("C,H,W")

Both clamp the standard deviation at 1e-5 and reduce with a mean over all elements.
The CKA term is identical in every configuration.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _std_per_channel(t: torch.Tensor) -> torch.Tensor:
    B, C, H, W = t.shape
    flat = t.view(B, C, -1)
    mu = flat.mean(-1).view(B, C, 1, 1)
    std = flat.std(-1).clamp(min=1e-5).view(B, C, 1, 1)
    return (t - mu) / std


def _std_whole_map(t: torch.Tensor) -> torch.Tensor:
    flat = t.reshape(t.shape[0], -1)
    mu = flat.mean(1, keepdim=True).view(t.shape[0], 1, 1, 1)
    std = flat.std(1, keepdim=True).clamp(min=1e-5).view(t.shape[0], 1, 1, 1)
    return (t - mu) / std


def l2_std_per_channel(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """MSE between per-(sample, channel) standardised maps. Manuscript column "H,W"."""
    return F.mse_loss(_std_per_channel(Y), _std_per_channel(X))


def l2_std_whole_map(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """MSE between whole-map standardised maps. Manuscript column "C,H,W"."""
    return F.mse_loss(_std_whole_map(X), _std_whole_map(Y))


def cka_loss(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """1 - linear centred kernel alignment between the channel Gram matrices, averaged over the
    batch. Invariant to isotropic scaling and orthogonal mixing of channels (up to the
    denominator epsilon), NOT to independent rescaling of individual channels."""
    B, C, H, W = X.shape
    Xf = X.reshape(B, C, H * W)
    Yf = Y.reshape(B, C, H * W)
    Xc = Xf - Xf.mean(-1, keepdim=True)
    Yc = Yf - Yf.mean(-1, keepdim=True)
    num = ((Xc @ Yc.transpose(1, 2)) ** 2).sum(dim=(1, 2))
    den_X = ((Xc @ Xc.transpose(1, 2)) ** 2).sum(dim=(1, 2)).sqrt()
    den_Y = ((Yc @ Yc.transpose(1, 2)) ** 2).sum(dim=(1, 2)).sqrt()
    return (1 - num / (den_X * den_Y + 1e-8)).mean()


def cosine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - cosine similarity; both operands are L2-normalised first (a no-op for the value, kept so
    the extracted code matches the original call sites element for element)."""
    return (1.0 - F.cosine_similarity(F.normalize(pred, dim=-1),
                                      F.normalize(target, dim=-1), dim=-1)).mean()


def spatial_alignment_loss(target: torch.Tensor, pred: torch.Tensor,
                           front_std: str, aux_weight: float = 0.5) -> torch.Tensor:
    """L_spatial for a prediction whose rows follow the configured view order.

    Row 0 is the front view and carries the standardised MSE; the remaining rows are the auxiliary
    views and carry CKA at `aux_weight` each. With the reported two auxiliary views and
    aux_weight = 0.5 the auxiliary total is 1.0.

    front_std selects the standardisation axis: "per_channel" ("H,W") or "whole_map" ("C,H,W").
    """
    front = {"per_channel": l2_std_per_channel, "whole_map": l2_std_whole_map}[front_std]
    loss = front(target, pred[0:1])
    for v in range(1, pred.shape[0]):
        loss = loss + aux_weight * cka_loss(target, pred[v:v + 1])
    return loss
