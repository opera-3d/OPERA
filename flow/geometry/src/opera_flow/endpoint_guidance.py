"""Endpoint (x0-hat) guidance through a frozen decoder.

Only the decoder is differentiated, and only with respect to the endpoint
estimate. The flow model (DiT) is never part of the graph on this branch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import torch
from torch import nn

from .flow_math import DEFAULT_T_MIN_SAFE, unit_rms


class EndpointObjective(Protocol):
    """Differentiable loss on decoder logits. Lower is better."""

    def __call__(self, logits: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class GuidanceSchedule:
    """When and how hard to guide.

    eta: step size per inner iteration, in units of rms(x0_hat).
    t_window: closed interval [t_lo, t_hi] of sampler times at which guidance runs.
    n_iter: inner decoder-gradient iterations per guided sampler step.
    prox_beta: weight of ||z - x0_hat||^2 / numel, keeping z near the model's endpoint.
    """

    eta: float
    t_window: tuple[float, float]
    n_iter: int = 1
    prox_beta: float = 0.0
    t_min_safe: float = DEFAULT_T_MIN_SAFE

    def __post_init__(self) -> None:
        if not isinstance(self.t_window, tuple) or len(self.t_window) != 2:
            raise ValueError(f"t_window must be a 2-tuple, got {self.t_window!r}")
        for name, x in (("eta", self.eta), ("t_lo", self.t_window[0]), ("t_hi", self.t_window[1]),
                        ("prox_beta", self.prox_beta), ("t_min_safe", self.t_min_safe)):
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                raise ValueError(f"{name} must be a finite real number, got {x!r}")
        if isinstance(self.n_iter, bool) or not isinstance(self.n_iter, int) or self.n_iter < 1:
            raise ValueError(f"n_iter must be an integer >= 1, got {self.n_iter!r}")
        t_lo, t_hi = self.t_window
        if self.eta < 0:
            raise ValueError(f"eta must be >= 0, got {self.eta}")
        if not 0.0 < self.t_min_safe < 1.0:
            raise ValueError(f"t_min_safe must lie in (0, 1), got {self.t_min_safe}")
        if not 0.0 <= t_lo <= t_hi <= 1.0:
            raise ValueError(f"t_window must satisfy 0 <= t_lo <= t_hi <= 1, got {self.t_window}")
        if t_lo < self.t_min_safe:
            raise ValueError(f"t_window lower bound {t_lo} is below t_min_safe={self.t_min_safe}")
        if self.prox_beta < 0:
            raise ValueError(f"prox_beta must be >= 0, got {self.prox_beta}")

    def active_at(self, t: float) -> bool:
        return self.eta > 0 and self.t_window[0] <= t <= self.t_window[1]


def freeze(module: nn.Module) -> nn.Module:
    """Put a module in eval mode with every parameter excluded from autograd."""
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


@dataclass
class EndpointGuidance:
    """Everything the guided sampler needs for one object."""

    decoder: nn.Module
    objective: EndpointObjective
    schedule: GuidanceSchedule
    trace: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        freeze(self.decoder)


def compute_endpoint_delta(
    x0_hat: torch.Tensor,
    decoder: nn.Module,
    objective: EndpointObjective,
    schedule: GuidanceSchedule,
) -> tuple[torch.Tensor, dict]:
    """Return delta = z - x0_hat after n_iter normalised gradient steps on the decoder objective.

    Each step: z <- z - eta * rms(x0_hat) * R(grad_z L), with R the unit-RMS operator.
    Gradients are taken with torch.autograd.grad w.r.t. z only, so decoder
    parameters never accumulate .grad even if one was left trainable.
    """
    if any(p.requires_grad for p in decoder.parameters()):
        raise RuntimeError("decoder parameters must be frozen before guidance")
    anchor = x0_hat.detach().to(torch.float32)
    scale = anchor.pow(2).mean().sqrt()
    z = anchor.clone()
    losses = []
    with torch.enable_grad():
        for _ in range(schedule.n_iter):
            z = z.detach().requires_grad_(True)
            loss = objective(decoder(z))
            if schedule.prox_beta > 0:
                loss = loss + schedule.prox_beta * (z - anchor).pow(2).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite guidance objective")
            (grad,) = torch.autograd.grad(loss, z)
            losses.append(float(loss.detach()))
            z = z.detach() - schedule.eta * scale * unit_rms(grad)
    delta = (z.detach() - anchor).to(x0_hat.dtype)
    diag = {
        "objective_per_iter": losses,
        "x0_rms": float(scale),
        "delta_rms": float(delta.float().pow(2).mean().sqrt()),
    }
    return delta, diag
