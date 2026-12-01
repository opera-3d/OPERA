"""The ONE action operation of the MoGe-2 intervention pilot (docs/MOGE_INTERVENTION_PLANNING.md sec. 3), used
identically by the data collector, arm 2 (true-rollout search) and arm 3 (predictor search).

  at the stock sampler step with time t*:   x' = x_t* + u ;  x_next = x' - h v(x', t*, I)   (stock step re-evaluated)
  every other step is stock; the Euler sampler is deterministic, so with the same SS noise seed, conditioning and
  settings, branches differ ONLY by u (same-seed pairing). u = 0 reproduces the stock trajectory bit for bit.

Actions are explicit tensors u [1, 8, 16, 16, 16] (recorded per branch); a coefficient never stands for an
intervention on its own. Candidate set at (object, t): zero + {d_geo, r_1, r_2, r_3} x RHOS x SIGNS with
u = s * rho * rms(x_t) * d, rms(d) = 1:
  d_geo  = -grad_x E_g(x_t), E_g = masked BCE(D(z(x_t)), G_MoGe), VJP through the actual CFG velocity
  r_k    = structured (low-frequency) random field, seeded by (uid, t index, k)
Support bound: rms(u) <= max(RHOS) * rms(x_t).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from ..upstream import ensure_upstream_importable, verify_module_origin

ensure_upstream_importable()

import trellis2.pipelines.samplers.flow_euler as _fe  # noqa: E402
from trellis2.pipelines.samplers.flow_euler import FlowEulerGuidanceIntervalSampler  # noqa: E402

verify_module_origin(_fe)

STEP_INDICES = (2, 5, 8)          # stock 12-step grid (rescale_t 5): t = 0.96154, 0.87500, 0.71429
RHOS = (0.05, 0.15)
SIGNS = (1, -1)
N_RANDOM = 3
LATENT_SHAPE = (1, 8, 16, 16, 16)


def stock_times(steps: int = 12, rescale_t: float = 5.0) -> list[float]:
    """Exactly the floats FlowEulerSampler.sample iterates over (flow_euler.py:116-118)."""
    t_seq = np.linspace(1, 0, steps + 1)
    return (rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)).tolist()


T_SET = tuple(stock_times()[i] for i in STEP_INDICES)


def rms(x: torch.Tensor) -> float:
    return float(x.double().pow(2).mean().sqrt())


@dataclass
class Intervention:
    t: float
    u: torch.Tensor                        # [1, 8, 16, 16, 16]
    applied: bool = False
    post_state: torch.Tensor | None = None  # x_next right after the intervened step


class InterventionSampler(FlowEulerGuidanceIntervalSampler):
    """states: (t, x_t) of every step, pre-action, when record=True."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset()

    def sample_once(self, model, x_t, t: float, t_prev: float, cond=None, **kwargs):
        if self.record:
            self.states.append((t, x_t.detach().clone()))
        iv = self.intervention
        if iv is not None and t == iv.t:
            if iv.applied:
                raise RuntimeError("intervention applied twice")
            x_t = x_t + iv.u.to(x_t.device, x_t.dtype)
            out = super().sample_once(model, x_t, t, t_prev, cond, **kwargs)
            iv.applied, iv.post_state = True, out.pred_x_prev.detach().clone()
            return out
        return super().sample_once(model, x_t, t, t_prev, cond, **kwargs)

    def reset(self, intervention: Intervention | None = None, record: bool = False) -> None:
        self.intervention, self.record, self.states = intervention, record, []


def _seed(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, ("opera-moge-action",) + parts)).encode()).hexdigest()[:15], 16)


def structured_random(uid: str, t_index: int, k: int) -> torch.Tensor:
    """Low-frequency random field: N(0,1) on [8, 4, 4, 4], trilinear to 16^3, rms 1. Deterministic per (uid, t, k)."""
    g = torch.Generator(device="cpu").manual_seed(_seed(uid, t_index, k))
    r = torch.randn((1, 8, 4, 4, 4), generator=g, dtype=torch.float64)
    r = F.interpolate(r, size=(16, 16, 16), mode="trilinear", align_corners=False).float()
    return r / r.pow(2).mean().sqrt()


@dataclass
class Action:
    direction: str      # "zero" | "geo" | "r1" | "r2" | "r3"
    sign: int
    rho: float
    t_index: int
    u: torch.Tensor = field(repr=False)

    @property
    def name(self) -> str:
        return "zero" if self.direction == "zero" else f"{self.direction}_{'p' if self.sign > 0 else 'm'}{self.rho:g}"


def candidates(x_t: torch.Tensor, t_index: int, directions: dict[str, torch.Tensor]) -> list[Action]:
    """zero + every direction x RHOS x SIGNS. Directions must have rms 1 (checked)."""
    scale = rms(x_t)
    out = [Action("zero", 0, 0.0, t_index, torch.zeros(LATENT_SHAPE))]
    for name, d in directions.items():
        if abs(rms(d) - 1.0) > 1e-4:
            raise ValueError(f"direction {name} has rms {rms(d)}")
        for rho in RHOS:
            for s in SIGNS:
                out.append(Action(name, s, rho, t_index, (s * rho * scale * d.float().cpu()).reshape(LATENT_SHAPE)))
    return out


def geo_direction(sampler, model, x_t: torch.Tensor, t: float, cond, decoder, labels, **kwargs) -> torch.Tensor:
    """-grad_x E_g at x_t through the sampler's own CFG velocity (guidance_x), normalised to rms 1."""
    from .guidance_x import TeacherXGuidance, TeacherXSampler

    g = TeacherXGuidance(step=1.0, t_window=(0.0, 1.0), w_f=0.0, w_g=1.0, decoder=decoder,
                         geo_target=torch.as_tensor(labels))
    tx = TeacherXSampler(sigma_min=sampler.sigma_min)       # same stock CFG/interval/rescale velocity
    with torch.enable_grad():
        x = x_t.detach().float().requires_grad_(True)
        e, _v = tx.geometry_energy(model, g, x, t, cond, **kwargs)
        (grad,) = torch.autograd.grad(e, x)
    if not torch.isfinite(grad).all() or float(grad.norm()) == 0:
        raise FloatingPointError("degenerate geometry gradient")
    d = -grad.detach().cpu()
    return d / d.pow(2).mean().sqrt()
