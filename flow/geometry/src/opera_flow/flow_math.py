"""Numeric primitives for endpoint guidance in TRELLIS.2's rectified-flow parameterisation.

Conventions (from upstream ``trellis2/pipelines/samplers/flow_euler.py``, see
docs/P0_SOURCE_AUDIT.md for line numbers at the pinned revision):

    a(t)  = sigma_min + (1 - sigma_min) * t
    x_t   = (1 - t) * x0 + a(t) * eps
    v     = (1 - sigma_min) * eps - x0
    x0    = (1 - sigma_min) * x_t - a(t) * v
    eps   = (1 - t) * v + x_t

Endpoint guidance with x_t held fixed: replace x0_hat by z = x0_hat + delta.
The unique velocity consistent with (x_t, z) is v_new = v - delta / a(t), and
the implied eps is recomputed from (x_t, z); the old eps is NOT retained.
"""

from __future__ import annotations

import torch

# Below this t, 1/a(t) approaches 1/sigma_min and a delta on x0 is amplified
# into the velocity by up to that factor. Guidance windows must stay above it.
DEFAULT_T_MIN_SAFE = 0.05


def a_of_t(t: float, sigma_min: float) -> float:
    """Noise coefficient a(t) = sigma_min + (1 - sigma_min) * t."""
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"t must lie in [0, 1], got {t}")
    if not 0.0 <= sigma_min < 1.0:
        raise ValueError(f"sigma_min must lie in [0, 1), got {sigma_min}")
    return sigma_min + (1.0 - sigma_min) * t


def v_to_x0_eps(x_t: torch.Tensor, t: float, v: torch.Tensor, sigma_min: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Same formulas as upstream ``FlowEulerSampler._v_to_xstart_eps``."""
    a = a_of_t(t, sigma_min)
    eps = (1.0 - t) * v + x_t
    x0 = (1.0 - sigma_min) * x_t - a * v
    return x0, eps


def x0_to_eps(x_t: torch.Tensor, t: float, x0: torch.Tensor, sigma_min: float) -> torch.Tensor:
    """Same formula as upstream ``FlowEulerSampler._xstart_to_eps``."""
    return (x_t - (1.0 - t) * x0) / a_of_t(t, sigma_min)


def x0_eps_to_v(x0: torch.Tensor, eps: torch.Tensor, sigma_min: float) -> torch.Tensor:
    """Inverse of the decomposition: v = (1 - sigma_min) * eps - x0. Not present upstream."""
    return (1.0 - sigma_min) * eps - x0


def endpoint_shift_velocity(
    v: torch.Tensor,
    delta: torch.Tensor,
    t: float,
    sigma_min: float,
    t_min_safe: float = DEFAULT_T_MIN_SAFE,
) -> torch.Tensor:
    """Velocity consistent with a fixed x_t and the shifted endpoint x0_hat + delta.

    v_new = v - delta / a(t). Arithmetic runs in float32 (or float64 if v is
    float64), so an intermediate delta / a(t) that exceeds the range of a
    half-precision v does not overflow on its own. The result is cast back to
    v.dtype and checked AFTER the cast: if the true velocity does not fit
    v.dtype, FloatingPointError is raised rather than returning inf.
    """
    for name, x in (("v", v), ("delta", delta)):
        if not torch.is_floating_point(x):
            raise TypeError(f"{name} must be a floating-point tensor, got {x.dtype}")
    if v.shape != delta.shape:
        raise ValueError(f"shape mismatch: v {tuple(v.shape)} vs delta {tuple(delta.shape)}")
    if t < t_min_safe:
        raise ValueError(f"t={t} is below t_min_safe={t_min_safe}; 1/a(t) would amplify delta")
    compute_dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
    a = a_of_t(t, sigma_min)
    v_new = (v.to(compute_dtype) - delta.to(compute_dtype) / a).to(v.dtype)
    if not torch.isfinite(v_new).all():
        raise FloatingPointError(f"non-finite velocity after endpoint shift (dtype {v.dtype})")
    return v_new


def unit_rms(g: torch.Tensor, floor: float = 1e-8) -> torch.Tensor:
    """g / max(rms(g), floor): the R operator of the OPERA update (Eq. 3)."""
    rms = g.pow(2).mean().sqrt().clamp_min(floor)
    return g / rms
