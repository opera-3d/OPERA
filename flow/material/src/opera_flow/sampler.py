"""Endpoint-guided variant of the stock TRELLIS.2 sparse-structure sampler.

Off the guidance window (or with guidance unset / eta == 0) every step is the
upstream ``sample_once``, called directly: no extra model or decoder calls and
no RNG use. On the window, the stock prediction is computed once, the endpoint
is shifted by a decoder-gradient delta, and the velocity is re-derived with
x_t held fixed (v_new = v - delta / a(t)). The old eps is not reused.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from easydict import EasyDict as edict

from .endpoint_guidance import EndpointGuidance, compute_endpoint_delta
from .flow_math import a_of_t, endpoint_shift_velocity
from .upstream import ensure_upstream_importable, verify_module_origin

ensure_upstream_importable()

import trellis2.pipelines.samplers.flow_euler as _flow_euler  # noqa: E402
from trellis2.pipelines.samplers.flow_euler import (  # noqa: E402
    FlowEulerGuidanceIntervalSampler,
    FlowEulerSampler,
)

verify_module_origin(_flow_euler)


class EndpointGuidanceMixin:
    """Overrides ``sample_once`` only. Requires a FlowEulerSampler base."""

    endpoint_guidance: Optional[EndpointGuidance] = None

    def sample_once(self, model, x_t, t: float, t_prev: float, cond: Optional[Any] = None, **kwargs):
        g = self.endpoint_guidance
        if g is None or not g.schedule.active_at(t):
            return super().sample_once(model, x_t, t, t_prev, cond, **kwargs)

        with torch.no_grad():
            pred_x_0, _pred_eps, pred_v = self._get_model_prediction(model, x_t, t, cond, **kwargs)
        delta, diag = compute_endpoint_delta(pred_x_0, g.decoder, g.objective, g.schedule)
        v_new = endpoint_shift_velocity(pred_v, delta, t, self.sigma_min, g.schedule.t_min_safe)
        with torch.no_grad():
            pred_x_prev = x_t - (t - t_prev) * v_new
        g.trace.append({
            "t": t,
            "t_prev": t_prev,
            "a_t": a_of_t(t, self.sigma_min),
            "state_shift_rms": float(((t - t_prev) * (pred_v - v_new)).float().pow(2).mean().sqrt()),
            **diag,
        })
        return edict({"pred_x_prev": pred_x_prev, "pred_x_0": pred_x_0 + delta})


class EndpointGuidedFlowEulerGuidanceIntervalSampler(EndpointGuidanceMixin, FlowEulerGuidanceIntervalSampler):
    """Drop-in for the stock sparse-structure sampler named in pipeline.json."""


class EndpointGuidedFlowEulerSampler(EndpointGuidanceMixin, FlowEulerSampler):
    """Unconditional-CFG-free variant, used by tests with a fake velocity model."""
