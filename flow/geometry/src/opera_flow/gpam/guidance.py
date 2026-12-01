"""Learned Flow-GPAM guided SS samplers: the three options of docs/FLOW_GPAM_DESIGN.md sec. 3.

All three subclass the stock FlowEulerGuidanceIntervalSampler and override sample_once only; off the window (or
eta / alpha == 0) they call the stock sample_once unchanged. v always means the stock post-CFG/rescale velocity.
Conventions (flow_math.py): a(t) = s + (1-s) t, x0 = (1-s) x_t - a(t) v, x_next = x_t - h v, h = t - t_prev > 0.

  Option 1 (state):     g = grad_x E_t(x_t) through readout A and DiT blocks; x' = x_t - eta R(g) (trust-limited);
                        stock step re-evaluated at x':  x_next = x' - h v(x', t, y).
  Option 1.2 (flow-relative state, flow_rho > 0): as option 1 with eta_t = min(eta, rho rms(h v(x_t))); v(x_t) is the
                        stock velocity before the correction (one extra forward pass, required to set eta_t). The
                        cap bounds the correction delta, not the whole step; the actual extra displacement
                        x_next - (x_t - h v(x_t)) = delta - h [v(x') - v(x_t)] is recorded.
  Option 2 (endpoint):  z = x0_hat (detached leaf); g = grad_z D(B(F(z)), s); delta = -eta rms(x0_hat) R(g);
                        v_new = v - delta / a(t);  x_next = x_t - h v_new.
  Option 3 (look-ahead): u in velocity space, J(u) = E_{t_prev}(x_t - h (v + u)) + beta/2 mean(u^2);
                        K steps u <- u - alpha R(grad_u J) (absolute; trust-limited);  x_next = x_t - h (v + u).
Controls: control="random" replaces every gradient by a seeded Gaussian of the same norm (same update path);
an untrained readout is built by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from easydict import EasyDict as edict

from ..flow_math import a_of_t, endpoint_shift_velocity, unit_rms
from ..upstream import ensure_upstream_importable, verify_module_origin
from .hooks import decoder_features, dit_hidden
from .readout import std_mse, up

ensure_upstream_importable()

import trellis2.pipelines.samplers.flow_euler as _fe  # noqa: E402
from trellis2.pipelines.samplers.flow_euler import FlowEulerGuidanceIntervalSampler  # noqa: E402

verify_module_origin(_fe)

TRUST_KAPPA = 0.1


def _rms(x):
    return up(x).pow(2).mean().sqrt()


@dataclass
class GPAMGuidance:
    option: int                      # 1, 2 or 3
    readout: torch.nn.Module         # A (options 1, 3) or B (option 2), frozen
    target: torch.Tensor             # s_in [1, 256, 64, 64] (DAV2 path_3 of the input image)
    grid: torch.Tensor               # [1, N, 64, 64, 3] ray grid for the input camera under the P_fit pose
    step: float                      # eta (options 1, 2) or alpha (option 3)
    t_window: tuple[float, float]
    layers: tuple[int, ...] = ()
    decoder: torch.nn.Module | None = None
    n_inner: int = 2                 # option 3: K
    beta: float = 1.0                # option 3
    kappa: float = TRUST_KAPPA
    flow_rho: float = 0.0            # option 1 only: > 0 enables Option 1.2 (eta_t = min(step, rho rms(h v)))
    control: str = "none"            # "none" | "random"
    seed: int = 0
    trace: list[dict] = field(default_factory=list)
    keep_last: bool = False          # tests: keep the last corrected tensor
    measure_after: bool = False      # diagnostics: also record the energy after the update at the SAME t
    last: dict = field(default_factory=dict)

    def __post_init__(self):
        for mod in (self.readout, self.decoder):
            if mod is not None and any(p.requires_grad for p in mod.parameters()):
                raise RuntimeError("readout/decoder parameters must be frozen")
        if self.option not in (1, 2, 3):
            raise ValueError("option must be 1, 2 or 3")
        if self.control not in ("none", "random"):
            raise ValueError("control must be none or random")
        if self.flow_rho < 0 or (self.flow_rho > 0 and self.option != 1):
            raise ValueError("flow_rho > 0 is defined for option 1 only")
        self._gen = torch.Generator(device="cpu").manual_seed(self.seed)

    def active(self, t: float) -> bool:
        return self.step > 0 and self.t_window[0] <= t <= self.t_window[1]

    def maybe_random(self, g: torch.Tensor) -> torch.Tensor:
        if self.control != "random":
            return g
        r = torch.randn(g.shape, generator=self._gen).to(g.device, g.dtype)
        return r * (g.norm() / r.norm().clamp_min(1e-12))


def hidden_energy(model, guide: GPAMGuidance, x: torch.Tensor, t: float, cond) -> torch.Tensor:
    tt = torch.full((x.shape[0],), float(t), device=x.device)
    hs, _ = dit_hidden(model, x, tt, cond, guide.layers)
    return std_mse(guide.readout(hs, guide.grid, tt), guide.target)


def endpoint_energy(guide: GPAMGuidance, z: torch.Tensor) -> torch.Tensor:
    f, lg = decoder_features(guide.decoder, z)
    return std_mse(guide.readout(torch.cat([f, up(lg)], 1), guide.grid), guide.target)


def _trust(delta: torch.Tensor, scale_ref: torch.Tensor, kappa: float) -> tuple[torch.Tensor, bool]:
    lim = kappa * _rms(scale_ref)
    r = _rms(delta)
    if r > lim:
        return delta * (lim / r), True
    return delta, False


class GPAMGuidedSampler(FlowEulerGuidanceIntervalSampler):
    gpam: GPAMGuidance | None = None

    def sample_once(self, model, x_t, t: float, t_prev: float, cond=None, **kwargs):
        g = self.gpam
        if g is None or not g.active(t):
            return super().sample_once(model, x_t, t, t_prev, cond, **kwargs)
        h = t - t_prev
        rec = {"t": t, "t_prev": t_prev, "a_t": a_of_t(t, self.sigma_min), "option": g.option}
        if g.option == 1:
            eta = g.step
            if g.flow_rho > 0:
                with torch.no_grad():
                    _x0, _eps, v0 = self._get_model_prediction(model, x_t, t, cond, **kwargs)
                stock_step_rms = float(_rms(h * up(v0)))
                eta = min(g.step, g.flow_rho * stock_step_rms)
            with torch.enable_grad():
                x = up(x_t.detach()).requires_grad_(True)
                e = hidden_energy(model, g, x, t, cond)
                (grad,) = torch.autograd.grad(e, x)
            grad = g.maybe_random(grad)
            delta, clipped = _trust(-eta * unit_rms(grad), x_t, g.kappa)
            x_new = (up(x_t) + delta).to(x_t.dtype)
            if g.keep_last:
                g.last = {"x_new": x_new.detach()}
            rec.update({"energy": float(e), "grad_rms": float(_rms(grad)), "state_shift_rms": float(_rms(delta)),
                        "clipped": clipped})
            if g.measure_after:
                with torch.no_grad():
                    rec["energy_after_same_t"] = float(hidden_energy(model, g, up(x_new), t, cond))
            out = super().sample_once(model, x_new, t, t_prev, cond, **kwargs)   # re-evaluated at x'
            if g.flow_rho > 0:
                rec.update({"eta_t": eta, "flow_cap_binding": eta < g.step, "stock_step_rms": stock_step_rms,
                            "actual_extra_disp_rms": float(_rms(up(out.pred_x_prev) - (up(x_t) - h * up(v0))))})
        else:
            with torch.no_grad():
                x0, _eps, v = self._get_model_prediction(model, x_t, t, cond, **kwargs)
            if g.option == 2:
                with torch.enable_grad():
                    z = up(x0.detach()).requires_grad_(True)
                    e = endpoint_energy(g, z)
                    (grad,) = torch.autograd.grad(e, z)
                grad = g.maybe_random(grad)
                delta = -g.step * _rms(x0) * unit_rms(grad)
                a = a_of_t(t, self.sigma_min)
                shift, clipped = _trust(h * delta / a, x_t, g.kappa)      # extra state displacement h delta / a
                delta = shift * a / h
                v_new = endpoint_shift_velocity(v, delta.to(v.dtype), t, self.sigma_min)
                if g.keep_last:
                    g.last = {"x0": x0.detach(), "delta": delta.detach()}
                x_prev = x_t - h * v_new
                rec.update({"energy": float(e), "grad_rms": float(_rms(grad)), "endpoint_delta_rms": float(_rms(delta)),
                            "state_shift_rms": float(_rms(shift)), "clipped": clipped})
                if g.measure_after:
                    with torch.no_grad():
                        rec["energy_after_same_t"] = float(endpoint_energy(g, up(x0) + up(delta)))
                out = edict({"pred_x_prev": x_prev, "pred_x_0": x0 + delta.to(x0.dtype)})
            else:
                u = torch.zeros_like(up(v))
                es, clipped = [], False
                for _ in range(g.n_inner):
                    with torch.enable_grad():
                        uu = u.detach().requires_grad_(True)
                        x_next = up(x_t) - h * (up(v) + uu)
                        e = hidden_energy(model, g, x_next, t_prev, cond)
                        j = e + 0.5 * g.beta * uu.pow(2).mean()
                        (gu,) = torch.autograd.grad(j, uu)
                    gu = g.maybe_random(gu)
                    es.append(float(e))
                    u = u - g.step * unit_rms(gu)   # absolute step (velocity units), as option 1's state step
                    shift, c = _trust(h * u, x_t, g.kappa)
                    clipped = clipped or c
                    u = shift / h
                x_prev = (up(x_t) - h * (up(v) + u)).to(x_t.dtype)
                if g.keep_last:
                    g.last = {"u": u.detach(), "v": v.detach()}
                a = a_of_t(t, self.sigma_min)
                rec.update({"energy_inner": es, "u_rms": float(_rms(u)), "state_shift_rms": float(_rms(h * u)),
                            "clipped": clipped})
                out = edict({"pred_x_prev": x_prev,
                             "pred_x_0": ((1 - self.sigma_min) * up(x_t) - a * (up(v) + u)).to(x_t.dtype)})
        if not torch.isfinite(out.pred_x_prev).all():
            raise FloatingPointError(f"non-finite state after GPAM option {g.option} at t={t}")
        g.trace.append(rec)
        return out
