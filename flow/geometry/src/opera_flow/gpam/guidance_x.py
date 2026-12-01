"""Spatial-teacher guidance on the flow STATE x = x_t (docs/SPATIAL_TEACHER_FOLLOWUP.md sec. 10; the ONE route for
DAV2, MoGe-2 and VGGT-1B). Subclasses the stock FlowEulerGuidanceIntervalSampler; off the window, or with step 0,
the stock sample_once runs unchanged.

At a guided step (t in the window), with v(x) the stock post-CFG/rescale velocity of the sampler itself:
  z(x)   = (1 - sigma) x - a(t) v(x, t, I)                      endpoint as a function of the state
  E_f(x) = sum_{c, p in M_F} ((R_phi(H(x, t, I), grid)_cp - F_cp) / sigma_c)^2 / (C |M_F|)
           H = conditional-branch DiT block outputs; (mu, sigma) = train-only frozen normalisation
           (the identical affine on prediction and target: ((u - mu)/sigma - (F - mu)/sigma)^2; mu cancels)
  E_g(x) = mean over labelled voxels of BCE(D(z(x)), G)        G in {0, 1}, -1 = unknown (unlabelled)
  g_f = grad_x E_f                                             through R_phi and the frozen DiT
  g_g = grad_x E_g = J_z(x)^T grad_z BCE                       VJP through the decoder AND v(x): the CFG pair and
                                                               the CFG rescale inside the CFG interval, the
                                                               conditional branch only outside it
  d   = w_f g_f / (rms(g_f) + eps) + w_g g_g / (rms(g_g) + eps)  (a combination of normalised directions; NOT the
                                                               gradient of w_f E_f + w_g E_g; terms with weight 0
                                                               are not computed)
  dx  = -eta d, trust-limited to rms(dx) <= kappa rms(x_t);   x' = x_t + dx
  x_next = x' - h v(x')                                        the stock step re-evaluated at x'
Recorded per guided step: E_f, E_g, rms of both gradients, their cosine (when both exist), rms(dx), clipping,
and the ACTUAL displacement rms(x_next - x_next_stock) with x_next_stock = x_t - h v(x_t).
Control "random": every gradient is replaced by a seeded Gaussian of the same norm (same update path).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from easydict import EasyDict as edict

from ..flow_math import a_of_t
from ..upstream import ensure_upstream_importable, verify_module_origin
from .hooks import dit_hidden
from .readout import up

ensure_upstream_importable()

import trellis2.pipelines.samplers.flow_euler as _fe  # noqa: E402
from trellis2.pipelines.samplers.flow_euler import FlowEulerGuidanceIntervalSampler  # noqa: E402

verify_module_origin(_fe)

TRUST_KAPPA = 0.1
EPS = 1e-12


def rms(x: torch.Tensor) -> torch.Tensor:
    return up(x).pow(2).mean().sqrt()


def masked_fixed_mse(u: torch.Tensor, f: torch.Tensor, mask: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Masked MSE in the frozen normalised space. u, f [B, C, G, G]; mask [B, G, G] bool; sigma [C].
    Mean over (channels x labelled cells) of each sample, then over the batch. A sample with no labelled cell
    raises (it must have been excluded upstream, never silently scored as 0)."""
    m = mask.to(up(u).dtype)[:, None]
    n = m.sum((1, 2, 3))
    if bool((n == 0).any()):
        raise ValueError("a sample has no labelled cell")
    d = ((up(u) - up(f)) / sigma.to(up(u).dtype)[None, :, None, None]).pow(2) * m
    return (d.sum((1, 2, 3)) / (n * u.shape[1])).mean()


def masked_bce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """BCE over labelled voxels (labels 0/1; -1 unknown is excluded). logits [1, 1, 64, 64, 64]."""
    lab = labels.reshape(logits.shape)
    keep = lab >= 0
    if not bool(keep.any()):
        raise ValueError("geometry target has no labelled voxel")
    return F.binary_cross_entropy_with_logits(up(logits)[keep], lab[keep].to(up(logits).dtype))


def combine(g_f: torch.Tensor | None, g_g: torch.Tensor | None, w_f: float, w_g: float) -> torch.Tensor:
    """d = w_f g_f/(rms+eps) + w_g g_g/(rms+eps); a zero-weight term must be None (not computed)."""
    d = None
    for w, g in ((w_f, g_f), (w_g, g_g)):
        if w == 0:
            if g is not None:
                raise ValueError("a zero-weight gradient must not be computed")
            continue
        if g is None:
            raise ValueError("a weighted gradient is missing")
        term = w * up(g) / (rms(g) + EPS)
        d = term if d is None else d + term
    if d is None:
        raise ValueError("both weights are zero")
    return d


@dataclass
class TeacherXGuidance:
    step: float                              # eta
    t_window: tuple[float, float]
    w_f: float = 1.0
    w_g: float = 0.0
    readout: torch.nn.Module | None = None   # frozen HiddenReadout (w_f > 0)
    layers: tuple[int, ...] = ()
    feat_target: torch.Tensor | None = None  # F [1, C, 64, 64] (raw teacher features of the input image)
    feat_mask: torch.Tensor | None = None    # M_F [1, 64, 64] bool
    sigma: torch.Tensor | None = None        # [C] frozen train-only std
    grid: torch.Tensor | None = None         # [1, N, 64, 64, 3] ray grid (B0 P_fit pose)
    decoder: torch.nn.Module | None = None   # frozen SS decoder (w_g > 0)
    geo_target: torch.Tensor | None = None   # G [64, 64, 64] int8 in {-1, 0, 1}
    kappa: float = TRUST_KAPPA
    control: str = "none"                    # "none" | "random"
    seed: int = 0
    measure_after: bool = False
    keep_last: bool = False
    trace: list[dict] = field(default_factory=list)
    last: dict = field(default_factory=dict)

    def __post_init__(self):
        if not (self.w_f >= 0 and self.w_g >= 0 and self.w_f + self.w_g > 0):
            raise ValueError("weights must be >= 0 and not both zero")
        need_f = (self.readout, self.feat_target, self.feat_mask, self.sigma, self.grid)
        if self.w_f > 0 and (any(v is None for v in need_f) or not self.layers):
            raise ValueError("w_f > 0 needs readout, layers, feat_target, feat_mask, sigma and grid")
        if self.w_g > 0 and (self.decoder is None or self.geo_target is None):
            raise ValueError("w_g > 0 needs decoder and geo_target")
        for mod in (self.readout, self.decoder):
            if mod is not None and any(p.requires_grad for p in mod.parameters()):
                raise RuntimeError("readout/decoder parameters must be frozen")
        if self.control not in ("none", "random"):
            raise ValueError("control must be none or random")
        self._gen = torch.Generator(device="cpu").manual_seed(self.seed)

    def active(self, t: float) -> bool:
        return self.step > 0 and self.t_window[0] <= t <= self.t_window[1]

    def maybe_random(self, g: torch.Tensor) -> torch.Tensor:
        if self.control != "random":
            return g
        r = torch.randn(g.shape, generator=self._gen).to(g.device, g.dtype)
        return r * (g.norm() / r.norm().clamp_min(1e-12))


def feature_energy(model, guide: TeacherXGuidance, x: torch.Tensor, t: float, cond) -> torch.Tensor:
    tt = torch.full((x.shape[0],), float(t), device=x.device)
    hs, _ = dit_hidden(model, x, tt, cond, guide.layers)
    return masked_fixed_mse(guide.readout(hs, guide.grid, tt), guide.feat_target, guide.feat_mask, guide.sigma)


class TeacherXSampler(FlowEulerGuidanceIntervalSampler):
    gx: TeacherXGuidance | None = None

    def endpoint(self, model, x, t, cond, **kwargs):
        """(z(x), v(x)) with the sampler's own CFG/interval/rescale velocity; differentiable when grad is enabled."""
        _x0, _eps, v = self._get_model_prediction(model, x, t, cond, **kwargs)
        return (1 - self.sigma_min) * up(x) - a_of_t(t, self.sigma_min) * up(v), v

    def geometry_energy(self, model, guide: TeacherXGuidance, x, t, cond, **kwargs):
        z, v = self.endpoint(model, x, t, cond, **kwargs)
        return masked_bce(guide.decoder(z), guide.geo_target.to(x.device)), v

    def sample_once(self, model, x_t, t: float, t_prev: float, cond=None, **kwargs):
        g = self.gx
        if g is None or not g.active(t):
            return super().sample_once(model, x_t, t, t_prev, cond, **kwargs)
        h = t - t_prev
        rec = {"t": t, "t_prev": t_prev, "a_t": a_of_t(t, self.sigma_min), "w_f": g.w_f, "w_g": g.w_g,
               "cfg_active": bool(kwargs.get("guidance_interval", (0, 1))[0] <= t
                                  <= kwargs.get("guidance_interval", (0, 1))[1])}
        g_f = g_g = v_stock = None
        if g.w_f > 0:
            with torch.enable_grad():
                x = up(x_t.detach()).requires_grad_(True)
                e_f = feature_energy(model, g, x, t, cond)
                (g_f,) = torch.autograd.grad(e_f, x)
            g_f = g.maybe_random(g_f)
            rec.update({"energy_f": float(e_f), "grad_f_rms": float(rms(g_f))})
        if g.w_g > 0:
            with torch.enable_grad():
                x = up(x_t.detach()).requires_grad_(True)
                e_g, v_stock = self.geometry_energy(model, g, x, t, cond, **kwargs)
                (g_g,) = torch.autograd.grad(e_g, x)
            v_stock = v_stock.detach()
            g_g = g.maybe_random(g_g)
            rec.update({"energy_g": float(e_g), "grad_g_rms": float(rms(g_g))})
        if torch.cuda.is_available():
            # backward activations leave the torch allocator holding reserved memory that the shape stage's CuMesh
            # (direct cudaMalloc) cannot use -> OOM on large meshes (arm-1 calibration 256138); release it here
            torch.cuda.empty_cache()
        if g_f is not None and g_g is not None:
            rec["cos_grad_f_grad_g"] = float(F.cosine_similarity(up(g_f).flatten(), up(g_g).flatten(), 0))
        dx = -g.step * combine(g_f, g_g, g.w_f, g.w_g)
        lim = g.kappa * rms(x_t)
        r = rms(dx)
        clipped = bool(r > lim)
        if clipped:
            dx = dx * (lim / r)
        x_new = (up(x_t) + dx).to(x_t.dtype)
        out = super().sample_once(model, x_new, t, t_prev, cond, **kwargs)     # stock step re-evaluated at x'
        if v_stock is None:
            with torch.no_grad():
                _x0, _eps, v_stock = self._get_model_prediction(model, x_t, t, cond, **kwargs)
        x_next_stock = up(x_t) - h * up(v_stock)
        rec.update({"step_rms": float(rms(dx)), "clipped": clipped, "x_rms": float(rms(x_t)),
                    "next_shift_rms": float(rms(up(out.pred_x_prev) - x_next_stock))})
        if g.measure_after:
            with torch.no_grad():
                if g.w_f > 0:
                    rec["energy_f_after_same_t"] = float(feature_energy(model, g, up(x_new), t, cond))
                if g.w_g > 0:
                    rec["energy_g_after_same_t"] = float(self.geometry_energy(model, g, x_new, t, cond, **kwargs)[0])
        if g.keep_last:
            g.last = {"x_new": x_new.detach(), "x_next_stock": x_next_stock.detach(),
                      "g_f": None if g_f is None else g_f.detach(), "g_g": None if g_g is None else g_g.detach()}
        if not torch.isfinite(out.pred_x_prev).all():
            raise FloatingPointError(f"non-finite state after teacher-x guidance at t={t}")
        g.trace.append(rec)
        return edict(out)
