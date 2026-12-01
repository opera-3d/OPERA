"""Feature + RGB guidance of the texture-SLat flow (docs/RGB4V_FEATURE_DESIGN_ROUND2.md): the VGGT-feature readout energy and the RGB
alignment energy of an independently trained RGB head, combined at INFERENCE with the structure stage's rule (pfs.flow_gpam.combined_update
= src/opera_flow/gpam/guidance_x.py). The two heads share no parameter; this is guidance with two energies, not a training auxiliary.

At a guided step (t in the window), both gradients at the SAME state x_t, each by its single-energy baseline contract, unchanged:
  g_f   = d E_feat(H(x_t, t, cond)) / d x_t        pfs.feature_sampler: conditional-branch DiT block outputs, full derivative through the
                                                   readout and DiT blocks 0..max(LAYERS) (block checkpointing)
  g_rgb = d E_RGB(D_tex(z(x))) / d x |x=x_t        pfs.sampler: z(x) = x0_hat + (1 - sigma_min)(x - x_t), x0_hat the stock post-CFG endpoint at
                                                   x_t; the DiT velocity is held fixed (straight-through: the DiT Jacobian is dropped)
  d = w_f g_f / (rms(g_f) + eps) + w_rgb g_rgb / (rms(g_rgb) + eps);  dx = -eta d, rms(dx) <= kappa rms(x_t);  x' = x_t + dx
  x_next = the stock Euler step re-evaluated at x'   (ONE velocity update per step, as both baselines)
A zero weight runs that single-energy baseline sampler unchanged (w_rgb = 0 -> FeatureGuidedTexSampler, w_f = 0 -> GuidedTexSampler), so
each baseline is restored exactly. If either gradient is non-finite or zero at a step, that step is stock (logged as skipped).
"""
from __future__ import annotations

import time

import torch

from pfs.feature_sampler import FeatureGuidedTexSampler
from pfs.flow_gpam import combined_update, rms
from pfs.sampler import LOSS_SCALE, GuidedTexSampler, _Checkpointing
import pfs.feature_sampler as _fs


class FeatureRGBGuidedTexSampler(FeatureGuidedTexSampler):
    """cfg: eta, t_window, kappa, w_f, w_rgb (fixed, >= 0, not both 0). reset((feature_feedback, rgb_feedback)) or reset(None)."""

    def __init__(self, sigma_min, cfg):
        super().__init__(sigma_min, cfg)
        self.w_f, self.w_rgb = float(self.cfg['w_f']), float(self.cfg['w_rgb'])
        if not (self.w_f >= 0 and self.w_rgb >= 0 and self.w_f + self.w_rgb > 0):
            raise ValueError(f'guidance weights must be >= 0 and not both 0: {self.w_f}, {self.w_rgb}')
        self.fb_feat = self.fb_rgb = None

    def reset(self, fb):
        self.fb_feat, self.fb_rgb = fb if fb is not None else (None, None)
        if fb is not None and ((self.w_f > 0 and self.fb_feat is None) or (self.w_rgb > 0 and self.fb_rgb is None)):
            raise ValueError('a weighted energy has no feedback')
        lead = None if fb is None else (self.fb_feat if self.w_f > 0 else self.fb_rgb)
        self.fb, self.log = lead, []

    def sample_once(self, model, x_t, t: float, t_prev: float, cond=None, **kwargs):
        if self.w_rgb == 0:                                              # the feature baseline, unchanged
            return FeatureGuidedTexSampler.sample_once(self, model, x_t, t, t_prev, cond, **kwargs)
        if self.w_f == 0:                                                # the RGB baseline, unchanged
            return GuidedTexSampler.sample_once(self, model, x_t, t, t_prev, cond, **kwargs)
        if not self.active(t):
            return super(GuidedTexSampler, self).sample_once(model, x_t, t, t_prev, cond, **kwargs)
        ff, fr, t0 = self.fb_feat, self.fb_rgb, time.time()
        entry = {'t': float(t), 't_prev': float(t_prev), 'w_f': self.w_f, 'w_rgb': self.w_rgb}
        with torch.no_grad():
            x0_hat, _, _ = self._get_model_prediction(model, x_t, t, cond, **kwargs)     # stock endpoint at x_t (RGB contract)
        xs, z0 = x_t.feats.detach().float(), x0_hat.feats.detach().float()
        fr.set_step_time(float(t))
        with _Checkpointing(fr.decoder), torch.enable_grad():          # g_rgb: endpoint, DiT velocity held fixed (pfs.sampler)
            x = xs.clone().requires_grad_(True)
            z = z0 + (1 - self.sigma_min) * (x - xs)
            out = fr.decode(z, x0_hat)
            loss_r, _ = fr.energy(out)
            g_r, = torch.autograd.grad(loss_r * LOSS_SCALE, x)
        del out
        with torch.enable_grad():                                        # g_f: through the DiT blocks at x_t (pfs.feature_sampler)
            x = xs.clone().requires_grad_(True)
            hs, _ = _fs.tex_dit_hidden(model, x_t.replace(x.to(x_t.feats.dtype)), float(t), cond, concat_cond=kwargs.get('concat_cond'),
                                       layers=ff.layers, use_checkpoint=ff.ckpt)
            loss_f = ff.energy_fn(hs, float(t))
            g_f, = torch.autograd.grad(loss_f * LOSS_SCALE, x)
        del hs
        rf, rr = rms(g_f), rms(g_r)
        entry.update({'energy_f': float(loss_f), 'energy_rgb': float(loss_r), 'grad_rms_f': float(rf) / LOSS_SCALE,
                      'grad_rms_rgb': float(rr) / LOSS_SCALE, 'n_px': ff.energy_fn.n, 'n_px_rgb': fr.energy_fn.n})
        bad = [k for k, (l, r) in {'f': (loss_f, rf), 'rgb': (loss_r, rr)}.items()
               if not torch.isfinite(l) or not torch.isfinite(r) or r < 1e-20]
        if bad:
            entry['skipped'] = f'nonfinite or zero gradient in {bad}'
            entry['nan_skip'] = any(not torch.isfinite(v) for v in (loss_f, rf, loss_r, rr))
            entry['sec'] = time.time() - t0
            self.log.append(entry)
            return super(GuidedTexSampler, self).sample_once(model, x_t, t, t_prev, cond, **kwargs)
        dx, clipped, cos = combined_update(g_f, g_r, self.w_f, self.w_rgb, xs, self.cfg['eta'], self.cfg['kappa'])
        entry.update({'cos_grad_f_rgb': cos, 'state_shift_rms': float(rms(dx)), 'x_rms': float(rms(xs)), 'clipped': clipped})
        x_new = x_t.replace((xs + dx).to(x_t.feats.dtype))
        res = super(GuidedTexSampler, self).sample_once(model, x_new, t, t_prev, cond, **kwargs)     # stock step re-evaluated at x'
        entry['sec'] = time.time() - t0
        self.log.append(entry)
        return res
