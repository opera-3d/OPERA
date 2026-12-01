"""Flow-GPAM Option 1 on the texture-SLat flow driven by the VGGT-feature readout of the backbone (pfs/feature_head.py).

At a guided step (t in the window, eta > 0, feedback set) the gradient is taken at the STATE: g = d E(H(x_t, t, cond)) / d x_t, H = texture-DiT
block outputs of LAYERS (conditional branch, concat_cond = the normalised shape SLat exactly as the pipeline passes it), E = masked
std_mse to the VGGT features of the input image. The backward runs through the readout and DiT blocks 0..max(LAYERS) (block
checkpointing; identical values). Then the same update as the RGB-head sampler: x' = x_t - eta g / rms(g) with the trust cap
rms(x' - x_t) <= kappa rms(x_t), and the stock Euler step re-evaluated at x'. Off the window / eta 0 / no feedback: stock sample_once.
This differs from pfs.sampler.GuidedTexSampler only in where g comes from (backbone state vs decoded endpoint).
"""
from __future__ import annotations

import time

import torch

from pfs.feature_head import FeatureEnergy, LAYERS
from pfs.flow_gpam import flow_gpam_update, rms
from pfs.sampler import LOSS_SCALE, GuidedTexSampler
from pfs.tex_hooks import tex_dit_hidden


class FeatureFeedback:
    def __init__(self, energy: FeatureEnergy, layers=LAYERS, use_checkpoint: bool = True):
        self.energy_fn, self.layers, self.ckpt = energy, tuple(layers), use_checkpoint


class FeatureGuidedTexSampler(GuidedTexSampler):
    def sample_once(self, model, x_t, t: float, t_prev: float, cond=None, **kwargs):
        if not self.active(t):
            return super(GuidedTexSampler, self).sample_once(model, x_t, t, t_prev, cond, **kwargs)
        fb, t0 = self.fb, time.time()
        xs = x_t.feats.detach().float()
        entry = {'t': float(t), 't_prev': float(t_prev)}
        with torch.enable_grad():
            x = xs.clone().requires_grad_(True)
            hs, _ = tex_dit_hidden(model, x_t.replace(x.to(x_t.feats.dtype)), float(t), cond, concat_cond=kwargs.get('concat_cond'),
                                   layers=fb.layers, use_checkpoint=fb.ckpt)
            loss = fb.energy_fn(hs, float(t))
            g, = torch.autograd.grad(loss * LOSS_SCALE, x)
        del hs
        g_rms = rms(g)
        entry.update({'energy': float(loss), 'n_px': fb.energy_fn.n, 'n_cells': fb.energy_fn.n_cells, 'grad_rms': float(g_rms) / LOSS_SCALE})
        if not torch.isfinite(loss) or not torch.isfinite(g_rms) or g_rms < 1e-20:
            entry['skipped'] = f'nonfinite or zero gradient: energy={float(loss)} g_rms={float(g_rms)}'
            entry['nan_skip'] = bool(not torch.isfinite(loss) or not torch.isfinite(g_rms))
            entry['sec'] = time.time() - t0
            self.log.append(entry)
            return super(GuidedTexSampler, self).sample_once(model, x_t, t, t_prev, cond, **kwargs)
        dx, clipped = flow_gpam_update(g, xs, self.cfg['eta'], self.cfg['kappa'])
        entry.update({'state_shift_rms': float(rms(dx)), 'x_rms': float(rms(xs)), 'clipped': clipped})
        x_new = x_t.replace((xs + dx).to(x_t.feats.dtype))
        res = super(GuidedTexSampler, self).sample_once(model, x_new, t, t_prev, cond, **kwargs)     # stock step re-evaluated at x'
        entry['sec'] = time.time() - t0
        self.log.append(entry)
        return res
