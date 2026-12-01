"""Flow-GPAM guidance of the TRELLIS.2 texture-SLat flow with the RGB head (same update rule as the structure stage, Option 1).

Reference: src/opera_flow/gpam/guidance.py (GPAMGuidedSampler, option 1) and guidance_x.py of the structure stage. At a guided step
(flow time t inside the window), with x_t the flow STATE (the normalised texture SLat features on the shape SLat's coordinates, (N_tok, 32)) and
v the stock post-CFG velocity of the sampler itself:

    g        = d E(x_t) / d x_t                       E = RGBEnergy (L_align of the frozen head on the decoded material state)
    x'       = x_t + clip( -eta g / rms(g) , kappa rms(x_t) )         the trust cap bounds rms(x' - x_t) <= kappa rms(x_t)
    x_next   = x' - h v(x', t, cond)                   the stock Euler step RE-EVALUATED at x' (one extra DiT forward with CFG)

The tensor that is updated is the STATE x_t (as in the structure stage), not the endpoint x0_hat. The pipeline's stock sampler runs
unchanged outside the window and with eta = 0 (bit-identical to FlowEulerGuidanceIntervalSampler). Defaults mirror the structure
setting: window t in [0.3, 1.0], kappa 0.1.

Gradient. The structure stage differentiates the energy through the frozen DiT. Here the energy is evaluated on the decoded endpoint
z(x) = (1 - sigma_min) x - a(t) v(x), a(t) = sigma_min + (1 - sigma_min) t, and the DiT velocity is held at its value at x_t (no
backward through the 1.3B texture DiT, whose activations over the full token set do not fit next to the decoder graph): dz/dx =
(1 - sigma_min) I, so g = (1 - sigma_min) d E / d z exactly through the readout, the SurfaceSampler and the frozen texture decoder. Only
the DiT Jacobian is dropped; the direction after the unit-rms normalisation is the endpoint gradient.

Memory: the decoder's blocks run under activation checkpointing during the guided backward pass (the full-resolution decode keeps 1e6
voxels x up to 1024 channels at the coarsest levels); forward values are unchanged.
"""
import contextlib
import time

import torch

from trellis2.pipelines.samplers import FlowEulerGuidanceIntervalSampler

from pfs.flow_gpam import T_WINDOW, TRUST_KAPPA, flow_gpam_update, rms  # noqa: F401  (re-exported for run.py)
from pfs.render import SurfaceSampler

LOSS_SCALE = 1024.0   # the decoder runs in fp16: keep small gradients out of the underflow range (rms-normalised after)


class _Checkpointing:
    def __init__(self, module, on=True):
        self.mods = [m for m in module.modules() if hasattr(m, 'use_checkpoint')]
        self.on, self.old = on, [m.use_checkpoint for m in self.mods]

    def __enter__(self):
        for m in self.mods:
            m.use_checkpoint = self.on

    def __exit__(self, *a):
        for m, o in zip(self.mods, self.old):
            m.use_checkpoint = o


class TexFeedback:
    """Per-item state: decoder, shape-decoder subs, mesh, fitted camera, input photo, trained RGB head. The surface sampler and the
    energy are built lazily at the first decode (they need the voxel coordinates of the decoded support)."""

    def __init__(self, decoder, subs, tex_norm, mesh, input_ctx, res_voxel, glctx, head, energy_factory=None):
        dev = 'cuda'
        self.decoder, self.subs = decoder, subs
        self.std = torch.tensor(tex_norm['std'], device=dev)[None]
        self.mean = torch.tensor(tex_norm['mean'], device=dev)[None]
        self.verts, self.faces, self.cam = mesh
        self.inp, self.res_voxel, self.glctx = input_ctx, res_voxel, glctx
        self.head = head
        self.energy_factory = energy_factory   # (pos, surf) -> energy; None = the RGB head's RGBEnergy (stage 1: MaterialFeatureEnergy)
        self.surf = self.energy_fn = None
        self.current_t = None           # set by GuidedTexSampler before every guided decode (set_step_time)
        self.support_sha256 = None      # sha of the decoded support the energy was built on (checked at every decode)

    def set_step_time(self, t):
        """Current flow time of the state being guided, kept on the feedback object so the energy receives it even when it is
        created lazily at the first decode (ensure), and updated on every later guided step."""
        assert 0.0 <= t <= 1.0, f'flow time {t} outside [0, 1]: the sampler passes the unscaled t'
        self.current_t = float(t)
        if self.energy_fn is not None:
            self.energy_fn.set_time(self.current_t)

    def decode(self, z_norm, template):
        """z_norm (N, 32) normalised texture latent -> decoded SparseTensor (attributes in [0, 1])."""
        x = template.replace(z_norm * self.std + self.mean)
        return self.decoder(x, guide_subs=self.subs) * 0.5 + 0.5

    def ensure(self, out):
        from pfs.material_records import coords_sha256
        got = coords_sha256(out.coords[:, 1:])
        if self.surf is not None:
            # the energy's positions / sampler were built on the FIRST decoded support; every later decode must produce the identical
            # support (set AND order) or the attributes would be mis-indexed — assert, never rebuild silently
            if got != self.support_sha256:
                raise RuntimeError(f'decoded support changed between guided decodes ({got[:12]} != {self.support_sha256[:12]})')
            return
        from pfs.material_infer import RGBEnergy, photo_of
        self.support_sha256 = got
        self.surf = SurfaceSampler(self.glctx, self.verts, self.faces, self.cam, self.inp.fov, self.inp.full_size,
                                   self.inp.crop_box, self.inp.res, out.coords[:, 1:], self.res_voxel)
        pos = (out.coords[:, 1:].float() + 0.5) / self.res_voxel - 0.5         # voxel centres of the DECODED support
        self.energy_fn = (self.energy_factory(pos, self.surf) if self.energy_factory is not None
                          else RGBEnergy(self.head, photo_of(self.inp), pos, self.surf))
        if self.current_t is None:
            raise RuntimeError('energy created before the step time was set')
        self.energy_fn.set_time(self.current_t)

    def energy(self, out):
        self.ensure(out)
        return self.energy_fn(out.feats.float())

    @torch.no_grad()
    def eval_latent(self, tex_slat):
        """Energy of a final (de-normalised) texture SLat (no gradient)."""
        self.set_step_time(0.0)             # the final latent is at t = 0 (the head is time-conditioned)
        out = self.decoder(tex_slat, guide_subs=self.subs) * 0.5 + 0.5
        l, _ = self.energy(out)
        return float(l), out


class GuidedTexSampler(FlowEulerGuidanceIntervalSampler):
    """cfg: eta, t_window (lo, hi), kappa. Off the window, with eta 0 or without feedback the stock sample_once runs unchanged."""

    def __init__(self, sigma_min, cfg):
        super().__init__(sigma_min)
        self.cfg = {'t_window': T_WINDOW, 'kappa': TRUST_KAPPA, **cfg}
        self.fb = None
        self.log = []

    def reset(self, fb):
        self.fb, self.log = fb, []

    @contextlib.contextmanager
    def stock(self):
        """Guidance off for the duration (the feedback is detached, then restored): pipeline.run inside is the stock pipeline."""
        fb, self.fb = self.fb, None
        try:
            yield
        finally:
            self.fb = fb

    def active(self, t: float) -> bool:
        lo, hi = self.cfg['t_window']
        return self.fb is not None and self.cfg['eta'] > 0 and lo <= t <= hi

    def sample_once(self, model, x_t, t: float, t_prev: float, cond=None, **kwargs):
        if not self.active(t):
            return super().sample_once(model, x_t, t, t_prev, cond, **kwargs)
        fb, t0 = self.fb, time.time()
        with torch.no_grad():
            x0_hat, _, _ = self._get_model_prediction(model, x_t, t, cond, **kwargs)     # stock endpoint at x_t (velocity v(x_t) fixed)
        xs, z0 = x_t.feats.detach().float(), x0_hat.feats.detach().float()
        fb.set_step_time(float(t))                 # the sampler's scalar t in [0, 1] (flow_euler passes it unscaled); exact, every guided step
        entry = {'t': float(t), 't_prev': float(t_prev)}
        with _Checkpointing(fb.decoder), torch.enable_grad():
            x = xs.clone().requires_grad_(True)
            z = z0 + (1 - self.sigma_min) * (x - xs)       # endpoint as a function of the state, DiT velocity held fixed
            out = fb.decode(z, x0_hat)
            loss, _ = fb.energy(out)
            g, = torch.autograd.grad(loss * LOSS_SCALE, x)
        del out
        g_rms = rms(g)
        entry.update({'energy': float(loss), 'n_px': fb.energy_fn.n, 'grad_rms': float(g_rms) / LOSS_SCALE})
        if not torch.isfinite(loss) or not torch.isfinite(g_rms) or g_rms < 1e-20:
            entry['skipped'] = f'nonfinite or zero gradient: energy={float(loss)} g_rms={float(g_rms)}'
            entry['nan_skip'] = bool(not torch.isfinite(loss) or not torch.isfinite(g_rms))
            entry['sec'] = time.time() - t0
            self.log.append(entry)
            return super().sample_once(model, x_t, t, t_prev, cond, **kwargs)
        dx, clipped = flow_gpam_update(g, xs, self.cfg['eta'], self.cfg['kappa'])
        entry.update({'state_shift_rms': float(rms(dx)), 'x_rms': float(rms(xs)), 'clipped': clipped})
        x_new = x_t.replace((xs + dx).to(x_t.feats.dtype))
        res = super().sample_once(model, x_new, t, t_prev, cond, **kwargs)                # stock step re-evaluated at x'
        entry['sec'] = time.time() - t0
        self.log.append(entry)
        return res
