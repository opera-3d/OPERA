"""Sampling-time latent guidance (OPERA, Section "Training and Inference").

At every denoising timestep, before the frozen denoiser is re-evaluated and the scheduler advances:

  1. clone the current latents and mark them as requiring gradient,
  2. run ONE cond-only U-Net forward with non-detaching hooks,
  3. map the activations through the frozen GPAM(s) and evaluate the alignment objective(s),
  4. differentiate with respect to the latents and apply one update,
  5. hand the updated latents to the ordinary classifier-free-guidance denoising step.

Three update rules appear in the reported Era3D configurations and are kept distinct:

  adamw              AdamW on the latents, zero weight decay, reinitialised at every timestep and
                     stepped once, so it carries no moment estimates across timesteps. For a
                     gradient component g the update is proportional to g / (|g| + eps).
  rms_norm           x <- x - eta * g / RMS(g), with RMS over all elements of that domain's latent
                     tensor and the denominator clamped below at 1e-8.
  per_modality_rms   each modality's gradient is taken from its OWN raw loss and RMS-normalised
                     separately, then mixed:
                        x <- x - sum_k lambda_k * eta_k * g_k / RMS(g_k)
                     The mixing weight is applied AFTER normalisation, where it survives.

All network parameters are frozen with requires_grad_(False) and .eval(); nothing blocks the
gradient path from the alignment objective to the latents through the frozen U-Net.
"""
from __future__ import annotations

from contextlib import nullcontext
import random
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import ACTIVE_VIEWS, AUX_WEIGHT, DEPTH_VIEWS, GuidanceConfig
from .features import GuidanceFeatureExtractor, select_views
from .losses import cosine_loss, spatial_alignment_loss


def seed_everything(seed: int) -> None:
    """Seed before model loading and stochastic conditioning, not just before sampling.

    This controls RNGs, not nondeterministic GPU kernels. No bit-exact match to a historical
    run is claimed when model-loading order or the execution environment differs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def norm_grad(g: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Unit-RMS rescaling of a gradient tensor; the denominator is clamped below at eps."""
    rms = g.float().pow(2).mean().sqrt().clamp(min=eps)
    return g / rms


class GPAMBundle:
    """The frozen modules of one modality: its aggregation network, its mapping head, its target,
    and the loss that compares them.

    modality: "depth" | "spatial_dino" | "caption_t5"
    target:   depth / spatial DINO -> [1, C, H, W];  Caption-T5 -> [t5_dim] (L2-normalised)
    """

    def __init__(self, modality: str, agg_net, head, target: torch.Tensor,
                 views: Optional[List[int]] = None, front_std: str = "per_channel",
                 aux_weight: float = AUX_WEIGHT):
        self.modality = modality
        self.agg_net = agg_net.eval().requires_grad_(False)
        self.head = head.eval().requires_grad_(False)
        self.target = target
        self.views = views if views is not None else (DEPTH_VIEWS if modality == "depth" else ACTIVE_VIEWS)
        self.front_std = front_std
        self.aux_weight = aux_weight

    def loss(self, normal_feats: List[torch.Tensor], colour_feats: List[torch.Tensor]) -> torch.Tensor:
        nf = select_views(normal_feats, self.views)
        rf = select_views(colour_feats, self.views)
        pred = self.head(torch.cat([self.agg_net(nf), self.agg_net(rf)], dim=1))
        if self.modality == "caption_t5":
            tgt = self.target.unsqueeze(0) if self.target.dim() == 1 else self.target
            return cosine_loss(pred, tgt)
        assert pred.shape[0] == len(self.views), (pred.shape, self.views)
        return spatial_alignment_loss(self.target, pred, front_std=self.front_std,
                                      aux_weight=self.aux_weight)


def guidance_step(
    unet,
    bundles: Dict[str, GPAMBundle],
    cfg: GuidanceConfig,
    noisy_normal: torch.Tensor,
    noisy_colour: torch.Tensor,
    image_latents_2v: torch.Tensor,
    image_embeds_2v: torch.Tensor,
    prompt_2v: torch.Tensor,
    t_scalar: int,
    num_views: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """One latent update at one timestep. Returns the updated latents and the per-modality losses.

    noisy_normal / noisy_colour: [V, 4, 64, 64] sampling latents of the two domains.
    image_latents_2v:            [2V, 4, 64, 64] conditioning latents concatenated as channels 4..7.
    image_embeds_2v, prompt_2v:  the backbone's cond-only conditioning tensors.
    """
    device = noisy_normal.device
    ts = torch.tensor([t_scalar], device=device).expand(2 * num_views)
    guid = GuidanceFeatureExtractor(unet, num_views=num_views)

    n_g = noisy_normal.detach().clone().requires_grad_(True)
    c_g = noisy_colour.detach().clone().requires_grad_(True)

    optimiser = None
    if cfg.update_rule == "adamw":
        # reinitialised here, i.e. at every timestep, and stepped once
        optimiser = torch.optim.AdamW([n_g, c_g], lr=list(cfg.eta.values())[0], weight_decay=0.0)

    losses: Dict[str, float] = {}
    for _ in range(cfg.rg_steps):
        if optimiser is not None:
            optimiser.zero_grad()
        latent_2v = torch.cat([n_g, c_g], dim=0)
        latent_input = torch.cat([latent_2v, image_latents_2v], dim=1)
        with guid:
            unet(latent_input, ts, encoder_hidden_states=prompt_2v, class_labels=image_embeds_2v)
        nf = guid.get_normal_features(1, use_cfg=False)
        rf = guid.get_colour_features(1, use_cfg=False)

        per_modality = {m: bundles[m].loss(nf, rf) for m in cfg.modalities}
        losses = {m: float(v) for m, v in per_modality.items()}

        if cfg.update_rule == "per_modality_rms":
            # gradients of the RAW per-modality losses; the mixing weight multiplies AFTER the
            # RMS normalisation, where it survives
            grads = {}
            keys = list(cfg.modalities)
            for i, m in enumerate(keys):
                retain = (i < len(keys) - 1) or (cfg.rg_steps > 1)
                grads[m] = torch.autograd.grad(per_modality[m], [n_g, c_g], retain_graph=retain)
            with torch.no_grad():
                dn = sum(cfg.lam[m] * cfg.eta[m] * norm_grad(grads[m][0]) for m in keys)
                dc = sum(cfg.lam[m] * cfg.eta[m] * norm_grad(grads[m][1]) for m in keys)
                n_g = (n_g - dn).requires_grad_(True)
                c_g = (c_g - dc).requires_grad_(True)
        else:
            m = cfg.modalities[0]
            total = per_modality[m]
            g = torch.autograd.grad(total, [n_g, c_g], retain_graph=(cfg.rg_steps > 1))
            if optimiser is not None:
                n_g.grad = g[0].detach(); c_g.grad = g[1].detach()
                optimiser.step()
            else:
                eta = cfg.eta[m]
                with torch.no_grad():
                    n_g = (n_g - eta * norm_grad(g[0])).requires_grad_(True)
                    c_g = (c_g - eta * norm_grad(g[1])).requires_grad_(True)

    return n_g.detach(), c_g.detach(), losses


@torch.no_grad()
def cfg_noise_prediction(unet, noisy_normal, noisy_colour, image_latents_4v, image_embeds_4v,
                         prompt_4v, t_scalar: int, cfg_scale: float, num_views: int = 6):
    """Ordinary classifier-free-guidance noise prediction of the frozen backbone (no guidance).

    Row layout [normal_uncond, normal_cond, colour_uncond, colour_cond], each V rows.
    """
    device = noisy_normal.device
    ts = torch.tensor([t_scalar], device=device).expand(4 * num_views)
    latent_4v = torch.cat([noisy_normal, noisy_normal, noisy_colour, noisy_colour], dim=0)
    latent_input = torch.cat([latent_4v, image_latents_4v], dim=1)
    with (torch.autocast("cuda") if device.type == "cuda" else nullcontext()):
        out = unet(latent_input, ts, encoder_hidden_states=prompt_4v, class_labels=image_embeds_4v)
    out = out[0] if isinstance(out, tuple) else out
    noise_pred = (out.sample if hasattr(out, "sample") else out).float()
    n_uc, n_c, c_uc, c_c = torch.chunk(noise_pred, 4, dim=0)
    return (n_uc + cfg_scale * (n_c - n_uc), c_uc + cfg_scale * (c_c - c_uc))


def sample_with_guidance(unet, scheduler, bundles, cfg, conditioning, num_views: int = 6,
                         latent_size: int = 64, device: str = "cuda",
                         on_step: Optional[Callable[[int, int, Dict[str, float]], None]] = None):
    """Full guided DDIM loop: one guidance update, then the ordinary CFG denoising step.

    conditioning is the dict returned by opera.era3d_io.prepare_conditioning.
    Call seed_everything before constructing models and conditioning. This loop deliberately
    does not reseed: it continues the RNG stream used to prepare those inputs.
    Returns the final (normal, colour) latents; decoding them is the backbone's own VAE step.
    """
    shape = (num_views, 4, latent_size, latent_size)
    noisy_normal = torch.randn(shape, device=device) * scheduler.init_noise_sigma
    noisy_colour = torch.randn(shape, device=device) * scheduler.init_noise_sigma

    for step_idx, t in enumerate(scheduler.timesteps):
        t_scalar = int(t.item())
        losses = {}
        if bundles:
            noisy_normal, noisy_colour, losses = guidance_step(
                unet, bundles, cfg, noisy_normal, noisy_colour,
                conditioning["image_latents_2v"], conditioning["image_embeds_2v"],
                conditioning["prompt_2v"], t_scalar, num_views=num_views)
        np_n, np_c = cfg_noise_prediction(
            unet, noisy_normal, noisy_colour, conditioning["image_latents_4v"],
            conditioning["image_embeds_4v"], conditioning["prompt_4v"], t_scalar,
            cfg.cfg_scale, num_views=num_views)
        noisy_normal = scheduler.step(np_n, t, noisy_normal).prev_sample
        noisy_colour = scheduler.step(np_c, t, noisy_colour).prev_sample
        if on_step is not None:
            on_step(step_idx, t_scalar, losses)
    return noisy_normal, noisy_colour
