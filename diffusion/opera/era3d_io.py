"""Backbone input preprocessing and conditioning tensors for Era3D.

Nothing here is part of OPERA: it is the backbone's own input pipeline, extracted so that the
guidance code can be exercised on a real input. The backbone itself (pipeline class and weights) is
NOT bundled; see README.md for the official source.

Preprocessing mirrors the backbone's single-image dataset: crop to the alpha bounding box, scale the
longest side to `crop_size`, centre on an `image_size` canvas, composite over white.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from PIL import Image

from .config import CROP_SIZE, IMAGE_SIZE


def preprocess_front_image(front_pil: Image.Image, crop_size: int = CROP_SIZE,
                           image_size: int = IMAGE_SIZE) -> Image.Image:
    """Alpha-bbox crop -> longest side = crop_size -> centred on image_size -> white composite."""
    if front_pil.mode != "RGBA":
        front_pil = front_pil.convert("RGBA")
    arr = np.array(front_pil)
    alpha = arr[:, :, 3]
    fg_yx = np.stack(np.nonzero(alpha), 1)
    if len(fg_yx) == 0:
        canvas = front_pil.resize((image_size, image_size), Image.BILINEAR)
        a = np.array(canvas).astype(np.float32) / 255.0
        rgb = a[:, :, :3] * a[:, :, 3:4] + 1.0 * (1.0 - a[:, :, 3:4])
        return Image.fromarray((rgb * 255).astype(np.uint8), "RGB")
    ys, xs = fg_yx[:, 0], fg_yx[:, 1]
    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())
    ref = front_pil.crop((min_x, min_y, max_x, max_y))
    h, w = ref.height, ref.width
    scale = crop_size / max(h, w)
    h_, w_ = int(scale * h), int(scale * w)
    ref = ref.resize((w_, h_), Image.BILINEAR)
    canvas = Image.new(ref.mode, (image_size, image_size), 0)
    canvas.paste(ref, ((image_size - w_) // 2, (image_size - h_) // 2))
    a = np.array(canvas).astype(np.float32) / 255.0
    rgb = a[:, :, :3] * a[:, :, 3:4] + 1.0 * (1.0 - a[:, :, 3:4])
    return Image.fromarray((rgb * 255).clip(0, 255).astype(np.uint8), "RGB")


def prepare_conditioning(pipe, front_pil: Image.Image, prompt_embeds, device: str = "cuda",
                         num_views: int = 6, image_size: int = IMAGE_SIZE,
                         noise_level: int = 0) -> Dict[str, torch.Tensor]:
    """Build the cond-only (2V) and classifier-free-guidance (4V) conditioning tensors.

    prompt_embeds is the backbone's pair of fixed per-view text embeddings (normal, colour), each
    [V, N, C]; it ships with the backbone checkpoint.

    At sampling time the conditioning latent uses the deterministic posterior mode(); GPAM training
    uses sample() (see train_gpam.py). That difference is in the original implementations.
    """
    normal_embeds, colour_embeds = prompt_embeds
    dtype = next(pipe.image_encoder.parameters()).dtype
    pix = pipe.feature_extractor(images=[front_pil], return_tensors="pt").pixel_values.to(device=device, dtype=dtype)
    with torch.no_grad():
        image_embeds = pipe.image_encoder(pix).image_embeds
    noise_t = torch.tensor([noise_level], device=device)
    image_embeds = pipe.noise_image_embeddings(image_embeds=image_embeds, noise_level=noise_t)
    image_embeds_v = image_embeds.expand(num_views, -1).float()

    front_t = (torch.from_numpy(np.array(front_pil.resize((image_size, image_size), Image.BILINEAR),
                                         dtype=np.float32) / 255.0)
               .permute(2, 0, 1).unsqueeze(0).to(device))
    with torch.no_grad():
        img_lat = pipe.vae.encode(front_t * 2.0 - 1.0).latent_dist.mode() * pipe.vae.config.scaling_factor
    image_latents_v = img_lat.expand(num_views, -1, -1, -1).float()
    prompt_2v = torch.cat([normal_embeds, colour_embeds], dim=0)

    zero_lat = torch.zeros_like(image_latents_v)
    zero_emb = torch.zeros_like(image_embeds_v)
    image_latents_4v = torch.cat([zero_lat, image_latents_v, zero_lat, image_latents_v], dim=0)
    image_embeds_4v = torch.cat([zero_emb, image_embeds_v, zero_emb, image_embeds_v], dim=0)
    norm_emb, colour_emb = prompt_2v[:num_views], prompt_2v[num_views:]
    prompt_4v = torch.cat([norm_emb, norm_emb, colour_emb, colour_emb], dim=0)

    return dict(image_latents_2v=image_latents_v.repeat(2, 1, 1, 1),
                image_embeds_2v=image_embeds_v.repeat(2, 1),
                prompt_2v=prompt_2v,
                image_latents_4v=image_latents_4v,
                image_embeds_4v=image_embeds_4v,
                prompt_4v=prompt_4v)
