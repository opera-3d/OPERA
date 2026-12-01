#!/usr/bin/env python3
"""Minimal real-input OPERA inference (Era3D backbone).

Runs guided multi-view sampling on ONE input image with a trained GPAM checkpoint and writes the
six decoded colour and normal views. There is no evaluation, no reconstruction stage and no
scoring here; turning the views into a mesh is the backbone's own downstream pipeline.

REQUIRES local assets that are NOT bundled (fill in assets.json, see assets.example.json and the
README):
  * the Era3D repository and its 512x512 six-view checkpoint (also supplies the fixed per-view
    prompt embeddings and the DDIM scheduler configuration),
  * a trained GPAM checkpoint for each modality you enable,
  * the perception model of each enabled modality, to compute the target from the input image:
      depth         DepthAnything-V2 ViT-L
      spatial_dino  DINOv3 ViT-L/16
      caption_t5    a caption of the input (--caption) or a precomputed embedding (--t5_emb)

Examples
  python run_inference.py --config depth_only        --input obj.png --out out/
  python run_inference.py --config depth_t5_gso      --input obj.png --caption "a red toy fire truck ..." --out out/
  python run_inference.py --config depth_dinov3_omni --input obj.png --out out/
  python run_inference.py --config baseline          --input obj.png --out out/    # no guidance

GPAM checkpoint format: a dict with "agg_net" and "head" state dicts, as written by GPAM training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from opera.config import ACTIVE_VIEWS, CONFIGS as _CONFIGS, DEPTH_VIEWS, GuidanceConfig

HEAD_SPEC = {   # (output_dim, output_res) of each modality's Perception Mapping head
    "depth": (256, 64),
    "spatial_dino": (1024, 32),
    "caption_t5": (768, None),
}


def build_bundle(modality: str, ckpt_path: str, target, device: str, front_std: str):
    from opera.features import AGGREGATED_CHANNELS, AggregationNetwork, TARGET_SIZE
    from opera.guidance import GPAMBundle
    from opera.heads import GlobalMappingHead, SpatialMappingHead

    ckpt = torch.load(ckpt_path, map_location=device)
    if "agg_net" not in ckpt or "head" not in ckpt:
        raise SystemExit(f"{ckpt_path}: expected a checkpoint with 'agg_net' and 'head' state dicts")
    agg = AggregationNetwork(out_channels=AGGREGATED_CHANNELS, target_size=TARGET_SIZE).to(device)
    agg.load_state_dict(ckpt["agg_net"])
    out_dim, out_res = HEAD_SPEC[modality]
    if modality == "caption_t5":
        head = GlobalMappingHead(2 * AGGREGATED_CHANNELS, out_dim).to(device)
    else:
        head = SpatialMappingHead(2 * AGGREGATED_CHANNELS, out_dim, TARGET_SIZE, out_res).to(device)
    head.load_state_dict(ckpt["head"])
    views = DEPTH_VIEWS if modality == "depth" else ACTIVE_VIEWS
    return GPAMBundle(modality, agg, head, target, views=views, front_std=front_std)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True,
                    choices=sorted(_CONFIGS) + ["baseline"],
                    help="named configuration; 'baseline' runs the backbone with no guidance")
    ap.add_argument("--input", required=True, help="RGBA image of one object")
    ap.add_argument("--out", required=True)
    ap.add_argument("--assets", default="assets.json")
    ap.add_argument("--caption", default=None, help="caption text for Caption-T5 (encoded with T5-base)")
    ap.add_argument("--t5_emb", default=None, help="precomputed [768] Caption-T5 target instead of --caption")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from opera.guidance import seed_everything
    cfg = _CONFIGS[args.config] if args.config != "baseline" else GuidanceConfig(
        name="baseline", modalities=(), update_rule="none")
    seed_everything(cfg.seed)
    assets = json.load(open(args.assets))
    device = args.device
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, assets["era3d_repo"])
    from diffusers import DDIMScheduler
    from mvdiffusion.pipelines.pipeline_mvdiffusion_unclip import StableUnCLIPImg2ImgPipeline

    from opera.era3d_io import prepare_conditioning, preprocess_front_image
    from opera.guidance import sample_with_guidance

    def freeze_backbone(pipe) -> None:   # public release: copied verbatim from opera/train_gpam.py (training code, not shipped)
        """Freeze every backbone module. Gradients still FLOW through the U-Net at sampling time - this
        only stops parameter updates."""
        for m in (pipe.unet, pipe.vae, pipe.image_encoder):
            m.requires_grad_(False)
            m.eval()

    pipe = StableUnCLIPImg2ImgPipeline.from_pretrained(
        assets["era3d_checkpoint"], torch_dtype=torch.float32, local_files_only=True, num_views=6).to(device)
    freeze_backbone(pipe)
    try:
        pipe.unet.enable_xformers_memory_efficient_attention()
    except Exception:
        pass

    pe = Path(assets["era3d_prompt_embeds"])
    prompt_embeds = (torch.load(pe / "normal_embeds.pt", map_location=device).float(),
                     torch.load(pe / "clr_embeds.pt", map_location=device).float())

    front = preprocess_front_image(Image.open(args.input))
    front.save(out_dir / "input_preprocessed.png")
    conditioning = prepare_conditioning(pipe, front, prompt_embeds, device=device)

    bundles = {}
    for m in cfg.modalities:
        if m == "depth":
            from opera.targets import DepthTarget
            tgt = DepthTarget(assets["depth_anything_v2_checkpoint"],
                              assets["depth_anything_v2_repo"], device)(front).detach()
            ck = assets["gpam_depth_checkpoint"]
        elif m == "spatial_dino":
            from opera.targets import SpatialDinoTarget
            tgt = SpatialDinoTarget(assets["dinov3_weights"], assets["dinov3_repo"], device)(front).detach()
            ck = assets["gpam_spatial_dino_checkpoint"]
        elif m == "caption_t5":
            from opera.targets import load_t5_embedding, t5_target
            if args.t5_emb:
                tgt = load_t5_embedding(args.t5_emb, device)
            elif args.caption:
                tgt = t5_target(args.caption, device="cpu").to(device)
            else:
                raise SystemExit("caption_t5 needs --caption or --t5_emb")
            ck = assets["gpam_caption_t5_checkpoint"]
        else:
            raise SystemExit(f"unknown modality {m}")
        bundles[m] = build_bundle(m, ck, tgt, device, cfg.front_std.get(m, "per_channel"))

    scheduler = DDIMScheduler.from_pretrained(assets["era3d_checkpoint"], subfolder="scheduler",
                                              local_files_only=True)
    scheduler.set_timesteps(cfg.ddim_steps, device=device)

    def log(step_idx, t, losses):
        if step_idx % 10 == 0 or step_idx == cfg.ddim_steps - 1:
            s = "  ".join(f"{k}={v:.5f}" for k, v in losses.items())
            print(f"  step {step_idx + 1:>3}/{cfg.ddim_steps}  t={t:>4d}  {s}", flush=True)

    print(f"[{cfg.name}] modalities={cfg.modalities or '(none)'} update={cfg.update_rule} "
          f"eta={cfg.eta} lambda={cfg.lam} ddim={cfg.ddim_steps} cfg={cfg.cfg_scale} seed={cfg.seed}")
    normal_lat, colour_lat = sample_with_guidance(pipe.unet, scheduler, bundles, cfg, conditioning,
                                                  num_views=6, latent_size=64, device=device,
                                                  on_step=log)

    view_names = ["front", "front_right", "right", "back", "left", "front_left"]
    with torch.no_grad():
        for tag, lat in (("rgb", colour_lat), ("normals", normal_lat)):
            img = pipe.vae.decode(lat / pipe.vae.config.scaling_factor).sample
            img = (img / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
            for i, name in enumerate(view_names):
                Image.fromarray((img[i] * 255).round().astype("uint8")).save(out_dir / f"{tag}_{name}.png")
    print(f"wrote 12 views to {out_dir}")


if __name__ == "__main__":
    main()
