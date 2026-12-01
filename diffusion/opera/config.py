"""Named Era3D configurations.

These reproduce the manuscript's latent-update table for the Era3D backbone. The differences
between them (front-MSE standardisation axis, latent update rule, guidance scales, mixing weights)
are real and are NOT unified: each name pins one reported configuration.

    name                  modalities         latent update        front MSE std     eta                lambda
    depth_only            depth              AdamW                C,H,W             2.5e-3             -
    caption_t5_only       Caption-T5         RMS-normalised       -                 1e-3               -
    spatial_dino_only     spatial DINOv3     AdamW                H,W               1e-3               -
    depth_t5_gso          depth + T5         per-modality RMS     depth C,H,W       2.5e-3 / 1e-3      0.75 / 0.25
    depth_dinov3_omni     depth + DINOv3     per-modality RMS     both H,W          2.5e-3 / 1e-3      0.75 / 0.25

Common to every configuration: one latent update per denoising timestep, constant guidance scales,
40 DDIM steps, classifier-free guidance scale 3.0, 420-pixel object crop on a 512-pixel canvas,
sampling seed 42, and the view set [0, 1, 5] = (front, front_right, front_left) read by each GPAM.
Both latent domains (normal and colour) receive the update.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

# View slots read by each GPAM. Row 0 of a spatial prediction is the front view and carries the
# standardised MSE; rows 1.. are the auxiliary views and carry CKA.
ACTIVE_VIEWS = [0, 1, 5]
DEPTH_VIEWS = [0, 1, 5]
AUX_WEIGHT = 0.5

# Sampler settings of the reported Era3D runs.
DDIM_STEPS = 40
CFG_SCALE = 3.0
CROP_SIZE = 420
IMAGE_SIZE = 512
SEED = 42
RG_STEPS = 1        # latent updates per denoising timestep


@dataclass(frozen=True)
class GuidanceConfig:
    name: str
    modalities: Tuple[str, ...]            # subset of ("depth", "caption_t5", "spatial_dino")
    update_rule: str                       # "adamw" | "rms_norm" | "per_modality_rms"
    eta: dict = field(default_factory=dict)      # per-modality guidance scale
    lam: dict = field(default_factory=dict)      # per-modality mixing weight (combined only)
    front_std: dict = field(default_factory=dict)  # per-modality: "per_channel" | "whole_map"
    ddim_steps: int = DDIM_STEPS
    cfg_scale: float = CFG_SCALE
    rg_steps: int = RG_STEPS
    seed: int = SEED
    note: Optional[str] = None


CONFIGS = {
    "depth_only": GuidanceConfig(
        name="depth_only", modalities=("depth",), update_rule="adamw",
        eta={"depth": 2.5e-3}, front_std={"depth": "whole_map"},
        note="AdamW on the latents, reinitialised every timestep, zero weight decay, one step."),
    "caption_t5_only": GuidanceConfig(
        name="caption_t5_only", modalities=("caption_t5",), update_rule="rms_norm",
        eta={"caption_t5": 1e-3},
        note="The one single-modality Era3D configuration that uses the RMS-normalised update."),
    "spatial_dino_only": GuidanceConfig(
        name="spatial_dino_only", modalities=("spatial_dino",), update_rule="adamw",
        eta={"spatial_dino": 1e-3}, front_std={"spatial_dino": "per_channel"},
        note="Per-channel standardisation, i.e. the same objective the GPAM was trained with."),
    "depth_t5_gso": GuidanceConfig(
        name="depth_t5_gso", modalities=("depth", "caption_t5"), update_rule="per_modality_rms",
        eta={"depth": 2.5e-3, "caption_t5": 1e-3}, lam={"depth": 0.75, "caption_t5": 0.25},
        front_std={"depth": "whole_map"},
        note="Reported combined configuration on the GSO subset."),
    "depth_dinov3_omni": GuidanceConfig(
        name="depth_dinov3_omni", modalities=("depth", "spatial_dino"), update_rule="per_modality_rms",
        eta={"depth": 2.5e-3, "spatial_dino": 1e-3}, lam={"depth": 0.75, "spatial_dino": 0.25},
        front_std={"depth": "per_channel", "spatial_dino": "per_channel"},
        note="Reported combined configuration on the OmniObject3D subset. The depth front term uses "
             "per-channel standardisation here and whole-map standardisation in depth_t5_gso; this "
             "difference is in the original implementations and is kept."),
}


@dataclass(frozen=True)
class TrainConfig:
    """Independent GPAM training (identical for the three Era3D GPAMs)."""
    lr: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    accum_steps: int = 4                 # optimiser update every 4 objects
    steps: int = 10000                   # optimiser updates
    seed: int = 42
    aux_weight: float = AUX_WEIGHT
    front_std: str = "per_channel"       # training standardisation for BOTH spatial GPAMs
    note: str = ("Training always uses per-channel standardisation; the depth guidance "
                 "configurations depth_only and depth_t5_gso use whole-map standardisation at "
                 "sampling time. This training/inference difference is in the original code.")
