"""Load the frozen structure-stage models used by learned Flow-GPAM (inventory-verified, pinned source)."""

from __future__ import annotations

from pathlib import Path

import torch

from ..config import (
    PUBLISHED_SHA256,
    SS_DECODER_CKPT,
    SS_ENCODER_CKPT,
    SS_FLOW_CKPT,
    check_arch_json,
    check_pipeline_json,
)


def load_structure_stage(model_dir: Path, decoder_dir: Path, cond_kind: str, cond_path: Path,
                         with_flow: bool = True, device: str = "cuda", with_encoder: bool = False) -> dict:
    """SS flow (optional), SS decoder, DINOv3 conditioning model; every parameter frozen (requires_grad False)."""
    from ..inventory import verify_conditioning, verify_trellis_ss
    from ..upstream import ensure_upstream_importable, verify_module_origin

    ensure_upstream_importable()
    import trellis2.modules.image_feature_extractor as ife

    verify_module_origin(ife)
    from ..pilot import _freeze, _load_checked

    inv = {"trellis_ss": verify_trellis_ss(model_dir, decoder_dir),
           "conditioning": verify_conditioning(cond_kind, cond_path)}
    pj, _ = check_pipeline_json(Path(model_dir))
    out = {"inventory": inv, "pipeline_args": pj["args"]}
    out["decoder"] = _load_checked(Path(decoder_dir) / SS_DECODER_CKPT).to(device)
    if with_flow:
        out["flow"] = _load_checked(Path(model_dir) / SS_FLOW_CKPT).to(device)
    if with_encoder:
        from ..provenance import sha256_file

        stem = Path(decoder_dir) / SS_ENCODER_CKPT
        digest = sha256_file(Path(f"{stem}.safetensors"))
        if digest != PUBLISHED_SHA256[f"{SS_ENCODER_CKPT}.safetensors"]:
            raise RuntimeError(f"{stem}.safetensors sha256 {digest} != published")
        inv["ss_encoder"] = {"safetensors_sha256": digest,
                             "arch_json_sha256": check_arch_json(Path(f"{stem}.json"), f"{SS_ENCODER_CKPT}.json")}
        out["encoder"] = _load_checked(stem).to(device)
        _freeze(out["encoder"])
    cond = getattr(ife, pj["args"]["image_cond_model"]["name"])(model_name=str(cond_path))
    cond.model.to(device)
    out["cond_model"] = cond
    for m in [out["decoder"], cond.model] + ([out["flow"]] if with_flow else []):
        _freeze(m)
    return out


@torch.no_grad()
def cond_tokens(cond_model, image, resolution: int = 512) -> torch.Tensor:
    """Exactly Trellis2ImageTo3DPipeline.get_cond's positive branch: image_size = 512, model([image])."""
    cond_model.image_size = resolution
    return cond_model([image])


def frozen_report(*modules) -> dict:
    """Which parameters are trainable: must be none for generator/perception/decoder."""
    return {type(m).__name__: {"params": sum(p.numel() for p in m.parameters()),
                               "trainable": sum(p.numel() for p in m.parameters() if p.requires_grad)}
            for m in modules}
