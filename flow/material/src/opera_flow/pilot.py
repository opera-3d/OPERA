"""Development-pilot CLI for the sparse-structure stage only.

    python -m opera_flow.pilot --config pilot.yaml --dry-run   # validate + write plan.json
    python -m opera_flow.pilot --config pilot.yaml             # GPU run, ONLY inside a run_exp.sh job

--dry-run is exercised by the CPU test suite and reports a readiness verdict
with explicit blockers. The GPU path follows the upstream APIs read at the
pinned revision but HAS NOT BEEN EXECUTED. It refuses to start unless:
  * it runs inside a job launched by Research/Automation/run_exp.sh from this
    exact clean commit (runexp.py);
  * the DINOv3 conditioning model is a verified official snapshot or the identified local conversion;
  * for the guided arm, every target comes from an audited generator (none exists yet).
It runs only the sparse-structure stage and writes occupied coordinates; later
stages, meshes and metrics are out of scope for P0.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .config import (
    PINNED_COND_REPO,
    PUBLISHED_SHA256,
    SS_DECODER_CKPT,
    SS_FLOW_CKPT,
    ConfigError,
    PilotConfig,
    check_arch_json,
    check_pipeline_json,
    load_config,
)
from .inventory import InventoryError, verify_conditioning
from .legacy import LegacyCohortError, pinned_legacy_ids
from .manifest import load_dev_manifest
from .provenance import git_state, sha256_file, stage_seed
from .runexp import RunExpError, wait_for_run_exp_meta
from .targets import TargetContractError, load_target
from .upstream import PROJECT_ROOT, ensure_upstream_importable

# Buffers the upstream modules register themselves and that a checkpoint need not carry.
_DERIVED_BUFFERS = {"rope_phases", "pos_emb"}


def _checkpoint_stems(cfg: PilotConfig) -> dict[str, Path]:
    return {SS_FLOW_CKPT: cfg.model_dir / SS_FLOW_CKPT, SS_DECODER_CKPT: cfg.ss_decoder_dir / SS_DECODER_CKPT}


def build_plan(cfg: PilotConfig) -> dict:
    """Validate every input, hash every pinned file, and return the provenance + readiness record."""
    upstream_commit = ensure_upstream_importable()
    _, legacy_record = pinned_legacy_ids()
    objects = load_dev_manifest(cfg.manifest, list(cfg.extra_legacy_lists))
    targets = {}
    for o in objects:
        t = load_target(o.target_path, o.object_id, o.image_sha256)
        if t.mode != cfg.target_mode:
            raise TargetContractError(
                f"{o.object_id}: target mode {t.mode!r} != config target_mode {cfg.target_mode!r}")
        targets[o.object_id] = t

    pipeline_json, pipeline_sha = check_pipeline_json(cfg.model_dir)
    checkpoints = {}
    for rel, stem in _checkpoint_stems(cfg).items():
        weights = Path(f"{stem}.safetensors")
        if not weights.is_file():
            raise ConfigError(f"checkpoint {weights} must exist locally")
        digest = sha256_file(weights)
        if digest != PUBLISHED_SHA256[f"{rel}.safetensors"]:
            raise ConfigError(f"{weights}: sha256 {digest} != published {PUBLISHED_SHA256[f'{rel}.safetensors']}")
        checkpoints[rel] = {
            "safetensors": {"path": str(weights), "sha256": digest},
            "arch_json": {"path": f"{stem}.json", "sha256": check_arch_json(Path(f"{stem}.json"), f"{rel}.json")},
        }

    blockers = []
    conditioning = None
    if cfg.cond_path is None:
        blockers.append("conditioning model not set: upstream.conditioning needs kind (hub_snapshot | "
                        f"local_conversion) and path for {PINNED_COND_REPO}")
    else:
        try:
            conditioning = verify_conditioning(cfg.cond_kind, cfg.cond_path)
        except InventoryError as e:
            raise ConfigError(str(e)) from e
    if cfg.arm == "endpoint_guided":
        unaudited = sorted(oid for oid, t in targets.items() if not t.quality_ready)
        if unaudited:
            blockers.append(f"{len(unaudited)} target(s) come from a generator not in AUDITED_TARGET_GENERATORS "
                            "(mechanism use only)")

    return {
        "description": cfg.description,
        "arm": cfg.arm,
        "target_mode": cfg.target_mode,
        "pipeline_type": cfg.pipeline_type,
        "ss_resolution": cfg.ss_resolution,
        "guidance": None if cfg.guidance is None else {
            "eta": cfg.guidance.eta, "t_window": list(cfg.guidance.t_window),
            "n_iter": cfg.guidance.n_iter, "prox_beta": cfg.guidance.prox_beta,
            "t_min_safe": cfg.guidance.t_min_safe,
        },
        "config": {"path": str(cfg.source_path), "sha256": sha256_file(cfg.source_path)},
        "manifest": {"path": str(cfg.manifest), "sha256": sha256_file(cfg.manifest), "n_objects": len(objects)},
        "legacy_denial": {
            "pinned_cohorts": legacy_record,
            "extra_lists": [{"path": str(p), "sha256": sha256_file(p)} for p in cfg.extra_legacy_lists],
            "note": "ID-level denial only; content-level deduplication still required",
        },
        "upstream": {"trellis2_commit": upstream_commit,
                     "pipeline_json_sha256": pipeline_sha,
                     "sparse_structure_sampler": pipeline_json["args"]["sparse_structure_sampler"]},
        "checkpoints": checkpoints,
        "conditioning": conditioning,
        "opera_flow_git": git_state(PROJECT_ROOT),
        "readiness": {"gpu_execution_ready": not blockers, "blockers": blockers},
        "objects": [
            {
                "object_id": o.object_id,
                "image_sha256": o.image_sha256,
                "target_sha256": o.target_sha256,
                "target_kind": targets[o.object_id].kind,
                "target_generator": list(targets[o.object_id].generator),
                "target_counts": targets[o.object_id].counts,
                "seeds": {"sparse_structure": stage_seed(cfg.base_seed, o.object_id, "sparse_structure")},
            }
            for o in objects
        ],
    }


def _prepare_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise ConfigError(f"output_dir {path} is not empty; refusing to mix runs")
    path.mkdir(parents=True, exist_ok=True)


def _freeze(module) -> None:
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)


def _load_checked(path_stem: Path):
    """upstream models.from_pretrained uses strict=False; re-check the keys ourselves."""
    from safetensors.torch import load_file
    from trellis2 import models as tmodels

    model = tmodels.from_pretrained(str(path_stem))
    file_keys = set(load_file(f"{path_stem}.safetensors").keys())
    model_keys = set(model.state_dict().keys())
    missing = {k for k in model_keys - file_keys if k.split(".")[-1] not in _DERIVED_BUFFERS}
    unexpected = file_keys - model_keys
    if missing or unexpected:
        raise ConfigError(f"{path_stem}: missing keys {sorted(missing)[:5]}, unexpected {sorted(unexpected)[:5]}")
    return model


def run(cfg: PilotConfig, plan: dict, out_dir: Path) -> None:  # pragma: no cover - requires CUDA + checkpoints
    """UNEXECUTED GPU path. Sparse-structure stage only."""
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from trellis2.modules import image_feature_extractor
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

    from .endpoint_guidance import EndpointGuidance
    from .sampler import EndpointGuidedFlowEulerGuidanceIntervalSampler
    from .targets import MaskedOccupancyBCE

    if not plan["readiness"]["gpu_execution_ready"]:
        raise ConfigError(f"GPU execution blocked: {plan['readiness']['blockers']}")
    if not torch.cuda.is_available():
        raise ConfigError("CUDA is required for the GPU path")
    ss = plan["upstream"]["sparse_structure_sampler"]
    if ss["name"] != "FlowEulerGuidanceIntervalSampler":
        raise ConfigError(f"unexpected sparse-structure sampler {ss['name']!r}")
    ic = json.loads((cfg.model_dir / "pipeline.json").read_text())["args"]["image_cond_model"]

    flow = _load_checked(cfg.model_dir / SS_FLOW_CKPT)
    decoder = _load_checked(cfg.ss_decoder_dir / SS_DECODER_CKPT)
    # Load DINOv3 from the verified local snapshot, never by mutable hub name.
    cond_model = getattr(image_feature_extractor, ic["name"])(model_name=str(cfg.cond_path))
    for m in (flow, decoder, cond_model.model):
        _freeze(m)
    sampler = EndpointGuidedFlowEulerGuidanceIntervalSampler(**ss["args"])
    pipe = Trellis2ImageTo3DPipeline(
        models={"sparse_structure_flow_model": flow, "sparse_structure_decoder": decoder},
        sparse_structure_sampler=sampler,
        sparse_structure_sampler_params=ss["params"],
        image_cond_model=cond_model,
        rembg_model=None,
        low_vram=False,
    )
    pipe.cuda()
    (out_dir / "runtime_env.json").write_text(json.dumps({
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
    }, indent=1))

    objects = {o.object_id: o for o in load_dev_manifest(cfg.manifest, list(cfg.extra_legacy_lists))}
    for rec in plan["objects"]:
        oid = rec["object_id"]
        stem = str(out_dir / f"{oid}__{cfg.arm}__{cfg.target_mode}__seed{cfg.base_seed}")
        npz_path, json_path = Path(stem + ".npz"), Path(stem + ".json")
        if npz_path.exists():
            raise ConfigError(f"{npz_path} already exists")
        image = Image.open(objects[oid].image_path)
        if image.mode != "RGBA" or np.all(np.asarray(image)[:, :, 3] == 255):
            raise ConfigError(f"{oid}: input must be RGBA with a real alpha mask (rembg is deliberately not loaded)")
        image = pipe.preprocess_image(image)
        cond = pipe.get_cond([image], 512)

        if cfg.arm == "endpoint_guided":
            target = load_target(objects[oid].target_path, oid, objects[oid].image_sha256)
            sampler.endpoint_guidance = EndpointGuidance(
                decoder=decoder, objective=MaskedOccupancyBCE(target, device="cuda"), schedule=cfg.guidance)
        else:
            sampler.endpoint_guidance = None

        seed = rec["seeds"]["sparse_structure"]
        torch.manual_seed(seed)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            coords = pipe.sample_sparse_structure(cond, cfg.ss_resolution, 1, {})
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        np.savez_compressed(npz_path, coords=coords.cpu().numpy())
        trace = [] if sampler.endpoint_guidance is None else sampler.endpoint_guidance.trace
        json_path.write_text(json.dumps({
            "object_id": oid, "arm": cfg.arm, "target_mode": cfg.target_mode,
            "sparse_structure_seed": seed, "n_coords": int(coords.shape[0]),
            "ss_stage_seconds": elapsed, "guidance_trace": trace,
        }, indent=1))


REFUSALS = (ConfigError, TargetContractError, LegacyCohortError, RunExpError, ValueError, RuntimeError)


def main(argv: list[str] | None = None, env: dict | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true", help="validate inputs and write plan.json only")
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            cfg = load_config(args.config)
            plan = build_plan(cfg)
            _prepare_output_dir(cfg.output_dir)
            (cfg.output_dir / "plan.json").write_text(json.dumps(plan, indent=1))
            r = plan["readiness"]
            print(f"dry run OK: {len(plan['objects'])} objects; gpu_execution_ready={r['gpu_execution_ready']}")
            for b in r["blockers"]:
                print(f"  BLOCKER: {b}")
            return 0
        # GPU path: the launcher check comes first, before any heavy work.
        exp_dir, meta = wait_for_run_exp_meta(PROJECT_ROOT, env=env)
        cfg = load_config(args.config)
        plan = build_plan(cfg)
        if not plan["readiness"]["gpu_execution_ready"]:
            raise ConfigError(f"GPU execution blocked: {plan['readiness']['blockers']}")
        environ = env if env is not None else os.environ
        job = environ.get("SLURM_ARRAY_JOB_ID") or environ.get("SLURM_JOB_ID")
        task = environ.get("SLURM_ARRAY_TASK_ID", "0")
        out_dir = exp_dir / "outputs" / f"ss_{cfg.arm}_{cfg.target_mode}_job{job}_task{task}"
        _prepare_output_dir(out_dir)
        plan["run_exp"] = {"exp_dir": str(exp_dir), "id": meta.get("id"), "slurm_job_id": job, "task": task}
        (out_dir / "plan.json").write_text(json.dumps(plan, indent=1))
        run(cfg, plan, out_dir)
    except REFUSALS as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
