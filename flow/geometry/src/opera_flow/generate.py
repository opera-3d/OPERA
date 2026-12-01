"""Full TRELLIS.2 1024_cascade geometry for every Plan A arm (GPU; run_exp only).

    python -m opera_flow.generate --arm b0|oracle_layout|oracle_aligned|g_depth|g_gtdepth \
        --input-protocol known_camera \
        --render-dir DIR --trellis-model-dir D --ss-decoder-dir D --cond-kind K --cond-path P \
        [--target-dir T --guidance-config configs/guidance/X.json --setting NAME|--setting-index N] \
        [--objects a,b] [--base-seed 0] [--run-tag repeat]

Geometry path = upstream Trellis2ImageTo3DPipeline.run(pipeline_type="1024_cascade") step by step
(trellis2_image_to_3d.py:536-591): preprocess_image -> get_cond(512), get_cond(1024) ->
sample_sparse_structure(cond_512, 32) -> sample_shape_slat_cascade(512 -> 1024) ->
decode_shape_slat -> Mesh.fill_holes (decode_latent:470-475). Differences, all deliberate and identical
for every arm:
  * per-stage seeds (provenance.stage_seed) instead of run()'s one global torch.manual_seed;
  * the TEXTURE stage is not run: it samples after the shape stage and never feeds back into the
    geometry (run():574-591, decode_latent:470-475); appearance is NOT produced and must not be
    evaluated; timings are geometry-path timings;
  * the mesh is written as a binary PLY in the TRELLIS.2 canonical frame (no GLB/texture export).
Arms:
  b0             stock SS sampler (FlowEulerGuidanceIntervalSampler, pipeline.json params)
  oracle_layout  DIRECT COORDINATE REPLACEMENT: the SS stage is skipped and its 32^3 output coords are
                 replaced by GT surface occupancy (render gt/<id>/ss_coords64.npy, max-pooled as the
                 cascade does). GT used explicitly; an upper bound, not a method, not endpoint guidance.
  oracle_aligned C8 ALIGNMENT ORACLE (contract Q3, TRAIN diagnostic): the stock SS stage runs exactly as b0 (same
                 seed); its decoded 64^3 layout must reproduce the stock 32^3 coords exactly; it is then warped by
                 the best global 6-parameter alignment to the GT occupancy (layout_align.fit_alignment, voxel IoU)
                 and max-pooled as the cascade does. GT used explicitly; an oracle, not a method.
  g_depth        PRACTICAL: decoder-endpoint guidance (sampler.py) of the stock SS flow toward the
                 partial-view target built from DAV2 + the B0 mesh (make_targets.py, no GT). Same SS
                 noise as B0 (same stage seed); identical to B0 outside the guidance window.
  g_gtdepth      ORACLE-DEPTH control: as g_depth, target depth from the GT mesh (labelled oracle).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from .config import (
    SHAPE_DECODER_CKPT,
    SHAPE_FLOW_512_CKPT,
    SHAPE_FLOW_1024_CKPT,
    SS_DECODER_CKPT,
    SS_FLOW_CKPT,
    check_pipeline_json,
)
from .provenance import sha256_file, stage_seed
from .upstream import PROJECT_ROOT

ARMS = ("b0", "oracle_layout", "oracle_aligned", "g_depth", "g_gtdepth")
ORACLE_ARMS = ("oracle_layout", "oracle_aligned")
GUIDED_ARMS = {"g_depth": "dav2_relative_inverse", "g_gtdepth": "gt_render_z"}
PROTOCOLS = ("known_camera", "historical_fronts")
DATASETS = ("gso30", "objaverse_calib", "objaverse_gpam", "toys4k", "omni100",   # toys4k / omni100: 2026-10-22 Toys4K two-arm run
            "custom")   # student target sets (handoff 2026-11-04): render_job --source-manifest or handoff make_image_set.py
PIPELINE_TYPE = "1024_cascade"
LR_RES, HR_RES, SS_CASCADE_RES = 512, 1024, 32  # trellis2_image_to_3d.py:541, 566-573
MAX_NUM_TOKENS = 49152                           # run() default


class GenerateError(RuntimeError):
    pass


def load_render_summary(render_dir: Path) -> dict:
    """Known-camera render set bound to the declared protocol and an authorised dataset."""
    from . import known_camera as kc

    summary = json.loads((Path(render_dir) / "summary.json").read_text())
    ds = summary.get("dataset")
    if ds not in DATASETS or summary.get("protocol") != kc.DATASET_PROTOCOL_IDS[ds]:
        raise GenerateError(f"render set is {ds}/{summary.get('protocol')}, expected one of "
                            f"{kc.DATASET_PROTOCOL_IDS}")
    if "set_gate" not in summary:
        raise GenerateError("render set has no final set_gate (render job incomplete)")
    return summary


def dataset_cohort(summary: dict) -> list[str]:
    if summary["dataset"] == "gso30":
        from .gso_pilot import load_gso30_pilot

        cohort = sorted(o.object_id for o in load_gso30_pilot(use="inference"))
    elif summary["dataset"] == "objaverse_gpam":
        from .gtlayout.val_renderset import load_gpam_split

        cohort = sorted(load_gpam_split(summary.get("split")))
    elif summary["dataset"] in ("toys4k", "omni100", "custom"):
        # data-prep render sets (render_job.py): the authorised cohort is the pool the render job recorded from the pinned
        # metadata (toys4k: Toys4k.csv, 3,229 instances; omni100: the Omni-100 tsv); the set may be a REQUESTED subset
        # (requested_ids), rendered in chunks. Every requested id must be in the pool; nothing else is authorised.
        cohort = sorted(summary.get("cohort_ids", []))
        if not cohort:
            raise GenerateError("render summary has no cohort_ids")
        req = summary.get("requested_ids") or []
        if any(x not in set(cohort) for x in req):
            raise GenerateError("render summary requested_ids outside its cohort_ids")
        return cohort
    else:
        from .objaverse_calib import load_calibration_manifest

        cohort = sorted(load_calibration_manifest(summary.get("split")))
    if sorted(summary.get("cohort_ids", [])) != cohort:
        raise GenerateError("render summary cohort_ids differ from the authorised cohort")
    return cohort


def input_problem(rec: dict | None, arm: str, oracle_diagnostic: bool = False) -> str | None:
    """None if the rendered input may be used by this arm, else the reason. Every arm needs the rendered
    input with the declared camera (checked by render_job) and a verified raw->normalized frame chain
    (needed to score it). The oracle additionally needs the S2 voxel-silhouette gate."""
    if rec is None or rec.get("status") != "rendered":
        return f"input not rendered ({(rec or {}).get('error', 'absent from render summary')})"
    val = rec.get("validation") or {}
    if not (val.get("raw_to_normalized") or {}).get("passed"):
        return "raw->normalized frame chain not verified"
    if arm in ORACLE_ARMS and not rec.get("validation_passed"):
        probs = val.get("problems", [])
        s2_only = bool(probs) and all(p.startswith("S2 ") for p in probs)
        if not (oracle_diagnostic and s2_only):
            return "render validation (S2) failed"
        # owner 2026-10-04: DIAGNOSTIC oracle allowed when S2 is the only failure (reported, not waived)
    return None


def cohort_inputs(args, requested: list[str], summary: dict | None = None) -> dict[str, tuple[Path, str] | str]:
    """EVERY authorised id -> (input path, sha256) or a reason string. Never silently drops an id.
    Practical-arm-safe: only input images and their recorded hashes are touched here."""
    if args.input_protocol == "historical_fronts":
        from .gso_pilot import load_gso30_pilot

        fronts = {o.object_id: (o.front.path, o.front.sha256) for o in load_gso30_pilot(use="inference")}
        if len(set(requested)) != len(requested) or any(x not in fronts for x in requested):
            raise GenerateError(f"duplicate or out-of-cohort ids in {requested}")
        return {i: fronts[i] for i in (requested or sorted(fronts))}
    summary = summary if summary is not None else load_render_summary(args.render_dir)
    cohort = dataset_cohort(summary)
    if len(set(requested)) != len(requested) or any(x not in cohort for x in requested):
        raise GenerateError(f"duplicate or out-of-cohort ids in {requested}")
    out: dict[str, tuple[Path, str] | str] = {}
    for oid in requested or cohort:
        rec = summary["objects"].get(oid)
        problem = input_problem(rec, args.arm, getattr(args, "oracle_diagnostic", False))
        out[oid] = problem if problem else (Path(args.render_dir) / "inputs" / oid / "input.png", rec["input_sha256"])
    return out


def oracle_coords64(render_dir: Path, summary: dict, oid: str, allow_s2_fail: bool = False) -> np.ndarray:
    """GT surface occupancy at 64^3, verified against the hashes recorded by the render job before use."""
    gdir = Path(render_dir) / "gt" / oid
    recorded = summary["objects"][oid]["gt_sha256"]
    for name in ("ss_coords64.npy", "normalized_mesh.npz", "validation.json", "render.json"):
        if sha256_file(gdir / name) != recorded[name]:
            raise GenerateError(f"{oid}: {name} differs from the render provenance")
    val = json.loads((gdir / "validation.json").read_text())
    probs = val.get("problems", [])
    if not val.get("passed") and not (allow_s2_fail and probs and all(p.startswith("S2 ") for p in probs)):
        raise GenerateError(f"{oid}: frame validation failed {probs}")
    c64 = np.load(gdir / "ss_coords64.npy")
    if c64.ndim != 2 or c64.shape[1] != 3 or len(c64) == 0:
        raise GenerateError(f"{oid}: empty or malformed GT occupancy {c64.shape}")
    return c64


def oracle_coords32(render_dir: Path, summary: dict, oid: str, allow_s2_fail: bool = False):
    import torch

    from . import canonical

    c64 = oracle_coords64(render_dir, summary, oid, allow_s2_fail)
    return torch.from_numpy(canonical.cascade_coords(canonical.dense(c64))).cuda().contiguous()


def load_guidance(path: Path, setting: str | None, index: int | None) -> tuple[str, object, dict]:
    """Guidance settings file: {"order": [names...], "settings": {name: {eta, t_window, n_iter, prox_beta}}}.
    Exactly one of setting / index (1-based into "order")."""
    from .endpoint_guidance import GuidanceSchedule

    d = json.loads(Path(path).read_text())
    order = d.get("order", [])
    if (setting is None) == (index is None):
        raise GenerateError("give exactly one of --setting / --setting-index")
    if index is not None:
        if not 1 <= index <= len(order):
            raise GenerateError(f"--setting-index {index} outside 1..{len(order)}")
        setting = order[index - 1]
    if setting not in d.get("settings", {}) or setting not in order:
        raise GenerateError(f"setting {setting!r} not declared in {path}")
    s = d["settings"][setting]
    sched = GuidanceSchedule(eta=float(s["eta"]), t_window=tuple(float(x) for x in s["t_window"]),
                             n_iter=int(s["n_iter"]), prox_beta=float(s.get("prox_beta", 0.0)))
    return setting, sched, {"path": str(path), "sha256": sha256_file(path), "setting": setting, "values": s}


def load_target_set(target_dir: Path, arm: str, render_sha: str, base_seed: int) -> dict:
    rec = json.loads((Path(target_dir) / "summary.json").read_text())
    if rec.get("depth_kind") != GUIDED_ARMS[arm]:
        raise GenerateError(f"target set is {rec.get('depth_kind')!r}; arm {arm} needs {GUIDED_ARMS[arm]!r}")
    if rec.get("render_summary_sha256") != render_sha:
        raise GenerateError("target set was built from a different render set")
    if rec.get("base_seed") != base_seed:
        raise GenerateError(f"target set built from the seed-{rec.get('base_seed')} baseline, run is seed {base_seed}")
    if "summary" not in rec:
        raise GenerateError("target set has no final summary")
    return rec


def build_pipeline(args):
    from .upstream import ensure_upstream_importable, verify_module_origin

    ensure_upstream_importable()  # pinned clean checkout first; refuses a foreign trellis2
    import trellis2.modules.image_feature_extractor as image_feature_extractor
    import trellis2.pipelines.samplers as samplers
    import trellis2.pipelines.trellis2_image_to_3d as t2p
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

    for mod in (image_feature_extractor, samplers, t2p):
        verify_module_origin(mod)

    from .pilot import _freeze, _load_checked

    pj, _ = check_pipeline_json(Path(args.trellis_model_dir))
    a = pj["args"]
    md, dd = Path(args.trellis_model_dir), Path(args.ss_decoder_dir)
    models = {
        "sparse_structure_flow_model": _load_checked(md / SS_FLOW_CKPT),
        "sparse_structure_decoder": _load_checked(dd / SS_DECODER_CKPT),
        "shape_slat_flow_model_512": _load_checked(md / SHAPE_FLOW_512_CKPT),
        "shape_slat_flow_model_1024": _load_checked(md / SHAPE_FLOW_1024_CKPT),
        "shape_slat_decoder": _load_checked(md / SHAPE_DECODER_CKPT),
    }
    cond_model = getattr(image_feature_extractor, a["image_cond_model"]["name"])(model_name=str(args.cond_path))
    for m in [*models.values(), cond_model.model]:
        _freeze(m)
    ss = a["sparse_structure_sampler"]
    if args.arm in GUIDED_ARMS:
        from .sampler import EndpointGuidedFlowEulerGuidanceIntervalSampler

        if ss["name"] != "FlowEulerGuidanceIntervalSampler":
            raise GenerateError(f"pipeline.json SS sampler is {ss['name']}, guided subclass expects the stock one")
        ss_sampler = EndpointGuidedFlowEulerGuidanceIntervalSampler(**ss["args"])
    else:
        ss_sampler = getattr(samplers, ss["name"])(**ss["args"])
    pipe = Trellis2ImageTo3DPipeline(
        models=models,
        sparse_structure_sampler=ss_sampler,
        shape_slat_sampler=getattr(samplers, a["shape_slat_sampler"]["name"])(**a["shape_slat_sampler"]["args"]),
        sparse_structure_sampler_params=ss["params"],
        shape_slat_sampler_params=a["shape_slat_sampler"]["params"],
        shape_slat_normalization=a["shape_slat_normalization"],
        image_cond_model=cond_model, rembg_model=None, low_vram=False,
        default_pipeline_type=PIPELINE_TYPE,
    )
    pipe.cuda()
    return pipe


class LastOutput:
    """Forward hook keeping the SS decoder's most recent output (the final layout decode)."""

    def __init__(self):
        self.value = None

    def __call__(self, module, inputs, output):
        self.value = output.detach()


def target_agreement(layout64: np.ndarray, labels: np.ndarray) -> dict:
    """Mechanism diagnostic: how the 64^3 layout agrees with a target's labelled voxels."""
    occ, free = labels == 1, labels == 0
    return {"target_occupied_hit": float(layout64[occ].mean()) if occ.any() else None,
            "target_free_violated": float(layout64[free].mean()) if free.any() else None}


def generate_one(pipe, args, oid: str, image_path: Path, image_sha: str, out: Path, summary: dict | None,
                 guided: dict | None = None) -> dict:
    import torch
    import trimesh
    from PIL import Image

    from . import canonical
    from .depth_perception import pixel_sha256

    if sha256_file(image_path) != image_sha:
        raise GenerateError(f"{image_path} changed since it was recorded")
    rgba = Image.open(image_path)
    if rgba.mode != "RGBA" or bool(np.all(np.asarray(rgba)[:, :, 3] == 255)):
        raise GenerateError(f"{oid}: input must be RGBA with a real alpha (rembg is not used)")
    extra: dict = {}
    labels = None
    hook = LastOutput()
    handle = pipe.models["sparse_structure_decoder"].register_forward_hook(hook)
    try:
        if guided is not None:
            from .endpoint_guidance import EndpointGuidance
            from .targets import MaskedOccupancyBCE, load_target

            trec = guided["targets"]["objects"].get(oid, {"status": "absent"})
            if trec.get("status") != "built":
                raise GenerateError(f"{oid}: no target ({trec.get('status')}: {trec.get('error', '')})")
            if sha256_file(Path(trec["target"])) != trec["target_sha256"]:
                raise GenerateError(f"{oid}: target file changed since it was built")
            target = load_target(Path(trec["target"]), oid, image_sha)
            labels = target.labels
            guidance = EndpointGuidance(decoder=pipe.models["sparse_structure_decoder"],
                                        objective=MaskedOccupancyBCE(target, device="cuda"),
                                        schedule=guided["schedule"])
            pipe.sparse_structure_sampler.endpoint_guidance = guidance
            extra["target_sha256"] = trec["target_sha256"]
            extra["target_counts"] = target.counts
            extra["target_generator_in_audited_list"] = target.quality_ready
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.no_grad():
            image = pipe.preprocess_image(rgba)
            cond_512, cond_1024 = pipe.get_cond([image], 512), pipe.get_cond([image], 1024)
            seeds = {s: stage_seed(args.base_seed, oid, s) for s in ("sparse_structure", "shape_slat")}
            torch.cuda.synchronize()
            t_ss = time.perf_counter()
            if args.arm == "oracle_layout":
                diag = bool(getattr(args, "oracle_diagnostic", False))
                layout64 = canonical.dense(oracle_coords64(Path(args.render_dir), summary, oid, diag))
                coords = oracle_coords32(Path(args.render_dir), summary, oid, diag)
                layout_source = ("GT surface occupancy (coordinate replacement; SS flow and decoder bypassed)"
                                 + (" - DIAGNOSTIC oracle: S2 not met, frame verified by raw chain" if diag else ""))
            else:
                torch.manual_seed(seeds["sparse_structure"])
                coords = pipe.sample_sparse_structure(cond_512, SS_CASCADE_RES, 1, {})
                if hook.value is None:
                    raise GenerateError("SS decoder hook captured nothing")
                logits = hook.value.float()
                if not torch.isfinite(logits).all():
                    raise GenerateError(f"{oid}: non-finite SS decoder logits")
                layout64 = (logits[0, 0] > 0).cpu().numpy()
                layout_source = ("stock SS flow + SS decoder (>0) + max_pool 2" if guided is None else
                                 "endpoint-guided SS flow + SS decoder (>0) + max_pool 2")
                if args.arm == "oracle_aligned":
                    from .layout_align import fit_alignment, warp

                    stock32 = canonical.cascade_coords(layout64)
                    got = coords.cpu().numpy().astype(np.int64)
                    if not np.array_equal(np.unique(stock32, axis=0), np.unique(got, axis=0)):
                        raise GenerateError(f"{oid}: decoded layout does not reproduce the stock 32^3 coords")
                    diag = bool(getattr(args, "oracle_diagnostic", False))
                    gt64 = canonical.dense(oracle_coords64(Path(args.render_dir), summary, oid, diag))
                    fit = fit_alignment(layout64, gt64)
                    np.save(out / f"{oid}__layout64_stock.npy", np.argwhere(layout64).astype(np.int16))
                    layout64 = warp(layout64, np.array(fit["params"]), np.array(fit["centre"]))
                    if not layout64.any():
                        raise GenerateError(f"{oid}: aligned layout is empty")
                    coords = torch.from_numpy(canonical.cascade_coords(layout64)).cuda().contiguous()
                    extra["alignment_oracle"] = {**fit, "stock_coords_reproduced": True,
                                                 "n_stock_coords32": int(len(got))}
                    layout_source = ("stock SS flow + SS decoder (>0), warped by the best 6-parameter alignment to GT "
                                     "(C8 TRAIN oracle) + max_pool 2" + (" - DIAGNOSTIC: S2 not met" if diag else ""))
            torch.cuda.synchronize()
            ss_seconds = time.perf_counter() - t_ss
            if coords.shape[0] == 0:
                raise GenerateError(f"{oid}: empty sparse structure")
            np.save(out / f"{oid}__ss_coords32.npy", coords.cpu().numpy())
            np.save(out / f"{oid}__layout64.npy", np.argwhere(layout64).astype(np.int16))
            torch.manual_seed(seeds["shape_slat"])
            slat, res = pipe.sample_shape_slat_cascade(
                cond_512, cond_1024, pipe.models["shape_slat_flow_model_512"],
                pipe.models["shape_slat_flow_model_1024"], LR_RES, HR_RES, coords, {}, MAX_NUM_TOKENS)
            meshes, _subs = pipe.decode_shape_slat(slat, res)
            mesh = meshes[0]
            mesh.fill_holes()
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
    finally:
        handle.remove()
        g = getattr(pipe.sparse_structure_sampler, "endpoint_guidance", None)
        if g is not None:
            extra["guidance_trace"] = g.trace
            pipe.sparse_structure_sampler.endpoint_guidance = None
    v = mesh.vertices.detach().float().cpu().numpy()
    f = mesh.faces.detach().cpu().numpy().astype(np.int64)
    if not np.isfinite(v).all() or len(f) == 0:
        raise GenerateError(f"{oid}: degenerate mesh (finite={bool(np.isfinite(v).all())}, faces={len(f)})")
    ply = out / f"{oid}__mesh.ply"
    trimesh.Trimesh(v, f, process=False).export(ply)
    if labels is not None:
        extra["target_agreement"] = target_agreement(layout64, labels)
    return {"status": "generated", "arm": args.arm, "input": str(image_path), "input_sha256": image_sha,
            "preprocessed_pixel_sha256": pixel_sha256(image),
            "seeds": seeds, "layout_source": layout_source, "n_layout64": int(layout64.sum()),
            "n_coords32": int(coords.shape[0]), "hr_resolution": int(res), "vertices": int(len(v)),
            "faces": int(len(f)), "mesh": str(ply), "mesh_sha256": sha256_file(ply),
            "layout64": str(out / f"{oid}__layout64.npy"),
            "frame": "TRELLIS.2 canonical (Blender world, Z up)",
            "seconds_geometry_path": round(seconds, 2), "seconds_ss_stage": round(ss_seconds, 3),
            "peak_cuda_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3), **extra}


def main(argv: list[str] | None = None, env: dict | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--input-protocol", required=True, choices=PROTOCOLS)
    p.add_argument("--render-dir", type=Path)
    for name in ("--trellis-model-dir", "--ss-decoder-dir", "--cond-path"):
        p.add_argument(name, required=True, type=Path)
    p.add_argument("--cond-kind", required=True, choices=("hub_snapshot", "local_conversion"))
    p.add_argument("--objects", default="")
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--run-tag", default="", help="distinguishes an identical-config repeat (e.g. 'repeat')")
    p.add_argument("--oracle-diagnostic", action="store_true",
                   help="owner 2026-10-04: run the oracle where S2 is the ONLY failed check, labelled diagnostic")
    p.add_argument("--target-dir", type=Path)
    p.add_argument("--guidance-config", type=Path)
    p.add_argument("--setting")
    p.add_argument("--setting-index", type=int)
    a = p.parse_args(argv)
    if a.input_protocol == "known_camera" and a.render_dir is None:
        p.error("--render-dir is required for --input-protocol known_camera")
    if a.arm != "b0" and a.input_protocol != "known_camera":
        p.error(f"{a.arm} needs the known-camera render set")
    if (a.arm in GUIDED_ARMS) != bool(a.target_dir and a.guidance_config):
        p.error("guided arms need --target-dir and --guidance-config; other arms take neither")
    if a.oracle_diagnostic and (a.arm not in ORACLE_ARMS or a.run_tag != "diag"):
        p.error("--oracle-diagnostic is only for the oracle arms and requires --run-tag diag (labels every row)")
    if a.run_tag and not a.run_tag.replace("_", "").isalnum():
        p.error("--run-tag must be alphanumeric/underscore")

    from .preflight import CONDITIONING_CAVEAT
    from .runexp import RunExpError, wait_for_run_exp_meta

    try:
        exp_dir, meta = wait_for_run_exp_meta(PROJECT_ROOT, env=env)
    except RunExpError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    environ = os.environ if env is None else env
    job = environ.get("SLURM_ARRAY_JOB_ID") or environ.get("SLURM_JOB_ID")
    task = environ.get("SLURM_ARRAY_TASK_ID", "0")
    guided = None
    setting_name = ""
    if a.arm in GUIDED_ARMS:
        try:
            setting_name, schedule, guidance_rec = load_guidance(a.guidance_config, a.setting, a.setting_index)
        except (GenerateError, OSError, ValueError, KeyError) as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 2
    summary = load_render_summary(a.render_dir) if a.input_protocol == "known_camera" else None
    dtag = "gso30" if summary is None else summary["dataset"] + (f"_{summary['split']}" if summary.get("split") else "")
    gtag = ""
    if a.arm in GUIDED_ARMS:  # guidance file + target-set identity in the root (pitfalls P1)
        gtag = f"{a.guidance_config.stem}-{setting_name}_tgt{Path(a.target_dir).name.rsplit('_job', 1)[-1]}"
    name = "_".join(x for x in (f"gen_{a.arm}", a.input_protocol, dtag, f"seed{a.base_seed}", gtag, a.run_tag,
                                f"job{job}", f"task{task}") if x)
    out = exp_dir / "outputs" / name
    if out.exists() and any(out.iterdir()):
        print(f"REFUSED: {out} not empty", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    record = {"arm": a.arm, "input_protocol": a.input_protocol,
              "dataset": None if summary is None else summary["dataset"],
              "split": None if summary is None else summary.get("split"), "base_seed": a.base_seed,
              "run_tag": a.run_tag, "setting": setting_name or None,
              "pipeline_type": PIPELINE_TYPE, "run_exp_id": meta.get("id"),
              "opera_flow_commit": meta["git"]["commit"], "conditioning_caveat": CONDITIONING_CAVEAT,
              "declared_variant": {
                  "geometry_only": "texture stage not run; timings are geometry-path timings, not full run()",
                  "stage_seeds": "per-stage seeds (provenance.stage_seed) instead of run()'s single global seed; "
                                 "identical rule for every arm",
                  "camera": "known_camera inputs are a camera-conditioned benchmark (one declared global "
                            "camera), not estimated-camera generalisation",
                  "target_generator": "targets.AUDITED_TARGET_GENERATORS is empty: the practical target generator "
                                      "is verified by synthetic tests and code review only, not by an end-to-end "
                                      "audit; per-object flag target_generator_in_audited_list records this"},
              "objects": {}}
    try:
        from .inventory import verify_conditioning, verify_trellis_full

        record["inventory"] = {"trellis": verify_trellis_full(a.trellis_model_dir, a.ss_decoder_dir),
                               "conditioning": verify_conditioning(a.cond_kind, a.cond_path)}
        if summary is not None:
            record["render_summary_sha256"] = sha256_file(a.render_dir / "summary.json")
            record["render_set_gate"] = summary["set_gate"]
        if a.arm in GUIDED_ARMS:
            targets = load_target_set(a.target_dir, a.arm, record["render_summary_sha256"], a.base_seed)
            record["guidance"] = guidance_rec
            record["target_set"] = {"dir": str(a.target_dir),
                                    "summary_sha256": sha256_file(a.target_dir / "summary.json"),
                                    "baseline_generation_sha256": targets["baseline_generation_sha256"],
                                    "depth_kind": targets["depth_kind"], "gt_use": targets["gt_use"]}
            guided = {"targets": targets, "schedule": schedule}
        inputs = cohort_inputs(a, [x for x in a.objects.split(",") if x], summary)
        if not any(not isinstance(v, str) for v in inputs.values()):
            raise GenerateError("no usable inputs in the requested cohort")
        pipe = build_pipeline(a)
    except Exception as e:  # nothing generated: recorded and refused
        record["fatal"] = f"{type(e).__name__}: {e}"
        (out / "generation.json").write_text(json.dumps(record, indent=1, default=str))
        print(f"REFUSED: {record['fatal']}", file=sys.stderr)
        return 3
    for oid, item in inputs.items():
        if isinstance(item, str):
            record["objects"][oid] = {"status": "input_unavailable", "error": item}
        else:
            try:
                record["objects"][oid] = generate_one(pipe, a, oid, item[0], item[1], out, summary, guided)
            except Exception as e:  # every object keeps a row
                record["objects"][oid] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        (out / "generation.json").write_text(json.dumps(record, indent=1, default=str))
    failed = sorted(k for k, v in record["objects"].items() if v["status"] != "generated")
    record["summary"] = {"requested": len(inputs), "generated": len(inputs) - len(failed), "failed": failed}
    (out / "generation.json").write_text(json.dumps(record, indent=1, default=str))
    return 0 if not failed else 3


if __name__ == "__main__":
    sys.exit(main())
