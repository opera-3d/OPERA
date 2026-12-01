"""GPU preflight for the GSO-30 Plan A campaign (milestone 1). Runs ONLY inside a run_exp.sh job.

    python -m opera_flow.preflight --trellis-model-dir D --ss-decoder-dir D --cond-kind K --cond-path P \
        --dav2-source D --dav2-weights F [--object alarm] [--base-seed 0]

Checks, each appended to report.json as soon as it finishes (pitfalls P5):
  launcher     run_exp.sh meta.json matches this job + clean commit (before any heavy work)
  environment  versions, GPU, CUDA-extension imports (o_voxel, flex_gemm), upstream origin
  inventory    TRELLIS.2 SS flow/decoder (+ JSONs, pipeline.json), DINOv3 conditioning, DAV2 source/weights
  gso_manifest gso30_pilot manifest, use="inference", fronts only (no GT), files rehashed
  dav2         real DAV2 path_3 extraction on one real GSO front via the stock TRELLIS.2 shared input, twice
  ss_equivalence  stock A, stock repeat B (control), guided-unset C, guided eta=0 D on the same seed
No GT asset is opened. Uses one object (default "alarm") for input-conditioned inference only.
Dependent checks are SKIPPED (recorded with reasons) when a prerequisite did not pass, so no model is
loaded after its inventory failed. Exit 0 only if every check passes; 3 if any check failed, was
inconclusive or was skipped (report still written).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

from .upstream import PROJECT_ROOT

SENTINEL_MSG = "eta=0 preflight objective must never be evaluated"
CONDITIONING_CAVEAT = ("DINOv3 local_conversion: only the WEIGHTS equal the official facebook/dinov3-vitl16-"
                       "pretrain-lvd1689m@ea8dc28 bytes; config.json parity with the official config is UNVERIFIED")


def equivalence_verdict(a, b, c, d) -> dict:
    """P19: equality claims are decided only when the repeat control (a vs b) is bitwise equal."""
    import torch

    def cmp(x, y):
        return {"bitwise_equal": bool(torch.equal(x, y)), "max_abs_diff": float((x.float() - y.float()).abs().max())}

    nonfinite = [n for n, x in (("stock", a), ("stock_repeat", b), ("guided_unset", c), ("guided_eta0", d))
                 if not bool(torch.isfinite(x).all())]
    if nonfinite:  # bitwise-equal inf/NaN tensors must never count as a pass
        return {"verdict": f"fail: non-finite sampler output in {nonfinite}", "nonfinite": nonfinite,
                "passed": False}
    out = {"control_stock_repeat": cmp(a, b), "stock_vs_guided_unset": cmp(a, c), "stock_vs_guided_eta0": cmp(a, d)}
    if not out["control_stock_repeat"]["bitwise_equal"]:
        out["verdict"] = "inconclusive: stock sampling is not bitwise repeatable on this node"
    elif out["stock_vs_guided_unset"]["bitwise_equal"] and out["stock_vs_guided_eta0"]["bitwise_equal"]:
        out["verdict"] = "pass: guided sampler with guidance off equals stock bitwise"
    else:
        out["verdict"] = "fail: guided sampler with guidance off differs from a deterministic stock run"
    out["passed"] = out["verdict"].startswith("pass")
    return out


def layout_check(logits) -> dict:
    """Decoded SS layout must come from finite logits and be non-empty (trellis2_image_to_3d.py:227-233)."""
    import torch

    finite = bool(torch.isfinite(logits).all())
    occ64 = logits > 0
    occ32 = torch.nn.functional.max_pool3d(occ64.float(), 2, 2, 0) > 0.5  # cascade resolution, :230-232
    out = {"logits_finite": finite, "occupied_64": int(occ64.sum()), "occupied_32": int(occ32.sum())}
    problems = ([] if finite else ["non-finite decoder logits"]) + ([] if out["occupied_64"] else ["empty layout"])
    out["layout_problems"] = problems
    out["passed"] = not problems
    return out


def dav2_repeat_check(first, second) -> dict:
    """Two extractions of the same image. Any difference makes the determinism check INCONCLUSIVE,
    never passed: no tolerance is assumed without measured evidence."""
    import torch

    equal = bool(torch.equal(first, second))
    finite = bool(torch.isfinite(first).all() and torch.isfinite(second).all())
    out = {"finite": finite, "repeat_bitwise_equal": equal,
           "repeat_max_abs_diff": float((first.float() - second.float()).abs().max()) if finite else None}
    if not finite:
        out["status"] = "failed"
    elif not equal:
        out["status"] = "inconclusive"
        out["note"] = "repeat extraction differs; no tolerance accepted without evidence"
    else:
        out["status"] = "passed"
    return out


class Report:
    def __init__(self, path: Path, header: dict):
        self.path, self.data = path, {**header, "checks": {}}
        self._write()

    def _write(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, default=str))
        tmp.replace(self.path)

    def run(self, name: str, fn, requires: tuple[str, ...] = ()):
        """Run one check unless a prerequisite did not pass; skipped checks count as failures."""
        unmet = [r for r in requires if not self.data["checks"].get(r, {}).get("passed")]
        if unmet:
            self.data["checks"][name] = {"passed": False, "status": "skipped",
                                         "reason": f"prerequisite(s) not passed: {unmet}"}
            self._write()
            return None
        t0 = time.perf_counter()
        try:
            result = fn()
            status = "passed"
            if isinstance(result, dict):
                status = result.pop("status", None) or ("passed" if result.pop("passed", True) else "failed")
                result.pop("passed", None)
            entry = {"passed": status == "passed", "status": status, "result": result}
        except Exception as e:  # recorded, never swallowed silently: the check is marked failed
            entry = {"passed": False, "status": "failed", "error": f"{type(e).__name__}: {e}",
                     "traceback": traceback.format_exc()[-4000:]}
            result = None
        entry["seconds"] = round(time.perf_counter() - t0, 3)
        self.data["checks"][name] = entry
        self._write()
        return result if entry["passed"] else None

    def finish(self) -> int:
        failed = [k for k, v in self.data["checks"].items() if not v["passed"]]
        self.data["summary"] = {"all_passed": not failed, "failed": failed}
        self._write()
        return 0 if not failed else 3


def _environment() -> dict:
    import importlib

    import torch

    from .upstream import ensure_upstream_importable

    commit = ensure_upstream_importable()
    mods = {}
    for m in ("transformers", "PIL", "cv2", "flash_attn", "o_voxel", "flex_gemm", "cumesh", "nvdiffrast"):
        try:
            mods[m] = getattr(importlib.import_module(m), "__version__", "imported")
        except Exception as e:
            mods[m] = f"IMPORT FAILED: {type(e).__name__}: {e}"
    cuda = torch.cuda.is_available()
    failed = [m for m, v in mods.items() if str(v).startswith("IMPORT FAILED")]
    return {"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "cuda_available": cuda, "device": torch.cuda.get_device_name(0) if cuda else None,
            "attn_backend": os.environ.get("ATTN_BACKEND"), "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
            "trellis2_commit": commit, "modules": mods, "passed": cuda and not failed}


def _load_shared_image(obj):
    from PIL import Image

    from .depth_perception import shared_input_image
    from .provenance import sha256_file

    if sha256_file(obj.front.path) != obj.front.sha256:
        raise RuntimeError(f"{obj.front.path} changed since the manifest was built")
    return shared_input_image(Image.open(obj.front.path))


def _dav2(args, obj) -> tuple[dict, object]:
    import torch

    from .depth_perception import DAV2Path3Extractor

    shared = _load_shared_image(obj)
    ex = DAV2Path3Extractor(args.dav2_source, args.dav2_weights, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    first = ex.extract(shared, obj.front.sha256)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    second = ex.extract(shared, obj.front.sha256)
    f = first.features
    out = {"object_id": obj.object_id, "shape": list(f.shape), "dtype": str(f.dtype),
           "mean": float(f.mean()), "std": float(f.std()),
           "extract_seconds": round(t1 - t0, 4), "provenance": first.provenance,
           **dav2_repeat_check(f, second.features)}
    if out["shape"] != [1, 256, 64, 64]:
        out["status"] = "failed"
    del ex
    torch.cuda.empty_cache()
    return out, shared


def _ss_equivalence(args, obj, shared) -> dict:
    import torch
    from trellis2.modules import image_feature_extractor
    from trellis2.pipelines.samplers.flow_euler import FlowEulerGuidanceIntervalSampler
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

    from .config import SS_DECODER_CKPT, SS_FLOW_CKPT, check_pipeline_json
    from .endpoint_guidance import EndpointGuidance, GuidanceSchedule
    from .pilot import _freeze, _load_checked
    from .provenance import stage_seed
    from .sampler import EndpointGuidedFlowEulerGuidanceIntervalSampler

    pj, _ = check_pipeline_json(Path(args.trellis_model_dir))
    ss = pj["args"]["sparse_structure_sampler"]
    ic = pj["args"]["image_cond_model"]
    flow = _load_checked(Path(args.trellis_model_dir) / SS_FLOW_CKPT)
    decoder = _load_checked(Path(args.ss_decoder_dir) / SS_DECODER_CKPT)
    cond_model = getattr(image_feature_extractor, ic["name"])(model_name=str(args.cond_path))
    for m in (flow, decoder, cond_model.model):
        _freeze(m)
    pipe = Trellis2ImageTo3DPipeline(models={"sparse_structure_flow_model": flow, "sparse_structure_decoder": decoder},
                                     sparse_structure_sampler=None, sparse_structure_sampler_params=ss["params"],
                                     image_cond_model=cond_model, rembg_model=None, low_vram=False)
    pipe.cuda()
    torch.cuda.reset_peak_memory_stats()
    cond = pipe.get_cond([shared], 512)
    seed = stage_seed(args.base_seed, obj.object_id, "sparse_structure")

    def sentinel(_logits):
        raise AssertionError(SENTINEL_MSG)

    def run(sampler):
        torch.manual_seed(seed)  # same noise draw as trellis2_image_to_3d.py:208
        noise = torch.randn(1, flow.in_channels, flow.resolution, flow.resolution, flow.resolution).to("cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            z = sampler.sample(flow, noise, **cond, **ss["params"], verbose=False).samples
        torch.cuda.synchronize()
        return z, time.perf_counter() - t0

    stock = FlowEulerGuidanceIntervalSampler(**ss["args"])
    guided_unset = EndpointGuidedFlowEulerGuidanceIntervalSampler(**ss["args"])
    guided_eta0 = EndpointGuidedFlowEulerGuidanceIntervalSampler(**ss["args"])
    guided_eta0.endpoint_guidance = EndpointGuidance(decoder=decoder, objective=sentinel,
                                                     schedule=GuidanceSchedule(eta=0.0, t_window=(0.05, 1.0)))
    (a, ta), (b, tb) = run(stock), run(stock)
    (c, tc), (d, td) = run(guided_unset), run(guided_eta0)
    out = equivalence_verdict(a, b, c, d)
    with torch.no_grad():
        layout = layout_check(decoder(a).float())
    out["passed"] = bool(out["passed"]) and layout.pop("passed")
    out.update({"object_id": obj.object_id, "seed": seed, "sampler": ss, "layout": layout,
                "seconds": {"stock": ta, "stock_repeat": tb, "guided_unset": tc, "guided_eta0": td},
                "peak_cuda_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)})
    return out


def main(argv: list[str] | None = None, env: dict | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--trellis-model-dir", "--ss-decoder-dir", "--cond-path", "--dav2-source", "--dav2-weights"):
        p.add_argument(name, required=True, type=Path)
    p.add_argument("--cond-kind", required=True, choices=("hub_snapshot", "local_conversion"))
    p.add_argument("--object", default="alarm")
    p.add_argument("--base-seed", type=int, default=0)
    args = p.parse_args(argv)

    from .runexp import RunExpError, wait_for_run_exp_meta

    try:
        exp_dir, meta = wait_for_run_exp_meta(PROJECT_ROOT, env=env)
    except RunExpError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    environ = os.environ if env is None else env
    job = environ.get("SLURM_ARRAY_JOB_ID") or environ.get("SLURM_JOB_ID")
    task = environ.get("SLURM_ARRAY_TASK_ID", "0")
    out_dir = exp_dir / "outputs" / f"preflight_job{job}_task{task}"
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"REFUSED: {out_dir} is not empty", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    report = Report(out_dir / "report.json", {
        "kind": "gso30_plan_a_preflight", "run_exp_id": meta.get("id"), "slurm_job": job, "task": task,
        "opera_flow_commit": meta["git"]["commit"], "args": {k: str(v) for k, v in vars(args).items()},
        "note": "mechanism/readiness preflight; not a reconstruction-quality result",
        "conditioning_caveat": CONDITIONING_CAVEAT})

    from .inventory import verify_conditioning, verify_dav2, verify_trellis_ss

    report.run("environment", _environment)
    report.run("inventory", lambda: {
        "trellis_ss": verify_trellis_ss(args.trellis_model_dir, args.ss_decoder_dir),
        "conditioning": verify_conditioning(args.cond_kind, args.cond_path),
        "dav2": verify_dav2(args.dav2_source, args.dav2_weights)})

    holder: dict = {}

    def manifest():
        from .gso_pilot import load_gso30_pilot

        holder["objs"] = load_gso30_pilot(use="inference", include_gt=False, verify_files=True)
        return {"objects": len(holder["objs"]), "ids": [o.object_id for o in holder["objs"]]}

    def pick():
        obj = next((o for o in holder.get("objs", []) if o.object_id == args.object), None)
        if obj is None:
            raise ValueError(f"{args.object!r} not available from the gso30_pilot manifest")
        return obj

    def dav2():
        res, holder["shared"] = _dav2(args, pick())
        return res

    def ss_equivalence():
        obj = pick()
        shared = holder.get("shared") or _load_shared_image(obj)
        return _ss_equivalence(args, obj, shared)

    prereq = ("environment", "inventory", "gso_manifest")  # never load a model whose inventory failed
    report.run("gso_manifest", manifest)
    report.run("dav2", dav2, requires=prereq)
    report.run("ss_equivalence", ss_equivalence, requires=prereq)
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
