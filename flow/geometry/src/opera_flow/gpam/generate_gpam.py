"""Full TRELLIS.2 1024_cascade geometry guided by a learned Flow-GPAM (options 1/2/3; GPU; run_exp only).

    python -m opera_flow.gpam.generate_gpam --option 1|2|3 --render-dir R --baseline-dir B0 \
        --readout-ckpt CKPT --guidance-config configs/gpam/X.json --setting NAME|--setting-index I \
        --trellis-model-dir D --ss-decoder-dir D --cond-kind K --cond-path P --dav2-source S --dav2-weights W \
        [--control none|random|untrained] [--base-seed 0] [--objects a,b] [--run-tag T]

Practical guidance path (no GT): input image -> stock preprocess -> DAV2 path_3 target s_in; camera = declared
protocol camera on the input crop, posed by the image-only P_fit of the B0 mesh of the same object and seed;
readout = frozen trained checkpoint. Everything downstream of the SS stage is generate.generate_one (same
shape-stage seeds and settings as every other arm). Controls: random = norm-matched random direction through the
same update path; untrained = same architecture, seeded random init (no checkpoint).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from ..provenance import sha256_file
from ..upstream import PROJECT_ROOT

CONTROLS = ("none", "random", "untrained", "shuffle")


def load_gpam_config(path: Path, setting: str | None, index: int | None) -> tuple[str, dict, dict]:
    d = json.loads(Path(path).read_text())
    order = d.get("order", [])
    if (setting is None) == (index is None):
        raise ValueError("give exactly one of --setting / --setting-index")
    if index is not None:
        if not 1 <= index <= len(order):
            raise ValueError(f"--setting-index {index} outside 1..{len(order)}")
        setting = order[index - 1]
    pool = {**{k: v for k, v in d.get("settings", {}).items() if k in order}, **d.get("controls", {})}
    if setting not in pool:
        raise ValueError(f"setting {setting!r} not declared in {path} (order or controls)")
    s = pool[setting]
    for k in ("step", "t_window"):
        if k not in s:
            raise ValueError(f"setting {setting} lacks {k}")
    if not (s["step"] >= 0 and 0.0 <= s["t_window"][0] <= s["t_window"][1] <= 1.0):
        raise ValueError(f"invalid setting {s}")
    return setting, s, {"path": str(path), "sha256": sha256_file(path), "setting": setting, "values": s}


def load_readout(ckpt: Path | None, option: int, untrained_like: Path | None, seed: int, dev="cuda"):
    """Frozen readout. option 1/3 need a 'hidden' checkpoint, option 2 an 'endpoint' one."""
    import torch

    from . import readout as ro

    def build_readout(mode: str, layers, out_ch: int = 256):   # public release: copied verbatim from gpam/train.py (not shipped)
        if mode == "hidden":
            return ro.HiddenReadout(layers, out_ch=out_ch)
        if mode == "endpoint":
            if out_ch != 256:
                raise ValueError("endpoint readouts are DAV2-only (endpoint-only teacher guidance is not run)")
            return ro.EndpointReadout()
        return ro.CondOnlyReadout(out_ch=out_ch)

    want = "endpoint" if option == 2 else "hidden"
    src = ckpt if ckpt is not None else untrained_like
    meta = torch.load(src, map_location="cpu", weights_only=True)
    if meta["mode"] != want:
        raise ValueError(f"{src} is a {meta['mode']} readout; option {option} needs {want}")
    layers = tuple(meta["layers"])
    torch.manual_seed(seed)
    r = build_readout(want, layers)
    if ckpt is not None:
        r.load_state_dict(meta["state_dict"])
    r = r.to(dev).eval()
    for p in r.parameters():
        p.requires_grad_(False)
    return r, layers, {"path": str(src), "sha256": sha256_file(src), "trained": ckpt is not None,
                       "best_step": meta.get("step"), "layers": list(layers)}


def main(argv=None, env=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--option", type=int, required=True, choices=(1, 2, 3))
    p.add_argument("--render-dir", type=Path, required=True)
    p.add_argument("--baseline-dir", type=Path, required=True)
    p.add_argument("--readout-ckpt", type=Path, required=True)
    p.add_argument("--guidance-config", type=Path, required=True)
    p.add_argument("--setting")
    p.add_argument("--setting-index", type=int)
    for n in ("--trellis-model-dir", "--ss-decoder-dir", "--cond-path"):
        p.add_argument(n, required=True, type=Path)
    p.add_argument("--dav2-source", type=Path)
    p.add_argument("--dav2-weights", type=Path)
    p.add_argument("--teacher", default="dav2", choices=("dav2", "vggt_obj"),
                   help="readout target teacher: dav2 (path_3, original) or vggt_obj (VGGT-object aggregator tokens, "
                        "gpam/vggt_obj_teacher.py)")
    p.add_argument("--vggt-pca", type=Path)
    p.add_argument("--reconviagen-root", type=Path)
    p.add_argument("--vggt-ckpt-dir", type=Path)
    p.add_argument("--vggt-sha256")
    p.add_argument("--cond-kind", required=True, choices=("hub_snapshot", "local_conversion"))
    p.add_argument("--control", default="none", choices=CONTROLS)
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--objects", default="")
    p.add_argument("--run-tag", default="")
    p.add_argument("--measure-after", action="store_true",
                   help="diagnostics: record E after the update at the same t (one extra readout pass per step)")
    a = p.parse_args(argv)
    if a.teacher == "dav2" and not (a.dav2_source and a.dav2_weights):
        p.error("--teacher dav2 needs --dav2-source and --dav2-weights")
    if a.teacher == "vggt_obj" and not (a.vggt_pca and a.reconviagen_root and a.vggt_ckpt_dir and a.vggt_sha256):
        p.error("--teacher vggt_obj needs --vggt-pca --reconviagen-root --vggt-ckpt-dir --vggt-sha256")

    from ..generate import GenerateError, build_pipeline, cohort_inputs, generate_one, load_render_summary
    from ..make_targets import load_baseline
    from ..runexp import RunExpError, wait_for_run_exp_meta

    try:
        exp_dir, meta = wait_for_run_exp_meta(PROJECT_ROOT, env=env)
        setting, sval, grec = load_gpam_config(a.guidance_config, a.setting, a.setting_index)
    except (RunExpError, ValueError, OSError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    environ = os.environ if env is None else env
    job = environ.get("SLURM_ARRAY_JOB_ID") or environ.get("SLURM_JOB_ID")
    task = environ.get("SLURM_ARRAY_TASK_ID", "0")
    summary = load_render_summary(a.render_dir)
    dtag = summary["dataset"] + (f"_{summary['split']}" if summary.get("split") else "")
    arm = (f"gpam{a.option}" + ("" if a.teacher == "dav2" else "_vggt")
           + ("" if a.control == "none" else f"_ctl-{a.control}"))
    name = "_".join(x for x in (f"gen_{arm}", "known_camera", dtag, f"seed{a.base_seed}",
                                f"{a.guidance_config.stem}-{setting}", a.run_tag, f"job{job}", f"task{task}") if x)
    out = exp_dir / "outputs" / name
    if out.exists() and any(out.iterdir()):
        print(f"REFUSED: {out} not empty", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)

    import torch
    import trimesh
    from PIL import Image

    from ..depth_perception import DAV2Path3Extractor, shared_input_image
    from ..practical_target import crop_box, pose_from_baseline
    from ..preflight import CONDITIONING_CAVEAT
    from . import geometry as gg
    from .guidance import GPAMGuidance, GPAMGuidedSampler

    record = {"arm": arm, "option": a.option, "control": a.control, "teacher": a.teacher,
              "input_protocol": "known_camera",
              "dataset": summary["dataset"], "split": summary.get("split"), "base_seed": a.base_seed,
              "run_tag": a.run_tag, "setting": setting, "guidance": grec, "pipeline_type": "1024_cascade",
              "run_exp_id": meta.get("id"), "opera_flow_commit": meta["git"]["commit"],
              "conditioning_caveat": CONDITIONING_CAVEAT, "objects": {},
              "declared_variant": {"geometry_only": "texture stage not run", "stage_seeds": "provenance.stage_seed",
                                   "camera": "declared global camera + image-only P_fit pose of the B0 mesh",
                                   "gt_use": "none in the guidance path"}}
    try:
        from ..inventory import verify_conditioning, verify_trellis_full

        record["inventory"] = {"trellis": verify_trellis_full(a.trellis_model_dir, a.ss_decoder_dir),
                               "conditioning": verify_conditioning(a.cond_kind, a.cond_path)}
        record["render_summary_sha256"] = sha256_file(a.render_dir / "summary.json")
        base = load_baseline(a.baseline_dir, record["render_summary_sha256"])
        if base["base_seed"] != a.base_seed:
            raise GenerateError(f"baseline is seed {base['base_seed']}, run is seed {a.base_seed}")
        record["baseline"] = {"dir": str(a.baseline_dir),
                              "generation_sha256": sha256_file(a.baseline_dir / "generation.json")}
        readout, layers, record["readout"] = load_readout(
            None if a.control == "untrained" else a.readout_ckpt, a.option,
            a.readout_ckpt if a.control == "untrained" else None, seed=1234)
        ns = argparse.Namespace(arm=f"gpam{a.option}", input_protocol="known_camera", render_dir=a.render_dir,
                                trellis_model_dir=a.trellis_model_dir, ss_decoder_dir=a.ss_decoder_dir,
                                cond_path=a.cond_path, cond_kind=a.cond_kind, base_seed=a.base_seed)
        inputs = cohort_inputs(ns, [x for x in a.objects.split(",") if x], summary)
        pipe = build_pipeline(ns)
        ss = pipe.sparse_structure_sampler
        sampler = GPAMGuidedSampler(sigma_min=ss.sigma_min)
        pipe.sparse_structure_sampler = sampler
        if a.teacher == "dav2":
            dav2 = DAV2Path3Extractor(a.dav2_source, a.dav2_weights)
            record["dav2"] = {"source": dav2.source, "weights": dav2.weights}
        else:
            from ..gtlayout.vggt_tokens import load_vggt
            from .vggt_obj_teacher import features_for_image, load_pca

            if sha256_file(a.vggt_ckpt_dir / "model.safetensors") != a.vggt_sha256:
                raise GenerateError("VGGT checkpoint sha differs from the pin")
            pca = load_pca(a.vggt_pca)
            ck_pca = torch.load(a.readout_ckpt, map_location="cpu", weights_only=True).get("teacher_pca_sha256")
            if ck_pca != pca["sha256"]:
                raise GenerateError(f"readout was trained with PCA {ck_pca}, given {pca['sha256']}")
            vggt = load_vggt(a.reconviagen_root, a.vggt_ckpt_dir)
            record["vggt_obj"] = {"ckpt_sha256": a.vggt_sha256, "pca": str(a.vggt_pca), "pca_sha256": pca["sha256"],
                                  "single_image": "B = 1, S = 1 (input view only)"}
        shuffle = {}
        if a.control == "shuffle":      # teacher target of another object (sorted cohort rotated by one), no GT
            ids_ok = sorted(o for o, it in inputs.items() if not isinstance(it, str))
            shuffle = {ids_ok[i]: ids_ok[(i + 1) % len(ids_ok)] for i in range(len(ids_ok))}
            record["teacher_shuffle"] = {"rule": "sorted cohort rotated by one", "map": shuffle}
    except Exception as e:
        record["fatal"] = f"{type(e).__name__}: {e}"
        (out / "generation.json").write_text(json.dumps(record, indent=1, default=str))
        print(f"REFUSED: {record['fatal']}", file=sys.stderr)
        return 3
    for oid, item in inputs.items():
        if isinstance(item, str):
            record["objects"][oid] = {"status": "input_unavailable", "error": item}
            continue
        try:
            b = base["objects"].get(oid, {})
            if b.get("status") != "generated" or b.get("input_sha256") != item[1]:
                raise GenerateError(f"{oid}: no matching baseline mesh ({b.get('status')})")
            if sha256_file(Path(b["mesh"])) != b["mesh_sha256"]:
                raise GenerateError(f"{oid}: baseline mesh changed")
            bm = trimesh.load(b["mesh"], force="mesh", process=False)
            rgba = Image.open(item[0])
            alpha = np.asarray(rgba)[:, :, 3]
            t_pose = time.perf_counter()
            pose, yaw = pose_from_baseline(np.asarray(bm.vertices, np.float64), np.asarray(bm.faces), alpha)
            pose_seconds = time.perf_counter() - t_pose
            K = gg.crop_intrinsics(crop_box(alpha), gg.GRID)
            grid = torch.from_numpy(gg.sample_grid(K, pose.yaw_deg, pose.center, pose.extent))[None].cuda()
            src = shuffle.get(oid, oid)
            src_item = inputs[src]
            if sha256_file(Path(src_item[0])) != src_item[1]:
                raise GenerateError(f"{src}: target input image changed")
            src_rgba = Image.open(src_item[0])
            if a.teacher == "dav2":
                s_in = dav2.extract(shared_input_image(src_rgba), src_item[1]).features.cuda().float()
            else:
                s_in = torch.from_numpy(features_for_image(vggt, pca, np.asarray(src_rgba.convert("RGBA"))))
                s_in = s_in[None].cuda().float()
            guide = GPAMGuidance(option=a.option, readout=readout, target=s_in, grid=grid, step=float(sval["step"]),
                                 t_window=tuple(sval["t_window"]), layers=layers,
                                 decoder=pipe.models["sparse_structure_decoder"] if a.option == 2 else None,
                                 n_inner=int(sval.get("n_inner", 2)), beta=float(sval.get("beta", 1.0)),
                                 control="random" if a.control == "random" else "none",
                                 flow_rho=float(sval.get("flow_rho", 0.0)),
                                 seed=int(np.frombuffer(oid.encode()[:8].ljust(8, b"\0"), np.uint32)[0]),
                                 measure_after=a.measure_after)
            sampler.gpam = guide
            try:
                rec = generate_one(pipe, ns, oid, item[0], item[1], out, summary, None)
            finally:
                sampler.gpam = None
            rec.update({"layout_source": f"learned Flow-GPAM option {a.option} guided SS flow (+ decoder > 0)",
                        "pose": {"yaw_deg": pose.yaw_deg, "center": list(pose.center), "extent": pose.extent,
                                 "silhouette_iou": yaw["silhouette_iou"]},
                        "gpam_trace": guide.trace, "baseline_mesh_sha256": b["mesh_sha256"],
                        "seconds_b0_pose_fit": round(pose_seconds, 3),
                        "teacher_object": src})
            record["objects"][oid] = rec
        except Exception as e:
            record["objects"][oid] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        (out / "generation.json").write_text(json.dumps(record, indent=1, default=str))
    failed = sorted(k for k, v in record["objects"].items() if v["status"] != "generated")
    record["summary"] = {"requested": len(inputs), "generated": len(inputs) - len(failed), "failed": failed}
    (out / "generation.json").write_text(json.dumps(record, indent=1, default=str))
    return 0 if not failed else 3


if __name__ == "__main__":
    sys.exit(main())
