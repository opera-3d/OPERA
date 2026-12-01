"""MoGe-2 intervention pilot: collect REAL intervention -> outcome pairs on stock TRELLIS.2 trajectories (GPU, H100,
run_exp only; docs/MOGE_INTERVENTION_PLANNING.md sec. 3-4).

    python -m opera_flow.gpam.collect_interventions --source manifest --split train --chunk I --n-chunks N \
        --moge-extract-root EXP/outputs --trellis-model-dir D --ss-decoder-dir D --cond-kind K --cond-path P \
        [--full-mesh-branches] [--base-seed 0]
    python -m opera_flow.gpam.collect_interventions --source render --render-dir RD ...      (calibration / arm 2)

Per object (generator and teacher frozen; one input image):
  1. zero branch = B0: the full stock pipeline (SS + shape + mesh) with the stock states recorded at every step;
     the B0 mesh gives the image-only P_fit pose (audited registration; its compute is charged to every arm);
  2. MoGe-2 camera z (full-image inference, saved by teacher_data extract) is affinely z-registered to the B0
     z-buffer (practical_target teacher_z); the same (alpha, beta) registers the 64-grid z for the target q_I;
     G (64^3 labels) is the teacher_z practical target. A failed gate keeps the object (outcome data are still valid
     training data) but drops d_geo and is recorded;
  3. at each t in T_SET: directions {d_geo (if G), r1, r2, r3}; candidates zero + 4 x RHOS x SIGNS;
  4. every non-zero candidate: SS sampler rerun with the SAME noise seed and the ONE action operation, decoded
     layout, outcome rendered under the B0 pose on the crop grid (raw camera z + valid); optional full mesh;
  5. the zero branch is re-run SS-only once with u = 0 and must reproduce the B0 layout bit for bit.
Branches are labelled ONLY with their own outcome, never with the image target. GT is not read.
Output: outputs/interventions_<src>_seed<s>_job<J>_task<T>/<oid>/{arrays.npz, layouts.npz, meta.json} + summary.json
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

MESH_SURFACE_SAMPLES = 2_000_000


def find_moge(roots: list[Path]) -> dict[str, dict]:
    """oid -> moge2 extraction record over complete summaries of non-gpam sources (pilot manifest / render sets)."""
    from .teacher_data import collect_extract

    recs = collect_extract(roots, "moge2")
    return {k: v for k, v in recs.items() if "depth1024" in v["sha256"] or "z64" in v["sha256"]}


def load_moge(rec: dict, image_sha: str) -> dict:
    d = Path(rec["dir"])
    (view,) = rec["views"]
    if rec["source_sha256"][view] != image_sha:
        raise RuntimeError("MoGe extraction was made from a different input image")
    out = {}
    for k in ("z64", "valid", "alpha64", "depth518"):
        if sha256_file(d / f"{k}.npy") != rec["sha256"][k]:
            raise RuntimeError(f"MoGe {k}.npy changed since extraction")
        out[k] = np.load(d / f"{k}.npy")[0]
    out["box"] = tuple(rec["boxes"][view])
    return out


def sampler_kwargs(pipe, cond: dict) -> dict:
    p = dict(pipe.sparse_structure_sampler_params)
    for k in ("steps", "rescale_t"):
        p.pop(k, None)
    return {**p, "neg_cond": cond["neg_cond"]}


def mesh_z64(v, f, pose, box):
    from .. import known_camera as kc
    from . import outcome_space as osp

    return osp.render_points_z(kc.sample_surface(pose.to_render(v), f, MESH_SURFACE_SAMPLES, seed=0), box)


def shape_mesh(pipe, cond_512, cond_1024, coords, seeds):
    import torch

    from ..generate import HR_RES, LR_RES, MAX_NUM_TOKENS

    torch.manual_seed(seeds["shape_slat"])
    with torch.no_grad():      # as generate_one: without it the shape stage keeps autograd graphs -> OOM (255646)
        slat, res = pipe.sample_shape_slat_cascade(cond_512, cond_1024, pipe.models["shape_slat_flow_model_512"],
                                                   pipe.models["shape_slat_flow_model_1024"], LR_RES, HR_RES, coords,
                                                   {}, MAX_NUM_TOKENS)
        meshes, _ = pipe.decode_shape_slat(slat, res)
        mesh = meshes[0]
        mesh.fill_holes()
        v = mesh.vertices.detach().float().cpu().numpy()
        f = mesh.faces.detach().cpu().numpy().astype(np.int64)
    del slat, meshes, mesh
    torch.cuda.empty_cache()
    return v, f


def candidate_actions(sampler, flow, dec, states, oid, labels, cond_tokens, kw):
    """The declared non-zero candidates at every t in T_SET (identical for the collector and arms 2/3):
    [(t, Action)], plus a record of the directions present. labels None -> no d_geo (recorded)."""
    import torch

    from . import intervention as iv

    out, rec = [], {}
    for ti, t in zip(iv.STEP_INDICES, iv.T_SET, strict=True):
        x_t = states[iv.stock_times().index(t)][1]
        dirs = {f"r{j}": iv.structured_random(oid, ti, j) for j in range(1, iv.N_RANDOM + 1)}
        if labels is not None:
            try:
                dirs = {"geo": iv.geo_direction(sampler, flow, x_t.cuda(), t, cond_tokens, dec,
                                                torch.from_numpy(labels).cuda(), **kw), **dirs}
            except FloatingPointError as e:
                rec[f"geo@{ti}"] = f"absent: {e}"
        else:
            rec[f"geo@{ti}"] = "absent: no target"
        rec[str(ti)] = sorted(dirs)
        out += [(t, a) for a in iv.candidates(x_t, ti, dirs)[1:]]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()        # release backward memory of the geometry VJP before any shape stage
    return out, rec


def branch_checks(pipe, sampler, flow, states, cond_512, kw, check, ss_branch) -> dict:
    """GPU checks on one non-zero branch: (a) re-running it reproduces layout and terminal latent bit for bit
    (fixed downstream stochasticity); (b) split rollout: the recorded stock state at t* plus u, continued with the
    STOCK sampler step by step, gives the branch's terminal latent (the action operation is exactly x' = x + u then
    stock steps)."""
    import torch

    from ..upstream import ensure_upstream_importable
    from . import intervention as iv

    if check is None:
        return {"status": "no ok non-zero branch"}
    k, t, a, lay, zterm = check
    _c, lay2, z2 = ss_branch(iv.Intervention(t, a.u.cuda()))
    ensure_upstream_importable()
    from trellis2.pipelines.samplers.flow_euler import FlowEulerGuidanceIntervalSampler

    stock = FlowEulerGuidanceIntervalSampler(sigma_min=sampler.sigma_min)
    ts = iv.stock_times()
    x = states[k][1].cuda() + a.u.cuda()
    with torch.no_grad():
        for t0, t1 in zip(ts[k:-1], ts[k + 1:], strict=True):
            x = stock.sample_once(flow, x, t0, t1, cond_512["cond"], **kw).pred_x_prev
    split_diff = float((x.float().cpu() - zterm).abs().max())
    return {"status": "checked", "branch": a.name, "t_index": a.t_index,
            "rerun_layout_equal": bool(np.array_equal(lay, lay2)), "rerun_latent_equal": bool(torch.equal(zterm, z2)),
            "split_rollout_max_abs_diff": split_diff, "split_rollout_equal": split_diff == 0.0}


def collect_one(pipe, ns, oid, image_path: Path, image_sha: str, moge: dict, out: Path, full_mesh: bool) -> dict:
    import torch
    import trimesh
    from PIL import Image

    from ..generate import SS_CASCADE_RES, GenerateError, LastOutput, generate_one
    from ..practical_target import Pose, build_labels
    from ..provenance import stage_seed
    from . import intervention as iv
    from . import outcome_space as osp

    t0 = time.perf_counter()
    od = out / oid
    od.mkdir(parents=True)
    sampler = pipe.sparse_structure_sampler
    flow, dec = pipe.models["sparse_structure_flow_model"], pipe.models["sparse_structure_decoder"]
    # 1. zero branch = B0, full pipeline, states recorded
    sampler.reset(record=True)
    b0 = generate_one(pipe, ns, oid, image_path, image_sha, od, None)
    states = [(t, x.float().cpu()) for t, x in sampler.states]
    sampler.reset()
    if [t for t, _ in states] != iv.stock_times()[:12]:
        raise GenerateError("recorded stock times differ from the declared grid")
    layout_b0 = np.load(b0["layout64"])
    mesh = trimesh.load(b0["mesh"], force="mesh", process=False)
    bv, bf = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces)
    rgba = Image.open(image_path)
    alpha = np.asarray(rgba)[:, :, 3]
    # 2. registration + G (teacher_z) and the pose they share
    labels, lmeta = build_labels(alpha, moge["depth518"].astype(np.float64), bv, bf, depth_kind="teacher_z",
                                 teacher="moge2")
    pose = Pose(lmeta["pose"]["yaw_deg"], tuple(lmeta["pose"]["center"]), lmeta["pose"]["extent"])
    box = moge["box"]
    if tuple(lmeta["crop_box"]) != box:
        raise GenerateError(f"crop box {lmeta['crop_box']} != extraction box {box}")
    target_ok = lmeta.get("status") == "ok"
    # conditioning and stochasticity shared by every branch
    with torch.no_grad():
        image = pipe.preprocess_image(rgba)
        cond_512 = pipe.get_cond([image], 512)
        cond_1024 = pipe.get_cond([image], 1024) if full_mesh else None
    seeds = {s: stage_seed(ns.base_seed, oid, s) for s in ("sparse_structure", "shape_slat")}
    kw = sampler_kwargs(pipe, cond_512)
    hook_out, hook_in = LastOutput(), {"z": None}
    h1 = dec.register_forward_hook(hook_out)
    h2 = dec.register_forward_pre_hook(lambda m, a: hook_in.__setitem__("z", a[0].detach().float().cpu()))

    def ss_branch(intervention):
        sampler.reset(intervention)
        torch.manual_seed(seeds["sparse_structure"])
        with torch.no_grad():
            coords = pipe.sample_sparse_structure(cond_512, SS_CASCADE_RES, 1, {})
        if intervention is not None and not intervention.applied:
            raise GenerateError("intervention was never applied")
        lay = (hook_out.value.float()[0, 0] > 0).cpu().numpy()
        return coords, lay, hook_in["z"]

    rows, us, zs, vs, mzs, mvs, packed = [], [], [], [], [], [], []
    check = None      # first ok non-zero branch: (k, t, action, layout, terminal latent) for the GPU checks
    try:
        # 5. reproducibility of the zero branch through the SS-only path
        _c, lay0, zterm0 = ss_branch(iv.Intervention(iv.T_SET[0], torch.zeros(iv.LATENT_SHAPE)))
        zero_repro = bool(np.array_equal(np.argwhere(lay0).astype(np.int16), layout_b0))
        if not zero_repro:
            raise GenerateError("SS-only zero branch does not reproduce the B0 layout")
        z0, v0 = osp.render_layout_z(layout_b0, pose, box)
        rows.append({"t_index": None, "t": None, "direction": "zero", "sign": 0, "rho": 0.0, "name": "zero",
                     "status": "ok", "u_rms": 0.0, "next_shift_rms": 0.0, "terminal_shift_rms": 0.0,
                     "n_layout": int(len(layout_b0))})
        us.append(np.zeros(iv.LATENT_SHAPE[1:], np.float32))
        zs.append(z0)
        vs.append(v0)
        packed.append(np.packbits(lay0.ravel()))
        if full_mesh:
            mz, mv = mesh_z64(bv, bf, pose, box)
            mzs.append(mz)
            mvs.append(mv)
        cand, directions_rec = candidate_actions(sampler, flow, dec, states, oid, labels if target_ok else None,
                                                 cond_512["cond"], kw)
        for t, a in cand:
            ti = a.t_index
            k = iv.stock_times().index(t)
            x_t = states[k][1]
            x_next_zero = states[k + 1][1]
            r = {"t_index": ti, "t": t, "direction": a.direction, "sign": a.sign, "rho": a.rho, "name": a.name,
                 "u_rms": iv.rms(a.u), "x_rms": iv.rms(x_t)}
            try:
                intervention = iv.Intervention(t, a.u.cuda())
                coords, lay, zterm = ss_branch(intervention)
                r["next_shift_rms"] = iv.rms(intervention.post_state.float().cpu() - x_next_zero)
                r["terminal_shift_rms"] = iv.rms(zterm - zterm0)
                lc = np.argwhere(lay).astype(np.int16)
                r["n_layout"] = int(len(lc))
                zz, vv = osp.render_layout_z(lc, pose, box)
                if full_mesh:
                    if coords.shape[0] == 0:
                        raise GenerateError("empty sparse structure")
                    mv_, mf_ = shape_mesh(pipe, cond_512, cond_1024, coords, seeds)
                    mz, mvv = mesh_z64(mv_, mf_, pose, box)
                r["status"] = "ok" if len(lc) else "empty_layout"
                if check is None and len(lc):
                    check = (k, t, a, lay.copy(), zterm.clone())
            except Exception as e:      # failures are kept as rows (no silent drop)
                r["status"], r["error"] = "failed", f"{type(e).__name__}: {e}"
                lay = np.zeros((64, 64, 64), bool)
                zz, vv = np.full((64, 64), np.nan, np.float32), np.zeros((64, 64), bool)
                mz, mvv = zz, vv
            rows.append(r)
            us.append(a.u[0].numpy().astype(np.float32))
            zs.append(zz)
            vs.append(vv)
            packed.append(np.packbits(lay.ravel()))
            if full_mesh:
                mzs.append(mz)
                mvs.append(mvv)
        gpu_checks = branch_checks(pipe, sampler, flow, states, cond_512, kw, check, ss_branch)
    finally:
        h1.remove()
        h2.remove()
        sampler.reset()
    arrays = {"u": np.stack(us), "out_z64": np.stack(zs), "out_valid64": np.stack(vs),
              "states_T": np.stack([states[iv.stock_times().index(t)][1][0].numpy() for t in iv.T_SET]),
              "cond": cond_512["cond"].float().cpu().numpy(), "moge_z64": moge["z64"], "moge_valid64": moge["valid"],
              "alpha64": moge["alpha64"], "target_labels": labels}
    if full_mesh:
        arrays.update({"mesh_z64": np.stack(mzs), "mesh_valid64": np.stack(mvs)})
    np.savez(od / "arrays.npz", **arrays)
    np.savez_compressed(od / "layouts.npz", packed=np.stack(packed))
    meta = {"oid": oid, "input": str(image_path), "input_sha256": image_sha, "b0": b0, "box": list(box),
            "pose": lmeta["pose"], "registration": lmeta["depth_fit"], "target_status": lmeta.get("status"),
            "target_gates": lmeta.get("gates"), "target_counts": lmeta.get("counts"),
            "zero_branch_reproduces_b0": zero_repro, "gpu_checks": gpu_checks, "directions": directions_rec,
            "seeds": seeds,
            "t_set": list(iv.T_SET), "step_indices": list(iv.STEP_INDICES), "rhos": list(iv.RHOS),
            "branches": rows, "cond_shape": list(cond_512["cond"].shape),
            "neg_cond": "zeros of cond shape (stock get_cond)", "full_mesh_branches": full_mesh,
            "seconds": round(time.perf_counter() - t0, 1)}
    (od / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return {"status": "collected", "dir": str(od), "n_branches": len(rows),
            "n_failed": sum(r["status"] != "ok" for r in rows), "target_status": lmeta.get("status"),
            "sha256": {f: sha256_file(od / f) for f in ("arrays.npz", "layouts.npz", "meta.json")},
            "seconds": meta["seconds"]}


def main(argv=None, env=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, choices=("manifest", "render"))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--split", default="train", choices=("train", "val"))
    p.add_argument("--render-dir", type=Path)
    p.add_argument("--chunk", type=int, default=1)
    p.add_argument("--n-chunks", type=int, default=1)
    p.add_argument("--moge-extract-root", type=Path, action="append", required=True)
    for n in ("--trellis-model-dir", "--ss-decoder-dir", "--cond-path"):
        p.add_argument(n, required=True, type=Path)
    p.add_argument("--cond-kind", required=True, choices=("hub_snapshot", "local_conversion"))
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--full-mesh-branches", action="store_true")
    a = p.parse_args(argv)
    from ..generate import build_pipeline, cohort_inputs, load_render_summary
    from ..runexp import RunExpError, wait_for_run_exp_meta
    from .teacher_data import PILOT_MANIFEST, load_pilot_manifest

    try:
        exp_dir, meta = wait_for_run_exp_meta(PROJECT_ROOT, env=env)
    except RunExpError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    environ = os.environ if env is None else env
    job = environ.get("SLURM_ARRAY_JOB_ID") or environ.get("SLURM_JOB_ID")
    task = environ.get("SLURM_ARRAY_TASK_ID", "0")
    if a.source == "manifest":
        mpath = a.manifest or PILOT_MANIFEST
        man = load_pilot_manifest(mpath)
        objs = [o for o in man["objects"] if o["split"] == a.split]
        size = -(-len(objs) // a.n_chunks)
        objs = objs[(a.chunk - 1) * size: a.chunk * size]
        inputs = {o["uid"]: (Path(o["png"]), o["sha256"]) for o in objs}
        src = f"pilot_{a.split}_chunk{a.chunk}of{a.n_chunks}"
        prov = {"manifest": str(mpath), "manifest_objects_sha256": man["objects_sha256"]}
    else:
        summary = load_render_summary(a.render_dir)
        ns0 = argparse.Namespace(input_protocol="known_camera", render_dir=a.render_dir, arm="b0")
        inputs = cohort_inputs(ns0, [], summary)
        src = summary["dataset"] + (f"_{summary['split']}" if summary.get("split") else "")
        prov = {"render_dir": str(a.render_dir), "render_summary_sha256": sha256_file(a.render_dir / "summary.json")}
    out = exp_dir / "outputs" / f"interventions_{src}_seed{a.base_seed}_job{job}_task{task}"
    if out.exists() and any(out.iterdir()):
        print(f"REFUSED: {out} not empty", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    import torch

    from . import intervention as iv

    moge = find_moge(a.moge_extract_root)
    rec = {"source": a.source, **prov, "base_seed": a.base_seed, "run_exp_id": meta.get("id"),
           "opera_flow_commit": meta["git"]["commit"], "gpu": torch.cuda.get_device_name(0),
           "moge_extract_roots": [str(r) for r in a.moge_extract_root], "t_set": list(iv.T_SET),
           "rhos": list(iv.RHOS), "signs": list(iv.SIGNS), "n_random": iv.N_RANDOM,
           "full_mesh_branches": a.full_mesh_branches, "gt_use": "none", "objects": {}}
    ns = argparse.Namespace(arm="b0", input_protocol="known_camera", render_dir=a.render_dir,
                            trellis_model_dir=a.trellis_model_dir, ss_decoder_dir=a.ss_decoder_dir,
                            cond_path=a.cond_path, cond_kind=a.cond_kind, base_seed=a.base_seed)
    try:
        from ..inventory import verify_conditioning, verify_trellis_full

        rec["inventory"] = {"trellis": verify_trellis_full(a.trellis_model_dir, a.ss_decoder_dir),
                            "conditioning": verify_conditioning(a.cond_kind, a.cond_path)}
        pipe = build_pipeline(ns)
        pipe.sparse_structure_sampler = iv.InterventionSampler(sigma_min=pipe.sparse_structure_sampler.sigma_min)
    except Exception as e:
        rec["fatal"] = f"{type(e).__name__}: {e}"
        (out / "summary.json").write_text(json.dumps(rec, indent=1, default=str))
        print(f"REFUSED: {rec['fatal']}", file=sys.stderr)
        return 3
    for oid, item in inputs.items():
        if isinstance(item, str):
            rec["objects"][oid] = {"status": "input_unavailable", "error": item}
        elif oid not in moge:
            rec["objects"][oid] = {"status": "moge_unavailable"}
        else:
            try:
                rec["objects"][oid] = collect_one(pipe, ns, oid, item[0], item[1], load_moge(moge[oid], item[1]),
                                                  out, a.full_mesh_branches)
            except Exception as e:
                rec["objects"][oid] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        torch.cuda.empty_cache()
        (out / "summary.json").write_text(json.dumps(rec, indent=1, default=str))
        print(f"[collect] {oid} {rec['objects'][oid].get('status')} {rec['objects'][oid].get('seconds')}", flush=True)
    failed = sorted(k for k, v in rec["objects"].items() if v["status"] != "collected")
    rec["summary"] = {"requested": len(inputs), "collected": len(inputs) - len(failed), "failed": failed}
    (out / "summary.json").write_text(json.dumps(rec, indent=1, default=str))
    return 0 if len(failed) <= 0.1 * max(len(inputs), 1) else 3


if __name__ == "__main__":
    sys.exit(main())
