"""RGB-head guided texture stage on frozen TRELLIS.2 (1024_cascade).

Per item (object, input view): SS and shape stages exactly as Trellis2ImageTo3DPipeline.run (same seed handling, so the
random stream and every stock stage are unchanged), decode the shape SLat to the mesh, estimate the input camera in
the output frame (mesh silhouette + depth/fov of --cam_source moge|vggt), then sample the texture SLat with the Flow-GPAM
update of the structure stage driven by the trained RGB head (pfs/sampler.py: x' = x_t - eta g / rms(g), trust cap kappa rms(x_t),
window t in [t_window], stock step re-evaluated at x'). --eta 0 is the stock pipeline (the guided sampler is a no-op then);
--check_stock re-runs pipeline.run on the first item and records the max abs difference. Only the texture stage is guided; the SS
and shape stages are stock (or external, see known_camera). Inference reads one input image: no GT camera, view or mesh.

--input_mode known_camera --coords_dir GEN_DIR --base_seed S: external SS coords. The SS stage is replaced by loading
<GEN_DIR>/<obj>__ss_coords32.npy (written by an OPERA-Flow generate.py run, B0 or guided); the shape stage then follows
generate.py exactly (stage seeds sha256("{S}|{obj}|{stage}"), seed 'shape_slat' before the cascade, mesh.fill_holes), the
regenerated mesh is compared with <obj>__mesh.ply (meta.json 'mesh_check'; the regenerated mesh is always the one scored),
and 'tex_slat' is seeded right before the texture stage (stock or guided, identical noise for every eta). The conditioning
image is data/<obj>/input/000.png (the known-camera render, RGBA with real alpha) through pipeline.preprocess_image, as in
generate.py; its sha256 must equal generation.json input_sha256. Run dirs are in0_s<S>.

Output layout: <out>/<obj>/in<k>_s<seed>/{mesh.npz, meta.json, latent.pt} (+ guidance.json).
Resumable: items with latent.pt are skipped.
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import sys
import json
import time
import hashlib
import argparse
import traceback

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TG = os.path.dirname(HERE)   # texture_guidance/: package root of pfs
# TRELLIS.2 code (trellis2 package): TRELLIS2_ROOT, default = this repository's submodule
TRELLIS2_ROOT = os.environ.get('TRELLIS2_ROOT') or os.path.join(TG, '..', 'third_party', 'TRELLIS.2')
sys.path.insert(0, os.path.abspath(TRELLIS2_ROOT))
sys.path.insert(0, TG)
from pfs import offline_rembg as baseline_gso30  # noqa: E402  (offline rembg substitute, crop_box)
from trellis2.pipelines import Trellis2ImageTo3DPipeline  # noqa: E402

from pfs.camera import fit_mesh_camera, rasterize, mask_iou  # noqa: E402
from pfs.sampler import GuidedTexSampler, TexFeedback, T_WINDOW, TRUST_KAPPA  # noqa: E402
from pfs.targets import InputContext, CAMERA_SUBDIR  # noqa: E402


def stage_seed(base_seed, object_id, stage):
    """Copy of opera_flow.provenance.stage_seed: 31-bit seed from sha256 of "{base_seed}|{object_id}|{stage}"."""
    assert stage in ('sparse_structure', 'shape_slat', 'tex_slat'), stage
    digest = hashlib.sha256(f'{base_seed}|{object_id}|{stage}'.encode()).digest()
    return int.from_bytes(digest[:4], 'big') & 0x7FFFFFFF


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def compare_mesh(mesh, ply_path):
    """Regenerated mesh (after fill_holes) vs the generation run's PLY: counts, face equality, max abs vertex diff, and
    byte equality of the PLY the same trimesh export would write."""
    import trimesh
    v = mesh.vertices.detach().float().cpu().numpy()
    f = mesh.faces.detach().cpu().numpy().astype(np.int64)
    ref = trimesh.load(ply_path, process=False)
    rv, rf = np.asarray(ref.vertices, np.float32), np.asarray(ref.faces, np.int64)
    rec = {'ply': ply_path, 'n_verts': int(len(v)), 'n_faces': int(len(f)), 'ref_n_verts': int(len(rv)),
           'ref_n_faces': int(len(rf)), 'same_counts': bool(v.shape == rv.shape and f.shape == rf.shape)}
    rec['faces_equal'] = bool(rec['same_counts'] and (f == rf).all())
    rec['verts_max_abs_diff'] = float(np.abs(v - rv).max()) if rec['same_counts'] else None
    rec['verts_equal'] = bool(rec['same_counts'] and rec['verts_max_abs_diff'] == 0.0)
    data = trimesh.Trimesh(v, f, process=False).export(file_type='ply')
    rec['ply_bytes_equal'] = hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest() == sha256_file(ply_path)
    rec['identical'] = bool(rec['faces_equal'] and rec['verts_equal'])
    return rec


RESUME_KEYS = ('eta', 't_window', 'kappa', 'cam_source', 'cam_gate_threshold', 'seed', 'input_mode', 'coords_dir', 'base_seed', 'cond_path',
               'material_head_sha256', 'feature_head_sha256', 'guide_weights', 'material_feature_target')


def run_config(args, head_meta, rgb_meta=None):
    """What an item's outputs depend on besides the object (F1: an existing item is reused only if this matches its meta).
    Feature + RGB guidance (--guide_weights) adds the RGB head sha and the weights; the single-energy configs are unchanged."""
    known = args.input_mode == 'known_camera'
    cfg = {'eta': float(args.eta), 't_window': [float(x) for x in args.t_window], 'kappa': float(args.kappa),
           'cam_source': args.cam_source if args.eta > 0 else None, 'cam_gate_threshold': float(args.cam_gate) if args.eta > 0 else None,
           'seed': args.base_seed if known else args.seed, 'input_mode': args.input_mode,
           'coords_dir': os.path.abspath(args.coords_dir) if known else None, 'base_seed': args.base_seed if known else None,
           'material_head_sha256': (head_meta or {}).get('ckpt_sha256') if not getattr(args, 'feature_head', None) else None,
           'feature_head_sha256': (head_meta or {}).get('ckpt_sha256') if getattr(args, 'feature_head', None) else None,
           'cond_path': os.environ.get('TRELLIS2_COND_PATH')}
    if (head_meta or {}).get('kind') == 'material_feature':          # stage 1: the DINOv3 target set is part of the cell
        cfg['material_feature_target'] = head_meta.get('feature_target_summary_sha256')
    if getattr(args, 'guide_weights', None):
        cfg['material_head_sha256'] = (rgb_meta or {}).get('ckpt_sha256')
        cfg['guide_weights'] = [float(w) for w in args.guide_weights]
    return cfg


def dispatch_guidance(args):
    """Canonical zero-weight dispatch at the RUN level (not only in sample_once): --guide_weights W_F 0 becomes exactly the feature-only
    arguments and 0 W_RGB exactly the RGB-only arguments, so the inactive head is never loaded, its feedback (TexFeedback, decoder kept on
    the GPU) never built, and the run follows the single-energy branch of main() unchanged (299885's c10 parity failure: the combined
    setup ran even at w_rgb = 0). Both weights > 0: unchanged. Returns the dispatch record (None if nothing changed); main() writes it to
    meta['guidance_dispatch']; run_config stays the single-energy one."""
    gw = getattr(args, 'guide_weights', None)
    if not gw or (gw[0] > 0 and gw[1] > 0):
        return None
    rec = {'requested_guide_weights': [float(w) for w in gw]}
    if gw[1] == 0:
        rec['dispatched_to'] = 'feature_only'
        rec['dropped_material_head_sha256'] = args.material_head_sha256
        args.material_head = args.material_head_sha256 = None
    else:
        rec['dispatched_to'] = 'rgb_only'
        rec['dropped_feature_head_sha256'] = args.feature_head_sha256
        args.feature_head = args.feature_head_sha256 = args.feature_target_dir = None
    args.guide_weights = None
    args.guidance_dispatch = rec
    return rec


def resume_mismatch(old_meta: dict, want: dict) -> list:
    """Keys whose recorded value differs from the current run configuration (empty = the existing item may be reused).
    A missing run_config in an existing item is a mismatch (written by a run without this guard)."""
    got = old_meta.get('run_config')
    if not isinstance(got, dict):
        return ['run_config (absent)']
    return [k for k in RESUME_KEYS if got.get(k) != want.get(k)]


def resolve_objects(args):
    objs = args.objects
    if objs and len(objs) == 1 and os.path.isfile(objs[0]):
        objs = [l.strip() for l in open(objs[0]) if l.strip()]
    if not objs:
        objs = sorted(d for d in os.listdir(args.data) if os.path.isfile(os.path.join(args.data, d, 'done')))
    return objs


def main(args):
    from pfs.offline_pipeline import redirect_cond
    cond_rec = redirect_cond()                     # TRELLIS2_COND_PATH: the local DINOv3 conversion the generation used (None = hub)
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained('microsoft/TRELLIS.2-4B')
    pipeline.cuda()
    models = pipeline.models
    guided = args.eta > 0
    head = head_meta = None
    feature = guided and bool(args.feature_head)
    feat_targets = None
    teacher = 'vggt'
    if feature:                                    # VGGT-feature readout of the texture backbone (pfs/feature_head.py)
        from pfs.feature_head import FeatureReadout, TEACHERS as FH_TEACHERS, VERSION as FH_VERSION
        from pfs.material_infer import sha256_file as _sha
        sha = _sha(args.feature_head)
        if args.feature_head_sha256 and sha != args.feature_head_sha256:
            raise SystemExit(f"--feature_head {args.feature_head}: sha256 {sha[:12]} != pinned {args.feature_head_sha256[:12]}")
        ck = torch.load(args.feature_head, map_location='cpu', weights_only=False)
        if ck.get('version') != FH_VERSION:
            raise SystemExit(f"feature head version {ck.get('version')} != {FH_VERSION}")
        teacher = ck.get('teacher', 'vggt')                              # checkpoints before the teacher field are VGGT readouts
        head = FeatureReadout(tuple(ck['layers']), out_ch=ck.get('out_ch', 256)).cuda().eval()
        head.load_state_dict(ck['state_dict'])
        for p_ in head.parameters():
            p_.requires_grad_(False)
        head_meta = {'ckpt_sha256': sha, 'step': ck['step'], 'layers': list(ck['layers']), 'target': ck['target'], 'identity': ck['identity'],
                     **({'teacher': teacher} if teacher != 'vggt' else {})}
        fts = json.load(open(os.path.join(args.feature_target_dir, 'summary.json')))
        if fts.get('teacher', 'vggt') != teacher:
            raise SystemExit(f"--feature_target_dir holds {fts.get('teacher', 'vggt')} targets, the head was trained on {teacher}")
        if FH_TEACHERS[teacher]['target'] != ck['target'] or FH_TEACHERS[teacher]['out_ch'] != ck.get('out_ch', 256):
            raise SystemExit(f"checkpoint target / out_ch {ck['target']} / {ck.get('out_ch', 256)} differ from the {teacher} specification")
        if teacher != 'vggt':                                            # full identity: weights + repo + frozen recipe, same as training
            if fts.get('recipe_sha256') != ck.get('target_recipe_sha256') or list(fts.get('teacher_id') or []) != list(ck.get('teacher_id') or [None]):
                raise SystemExit('DEV target recipe / teacher identity differ from the checkpoint\'s training targets')
            head_meta.update({'target_recipe_sha256': ck['target_recipe_sha256'], 'teacher_id': ck['teacher_id']})
        feat_targets = fts['objects']
        head_meta['feature_target_summary_sha256'] = _sha(os.path.join(args.feature_target_dir, 'summary.json'))
    elif guided:
        from pfs.material_infer import load_inference_head
        head, head_meta = load_inference_head(args.material_head, 'cuda', allow_feature=not args.guide_weights)
        if args.material_head_sha256 and head_meta['ckpt_sha256'] != args.material_head_sha256:      # F3: the cell's pinned checkpoint
            raise SystemExit(f"--material_head {args.material_head}: sha256 {head_meta['ckpt_sha256'][:12]} != pinned {args.material_head_sha256[:12]}")
    mfeat = guided and not feature and (head_meta or {}).get('kind') == 'material_feature'
    if mfeat:                                      # stage 1: decoded-material DINOv3 feature head; target = DINOv3 of the input image
        from pfs.material_infer import sha256_file as _sha
        from pfs.feature_head import load_target
        from pfs.material_feature_head import MaterialFeatureEnergy
        if not args.feature_target_dir:
            raise SystemExit('a decoded-material feature head needs --feature_target_dir (DINOv3 targets of the input images)')
        teacher = head_meta['teacher']
        fts = json.load(open(os.path.join(args.feature_target_dir, 'summary.json')))
        if fts.get('teacher', 'vggt') != teacher:
            raise SystemExit(f"--feature_target_dir holds {fts.get('teacher', 'vggt')} targets, the head was trained on {teacher}")
        if fts.get('recipe_sha256') != head_meta.get('target_recipe_sha256') or list(fts.get('teacher_id') or []) != list(head_meta.get('teacher_id') or [None]):
            raise SystemExit("DEV target recipe / teacher identity differ from the checkpoint's training targets")
        feat_targets = fts['objects']
        head_meta['feature_target_summary_sha256'] = _sha(os.path.join(args.feature_target_dir, 'summary.json'))
    elif guided and not feature and args.feature_target_dir:
        raise SystemExit('--feature_target_dir is only read by a feature head (internal-DiT readout or decoded-material)')
    combined = guided and bool(args.guide_weights)
    rgb_head = rgb_meta = None
    if combined:                                   # feature + RGB guidance: the RGB head loaded exactly as in the RGB-only path
        from pfs.material_infer import load_inference_head
        rgb_head, rgb_meta = load_inference_head(args.material_head, 'cuda')
        if args.material_head_sha256 and rgb_meta['ckpt_sha256'] != args.material_head_sha256:
            raise SystemExit(f"--material_head {args.material_head}: sha256 {rgb_meta['ckpt_sha256'][:12]} != pinned {args.material_head_sha256[:12]}")
    want_cfg = run_config(args, head_meta, rgb_meta)
    cfg = {'eta': args.eta, 't_window': tuple(args.t_window), 'kappa': args.kappa}
    if combined:
        from pfs.combined_sampler import FeatureRGBGuidedTexSampler
        from pfs.feature_sampler import FeatureFeedback
        from pfs.feature_head import FeatureEnergy, load_target, token_of_decoded
        from pfs.render import SurfaceSampler
        sampler = FeatureRGBGuidedTexSampler(pipeline.tex_slat_sampler.sigma_min, {**cfg, 'w_f': args.guide_weights[0], 'w_rgb': args.guide_weights[1]})
    elif feature:
        from pfs.feature_sampler import FeatureGuidedTexSampler, FeatureFeedback
        from pfs.feature_head import FeatureEnergy, load_target, token_of_decoded
        from pfs.render import SurfaceSampler
        sampler = FeatureGuidedTexSampler(pipeline.tex_slat_sampler.sigma_min, cfg)
    else:
        sampler = GuidedTexSampler(pipeline.tex_slat_sampler.sigma_min, cfg)
    pipeline.tex_slat_sampler = sampler
    import nvdiffrast.torch as dr
    glctx = dr.RasterizeCudaContext()
    stock_checked = False
    known = args.input_mode == 'known_camera'
    if known:
        assert args.coords_dir and args.base_seed is not None, '--input_mode known_camera needs --coords_dir and --base_seed'
        assert not args.check_stock, 'known_camera: --check_stock compares with pipeline.run (single global seed)'
        gen_all = json.load(open(os.path.join(args.coords_dir, 'generation.json'))).get('objects', {})
    seed = args.base_seed if known else args.seed   # run dir / meta seed

    for name in resolve_objects(args):
        frames = json.load(open(os.path.join(args.data, name, 'transforms_input.json')))['frames']
        for k in args.views:
            run_dir = os.path.join(args.out, name, f'in{k}_s{seed}')
            if os.path.isfile(os.path.join(run_dir, 'latent.pt')):
                old = json.load(open(os.path.join(run_dir, 'meta.json')))
                bad = resume_mismatch(old, want_cfg)
                if bad:                                                      # F1: never reuse another configuration's outputs
                    raise SystemExit(f'{run_dir}: existing item was produced with a different configuration {bad}; '
                                     'use a separate output root per (camera, checkpoint, eta) cell')
                continue
            os.makedirs(run_dir, exist_ok=True)
            raw_path = os.path.join(args.data, name, frames[k]['file_path'])
            raw = Image.open(raw_path)
            if known:
                grec = gen_all.get(name, {})
                if grec.get('status') != 'generated':
                    json.dump({'error': 'no_external_coords', 'msg': str(grec)[:300]}, open(os.path.join(run_dir, 'failed.json'), 'w'))
                    print(f'[pfs] {name} in{k}: no generated coords in {args.coords_dir}, skipped', flush=True)
                    continue
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            peaks, peaks_res = {}, {}

            def mark(stage):   # peak allocated / reserved GB since the previous mark, then reset
                torch.cuda.synchronize()
                peaks[stage] = torch.cuda.max_memory_allocated() / 2**30
                peaks_res[stage] = torch.cuda.max_memory_reserved() / 2**30
                torch.cuda.reset_peak_memory_stats()
            meta = {'object': name, 'input_view': k, 'seed': seed, 'pipeline_type': '1024_cascade',
                    'eta': args.eta, 't_window': list(args.t_window), 'kappa': args.kappa, 'render_res': args.res,
                    'cam_source': args.cam_source, 'run_config': want_cfg, 'conditioning': cond_rec}
            if guided:
                meta['material_head'] = {**head_meta, 'energy': (f"masked std_mse to the {'VGGT-object' if teacher == 'vggt' else teacher} features "
                                                                 'of the input image (feature readout of texture-DiT blocks)' if feature
                                                                 else f'masked std_mse to the {teacher} features of the input image (feature head on '
                                                                 'the decoded material state; RGB-head endpoint gradient)' if mfeat
                                                                 else 'L_align only (RGB head)'), 'gt_at_inference': False}
                if getattr(args, 'guidance_dispatch', None):
                    meta['guidance_dispatch'] = args.guidance_dispatch
                if combined:
                    meta['rgb_head'] = {**rgb_meta, 'energy': 'L_align only (RGB head), input image only', 'gt_at_inference': False}
                    meta['guidance'] = {'kind': 'feature + RGB guidance (structure combine: sum of rms-normalised directions)',
                                        'w_f': float(args.guide_weights[0]), 'w_rgb': float(args.guide_weights[1])}
            if known:
                meta.update({'input_mode': 'known_camera', 'coords_dir': os.path.abspath(args.coords_dir),
                             'base_seed': args.base_seed, 'stage_seeds': {s: stage_seed(args.base_seed, name, s) for s in
                                                                          ('sparse_structure', 'shape_slat', 'tex_slat')}})
            try:
                # ---- stock stages, same call sequence and random stream as Trellis2ImageTo3DPipeline.run
                with torch.no_grad():
                    image = pipeline.preprocess_image(raw)
                    if known:   # as generate.py: cond without RNG, external coords, per-stage seed before the shape cascade
                        in_sha = sha256_file(raw_path)
                        meta['input_sha256'] = in_sha
                        assert grec.get('input_sha256') == in_sha, \
                            f"conditioning image differs from the generation run: {in_sha} vs {grec.get('input_sha256')}"
                        assert raw.mode == 'RGBA' and np.asarray(raw)[:, :, 3].min() < 255, 'input needs a real alpha'
                        assert grec['seeds']['shape_slat'] == meta['stage_seeds']['shape_slat'], 'stage seed differs from generation.json'
                        cond_512 = pipeline.get_cond([image], 512)
                        cond_1024 = pipeline.get_cond([image], 1024)
                        coords = torch.from_numpy(np.load(os.path.join(args.coords_dir, f'{name}__ss_coords32.npy'))).to(torch.int32).cuda().contiguous()
                        assert coords.ndim == 2 and coords.shape[1] == 4 and coords.shape[0] == grec['n_coords32'], coords.shape
                        meta['n_coords32'] = int(coords.shape[0])
                        torch.manual_seed(meta['stage_seeds']['shape_slat'])
                    else:
                        torch.manual_seed(args.seed)
                        cond_512 = pipeline.get_cond([image], 512)
                        cond_1024 = pipeline.get_cond([image], 1024)
                        coords = pipeline.sample_sparse_structure(cond_512, 32, 1, {})
                    mark('ss')
                    meta['t_ss_s'] = time.time() - t0
                    t_sh = time.time()
                    shape_slat, res = pipeline.sample_shape_slat_cascade(
                        cond_512, cond_1024, models['shape_slat_flow_model_512'], models['shape_slat_flow_model_1024'],
                        512, 1024, coords, {}, 49152)
                    torch.cuda.empty_cache()
                    meshes, subs = pipeline.decode_shape_slat(shape_slat, res)
                    mesh = meshes[0]
                    # CuMesh allocates with cudaMalloc, outside the torch caching allocator: return the decoder's cached blocks first
                    # (no numeric effect). Very large meshes (Toy4K sandwich_012, 115 M faces) hit CuMesh OOM here (304384, 304798).
                    torch.cuda.empty_cache()
                    mesh.fill_holes()
                mark('shape')
                if known:   # record, never substitute: the regenerated mesh is scored
                    meta['mesh_check'] = compare_mesh(mesh, os.path.join(args.coords_dir, f'{name}__mesh.ply'))
                    if not meta['mesh_check']['identical']:
                        print(f"[pfs] {name} in{k}: regenerated mesh differs from the generation PLY: {meta['mesh_check']}", flush=True)
                meta['t_shape_stage_s'] = time.time() - t0   # SS + shape (cond, sampling, decode)
                meta['t_shape_s'] = time.time() - t_sh

                # ---- camera from the input image (silhouette + depth/fov of the camera source), photo
                fb, ictx = None, None
                if guided:
                    t1 = time.time()
                    verts, faces = mesh.vertices.float().cuda(), mesh.faces.int().cuda()
                    ictx = InputContext(args.data, name, k, raw, baseline_gso30.crop_box(raw), args.res, cam_source=args.cam_source)
                    with torch.no_grad():
                        cam = fit_mesh_camera(glctx, verts, faces, ictx)
                        cam_iou_render = mask_iou(rasterize(glctx, verts, faces, cam, ictx.fov, ictx.full_size,
                                                            ictx.crop_box, args.res), ictx.alpha > 0.5)
                    meta['camera'] = {kk: (float(v) if isinstance(v, (int, float)) else v) for kk, v in cam.items()
                                      if kk in ('iou', 'coarse_iou', 'iou_coarse_ref', 'yaw', 'pitch', 'dist', 'depth_corr', 'evals')}
                    meta['camera']['iou_render_res'] = cam_iou_render
                    meta['fov_used'] = ictx.fov
                    meta['t_camera_s'] = time.time() - t1
                    meta['cam_gate'] = bool(cam['iou'] < args.cam_gate)
                    if meta['cam_gate']:
                        print(f"[pfs] cam_gate: {name} in{k} cam iou {cam['iou']:.3f} < {args.cam_gate}: unguided", flush=True)
                    dec = models['tex_slat_decoder']
                    if not meta['cam_gate']:
                        if pipeline.low_vram:
                            dec.to('cuda')
                        if feature:
                            ft = feat_targets[name]
                            if ft['status'] != 'ok' or _sha(ft['path']) != ft['sha256']:
                                raise RuntimeError(f'{name}: VGGT input target missing or differs from its recorded sha256')
                            with torch.no_grad():                        # decoded support (fixed by the shape decoder's subs)
                                dsup = dec(shape_slat.replace(torch.zeros(shape_slat.feats.shape[0], 32, device='cuda')), guide_subs=subs).coords[:, 1:]
                            surf = SurfaceSampler(glctx, verts, faces, cam, ictx.fov, ictx.full_size, ictx.crop_box, ictx.res, dsup, res)
                            tok = token_of_decoded(dsup.int(), shape_slat.coords[:, 1:].int(), res)
                            if teacher != 'vggt':                     # the target belongs to THIS input image and THIS student frame
                                if ft.get('input_sha256') != meta.get('input_sha256', sha256_file(raw_path)):
                                    raise RuntimeError(f'{name}: DINOv3 target was made from a different input image')
                                if [float(v) for v in np.load(ft['path'])['box_student']] != [float(v) for v in ictx.crop_box]:
                                    raise RuntimeError(f'{name}: target student box differs from the runtime crop box')
                            tgt = load_target(ft['path'], 'cuda', expect_ch=head.out_ch)   # student cell grid (vggt .npy as stored)
                            fb = FeatureFeedback(FeatureEnergy(head, tgt, surf, tok))
                            fb.cam = cam
                            meta['feature_target'] = {'path': ft['path'], 'sha256': ft['sha256'], 'n_surface_px': int(surf.pix.numel()),
                                                      **({'recipe_sha256': fts['recipe_sha256'], 'teacher_id': fts['teacher_id']} if teacher != 'vggt' else {})}
                            if combined:                              # the RGB energy needs the decoder on the GPU during sampling
                                fb = (fb, TexFeedback(dec, subs, pipeline.tex_slat_normalization, (verts, faces, cam), ictx, res, glctx, rgb_head))
                            elif pipeline.low_vram:
                                dec.cpu()
                        elif mfeat:                                   # decoded-material feature head: the RGB head's feedback, DINOv3 energy
                            ft = feat_targets[name]
                            if ft['status'] != 'ok' or _sha(ft['path']) != ft['sha256']:
                                raise RuntimeError(f'{name}: {teacher} input target missing or differs from its recorded sha256')
                            if ft.get('input_sha256') != meta.get('input_sha256', sha256_file(raw_path)):
                                raise RuntimeError(f'{name}: {teacher} target was made from a different input image')
                            if [float(v) for v in np.load(ft['path'])['box_student']] != [float(v) for v in ictx.crop_box]:
                                raise RuntimeError(f'{name}: target student box differs from the runtime crop box')
                            tgt = load_target(ft['path'], 'cuda', expect_ch=head.out_ch)
                            fb = TexFeedback(dec, subs, pipeline.tex_slat_normalization, (verts, faces, cam), ictx, res, glctx, head,
                                             energy_factory=lambda pos, surf, _t=tgt: MaterialFeatureEnergy(head, _t, pos, surf))
                            meta['feature_target'] = {'path': ft['path'], 'sha256': ft['sha256'], 'recipe_sha256': fts['recipe_sha256'],
                                                      'teacher_id': fts['teacher_id']}
                        else:
                            fb = TexFeedback(dec, subs, pipeline.tex_slat_normalization, (verts, faces, cam), ictx, res, glctx, head)
                sampler.reset(fb)

                # ---- texture stage
                t2 = time.time()
                oom_fallback = False
                for attempt in range(2):
                    if known:
                        torch.manual_seed(meta['stage_seeds']['tex_slat'])
                    try:
                        with torch.no_grad():
                            tex_slat = pipeline.sample_tex_slat(cond_1024, models['tex_slat_flow_model_1024'], shape_slat, {})
                        break
                    except torch.OutOfMemoryError:
                        if fb is None or not args.oom_fallback or attempt == 1:
                            raise
                        oom_fallback = True
                    # guided texture stage out of memory (very large meshes): redo this item unguided (= stock sampler)
                    sampler.reset(None)
                    fb = None
                    if pipeline.low_vram:
                        dec.cpu()
                    torch.cuda.empty_cache()
                    print(f'[pfs] {name} in{k}: guided texture stage OOM, falling back to unguided', flush=True)
                meta['guidance_oom_fallback'] = oom_fallback
                meta['n_guided_steps'] = len(sampler.log)
                meta['n_skipped_steps'] = sum('skipped' in e for e in sampler.log)          # zero / non-finite gradient: stock step instead
                meta['n_nan_skip'] = sum(bool(e.get('nan_skip')) for e in sampler.log)
                if meta['n_skipped_steps']:
                    print(f"[pfs] WARNING {name} in{k}: {meta['n_skipped_steps']} of {meta['n_guided_steps']} guided steps skipped "
                          f"(zero or non-finite gradient, {meta['n_nan_skip']} non-finite)", flush=True)
                torch.cuda.synchronize()
                meta['t_tex_stage_s'] = time.time() - t2

                if fb is not None and combined:                  # (feature feedback, RGB feedback); energies of both, per guided step
                    meta['camera_used'] = {kk: float(fb[0].cam[kk]) for kk in ('yaw', 'pitch', 'iou') if kk in fb[0].cam}
                    for kk in ('energy_f', 'energy_rgb'):
                        meta[f'{kk}_first_guided'] = next((e[kk] for e in sampler.log if kk in e), None)
                        meta[f'{kk}_last_guided'] = next((e[kk] for e in reversed(sampler.log) if kk in e), None)
                    if pipeline.low_vram:
                        dec.cpu()
                elif fb is not None and feature:
                    meta['camera_used'] = {kk: float(fb.cam[kk]) for kk in ('yaw', 'pitch', 'iou') if kk in fb.cam}
                    meta['loss_first_guided'] = sampler.log[0]['energy'] if sampler.log else None
                    meta['loss_last_guided'] = sampler.log[-1]['energy'] if sampler.log else None
                elif fb is not None:
                    meta['camera_used'] = {kk: float(fb.cam[kk]) for kk in ('yaw', 'pitch', 'iou') if kk in fb.cam}
                    meta['final_loss'], out = fb.eval_latent(tex_slat)
                    del out
                    if pipeline.low_vram:
                        dec.cpu()
                    meta['loss_first_guided'] = sampler.log[0]['energy'] if sampler.log else None
                    meta['loss_last_guided'] = sampler.log[-1]['energy'] if sampler.log else None
                mark('tex')
            except Exception as e:   # torch.OutOfMemoryError or any per-item failure: record, reset, next item
                oom = isinstance(e, torch.OutOfMemoryError)
                rec = {'error': 'oom', 'msg': str(e)[:300]} if oom else \
                    {'error': type(e).__name__, 'msg': str(e)[:300], 'traceback': traceback.format_exc()[-3000:]}
                json.dump(rec, open(os.path.join(run_dir, 'failed.json'), 'w'))
                print(f"[pfs] {name} in{k}: {'OOM' if oom else rec['error'] + ': ' + str(e)[:120]}, skipped", flush=True)
                sampler.reset(None)
                if pipeline.low_vram:
                    models['shape_slat_decoder'].cpu()
                torch.cuda.empty_cache()
                continue
            torch.cuda.synchronize()
            elapsed = time.time() - t0

            if args.check_stock and not stock_checked:
                with torch.no_grad(), sampler.stock():          # the sampler's own state: feedback detached, so pipeline.run is stock
                    _, (s_shape, s_tex, s_res) = pipeline.run(raw, seed=args.seed, pipeline_type='1024_cascade',
                                                              return_latent=True)
                same = s_shape.coords.shape == shape_slat.coords.shape and bool((s_shape.coords == shape_slat.coords).all())
                meta['stock_check'] = {
                    'coords_equal': same,
                    'shape_max_abs_diff': float((s_shape.feats - shape_slat.feats).abs().max()) if same else None,
                    'tex_max_abs_diff': float((s_tex.feats - tex_slat.feats).abs().max()) if same else None,
                    'tex_stock_feat_absmax': float(s_tex.feats.abs().max())}
                stock_checked = True

            np.savez(os.path.join(run_dir, 'mesh.npz'), vertices=mesh.vertices.float().cpu().numpy(),
                     faces=mesh.faces.int().cpu().numpy())
            meta.update({
                'crop_box': baseline_gso30.crop_box(raw), 'resolution': res,
                'num_tokens': int(shape_slat.coords.shape[0]), 'time_s': elapsed, 'low_vram': pipeline.low_vram,
                'gpu': torch.cuda.get_device_name(),  # generation is GPU-model dependent: compare arms on one model
                'peak_mem_gb': max([torch.cuda.max_memory_allocated() / 2**30] + list(peaks.values())),
                'peak_reserved_gb': max([torch.cuda.max_memory_reserved() / 2**30] + list(peaks_res.values())),
                'peak_mem_gb_stage': peaks, 'peak_reserved_gb_stage': peaks_res,
                't_guided_s': {'tex': sum(e.get('sec', 0.0) for e in sampler.log)}})
            json.dump(sampler.log, open(os.path.join(run_dir, 'guidance.json'), 'w'), indent=1)
            json.dump(meta, open(os.path.join(run_dir, 'meta.json'), 'w'), indent=2)
            torch.save({'shape_slat_coords': shape_slat.coords.cpu(), 'shape_slat_feats': shape_slat.feats.cpu(),
                        'tex_slat_feats': tex_slat.feats.cpu(), 'resolution': res},
                       os.path.join(run_dir, 'latent.pt.tmp'))
            os.replace(os.path.join(run_dir, 'latent.pt.tmp'), os.path.join(run_dir, 'latent.pt'))
            msg = f"[pfs] {name} in{k} eta {args.eta:g} {args.cam_source}: {elapsed:.1f}s, peak {meta['peak_mem_gb']:.1f}/" \
                  f"{meta['peak_reserved_gb']:.1f} GB, {meta['num_tokens']} tokens"
            if 'camera' in meta:
                msg += f", cam iou {meta['camera']['iou']:.3f} (render {meta['camera']['iou_render_res']:.3f})"
            if 'final_loss' in meta:
                msg += f", energy first/last guided/final {meta['loss_first_guided']}/{meta['loss_last_guided']}/{meta['final_loss']:.4f}"
            print(msg, flush=True)
            sampler.reset(None)
            del fb, ictx, tex_slat, shape_slat, subs, meshes, mesh
            torch.cuda.empty_cache()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(TG, 'data', 'dev32'), help='per-object data folders (scripts/build_dev32.py)')
    ap.add_argument('--objects', nargs='*', default=None, help='object names or one file with a name per line (default: all)')
    ap.add_argument('--views', type=int, nargs='+', default=[0])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--eta', type=float, default=0.0,
                    help='Flow-GPAM step in rms units of the state x_t (x\' = x_t - eta g / rms(g), capped at --kappa rms(x_t)); 0 = stock')
    ap.add_argument('--t_window', type=float, nargs=2, default=list(T_WINDOW), metavar=('LO', 'HI'),
                    help='guided flow-time window, inclusive (the structure stage uses 0.3 1.0)')
    ap.add_argument('--kappa', type=float, default=TRUST_KAPPA, help='trust cap: rms(dx) <= kappa rms(x_t) (the structure stage uses 0.1)')
    ap.add_argument('--material_head', type=str, default=None, help='trained RGB head checkpoint (final.pt); required for --eta > 0')
    ap.add_argument('--material_head_sha256', type=str, default=None, help='pinned sha256 of --material_head (refused if it differs)')
    ap.add_argument('--feature_head', type=str, default=None, help='trained VGGT-feature readout (pfs/train_feature_head.py final.pt); replaces --material_head')
    ap.add_argument('--feature_head_sha256', type=str, default=None, help='pinned sha256 of --feature_head (refused if it differs)')
    ap.add_argument('--feature_target_dir', type=str, default=None, help='vggt_feat_targets.py dev32 output (summary.json + <oid>/input_000.npy)')
    ap.add_argument('--guide_weights', type=float, nargs=2, default=None, metavar=('W_F', 'W_RGB'),
                    help='feature + RGB guidance: --feature_head AND --material_head, combined as w_f g_f/rms + w_rgb g_rgb/rms (structure rule)')
    ap.add_argument('--cam_source', choices=sorted(CAMERA_SUBDIR), default='moge',
                    help='depth / fov source of the camera fit: <data>/<obj>/moge (MoGe-2) or <data>/<obj>/vggt (VGGT-object); '
                         'written by scripts/camera_precompute.py')
    ap.add_argument('--cam_gate', type=float, default=0.8, help='fitted camera IoU below this: run unguided')
    ap.add_argument('--res', type=int, default=256, help='render / loss resolution (crop frame)')
    ap.add_argument('--input_mode', choices=['default', 'known_camera'], default='default',
                    help='known_camera: SS coords from --coords_dir, stage seeds from --base_seed (see module docstring)')
    ap.add_argument('--coords_dir', default=None, help='known_camera: OPERA-Flow generation dir (generation.json, <obj>__ss_coords32.npy, <obj>__mesh.ply)')
    ap.add_argument('--base_seed', type=int, default=None, help='known_camera: base seed S of the generation run')
    ap.add_argument('--oom_fallback', action='store_true', help='guided texture stage OOM: redo the item unguided (meta guidance_oom_fallback) instead of failing')
    ap.add_argument('--check_stock', action='store_true', help='compare with pipeline.run on the first item')
    ap.add_argument('--out', required=True)
    _args = ap.parse_args()
    if _args.eta < 0 or _args.kappa <= 0 or not 0.0 <= _args.t_window[0] <= _args.t_window[1] <= 1.0:
        ap.error('need --eta >= 0, --kappa > 0 and 0 <= t_window lo <= hi <= 1')
    if _args.eta > 0:                                        # entry-time boundary: before any model load, data read or GT metadata access
        from pfs.material_infer import check_learned_args
        if _args.guide_weights:                          # feature + RGB guidance: both heads, single input image, GT fields refused
            from pfs.material_head import reject_gt_fields
            reject_gt_fields(vars(_args))
            w_f, w_r = _args.guide_weights
            if not (_args.feature_head and _args.material_head and _args.feature_target_dir):
                ap.error('--guide_weights needs --feature_head, --material_head and --feature_target_dir')
            if not (w_f >= 0 and w_r >= 0 and w_f + w_r > 0):
                ap.error('--guide_weights must be >= 0 and not both 0')
            dispatch_guidance(_args)                     # a zero weight: run the single-energy branch exactly
        elif _args.feature_head:                         # the feature readout replaces the RGB head; GT fields still refused
            from pfs.material_head import reject_gt_fields
            reject_gt_fields(vars(_args))
            if _args.material_head or not _args.feature_target_dir:
                ap.error('--feature_head excludes --material_head and needs --feature_target_dir')
        else:
            check_learned_args(vars(_args))
    main(_args)
