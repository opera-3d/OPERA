"""Re-decode saved latents to textured GLB files for photometric evaluation.

For every <runs>/<name>/<run>/latent.pt without model.glb: rebuild the shape/texture SLats (texture SLat shares
the shape SLat coords), run the pipeline decoders (`decode_latent`, as in `pipeline.run`) and bake a GLB with
o_voxel.postprocess.to_glb. The GLB is Y-up (to_glb maps Z-up (x, y, z) to (x, z, -y)); Blender's glTF
importer maps it back to the Z-up frame of mesh.npz.

Resumable: runs with model.glb are skipped.
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import sys
import glob
import time
import argparse

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TG = os.path.dirname(HERE)
sys.path.insert(0, os.path.abspath(os.environ.get('TRELLIS2_ROOT') or os.path.join(TG, '..', 'third_party', 'TRELLIS.2')))
sys.path.insert(0, TG)
from pfs import offline_rembg  # noqa: E402,F401  (rembg substitution for the offline pipeline load)
from pfs import runsel  # noqa: E402
from trellis2.pipelines import Trellis2ImageTo3DPipeline  # noqa: E402
from trellis2.modules.sparse import SparseTensor  # noqa: E402
import o_voxel  # noqa: E402


def main(args):
    from pfs.offline_pipeline import redirect_cond
    redirect_cond()                                # TRELLIS2_COND_PATH: local DINOv3 conversion (constructed by the pipeline, unused by export)
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained('microsoft/TRELLIS.2-4B')
    pipeline.cuda()
    latent_paths = sorted(glob.glob(os.path.join(args.runs, '*', '*', 'latent.pt')))
    seeds = runsel.parse_seeds(args.seeds)
    if seeds is not None:  # only the runs of these seeds (the GPU model of one task); applied before --slice
        latent_paths = [p for p in latent_paths if runsel.selected(os.path.dirname(p), seeds)]
    if args.slice:  # shard: indices a:b of the sorted list
        a, b = (int(x) for x in args.slice.split(':'))
        latent_paths = latent_paths[a:b]
    for latent_path in latent_paths:
        run_dir = os.path.dirname(latent_path)
        out = os.path.join(run_dir, 'model.glb')
        if os.path.isfile(out) or not os.path.isfile(os.path.join(run_dir, 'meta.json')):
            continue  # done, or the generating run is still writing
        t0 = time.time()
        lat = torch.load(latent_path)
        coords = lat['shape_slat_coords'].cuda()
        shape_slat = SparseTensor(feats=lat['shape_slat_feats'].cuda(), coords=coords)
        tex_slat = SparseTensor(feats=lat['tex_slat_feats'].cuda(), coords=coords)
        with torch.no_grad():
            mesh = pipeline.decode_latent(shape_slat, tex_slat, lat['resolution'])[0]
        mesh.simplify(16777216)  # nvdiffrast limit
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
            attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=args.decimation_target, texture_size=args.texture_size,
            remesh=True, remesh_band=1, remesh_project=0,
        )
        glb.export(out + '.tmp.glb')
        os.replace(out + '.tmp.glb', out)
        torch.cuda.empty_cache()
        print(f'[glb] {run_dir}: {time.time() - t0:.1f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB',
              flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', required=True, help='<runs>/<obj>/<run>/latent.pt from pfs/run.py')
    parser.add_argument('--slice', default=None, help='a:b of the sorted run list')
    parser.add_argument('--seeds', default=None, help="only runs <obj>/in0_s<seed> of these seeds ('2', '0,1'); default all")
    parser.add_argument('--decimation_target', type=int, default=1000000)
    parser.add_argument('--texture_size', type=int, default=2048)
    main(parser.parse_args())
