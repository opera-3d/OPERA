"""Move run folders whose latent.pt has non-finite texture features out of the evaluation tree
(<runs>/<obj>/<run> -> <runs>_nonfinite/<obj>/<run>); GLB export and Blender rendering cannot handle them.
Usage: preflight.py <runs dir> [seeds]   (seeds: '2' or '0,1'; default all runs)"""
import glob
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runsel  # noqa: E402

runs = sys.argv[1].rstrip('/')
seeds = runsel.parse_seeds(sys.argv[2]) if len(sys.argv) > 2 else None
for p in sorted(glob.glob(os.path.join(runs, '*', '*', 'latent.pt'))):
    d = os.path.dirname(p)
    if not runsel.selected(d, seeds):
        continue
    lat = torch.load(p)
    if all(torch.isfinite(lat[k]).all() for k in ('shape_slat_feats', 'tex_slat_feats')):
        continue
    dst = os.path.join(runs + '_nonfinite', os.path.basename(os.path.dirname(d)), os.path.basename(d))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(d, dst)
    print(f'[preflight] non-finite latent, moved {d} -> {dst}', flush=True)
