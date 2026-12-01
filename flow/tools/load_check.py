#!/usr/bin/env python3
"""Load the four flow-branch alignment checkpoints through the loaders the inference code uses (CPU; needs torch and numpy).

    python flow/tools/load_check.py /path/to/opera_checkpoints

This is a load check, not an inference test: it builds each alignment module, loads the published weights strictly and prints
the module, its layers and its parameter count. It needs no TRELLIS.2 installation, no base model and no GPU.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

flow = Path(__file__).resolve().parents[1]
ckpt_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else sys.exit(__doc__)
files = {c["id"]: ckpt_dir / c["file"] for c in json.load(open(flow / "material/handoff/combined/checkpoints.json"))["checkpoints"]}

# structure alignment module: the loader of opera_flow.gpam.generate_gpam (geometry tree)
sys.path.insert(0, str(flow / "geometry/src"))
from opera_flow.gpam.generate_gpam import load_readout  # noqa: E402

readout, layers, meta = load_readout(files["structure_head"], 1, None, 0, dev="cpu")
print(f"structure  {type(readout).__name__}: DiT layers {list(layers)}, {sum(p.numel() for p in readout.parameters()):,} parameters, "
      f"sha256 {meta['sha256'][:12]}")
pca = np.load(files["vggt_obj_pca"])
print(f"structure  VGGT-object PCA: mean {pca['mean'].shape}, W {pca['W'].shape}")

# material alignment modules: the loaders of texture_guidance/pfs (material tree)
for name in [k for k in sys.modules if k.startswith("opera_flow")]:
    del sys.modules[name]
sys.path[0] = str(flow / "material/src")
sys.path.insert(0, str(flow / "material/texture_guidance"))
from pfs.feature_head import VERSION, FeatureReadout  # noqa: E402
from pfs.material_infer import load_inference_head  # noqa: E402

ck = torch.load(files["dinov3_feature_head"], map_location="cpu", weights_only=False)
assert ck["version"] == VERSION, (ck["version"], VERSION)
head = FeatureReadout(tuple(ck["layers"]), out_ch=ck.get("out_ch", 256)).eval()
head.load_state_dict(ck["state_dict"])
print(f"material   {type(head).__name__}: DiT layers {list(ck['layers'])}, {ck['out_ch']} output channels ({ck['teacher']}), "
      f"{sum(p.numel() for p in head.parameters()):,} parameters, step {ck['step']}")
rgb, rgb_meta = load_inference_head(str(files["rgb4v_head"]), "cpu", allow_feature=False)
print(f"material   {type(rgb).__name__}: kind {rgb_meta['kind']}, target {rgb_meta['target']}, step {rgb_meta['step']}, "
      f"sha256 {rgb_meta['ckpt_sha256'][:12]}")
print("all four checkpoints loaded")
