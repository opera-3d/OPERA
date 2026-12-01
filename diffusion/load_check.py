#!/usr/bin/env python3
"""Load the three Era3D alignment checkpoints into the modules of this folder (CPU; needs torch only).

    python diffusion/load_check.py /path/to/opera_checkpoints

This is a load check, not an inference test: it needs neither Era3D nor a perception model nor a GPU.
"""
import json
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from opera.features import AGGREGATED_CHANNELS, TARGET_SIZE, AggregationNetwork  # noqa: E402
from opera.heads import GlobalMappingHead, SpatialMappingHead  # noqa: E402

HEAD_SPEC = {"depth": (256, 64), "spatial_dino": (1024, 32), "caption_t5": (768, None)}   # as in run_inference.py
ckpt_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else sys.exit(__doc__)
for c in json.load(open(here / "checkpoints.json"))["checkpoints"]:
    ck = torch.load(ckpt_dir / c["file"], map_location="cpu", weights_only=True)
    agg = AggregationNetwork(out_channels=AGGREGATED_CHANNELS, target_size=TARGET_SIZE)
    agg.load_state_dict(ck["agg_net"])
    out_dim, out_res = HEAD_SPEC[c["modality"]]
    head = (GlobalMappingHead(2 * AGGREGATED_CHANNELS, out_dim) if c["modality"] == "caption_t5"
            else SpatialMappingHead(2 * AGGREGATED_CHANNELS, out_dim, TARGET_SIZE, out_res))
    head.load_state_dict(ck["head"])
    n = sum(p.numel() for m in (agg, head) for p in m.parameters())
    print(f"{c['modality']:13s} {type(head).__name__}: {n:,} parameters, {ck['meta'].get('step', ck['meta'].get('update'))} updates")
print("all three checkpoints loaded")
