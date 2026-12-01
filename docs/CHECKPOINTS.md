# Alignment checkpoints

OPERA needs trained alignment modules at inference. They are small, they are ours, and they are published as assets of the
GitHub release [`v1.0.0`](https://github.com/opera-3d/OPERA/releases/tag/v1.0.0). The frozen generators and perception
models are not included; see [`../THIRD_PARTY.md`](../THIRD_PARTY.md) for where to get them.

```bash
bash flow/fetch_checkpoints.sh /path/to/opera_checkpoints                             # flow branch, 4 files
python tools/fetch_checkpoints.py diffusion/checkpoints.json /path/to/opera_checkpoints  # diffusion branch, 3 files

python flow/tools/load_check.py /path/to/opera_checkpoints      # optional: load each file into its module on CPU
python diffusion/load_check.py /path/to/opera_checkpoints
```

## Flow branch (TRELLIS.2)

Manifest: `flow/material/handoff/combined/checkpoints.json`.

| File | Bytes | sha256 | Role |
|---|---|---|---|
| `structure_head_lambda0.6_270006t2_final.pt` | 4,097,653 | `dac6e91f3eafdacdacc556270d4d5223393db43c7f822fe833746f56ec3f1872` | Structure alignment module (layout supervision weight 0.6, step 20,000) |
| `vggt_obj_pca_269153.npz` | 8,424,166 | `1b74e6bae68c3a462c7801dd9a8c1e05a7e1b465fb8cfa7f570a50b827997cd9` | PCA projection of VGGT-object features, 8192 to 256, fitted on 200 training objects |
| `dinov3_feature_head_298052_final.pt` | 3,810,760 | `00efc32b1c6706ed60876ad3c3328b154f4ad5664897aa2fe65b999014502466` | Material alignment module, DINOv3 features (step 5,000) |
| `rgb4v_head_301433_final.pt` | 1,073,920 | `6491f37268821897aefadda2388647903a8c3cf19cc58eaba7a3aab56d3dc920` | Material RGB module, trained on four reference views (step 5,000) |

## Diffusion branch (Era3D)

Manifest: `diffusion/checkpoints.json`. Each file is a dictionary with the state dictionaries `agg_net` and `head`.

| File | Bytes | sha256 | Role |
|---|---|---|---|
| `era3d_gpam_depth.pt` | 3,796,826 | `fb9f39dc7206ac5c7a28d199b0e630de3a9e559ec4814ff283e49daa28c1d50d` | Depth alignment module (Depth Anything V2 features) |
| `era3d_gpam_caption_t5.pt` | 4,322,728 | `219902790fc6a69d0691768450b1b46e518860d9bffb4a0f4d4790617bcaa32d` | Caption–T5 alignment module |
| `era3d_gpam_dinov3.pt` | 4,586,734 | `d4e3ca5419ff52d16f9f61d943b5f8a4ff7cf9846ad2edfb3db2874387551b17` | DINOv3 alignment module |

## How the published files differ from the research files

The files of our runs stored absolute paths of our cluster in their metadata, and the diffusion files also stored the
optimiser state. Neither can be published, so six files were re-saved:

- **Flow, three `.pt` files.** Path strings in the metadata were replaced by placeholders such as `<HF_HUB_CACHE>`. The
  container layout and every other field are unchanged. The PCA file is the research file, unchanged.
- **Diffusion, three files.** `agg_net` and `head` are kept; the optimiser state and path fields are dropped; a `meta`
  record carries the step and validation values.

In all six files every tensor is bit-identical to the research file. We checked this by comparing dtype, shape and bytes
of each tensor before and after, and by loading each published file into the released code on CPU
(`flow/tools/load_check.py` and `verify_checkpoints.py --deep` for flow; `diffusion/load_check.py` for diffusion). The manifests record
the sha256 of each research file as `research_sha256` or `meta.research_file_sha256`, so results logged with the research
hashes can be matched. **Guided GPU inference with the re-saved files has not been run.**

## Licence and use

The seven OPERA checkpoint and PCA assets listed above are released under
[CC BY-NC 4.0](../LICENSE-CHECKPOINTS.md), separately from the MIT-licensed source code.
Each module was trained against outputs of a third-party perception model on Objaverse objects.
The generator, perception model and dataset licences remain applicable to those components; this grant does not
override their terms or grant additional rights in third-party material.

## Not included in this release

- Alignment modules of the configuration studies and ablations in the paper (structure modules trained with other layout
  weights; Era3D modules for DINOv2, pooled DINOv3 and the depth-map target).
- Any third-party weights.
