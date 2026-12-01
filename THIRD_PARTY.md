# Third-party components

Nothing below is redistributed in this repository. Each component is obtained from its official source and is governed by
its own licence. The licence column records what the source stated when we checked it on 1 December 2026; check the
source before use, because several of these licences restrict commercial use.

## Flow branch (TRELLIS.2)

| Component | Source | Pinned revision | Licence stated by the source |
|---|---|---|---|
| TRELLIS.2 code | https://github.com/microsoft/TRELLIS.2 (git submodule `third_party/TRELLIS.2`) | `75fbf0183001ed9876c8dbb35de6b68552ee08bd` | MIT |
| TRELLIS.2-4B weights | https://huggingface.co/microsoft/TRELLIS.2-4B | `af44b45f2e35a493886929c6d786e563ec68364d` | MIT |
| TRELLIS-image-large weights (sparse-structure decoder) | https://huggingface.co/microsoft/TRELLIS-image-large | `25e0d31ffbebe4b5a97464dd851910efc3002d96` | MIT |
| VGGT-object weights | https://huggingface.co/Stable-X/vggt-object-v0-1 | `aac569c280b52ccda1c84a81cd0e27e947bc2cf5` | No licence stated on the model card. The original VGGT-1B weights are CC BY-NC 4.0 |
| ReconViaGen code (provides the VGGT module) | https://github.com/GAP-LAB-CUHK-SZ/ReconViaGen | `f6720923260927333e22761fa722144d214733d9` | MIT |
| DINOv3 code | https://github.com/facebookresearch/dinov3 | `6876159a11b4df116f30f667f8c9888617df0751` | DINOv3 License |
| DINOv3 ViT-L/16 LVD-1689M weights | Meta's access request for DINOv3 | file sha256 `8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035` | DINOv3 License (gated) |

`flow/*/references/upstream_configs/` holds copies of seven small JSON configuration files from the two TRELLIS model
snapshots above (MIT). The code compares them with the downloaded snapshots.

## Diffusion branch (Era3D)

| Component | Source | Pinned revision | Licence stated by the source |
|---|---|---|---|
| Era3D code | https://github.com/pengHTYX/Era3D | not recorded for the reported runs | AGPL-3.0 |
| Era3D 512 px six-view weights | https://huggingface.co/pengHTYX/MacLab-Era3D-512-6view | not recorded | Apache-2.0 |
| Depth Anything V2 ViT-L | https://github.com/DepthAnything/Depth-Anything-V2 | not recorded | code Apache-2.0; ViT-L weights CC BY-NC 4.0 |
| DINOv3 ViT-L/16 LVD-1689M | as above | as above | DINOv3 License |
| T5-base | https://huggingface.co/google-t5/t5-base | not pinned | Apache-2.0 |

The captions of the reported Caption–T5 runs came from Qwen2.5-VL-72B-Instruct (Qwen licence). It is not needed to run
the code: pass your own caption.

`diffusion/opera/era3d_io.py` reimplements Era3D's documented input preprocessing and builds the conditioning tensors in the
layout its U-Net expects. No Era3D source file is copied into this repository. The code calls Era3D at run time, so anyone
who distributes a combined work should check the AGPL-3.0 terms.

## Figures

Images in `assets/` are figures of the OPERA manuscript. The objects shown come from the Smithsonian Open Access 3D
collection (CC0), AntScan (CC BY 4.0), Sketchfab models under Creative Commons licences, and the Google Scanned Objects,
OmniObject3D and Toys4K datasets.
Per-object credits are on the [project page](https://opera-3d.github.io).

## Alignment checkpoints

The OPERA alignment checkpoints are ours. Each was trained on Objaverse objects against the outputs of one of the perception
models above and is only useful together with that model and the corresponding generator; see
[`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md).
