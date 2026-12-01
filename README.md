# OPERA: Learning Perceptual Alignment to Guide Single-Image 3D Generation

Y Huynh, Dinh Bao Duy Pham, Water Tran, Duc Thanh Nguyen, Mohamed Abdelrazek

[Project page and interactive 3D gallery](https://opera-3d.github.io/) · [Checkpoints](https://github.com/opera-3d/OPERA/releases/tag/v1.0.0) · [TRELLIS.2 guide](docs/FLOW.md) · [Era3D guide](diffusion/README.md) · Paper: under review

![A mammoth skeleton reconstructed from one input image. Marked regions show errors of the TRELLIS.2 baseline in the ribcage geometry and the tusk appearance; with perceptual guidance, the OPERA result is closer to the ground-truth scan.](assets/teaser.jpg)

Single-image 3D generators produce plausible objects, but often not the object in the image. OPERA keeps the generator
frozen and steers its sampling with pretrained perception models. A small alignment module (GPAM) maps the generator's
intermediate features to a perception model's representation; the discrepancy between that prediction and the same
representation of the input image guides each sampling step. The same mechanism works on two different kinds of
generator: multiview diffusion (Era3D) and native 3D flow matching (TRELLIS.2). Only the alignment modules are trained.

## News

| Date | Update |
|---|---|
| 1 December 2026 | **Initial release.** Pretrained alignment checkpoints and inference code for TRELLIS.2 and Era3D. |

Further updates will follow. See [`CHANGELOG.md`](CHANGELOG.md).

## How it works

![Diagram of the OPERA loop: the input image goes to a frozen perception model, giving a fixed target; the generator's features go through the alignment module GPAM, giving a prediction; their discrepancy yields a gradient that updates the sampling state before the sampler continues.](assets/framework.jpg)

*Perceptual alignment and guidance. The perception model sees only the input image and gives a fixed target. At each
sampling step, GPAM predicts that target from the generator's features, and the gradient of the discrepancy updates the
sampling state before the sampler continues.*

- **No ground truth at inference.** Guidance reads the input image only: no reference view, camera or mesh.
- **Trained alignment modules are required.** They are small (at most about 1 M parameters each) and are provided
  [here](docs/CHECKPOINTS.md). The generators and perception models stay frozen and come from their official sources.
- **One update rule per backbone.** Gradient-based guidance of the denoising latents for diffusion; guidance of the flow
  state for flow matching.

## Supported backbones

| Backbone | Paradigm | Perception targets | Code in this release | Checkpoints |
|---|---|---|---|---|
| TRELLIS.2-4B | Native 3D flow matching | Structure: VGGT-object features. Material: DINOv3 features and input RGB | Baseline and guided inference, image to textured GLB. This is the code path of our reported runs | 4 files |
| Era3D | Multiview diffusion | Depth Anything V2 features, DINOv3 features, caption embedding (T5) | Baseline and guided inference, image to six views, as a reference implementation. Not yet run end to end in this form; mesh reconstruction is not included | 3 files |

<details>
<summary>OPERA on Era3D (diagram)</summary>

![OPERA for multiview diffusion: the alignment module reads U-Net features of the joint multiview latent, predicts the perceptual target, and the discrepancy gradient updates the latent before each denoising step; a surface reconstruction stage then builds the 3D object from the generated views.](assets/opera_diffusion.jpg)

</details>

<details>
<summary>OPERA on TRELLIS.2 (diagram)</summary>

![OPERA for native 3D flow matching: TRELLIS.2 runs structure, shape and material flows in sequence; OPERA guides the structure flow with a ray-projected alignment module and the material flow with a surface alignment module and an optional RGB module; the shape flow is unguided.](assets/opera_flow.jpg)

</details>

## Quick start

**1. Check the release without a GPU** (Python with `torch` and `numpy`):

```bash
git clone https://github.com/opera-3d/OPERA.git && cd OPERA
bash flow/fetch_checkpoints.sh ckpt                                   # 4 TRELLIS.2 modules, 17 MB, sha256-verified
python tools/fetch_checkpoints.py diffusion/checkpoints.json ckpt     # 3 Era3D modules, 13 MB
python flow/tools/load_check.py ckpt                                  # builds each module and loads its weights
python diffusion/load_check.py ckpt
```

**2. TRELLIS.2: one image to a textured GLB** (H100 80 GB or H200; full steps in [`docs/FLOW.md`](docs/FLOW.md)):

```bash
git submodule update --init third_party/TRELLIS.2
cp flow/env.example.sh my_env.sh && export OPERA_ENV=$PWD/my_env.sh    # fill in the paths of the base models
R="bash flow/run_opera.sh"
$R check
IMAGES=/data/my_images FIT=1 $R prep-images          # RGBA images, background removed
$R b0 && $R structure && $R inputs
for arm in stock combined; do $R texture $arm; $R export $arm; done   # baseline and OPERA
```

**3. Era3D: one image to six views** (full steps in [`diffusion/README.md`](diffusion/README.md)):

```bash
cd diffusion && cp assets.example.json assets.json                     # fill in the paths of Era3D and the perception models
python run_inference.py --config baseline          --input object.png --out out/baseline
python run_inference.py --config depth_dinov3_omni --input object.png --out out/guided
```

## Installation

OPERA runs inside the environment of each generator. Neither generator nor any perception model is redistributed here.

| | TRELLIS.2 branch | Era3D branch |
|---|---|---|
| Environment | TRELLIS.2 at commit `75fbf01` (submodule). We ran Python 3.10, PyTorch 2.6.0+cu124, CUDA 12.4 | Era3D's environment. `diffusion/requirements.txt` pins PyTorch 2.1.0, diffusers 0.27.2, transformers 4.44.2 |
| GPU we ran on | NVIDIA H100 80 GB and H200. Material guidance can need almost 80 GB | NVIDIA H100 80 GB |
| Generator weights | `microsoft/TRELLIS.2-4B`, `microsoft/TRELLIS-image-large` | `pengHTYX/MacLab-Era3D-512-6view` |
| Perception models | VGGT-object (`Stable-X/vggt-object-v0-1`), DINOv3 ViT-L/16 | Depth Anything V2 ViT-L, DINOv3 ViT-L/16, T5-base |
| Details | [`docs/FLOW.md`](docs/FLOW.md) | [`diffusion/README.md`](diffusion/README.md) |

Pinned revisions and the licence of every third-party component are in [`THIRD_PARTY.md`](THIRD_PARTY.md). Several of them
restrict commercial use.

## Checkpoints

All seven files are assets of the release [`v1.0.0`](https://github.com/opera-3d/OPERA/releases/tag/v1.0.0); hashes, loading
code and provenance are in [`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md).

| File | Backbone | Module |
|---|---|---|
| `structure_head_lambda0.6_270006t2_final.pt` | TRELLIS.2 | Structure alignment module |
| `vggt_obj_pca_269153.npz` | TRELLIS.2 | PCA projection of the VGGT-object target |
| `dinov3_feature_head_298052_final.pt` | TRELLIS.2 | Material alignment module (DINOv3) |
| `rgb4v_head_301433_final.pt` | TRELLIS.2 | Material RGB module |
| `era3d_gpam_depth.pt` | Era3D | Depth alignment module |
| `era3d_gpam_caption_t5.pt` | Era3D | Caption–T5 alignment module |
| `era3d_gpam_dinov3.pt` | Era3D | DINOv3 alignment module |

## Results in the paper

![Three objects (Badge of the Black Prince, Statue of Liberty, armillary sphere), each shown as normal map and textured render in the columns input, TRELLIS.2, guided structure flow, guided material flow, combined, ground truth, ReconViaGen and Hi3DGen, with insets on local details.](assets/qualitative_flow.jpg)

*TRELLIS.2: structure and material guidance improve complementary aspects of instance fidelity. Insets highlight local
details; ReconViaGen and Hi3DGen are external comparisons.*

![Six objects (book, helmet, bust, axe, four-faced sculpture, The Thinker): for each, the Era3D reconstruction, the OPERA reconstruction and the ground truth side by side, with the input image as an inset.](assets/qualitative_diffusion.jpg)

*Era3D: each example compares Era3D, OPERA and the ground truth, with the input image as an inset.*

The numbers below are the means reported in the manuscript. They cannot be reproduced from this release alone, which has
no evaluation code.

| TRELLIS.2 on Toys4K (1,250 objects) | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| Baseline | 23.90 | 0.9436 | 0.0728 |
| Structure | 24.06 | 0.9441 | 0.0702 |
| Material | 24.19 | 0.9438 | 0.0723 |
| Structure + Material | **24.38** | **0.9444** | **0.0697** |

| Era3D | CD ↓ (10⁻³) | IoU ↑ | F1@0.1 ↑ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|---|
| GSO (30 objects), baseline | 16.46 | 0.531 | 0.801 | 21.54 | 0.9222 | 0.0705 |
| GSO, depth + Caption–T5 | **11.45** | **0.574** | **0.842** | **22.42** | **0.9283** | **0.0613** |
| OmniObject3D (100 objects), baseline | 35.78 | 0.499 | 0.683 | 20.44 | 0.9162 | 0.0842 |
| OmniObject3D, depth + DINOv3 | **26.89** | **0.512** | **0.705** | **21.25** | **0.9205** | **0.0746** |

Structure guidance on Toys4K also lowers mean Chamfer distance from 0.010546 to 0.009387 and raises F1@0.01 from 0.416 to
0.427. Not every difference is statistically established: the paired tests in the paper do not establish the Chamfer
improvement on Toys4K (p = 0.11) or on GSO (p = 0.28), while the F1 and appearance improvements on Toys4K are significant.

[![Cross-domain results on archaeology, insect, medical and biology objects: each row shows TRELLIS.2, OPERA and the ground truth.](assets/qualitative_cross_domain.jpg)](https://opera-3d.github.io/#explore)

*Cross-domain transfer without further training: each row shows TRELLIS.2, OPERA and the ground truth. These objects can be
rotated in the [interactive gallery](https://opera-3d.github.io/#explore).*

## What this release contains, and what it does not

| | Status |
|---|---|
| Pretrained alignment checkpoints, both backbones | **Included** (release assets, sha256-verified) |
| Inference code, TRELLIS.2 | **Included.** The method code is byte-identical to our research tags except for the edits in [`docs/MODIFICATIONS.md`](docs/MODIFICATIONS.md). The tags are the commits of the reported runs plus an input adapter for user image sets |
| Inference code, Era3D | **Included** as a reference implementation extracted from the research code |
| Training code and training data | Not included |
| Evaluation code and benchmark object lists | Not included |
| Mesh reconstruction from Era3D views | Not included (Era3D's downstream stage) |
| Third-party generators, perception models and datasets | Not included; see [`THIRD_PARTY.md`](THIRD_PARTY.md) |

**What was actually tested for this release.** On CPU: integrity of the exported code against the research sources
(`tools/verify_source.py`), download and sha256 of the release assets, loading of all seven checkpoints into the inference
modules, the image preparation stage of the TRELLIS.2 entrypoint, and the 11 mechanism checks of the Era3D code.
**Not tested: GPU inference from this repository.** The TRELLIS.2 stage commands are those of our reported runs, but no
end-to-end run was made from this layout with the published files; the Era3D entry point has not been run with Era3D. The
two guides list each item.

## Limitations

- Guidance adds sampling time: about 1.4× for Era3D (including mesh reconstruction) and 5.5× for TRELLIS.2 on an H100 in
  our measurements.
- TRELLIS.2 output depends on the GPU model, and structure guidance is not bit-reproducible between runs.
- Material guidance is switched off for an object when the camera fitted to the input image is unreliable (silhouette IoU
  below 0.8) or when memory runs out; the output is then the unguided one, and `meta.json` records it.
- The TRELLIS.2 branch expects an RGBA image with the background removed and assumes a 45° field of view. Photographs with
  unknown cameras are untested.
- Fine surface detail remains difficult; guidance improves the mean, not every object.

## Citation

The paper is under review. Until it is published, please cite it as:

```bibtex
@unpublished{huynh2026opera,
  title  = {{OPERA}: Learning Perceptual Alignment to Guide Single-Image {3D} Generation},
  author = {Huynh, Y and Pham, Dinh Bao Duy and Tran, Water and Nguyen, Duc Thanh and Abdelrazek, Mohamed},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## Licence

OPERA source code and its documentation are released under the [MIT licence](LICENSE).
The seven OPERA checkpoint and PCA assets in `v1.0.0` are released under
[CC BY-NC 4.0](LICENSE-CHECKPOINTS.md), for non-commercial use with attribution.

These grants cover only OPERA-owned material. Figures, datasets, third-party code and external model weights retain their
own terms ([`THIRD_PARTY.md`](THIRD_PARTY.md)). The code licence does not grant permission to use the complete pipeline
commercially or override any third-party restrictions.

## Acknowledgements

OPERA builds on [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) and [Era3D](https://github.com/pengHTYX/Era3D), and on the
perception models [VGGT](https://github.com/facebookresearch/vggt) (the object-focused variant released with
[ReconViaGen](https://github.com/GAP-LAB-CUHK-SZ/ReconViaGen)), [DINOv3](https://github.com/facebookresearch/dinov3),
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and T5. The alignment modules were trained on
[Objaverse](https://objaverse.allenai.org) objects. We thank the authors of these works, and of the Google Scanned Objects,
OmniObject3D, Toys4K, Smithsonian Open Access, MedShapeNet and AntScan collections used in the paper.
