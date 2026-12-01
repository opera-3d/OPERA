# OPERA on multiview diffusion (Era3D)

Guided multiview sampling with Era3D on one input image: the alignment modules, the perceptual discrepancies and the latent
update rules of the configurations reported in the paper, with the trained alignment checkpoints.

**Status: reference implementation, not yet run end to end.** The code in `opera/` was extracted on 25 September 2026 from
the research implementation that produced the reported runs and reorganised into modules. Its components were compared
with that implementation, and the published checkpoints load into it, but this folder has not been run on a GPU with Era3D.
See [What was tested](#what-was-tested).

| Piece | In this folder |
|---|---|
| Feature extraction and alignment modules (GPAM) | Yes: `opera/features.py`, `opera/heads.py` |
| Perceptual discrepancies and guided sampling, five reported configurations | Yes: `opera/losses.py`, `opera/guidance.py`, `opera/config.py`, `run_inference.py` |
| Trained alignment checkpoints (depth, Caption–T5, DINOv3) | Yes, by download: `checkpoints.json` |
| Era3D and the perception models | No. Install them from their official sources; see [`../THIRD_PARTY.md`](../THIRD_PARTY.md) |
| Mesh reconstruction from the generated views | No. It is Era3D's downstream stage |
| Captioning for the Caption–T5 target | No. Pass a caption; the prompt we used is below |

## Files

| File | Component |
|---|---|
| `opera/features.py` | Hooks on the last three decoder stages of the U-Net; `AggregationNetwork` (per-stage GroupNorm, 1×1 convolution, GELU, bilinear resize, softmax-weighted sum); view selection |
| `opera/heads.py` | Perception mapping: `SpatialMappingHead` (depth, DINOv3), `GlobalMappingHead` (Caption–T5) |
| `opera/losses.py` | Standardised MSE over H,W or over C,H,W; linear CKA; cosine discrepancy; the spatial objective (front-view term plus CKA on the other views) |
| `opera/guidance.py` | Gradient normalisation, the three latent update rules, and the sampling loop (guidance update, classifier-free-guidance denoising, scheduler step) |
| `opera/targets.py` | Targets from the input image: Depth Anything V2 `refinenet3` features, DINOv3 patch tokens, mean-pooled T5 caption embedding |
| `opera/era3d_io.py` | Era3D's input preprocessing and conditioning tensors (the backbone's own procedure, reimplemented) |
| `opera/config.py` | The five named configurations |
| `run_inference.py` | Entry point for one image |
| `load_check.py` | Loads the three checkpoints into the modules on CPU |
| `tests/test_smoke.py` | Mechanism checks on synthetic tensors with stub models |

Named configurations (`--config`), matching the latent-update table in the appendix of the paper:

| Name | Targets | Latent update | Front-view MSE standardisation | η | λ |
|---|---|---|---|---|---|
| `depth_only` | depth | AdamW | C,H,W | 2.5e-3 | |
| `caption_t5_only` | Caption–T5 | ρ-normalised | none (cosine) | 1e-3 | |
| `spatial_dino_only` | DINOv3 | AdamW | H,W | 1e-3 | |
| `depth_t5_gso` | depth + Caption–T5 | per-target ρ | depth: C,H,W | 2.5e-3 / 1e-3 | 0.75 / 0.25 |
| `depth_dinov3_omni` | depth + DINOv3 | per-target ρ | both: H,W | 2.5e-3 / 1e-3 | 0.75 / 0.25 |

All use one update per denoising step, 40 DDIM steps, classifier-free guidance scale 3.0, a 420 px object crop on a 512 px
canvas, seed 42, and views 0, 1 and 5 (front, front right, front left). `depth_t5_gso` is the combined setting reported on
GSO and `depth_dinov3_omni` the one reported on OmniObject3D. The configurations differ in standardisation and update rule
because the reported runs did; the differences are kept, not unified. `baseline` runs Era3D without guidance.

## Install

```bash
cd diffusion
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-smoke.txt      # torch 2.1.0, numpy, Pillow: enough for the two checks below
python tests/test_smoke.py                           # 11 mechanism checks on synthetic tensors, CPU

python ../tools/fetch_checkpoints.py checkpoints.json /path/to/opera_checkpoints     # 3 files, 13 MB
python load_check.py /path/to/opera_checkpoints                                       # builds each module, loads its weights
```

For inference, also install `requirements.txt` (diffusers 0.27.2, transformers 4.44.2 and the other pinned packages) and
Era3D's own requirements, with the PyTorch 2.1.0 build that matches your CUDA version.

## Checkpoints and loading

Each checkpoint is a dictionary with two state dictionaries, `agg_net` and `head`, and a `meta` record. Loading one by hand:

```python
import torch
from opera.features import AGGREGATED_CHANNELS, TARGET_SIZE, AggregationNetwork
from opera.heads import SpatialMappingHead

ck = torch.load("/path/to/opera_checkpoints/era3d_gpam_depth.pt", map_location="cpu", weights_only=True)
agg = AggregationNetwork(out_channels=AGGREGATED_CHANNELS, target_size=TARGET_SIZE)
agg.load_state_dict(ck["agg_net"])
head = SpatialMappingHead(2 * AGGREGATED_CHANNELS, 256, TARGET_SIZE, 64)      # depth: 256 channels at 64 x 64
head.load_state_dict(ck["head"])
```

The DINOv3 head is `SpatialMappingHead(2 * AGGREGATED_CHANNELS, 1024, TARGET_SIZE, 32)` and the Caption–T5 head is
`GlobalMappingHead(2 * AGGREGATED_CHANNELS, 768)`. `run_inference.py` does this for the targets of the chosen configuration.

## Inference on one image

```bash
cp assets.example.json assets.json                   # fill in local paths, including the three checkpoint files

python run_inference.py --config baseline          --input object.png --out out/baseline
python run_inference.py --config depth_dinov3_omni --input object.png --out out/guided
python run_inference.py --config depth_t5_gso      --input object.png --caption "a red toy fire truck with a white ladder" --out out/guided_t5
```

The input is one RGBA image of the object. The output is six colour views and six normal views, `rgb_{view}.png` and
`normals_{view}.png`, plus the preprocessed input. No ground truth is read.

`assets.json` points to the Era3D repository and its 512 px six-view checkpoint, the perception model of each enabled target,
and the alignment checkpoints. Without an alignment checkpoint a guided configuration stops with an error; it never falls back
to random weights.

**Captions.** The reported runs captioned the input image with Qwen2.5-VL-72B-Instruct, greedy decoding, and this prompt:

> Describe this 3D object in detail for the purpose of 3D reconstruction. Focus on: 1. What the object is (category,
> identity) 2. Key visual features (colors, textures, materials) 3. Geometric shape (rigid vs soft, angular vs round,
> proportions) 4. Distinctive parts and their positions (e.g., 'hat on top', 'arm raised to the right') 5. Pose or
> configuration (if character/articulated). Write a single concise paragraph of 2-4 sentences.

Pass your own caption with `--caption`, or a precomputed embedding with `--t5_emb`.

**Hardware.** One CUDA GPU. The reported runs used an H100 80 GB. Sampling runs the frozen U-Net twice per step and keeps
the graph through the decoder stages for the guidance pass; we have not measured the minimum memory.

## What was tested

- **Tested.** The 11 mechanism checks pass on CPU with PyTorch 2.1.0 (Python 3.11) and with PyTorch 2.6.0 (Python 3.12).
  They cover shapes, finite discrepancies, gradient flow to the latents through frozen modules, that the alignment modules do
  not change during guidance, the five update configurations, seeded conditioning and a two-step sampling loop with stubs.
- **Tested.** The three published checkpoints load strictly into `AggregationNetwork` and the mapping heads on CPU
  (`load_check.py`).
- **Tested at extraction.** 14 component comparisons against the research implementation on identical synthetic inputs,
  with weights copied between the two, were bit-exact: both standardised-MSE variants, CKA, the cosine discrepancy, the two
  assembled spatial objectives, gradient normalisation, the aggregation network, both mapping heads and the input
  preprocessing.
- **Not tested.** `run_inference.py` on a GPU with Era3D, the perception models and the published checkpoints. Image
  quality and any reported number. The full sampling loop is not established as bit-exact with a reported run.
- **Known difference from the reported runs.** The entry point seeds all random generators before the conditioning is
  built; the research entry point left the image-embedding noise unseeded.

Two edits were made to the extraction for this release; see [`../docs/MODIFICATIONS.md`](../docs/MODIFICATIONS.md).
