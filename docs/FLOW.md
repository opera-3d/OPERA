# OPERA on native 3D flow matching (TRELLIS.2)

Baseline and guided single-image inference with TRELLIS.2. Paths are relative to the repository root.

- [What is included](#what-is-included)
- [Requirements](#requirements)
- [Base models](#base-models)
- [Alignment checkpoints](#alignment-checkpoints)
- [Inference](#inference)
- [Read before interpreting results](#read-before-interpreting-results)
- [Measured cost](#measured-cost)
- [What was tested](#what-was-tested)

## What is included

| Path | Contents | Source |
|---|---|---|
| `flow/geometry/` | Baseline structure and shape generation; structure guidance | Research tag `combined-ds-v1-geometry` |
| `flow/material/` | Material guidance; GLB export; checkpoint manifest | Research tag `combined-ds-v1` |
| `flow/run_opera.sh` | One entrypoint for all inference stages | Derived from the entrypoint of the reported runs |
| `flow/tools/load_check.py` | Loads the four checkpoints through the inference loaders on CPU | New in this release |

The two folders hold two versions of the `opera_flow` package on purpose. The reported runs used two commits of our research
code, one for geometry and one for material, and this release keeps both instead of merging them. Every file is listed in
`SOURCE_MANIFEST.sha256` with its origin, and [`MODIFICATIONS.md`](MODIFICATIONS.md) lists each edit made for the release.

TRELLIS.2 runs three flows in sequence: sparse structure, shape and material. OPERA guides the first and the third. The shape
flow is unchanged.

| Arm | Structure | Material | Name in the paper |
|---|---|---|---|
| `stock` | TRELLIS.2 | TRELLIS.2 | Baseline |
| `structure` | guided | TRELLIS.2 | Structure |
| `material` | TRELLIS.2 | guided | Material |
| `combined` | guided | guided | Structure + Material |

Settings of the reported runs, fixed in `flow/run_opera.sh`:

| Stage | Setting |
|---|---|
| Base model | TRELLIS.2-4B, `1024_cascade` pipeline, base seed 0 |
| Structure | Alignment module trained with layout supervision weight 0.6; guidance scale 0.0025; window t in [0.3, 1]; trust factor 0.1; VGGT-object target of the input image |
| Material | DINOv3 feature module and RGB module, weights 1:1 after separate gradient normalisation; guidance scale 0.0025; window [0.3, 1]; trust factor 0.1; silhouette gate at IoU 0.8 |
| Views at inference | The input image only. No ground-truth image, view, camera or mesh is read |

## Requirements

- **GPU.** NVIDIA H100 80 GB or H200. These are the only GPU models we ran. TRELLIS.2 output changes with the GPU model, so
  run every arm of a comparison on one model. The material stage can need almost 80 GB.
- **Environment.** The TRELLIS.2 environment of the pinned commit (its `README` and `setup.sh`). Versions we ran with:
  Python 3.10, PyTorch 2.6.0+cu124, CUDA 12.4, flash-attn 2.7.3, transformers 4.57.6, nvdiffrast 0.4.0, cumesh, o_voxel,
  flex_gemm, trimesh 5.1.0, scipy 1.15.3, lpips 0.1.4, numpy 2.2.6, pyyaml. The full package list is
  `flow/material/handoff/combined/reference_env_trellis2.txt`.
- **Clean checkout.** The code records the commit in every output and refuses to run from a checkout with modified tracked
  files. Keep your environment file and all outputs outside the repository, or untracked.

```bash
git clone https://github.com/opera-3d/OPERA.git
cd OPERA
git submodule update --init third_party/TRELLIS.2        # pinned at 75fbf0183001ed9876c8dbb35de6b68552ee08bd
```

## Base models

None is redistributed here. Each comes from its official source at a pinned revision; licences are in
[`../THIRD_PARTY.md`](../THIRD_PARTY.md).

| Model | How to get it |
|---|---|
| TRELLIS.2-4B | `huggingface-cli download microsoft/TRELLIS.2-4B --revision af44b45f2e35a493886929c6d786e563ec68364d` |
| TRELLIS-image-large (sparse-structure decoder) | `huggingface-cli download microsoft/TRELLIS-image-large --revision 25e0d31ffbebe4b5a97464dd851910efc3002d96` |
| VGGT-object | `huggingface-cli download Stable-X/vggt-object-v0-1 --revision aac569c280b52ccda1c84a81cd0e27e947bc2cf5` |
| ReconViaGen code (provides the VGGT module) | `git clone https://github.com/GAP-LAB-CUHK-SZ/ReconViaGen && git -C ReconViaGen checkout f6720923260927333e22761fa722144d214733d9` |
| DINOv3 code | `git clone https://github.com/facebookresearch/dinov3 && git -C dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751` |
| DINOv3 ViT-L/16 LVD-1689M weights | Meta's access request for DINOv3; file `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` |

Put the two TRELLIS snapshots in the same Hugging Face cache (`HF_HUB_CACHE`).

TRELLIS.2 also needs the DINOv3 weights in `transformers` format. Every run of ours used a local conversion of the Meta file,
and the code refuses any other files:

```bash
python flow/material/handoff/combined/convert_dinov3_vitl16_to_hf.py /path/to/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
    /path/to/dinov3-vitl16-pretrain-lvd1689m /path/to/dinov3      # transformers 4.57.6, torch 2.6.0
```

`run_opera.sh check` compares the hashes of the converted files with the ones we used. We expect the conversion to reproduce
them but have not re-tested that; if they differ, stop rather than edit the pins.

## Alignment checkpoints

Four files, 17 MB, published as assets of the GitHub release (details in [`CHECKPOINTS.md`](CHECKPOINTS.md)):

```bash
bash flow/fetch_checkpoints.sh /path/to/opera_checkpoints     # download, then verify size and sha256
python flow/tools/load_check.py /path/to/opera_checkpoints    # optional: build each module and load its weights on CPU
```

`load_check.py` needs only `torch` and `numpy`. It prints, for example,
`structure  HiddenReadout: DiT layers [16, 22, 28], 864,420 parameters`.

## Inference

```bash
cp flow/env.example.sh my_env.sh          # fill every path; keep WORK outside this repository
export OPERA_ENV=$PWD/my_env.sh
R="bash flow/run_opera.sh"

$R check                                  # code hashes, pins, checkpoints, base-model hashes, imports (no GPU)
IMAGES=/data/my_images FIT=1 $R prep-images      # one RGBA image per object
$R b0                                     # baseline sparse structure and shape
$R structure                              # structure guidance (needs b0)
$R inputs                                 # VGGT camera and DINOv3 targets of the input image
for a in stock combined; do $R texture $a; $R export $a; done       # also: structure, material
$R status
```

Result: `$WORK/$SET/texture/<arm>/<run>/<object>/in0_s0/model.glb`, a textured mesh in the TRELLIS.2 frame (glTF, Y up).
`meta.json` next to it records seeds, time, peak memory and the two fallback flags described below.

For a single image, put it alone in the `IMAGES` folder; the object id is the file name without its extension.

**Example with the two sample images that ship with the TRELLIS.2 submodule** (MIT licence):

```bash
IMAGE_MANIFEST=$PWD/flow/material/handoff/combined/examples/trellis2_examples.tsv FIT=1 bash flow/run_opera.sh prep-images
```

then run the stages above. Expected cost: a few GPU-minutes plus model loading.

**Input images.** One RGBA PNG or WebP per object with the background already removed (a real alpha channel). The pipeline
never removes backgrounds. Images must be square at 1024 px, or pass `FIT=1` to pad and resize. The object should be roughly
centred and seen from the front. The structure stage assumes a 45° field of view; for photographs this is an assumption and
its effect is untested.

On Slurm, wrap each stage in a one-GPU job and run the stages in order.

## Read before interpreting results

- **Camera gate.** If the fitted camera's silhouette IoU is below 0.8, the material stage runs unguided for that object
  and `meta.json` records `cam_gate: true`. In our Toys4K run this happened for 99 of 1,250 objects with material guidance
  and 89 with structure and material guidance.
- **Memory fallback.** `guidance_oom_fallback: true` means the guided material stage ran out of memory and the object was
  textured unguided (3 and 4 of 1,250 objects in those two runs).
- **Structure stage reproducibility.** Its backward pass is not bit-reproducible between runs. Generate the structure
  geometry once; the `structure` and `combined` arms both read it.
- **Failures.** `$R b0 --retry-failed`, `$R structure --retry-failed` and `$R export <arm> --retry-failed` redo only the
  failed objects, one per process. An object that still fails is reported as missing, never dropped silently.

## Measured cost

Toys4K, 1,250 objects, one H100 80 GB per process, seed 0. Times exclude model loading (about 1 to 2 minutes per process).

| Stage | Per object, median / 90th percentile / maximum | Peak GPU memory, median / 90th percentile / maximum |
|---|---|---|
| Baseline structure and shape | 7.7 / 15.0 / 53.4 s | 12.0 / 15.8 / 56.3 GB |
| Guided structure and shape | 26.0 / 54.3 / 257.0 s | 23.8 / 23.8 / 47.8 GB |
| Material, guided | 25.8 / 64.3 / 336 s | 11.9 / 25.6 / 77.8 GB |
| Material, guided, on guided structure | 25.8 / 62.5 / 348 s | 12.3 / 25.7 / 76.9 GB |
| GLB export | about 141 to 250 s | not recorded |

These numbers come from our cluster and Toys4K object sizes. Other GPUs, CPUs and mesh sizes will differ. Meshes above
roughly 95 to 115 million faces hit out-of-memory errors in mesh processing.

## What was tested

| Item | Status |
|---|---|
| The method code in `flow/geometry` and `flow/material` | Run on GPU from our two research checkouts, for example on Toys4K (1,250 objects, H100) at the base commits of the two tags. The tags add only an input adapter for user image sets |
| Code integrity | 127 of 132 files are byte-identical to the research tags; the 5 edited files are listed in `MODIFICATIONS.md`; `python tools/verify_source.py` passes |
| Checkpoint download and verification (`flow/fetch_checkpoints.sh`) | Run against the public release assets |
| Checkpoint loading (`flow/tools/load_check.py`) | Run on CPU (macOS, PyTorch 2.6.0): all four files load through the inference loaders |
| `prep-images` and `status` through `flow/run_opera.sh` | Run on CPU with two synthetic RGBA images |
| Python syntax of every file; shell syntax of the scripts | Checked (`py_compile`, `bash -n`) |
| `run_opera.sh check` | **Not run** in this layout (needs the full environment and base models) |
| End-to-end GPU inference from this repository layout, with the published checkpoint files | **Not run.** The stage commands are those of the reported runs, and the published weights are bit-identical to the ones used, but no GPU run was made from this repository |
| DINOv3 conversion | Expected to reproduce the pinned files; **not re-tested** |
| GPUs other than H100 and H200; photographs with unknown camera | **Not tested** |
