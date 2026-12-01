# What differs from the research code

This repository is an export of our private research code, limited to inference. `SOURCE_MANIFEST.sha256` lists every
exported file with its source and says whether it is byte-identical to that source; `python tools/verify_source.py` checks
the list. The research repositories are private and unchanged.

| Folder | Source | Files | Byte-identical |
|---|---|---|---|
| `flow/geometry/` | Research tag `combined-ds-v1-geometry` = commit `a70b1ae` of the reported geometry runs plus an input adapter for user image sets (`custom` dataset) | 54 | 52 |
| `flow/material/` | Research tag `combined-ds-v1` = commit `f2a6781` of the reported material and export runs plus the entrypoint folder | 78 | 75 |
| `diffusion/` | Extraction of 25 September 2026 from the diffusion research code at commit `fbb14ec` | 13 | 11 |

## Edited files

| File | Change | Effect on results |
|---|---|---|
| `flow/geometry/src/opera_flow/config.py`, `flow/material/src/opera_flow/config.py` | Two descriptive strings held an absolute path of our cluster; the prefix is now `<DINOV3_HF_DIR>` | None. The code checks file hashes, not these strings |
| `flow/geometry/src/opera_flow/gpam/generate_gpam.py` | The constructor `build_readout` (8 lines) is copied into `load_readout` instead of being imported from the training module, which is not part of this release | None. Same constructor; the published structure checkpoint loads through it (`flow/tools/load_check.py`) |
| `flow/material/handoff/combined/checkpoints.json`, `SHA256SUMS` | Public download location; size and sha256 of the published files; private notes removed | See [`CHECKPOINTS.md`](CHECKPOINTS.md) |
| `diffusion/run_inference.py` | The 4-line helper `freeze_backbone` is defined in place instead of being imported from the training module, which is not part of this release | None |
| `diffusion/tests/test_smoke.py` | The test of the training step and the training-input assertions were removed with the training module | 11 of the 12 original checks remain |

## New files

| File | Derived from | Notes |
|---|---|---|
| `flow/run_opera.sh` | The entrypoint of the reported runs (`handoff/combined/run_combined.sh`) | Same stage commands and settings. The two code trees are folders of one repository. `check` verifies file hashes instead of git ancestry. The ground-truth rendering and evaluation stages are not included |
| `flow/env.example.sh` | The environment template of the same entrypoint | Without the two checkout paths and Blender |
| `flow/fetch_checkpoints.sh`, `tools/fetch_checkpoints.py` | new | Download from the public release and verify |
| `flow/tools/load_check.py`, `diffusion/load_check.py` | new | Load the published checkpoints into the inference modules on CPU |
| `tools/verify_source.py`, `SOURCE_MANIFEST.sha256` | new | Integrity check of the exported code |
| `flow/geometry/third_party`, `flow/material/third_party` | new | Symbolic links to `third_party/`, so both trees find the one TRELLIS.2 submodule |
| `diffusion/README.md`, `diffusion/checkpoints.json` | new | |

## Checkpoint files

Six of the seven published checkpoint files were re-saved to remove absolute paths of our cluster from their metadata
and, for the diffusion files, the optimiser state. Every tensor is bit-identical to the research file.
[`CHECKPOINTS.md`](CHECKPOINTS.md) gives the details and both sets of hashes.

## Not part of this release

- Training code, training data preparation, training configurations and job scripts.
- Evaluation code, ground-truth rendering, benchmark object lists and statistics scripts.
- Mesh reconstruction for the diffusion branch.
- Experiment logs, results and internal documents.

A few modules in `flow/*/src/opera_flow` contain functions that inference does not call (for example feature extraction
over a dataset). They are present because the inference code imports other functions from the same files, and removing
them would mean editing code that the reported runs used. Nothing in this repository launches training.
