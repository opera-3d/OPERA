# Copy to my_env.sh, fill every path, then: OPERA_ENV=$PWD/my_env.sh bash flow/run_opera.sh check
# Every value is a path on YOUR machine. Nothing here is a credential; never put one in this file.

# --- Python: the TRELLIS.2 environment (python 3.10, torch 2.6.0+cu124, flash-attn 2.7.3, transformers 4.57.6, ...) ---
export PY=/path/to/conda/envs/trellis2/bin/python

# --- OPERA alignment checkpoints (4 files, 17 MB; docs/CHECKPOINTS.md) ---
export CKPT_DIR=/path/to/opera_checkpoints

# --- base models at the pinned revisions (docs/FLOW.md) ---
export HF_HUB_CACHE=/path/to/huggingface/hub        # holds microsoft/TRELLIS.2-4B and microsoft/TRELLIS-image-large
export T2_MODEL_DIR=$HF_HUB_CACHE/models--microsoft--TRELLIS.2-4B/snapshots/af44b45f2e35a493886929c6d786e563ec68364d
export SS_DECODER_DIR=$HF_HUB_CACHE/models--microsoft--TRELLIS-image-large/snapshots/25e0d31ffbebe4b5a97464dd851910efc3002d96
export VGGT_CKPT_DIR=$HF_HUB_CACHE/models--Stable-X--vggt-object-v0-1/snapshots/aac569c280b52ccda1c84a81cd0e27e947bc2cf5
export RECONVIAGEN_ROOT=/path/to/ReconViaGen        # git clone, commit f6720923260927333e22761fa722144d214733d9
export DINOV3_REPO=/path/to/dinov3                  # git clone facebookresearch/dinov3, commit 6876159a11b4df116f30f667f8c9888617df0751
export DINOV3_WEIGHTS=/path/to/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth   # Meta's file (sha256 8aa4cbdd...)
export COND_PATH=/path/to/dinov3-vitl16-pretrain-lvd1689m                      # converted with convert_dinov3_vitl16_to_hf.py

# --- this input set ---
export SET=my_set                                   # a name; outputs go to $WORK/$SET
export WORK=/path/to/work                           # outside this repository (the repository must stay clean)
export RENDER_DIR=$WORK/$SET/render                 # written by prep-images
export DATA=$WORK/$SET/data                         # written by prep-images
export IDS=$DATA/ids.txt                            # one object id per line (prep-images writes it)
# prep-images: IMAGES=<dir of RGBA png/webp> or IMAGE_MANIFEST=<tsv object_id<TAB>image_path>; FIT=1 to pad/resize to 1024
# optional: OBJECTS_PER_PROCESS (default 25, generation and export)
