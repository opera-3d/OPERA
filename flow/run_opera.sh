#!/usr/bin/env bash
# OPERA on native 3D flow matching (TRELLIS.2): one entrypoint for baseline and guided single-image inference.
# Structure guidance: alignment module trained with lambda_aux 0.6, eta 0.0025. Material guidance: DINOv3 feature module + RGB module,
# weights 1:1, eta 0.0025. One GPU, sequential stages, each resumable. Guide: docs/FLOW.md.
# Derived from the entrypoint used for the reported runs (handoff/combined/run_combined.sh at research tag combined-ds-v1): same stage
# commands and frozen settings. The two code trees are the folders geometry/ and material/ next to this script instead of two
# checkouts, `check` verifies file hashes (SOURCE_MANIFEST.sha256) instead of git ancestry, and the ground-truth rendering and
# evaluation stages are not part of this release. See docs/MODIFICATIONS.md.
#
#   OPERA_ENV=my_env.sh bash flow/run_opera.sh <stage> [arm] [--retry-failed]
#
# Stages (in order):
#   check                     code hashes, pins, checkpoints, base models, python packages (no GPU)
#   prep-images               input images -> RENDER_DIR, DATA, IDS              (IMAGES or IMAGE_MANIFEST, FIT=1)
#   b0                        baseline sparse structure + shape (TRELLIS.2)    -> $OUT/geometry/b0
#   structure                 structure guidance (needs b0)                      -> $OUT/geometry/structure
#   inputs                    VGGT camera + DINOv3 input-image targets (material stage inputs)
#   texture <arm>             arm = stock | structure | material | combined      -> $OUT/texture/<arm>/<arm dir>/<id>/in0_s0/
#   export <arm>              textured GLB per object                            -> .../in0_s0/model.glb
#   status                    per-stage counts
# --retry-failed (b0, structure, export): redo only the failed objects, one object per process, PYTORCH_NO_CUDA_MEMORY_CACHING=1
# (allocator-only; no numeric change), then re-merge. Use it once; an object that still fails is reported, never dropped.
set -euo pipefail
: "${OPERA_ENV:?set OPERA_ENV to your filled copy of env.example.sh}"
# shellcheck disable=SC1090
source "$OPERA_ENV"
STAGE=${1:?stage}; ARM=${2:-}; RETRY=0
for a in "$@"; do [ "$a" = --retry-failed ] && RETRY=1; done
[ "$ARM" = --retry-failed ] && ARM=""
for v in PY CKPT_DIR WORK SET RENDER_DIR DATA IDS; do : "${!v:?$v unset in $OPERA_ENV}"; done
OUT=$WORK/$SET
NPP=${OBJECTS_PER_PROCESS:-25}
FLOW=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$FLOW/.." && pwd)
GEOM_REPO=$FLOW/geometry; MAT_REPO=$FLOW/material      # the two code trees of this release
HERE=$MAT_REPO/handoff/combined
MAN=$HERE/checkpoints.json
# source of geometry/: research tag combined-ds-v1-geometry (base a70b1ae); source of material/: tag combined-ds-v1 (base f2a6781)
TRELLIS_COMMIT=75fbf0183001ed9876c8dbb35de6b68552ee08bd
# frozen recipe (never tuned on a target set)
SEED=0
STRUCT_SETTING=e0025; STRUCT_TAG=auxm0.25; GUIDANCE_CONFIG=configs/gpam/devtune_171026.json
VGGT_SHA256=65c4803ef021a4143bbe499faebaef1d1a522d1437b5742b89c85d557db4bba4
DINOV3_SHA256=8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035
DINOV3_COMMIT=6876159a11b4df116f30f667f8c9888617df0751
ETA_MATERIAL=0.0025; GUIDE_WEIGHTS="1 1"; T_WINDOW="0.3 1.0"; KAPPA=0.1; CAM_SOURCE=vggt; CAM_GATE=0.8
export ATTN_BACKEND=flash_attn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_CACHE TRELLIS2_COND_PATH="${COND_PATH:-}"
export FLEX_GEMM_AUTOTUNE_CACHE_PATH=${FLEX_GEMM_AUTOTUNE_CACHE_PATH:-$WORK/cache/flex_gemm/autotune_cache.json}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$WORK/cache/triton}

die() { echo "ERROR: $*" >&2; exit 2; }
log() { echo "[$(date '+%F %T')] $*"; }
ckpt() { "$PY" -c "import json,sys; m=json.load(open(sys.argv[1])); print(sys.argv[2]+'/'+[c['file'] for c in m['checkpoints'] if c['id']==sys.argv[3]][0])" "$MAN" "$CKPT_DIR" "$1"; }
ckpt_sha() { "$PY" -c "import json,sys; m=json.load(open(sys.argv[1])); print([c['sha256'] for c in m['checkpoints'] if c['id']==sys.argv[2]][0])" "$MAN" "$1"; }
clean() { [ -z "$(git -C "$1" status --porcelain --untracked-files=no)" ] || die "$1 has uncommitted changes (the run guard refuses a dirty tree)"; }
armdir() { case "$1" in stock) echo b0_eta0;; structure) echo gpam_eta0;; material) echo b0_rgbhead;; combined) echo gpam_rgbhead;;
           *) die "arm must be stock | structure | material | combined";; esac; }
geomof() { case "$1" in stock|material) echo "$OUT/geometry/b0";; structure|combined) echo "$OUT/geometry/structure";; esac; }

# replaces run_exp.sh: a fresh RUN_EXP_DIR with the meta.json fields opera_flow.runexp checks (description, job id, clean commit)
runexp() {  # <repo> <name> <description>
  clean "$1"
  local id="${SLURM_JOB_ID:-$(date +%s)$$}" d
  d="$OUT/exp/$2_$(date +%Y%m%d_%H%M%S)_$$_$RANDOM"
  mkdir -p "$d/tmp"
  "$PY" - "$d" "$id" "$3" "$(git -C "$1" rev-parse HEAD)" <<'P'
import json, os, sys, datetime
d, job, desc, commit = sys.argv[1:]
json.dump({"id": os.path.basename(d), "description": desc, "created_at": datetime.datetime.now().astimezone().isoformat(),
           "launcher": "run_opera.sh (writes the fields the run guard checks: description, job id, clean commit)",
           "slurm": {"job_id": job}, "git": {"commit": commit, "dirty": False}}, open(os.path.join(d, "meta.json"), "w"), indent=1)
P
  export RUN_EXP_DIR=$d SLURM_JOB_ID=$id SLURM_ARRAY_TASK_ID=0 TMPDIR=$d/tmp
  unset SLURM_ARRAY_JOB_ID
}

ids() { grep -v '^\s*$' "$IDS"; }
chunks() {  # <id list file> -> lines of comma-joined chunks of NPP ids
  awk -v n="$1" 'NF { a[c++]=$1 } END { for (i = 0; i < c; i += n) { s = a[i]; for (j = i + 1; j < i + n && j < c; j++) s = s "," a[j]; print s } }' "$2"
}

gen_one() {  # <kind b0|structure> <comma ids> <extra env assignment or ''> -> prints the generation dir
  local kind=$1 objs=$2 extra=$3 base desc
  (
    [ -n "$extra" ] && export "${extra?}"
    cd "$GEOM_REPO"
    export PYTHONPATH="$GEOM_REPO/src"
    if [ "$kind" = b0 ]; then
      runexp "$GEOM_REPO" "${SET}_b0" "opera inference: stock TRELLIS.2 (B0) sparse structure + shape, seed $SEED, set $SET ($(echo "$objs" | tr ',' '\n' | grep -c .) objects)${extra:+, $extra}"
      "$PY" -m opera_flow.generate --arm b0 --input-protocol known_camera --render-dir "$RENDER_DIR" \
        --trellis-model-dir "$T2_MODEL_DIR" --ss-decoder-dir "$SS_DECODER_DIR" --cond-kind local_conversion --cond-path "$COND_PATH" \
        --base-seed "$SEED" --objects "$objs" >&2 || true
    else
      base=$(readlink -f "$OUT/geometry/b0")
      runexp "$GEOM_REPO" "${SET}_structure" "opera inference: Flow-GPAM structure (lambda 0.6 head, Option 1, setting $STRUCT_SETTING, VGGT-object), seed $SEED, set $SET${extra:+, $extra}"
      "$PY" -m opera_flow.gpam.generate_gpam --option 1 --base-seed "$SEED" --baseline-dir "$base" --control none \
        --setting "$STRUCT_SETTING" --run-tag "$STRUCT_TAG" --objects "$objs" \
        --teacher vggt_obj --vggt-pca "$(ckpt vggt_obj_pca)" --reconviagen-root "$RECONVIAGEN_ROOT" \
        --vggt-ckpt-dir "$VGGT_CKPT_DIR" --vggt-sha256 "$VGGT_SHA256" --render-dir "$RENDER_DIR" \
        --readout-ckpt "$(ckpt structure_head)" --guidance-config "$GUIDANCE_CONFIG" \
        --trellis-model-dir "$T2_MODEL_DIR" --ss-decoder-dir "$SS_DECODER_DIR" --cond-kind local_conversion --cond-path "$COND_PATH" >&2 || true
    fi
    ls -d "$RUN_EXP_DIR"/outputs/gen_*/ 2>/dev/null | head -1
  )
}

merge() {  # <kind>: merge every recorded source dir into $OUT/geometry/<kind>_merge<N>, link $OUT/geometry/<kind>
  local kind=$1 n src=() d
  while read -r d; do [ -n "$d" ] && [ -f "$d/generation.json" ] && src+=(--gen-dir "$d"); done < "$OUT/geometry/$kind.sources"
  [ ${#src[@]} -gt 0 ] || die "no $kind generation dir produced (see the log above)"
  n=$({ ls -d "$OUT/geometry/${kind}_merge"* 2>/dev/null || true; } | wc -l | tr -d ' '); n=$((n + 1))
  local rc=0
  (cd "$GEOM_REPO" && "$PY" scripts/merge_generation_dirs.py "${src[@]}" --cohort "$IDS" --out "$OUT/geometry/${kind}_merge$n") || rc=$?
  ln -sfn "${kind}_merge$n" "$OUT/geometry/$kind"
  "$PY" - "$OUT/geometry/$kind/generation.json" <<'P'
import json, sys
o = json.load(open(sys.argv[1]))["objects"]
bad = sorted(k for k, v in o.items() if v.get("status") != "generated")
print(f"generated {len(o) - len(bad)} / {len(o)}; failed: {' '.join(bad) if bad else 'none'}")
P
  return $rc
}

generate() {  # <kind>
  local kind=$1 c d
  mkdir -p "$OUT/geometry"
  if [ "$RETRY" = 1 ]; then
    [ -L "$OUT/geometry/$kind" ] || die "no merged $kind dir to retry from"
    "$PY" -c "import json,sys; [print(k) for k,v in json.load(open(sys.argv[1]))['objects'].items() if v.get('status')!='generated']" \
      "$OUT/geometry/$kind/generation.json" > "$OUT/geometry/$kind.failed"
    [ -s "$OUT/geometry/$kind.failed" ] || { log "$kind: nothing failed"; return 0; }
    while read -r c; do
      log "$kind retry (one process, allocator flag): $c"
      d=$(gen_one "$kind" "$c" PYTORCH_NO_CUDA_MEMORY_CACHING=1); echo "$d" >> "$OUT/geometry/$kind.sources"
    done < "$OUT/geometry/$kind.failed"
  else
    [ ! -e "$OUT/geometry/$kind" ] || { log "$kind exists ($OUT/geometry/$kind); use --retry-failed for failures"; return 0; }
    : > "$OUT/geometry/$kind.sources"
    while read -r c; do
      log "$kind: process for $(echo "$c" | tr ',' '\n' | grep -c .) objects"
      d=$(gen_one "$kind" "$c" ""); echo "$d" >> "$OUT/geometry/$kind.sources"
    done < <(chunks "$NPP" "$IDS")
  fi
  merge "$kind" || log "$kind: some objects failed; run '$kind --retry-failed' once, then report what remains"
}

stage_check() {
  local ok=1 f
  clean "$ROOT"
  [ "$(git -C "$ROOT/third_party/TRELLIS.2" rev-parse HEAD 2>/dev/null)" = "$TRELLIS_COMMIT" ] || { echo "FAIL third_party/TRELLIS.2 not at $TRELLIS_COMMIT (git submodule update --init third_party/TRELLIS.2)"; ok=0; }
  "$PY" "$ROOT/tools/verify_source.py" "$ROOT" || { echo "FAIL code files differ from SOURCE_MANIFEST.sha256"; ok=0; }
  "$PY" "$HERE/verify_checkpoints.py" --dir "$CKPT_DIR" --manifest "$MAN" || ok=0
  "$PY" - "$VGGT_CKPT_DIR" "$VGGT_SHA256" "${DINOV3_WEIGHTS:-}" "$DINOV3_SHA256" "${COND_PATH:-}" "$T2_MODEL_DIR" "$SS_DECODER_DIR" <<'P' || ok=0
import hashlib, os, sys
vggt, vsha, dw, dsha, cond, t2, ss = sys.argv[1:]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
want = [(os.path.join(vggt, "model.safetensors"), vsha, "VGGT-object weights"), (dw, dsha, "DINOv3 Meta weights (.pth)"),
        (os.path.join(cond, "model.safetensors"), "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179", "DINOv3 converted weights"),
        (os.path.join(cond, "config.json"), "961f161bdd34bb089f690dce1e326111636b63354f223bcce86ff46192c0bb4d", "DINOv3 converted config")]
ok = True
for p, s, what in want:
    if not p or not os.path.isfile(p): print(f"FAIL {what}: missing {p}"); ok = False; continue
    got = sha(p); print(("ok  " if got == s else "FAIL") + f" {what}: {p} sha256 {got[:12]}" + ("" if got == s else f" != {s[:12]}")); ok &= got == s
for d, what in ((t2, "TRELLIS.2-4B snapshot"), (ss, "TRELLIS-image-large snapshot")):
    f = os.path.join(d, "pipeline.json" if "TRELLIS.2" in d else "ckpts")
    print(("ok  " if os.path.exists(f) else "FAIL") + f" {what}: {d}"); ok &= os.path.exists(f)
sys.exit(0 if ok else 1)
P
  "$PY" - <<'P' || ok=0
import importlib, sys
need = {"torch": "2.6.0", "transformers": "4.57.6"}
ok = True
for m in ("torch", "torchvision", "transformers", "flash_attn", "nvdiffrast", "cumesh", "o_voxel", "flex_gemm", "trimesh", "PIL", "scipy", "lpips"):
    try:
        v = getattr(importlib.import_module(m), "__version__", "?")
        flag = "ok  " if m not in need or str(v).startswith(need[m]) else "WARN"
        print(f"{flag} {m} {v}" + (f" (pinned {need[m]})" if flag == "WARN" else ""))
    except Exception as e:
        print(f"FAIL import {m}: {type(e).__name__}: {e}"); ok = False
import torch
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
sys.exit(0 if ok else 1)
P
  [ "$ok" = 1 ] && log "check passed" || die "check failed (see FAIL lines)"
}

stage_texture() {
  local arm=$1 ad gen root eta g=()
  ad=$(armdir "$arm")
  [ -f "$(geomof "$arm")/generation.json" ] || die "$arm needs $(geomof "$arm") (run its geometry stage first)"
  gen=$(readlink -f "$(geomof "$arm")")
  root=$OUT/texture/$arm; mkdir -p "$root" "$(dirname "$FLEX_GEMM_AUTOTUNE_CACHE_PATH")" "$TRITON_CACHE_DIR"
  case "$arm" in
    stock|structure) eta=0 ;;
    *) eta=$ETA_MATERIAL
       [ -f "$OUT/dinov3_targets/summary.json" ] || die "$arm needs the inputs stage"
       g=(--feature_head "$(ckpt dinov3_feature_head)" --feature_head_sha256 "$(ckpt_sha dinov3_feature_head)"
          --feature_target_dir "$OUT/dinov3_targets" --material_head "$(ckpt rgb4v_head)" --material_head_sha256 "$(ckpt_sha rgb4v_head)"
          --guide_weights $GUIDE_WEIGHTS --t_window $T_WINDOW --kappa $KAPPA) ;;
  esac
  local cell="{\"arm\": \"$arm\", \"eta\": \"$eta\", \"cam_source\": \"$CAM_SOURCE\", \"guide_weights\": \"$GUIDE_WEIGHTS\", \"t_window\": \"$T_WINDOW\", \"kappa\": \"$KAPPA\", \"coords_dir\": \"$gen\"}"
  if [ -f "$root/cell.json" ]; then [ "$(cat "$root/cell.json")" = "$cell" ] || die "$root holds another configuration: $(cat "$root/cell.json")"
  else printf '%s' "$cell" > "$root/cell.json"; fi
  clean "$MAT_REPO"
  log "texture $arm (eta $eta) on $gen"
  cd "$MAT_REPO"
  TRELLIS2_ROOT=$MAT_REPO/third_party/TRELLIS.2 "$PY" texture_guidance/pfs/run.py --data "$DATA" --objects "$IDS" --views 0 \
    --input_mode known_camera --coords_dir "$gen" --base_seed "$SEED" --eta "$eta" "${g[@]}" --cam_source "$CAM_SOURCE" \
    --cam_gate "$CAM_GATE" --oom_fallback --out "$root/$ad"
}

stage_export() {
  local arm=$1 runs n i
  runs=$OUT/texture/$arm/$(armdir "$arm")
  [ -d "$runs" ] || die "no texture runs for $arm"
  cd "$MAT_REPO"; export TRELLIS2_ROOT=$MAT_REPO/third_party/TRELLIS.2
  "$PY" texture_guidance/pfs/preflight.py "$runs"
  n=$({ ls "$runs"/*/*/latent.pt 2>/dev/null || true; } | wc -l | tr -d ' ')
  if [ "$RETRY" = 1 ]; then
    i=0
    for lat in $(ls "$runs"/*/*/latent.pt | sort); do
      [ -f "$(dirname "$lat")/model.glb" ] || { log "export retry (one process, allocator flag): $lat"
        PYTORCH_NO_CUDA_MEMORY_CACHING=1 "$PY" texture_guidance/scripts/export_glb.py --runs "$runs" --slice "$i:$((i + 1))" || true; }
      i=$((i + 1))
    done
  else
    for ((i = 0; i < n; i += NPP)); do
      log "export $arm runs $i..$((i + NPP - 1)) of $n"
      "$PY" texture_guidance/scripts/export_glb.py --runs "$runs" --slice "$i:$((i + NPP))" || log "export chunk $i stopped early; continuing"
    done
  fi
  local g; g=$({ ls "$runs"/*/*/model.glb 2>/dev/null || true; } | wc -l | tr -d ' ')
  log "export $arm: $g / $n GLBs"; [ "$g" = "$n" ] || log "missing GLBs: run 'export $arm --retry-failed' once, then report what remains"
}

case "$STAGE" in
  check) stage_check ;;
  prep-images)
    mkdir -p "$OUT"; SRC=()
    if [ -n "${IMAGES:-}" ]; then SRC=(--images "$IMAGES"); else SRC=(--manifest "${IMAGE_MANIFEST:?IMAGES or IMAGE_MANIFEST}"); fi
    (cd "$GEOM_REPO" && "$PY" scripts/handoff/make_image_set.py "${SRC[@]}" --render-out "$RENDER_DIR" --data-out "$DATA" ${FIT:+--fit})
    [ "$IDS" = "$DATA/ids.txt" ] || cp "$DATA/ids.txt" "$IDS" ;;
  b0) generate b0 ;;
  structure) [ -L "$OUT/geometry/b0" ] || die "run b0 first"; generate structure ;;
  inputs)
    clean "$MAT_REPO"; cd "$MAT_REPO"
    export PYTHONPATH="$MAT_REPO/texture_guidance:$MAT_REPO/src:$MAT_REPO/third_party/TRELLIS.2"
    log "VGGT-object cameras"
    "$PY" texture_guidance/scripts/camera_precompute.py --source vggt --data "$DATA" --uids_file "$IDS" \
      --reconviagen-root "$RECONVIAGEN_ROOT" --vggt-ckpt-dir "$VGGT_CKPT_DIR"
    if [ -f "$OUT/dinov3_targets/summary.json" ] && "$PY" -c "import json,sys; d=json.load(open(sys.argv[1]))['objects']; ids=open(sys.argv[2]).read().split(); sys.exit(0 if all(d.get(i,{}).get('status')=='ok' for i in ids) else 1)" "$OUT/dinov3_targets/summary.json" "$IDS"; then
      log "DINOv3 targets complete; not recomputed"
    else
      log "DINOv3 input-image targets"
      "$PY" texture_guidance/scripts/dinov3_feat_targets.py dev32 --dinov3-repo "$DINOV3_REPO" --dinov3-weights "$DINOV3_WEIGHTS" \
        --dinov3-sha256 "$DINOV3_SHA256" --dinov3-commit "$DINOV3_COMMIT" --out "$OUT/dinov3_targets" --data "$DATA" --ids "$IDS"
    fi ;;
  texture) stage_texture "${ARM:?arm}" ;;
  export) stage_export "${ARM:?arm}" ;;
  status)
    n=$(ids | wc -l | tr -d ' '); echo "objects in IDS: $n"
    for k in b0 structure; do [ -f "$OUT/geometry/$k/generation.json" ] && "$PY" -c "import json,sys; o=json.load(open(sys.argv[1]))['objects']; print(sys.argv[2], sum(v.get('status')=='generated' for v in o.values()), '/', len(o))" "$OUT/geometry/$k/generation.json" $k || echo "$k: not run"; done
    echo "vggt cameras: $(ls "$DATA"/*/vggt/input_000.npz 2>/dev/null | wc -l | tr -d ' ')"
    for a in stock structure material combined; do r=$OUT/texture/$a/$(armdir $a)
      echo "$a: latents $(ls "$r"/*/*/latent.pt 2>/dev/null | wc -l | tr -d ' '), GLBs $(ls "$r"/*/*/model.glb 2>/dev/null | wc -l | tr -d ' '), failed $(ls "$r"/*/*/failed.json 2>/dev/null | wc -l | tr -d ' ')"; done ;;
  *) die "unknown stage $STAGE (see the header of this script)" ;;
esac
