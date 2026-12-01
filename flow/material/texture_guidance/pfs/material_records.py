"""Admission of the training records (fail CLOSED; CPU-testable). The DECLARED cohort is the cohort file, the build summaries are
the evidence, and nothing is admitted on absence:

  build chunks   version 4 summaries whose stages are complete and whose `verify` stage RAN (objects it lists as missing are never admitted; a
                 cohort member among them is a shortfall, a non-cohort object is ignored); per object: status built, split,
                 tex_slat sha, dec_coords sha, ALL 8 cond-file shas + cond-pixel shas, frame and silhouette checks passed;
                 the chunk's `encode` / `views` pins (pipeline.json, normalisation, encoder / decoder weights, DINOv3 weights sha)
                 must equal the trainer's loaded pipeline.
  cohort         ordered [{uid, split}] equal to the records (no automatic subset; a shortfall is a refusal).
  decontamination REQUIRED bundle: heldout uid lists for dev32 / gso30 / omni100 / objdev (all four): cohort ∩ heldout = ∅.
Everything checked is returned as `evidence` (with file shas) and goes into the run identity.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

N_VIEWS = 8
HELDOUT_KEYS = ("dev32", "gso30", "omni100", "objdev")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_cohort(path: Path) -> list[dict]:
    """Ordered cohort: [{uid, split}] from a cohort json ({"records": [...]}) or a GPAM manifest ({"objects": [{uid, split}]})."""
    d = json.loads(Path(path).read_text())
    rows = d.get("records") or [{"uid": o["uid"], "split": o["split"]} for o in d.get("objects", []) if o.get("split") in ("train", "val")]
    uids = [r["uid"] for r in rows]
    if not rows or len(set(uids)) != len(uids):
        raise SystemExit(f"cohort {path}: empty or duplicate uids")
    return [{"uid": r["uid"], "split": r["split"]} for r in rows]


def uid_list(p: Path) -> list[str]:
    """uids from a json ({subset} / {objects} / {uids} / list), a .txt (one id per line, # comments) or a .tsv (first column, header
    allowed)."""
    p = Path(p)
    if p.suffix in (".txt", ".tsv"):
        rows = [ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
        out = [r.split("\t")[0].strip() for r in rows]
        if p.suffix == ".tsv" and out and out[0].lower() in ("uid", "id", "name", "object", "object_id"):
            out = out[1:]
        if not out:
            raise SystemExit(f"uid list {p}: empty")
        return out
    d = json.loads(p.read_text())
    if isinstance(d, dict) and "subset" in d:
        out = list(d["subset"])
    elif isinstance(d, dict) and "objects" in d:
        out = [o["uid"] for o in d["objects"]]
    elif isinstance(d, dict) and "uids" in d:
        out = list(d["uids"])
    elif isinstance(d, list):
        out = [x if isinstance(x, str) else x["uid"] for x in d]
    else:
        raise SystemExit(f"uid list {p}: unknown format")
    if not out:
        raise SystemExit(f"uid list {p}: empty")
    return [str(x) for x in out]


def exclusion_uids(paths: list[Path]) -> dict[str, set]:
    return {str(p): set(uid_list(p)) for p in paths}


def load_decontamination(bundle: Path) -> dict:
    """The explicit decontamination bundle (json): {"heldout": {dev32, gso30, omni100, objdev: path}}. Every key is required;
    every path (relative to the bundle) is read and hashed."""
    b = json.loads(Path(bundle).read_text())
    base = Path(bundle).resolve().parent
    held = b.get("heldout") or {}
    missing = [k for k in HELDOUT_KEYS if not held.get(k)]
    if missing:
        raise SystemExit(f"decontamination bundle {bundle} lacks heldout lists for {missing}")
    out = {"bundle_sha256": sha256_file(bundle), "heldout": {}, "heldout_sha256": {}, "heldout_paths": {}}
    for k in HELDOUT_KEYS:
        p = Path(held[k]) if Path(held[k]).is_absolute() else base / held[k]
        out["heldout"][k] = set(uid_list(p)); out["heldout_sha256"][k] = sha256_file(p); out["heldout_paths"][k] = str(p)
    return out


def check_decontamination(cohort: list[dict], decon: dict, extra: dict[str, set] | None = None) -> dict:
    cu = {c["uid"] for c in cohort}
    for k, ex in {**decon["heldout"], **(extra or {})}.items():
        hit = sorted(cu & ex)
        if hit:
            raise SystemExit(f"decontamination failed: {len(hit)} cohort uids appear in heldout '{k}': {hit[:5]}")
    return {"heldout_sizes": {k: len(v) for k, v in decon["heldout"].items()}, "extra_exclusions": sorted((extra or {}).keys())}


PIPELINE_PIN_KEYS = {"encode": ("pipeline_json_sha256", "tex_slat_normalization_sha256", "tex_enc_next_dc_f16c32_fp16", "shape_enc_next_dc_f16c32_fp16"),
                     "views": ("pipeline_json_sha256", "tex_slat_normalization_sha256", "tex_dec_next_dc_f16c32_fp16", "shape_dec_next_dc_f16c32_fp16", "dino_state_sha256")}


def check_pipeline_pins(chunk_summary: dict, trainer_pins: dict | None, where: str) -> None:
    """The build stages and the trainer must have used ONE pipeline identity: pipeline.json, normalisation, encoder / decoder
    weights and DINOv3 weights. Absent pins are a refusal."""
    for st, keys in PIPELINE_PIN_KEYS.items():
        pins = (chunk_summary["stages"][st].get("pins") or {})
        for k in keys:
            if not pins.get(k):
                raise SystemExit(f"{where}: stage {st} lacks pin {k}")
            if trainer_pins is not None and trainer_pins.get(k) and trainer_pins[k] != pins[k]:
                raise SystemExit(f"{where}: stage {st} pin {k} = {str(pins[k])[:12]} differs from the trainer's {str(trainer_pins[k])[:12]}")
    if chunk_summary["stages"]["encode"]["pins"]["pipeline_json_sha256"] != chunk_summary["stages"]["views"]["pins"]["pipeline_json_sha256"]:
        raise SystemExit(f"{where}: encode and views stages used different pipeline.json")


def _build_index(build_roots: list[Path], trainer_pins: dict | None, repairs: set | None = None) -> tuple[dict, dict, list, dict]:
    """repairs: uids of a declared build repair (configs/rgb_head/build_repair_*.json). Such a uid may occur in more than one chunk only
    if exactly one occurrence is built (and not missing in its verify) and every other occurrence failed; the built one is admitted and
    the supersession recorded. Any other duplicate is refused."""
    built, failed, dup, chunks = {}, {}, [], []
    occ = {}
    for br in build_roots:
        for s in sorted(Path(br).glob("chunk*/summary.json")):
            d = json.loads(s.read_text())
            if d.get("version") != 4:
                raise SystemExit(f"{s}: build summary version {d.get('version')} != 4")
            ver = (d.get("stages") or {}).get("verify")
            if not ver or "missing" not in ver:
                raise SystemExit(f"{s}: verify stage absent: admission refused")
            if bool(ver.get("complete")) == bool(ver["missing"]):
                raise SystemExit(f"{s}: verify stage inconsistent (complete={ver.get('complete')}, missing={len(ver['missing'])}): admission refused")
            vmissing = set(ver["missing"])      # objects that failed a stage or the verification: never admitted (a cohort member among them is a shortfall)
            for st in ("bake", "voxelize", "encode", "views"):
                if not ((d.get("stages") or {}).get(st) or {}).get("complete"):
                    raise SystemExit(f"{s}: stage {st} not complete")
            check_pipeline_pins(d, trainer_pins, str(s))
            chunks.append({"summary": str(s), "sha256": sha256_file(s), "pins": {k: d["stages"][k].get("pins") for k in ("bake", "encode", "views")},
                           "inputs": d.get("inputs")})
            for uid, o in d.get("objects", {}).items():
                ok = o.get("status") == "built" and uid not in vmissing
                occ.setdefault(uid, []).append((ok, {**o, "summary": str(s)}))
    superseded = {}
    for uid, lst in occ.items():
        good = [r for ok, r in lst if ok]
        if len(lst) > 1:
            if not (repairs and uid in repairs and len(good) == 1):
                dup.append(uid)
                continue
            superseded[uid] = {"admitted": good[0]["summary"], "superseded_failed": [r["summary"] for ok, r in lst if not ok]}
        if good:
            built[uid] = good[0]
        else:
            failed[uid] = lst[-1][1]
    if dup:
        raise SystemExit(f"objects built more than once across chunks: {sorted(set(dup))[:5]}")
    if repairs and set(repairs) - set(superseded):
        raise SystemExit(f"declared build repair not realised (no single built repair entry superseding a failed one): {sorted(set(repairs) - set(superseded))[:5]}")
    return built, failed, chunks, superseded


def records_from_builds(build_roots: list[Path], cohort: list[dict], decon: dict, *, trainer_pins: dict | None = None,
                        exclusions: dict[str, set] | None = None, repairs: set | None = None) -> tuple[list[dict], dict]:
    """Ordered records in COHORT order; SystemExit with the full shortfall on any admission failure. `trainer_pins`: the pipeline
    identity the trainer loaded (pipeline_json / normalisation / encoder / decoder / DINOv3 shas) that every build chunk must match."""
    built, failed, chunks, superseded = _build_index(build_roots, trainer_pins, repairs)
    if not chunks:
        raise SystemExit("no verified build chunk found under the build roots")
    shortfall = [c["uid"] for c in cohort if c["uid"] not in built]
    if shortfall:
        raise SystemExit(f"cohort shortfall: {len(shortfall)} of {len(cohort)} declared objects not built "
                         f"(failed: {[u for u in shortfall if u in failed][:5]}, absent: {[u for u in shortfall if u not in failed][:5]}); no automatic subset")
    decon_ev = check_decontamination(cohort, decon, exclusions)
    recs = []
    for c in cohort:
        b, u = built[c["uid"]], c["uid"]
        if b.get("split") != c["split"]:
            raise SystemExit(f"{u}: build split {b.get('split')} != cohort split {c['split']}")
        if set(b.get("cond_sha256") or {}) != {str(v) for v in range(N_VIEWS)} or set(b.get("cond_pixel_sha256") or {}) != {str(v) for v in range(N_VIEWS)}:
            raise SystemExit(f"{u}: cond shas not recorded for all {N_VIEWS} views")
        if not b.get("dec_coords_sha256"):
            raise SystemExit(f"{u}: decoded support sha missing")
        fc = b.get("frame_check") or {}
        if not (fc.get("pbr_vs_render", {}).get("pass") and fc.get("pbr_vs_mesh_dump", {}).get("pass")):
            raise SystemExit(f"{u}: frame checks not passed")
        sil = b.get("silhouette") or {}
        if len(sil) != N_VIEWS or not all(x.get("pass") for x in sil.values()):
            raise SystemExit(f"{u}: silhouette checks not passed for all views")
        for p, want, what in ((b["tex_slat"], b["sha256"], "tex_slat"),
                              *((os.path.join(b["cond_dir"], f"cond_{v}.npy"), b["cond_sha256"][str(v)], f"cond_{v}") for v in range(N_VIEWS))):
            if not os.path.isfile(p):
                raise SystemExit(f"{u}: {what} file missing {p}")
            if sha256_file(p) != want:
                raise SystemExit(f"{u}: {what} {p} differs from the recorded sha256")
        recs.append({"uid": u, "split": c["split"], "tex_latent": b["tex_slat"], "tex_latent_sha256": b["sha256"],
                     "cond_dir": b["cond_dir"], "cond_sha256": dict(b["cond_sha256"]), "cond_pixel_sha256": dict(b["cond_pixel_sha256"]),
                     "dec_coords_sha256": b["dec_coords_sha256"], "glb_sha256": b.get("glb_sha256"), "render_json_sha256": b.get("render_json_sha256"),
                     "normalized_mesh_sha256": b.get("normalized_mesh_sha256"), "views_sha256": b.get("views_sha256"), "build_summary": b["summary"]})
    evidence = {"n_records": len(recs), "n_failed_in_builds": len(failed), "build_repair_superseded": superseded, "failed_uids_not_in_cohort": sorted(set(failed) - {c['uid'] for c in cohort})[:20],
                "build_chunks": chunks,
                "decontamination": {**decon_ev, "bundle_sha256": decon["bundle_sha256"], "heldout_sha256": decon["heldout_sha256"]}}
    return recs, evidence


def coords_sha256(coords) -> str:
    """sha256 of int32 (N, 3) coords in their stored ORDER (the decoded support is bound by set AND order)."""
    import numpy as np
    arr = coords.detach().cpu().numpy() if hasattr(coords, "detach") else np.asarray(coords)
    return hashlib.sha256(np.ascontiguousarray(arr.astype(np.int32)).tobytes()).hexdigest()


def check_decoded_support(coords, want_sha: str, uid: str) -> None:
    got = coords_sha256(coords)
    if got != want_sha:
        raise RuntimeError(f"{uid}: decoded support (coords set / order) differs from the build's recorded dec_coords: {got[:12]} != {want_sha[:12]}")
