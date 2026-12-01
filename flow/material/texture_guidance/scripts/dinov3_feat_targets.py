#!/usr/bin/env python3
"""DINOv3 targets of the material feature readout (pfs/feature_head.py, teacher "dinov3"; docs/DINOV3_TARGET_ROUND1.md, Round 2 decisions).

Teacher: the official DINOv3 repository (dinov3.hub.backbones.dinov3_vitl16) with the LVD-1689M ViT-L/16 checkpoint, both pinned (repo
commit, file sha256), as the diffusion work's spatial DINOv3 target (RQ2 scripts/pgr_inference_dinov3.py): ImageNet mean / std,
get_intermediate_layers(n=1, reshape=True, norm=True) = final block, the model's LEARNED final norm, patch tokens only (CLS and the 4
storage tokens excluded) -> [1024, 32, 32] for a 512 input. float32 forward, stored float16.

Image (differences from RQ2, by decision): the crop the generator itself is conditioned on, i.e. Trellis2ImageTo3DPipeline.preprocess_image
(alpha branch; the method is called on a stub, no model): PIL crop of the alpha bounding square -> PIL rounds the float box to integers
(round half to even) -> RGB premultiplied by alpha (black background) -> uint8. Then a bilinear resize of that crop to 512 (no 256-px
intermediate, no full-frame resize). RQ2 resized the whole front image (no crop) through 256 px; the crop is needed here so that the
teacher grid has a known pixel frame. TRAIN views: the crop's pixel hash must equal the build's cond_pixel_sha256 (image identity).
Spatial frame: the teacher grid lives on the ROUNDED crop box; the student cells (SurfaceSampler, 64 x 64) live on the FLOAT box
pfs.offline_rembg.crop_box. Both boxes are stored per view; pfs.feature_head.load_target resamples teacher -> student cells explicitly.

  train  the 8 views of every declared cohort object from EXACTLY the build's render (PNG sha256 vs the build record), chunked
         -> data/<uid>/feat.npz: feat float16 [8, 1024, 32, 32], box_teacher / box_student float64 [8, 4], src_size [8, 2] (crop px)
  dev32  the input image of every DEV32 object (transforms_input frames[0]) -> dev32/<oid>/input_000.npz (feat [1024, 32, 32], boxes [4])
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "texture_guidance"))

RES, GRID, DIM = 512, 32, 1024
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def recipe(weights_sha256: str, repo_commit: str) -> dict:
    """The frozen target recipe; its hash (recipe_sha256) is the target identity checked by the trainer and by run.py."""
    return {"teacher": "dinov3", "model": "dinov3.hub.backbones.dinov3_vitl16 (ViT-L/16, LVD-1689M)", "weights_sha256": weights_sha256,
            "repo_commit": repo_commit, "tokens": "get_intermediate_layers(n=1, reshape=True, norm=True): final block, learned final norm, "
            "patch tokens only", "image": "TRELLIS.2 75fbf01 preprocess_image alpha branch (PIL-rounded crop, premultiplied, uint8)",
            "resize": f"PIL bilinear {RES}x{RES}", "normalise": {"mean": MEAN, "std": STD}, "grid": GRID, "dim": DIM, "forward": "float32",
            "store": "float16 npz feat + box_teacher (rounded) + box_student (float, pfs.offline_rembg.crop_box) + src_size",
            "student_mapping": "pfs.feature_head.teacher_to_student (bilinear between patch centres, border clamp)"}


def recipe_sha256(r: dict) -> str:
    return hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def preprocess_alpha(raw: Image.Image) -> Image.Image:
    """Transcription of Trellis2ImageTo3DPipeline.preprocess_image, alpha branch (TRELLIS.2 @ 75fbf01,
    trellis2/pipelines/trellis2_image_to_3d.py:127-163), without importing the pipeline module (its import needs a GPU through flex_gemm).
    Byte identity with the generator's conditioning pixels is checked against the builds' cond_pixel_sha256 (TRAIN) / generation."""
    max_size = max(raw.size)
    scale = min(1, 1024 / max_size)
    if scale < 1:
        raw = raw.resize((int(raw.width * scale), int(raw.height * scale)), Image.Resampling.LANCZOS)
    output = raw
    output_np = np.array(output)
    alpha = output_np[:, :, 3]
    bbox = np.argwhere(alpha > 0.8 * 255)
    bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
    center = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    size = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    size = int(size * 1)
    bbox = center[0] - size // 2, center[1] - size // 2, center[0] + size // 2, center[1] + size // 2
    output = output.crop(bbox)  # type: ignore
    output = np.array(output).astype(np.float32) / 255
    output = output[:, :, :3] * output[:, :, 3:4]
    return Image.fromarray((output * 255).astype(np.uint8))


def preprocess(raw: Image.Image):
    """-> (crop PIL RGB uint8 premultiplied = the generator's conditioning pixels, box_teacher (PIL-rounded ints), box_student (float),
    pixel sha256 as build_material_data records it)."""
    from pfs.offline_rembg import crop_box
    if raw.mode != "RGBA" or np.asarray(raw)[:, :, 3].min() == 255:
        raise ValueError("input needs a real alpha (the rembg branch is never used)")
    if max(raw.size) > 1024:
        raise ValueError(f"input {raw.size} would be resized by preprocess_image; boxes would not be in input pixels")
    img = preprocess_alpha(raw)
    bs = [float(v) for v in crop_box(raw)]
    bt = [float(int(round(v))) for v in bs]                     # PIL Image._crop: map(int, map(round, box))
    if img.size != (int(bt[2] - bt[0]), int(bt[3] - bt[1])):
        raise RuntimeError(f"crop size {img.size} != rounded box {bt}")
    pix = hashlib.sha256(np.ascontiguousarray(np.asarray(img).astype(np.uint8)).tobytes()).hexdigest()
    return img, bt, bs, pix


def load_teacher(repo: Path, weights: Path, weights_sha256: str, repo_commit: str, device="cuda"):
    import subprocess
    import torch
    if sha256_file(weights) != weights_sha256:
        raise SystemExit("DINOv3 checkpoint sha256 differs from the pin")
    got = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if got != repo_commit:
        raise SystemExit(f"dinov3 repo at {got}, pinned {repo_commit}")
    sys.path.insert(0, str(repo))
    from dinov3.hub.backbones import dinov3_vitl16
    m = dinov3_vitl16(pretrained=True, weights=str(weights))
    assert m.embed_dim == DIM and m.patch_size == 16 and m.n_storage_tokens == 4, (m.embed_dim, m.patch_size, m.n_storage_tokens)
    return m.to(device).eval().requires_grad_(False)


def to_input(img: Image.Image, device="cuda"):
    import torch
    x = torch.from_numpy(np.asarray(img.convert("RGB").resize((RES, RES), Image.BILINEAR), dtype=np.float32) / 255.0)
    x = x.permute(2, 0, 1)[None].to(device)
    return (x - torch.tensor(MEAN, device=device).view(1, 3, 1, 1)) / torch.tensor(STD, device=device).view(1, 3, 1, 1)


def features(model, imgs, device="cuda"):
    """list of preprocessed crops -> float32 [N, 1024, 32, 32] (learned final norm, patch tokens)."""
    import torch
    with torch.no_grad():
        f = model.get_intermediate_layers(torch.cat([to_input(i, device) for i in imgs]), n=1, reshape=True, return_class_token=False,
                                          norm=True)[0].float()
    assert f.shape[1:] == (DIM, GRID, GRID) and torch.isfinite(f).all(), f.shape
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("train", "dev32"))
    ap.add_argument("--dinov3-repo", type=Path, required=True)
    ap.add_argument("--dinov3-weights", type=Path, required=True)
    ap.add_argument("--dinov3-sha256", required=True)
    ap.add_argument("--dinov3-commit", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cohort", type=Path)
    ap.add_argument("--build-root", type=Path, action="append", default=[])
    ap.add_argument("--build-repair", type=Path)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--n-chunks", type=int, default=1)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--ids", type=Path)
    ap.add_argument("--workers", type=int, default=6, help="CPU threads for PNG hashing / decoding / preprocessing (train mode)")
    a = ap.parse_args()
    model = load_teacher(a.dinov3_repo, a.dinov3_weights, a.dinov3_sha256, a.dinov3_commit)
    a.out.mkdir(parents=True, exist_ok=True)
    rc = recipe(a.dinov3_sha256, a.dinov3_commit)
    rec = {"mode": a.mode, "teacher": "dinov3", "teacher_id": [a.dinov3_sha256, a.dinov3_commit], "recipe": rc, "recipe_sha256": recipe_sha256(rc),
           "code_commit": __import__("subprocess").run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "objects": {}}
    t0 = time.time()
    if a.mode == "train":
        from pfs.material_records import _build_index
        cohort = [r["uid"] for r in json.loads(a.cohort.read_text())["records"]]
        rep = set(json.loads(a.build_repair.read_text())["uids"]) if a.build_repair else None
        built, _, _, _ = _build_index(a.build_root, None, rep)
        size = -(-len(cohort) // a.n_chunks)
        mine = cohort[(a.chunk - 1) * size: a.chunk * size]
        rec.update({"cohort_sha256": sha256_file(a.cohort), "chunk": a.chunk, "n_chunks": a.n_chunks})
        def prepare(uid):
            """CPU part of one object (PNG sha, preprocess, pixel-hash check); exceptions are returned, not raised."""
            try:
                b = built[uid]
                rd = Path(b["render_dir"])
                views = json.loads((rd / "render.json").read_text())["views"]
                imgs, bts, bss, srcs = [], [], [], []
                for v, view in enumerate(views):
                    png = rd / view["file"]
                    if sha256_file(png) != b["views_sha256"][str(v)]:
                        raise RuntimeError(f"view {v}: PNG differs from the build record")
                    img, bt, bs, pix = preprocess(Image.open(png))
                    if pix != b["cond_pixel_sha256"][str(v)]:
                        raise RuntimeError(f"view {v}: preprocessed crop differs from the build's conditioning pixels")
                    imgs.append(img); bts.append(bt); bss.append(bs); srcs.append(list(img.size))
                return b, rd, imgs, bts, bss, srcs, [b["views_sha256"][str(v)] for v in range(len(views))], \
                    [b["cond_pixel_sha256"][str(v)] for v in range(len(views))]
            except Exception as e:  # noqa: BLE001
                return e
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(a.workers) as ex:
            for w0 in range(0, len(mine), 2 * a.workers):                       # bounded look-ahead (memory)
                win = mine[w0: w0 + 2 * a.workers]
                for uid, prep in zip(win, ex.map(prepare, win)):
                    try:
                        if isinstance(prep, Exception):
                            raise prep
                        b, rd, imgs, bts, bss, srcs, vsha, psha = prep
                        f = features(model, imgs).cpu().numpy().astype(np.float16)
                        d = a.out / "data" / uid
                        d.mkdir(parents=True, exist_ok=True)
                        np.savez(d / "feat.npz", feat=f, box_teacher=np.array(bts), box_student=np.array(bss), src_size=np.array(srcs))
                        rec["objects"][uid] = {"status": "ok", "path": str(d / "feat.npz"), "sha256": sha256_file(d / "feat.npz"),
                                               "render_dir": str(rd), "split": b.get("split"),
                                               "max_abs_box_diff": float(np.abs(np.array(bts) - np.array(bss)).max()), "src_size_min": int(np.min(srcs)),
                                               "views_sha256": vsha, "cond_pixel_sha256": psha}
                    except Exception as e:  # noqa: BLE001
                        rec["objects"][uid] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
    else:
        ids = [x.strip() for x in a.ids.read_text().split() if x.strip()]
        for oid in ids:
            try:
                fr = json.loads((a.data / oid / "transforms_input.json").read_text())["frames"][0]
                png = a.data / oid / fr["file_path"]
                img, bt, bs, pix = preprocess(Image.open(png))
                f = features(model, [img])[0].cpu().numpy().astype(np.float16)
                d = a.out / "dev32" / oid
                d.mkdir(parents=True, exist_ok=True)
                np.savez(d / "input_000.npz", feat=f, box_teacher=np.array(bt), box_student=np.array(bs), src_size=np.array(img.size))
                rec["objects"][oid] = {"status": "ok", "path": str(d / "input_000.npz"), "sha256": sha256_file(d / "input_000.npz"),
                                       "input_png": str(png), "input_sha256": sha256_file(png), "pixel_sha256": pix, "box_teacher": bt,
                                       "box_student": bs, "src_size": list(img.size)}
            except Exception as e:  # noqa: BLE001
                rec["objects"][oid] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
    bad = [u for u, o in rec["objects"].items() if o["status"] != "ok"]
    rec["summary"] = {"requested": len(rec["objects"]), "ok": len(rec["objects"]) - len(bad), "failed": bad, "seconds": time.time() - t0}
    name = "summary.json" if a.mode == "dev32" else f"summary_chunk{a.chunk}of{a.n_chunks}.json"
    (a.out / name).write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec["summary"]), flush=True)
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
