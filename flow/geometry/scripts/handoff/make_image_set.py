"""Image-only target set (no mesh, no GT) -> the two input layouts of the combined pipeline (handoff/combined/README.md).

    python scripts/handoff/make_image_set.py --images DIR | --manifest TSV  --render-out RENDER_DIR --data-out DATA_DIR [--fit]

One conditioning image per object: an RGBA PNG or WebP with a real alpha (background removed beforehand; rembg is never run
here or in the pipeline). Without --fit every image must already be 1024 x 1024 (the known-camera protocol resolution); --fit pads
it to a square with transparent pixels (centred) and resizes it to 1024 with LANCZOS. A 1024 x 1024 PNG is byte-copied; anything
else is re-encoded as PNG. Every change is recorded per object in summary.json ("preprocessing").
  --images DIR    every *.png / *.webp directly in DIR is one object; object id = file stem
  --manifest TSV  header object_id<TAB>image_path (relative paths resolve against the TSV's directory)
Writes
  RENDER_DIR/summary.json, RENDER_DIR/inputs/<id>/input.png       read by opera_flow.generate / gpam.generate_gpam (dataset "custom")
  DATA_DIR/<id>/{input/000.png, transforms_input.json, done}      read by the material inputs and texture_guidance/pfs/run.py
There is no GT: the frame-chain gate (raw_to_normalized) is recorded as not applicable, and nothing written here can be scored.
The declared camera (fov 45, yaw 0, pitch 0) is the protocol constant that the structure stage's pose fit assumes; for photos it
is an assumption, not a measurement.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from opera_flow import known_camera as kc  # noqa: E402

NOT_APPLICABLE = "image-only custom set: no source mesh, so no frame chain to verify; generation reads only inputs/<id>/input.png"


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def list_images(a) -> dict[str, Path]:
    if a.images:
        files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".png", ".webp"))
        if len({p.stem for p in files}) != len(files):
            raise SystemExit(f"{a.images}: two images share a stem")
        items = {p.stem: p for p in files}
    else:
        rows = list(csv.DictReader(open(a.manifest, newline=""), delimiter="\t"))
        if not rows or not {"object_id", "image_path"} <= set(rows[0]):
            raise SystemExit(f"{a.manifest}: needs a header with object_id and image_path (tab-separated)")
        if len({r["object_id"] for r in rows}) != len(rows):
            raise SystemExit(f"{a.manifest}: duplicate object ids")
        items = {r["object_id"]: (Path(a.manifest).parent / r["image_path"]).resolve() for r in rows}
    bad = [i for i in items if not re.fullmatch(r"[A-Za-z0-9._-]+", i)]
    if not items or bad:
        raise SystemExit(f"no images, or ids outside [A-Za-z0-9._-]+: {bad[:5]}")
    return items


def conform(src: Path, fit: bool) -> tuple[Image.Image | None, str | None, dict]:
    im = Image.open(src)
    if im.mode != "RGBA":
        return None, f"mode {im.mode}, needs RGBA with a real alpha", {}
    alpha = np.asarray(im)[:, :, 3]
    if alpha.min() == 255 or alpha.max() == 0:
        return None, "alpha is fully opaque or fully transparent (remove the background first)", {}
    res = kc.RESOLUTION
    if im.size == (res, res):
        return im, None, {"fit": None if im.format == "PNG" else f"re-encoded {im.format} as PNG (pixels unchanged)"}
    if not fit:
        return None, f"size {im.size}, needs {res}x{res} (or pass --fit)", {}
    w, h = im.size
    side = max(w, h)
    sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sq.paste(im, ((side - w) // 2, (side - h) // 2))
    pad = "" if w == h else f"padded {w}x{h} to {side}x{side} (centred, transparent), "
    return sq.resize((res, res), Image.LANCZOS), None, {"fit": f"{pad}LANCZOS {side} -> {res}, saved as PNG"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--images", type=Path)
    g.add_argument("--manifest", type=Path)
    p.add_argument("--render-out", type=Path, required=True)
    p.add_argument("--data-out", type=Path, required=True)
    p.add_argument("--fit", action="store_true", help="pad to square and resize to 1024 instead of refusing other sizes")
    a = p.parse_args(argv)
    for d in (a.render_out, a.data_out):
        if d.exists() and any(d.iterdir()):
            p.error(f"{d} exists and is not empty (one fresh directory per set; nothing is overwritten)")
    items = list_images(a)
    summary = {"protocol": kc.DATASET_PROTOCOL_IDS["custom"], "dataset": "custom", "split": None,
               "cohort_ids": sorted(items), "requested_ids": sorted(items), "source": "handoff make_image_set.py (image only, no GT)",
               "camera": {"declared": "known-camera protocol constants (fov 45, yaw 0, pitch 0, 1024 px); not measured for these images",
                          "K": kc.intrinsics().tolist()},
               "objects": {}}
    for oid, src in sorted(items.items()):
        im, err, rec = conform(src, a.fit)
        if err:
            summary["objects"][oid] = {"status": "failed", "error": err, "source": str(src)}
            print(f"[skip] {oid}: {err}")
            continue
        idir = a.render_out / "inputs" / oid
        idir.mkdir(parents=True)
        if rec["fit"] is None:
            shutil.copyfile(src, idir / "input.png")
        else:
            im.save(idir / "input.png")
        h = sha256(idir / "input.png")
        ddir = a.data_out / oid
        (ddir / "input").mkdir(parents=True)
        shutil.copyfile(idir / "input.png", ddir / "input" / "000.png")          # byte copy: pfs/run.py checks the sha
        json.dump({"frames": [{"file_path": "input/000.png", "resolution": kc.RESOLUTION, "fov_deg": kc.FOV_DEG,
                               "yaw_deg": kc.YAW_DEG, "pitch_deg": kc.PITCH_DEG,
                               "camera": "declared protocol camera, not measured (no GT)"}]},
                  open(ddir / "transforms_input.json", "w"), indent=2)
        (ddir / "done").touch()
        summary["objects"][oid] = {"status": "rendered", "source": str(src), "source_sha256": sha256(src), "input_sha256": h,
                                   "preprocessing": rec["fit"] or "none (byte copy)", "validation_passed": False,
                                   "validation": {"passed": False, "problems": ["no GT: render validation not applicable"],
                                                  "raw_to_normalized": {"passed": True, "not_applicable": NOT_APPLICABLE}}}
    ok = [o for o, r in summary["objects"].items() if r["status"] == "rendered"]
    summary["set_gate"] = {"passed": len(ok) == len(items), "complete_cohort": len(ok) == len(items), "n_ok": len(ok),
                           "no_gt": "image-only set: generation only; there is nothing to score against"}
    a.render_out.mkdir(parents=True, exist_ok=True)
    (a.render_out / "summary.json").write_text(json.dumps(summary, indent=1))
    (a.data_out / "ids.txt").write_text("".join(f"{o}\n" for o in ok))
    print(f"{len(ok)} / {len(items)} objects -> {a.render_out}, {a.data_out} (ids: {a.data_out / 'ids.txt'})")
    return 0 if len(ok) == len(items) else 3


if __name__ == "__main__":
    sys.exit(main())
