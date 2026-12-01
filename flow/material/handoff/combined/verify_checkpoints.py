"""Verify the project checkpoints against handoff/combined/checkpoints.json (read-only).

    python handoff/combined/verify_checkpoints.py --dir CKPT_DIR [--manifest checkpoints.json] [--deep]

Always: every file exists, byte size and full sha256 equal the manifest. --deep (needs torch / numpy) also loads each file on
the CPU and checks the recipe-relevant fields the inference code relies on (layers, teacher, out_ch, versions, the PCA link
between the structure head and the PCA file). Exit 0 only if everything matches. Nothing is written.
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def deep(man, d):
    import numpy as np
    import torch

    c = {x["id"]: os.path.join(d, x["file"]) for x in man["checkpoints"]}
    load = lambda k: torch.load(c[k], map_location="cpu", weights_only=False)  # noqa: E731  (project files, sha verified first)
    s, f, r = load("structure_head"), load("dinov3_feature_head"), load("rgb4v_head")
    pca = np.load(c["vggt_obj_pca"])
    checks = [
        ("structure_head mode hidden, layers 16/22/28, out_ch 256, teacher vggt_obj",
         s["mode"] == "hidden" and list(s["layers"]) == [16, 22, 28] and s["out_ch"] == 256 and s["teacher"] == "vggt_obj"),
        ("structure_head teacher_pca_sha256 == sha256 of the PCA file", s["teacher_pca_sha256"] == sha256(c["vggt_obj_pca"])),
        ("vggt_obj_pca mean (8192,), W (8192, 256)", pca["mean"].shape == (8192,) and pca["W"].shape == (8192, 256)),
        ("dinov3_feature_head version 1, teacher dinov3, out_ch 1024, layers 12/20/27",
         f["version"] == 1 and f["teacher"] == "dinov3" and f["out_ch"] == 1024 and list(f["layers"]) == [12, 20, 27]),
        ("dinov3_feature_head target recipe 8e0d72e2..., teacher weights 8aa4cbdd..., dinov3 commit 6876159a...",
         f["target_recipe_sha256"].startswith("8e0d72e2") and f["teacher_id"][0].startswith("8aa4cbdd")
         and f["teacher_id"][1].startswith("6876159a")),
        ("rgb4v_head version 5, target input_rgb_cell_l1, d_shared 64, rgb views [0, 2, 4, 6], no qhead keys",
         r["version"] == 5 and r["target"] == "input_rgb_cell_l1" and r["d_shared"] == 64 and list(r["rgb_views"]) == [0, 2, 4, 6]
         and not any(k.startswith("qhead") for k in r["state_dict"])),
        ("both material heads pinned to TRELLIS.2-4B af44b45 (same pipeline.json sha)",
         f["pins"]["pipeline_json_sha256"] == r["pins"]["pipeline_json_sha256"] == man["compatibility"]["trellis2_pipeline_json_sha256"]),
    ]
    ok = True
    for name, good in checks:
        print(("ok  " if good else "FAIL") + " " + name)
        ok &= bool(good)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--manifest", default=os.path.join(HERE, "checkpoints.json"))
    ap.add_argument("--deep", action="store_true")
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    ok = True
    for c in man["checkpoints"]:
        p = os.path.join(a.dir, c["file"])
        if not os.path.isfile(p):
            print(f"FAIL {c['id']}: missing {p}")
            ok = False
            continue
        size, h = os.path.getsize(p), sha256(p)
        good = size == c["bytes"] and h == c["sha256"]
        print(("ok  " if good else "FAIL") + f" {c['id']}: {c['file']} {size} B sha256 {h}"
              + ("" if good else f" (manifest {c['bytes']} B {c['sha256']})"))
        ok &= good
    if ok and a.deep:
        ok = deep(man, a.dir)
    print("all checkpoints verified" if ok else "VERIFICATION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
