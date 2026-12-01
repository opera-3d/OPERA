#!/usr/bin/env python3
"""Download the OPERA alignment checkpoints listed in a manifest and verify size and sha256 (standard library only).

    python tools/fetch_checkpoints.py flow/material/handoff/combined/checkpoints.json /path/to/opera_checkpoints
    python tools/fetch_checkpoints.py diffusion/checkpoints.json /path/to/opera_checkpoints

Files come from the public GitHub release named in the manifest; no account is needed. Files already present with the right
sha256 are kept. Exit 0 only if every file is present and verified.
"""
import hashlib
import json
import os
import sys
import urllib.request


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    man, dest = json.load(open(sys.argv[1])), sys.argv[2]
    os.makedirs(dest, exist_ok=True)
    ok = True
    for c in man["checkpoints"]:
        p = os.path.join(dest, c["file"])
        if not (os.path.isfile(p) and sha256(p) == c["sha256"]):
            print("downloading", c["url"], flush=True)
            urllib.request.urlretrieve(c["url"], p + ".part")
            os.replace(p + ".part", p)
        good = os.path.getsize(p) == c["bytes"] and sha256(p) == c["sha256"]
        print(("ok   " if good else "FAIL ") + f"{c['file']} {os.path.getsize(p)} B sha256 {sha256(p)}")
        ok &= good
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
