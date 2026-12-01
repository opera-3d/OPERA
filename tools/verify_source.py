#!/usr/bin/env python3
"""Check every exported code file against SOURCE_MANIFEST.sha256 (read-only; standard library only).

    python tools/verify_source.py [repo root]

The manifest lists, per file: the sha256 of the file in this repository, the private research tag (or commit) and path it was
exported from, and whether it is byte-identical to that source ("identical") or was edited for the release ("modified";
docs/MODIFICATIONS.md lists every edit). Exit 0 only if every listed file exists with the listed hash and no unlisted file is
present in the exported code trees (flow/geometry, flow/material, diffusion).
"""
import hashlib
import os
import sys

root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
want = {}
for line in open(os.path.join(root, "SOURCE_MANIFEST.sha256")):
    if line.strip() and not line.startswith("#"):
        sha, path = line.split()[:2]
        want[path] = sha
trees = sorted({"/".join(p.split("/")[:2]) if p.startswith("flow/") else p.split("/")[0] for p in want})
have = set()
for tree in trees:
    for d, dirs, files in os.walk(os.path.join(root, tree)):          # the symlinked third_party is not followed
        dirs[:] = [x for x in dirs if x not in ("__pycache__", ".pytest_cache")]
        have.update(os.path.relpath(os.path.join(d, f), root) for f in files
                    if not f.endswith(".pyc") and f != ".DS_Store" and not os.path.islink(os.path.join(d, f)))
bad = [p for p, s in want.items() if not os.path.isfile(os.path.join(root, p))
       or hashlib.sha256(open(os.path.join(root, p), "rb").read()).hexdigest() != s]
extra = sorted(have - set(want))
for p in bad:
    print("FAIL changed or missing:", p)
for p in extra:
    print("FAIL not in the manifest:", p)
print(f"source manifest: {len(want) - len(bad)} / {len(want)} files match, {len(extra)} unlisted (trees: {', '.join(trees)})")
sys.exit(1 if bad or extra else 0)
