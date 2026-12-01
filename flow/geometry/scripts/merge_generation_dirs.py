#!/usr/bin/env python3
"""Merge the generation dirs of ONE arm (an original run plus bounded retries of its failed objects, or the chunks of a
process-isolated run) into ONE read-only generation dir that the downstream stages take as a single --gen-dir /
--baseline-dir / --coords_dir.

Sources are never modified: the merged dir holds symlinks to the chosen source's per-object files (<oid>__*) plus a merged
generation.json. Rules (refused otherwise, nothing written):
  * every source generation.json has a final `summary` (no running / fatal run) and identical run identity: every header
    key except the run-specific ones (run_exp_id, opera_flow_commit, objects, summary) must be equal (arm, seed, setting,
    run tag, pipeline, render set sha, inventory, guidance, readout, baseline, ...);
  * differing opera_flow_commit values are accepted only with --repo, where `git diff --quiet A B -- src/` must hold for
    every pair (only job-script / tooling changes between the runs);
  * every source object is in --cohort; an object generated in two sources must have the same mesh_sha256 (the first
    source wins); an object generated nowhere keeps a failed row listing every attempt (never dropped, never replaced).
Each row records source_generation_dir and attempts; path fields that pointed into the source dir point to the merged
symlinks (same bytes). Exit 0 when every cohort object is generated, else 3 (the merged file is still written).

    python scripts/merge_generation_dirs.py --gen-dir ORIGINAL --gen-dir RETRY1 [...] --cohort UIDS.txt --out MERGED [--repo R]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys

RUN_SPECIFIC = {"run_exp_id", "opera_flow_commit", "objects", "summary"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-dir", dest="gen_dir", action="append", required=True, help="in priority order (original first)")
    ap.add_argument("--cohort", required=True, help="uid file (one per line): the requested objects of this arm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", help="git repo holding every source opera_flow_commit (needed when they differ)")
    a = ap.parse_args(argv)
    if os.path.exists(a.out) and os.listdir(a.out):
        raise SystemExit(f"{a.out} exists and is not empty (merged dirs are write-once)")
    cohort = [l.strip() for l in open(a.cohort) if l.strip() and not l.startswith("#")]
    if len(set(cohort)) != len(cohort):
        raise SystemExit("duplicate ids in --cohort")
    srcs = []
    for d in a.gen_dir:
        d = os.path.abspath(d)
        gp = os.path.join(d, "generation.json")
        rec = json.load(open(gp))
        if "summary" not in rec or rec.get("fatal"):
            raise SystemExit(f"{d}: no final summary or fatal ({rec.get('fatal')})")
        srcs.append((d, rec, sha(gp)))
    head0 = {k: v for k, v in srcs[0][1].items() if k not in RUN_SPECIFIC}
    for d, rec, _ in srcs[1:]:
        head = {k: v for k, v in rec.items() if k not in RUN_SPECIFIC}
        if head != head0:
            diff = sorted(k for k in set(head) | set(head0) if head.get(k) != head0.get(k))
            raise SystemExit(f"{d}: run identity differs from {srcs[0][0]} in {diff}")
    commits = sorted({rec.get("opera_flow_commit") for _, rec, _ in srcs})
    code_check = None
    if len(commits) > 1:
        if not a.repo:
            raise SystemExit(f"sources ran different commits {commits}: pass --repo to verify src/ is identical")
        for c1, c2 in itertools.combinations(commits, 2):
            r = subprocess.run(["git", "-C", a.repo, "diff", "--quiet", c1, c2, "--", "src/"])
            if r.returncode != 0:
                raise SystemExit(f"src/ differs between {c1} and {c2}")
        code_check = {"commits": commits, "src_identical": True, "check": "git diff --quiet A B -- src/"}
    cset = set(cohort)
    for d, rec, _ in srcs:
        extra = sorted(set(rec["objects"]) - cset)
        if extra:
            raise SystemExit(f"{d}: objects outside --cohort: {extra[:5]}")
    os.makedirs(a.out, exist_ok=True)
    out_abs = os.path.abspath(a.out)
    objects, links = {}, 0
    for oid in cohort:
        attempts = [{"dir": d, "status": rec["objects"][oid]["status"], **({"error": rec["objects"][oid]["error"]} if "error" in rec["objects"][oid] else {})}
                    for d, rec, _ in srcs if oid in rec["objects"]]
        gens = [(d, rec["objects"][oid]) for d, rec, _ in srcs if rec["objects"].get(oid, {}).get("status") == "generated"]
        if not gens:
            objects[oid] = {"status": "failed" if attempts else "not_attempted",
                            "error": attempts[-1].get("error", attempts[-1]["status"]) if attempts else "absent from every source",
                            "attempts": attempts}
            continue
        if len({g.get("mesh_sha256") for _, g in gens}) > 1:
            raise SystemExit(f"{oid}: generated in several sources with different meshes")
        d, row = gens[0]
        files = sorted(f for f in os.listdir(d) if f.startswith(oid + "__"))
        for f in files:
            os.symlink(os.path.join(d, f), os.path.join(out_abs, f)); links += 1
        row = {k: (v.replace(d + "/", out_abs + "/", 1) if isinstance(v, str) and v.startswith(d + "/") else v) for k, v in row.items()}
        row["source_generation_dir"] = d
        row["attempts"] = attempts
        objects[oid] = row
    failed = sorted(k for k, v in objects.items() if v["status"] != "generated")
    merged = dict(srcs[0][1])
    merged.update({"run_exp_id": None, "opera_flow_commit": commits[0] if len(commits) == 1 else commits,
                   "objects": objects,
                   "summary": {"requested": len(cohort), "generated": len(cohort) - len(failed), "failed": failed},
                   "merge": {"tool": "scripts/merge_generation_dirs.py", "cohort": os.path.abspath(a.cohort), "cohort_sha256": sha(a.cohort),
                             "sources": [{"dir": d, "generation_sha256": s, "run_exp_id": rec.get("run_exp_id"),
                                          "opera_flow_commit": rec.get("opera_flow_commit"),
                                          "generated": sum(v["status"] == "generated" for v in rec["objects"].values()),
                                          "n_objects": len(rec["objects"])} for d, rec, s in srcs],
                             "code_check": code_check, "symlinks": links,
                             "rule": "first generated source per object; failed objects keep every attempt; sources read only"}})
    with open(os.path.join(out_abs, "generation.json"), "w") as f:
        json.dump(merged, f, indent=1, default=str)
    print(json.dumps({"requested": len(cohort), "generated": len(cohort) - len(failed), "failed": len(failed), "symlinks": links}))
    return 0 if not failed else 3


if __name__ == "__main__":
    sys.exit(main())
