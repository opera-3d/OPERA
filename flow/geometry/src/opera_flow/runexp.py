"""Guard that a GPU run was launched by Research/Automation/run_exp.sh from this commit.

run_exp.sh exports RUN_EXP_DIR, submits the job, and only THEN writes
meta.json (run_exp.sh:152-186), so a fast-starting job can briefly see no or a
partially written meta.json. We poll with a bounded, logged wait and never write
experiment metadata ourselves.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

from .provenance import git_state


class RunExpError(RuntimeError):
    pass


def slurm_job_id(env: dict) -> str:
    job = env.get("SLURM_ARRAY_JOB_ID") or env.get("SLURM_JOB_ID")
    if not job:
        raise RunExpError("not inside a Slurm job (no SLURM_ARRAY_JOB_ID / SLURM_JOB_ID)")
    return job


def wait_for_run_exp_meta(
    repo: Path,
    env: dict | None = None,
    timeout_s: float = 120.0,
    poll_s: float = 5.0,
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[Path, dict]:
    env = dict(os.environ) if env is None else env
    raw_dir = env.get("RUN_EXP_DIR")
    if not raw_dir:
        raise RunExpError("RUN_EXP_DIR is not set: launch through Research/Automation/run_exp.sh")
    exp_dir = Path(raw_dir)
    if not exp_dir.is_absolute() or not exp_dir.is_dir():
        raise RunExpError(f"RUN_EXP_DIR {exp_dir} is not an existing absolute directory")
    job = slurm_job_id(env)

    meta_path = exp_dir / "meta.json"
    deadline = clock() + timeout_s
    while True:
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("slurm", {}).get("job_id"):
                break
            reason = "meta.json has no slurm.job_id yet"
        except FileNotFoundError:
            reason = "meta.json not written yet"
        except json.JSONDecodeError:
            reason = "meta.json partially written"
        if clock() >= deadline:
            raise RunExpError(f"{meta_path}: {reason} after {timeout_s:.0f}s; refusing to run")
        log(f"run_exp guard: {reason}; retrying in {poll_s:.0f}s")
        sleep(poll_s)

    if str(meta["slurm"]["job_id"]) != str(job):
        raise RunExpError(f"meta.json slurm.job_id {meta['slurm']['job_id']} != this job {job}")
    git = meta.get("git", {})
    here = git_state(repo)
    if here["dirty"] or here["commit"] is None:
        raise RunExpError("OPERA-Flow tree is dirty or uncommitted at run time")
    if git.get("commit") != here["commit"] or git.get("dirty") is not False:
        raise RunExpError(f"meta.json git {git.get('commit')} (dirty={git.get('dirty')}) "
                          f"!= running commit {here['commit']}")
    if not meta.get("description"):
        raise RunExpError("meta.json has no description")
    return exp_dir, meta
