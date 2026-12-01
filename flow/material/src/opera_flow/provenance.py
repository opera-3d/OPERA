"""Hashing, stage-specific seeds, and repository state for run records."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

STAGES = ("sparse_structure", "shape_slat", "tex_slat")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def stage_seed(base_seed: int, object_id: str, stage: str) -> int:
    """Deterministic 31-bit seed per (base seed, object, stage).

    Uses sha256, not Python's salted hash(), so seeds are stable across processes.
    Baseline and guided arms share these seeds, so the sparse-structure noise is
    identical between arms. Later-stage noise is drawn per occupied voxel
    (trellis2_image_to_3d.py:254,299,343,412), so it is matched only where the
    occupied set and its ordering coincide.
    """
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    digest = hashlib.sha256(f"{base_seed}|{object_id}|{stage}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def git_state(repo: Path) -> dict:
    def run(*args: str) -> str:
        out = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)
        return out.stdout.strip()

    try:
        commit = run("rev-parse", "HEAD")
    except subprocess.CalledProcessError:
        commit = None
    dirty = bool(run("status", "--porcelain", "--untracked-files=no"))
    return {"commit": commit, "dirty": dirty}
