"""Locate and verify the pinned TRELLIS.2 checkout (git submodule at third_party/TRELLIS.2)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_DIR = PROJECT_ROOT / "third_party" / "TRELLIS.2"

# The revision every source fact in docs/P0_SOURCE_AUDIT.md was read at.
PINNED_TRELLIS2_COMMIT = "75fbf0183001ed9876c8dbb35de6b68552ee08bd"


class UpstreamError(RuntimeError):
    pass


def upstream_commit(path: Path = UPSTREAM_DIR) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        )
    except (OSError, subprocess.CalledProcessError) as e:
        raise UpstreamError(f"cannot read upstream revision at {path}") from e
    return out.stdout.strip()


def upstream_is_clean(path: Path = UPSTREAM_DIR) -> bool:
    """True when tracked upstream files are unmodified (nested submodules ignored)."""
    out = subprocess.run(
        ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all"],
        check=True, capture_output=True, text=True,
    )
    return out.stdout.strip() == ""


def verify_module_origin(module, path: Path = UPSTREAM_DIR) -> None:
    """Refuse a module that was not loaded from the pinned checkout (e.g. an earlier import elsewhere)."""
    origin = getattr(module, "__file__", None)
    root = path.resolve()
    if origin is None or root not in Path(origin).resolve().parents:
        raise UpstreamError(f"{module.__name__} was imported from {origin}, not from {root}")


def ensure_upstream_importable(expected_commit: str = PINNED_TRELLIS2_COMMIT) -> str:
    """Verify the checkout is the pinned, unmodified revision, import trellis2 from it, and check its origin."""
    commit = upstream_commit()
    if commit != expected_commit:
        raise UpstreamError(f"TRELLIS.2 checkout is at {commit}, expected {expected_commit}")
    if not upstream_is_clean():
        raise UpstreamError("TRELLIS.2 checkout has local modifications; upstream must stay unchanged")
    if str(UPSTREAM_DIR) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_DIR))
    # If a trellis2 was already imported from elsewhere, this returns that module and the origin check refuses it.
    import trellis2

    verify_module_origin(trellis2)
    return commit
