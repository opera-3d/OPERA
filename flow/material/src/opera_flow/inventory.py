"""Verification of every checkpoint/source the GSO-30 Plan A campaign consumes.

Each function either returns a provenance record or raises InventoryError naming the
exact missing or mismatching resource. Nothing is downloaded or modified.
"""

from __future__ import annotations

from pathlib import Path

from .config import (
    COND_CONSUMED,
    COND_LOCAL_CONVERSION,
    PINNED_COND_INVENTORY,
    PINNED_COND_REPO,
    PINNED_COND_REVISION,
    PUBLISHED_SHA256,
    SHAPE_CKPTS,
    SS_DECODER_CKPT,
    SS_FLOW_CKPT,
    ConfigError,
    check_arch_json,
    check_pipeline_json,
)
from .hf_snapshot import SnapshotError, check_cache_consistency, verify_pinned_inventory, verify_plain_inventory
from .provenance import sha256_file


class InventoryError(RuntimeError):
    pass


def verify_conditioning(kind: str, path: Path) -> dict:
    """DINOv3 conditioning: official hub snapshot, or the identified local conversion."""
    try:
        if kind == "hub_snapshot":
            files = check_cache_consistency(path, PINNED_COND_REPO, PINNED_COND_REVISION, COND_CONSUMED)
            expected = {n: PINNED_COND_INVENTORY[n] for n in COND_CONSUMED}
            verify_pinned_inventory(files, expected, COND_CONSUMED)
            return {"kind": kind, "repo": PINNED_COND_REPO, "revision": PINNED_COND_REVISION, "path": str(path),
                    "files": files, "assurance": "official_inventory_match"}
        if kind == "local_conversion":
            files = verify_plain_inventory(path, COND_LOCAL_CONVERSION["files"], COND_CONSUMED)
            weights_official = (files["model.safetensors"]["sha256"]
                                == PINNED_COND_INVENTORY["model.safetensors"]["sha256"])
            return {"kind": kind, "id": COND_LOCAL_CONVERSION["id"], "path": str(path), "files": files,
                    "weights_sha256_equals_official": weights_official,
                    "config_equals_official": "unverified (official config content not downloadable)",
                    "converted_from": COND_LOCAL_CONVERSION["converted_from"],
                    "assurance": "identified_local_conversion"}
    except SnapshotError as e:
        raise InventoryError(f"conditioning ({kind}) at {path}: {e}") from e
    raise InventoryError(f"unknown conditioning kind {kind!r}")


def verify_trellis_ss(model_dir: Path, decoder_dir: Path) -> dict:
    """SS flow + SS decoder weights (published sha256), their architecture JSONs, and pipeline.json."""
    try:
        _, pipeline_sha = check_pipeline_json(Path(model_dir))
        out = {"pipeline_json_sha256": pipeline_sha}
        for rel, root in ((SS_FLOW_CKPT, Path(model_dir)), (SS_DECODER_CKPT, Path(decoder_dir))):
            weights = root / f"{rel}.safetensors"
            if not weights.is_file():
                raise InventoryError(f"missing checkpoint {weights}")
            digest = sha256_file(weights)
            expected = PUBLISHED_SHA256[f"{rel}.safetensors"]
            if digest != expected:
                raise InventoryError(f"{weights}: sha256 {digest} != published {expected}")
            out[rel] = {"safetensors_sha256": digest, "path": str(weights),
                        "arch_json_sha256": check_arch_json(root / f"{rel}.json", f"{rel}.json")}
        return out
    except ConfigError as e:
        raise InventoryError(str(e)) from e


def verify_dav2(source_dir: Path, weights_path: Path) -> dict:
    from .depth_perception import DepthResourceMissing, verify_dav2_source, verify_dav2_weights

    try:
        return {"source": verify_dav2_source(source_dir), "weights": verify_dav2_weights(weights_path)}
    except DepthResourceMissing as e:
        raise InventoryError(str(e)) from e


def verify_trellis_full(model_dir: Path, decoder_dir: Path) -> dict:
    """verify_trellis_ss plus every shape-stage checkpoint the 1024_cascade geometry path loads."""
    out = verify_trellis_ss(model_dir, decoder_dir)
    try:
        for rel in SHAPE_CKPTS:
            weights = Path(model_dir) / f"{rel}.safetensors"
            if not weights.is_file():
                raise InventoryError(f"missing checkpoint {weights}")
            digest = sha256_file(weights)
            expected = PUBLISHED_SHA256[f"{rel}.safetensors"]
            if digest != expected:
                raise InventoryError(f"{weights}: sha256 {digest} != published {expected}")
            out[rel] = {"safetensors_sha256": digest, "path": str(weights),
                        "arch_json_sha256": check_arch_json(Path(model_dir) / f"{rel}.json", f"{rel}.json")}
    except ConfigError as e:
        raise InventoryError(str(e)) from e
    return out
