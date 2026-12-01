"""Pilot configuration: one arm, one target mode, pinned upstream, explicit inputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from .endpoint_guidance import GuidanceSchedule
from .manifest import RESEARCH_ROOT
from .provenance import sha256_file
from .targets import MODES
from .upstream import PINNED_TRELLIS2_COMMIT

PINNED_MODEL_REPO = "microsoft/TRELLIS.2-4B"
PINNED_MODEL_REVISION = "af44b45f2e35a493886929c6d786e563ec68364d"
PINNED_SS_DECODER_REPO = "microsoft/TRELLIS-image-large"
PINNED_SS_DECODER_REVISION = "25e0d31ffbebe4b5a97464dd851910efc3002d96"
SS_FLOW_CKPT = "ckpts/ss_flow_img_dit_1_3B_64_bf16"
SS_DECODER_CKPT = "ckpts/ss_dec_conv3d_16l8_fp16"
# SS encoder of the same repo/revision (learned Flow-GPAM GT latents; downloaded 2026-10-04 with owner permission,
# exactly as data_toolkit/encode_ss_latent.py:142 uses it: encoder(occ64, sample_posterior=False)).
SS_ENCODER_CKPT = "ckpts/ss_enc_conv3d_16l8_fp16"
# Shape stage of the 1024_cascade pipeline (pipeline.json models; trellis2_image_to_3d.py:566-573).
SHAPE_FLOW_512_CKPT = "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16"
SHAPE_FLOW_1024_CKPT = "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16"
SHAPE_DECODER_CKPT = "ckpts/shape_dec_next_dc_f16c32_fp16"
SHAPE_CKPTS = (SHAPE_FLOW_512_CKPT, SHAPE_FLOW_1024_CKPT, SHAPE_DECODER_CKPT)

# Conditioning model named by pipeline.json (image_cond_model.args.model_name).
# Revision = HF API "sha" read 2026-10-03; repo is gated, so file hashes are not
# published to anonymous clients and are verified from the hub-cache layout instead.
PINNED_COND_REPO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
PINNED_COND_REVISION = "ea8dc2863c51be0a264bab82070e3e8836b02d51"
COND_FILES = ("config.json", "model.safetensors", "preprocessor_config.json")  # files of the official snapshot
# Files actually CONSUMED: upstream DinoV3FeatureExtractor calls DINOv3ViTModel.from_pretrained (config + weights);
# its normalisation is hard-coded (trellis2/modules/image_feature_extractor.py:68-70), so the preprocessor
# config is not read. Inventory completeness is checked against this tuple.
COND_CONSUMED = ("config.json", "model.safetensors")
# Official file inventory at PINNED_COND_REVISION, from authenticated HfApi.model_info(files_metadata=True)
# with the cluster's existing HF login, 2026-10-03. File DOWNLOAD is refused for that account (gated list).
PINNED_COND_INVENTORY: dict = {
    "config.json": {"git_blob_sha1": "ab2a8b183fd4fd5213e9898a7f499c7c857b1a86", "size": 745},
    "model.safetensors": {"sha256": "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179",
                          "size": 1212559808},
    "preprocessor_config.json": {"git_blob_sha1": "0126173c1ab7b75bbd9102e37de8a56ffe0a012b", "size": 585},
}
# Explicitly identified LOCAL CONVERSION on the cluster (not the official revision). Its weights file is
# byte-identical to the official model.safetensors above (sha256 equal); its config.json is a local
# re-serialisation (736 B) whose difference from the official config (745 B, content not downloadable)
# is UNVERIFIED. Shared by every arm that uses it.
COND_LOCAL_CONVERSION: dict = {
    "id": "dinov3-vitl16-lvd1689m-localconv-20260918",
    "path_hint": "<DINOV3_HF_DIR>/dinov3-vitl16-pretrain-lvd1689m",
    "files": {
        "config.json": {"sha256": "961f161bdd34bb089f690dce1e326111636b63354f223bcce86ff46192c0bb4d"},
        "model.safetensors": {"sha256": "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"},
    },
    "converted_from": {"file": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
                       "sha256": "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035"},
    "converter": {"path": "<DINOV3_HF_DIR>/convert_dinov3_vitl16_to_hf.py",
                  "sha256": "edcad23c0d928a2fa52f43f3c786392d949af612604fbfddd043f803adafba36"},
}
COND_KINDS = ("hub_snapshot", "local_conversion")

# sha256 of each .safetensors as PUBLISHED by Hugging Face (X-Linked-Etag) at the
# pinned revisions, read 2026-10-03. The decoder file was also rehashed on the cluster.
PUBLISHED_SHA256 = {
    f"{SS_FLOW_CKPT}.safetensors": "ca01377c485bec418076d38ee80166d32dc776d744f2553b835cba1e97a7abf6",
    f"{SS_DECODER_CKPT}.safetensors": "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a",
    # HF X-Linked-Etag at 25e0d31 (read 2026-10-04) == sha256 of the downloaded file on the cluster:
    f"{SS_ENCODER_CKPT}.safetensors": "107874eeaa0feb82f51b19db5da7db534fb7e7f19e5a122b9ff1bc2e258bfc6d",
    # HF X-Linked-Etag at af44b45, read 2026-10-03 (not yet rehashed on the cluster):
    f"{SHAPE_FLOW_512_CKPT}.safetensors": "ec5e0917ef9b7e25ad51dffc7d19687a42019871f94239f2fa7f86264c55b70f",
    f"{SHAPE_FLOW_1024_CKPT}.safetensors": "07cd0596f634c5adc1890023d16023afc5eed02fb84b22bb23aff5bf0030fbbd",
    f"{SHAPE_DECODER_CKPT}.safetensors": "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581",
}

PINNED_CONFIG_DIR = Path(__file__).resolve().parents[2] / "references" / "upstream_configs"
PINNED_PIPELINE_JSON = PINNED_CONFIG_DIR / f"TRELLIS.2-4B@{PINNED_MODEL_REVISION}" / "pipeline.json"
# Architecture JSON next to each checkpoint must equal these pinned copies.
PINNED_ARCH_JSON = {
    f"{SS_FLOW_CKPT}.json": PINNED_CONFIG_DIR / f"TRELLIS.2-4B@{PINNED_MODEL_REVISION}"
    / "ss_flow_img_dit_1_3B_64_bf16.json",
    f"{SS_DECODER_CKPT}.json": PINNED_CONFIG_DIR / f"TRELLIS-image-large@{PINNED_SS_DECODER_REVISION}"
    / "ss_dec_conv3d_16l8_fp16.json",
    f"{SS_ENCODER_CKPT}.json": PINNED_CONFIG_DIR / f"TRELLIS-image-large@{PINNED_SS_DECODER_REVISION}"
    / "ss_enc_conv3d_16l8_fp16.json",
    **{f"{c}.json": PINNED_CONFIG_DIR / f"TRELLIS.2-4B@{PINNED_MODEL_REVISION}" / f"{c.split('/')[-1]}.json"
       for c in SHAPE_CKPTS},
}

# upstream trellis2_image_to_3d.py:541
SS_RESOLUTION = {"512": 32, "1024": 64, "1024_cascade": 32, "1536_cascade": 32}
ARMS = ("baseline", "endpoint_guided")
PROTECTED_DIRS = tuple(RESEARCH_ROOT / d for d in ("Experiments", "Datasets", "Models", "Archive"))


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class PilotConfig:
    description: str
    arm: str
    target_mode: str
    pipeline_type: str
    base_seed: int
    manifest: Path
    extra_legacy_lists: tuple[Path, ...]
    model_dir: Path
    ss_decoder_dir: Path
    cond_kind: Optional[str]
    cond_path: Optional[Path]
    output_dir: Path  # --dry-run only; GPU runs write under RUN_EXP_DIR
    guidance: Optional[GuidanceSchedule]
    source_path: Path

    @property
    def ss_resolution(self) -> int:
        return SS_RESOLUTION[self.pipeline_type]


def _require(d: dict, key: str, where: str):
    if not isinstance(d, dict) or key not in d or d[key] in (None, ""):
        raise ConfigError(f"{where}: missing required key {key!r}")
    return d[key]


def _real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number, got {value!r}")
    return float(value)


def _int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    return value


def _path(value, base: Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (base / p)


def _inside(path: Path, roots) -> bool:
    r = path.resolve()
    return any(r == root.resolve() or root.resolve() in r.parents for root in roots)


def _schedule(g) -> GuidanceSchedule:
    if not isinstance(g, dict):
        raise ConfigError("guidance must be a mapping")
    unknown = set(g) - {"eta", "t_window", "n_iter", "prox_beta"}
    if unknown:
        raise ConfigError(f"guidance: unknown keys {sorted(unknown)}")
    window = _require(g, "t_window", "guidance")
    if not isinstance(window, list) or len(window) != 2:
        raise ConfigError("guidance.t_window must be a list [t_lo, t_hi]")
    try:
        return GuidanceSchedule(
            eta=_real(_require(g, "eta", "guidance"), "guidance.eta"),
            t_window=(_real(window[0], "guidance.t_window[0]"), _real(window[1], "guidance.t_window[1]")),
            n_iter=_int(g.get("n_iter", 1), "guidance.n_iter"),
            prox_beta=_real(g.get("prox_beta", 0.0), "guidance.prox_beta"),
        )
    except ValueError as e:
        raise ConfigError(f"guidance: {e}") from e


def load_config(path: Path) -> PilotConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ConfigError("config must be a mapping")
    base = path.parent
    if "legacy_test_lists" in raw:
        raise ConfigError("legacy_test_lists is gone: GSO-30 and Omni-100 are always denied; "
                          "use extra_legacy_lists to add more")

    desc = str(_require(raw, "description", "config")).strip()
    if len(desc) < 20:
        raise ConfigError("description must say what the run tests (>= 20 characters)")

    up = _require(raw, "upstream", "config")
    checks = {
        "trellis2_commit": PINNED_TRELLIS2_COMMIT,
        "model_repo": PINNED_MODEL_REPO,
        "model_revision": PINNED_MODEL_REVISION,
        "ss_decoder_repo": PINNED_SS_DECODER_REPO,
        "ss_decoder_revision": PINNED_SS_DECODER_REVISION,
    }
    for key, pinned in checks.items():
        if _require(up, key, "upstream") != pinned:
            raise ConfigError(f"upstream.{key}={up[key]!r} differs from the audited pin {pinned!r}")

    cond = up.get("conditioning")
    cond_dir = None
    cond_kind = None
    if cond is not None:
        if _require(cond, "repo", "upstream.conditioning") != PINNED_COND_REPO:
            raise ConfigError(f"upstream.conditioning.repo must be {PINNED_COND_REPO!r}")
        if _require(cond, "revision", "upstream.conditioning") != PINNED_COND_REVISION:
            raise ConfigError(f"upstream.conditioning.revision must be {PINNED_COND_REVISION!r}")
        cond_kind = _require(cond, "kind", "upstream.conditioning")
        if cond_kind not in COND_KINDS:
            raise ConfigError(f"upstream.conditioning.kind must be one of {COND_KINDS}, got {cond_kind!r}")
        cond_dir = _path(_require(cond, "path", "upstream.conditioning"), base)

    arm = _require(raw, "arm", "config")
    if arm not in ARMS:
        raise ConfigError(f"arm must be one of {ARMS}, got {arm!r}")
    mode = _require(raw, "target_mode", "config")
    if mode not in MODES:
        raise ConfigError(f"target_mode must be one of {MODES}, got {mode!r}")
    ptype = str(_require(raw, "pipeline_type", "config"))
    if ptype not in SS_RESOLUTION:
        raise ConfigError(f"pipeline_type must be one of {tuple(SS_RESOLUTION)}, got {ptype!r}")
    seed = _int(_require(raw, "base_seed", "config"), "base_seed")

    g = raw.get("guidance")
    if arm == "baseline":
        if g is not None:
            raise ConfigError("baseline arm must not carry a guidance block")
        schedule = None
    else:
        if g is None:
            raise ConfigError("endpoint_guided arm requires a guidance block")
        schedule = _schedule(g)
        if schedule.eta == 0:
            raise ConfigError("endpoint_guided with eta=0 is the baseline; use arm: baseline")

    extras = tuple(_path(p, base) for p in (raw.get("extra_legacy_lists") or []))
    for p in extras:
        if not p.is_file():
            raise ConfigError(f"extra legacy list {p} not found")

    output_dir = _path(_require(raw, "output_dir", "config"), base)
    if _inside(output_dir, PROTECTED_DIRS):
        raise ConfigError(f"output_dir {output_dir} is inside a protected data directory")

    return PilotConfig(
        description=desc, arm=arm, target_mode=mode, pipeline_type=ptype, base_seed=seed,
        manifest=_path(_require(raw, "manifest", "config"), base),
        extra_legacy_lists=extras,
        model_dir=_path(_require(up, "model_dir", "upstream"), base),
        ss_decoder_dir=_path(_require(up, "ss_decoder_dir", "upstream"), base),
        cond_kind=cond_kind,
        cond_path=cond_dir,
        output_dir=output_dir, guidance=schedule, source_path=path,
    )


def check_pipeline_json(model_dir: Path) -> tuple[dict, str]:
    """Refuse a local snapshot whose pipeline.json differs from the pinned copy. Returns (json, sha256)."""
    local = model_dir / "pipeline.json"
    if not local.is_file():
        raise ConfigError(f"{local} not found")
    pinned = json.loads(PINNED_PIPELINE_JSON.read_text())
    found = json.loads(local.read_text())
    if found != pinned:
        raise ConfigError(f"{local} differs from pinned {PINNED_PIPELINE_JSON}")
    if found["args"]["image_cond_model"]["args"]["model_name"] != PINNED_COND_REPO:
        raise ConfigError("pipeline.json conditioning model differs from the pinned conditioning repo")
    return found, sha256_file(local)


def check_arch_json(local: Path, rel: str) -> str:
    """Refuse an architecture JSON that differs from the pinned copy. Returns its sha256."""
    if not local.is_file():
        raise ConfigError(f"{local} not found")
    if json.loads(local.read_text()) != json.loads(PINNED_ARCH_JSON[rel].read_text()):
        raise ConfigError(f"{local} differs from pinned {PINNED_ARCH_JSON[rel]}")
    return sha256_file(local)
