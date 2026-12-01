"""DINOv3 feature alignment through the DECODED material state (owner decision 2026-10-30, stage 1; docs/MATERIAL_DINO_STAGE1.md).

The student is the RGB head's path with the RGB output replaced by a DINOv3 feature head; the teacher and the loss are the old
internal-DiT DINOv3 readout's (pfs.feature_head, TEACHERS["dinov3"]); no RGB loss, no auxiliary branch, nothing else.

  a = D_tex(x0_hat) in [0,1]^{N x 6}  (frozen texture decoder; x0_hat the stock post-CFG endpoint estimate at x_t)
  Z = f_theta([a, p], t) in R^{N x 64}                      SharedTrunk of pfs.material_head (same class, same init as the RGB head)
  G = scatter_to_grid(S_v Z) in R^{65 x 64 x 64}             S_v the trilinear SurfaceSampler of view v on the decoded support (+ coverage)
  F_hat = B_psi(G, t) in R^{1024 x 64 x 64}                  B_psi = opera_flow.gpam.readout.Head2D(65 -> 1024), time-embedded (FiLM)
  L = masked_std_mse(F_hat, T_v, coverage >= 0.5)            T_v = official DINOv3 ViT-L/16 patch tokens of view v (pfs.feature_head
                                                               load_target: [1024, 32, 32] on the teacher crop resampled to the cells)
Training: v = the draw's conditioning view (the RGB trainer's draw, unchanged). Inference: v = the input image, fitted (VGGT) camera,
energy E = L, gradient by the RGB head's contract (pfs.sampler.GuidedTexSampler: endpoint, DiT velocity held fixed).
"""
from __future__ import annotations

import hashlib

import torch
from torch import nn

from pfs.feature_head import COV_MIN, TEACHERS, masked_std_mse
from pfs.material_head import ATTR_CH, D_SHARED, SharedTrunk, scatter_to_grid

TEACHER = "dinov3"
OUT_CH = TEACHERS[TEACHER]["out_ch"]
TARGET_NAME = "decoded_material_" + TEACHERS[TEACHER]["target"]
KIND = "material_feature"
CKPT_VERSION = 1


class MaterialFeatureReadout(nn.Module):
    """f_theta (SharedTrunk) + B_psi (Head2D, 65 -> 1024). Built trunk-first, so torch.manual_seed(s) gives the trunk the RGB head's init."""

    kind = KIND

    def __init__(self, d: int = D_SHARED, out_ch: int = OUT_CH):
        super().__init__()
        from opera_flow.gpam.readout import Head2D
        self.out_ch = out_ch
        self.trunk = SharedTrunk(d)
        self.head = Head2D(d + 1, out_ch=out_ch)

    def predict(self, attrs, pos_vox, t, surf):
        """-> (F_hat [C, 64, 64], coverage [64, 64])."""
        z = self.trunk(attrs, pos_vox, t)
        grid = scatter_to_grid(surf.sample(z), surf)
        return self.head(grid, t.reshape(1).float())[0], grid[0, -1]

    def loss(self, attrs, pos_vox, t, surf, target: torch.Tensor):
        pred, cov = self.predict(attrs, pos_vox, t, surf)
        return masked_std_mse(pred, target, cov >= COV_MIN), cov


def state_sha(sd: dict) -> str:
    return hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for _, v in sorted(sd.items()))).hexdigest()


class MaterialFeatureEnergy:
    """Inference energy of one item (the RGBEnergy interface of pfs.sampler.TexFeedback): the DINOv3 target of the input image on the
    student cells, the input-view surface sampler of the fitted camera on the decoded support, all its surface pixels (the old feature
    energy's mask: coverage >= COV_MIN; the RGB energy's photo-silhouette restriction belongs to the RGB target and is not applied)."""

    def __init__(self, head: MaterialFeatureReadout, target: torch.Tensor, pos_vox: torch.Tensor, surf_in):
        if target.shape[0] != head.out_ch:
            raise ValueError(f"target has {target.shape[0]} channels, the head {head.out_ch}")
        self.head, self.target, self.pos, self.surf = head, target.float(), pos_vox.float(), surf_in
        self.t = torch.zeros(1, device=self.target.device)
        self.n = int(surf_in.pix.numel())
        self.n_cells = None

    def set_time(self, t: float) -> None:
        self.t = torch.full((1,), float(t), device=self.target.device)

    def __call__(self, attrs: torch.Tensor):
        loss, cov = self.head.loss(attrs.float(), self.pos, self.t, self.surf, self.target)
        self.n_cells = int((cov >= COV_MIN).sum())
        return loss, {"material_feature": loss.detach()}


def load_material_feature_head(ckpt_path: str, ck: dict, sha: str, device="cuda") -> tuple[MaterialFeatureReadout, dict]:
    """Strict load of a stage-1 checkpoint (called by pfs.material_infer.load_inference_head on the checkpoint's target)."""
    if ck.get("target") != TARGET_NAME or ck.get("kind") != KIND or ck.get("teacher") != TEACHER:
        raise SystemExit(f"{ckpt_path}: not a decoded-material {TEACHER} feature head")
    if ck.get("version") != CKPT_VERSION:
        raise SystemExit(f"{ckpt_path}: material feature head version {ck.get('version')} != {CKPT_VERSION}")
    m = MaterialFeatureReadout(d=ck["d_shared"], out_ch=ck["out_ch"])
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    return m, {**{k: ck.get(k) for k in ("identity", "step", "version", "d_shared", "target", "kind", "teacher", "out_ch",
                                        "target_recipe_sha256", "teacher_id")}, "ckpt": ckpt_path, "ckpt_sha256": sha}


def gradient_diagnostics(m: MaterialFeatureReadout, b: dict) -> dict:
    """Trained-state diagnostics (logged, not a claim), the RGB head's pair: share of the loss gradient on the material channels, and
    the change of F_hat when the material attributes are permuted across voxels (geometry, camera, target fixed)."""
    attrs = b["attrs"].detach().clone().requires_grad_(True)
    loss, _ = m.loss(attrs, b["pos"], b["t"], b["surf_in"], b["feat_target"])
    g, = torch.autograd.grad(loss, attrs)
    with torch.no_grad():
        f0, _ = m.predict(b["attrs"], b["pos"], b["t"], b["surf_in"])
        perm = torch.randperm(b["attrs"].shape[0], generator=torch.Generator(device="cpu").manual_seed(0)).to(b["attrs"].device)
        f1, _ = m.predict(b["attrs"][perm], b["pos"], b["t"], b["surf_in"])
    tot = float(g.abs().sum()) or 1.0
    assert g.shape[1] == ATTR_CH
    return {"grad_share_base_color": float(g[:, :3].abs().sum()) / tot, "grad_share_metallic_roughness": float(g[:, 3:5].abs().sum()) / tot,
            "grad_share_alpha": float(g[:, 5].abs().sum()) / tot, "permuted_material_feature_delta": float((f0 - f1).abs().mean()),
            "feature_scale": float(f0.abs().mean()), "finite": bool(torch.isfinite(g).all() and torch.isfinite(loss))}
