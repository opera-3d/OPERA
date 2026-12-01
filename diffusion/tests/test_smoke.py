"""MECHANISM TEST on synthetic tensors. Not a demonstration of reconstruction quality.

This exercises shapes, finiteness, gradient flow, frozen parameters and the distinctness of the
named update rules with random tensors and randomly initialised modules. It says NOTHING about
image quality, geometry, or any number in the paper. The backbone U-Net is replaced by a tiny stub
that only reproduces the interface the guidance code relies on (three hooked stages, domain-major
row layout), so that the test runs on CPU in seconds.

Run:  python -m pytest tests/test_smoke.py -v     (or: python tests/test_smoke.py)
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opera.config import ACTIVE_VIEWS, CONFIGS
from opera.features import (AGGREGATED_CHANNELS, HOOK_CHANNELS, AggregationNetwork,
                            FeatureExtractor, GuidanceFeatureExtractor, select_views)
from opera.guidance import GPAMBundle, guidance_step, norm_grad, sample_with_guidance, seed_everything
from opera.heads import GlobalMappingHead, SpatialMappingHead
from opera.losses import (cka_loss, cosine_loss, l2_std_per_channel, l2_std_whole_map,
                          spatial_alignment_loss)

V = 6
LAT = 8          # a small latent grid keeps the stub cheap; the real backbone uses 64
TARGET = 8       # aggregation grid in the stub (64 in the real backbone)
torch.manual_seed(0)


class _Stage(nn.Module):
    """One stub decoder stage: maps the latent stack to [rows, C_l, H_l, W_l], differentiably."""

    def __init__(self, c_out: int, size: int):
        super().__init__()
        self.proj = nn.Conv2d(8, c_out, 1)
        self.size = size

    def forward(self, x):
        y = self.proj(x)
        return torch.nn.functional.interpolate(y, size=(self.size, self.size), mode="nearest")


class StubUNet(nn.Module):
    """Minimal stand-in for the frozen multi-view U-Net: keeps the batch layout and the three hooked
    stages so the extractor, the view selection and the gradient path can be exercised."""

    def __init__(self):
        super().__init__()
        self.up_blocks = nn.ModuleList([
            _Stage(4, TARGET),                       # up_blocks[0], not hooked
            _Stage(HOOK_CHANNELS[0], TARGET // 2),   # hooked
            _Stage(HOOK_CHANNELS[1], TARGET),        # hooked
            _Stage(HOOK_CHANNELS[2], TARGET),        # hooked
        ])
        self.out = nn.Conv2d(8, 4, 1)

    def forward(self, latent_input, t, encoder_hidden_states=None, class_labels=None):
        h = latent_input
        for blk in self.up_blocks:
            blk(h)                                   # fires the hooks
        return self.out(h)


def _bundles(unet_out_grid: int = TARGET):
    """One GPAM per modality, randomly initialised and frozen, with random targets."""
    def agg():
        return AggregationNetwork(in_channels=HOOK_CHANNELS, out_channels=AGGREGATED_CHANNELS,
                                  target_size=unet_out_grid)
    depth = GPAMBundle("depth", agg(),
                       SpatialMappingHead(2 * AGGREGATED_CHANNELS, 256, unet_out_grid, unet_out_grid),
                       torch.randn(1, 256, unet_out_grid, unet_out_grid), front_std="whole_map")
    dino = GPAMBundle("spatial_dino", agg(),
                      SpatialMappingHead(2 * AGGREGATED_CHANNELS, 1024, unet_out_grid, unet_out_grid // 2),
                      torch.randn(1, 1024, unet_out_grid // 2, unet_out_grid // 2), front_std="per_channel")
    t5 = GPAMBundle("caption_t5", agg(), GlobalMappingHead(2 * AGGREGATED_CHANNELS, 768),
                    torch.nn.functional.normalize(torch.randn(768), dim=0))
    return {"depth": depth, "spatial_dino": dino, "caption_t5": t5}


def _cond():
    return (torch.randn(2 * V, 4, LAT, LAT),          # image_latents_2v
            torch.randn(2 * V, 16),                   # image_embeds_2v
            torch.randn(2 * V, 4, 8))                 # prompt_2v


def test_losses_finite_and_axes_differ():
    x = torch.randn(1, 16, 8, 8); y = torch.randn(1, 16, 8, 8)
    a, b = l2_std_per_channel(x, y), l2_std_whole_map(x, y)
    assert torch.isfinite(a) and torch.isfinite(b) and a > 0 and b > 0
    assert not torch.allclose(a, b), "the two standardisation axes must not be silently identical"
    c = cka_loss(x, y)
    assert torch.isfinite(c) and 0.0 <= float(c) <= 1.0 + 1e-6
    assert float(cka_loss(x, x)) < 1e-5, "CKA of a map with itself must be ~0"
    u = torch.randn(1, 768)
    assert abs(float(cosine_loss(u, u))) < 1e-6
    assert abs(float(cosine_loss(u, 3.0 * u))) < 1e-6, "cosine must be scale invariant"


def test_aggregation_and_heads_shapes():
    feats = [torch.randn(len(ACTIVE_VIEWS), c, s, s)
             for c, s in zip(HOOK_CHANNELS, (TARGET // 2, TARGET, TARGET))]
    agg = AggregationNetwork(in_channels=HOOK_CHANNELS, out_channels=AGGREGATED_CHANNELS, target_size=TARGET)
    a = agg(feats)
    assert a.shape == (len(ACTIVE_VIEWS), AGGREGATED_CHANNELS, TARGET, TARGET)
    w = torch.softmax(agg.layer_logits, dim=-1)
    assert abs(float(w.sum()) - 1.0) < 1e-6, "per-stage weights are softmax-normalised"
    x = torch.cat([a, a], dim=1)
    assert SpatialMappingHead(256, 256, TARGET, TARGET)(x).shape == (3, 256, TARGET, TARGET)
    assert SpatialMappingHead(256, 1024, TARGET, TARGET // 2)(x).shape == (3, 1024, TARGET // 2, TARGET // 2)
    assert GlobalMappingHead(256, 768)(x).shape == (1, 768)


def test_view_selection_is_positional():
    feats = [torch.arange(V * 2 * 2 * 2, dtype=torch.float32).reshape(V, 2, 2, 2)]
    sel = select_views(feats, [0, 1, 5])[0]
    assert sel.shape[0] == 3
    assert torch.equal(sel[0], feats[0][0]) and torch.equal(sel[2], feats[0][5])


def test_spatial_objective_structure():
    """Front row -> standardised MSE; the other rows -> CKA at aux_weight each."""
    tgt = torch.randn(1, 16, 8, 8)
    pred = torch.randn(3, 16, 8, 8)
    total = spatial_alignment_loss(tgt, pred, front_std="per_channel", aux_weight=0.5)
    manual = (l2_std_per_channel(tgt, pred[0:1]) + 0.5 * cka_loss(tgt, pred[1:2])
              + 0.5 * cka_loss(tgt, pred[2:3]))
    assert torch.allclose(total, manual, atol=0, rtol=0)


def test_norm_grad_unit_rms():
    g = torch.randn(4, 3, 8, 8) * 17.0
    n = norm_grad(g)
    assert abs(float(n.pow(2).mean().sqrt()) - 1.0) < 1e-5
    assert float(norm_grad(torch.zeros(2, 2)).abs().max()) == 0.0, "zero gradient must stay zero"


def test_gradient_flow_and_frozen_parameters():
    """The alignment objective must reach the latents while GPAM parameters stay frozen."""
    unet = StubUNet().eval().requires_grad_(False)
    bundles = _bundles()
    for b in bundles.values():
        for p in list(b.agg_net.parameters()) + list(b.head.parameters()):
            assert p.requires_grad is False, "GPAM parameters must be frozen at sampling time"

    n = torch.randn(V, 4, LAT, LAT, requires_grad=True)
    c = torch.randn(V, 4, LAT, LAT, requires_grad=True)
    lat2v, emb2v, prm2v = _cond()
    guid = GuidanceFeatureExtractor(unet, num_views=V)
    with guid:
        unet(torch.cat([torch.cat([n, c], 0), lat2v], dim=1), torch.zeros(2 * V),
             encoder_hidden_states=prm2v, class_labels=emb2v)
    nf, rf = guid.get_normal_features(1), guid.get_colour_features(1)
    assert nf[0].requires_grad, "the guidance extractor must NOT detach"
    loss = bundles["depth"].loss(nf, rf)
    gn, gc = torch.autograd.grad(loss, [n, c])
    assert torch.isfinite(loss) and torch.isfinite(gn).all() and torch.isfinite(gc).all()
    assert float(gn.abs().sum()) > 0 and float(gc.abs().sum()) > 0, "both domains must receive gradient"

    # the training extractor does detach, so the backbone is not differentiated through
    tex = FeatureExtractor(unet, num_views=V)
    with tex:
        unet(torch.cat([torch.cat([n, c], 0), lat2v], dim=1), torch.zeros(2 * V),
             encoder_hidden_states=prm2v, class_labels=emb2v)
    assert tex.get_normal_features(1)[0].requires_grad is False


def test_update_rules_are_distinct_and_frozen_params_unchanged():
    unet = StubUNet().eval().requires_grad_(False)
    bundles = _bundles()
    before = {k: [p.detach().clone() for p in list(b.agg_net.parameters()) + list(b.head.parameters())]
              for k, b in bundles.items()}
    lat2v, emb2v, prm2v = _cond()
    n0 = torch.randn(V, 4, LAT, LAT); c0 = torch.randn(V, 4, LAT, LAT)

    outs = {}
    for name in ("depth_only", "caption_t5_only", "spatial_dino_only", "depth_t5_gso", "depth_dinov3_omni"):
        cfg = CONFIGS[name]
        for m in cfg.modalities:
            bundles[m].front_std = cfg.front_std.get(m, "per_channel")
        if name == "depth_dinov3_omni":
            assert bundles["depth"].front_std == "per_channel"
        n, c, losses = guidance_step(unet, bundles, cfg, n0.clone(), c0.clone(),
                                     lat2v, emb2v, prm2v, t_scalar=500, num_views=V)
        assert set(losses) == set(cfg.modalities)
        assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
        assert torch.isfinite(n).all() and torch.isfinite(c).all()
        assert not torch.allclose(n, n0), f"{name}: the update must move the normal latents"
        assert not torch.allclose(c, c0), f"{name}: the update must move the colour latents"
        outs[name] = (n, c)

    # different configurations must not collapse onto the same update
    names = list(outs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = outs[names[i]][0], outs[names[j]][0]
            assert not torch.allclose(a, b, atol=1e-7), f"{names[i]} and {names[j]} produced the same update"

    for k, b in bundles.items():
        after = list(b.agg_net.parameters()) + list(b.head.parameters())
        for p0, p1 in zip(before[k], after):
            assert torch.equal(p0, p1), f"{k}: a frozen GPAM parameter changed during guidance"


def test_adamw_step_is_reinitialised_each_timestep():
    """Two identical calls from the same state must give the same update: no moment estimates carry
    over between timesteps."""
    unet = StubUNet().eval().requires_grad_(False)
    bundles = _bundles()
    lat2v, emb2v, prm2v = _cond()
    n0 = torch.randn(V, 4, LAT, LAT); c0 = torch.randn(V, 4, LAT, LAT)
    cfg = CONFIGS["depth_only"]
    a = guidance_step(unet, bundles, cfg, n0.clone(), c0.clone(), lat2v, emb2v, prm2v, 500, num_views=V)[0]
    b = guidance_step(unet, bundles, cfg, n0.clone(), c0.clone(), lat2v, emb2v, prm2v, 500, num_views=V)[0]
    assert torch.equal(a, b)


class StubPipe:
    """CPU-only interface stub, not a pretrained model."""
    def __init__(self):
        self.image_encoder = nn.Linear(3, 16).eval().requires_grad_(False)
        self.vae = SimpleNamespace(encode=self.encode, config=SimpleNamespace(scaling_factor=0.5))

    def feature_extractor(self, images, return_tensors):
        a = np.asarray(images[0].resize((LAT, LAT)), dtype=np.float32) / 255.0
        return SimpleNamespace(pixel_values=torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0))

    def noise_image_embeddings(self, image_embeds, noise_level):
        return image_embeds + 0.01 * torch.randn_like(image_embeds)

    def encode(self, x):
        z = torch.nn.functional.adaptive_avg_pool2d(x, (LAT, LAT))
        z = torch.cat([z, z[:, :1]], dim=1)
        return SimpleNamespace(latent_dist=SimpleNamespace(
            mode=lambda: z, sample=lambda: z + 0.01 * torch.randn_like(z)))


def _stub_pipe():
    pipe = StubPipe()
    # The public helper expects an encoder output with .image_embeds.
    encoder = pipe.image_encoder
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = encoder
        def forward(self, x):
            return SimpleNamespace(image_embeds=self.linear(x.mean(dim=(-2, -1))))
    pipe.image_encoder = Encoder().eval().requires_grad_(False)
    return pipe


class StubScheduler:
    init_noise_sigma = 1.0
    config = SimpleNamespace(num_train_timesteps=1000)
    timesteps = torch.tensor([500, 0])

    def add_noise(self, original, noise, timesteps):
        return original + 0.1 * noise

    def step(self, noise, timestep, state):
        return SimpleNamespace(prev_sample=state - 0.05 * noise)


def test_public_input_helpers_and_seeded_conditioning():
    from opera.era3d_io import prepare_conditioning
    image = Image.new("RGB", (32, 32), (100, 150, 200))
    seed_everything(42)
    pipe = _stub_pipe()
    prompts = (torch.randn(V, 4, 8), torch.randn(V, 4, 8))
    seed_everything(42)
    a = prepare_conditioning(pipe, image, prompts, device="cpu", image_size=32)
    seed_everything(42)
    b = prepare_conditioning(pipe, image, prompts, device="cpu", image_size=32)
    assert all(torch.equal(a[k], b[k]) for k in a)
    c = prepare_conditioning(pipe, image, prompts, device="cpu", image_size=32)
    assert not torch.equal(a["image_embeds_2v"], c["image_embeds_2v"])
    assert a["image_latents_2v"].shape == (2 * V, 4, LAT, LAT)
    assert a["image_latents_4v"].shape == (4 * V, 4, LAT, LAT)
    assert torch.count_nonzero(a["image_latents_4v"][:V]) == 0
    assert torch.equal(a["image_latents_4v"][V:2*V], a["image_latents_2v"][:V])
    assert torch.equal(a["image_latents_2v"][:V], a["image_latents_2v"][V:])


def test_public_sampling_loop_with_cpu_stubs():
    from opera.era3d_io import prepare_conditioning
    from opera.config import GuidanceConfig
    seed_everything(42)
    unet = StubUNet().eval().requires_grad_(False)
    bundles = _bundles()
    pipe = _stub_pipe()
    prompts = (torch.randn(V, 4, 8), torch.randn(V, 4, 8))
    image = Image.new("RGB", (32, 32), "white")
    def run(guided):
        seed_everything(42)
        cond = prepare_conditioning(pipe, image, prompts, device="cpu", image_size=32)
        cfg = CONFIGS["depth_only"] if guided else GuidanceConfig("baseline", (), "none")
        records = []
        result = sample_with_guidance(
            unet, StubScheduler(), {"depth": bundles["depth"]} if guided else {}, cfg, cond,
            device="cpu", latent_size=LAT, on_step=lambda *args: records.append(args))
        assert len(records) == 2
        assert all(x.shape == (V, 4, LAT, LAT) and torch.isfinite(x).all() for x in result)
        assert all(set(r[2]) == ({"depth"} if guided else set()) for r in records)
        return result
    base, guided, repeated = run(False), run(True), run(True)
    assert all(torch.equal(a, b) for a, b in zip(guided, repeated))
    assert any(not torch.allclose(a, b) for a, b in zip(base, guided))


def test_cka_scaling_contract():
    seed_everything(42)
    x = torch.randn(1, 8, 10, 10)
    assert abs(float(cka_loss(x, 10 * x))) < 1e-5
    y = x.clone(); y[:, 0] *= 10
    assert float(cka_loss(x, y)) > 0.1, "CKA is not invariant to per-channel scaling"


if __name__ == "__main__":
    torch.set_num_threads(1)
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn(); print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} mechanism checks passed. This is NOT a quality or reproduction test.")
