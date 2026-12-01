"""Differentiable access to the frozen TRELLIS.2 texture-SLat flow internals (no upstream modification).

tex_dit_hidden reproduces SLatFlowModel.forward (trellis2/models/structured_latent_flow.py:169-199, pinned 75fbf01) step by step and
returns the feature matrices of selected blocks; with_output=True also finishes the forward pass so the result can be checked bit for
bit against model(x, t, cond, concat_cond=...). The structure-stage counterpart is opera_flow.gpam.hooks.dit_hidden. Gradients flow to
x when x.feats requires grad; parameters stay frozen (requires_grad False); freezing parameters is not no_grad on the state path.
checkpoint=True recomputes every block in the backward pass (torch.utils.checkpoint, non-reentrant): identical values, bounded memory
for the guided backward through up to 28 blocks on ~15k tokens.

The time argument is the UNSCALED flow time t in [0, 1] (the sampler's convention); 1000 t is applied here as
FlowEulerSampler._inference_model does.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def tex_dit_hidden(flow, x, t: float, cond: torch.Tensor, concat_cond=None, layers: tuple[int, ...] = (), with_output: bool = False,
                   use_checkpoint: bool = False):
    """x: SparseTensor (N, 32) normalised texture state on the latent coords; cond (1, L, 1024) positive conditioning; concat_cond: the
    normalised shape SLat (SparseTensor, same coords). Returns ({layer: (N, 1536) block output feats}, model output SparseTensor or None)."""
    from trellis2.modules import sparse as sp
    from trellis2.modules.utils import manual_cast

    if concat_cond is not None:
        x = sp.sparse_cat([x, concat_cond], dim=-1)
    tt = torch.tensor([1000.0 * float(t)] * x.shape[0], device=x.device, dtype=torch.float32)
    h = flow.input_layer(x)
    h = manual_cast(h, flow.dtype)
    t_emb = flow.t_embedder(tt)
    if flow.share_mod:
        t_emb = flow.adaLN_modulation(t_emb)
    t_emb = manual_cast(t_emb, flow.dtype)
    cond = manual_cast(cond, flow.dtype)
    if flow.pe_mode == "ape":
        h = h + manual_cast(flow.pos_embedder(h.coords[:, 1:]), flow.dtype)
    last = len(flow.blocks) - 1 if with_output else max(layers)
    outs = {}
    for i, block in enumerate(flow.blocks[: last + 1]):
        if use_checkpoint and torch.is_grad_enabled():
            hh = h
            f = checkpoint(lambda feats, b=block, hh=hh: b(hh.replace(feats), t_emb, cond).feats, h.feats, use_reentrant=False)
            h = h.replace(f)
        else:
            h = block(h, t_emb, cond)
        if i in layers:
            outs[i] = h.feats
    out = None
    if with_output:
        h = manual_cast(h, x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        out = flow.out_layer(h)
    return outs, out
