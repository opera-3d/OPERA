"""Differentiable access to frozen TRELLIS.2 structure-stage internals (no upstream modification).

dit_hidden reproduces SparseStructureFlowModel.forward (sparse_structure_flow.py:224-247) step by step and
returns the outputs of selected blocks; with with_output=True it also finishes the forward pass so the
result can be checked bit-for-bit against model(x, t, cond). Gradients flow to x when x requires grad;
parameters stay frozen (requires_grad False) - freezing parameters is not no_grad on the state path.

decoder_features reproduces SparseStructureDecoder.forward (sparse_structure_vae.py:289-296) and returns
the last ResBlock output (pre-output, 32 x 64^3, pre-threshold) together with the logits.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def dit_hidden(flow, x: torch.Tensor, t: float | torch.Tensor, cond: torch.Tensor, layers: tuple[int, ...],
               with_output: bool = False):
    """x [B,8,16,16,16]; t in [0,1] (model time 1000 t is applied here); cond [B,L,1024] (conditional branch).
    Returns (list of block outputs [B,4096,C] for `layers`, model output or None)."""
    from trellis2.modules.utils import manual_cast

    B = x.shape[0]
    tt = (torch.full((B,), 1000.0 * float(t), device=x.device, dtype=torch.float32) if not torch.is_tensor(t)
          else (1000.0 * t.float()).to(x.device))
    h = x.view(*x.shape[:2], -1).permute(0, 2, 1).contiguous()
    h = flow.input_layer(h)
    if flow.pe_mode == "ape":
        h = h + flow.pos_emb[None]
    t_emb = flow.t_embedder(tt)
    if flow.share_mod:
        t_emb = flow.adaLN_modulation(t_emb)
    t_emb = manual_cast(t_emb, flow.dtype)
    h = manual_cast(h, flow.dtype)
    cond = manual_cast(cond, flow.dtype)
    last = len(flow.blocks) - 1 if with_output else max(layers)
    outs = {}
    for i, block in enumerate(flow.blocks[: last + 1]):
        h = block(h, t_emb, cond, flow.rope_phases)
        if i in layers:
            outs[i] = h
    out = None
    if with_output:
        h = manual_cast(h, x.dtype)
        h = F.layer_norm(h, h.shape[-1:])
        h = flow.out_layer(h)
        out = h.permute(0, 2, 1).view(h.shape[0], h.shape[2], *[flow.resolution] * 3).contiguous()
    return [outs[i] for i in layers], out


def decoder_features(decoder, z: torch.Tensor):
    """Returns (features [B,32,64,64,64] float32, logits [B,1,64,64,64]); bit-identical logits to decoder(z)."""
    h = decoder.input_layer(z)
    h = h.type(decoder.dtype)
    h = decoder.middle_block(h)
    for block in decoder.blocks:
        h = block(h)
    feats = h.type(z.dtype)
    logits = decoder.out_layer(feats)
    return (feats if feats.dtype == torch.float64 else feats.float()), logits
