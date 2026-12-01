"""Convert Meta's dinov3_vitl16_pretrain_lvd1689m checkpoint to HF DINOv3ViTModel format
(equivalent to facebook/dinov3-vitl16-pretrain-lvd1689m, which is gated on the Hub).

Handoff copy of the converter that produced the conditioning model of every OPERA-Flow run (original sha256 edcad23c...,
src/opera_flow/config.py COND_LOCAL_CONVERSION). Only change: the dinov3 repo of the final numerical check is an argument
instead of a cluster path. Usage:
    python convert_dinov3_vitl16_to_hf.py dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth OUT_DIR [DINOV3_REPO]
The original conversion (transformers 4.57.6, torch 2.6.0) produced model.safetensors sha256 dcb2e451... and config.json
sha256 961f161b...; a re-run is expected to reproduce them but that has not been re-tested. run_combined.sh check compares
both, and the pipeline refuses a conditioning model with other hashes."""
import os, sys, torch
from transformers import DINOv3ViTConfig, DINOv3ViTModel

src, dst = sys.argv[1], sys.argv[2]
sd = torch.load(src, map_location='cpu')

cfg = DINOv3ViTConfig(
    patch_size=16, hidden_size=1024, intermediate_size=4096, num_hidden_layers=24,
    num_attention_heads=16, hidden_act='gelu', layer_norm_eps=1e-5, rope_theta=100.0,
    image_size=224, query_bias=True, key_bias=False, value_bias=True, proj_bias=True,
    mlp_bias=True, layerscale_value=1e-5, drop_path_rate=0.0, use_gated_mlp=False,
    num_register_tokens=4, pos_embed_rescale=2.0,
)
D = cfg.hidden_size
new = {
    'embeddings.cls_token': sd['cls_token'],
    'embeddings.register_tokens': sd['storage_tokens'],
    'embeddings.mask_token': sd['mask_token'].reshape(1, 1, D),
    'embeddings.patch_embeddings.weight': sd['patch_embed.proj.weight'],
    'embeddings.patch_embeddings.bias': sd['patch_embed.proj.bias'],
    'norm.weight': sd['norm.weight'],
    'norm.bias': sd['norm.bias'],
}
for i in range(cfg.num_hidden_layers):
    p, q = f'blocks.{i}.', f'layer.{i}.'
    qkv_w, qkv_b = sd[p + 'attn.qkv.weight'], sd[p + 'attn.qkv.bias']
    bias_mask = sd[p + 'attn.qkv.bias_mask']
    assert not bias_mask[D:2 * D].any(), 'expected masked k bias'
    new[q + 'attention.q_proj.weight'] = qkv_w[:D]
    new[q + 'attention.q_proj.bias'] = qkv_b[:D]
    new[q + 'attention.k_proj.weight'] = qkv_w[D:2 * D]
    new[q + 'attention.v_proj.weight'] = qkv_w[2 * D:]
    new[q + 'attention.v_proj.bias'] = qkv_b[2 * D:]
    new[q + 'attention.o_proj.weight'] = sd[p + 'attn.proj.weight']
    new[q + 'attention.o_proj.bias'] = sd[p + 'attn.proj.bias']
    new[q + 'layer_scale1.lambda1'] = sd[p + 'ls1.gamma']
    new[q + 'layer_scale2.lambda1'] = sd[p + 'ls2.gamma']
    for n in ('norm1', 'norm2'):
        for t in ('weight', 'bias'):
            new[f'{q}{n}.{t}'] = sd[f'{p}{n}.{t}']
    new[q + 'mlp.up_proj.weight'] = sd[p + 'mlp.fc1.weight']
    new[q + 'mlp.up_proj.bias'] = sd[p + 'mlp.fc1.bias']
    new[q + 'mlp.down_proj.weight'] = sd[p + 'mlp.fc2.weight']
    new[q + 'mlp.down_proj.bias'] = sd[p + 'mlp.fc2.bias']

model = DINOv3ViTModel(cfg)
missing, unexpected = model.load_state_dict(new, strict=False)
assert not unexpected, unexpected
assert all(k.endswith('inv_freq') for k in missing), missing
model.save_pretrained(dst, safe_serialization=True)
print('saved to', dst)

# --- numerical check against Meta reference implementation ---
repo = sys.argv[3] if len(sys.argv) > 3 else os.environ.get('DINOV3_REPO')
if not repo:
    sys.exit('no DINOV3_REPO: numerical check skipped')
sys.path.insert(0, repo)
ref = torch.hub.load(repo, 'dinov3_vitl16', source='local', weights=src)
ref.eval(); model.eval()
torch.manual_seed(0)
x = torch.randn(1, 3, 512, 512)
with torch.no_grad():
    r = ref.forward_features(x)
    ref_patch = r['x_norm_patchtokens']; ref_cls = r['x_norm_clstoken']
    h = model(pixel_values=x).last_hidden_state
    hf_cls, hf_patch = h[:, 0], h[:, 1 + cfg.num_register_tokens:]
print('cls   max abs diff', (ref_cls - hf_cls).abs().max().item())
print('patch max abs diff', (ref_patch - hf_patch).abs().max().item(), 'ref scale', ref_patch.abs().mean().item())
