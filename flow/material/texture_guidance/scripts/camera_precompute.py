"""Camera sources of the texture guidance: per-object z-depth and horizontal fov of the input view, cached as npz.

    --source moge  : MoGe-2 (Ruicheng/moge-2-vitl-normal) on the RGBA input composited on white  ->  <data>/<oid>/moge/input_000.npz
    --source vggt  : VGGT-object (Stable-X/vggt-object-v0-1), single image (B = 1, S = 1), ReconViaGen preprocessing (alpha crop on
                     black, padding 1.1, resize 518). Crop-frame outputs are mapped back to the full image through the exact inverse
                     of that affine (full = scale * crop + trans in normalised coordinates, so the crop covers the fraction scale_x of the full width):
                     fov_full = 2 atan(tan(fov_crop / 2) / scale_x), depth resampled bilinearly, inf outside the crop.
                                                                                           ->  <data>/<oid>/vggt/input_000.npz

Both files hold depth (H, W) float16 (inf where invalid), fov_x_deg (horizontal fov of the FULL image) and mask (H, W) bool in the
full-image pixel frame; pfs.run `--cam_source moge|vggt` reads the matching directory. The camera fit uses only the correlation of the
depth with the mesh, so the arbitrary scale of the VGGT depth is irrelevant. Objects are the sub-directories of --data that contain a
`done` marker and `transforms_input.json` (scripts/build_dev32.py layout), optionally restricted by --uids_file. Resumable (existing npz
are skipped; writes are atomic).

moge 3.0 needs utils3d >= 1.x while TRELLIS.2 uses utils3d 0.0.2: run --source moge with the newer utils3d first on the path
(PYTHONPATH=<dir with utils3d >= 1.x>). --source vggt needs the ReconViaGen clone (vendored vggt package, wheels/vggt) and the
VGGT-object snapshot directory (--reconviagen-root / --vggt-ckpt-dir, or env RECONVIAGEN_ROOT / VGGT_CKPT_DIR).

    python camera_precompute.py --source moge --data <data> [--uids_file F]
    python camera_precompute.py --source vggt --data <data> [--uids_file F]
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'src'))   # opera_flow.gtlayout.vggt_tokens
from opera_flow.gtlayout.vggt_tokens import PAD  # noqa: E402  (padding of the preprocessing)
SUBDIR = {'moge': 'moge', 'vggt': 'vggt'}
RES = 518


def crop_affine(alpha518):
    """(scale, trans) of ReconViaGen prepare_batch_images for one 518 x 518 mask, normalized coordinates."""
    ys, xs = np.nonzero(alpha518 > 0.5)
    H = W = RES
    if len(ys) == 0:
        y0, x0, y1, x1 = 0.0, 0.0, H - 1.0, W - 1.0
    else:
        y0, x0, y1, x1 = float(ys.min()), float(xs.min()), float(ys.max()), float(xs.max())
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    side = max(y1 - y0, x1 - x0) * PAD
    y0n, y1n = np.clip(cy - side / 2, 0, H - 1), np.clip(cy + side / 2, 0, H - 1)
    x0n, x1n = np.clip(cx - side / 2, 0, W - 1), np.clip(cx + side / 2, 0, W - 1)
    return {'scale_x': (x1n - x0n) / (W - 1), 'scale_y': (y1n - y0n) / (H - 1),
            'trans_x': (x0n + x1n - (W - 1)) / (W - 1), 'trans_y': (y0n + y1n - (H - 1)) / (H - 1)}


def fov_full_from_crop(fov_crop_rad: float, scale_x: float) -> float:
    """Horizontal fov (deg) of the FULL image from the fov of the crop. The crop spans the fraction scale_x of the full width
    (full = scale * crop + trans), so the full image is 1 / scale_x crop widths wide: tan(fov_full / 2) = tan(fov_crop / 2) / scale_x."""
    return math.degrees(2 * math.atan(math.tan(fov_crop_rad / 2) / scale_x))


def full_to_crop_coords(u, v, aff):
    """Normalised full-image coordinates (u, v) -> normalised crop-frame coordinates (inverse of full = scale * crop + trans)."""
    return (u - aff['trans_x']) / aff['scale_x'], (v - aff['trans_y']) / aff['scale_y']


def vggt_infer(model, rgba):
    """rgba uint8 (H, W, 4) -> (depth (H, W) float32 with inf outside the valid region, fov_x_deg of the full image)."""
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from opera_flow.gtlayout.vggt_tokens import prepare_view
    H, W = rgba.shape[:2]
    t = torch.from_numpy(np.ascontiguousarray(rgba)).float().permute(2, 0, 1)[None].cuda() / 255.0
    x = prepare_view(rgba).cuda()[None]                                        # (1, 1, 3, 518, 518)
    alpha518 = (F.interpolate(t[:, 3:4], RES, mode='nearest')[0, 0] > 0.5).float().cpu().numpy()
    aff = crop_affine(alpha518)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        pred = model(x)
    _, intr = pose_encoding_to_extri_intri(pred['pose_enc'].float(), (RES, RES))
    fx = float(intr[0, 0, 0, 0])
    fov_crop = 2 * math.atan(RES / 2 / fx)
    fov = fov_full_from_crop(fov_crop, aff['scale_x'])
    depth = pred['depth'][0, 0, :, :, 0].float()                               # (518, 518)
    # full-image pixel centres -> crop-frame normalized coordinates (inverse of the preprocessing affine)
    u = (torch.arange(W, device='cuda') + 0.5) / W * 2 - 1
    v = (torch.arange(H, device='cuda') + 0.5) / H * 2 - 1
    ox, oy = full_to_crop_coords(u, v, aff)
    inside = (oy.abs() <= 1)[:, None] & (ox.abs() <= 1)[None]
    grid = torch.stack(torch.meshgrid(ox, oy, indexing='xy'), -1)[None]
    d = F.grid_sample(depth[None, None], grid, mode='bilinear', align_corners=False)[0, 0]
    d = torch.where(inside & torch.isfinite(d) & (d > 0), d, torch.full_like(d, float('inf')))
    return d.cpu().numpy(), fov


def moge_infer(model, rgba):
    rgba = rgba.astype(np.float32) / 255
    rgb = rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:])
    with torch.no_grad():
        pred = model.infer(torch.from_numpy(rgb).permute(2, 0, 1).cuda())
    fx = float(pred['intrinsics'][0, 0])                                       # normalized by image width
    return pred['depth'].float().cpu().numpy(), math.degrees(2 * math.atan(0.5 / fx)), pred['mask'].cpu().numpy()


def objects(args):
    names = sorted(d for d in os.listdir(args.data) if os.path.isfile(os.path.join(args.data, d, 'done')))
    if args.uids_file:
        keep = {l.strip() for l in open(args.uids_file) if l.strip()}
        names = [n for n in names if n in keep]
    return names[:args.limit] if args.limit else names


def main(args):
    if args.source == 'moge':
        from moge.model.v2 import MoGeModel
        model = MoGeModel.from_pretrained('Ruicheng/moge-2-vitl-normal').eval().cuda()
    else:
        from opera_flow.gtlayout.vggt_tokens import load_vggt
        root, ckpt = args.reconviagen_root or os.environ.get('RECONVIAGEN_ROOT'), args.vggt_ckpt_dir or os.environ.get('VGGT_CKPT_DIR')
        if not (root and ckpt):
            raise SystemExit('--source vggt needs --reconviagen-root and --vggt-ckpt-dir (or RECONVIAGEN_ROOT / VGGT_CKPT_DIR)')
        model = load_vggt(root, ckpt)
    torch.cuda.reset_peak_memory_stats()
    t0, n = time.time(), 0
    for name in objects(args):
        frames = json.load(open(os.path.join(args.data, name, 'transforms_input.json')))['frames']
        os.makedirs(os.path.join(args.data, name, SUBDIR[args.source]), exist_ok=True)
        for k, frame in enumerate(frames):                                     # every input frame, as the camera fit reads input_<view>.npz
            out = os.path.join(args.data, name, SUBDIR[args.source], f'input_{k:03d}.npz')
            if os.path.isfile(out):
                continue
            rgba = np.asarray(Image.open(os.path.join(args.data, name, frame['file_path'])).convert('RGBA'))
            if args.source == 'moge':
                depth, fov, mask = moge_infer(model, rgba)
            else:
                depth, fov = vggt_infer(model, rgba)
                mask = np.isfinite(depth) & (rgba[..., 3] > 127)
                depth = np.where(mask, depth, np.inf)
            with open(out + '.tmp', 'wb') as f:                                # atomic: a preempted run never leaves a truncated file
                np.savez(f, depth=depth.astype(np.float16), fov_x_deg=fov, mask=mask)
            os.replace(out + '.tmp', out)
            n += 1
            print(f'[{args.source}] {name} {k}: fov {fov:.1f} (protocol {frame.get("fov_deg")}) '
                  f'peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB', flush=True)
    print(json.dumps({'source': args.source, 'n_new': n, 'seconds': time.time() - t0, 'gpu': torch.cuda.get_device_name(),
                      'peak_allocated_gb': torch.cuda.max_memory_allocated() / 2**30}), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', choices=list(SUBDIR), required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--uids_file', default=None, help='only these objects (one per line)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--reconviagen-root', default=None)
    ap.add_argument('--vggt-ckpt-dir', default=None)
    main(ap.parse_args())
