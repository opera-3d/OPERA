"""Input-view context of the texture guidance: crop, masks, camera-source depth / fov and the display-RGB photo.

The photo is cropped to the pipeline's square crop box of the full input image and resized to the render resolution exactly
like the render (same crop), so render pixel (r, c) and photo pixel (r, c) see the same image position.

Camera source (`cam_source`): the fov and the depth that drive the camera fit are read from
<data>/<name>/<CAMERA_SUBDIR[cam_source]>/input_<view>.npz (depth (H, W) float16, fov_x_deg, mask; full-image pixel frame), written by
scripts/camera_precompute.py:  'moge' -> moge/ (MoGe-2),  'vggt' -> vggt/ (VGGT-object).  `None` = no fov / depth (the caller passes
`fov`; used by evaluation proxies that know the camera).
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

from pfs.geometry import crop_ray_dirs

CAMERA_SUBDIR = {'moge': 'moge', 'vggt': 'vggt'}


def camera_npz_path(data_dir, name, view, cam_source):
    return os.path.join(data_dir, name, CAMERA_SUBDIR[cam_source], f'input_{view:03d}.npz')


def crop_resize(img, box, res, mode='area', fill=0.0):
    """img (C, H, W) tensor; box in full-image pixels (may extend past the border: padded with `fill`) -> (C, res, res)."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    _, H, W = img.shape
    pad = max(0, -x0, -y0, x1 - W, y1 - H) + 1
    big = F.pad(img[None], (pad, pad, pad, pad), value=fill)
    c = big[:, :, y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    return F.interpolate(c, size=(res, res), mode=mode)[0]


def use_mask(alpha, surf_mask, erode=1):
    """Pixels where the energy is evaluated: rendered surface mask AND input alpha > 0.9, eroded by `erode` pixels."""
    m = (surf_mask & (alpha > 0.9)).float()
    if erode > 0:
        m = -F.max_pool2d(-m[None, None], 2 * erode + 1, 1, erode)[0, 0]
    return m > 0.5


class InputContext:
    """Everything derived from one input view. Tensors on cuda.

    cam_source 'moge' | 'vggt': the camera-source npz MUST exist (no fallback to the other source or to the silhouette alone).
    """

    def __init__(self, data_dir, name, view, image, box, res, cam_source='moge', fov=None, cam_res=96):
        assert cam_source in (None, *CAMERA_SUBDIR), f'cam_source {cam_source!r}: expected one of {list(CAMERA_SUBDIR)}'
        dev = 'cuda'
        W, H = image.size
        self.full_size, self.crop_box, self.res = (W, H), box, res
        rgba = torch.from_numpy(np.asarray(image.convert('RGBA')).astype(np.float32) / 255).to(dev).permute(2, 0, 1)
        self.alpha_full = rgba[3]
        # camera-fit inputs
        a96 = crop_resize(rgba[3:4], box, cam_res)[0]
        self.mask96 = (a96 > 0.5).float()
        self.mask128 = crop_resize(rgba[3:4], box, 128)[0] > 0.5
        self.cam_source = cam_source
        self.fov_source, self.depth96 = None, None
        if cam_source is not None:
            path = camera_npz_path(data_dir, name, view, cam_source)
            if not os.path.isfile(path):
                raise FileNotFoundError(f'camera source {cam_source!r}: {path} missing (scripts/camera_precompute.py --source {cam_source})')
            d = np.load(path)
            self.fov_source = float(d['fov_x_deg'])
            dep = torch.from_numpy(d['depth'].astype(np.float32)).to(dev)
            dep[rgba[3] < 0.5] = float('nan')
            self.depth96 = crop_resize(dep[None], box, cam_res, mode='nearest', fill=float('nan'))[0]
        self.fov = fov if fov is not None else self.fov_source
        assert self.fov is not None, 'no fov: cam_source None and no fov given'
        self.dirs96 = crop_ray_dirs(self.fov, (W, H), box, cam_res, dev)
        # render-resolution photo (display RGB, alpha-unpremultiplied)
        a = crop_resize(rgba[3:4], box, res)[0]
        self.alpha = a
        rgb = crop_resize(rgba[:3] * rgba[3:4], box, res) / a.clamp_min(1e-3)
        self.rgb = rgb.permute(1, 2, 0).clamp(0, 1)

    def use_mask(self, surf_mask, erode=1):
        """Pixels where the loss is evaluated: rendered mask AND input alpha, eroded."""
        return use_mask(self.alpha, surf_mask, erode)
