"""Camera and ray geometry used by the texture guidance (extract of opera3d/guidance/ss_guidance.py: the functions are
unchanged; the SS-stage sampler and losses of that module are not part of the texture method).

Frames: occupancy index [x, y, z] of a 64^3 grid covers [-0.5, 0.5]^3 in the Z-up object frame. Cameras: Blender/OpenGL
axes (-Z forward, +Y up); c2w columns (right, up, back). Rays cover the pipeline's square crop of the full input image
with the full-image horizontal fov.
"""
import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- cameras and rays

def look_at_c2w(eye, target):
    """(..., 3) eye/target -> (..., 3, 3) rotation with columns (right, up, back), world up +Z."""
    back = F.normalize(eye - target, dim=-1)
    up_w = torch.tensor([0.0, 0.0, 1.0], device=eye.device).expand_as(back)
    right = F.normalize(torch.cross(up_w, back, dim=-1), dim=-1)
    up = torch.cross(back, right, dim=-1)
    return torch.stack([right, up, back], dim=-1)


def crop_ray_dirs(fov_deg, full_size, crop_box, res, device):
    """Camera-space unit ray directions (res, res, 3) through pixel centres of the crop box of the full image.
    Row 0 is the top of the crop."""
    W, H = full_size
    tan = math.tan(math.radians(fov_deg) / 2)
    x0, y0, x1, y1 = crop_box
    u = x0 + (torch.arange(res, device=device) + 0.5) / res * (x1 - x0)
    v = y0 + (torch.arange(res, device=device) + 0.5) / res * (y1 - y0)
    vv, uu = torch.meshgrid(v, u, indexing='ij')
    x = (uu - W / 2) / (W / 2) * tan
    y = -(vv - H / 2) / (W / 2) * tan  # square pixels; fov is horizontal
    return F.normalize(torch.stack([x, y, -torch.ones_like(x)], -1), dim=-1)


def project_points(points, eye, R, fov_deg, full_size, crop_box, res):
    """points (P, 3); eye (C, 3); R (C, 3, 3) -> crop pixel coords (C, P, 2) as (col, row), and in-front mask."""
    W, _ = full_size
    tan = math.tan(math.radians(fov_deg) / 2)
    pc = torch.einsum('cji,cpj->cpi', R, points[None] - eye[:, None])  # world -> camera: R^T (p - eye)
    z = -pc[..., 2]
    x = pc[..., 0] / z.clamp_min(1e-6) / tan * (W / 2) + W / 2
    y = -pc[..., 1] / z.clamp_min(1e-6) / tan * (W / 2) + full_size[1] / 2
    x0, y0, x1, y1 = crop_box
    col = (x - x0) / (x1 - x0) * res
    row = (y - y0) / (y1 - y0) * res
    return torch.stack([col, row], -1), z > 0


# ---------------------------------------------------------------- differentiable rendering

def render_occupancy(prob, eye, R, dirs_cam, n_samples=96, kappa=200.0):
    """Volume-render an occupancy probability grid prob (64, 64, 64), index [x, y, z] over [-0.5, 0.5]^3.
    Returns soft silhouette (res, res) and expected z-depth (res, res) along the camera's -Z axis."""
    res = dirs_cam.shape[0]
    dirs = dirs_cam.reshape(-1, 3) @ R.T                                 # world directions
    dist = eye.norm()
    t = torch.linspace(max(dist.item() - 0.9, 0.05), dist.item() + 0.9, n_samples, device=prob.device)
    pts = eye[None, None] + dirs[:, None] * t[None, :, None]            # (N, S, 3)
    # grid_sample: grid[..., 0] indexes the last volume dim (z), [..., 1] y, [..., 2] x
    grid = (pts * 2).flip(-1)[None, None]                               # (1, 1, N, S, 3)
    p = F.grid_sample(prob[None, None], grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    p = p[0, 0, 0]                                                      # (N, S)
    delta = (t[1] - t[0])
    alpha = 1 - torch.exp(-kappa * p * delta)
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha[:, :-1] + 1e-7], 1), 1)
    w = alpha * trans
    sil = w.sum(1)
    depth_t = (w * t[None]).sum(1) / sil.clamp_min(1e-6)
    depth_z = depth_t * (-dirs_cam.reshape(-1, 3)[:, 2])
    return sil.reshape(res, res), depth_z.reshape(res, res)


# ---------------------------------------------------------------- camera fit

def fit_camera(occ_points, mask, fov_deg, full_size, crop_box, yaws=range(0, 360, 10),
               pitches=range(-20, 71, 10), dists=None, splat_res=64, depth_ctx=None, margin=0.03, max_candidates=8):
    """Grid search of (yaw, pitch, distance) maximizing silhouette IoU between splatted occupied voxel centres and
    the input mask in the crop frame. With depth_ctx = (occupancy prob, reference depth, crop ray dirs), near-best
    candidates are re-ranked by depth correlation. Returns dict(eye, R, target, yaw, pitch, dist, iou, ...)."""
    device = occ_points.device
    target = (occ_points.min(0).values + occ_points.max(0).values) / 2
    if dists is None:
        dists = torch.exp(torch.linspace(math.log(1.2), math.log(8.0), 24, device=device))
    ya, pi, di = torch.meshgrid(torch.tensor(list(yaws), device=device, dtype=torch.float32).deg2rad(),
                                torch.tensor(list(pitches), device=device, dtype=torch.float32).deg2rad(),
                                dists, indexing='ij')
    ya, pi, di = ya.flatten(), pi.flatten(), di.flatten()
    back = torch.stack([ya.cos() * pi.cos(), ya.sin() * pi.cos(), pi.sin()], -1)
    eye = target + back * di[:, None]
    R = look_at_c2w(eye, target.expand_as(eye))
    m = F.interpolate(mask[None, None].float(), size=(splat_res, splat_res), mode='area')[0, 0] > 0.5
    ious = []
    for s in range(0, len(eye), 1024):
        uv, front = project_points(occ_points, eye[s:s + 1024], R[s:s + 1024], fov_deg, full_size, crop_box,
                                   splat_res)
        col, row = uv[..., 0].floor().long(), uv[..., 1].floor().long()
        ok = front & (col >= 0) & (col < splat_res) & (row >= 0) & (row < splat_res)
        C = len(col)
        img = torch.zeros(C, splat_res * splat_res, device=device)
        idx = (row.clamp(0, splat_res - 1) * splat_res + col.clamp(0, splat_res - 1))
        img.scatter_add_(1, idx, ok.float())
        img = img.reshape(C, 1, splat_res, splat_res) > 0
        img = F.max_pool2d(img.float(), 3, 1, 1)[:, 0] > 0  # close gaps between splatted voxel centres
        outside = (~ok & front).sum(1) > 0.02 * occ_points.shape[0]  # structure leaving the crop: poor fit
        inter = (img & m).flatten(1).sum(1).float()
        union = (img | m).flatten(1).sum(1).float()
        ious.append(torch.where(outside, torch.zeros_like(inter), inter / union.clamp_min(1)))
    iou = torch.cat(ious)
    pick = lambda k: {'eye': eye[k], 'R': R[k], 'target': target, 'yaw': float(ya[k].rad2deg()),
                      'pitch': float(pi[k].rad2deg()), 'dist': float(di[k]), 'iou': float(iou[k])}
    best = pick(int(iou.argmax()))
    if depth_ctx is None:
        return best
    # Silhouettes of near-symmetric objects fit front and back views equally well; among candidates within
    # `margin` IoU of the best (one per yaw), take the one whose rendered depth correlates best with the reference.
    prob, depth_ref, dirs = depth_ctx
    cand = torch.nonzero(iou >= iou.max() - margin)[:, 0]
    per_yaw = {}
    for k in cand[iou[cand].argsort(descending=True)].tolist():
        per_yaw.setdefault(round(float(ya[k].rad2deg())), k)
    best['depth_corr'] = None
    scored = []
    for k in list(per_yaw.values())[:max_candidates]:
        sil, d = render_occupancy(prob, eye[k], R[k], dirs, n_samples=64)
        valid = (sil > 0.5) & torch.isfinite(depth_ref)
        if valid.sum() < 32:
            continue
        a, b = d[valid], depth_ref[valid]
        corr = float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std()).clamp_min(1e-8))
        scored.append((corr, k))
    if scored:
        corr, k = max(scored)
        best = pick(k)
        best['depth_corr'] = corr
        best['n_candidates'] = len(scored)
    return best
