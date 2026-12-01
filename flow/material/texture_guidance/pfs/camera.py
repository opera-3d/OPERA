"""Camera of the input view in the output frame of a generated mesh, and nvdiffrast rasterization in that camera.

Conventions as pfs/geometry.py: output frame Z up, unit box [-0.5, 0.5]^3; camera c2w columns
(right, up, back) (Blender/OpenGL axes, -Z forward); the image plane is the pipeline's square crop of the full
input image (crop_box in full-image pixels, horizontal fov of the full image).

fit_mesh_camera: coarse (yaw, pitch, distance) grid on the mesh vertices with geometry.fit_camera (silhouette IoU,
near-ties re-ranked by correlation with the depth of the camera source: MoGe-2 or VGGT-object), then a local coordinate search on silhouette IoU of the
rasterized mesh over (yaw, pitch, log distance, two lateral shifts of the look-at point).
The camera is always fitted from the input image (silhouette + depth of the selected camera source); no GT camera exists here.
"""
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pfs.geometry import fit_camera, look_at_c2w  # noqa: E402

CHUNK = 8_000_000  # nvdiffrast fails above 2^24 triangles (see README); rasterize face chunks, keep the nearest


def cam_clip(verts, cam, fov_deg, full_size, crop_box, near=0.05, far=20.0):
    """Clip-space coordinates (1, V, 4) of verts (V, 3) for the crop of the full image seen by cam {eye, R}."""
    W, H = full_size
    x0, y0, x1, y1 = crop_box
    tan = math.tan(math.radians(fov_deg) / 2)
    pc = (verts - cam['eye']) @ cam['R']                      # R^T (p - eye), row form
    X, Y, Zd = pc[:, 0], pc[:, 1], -pc[:, 2]
    zs = Zd.clamp_min(1e-6)
    ndc_x = (W / tan) / (x1 - x0) * X / zs + (2 * (W / 2 - x0) / (x1 - x0) - 1)
    ndc_y = (W / tan) / (y1 - y0) * Y / zs - (2 * (H / 2 - y0) / (y1 - y0) - 1)   # up positive
    z = (Zd * (far + near) - 2 * far * near) / (far - near)
    return torch.stack([ndc_x * Zd, ndc_y * Zd, z, Zd], -1)[None].contiguous()


def rasterize(glctx, verts, faces, cam, fov_deg, full_size, crop_box, res, with_pos=False):
    """Nearest-surface rasterization at res x res (row 0 = top of the crop). Returns mask (res, res) bool and, with
    with_pos, also face id (res, res) long (-1 background) and surface position (res, res, 3)."""
    import nvdiffrast.torch as dr
    clip = cam_clip(verts, cam, fov_deg, full_size, crop_box)
    depth = torch.full((res, res), float('inf'), device=verts.device)
    tri_id = torch.full((res, res), -1, dtype=torch.long, device=verts.device)
    pos = torch.zeros(res, res, 3, device=verts.device)
    for s in range(0, len(faces), CHUNK):
        fc = faces[s:s + CHUNK].contiguous()
        rast, _ = dr.rasterize(glctx, clip, fc, (res, res))
        hit = rast[0, ..., 3] > 0
        d = torch.where(hit, rast[0, ..., 2], torch.full_like(rast[0, ..., 2], float('inf')))
        closer = hit & (d < depth)
        depth = torch.where(closer, d, depth)
        if with_pos:
            tri_id = torch.where(closer, rast[0, ..., 3].long() - 1 + s, tri_id)
            p = dr.interpolate(verts[None].contiguous(), rast, fc)[0][0]
            pos = torch.where(closer[..., None], p, pos)
    mask = torch.isfinite(depth).flip(0)
    if not with_pos:
        return mask
    return mask, tri_id.flip(0), pos.flip(0)


def mask_iou(a, b):
    return float((a & b).sum() / (a | b).sum().clamp_min(1))


def make_cam(target0, p):
    """p = (yaw_deg, pitch_deg, log_dist, ox, oy): camera on the sphere around target0, shifted laterally by (ox, oy)
    along its right/up axes (look direction unchanged)."""
    yaw, pitch = math.radians(p[0]), math.radians(p[1])
    back = torch.tensor([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)],
                        device=target0.device)
    eye = target0 + back * math.exp(p[2])
    R = look_at_c2w(eye, target0)
    shift = p[3] * R[:, 0] + p[4] * R[:, 1]
    return {'eye': eye + shift, 'R': R, 'target': target0 + shift}


def refine_camera(glctx, verts, faces, cam0, mask_ref, fov_deg, full_size, crop_box, res=128, max_evals=120):
    """Coordinate search on the silhouette IoU of the rasterized mesh. cam0 from fit_camera (look-at point =
    vertex bounding-box centre)."""
    target0 = cam0['target']
    p = [cam0['yaw'], cam0['pitch'], math.log(cam0['dist']), 0.0, 0.0]
    steps = [4.0, 4.0, 0.04, 0.02, 0.02]

    def score(q):
        return mask_iou(rasterize(glctx, verts, faces, make_cam(target0, q), fov_deg, full_size, crop_box, res),
                        mask_ref)

    best, evals = score(p), 1
    iou0 = best
    while evals < max_evals and max(steps[0], steps[2] * 100) > 0.4:
        improved = False
        for i in range(5):
            for sgn in (1, -1):
                q = list(p)
                q[i] += sgn * steps[i]
                s = score(q)
                evals += 1
                if s > best + 1e-4:
                    p, best, improved = q, s, True
                    break
        if not improved:
            steps = [s / 2 for s in steps]
    cam = make_cam(target0, p)
    cam.update({'yaw': p[0], 'pitch': p[1], 'dist': math.exp(p[2]), 'iou': best, 'iou_coarse_ref': iou0,
                'evals': evals, 'target0': target0, 'p': list(p)})
    return cam


def fit_mesh_camera(glctx, verts, faces, ctx, n_pts=60000):
    """ctx: dict(mask96 (96, 96) float, depth96 (96, 96) or None, dirs96, fov, full_size, crop_box, mask128 bool).
    Returns cam dict with iou (128 px rasterized silhouette), depth_corr of the coarse stage, coarse_iou."""
    step = max(1, len(verts) // n_pts)
    pts = verts[::step]
    depth_ctx = None
    if ctx.depth96 is not None:
        idx = ((pts + 0.5) * 64).floor().long().clamp(0, 63)
        prob = torch.zeros(64, 64, 64, device=verts.device)
        prob[idx[:, 0], idx[:, 1], idx[:, 2]] = 1.0
        depth_ctx = (prob, ctx.depth96, ctx.dirs96)
    coarse = fit_camera(pts, ctx.mask96, ctx.fov, ctx.full_size, ctx.crop_box, depth_ctx=depth_ctx)
    cam = refine_camera(glctx, verts, faces, coarse, ctx.mask128, ctx.fov, ctx.full_size, ctx.crop_box)
    cam['coarse_iou'] = coarse['iou']
    cam['depth_corr'] = coarse.get('depth_corr')
    return cam
