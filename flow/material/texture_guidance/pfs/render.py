"""Differentiable attribute rendering for a fixed mesh: the PBR voxel attributes (decoder output, (N, 6) at sparse
voxel coords) are sampled at the surface points seen by a fixed camera.

The raster (visible surface point per pixel) and the trilinear neighbour indices/weights depend only on the mesh,
the camera and the voxel coordinates, so they are computed once per item; each guidance step only gathers
attrs[idx] * w, which is differentiable w.r.t. the attributes.

Sampling convention (as o_voxel.postprocess.to_glb baking): voxel i has its centre at origin + (i + 0.5) * voxel_size,
trilinear interpolation between the 8 surrounding centres; corners that carry no voxel are dropped and the weights
renormalized. Pixels with no voxel among the 8 corners are invalid.
"""
import torch

from pfs.camera import rasterize


class VoxelField:
    def __init__(self, coords, res):
        """coords (N, 3) int voxel indices (x, y, z) of a res^3 grid over [-0.5, 0.5]^3."""
        self.res = res
        c = coords.long()
        keys = (c[:, 0] * res + c[:, 1]) * res + c[:, 2]
        self.keys, self.order = keys.sort()

    def lookup(self, ijk):
        """ijk (..., 3) long -> (index into the coords list, found mask)."""
        inb = ((ijk >= 0) & (ijk < self.res)).all(-1)
        q = (ijk[..., 0] * self.res + ijk[..., 1]) * self.res + ijk[..., 2]
        pos = torch.searchsorted(self.keys, q.reshape(-1)).clamp_max(len(self.keys) - 1).reshape(q.shape)
        found = inb & (self.keys[pos] == q)
        return self.order[pos], found

    def neighbours(self, pos):
        """pos (P, 3) in [-0.5, 0.5]^3 -> idx (P, 8) long, w (P, 8) float (rows of valid pixels sum to 1; 0 if none)."""
        u = (pos + 0.5) * self.res - 0.5
        i0 = u.floor()
        f = u - i0
        i0 = i0.long()
        idx, ws = [], []
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    off = torch.tensor([dx, dy, dz], device=pos.device)
                    w = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) *
                         (f[:, 2] if dz else 1 - f[:, 2]))
                    i, ok = self.lookup(i0 + off)
                    idx.append(i)
                    ws.append(w * ok)
        idx, w = torch.stack(idx, 1), torch.stack(ws, 1)
        return idx, w / w.sum(1, keepdim=True).clamp_min(1e-8), w.sum(1) > 1e-6


class SurfaceSampler:
    """Visible surface of `verts/faces` in camera `cam` at res x res (crop frame) and the voxel neighbourhoods of
    its points. self.pix: (P,) flat pixel indices of the pixels with a valid neighbourhood."""

    def __init__(self, glctx, verts, faces, cam, fov, full_size, crop_box, res, coords, voxel_res):
        mask, tri, pos = rasterize(glctx, verts, faces, cam, fov, full_size, crop_box, res, with_pos=True)
        self.res = res
        field = VoxelField(coords, voxel_res)
        flat = mask.reshape(-1).nonzero()[:, 0]
        idx, w, ok = field.neighbours(pos.reshape(-1, 3)[flat])
        self.pix = flat[ok]
        self.idx, self.w = idx[ok], w[ok]
        self.mask = torch.zeros(res * res, dtype=torch.bool, device=verts.device)
        self.mask[self.pix] = True
        self.mask = self.mask.reshape(res, res)
        self.n_mesh_pixels = int(mask.sum())

    def sample(self, attrs):
        """attrs (N, C) -> (P, C) attributes at the visible surface points."""
        return (attrs[self.idx] * self.w[..., None]).sum(1)

    def image(self, vals, fill=1.0):
        """vals (P, C) -> (res, res, C) image, `fill` where there is no surface."""
        out = torch.full((self.res * self.res, vals.shape[1]), fill, device=vals.device, dtype=vals.dtype)
        out[self.pix] = vals
        return out.reshape(self.res, self.res, -1)
