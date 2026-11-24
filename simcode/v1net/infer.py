"""Rows from V1Net outputs: the DECODE spatial-integration post-processing (non-maximum suppression in 3 x 3, p summed over the
cross neighbourhood and clamped to 1, rows where that exceeds raw_th, parameters of the maximum pixel), so that the two networks are
compared with the same detection rule."""
import numpy as np
import torch
import torch.nn.functional as F


def aggregate_p(p, raw_th, split_th=0.6):
    """p [B, H, W] -> aggregated p [B, H, W] (DECODE SpatialIntegration._nms, norm_sum)."""
    clip = torch.where(p > raw_th, p, torch.zeros_like(p))[:, None]
    mask1 = torch.eq(p[:, None], F.max_pool2d(clip, 3, 1, padding=1)).float()
    filt = torch.tensor([[0., 1., 0.], [1., 1., 1.], [0., 1., 0.]], device=p.device)[None, None]
    conv = F.conv2d(p[:, None], filt, padding=1)
    mask2 = (p*(1 - mask1[:, 0]) > split_th).float()[:, None]
    return torch.clamp(mask1*conv + mask2*conv, 0., 1.)[:, 0]


@torch.no_grad()
def rows(out, raw_th=0.5):
    """out [B, 1, 11, H, W] (V1Net output, 3D) -> dict of numpy arrays: frame (index in the batch), x, y (px, centre = integer),
    z (um), N (photoelectrons), bg, sx, sy, sz (um), sN, sbg, p (aggregated)."""
    o = out[:, 0]
    pa = aggregate_p(o[:, 0], raw_th)
    b, y, x = torch.nonzero(pa > raw_th, as_tuple=True)
    g = lambda c: o[b, c, y, x].float().cpu().numpy()
    names = ['x', 'y', 'z', 'bg', 'N']
    r = dict(frame=b.cpu().numpy(), p=pa[b, y, x].cpu().numpy())
    n = len(names)
    for i, nm in enumerate(names):
        r[nm] = g(1 + i)
        r['s' + nm] = g(1 + n + i)
    return r
