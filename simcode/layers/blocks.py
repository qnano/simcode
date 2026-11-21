"""Shared network building blocks: residual conv block, photon normalisation of the network inputs, patch extraction."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch, dil=1):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=dil, dilation=dil)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.n = nn.GroupNorm(8, ch)

    def forward(self, x):
        return x + self.c2(F.gelu(self.n(self.c1(F.gelu(x)))))


def norm_photons(x, scale=30.0):
    """input normalisation of the detector and the emitter network: sign(x) log1p(|x| / scale) on photons"""
    return torch.sign(x) * torch.log1p(x.abs() / scale)


def extract_patches(x, b, iy, ix, P=21):
    """x [B,C,H,W] -> patches [N,C,P,P] centred on (iy, ix), zero padded. P default 21 = the emitter network's patch
    (simcode.emitter.model.PP)."""
    h = P // 2
    xp = F.pad(x, (h, h, h, h))
    o = torch.arange(P, device=x.device)
    yy = (iy[:, None] + o[None])[:, :, None].expand(-1, P, P)
    xx = (ix[:, None] + o[None])[:, None, :].expand(-1, P, P)
    return xp[b[:, None, None], :, yy, xx].permute(0, 3, 1, 2)


def gather_patches(bufP, rows, iy, ix, P=21):
    """bufP [N0, C, H + P - 1, W + P - 1] zero-padded by P // 2; rows [n] (index into N0) or [n, C'] (per-channel rows,
    e.g. frames s0 + t) -> [n, C', P, P]; = layers.blocks.extract_patches on the unpadded buffer"""
    o = torch.arange(P, device=bufP.device)
    yy = (iy[:, None] + o[None])[:, None, :, None]
    xx = (ix[:, None] + o[None])[:, None, None, :]
    if rows.dim() == 1:
        C = bufP.shape[1]
        return bufP[rows[:, None, None, None], torch.arange(C, device=bufP.device)[None, :, None, None], yy, xx]
    return bufP[rows[:, :, None, None], 0, yy, xx]
