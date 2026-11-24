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


# ---------------------------------------------------------------------------------------------------- pipeline: model files
META_JSON = 'v1net.json'          # written next to v1net.pt by train6: model kwargs + stage ('base' | 'int')
# solve calibration of a V1NetI model (simcode.solve.solve: box = half-width of the fringe-start box (px), mix_T = posterior
# temperature, prior_off = constant bias of the position prior (px)); the values of the m1809 SIMCODE models' calibration, prior_off 0:
# the network is not calibrated on gate scenes (no cal_sim of its own), so the solve's sigma is the posterior sd of the intensity-domain solve
DEFAULT_CAL = dict(box=1.5, mix_T=1.0, prior_off=[0.0, 0.0],
                   note='default solve calibration of a v1net model (box / mix_T of the m1809 models, prior_off 0)')


def load_model(weights, meta=None, dev='cuda'):
    """v1net.pt (+ its v1net.json: next to it, or the path `meta`) -> (net in eval mode, meta dict). Only a V1NetI (stage 'int', with the
    per-frame intensities) can feed the pattern step: a base V1Net (stage 'base') is refused."""
    import json, os
    from .model_i import V1NetI, V1NetP2
    if not meta:        # <weights stem>.json (v1net_p2.json for v1net_p2.pt), else the trainer's v1net.json next to the weights
        w = os.path.abspath(weights); stem = os.path.splitext(w)[0] + '.json'
        meta = stem if os.path.exists(stem) and not w.endswith('v1net.pt') else os.path.join(os.path.dirname(w), META_JSON)
    M = json.load(open(meta))
    if M.get('stage') == 'p2':       # pass 2: the intensity net with the illumination input (forward(images, illum))
        net = V1NetP2(**M['model']).to(dev)
        net.load_state_dict(torch.load(weights, map_location=dev)); net.eval()
        return net, M
    if M.get('stage') != 'int':
        raise ValueError(f'{weights}: a V1Net without the intensity branch (stage {M.get("stage")!r}) cannot feed the pattern estimation '
                         '/ solve; use a V1NetI (stage 2, train6 stage "int")')
    net = V1NetI(**M['model']).to(dev)
    net.load_state_dict(torch.load(weights, map_location=dev)); net.eval()
    return net, M


@torch.no_grad()
def window_rows(out, raw_th=0.1, p_min=0.3):
    """out [B, 1, 1 + 2 n, H, W] (V1NetI output: p, mu(x, y, z, bg, N, N_0..N_5), sigma(same)) -> dict of numpy / torch arrays per
    detection: b (window index in the batch), ix, iy (the pixel of the maximum), p (aggregated, >= p_min), mu / sigma columns
    x, y, z, bg, N and Ni [n, 6], sNi [n, 6] (tensors, on the output's device)."""
    o = out[:, 0]
    n = (o.shape[1] - 1)//2
    pa = aggregate_p(o[:, 0], raw_th)
    b, iy, ix = torch.nonzero((pa > raw_th) & (pa >= p_min), as_tuple=True)
    g = lambda c: o[b, c, iy, ix].float()
    names = ['x', 'y', 'z', 'bg', 'N']
    r = dict(b=b, iy=iy, ix=ix, p=pa[b, iy, ix])
    for i, nm in enumerate(names):
        r[nm] = g(1 + i); r['s' + nm] = g(1 + n + i)
    r['Ni'] = torch.stack([g(1 + len(names) + i) for i in range(n - len(names))], 1)
    r['sNi'] = torch.stack([g(1 + n + len(names) + i) for i in range(n - len(names))], 1)
    return r
