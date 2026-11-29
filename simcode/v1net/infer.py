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
def rows(out, raw_th=0.5, cov=None):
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
    if cov:
        from .covariance import xyz_factor
        sd = o[b, 1+n:4+n, y, x].float()
        L = xyz_factor(sd, o[b, -3:, y, x].float())
        r['cov_xyz'] = (L @ L.mT).cpu().numpy()
    return r


# ---------------------------------------------------------------------------------------------------- pipeline: model files
META_JSON = 'v1net.json'          # written next to v1net.pt by train6: model kwargs + stage ('base' | 'int')
# solve calibration of a V1NetI model (simcode.solve.solve: box = half-width of the fringe-start box (px), mix_T = posterior
# temperature, prior_off = constant bias of the position prior (px)); the values of the m1809 SIMCODE models' calibration, prior_off 0:
# the network is not calibrated on gate scenes (no cal_sim of its own), so the solve's sigma is the posterior sd of the intensity-domain solve
DEFAULT_CAL = dict(box=1.5, mix_T=1.0, prior_off=[0.0, 0.0],
                   note='default solve calibration of a v1net model (box / mix_T of the m1809 models, prior_off 0)')


def metadata_path(weights, meta=None):
    import os
    if not meta:        # <weights stem>.json (v1net_p2.json for v1net_p2.pt), else the trainer's v1net.json next to the weights
        w = os.path.abspath(weights); stem = os.path.splitext(w)[0] + '.json'
        meta = stem if os.path.exists(stem) and not w.endswith('v1net.pt') else os.path.join(os.path.dirname(w), META_JSON)
    return meta


def load_base(path, dev='cuda'):
    """the frozen detection network A of the trainers and read-outs: v1net.pt (+ v1net.json next to it) -> (A in eval mode, no
    gradients, its metadata)"""
    import json
    from pathlib import Path
    from .model import V1Net
    M = json.loads((Path(path).parent/META_JSON).read_text())
    A = V1Net(**M['model']).to(dev)
    A.load_state_dict(torch.load(path, map_location=dev)); A.eval()
    for p in A.parameters():
        p.requires_grad_(False)
    return A, M


def load_model(weights, meta=None, dev='cuda', allow_base=False):
    """v1net.pt (+ its v1net.json: next to it, or the path `meta`) -> (net in eval mode, meta dict). Only a V1NetI (stage 'int', with the
    per-frame intensities) can feed the pattern step: a base V1Net (stage 'base') is refused, unless allow_base (a front-end that
    takes the per-frame intensities from another read-out, processing/v1net_alt_front.py; the base's rows then have no Ni)."""
    import json, os
    from .model_i import V1NetI, V1NetP2
    M = json.load(open(metadata_path(weights, meta)))
    if M.get('stage') == 'p2':       # pass 2: the intensity net with the illumination input (forward(images, illum))
        net = V1NetP2(**M['model']).to(dev)
        net.load_state_dict(torch.load(weights, map_location=dev)); net.eval()
        return net, M
    if M.get('stage') == 'p2det':    # the pattern-aware detection network (forward(images, illum)); like a base V1Net: no Ni
        if not allow_base:
            raise ValueError(f'{weights}: a pattern-aware detection network (stage p2det) gives no per-frame intensities: only with '
                             'another intensity read-out (processing/v1net_alt_front.py)')
        from .model_d2 import V1NetD2
        net = V1NetD2(**M['model']).to(dev)
        net.load_state_dict(torch.load(weights, map_location=dev)); net.eval()
        return net, M
    if M.get('stage') == 'base' and allow_base:
        from .model import V1Net
        net = V1Net(**M['model']).to(dev)
        net.load_state_dict(torch.load(weights, map_location=dev)); net.eval()
        return net, M
    if M.get('stage') != 'int':
        raise ValueError(f'{weights}: a V1Net without the intensity branch (stage {M.get("stage")!r}) cannot feed the pattern estimation '
                         '/ solve; use a V1NetI (stage 2, train6 stage "int")')
    net = V1NetI(**M['model']).to(dev)
    net.load_state_dict(torch.load(weights, map_location=dev)); net.eval()
    return net, M


DEFAULT_RULE = 'merge'          # detection rule of pass 1 (simcode.v1net.decode_rules): the winner of the sim comparison (v1net_nms/RESULT.md)
DEFAULT_RULE_KW = dict(r0=0.6, k=1.0, cand_th=0.05)
PREVIOUS_RULE = 'v1'            # raw_th 0.05 + 3 x 3 aggregation (the rule of the first v1 port; select with rule='v1')


def parse_rule(spec):
    """None / '' -> the default; 'name' -> (name, {}) for the previous rules ('v1', 'decode') or the default parameters of the name;
    a json string / dict {'rule': name, ...kwargs} -> (name, kwargs)."""
    import json
    if not spec: return DEFAULT_RULE, dict(DEFAULT_RULE_KW)
    if isinstance(spec, str) and spec.lstrip().startswith('{'): spec = json.loads(spec)
    if isinstance(spec, dict):
        spec = dict(spec); return spec.pop('rule'), spec
    return (spec, dict(DEFAULT_RULE_KW) if spec == DEFAULT_RULE else {})


@torch.no_grad()
def window_rows(out, raw_th=0.1, p_min=0.3, rule=None, rule_kw=None, model=None, cov=None):
    """out [B, 1, 1 + 2 n, H, W] (V1NetI output: p, mu(x, y, z, bg, N, N_0..N_5), sigma(same)) -> dict of numpy / torch arrays per
    detection: b (window index in the batch), ix, iy (the pixel of the maximum / the cluster's seed), p (aggregated, >= p_min), mu / sigma
    columns x, y, z, bg, N and Ni [n, 6], sNi [n, 6] (tensors, on the output's device).
    rule: a name of decode_rules.detect ('v1' = raw_th (0.1) + 3 x 3 aggregation, the previous rule; 'merge', 'merge_soft', 'merge2',
    'decode'); None = DEFAULT_RULE with DEFAULT_RULE_KW; rule_kw overrides its keyword arguments. raw_th only belongs to 'v1'."""
    from . import decode_rules as DR
    rule, kw = rule, dict(rule_kw or {})
    if rule is None: rule, kw = DEFAULT_RULE, {**DEFAULT_RULE_KW, **kw}
    if rule == 'v1': kw.setdefault('raw_th', raw_th)
    G = DR.grid_from_v1net(out, model=model, cov=cov)
    if rule == 'v1':
        pa = DR.aggregate_p(G['p'], kw['raw_th'])
        r = DR._rows(G, pa, (pa > kw['raw_th']) & (pa >= p_min))
    else:
        r = DR.detect(G, rule, p_min=p_min, **kw)
    r['Ni'], r['sNi'] = r.pop('extra', None), r.pop('sextra', None)        # None for a base V1Net (no intensity branch)
    return r
