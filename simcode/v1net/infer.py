"""The detection network's files and rows: load_base (the frozen network of the trainers and read-outs), load_model (the pipeline's
network with its v1net.json), DEFAULT_CAL (the default solve calibration), the detection rule (parse_rule, window_rows: decode_rules,
default 'merge')."""
import torch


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


def parse_rule(spec):
    """None / '' -> the default; 'name' -> (name, {}) for 'decode' or the default parameters of the name;
    a json string / dict {'rule': name, ...kwargs} -> (name, kwargs)."""
    import json
    if not spec: return DEFAULT_RULE, dict(DEFAULT_RULE_KW)
    if isinstance(spec, str) and spec.lstrip().startswith('{'): spec = json.loads(spec)
    if isinstance(spec, dict):
        spec = dict(spec); return spec.pop('rule'), spec
    return (spec, dict(DEFAULT_RULE_KW) if spec == DEFAULT_RULE else {})


@torch.no_grad()
def window_rows(out, p_min=0.3, rule=None, rule_kw=None, model=None, cov=None):
    """out [B, 1, 1 + 2 n, H, W] (V1NetI output: p, mu(x, y, z, bg, N, N_0..N_5), sigma(same)) -> dict of numpy / torch arrays per
    detection: b (window index in the batch), ix, iy (the pixel of the maximum / the cluster's seed), p (aggregated, >= p_min), mu / sigma
    columns x, y, z, bg, N and Ni [n, 6], sNi [n, 6] (tensors, on the output's device).
    rule: a name of decode_rules.detect ('merge', 'decode'); None = DEFAULT_RULE with DEFAULT_RULE_KW; rule_kw overrides its keyword
    arguments."""
    from . import decode_rules as DR
    rule, kw = rule, dict(rule_kw or {})
    if rule is None: rule, kw = DEFAULT_RULE, {**DEFAULT_RULE_KW, **kw}
    G = DR.grid_from_v1net(out, model=model, cov=cov)
    r = DR.detect(G, rule, p_min=p_min, **kw)
    r['Ni'], r['sNi'] = r.pop('extra', None), r.pop('sextra', None)        # None for a base V1Net (no intensity branch)
    return r
