"""Detection rules: network per-pixel grid (p, mu, sigma) -> emitters. Pure torch (GPU), deterministic, no learned parts.

Grid G (dict of tensors, all [B, H, W]): p, x, y (px, absolute: pixel centre = integer), z (um), sx, sy, sz, N, sN, bg.
Every rule returns rows: dict b, iy, ix (the pixel that represents the emitter), p (>= p_min), x, y, z, sx, sy, sz, N, sN, bg; the
caller thresholds p (rule(...) takes p_min, a lower bound only: the final threshold is a free choice).

Rules
  merge      offset-aware merging (the pipeline's rule): every pixel with p > cand_th is a candidate with its own predicted (x, y, z). Candidates whose
                      predicted positions coincide (lateral distance <= sqrt(r0^2 + k^2 (s_i^2 + s_j^2)), z gate likewise, 5 x 5 pixel
                      neighbourhood) are one emitter: greedy in decreasing p, a seed takes all not yet taken candidates inside its gate.
                      p = sum of the cluster's p (clamped to 1), position / photons = p-weighted (or precision-weighted) mean;
                      sigma of the merged value = the same weighted mean of the members' sigmas (the members' predictions come from
                      the same pixels, i.e. fully correlated estimates: averaging them does not shrink the uncertainty).
                      Candidates with distinct predicted positions stay separate even in adjacent pixels.
  decode     DECODE's SpatialIntegration (3 x 3 non-maximum suppression, p summed over the cross neighbourhood, clamped to 1,
                      parameters of the maximum pixel) with raw_th 0.5, DECODE's native rule (for comparisons with DECODE).
The rules 'v1' (nms with raw_th 0.05), merge_soft and merge2 were removed (docs/DESIGN_HISTORY.md).
"""
import torch
import torch.nn.functional as F

EXTRA = ()


def layout(channels):
    """-> n parameters of a detection-network output with `channels` = 1 + 2 n channels (3D: 11 -> 5)."""
    return (int(channels) - 1)//2


def grid_from_output(out, model=None):
    """DetectorNet output [B, 1, 1 + 2 n, H, W] (p, mu x y z bg N, sigma ...; 3D) -> grid G."""
    o = out[:, 0]
    n = layout(o.shape[1])
    G = dict(p=o[:, 0])
    for i, nm in enumerate(['x', 'y', 'z', 'bg', 'N']):
        G[nm] = o[:, 1 + i]; G['s' + nm] = o[:, 1 + n + i]
    return G


def _shift(t, dy, dx, fill=0):
    """out[..., y, x] = t[..., y + dy, x + dx], `fill` outside."""
    H, W = t.shape[-2:]
    out = torch.full_like(t, fill)
    y0, y1, x0, x1 = max(0, -dy), min(H, H - dy), max(0, -dx), min(W, W - dx)
    if y1 > y0 and x1 > x0:
        out[..., y0:y1, x0:x1] = t[..., y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    return out


def aggregate_p(p, raw_th, split_th=0.6):
    """DECODE SpatialIntegration._nms (norm_sum). p [B, H, W] -> aggregated p [B, H, W]."""
    clip = torch.where(p > raw_th, p, torch.zeros_like(p))[:, None]
    mask1 = torch.eq(p[:, None], F.max_pool2d(clip, 3, 1, padding=1)).float()
    filt = torch.tensor([[0., 1., 0.], [1., 1., 1.], [0., 1., 0.]], device=p.device)[None, None]
    conv = F.conv2d(p[:, None], filt, padding=1)
    mask2 = (p*(1 - mask1[:, 0]) > split_th).float()[:, None]
    return torch.clamp(mask1*conv + mask2*conv, 0., 1.)[:, 0]


_NAMES = ['x', 'y', 'z', 'sx', 'sy', 'sz', 'N', 'sN', 'bg']


def _rows(G, pa, mask, vals=None):
    b, iy, ix = torch.nonzero(mask, as_tuple=True)
    r = dict(b=b, iy=iy, ix=ix, p=pa[b, iy, ix])
    for nm in _NAMES:
        r[nm] = (G[nm] if vals is None else vals[nm])[b, iy, ix]
    return r


def nms(G, raw_th=0.5, p_min=None, split_th=0.6):
    """DECODE's spatial integration (raw_th 0.5: DECODE's native rule, 'decode')."""
    pa = aggregate_p(G['p'], raw_th)
    return _rows(G, pa, pa > raw_th if p_min is None else (pa > raw_th) & (pa >= p_min))


def _gate(G, R, r0, k, rz):
    """-> list of (dy, dx), d2 [n_off, B, H, W] (normalised squared distance to the neighbour at (dy, dx); 1 = gate edge)."""
    offs = [(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1) if (dy, dx) != (0, 0)]
    s2 = 0.5*(G['sx']**2 + G['sy']**2)
    sz2 = G['sz']**2
    d2 = []
    for dy, dx in offs:
        xj, yj, zj = (_shift(G[n], dy, dx) for n in ('x', 'y', 'z'))
        s2j, sz2j = _shift(s2, dy, dx), _shift(sz2, dy, dx)
        d2.append(((G['x'] - xj)**2 + (G['y'] - yj)**2)/(r0**2 + k**2*(s2 + s2j)) + (G['z'] - zj)**2/(rz**2 + k**2*(sz2 + sz2j)))
    return offs, torch.stack(d2)


def _merge(G, cand_th, r0, k, rz, R, weight, iters, p_min):
    p = G['p']
    B, H, W = p.shape
    cand = p > cand_th
    offs, d2 = _gate(G, R, r0, k, rz)
    link = [cand & _shift(cand, dy, dx, False) & (d2[i] <= 1.) for i, (dy, dx) in enumerate(offs)]
    ids = torch.arange(B*H*W, device=p.device).view(B, H, W)
    key = torch.where(cand, p.double() + 1e-9*(1. - ids.double()/(B*H*W)), torch.full_like(p, -1., dtype=torch.double))   # deterministic tie-break
    # greedy seeds: a candidate is a seed when no not-yet-taken linked candidate has a higher key; a seed takes all its linked candidates
    U, owner, seeds = cand.clone(), torch.full_like(ids, -1), torch.zeros_like(cand)
    for _ in range(iters):
        if not bool(U.any()): break
        higher = torch.zeros_like(cand)
        for i, (dy, dx) in enumerate(offs):
            higher |= link[i] & _shift(U, dy, dx, False) & (_shift(key, dy, dx, -1.) > key)
        S = U & ~higher
        bk = torch.where(S, key, torch.full_like(key, -1.)); bid = torch.where(S, ids, torch.full_like(ids, -1))
        for i, (dy, dx) in enumerate(offs):
            sj, kj = _shift(S, dy, dx, False), _shift(key, dy, dx, -1.)
            m = link[i] & sj & (kj > bk)
            bk = torch.where(m, kj, bk); bid = torch.where(m, _shift(ids, dy, dx, -1), bid)
        new = U & (bid >= 0)
        owner = torch.where(new, bid, owner); U = U & ~new; seeds |= S
    seeds |= U                                     # leftovers (iteration cap): own clusters
    owner = torch.where(U, ids, owner)
    pw = p*cand.float()
    prec = weight == 'prec'
    sig = dict(x='sx', y='sy', z='sz', N='sN')
    psum = torch.zeros_like(p)
    xw = {nm: [pw*0, pw*0, pw*0] for nm in ['x', 'y', 'z', 'N', 'bg']}           # sum w, sum w v, sum w^2 s^2 (bg: p-weighted, no sigma)

    def acc(wij, shifted):
        """seed perspective: wij [B, H, W] membership weight of the neighbour (or self) times its p; shifted(t) = the neighbour's value."""
        nonlocal psum
        psum = psum + wij
        for nm in xw:
            sg = shifted(G[sig[nm]]) if nm in sig else torch.zeros_like(wij)
            w = wij/sg.clamp(min=1e-4)**2 if (prec and nm in sig) else wij
            v = shifted(G[nm])
            xw[nm][0] = xw[nm][0] + w; xw[nm][1] = xw[nm][1] + w*v; xw[nm][2] = xw[nm][2] + w*sg

    ident = lambda t: t
    acc(pw*seeds.float(), ident)
    for i, (dy, dx) in enumerate(offs):
        sh = lambda t, dy=dy, dx=dx: _shift(t, dy, dx)
        pj = _shift(pw, dy, dx)
        wij = (link[i] & (_shift(owner, dy, dx, -1) == ids)).float()*pj
        acc(wij*seeds.float(), sh)
    pc = psum.clamp(0., 1.)
    mask = seeds & (pc >= (0. if p_min is None else p_min)) & (psum > 0)
    vals = {}
    for nm in xw:
        w0, w1, w2 = xw[nm]; w0 = w0.clamp(min=1e-12)
        vals[nm] = w1/w0
        if nm in sig: vals[sig[nm]] = w2/w0
    for nm in _NAMES:
        vals.setdefault(nm, G[nm])
    return _rows(G, pc, mask, vals)


def merge(G, cand_th=0.03, r0=0.5, k=1.0, rz=0.3, R=2, weight='p', iters=12, p_min=None):
    """offset-aware merging, hard assignment (see module docstring). r0 px / rz um: gate widths at zero sigma, k: sigma multiplier."""
    return _merge(G, cand_th, r0, k, rz, R, weight, iters, p_min)


RULES = dict(merge=merge)


def detect(G, rule='merge', p_min=None, **kw):
    """rule: 'merge' or 'decode' (nms raw_th 0.5, DECODE's native rule)."""
    if rule == 'decode': return nms(G, 0.5, p_min, **kw)
    if rule not in RULES:
        raise ValueError(f"detection rule {rule!r}: 'merge' or 'decode' (the rules 'v1', merge_soft and merge2 were removed, docs/DESIGN_HISTORY.md)")
    return RULES[rule](G, p_min=p_min, **kw)
