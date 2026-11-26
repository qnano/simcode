"""Detection rules: network per-pixel grid (p, mu, sigma) -> emitters. Pure torch (GPU), deterministic, no learned parts.

Grid G (dict of tensors, all [B, H, W]): p, x, y (px, absolute: pixel centre = integer), z (um), sx, sy, sz, N, sN, bg; optional
'extra' / 'sextra' [E, B, H, W] (further per-pixel quantities that are merged like N, e.g. the per-frame intensities of V1NetI).
Every rule returns rows: dict b, iy, ix (the pixel that represents the emitter), p (>= p_min), x, y, z, sx, sy, sz, N, sN, bg
(+ extra, sextra [n, E]; + bg_t [n, T] for a grid with per-frame bg maps 'bg_t' [T, B, H, W], merged with the weights of bg); the caller thresholds p (rule(...) takes p_min, a lower bound only: the final threshold is a free choice).

Rules
  nms        R0 / R1  DECODE's SpatialIntegration (3 x 3 non-maximum suppression, p summed over the cross neighbourhood, clamped to 1,
                      parameters of the maximum pixel). raw_th 0.5 = DECODE's native rule (R1), raw_th 0.05 = the v1 rule (R0).
  merge      R2       offset-aware merging: every pixel with p > cand_th is a candidate with its own predicted (x, y, z). Candidates whose
                      predicted positions coincide (lateral distance <= sqrt(r0^2 + k^2 (s_i^2 + s_j^2)), z gate likewise, 5 x 5 pixel
                      neighbourhood) are one emitter: greedy in decreasing p, a seed takes all not yet taken candidates inside its gate.
                      p = sum of the cluster's p (clamped to 1), position / photons = p-weighted (or precision-weighted) mean;
                      sigma of the merged value = the same weighted mean of the members' sigmas (the members' predictions come from
                      the same pixels, i.e. fully correlated estimates: averaging them does not shrink the uncertainty).
                      Candidates with distinct predicted positions stay separate even in adjacent pixels.
  merge_soft R3       R2's seeds, but the p mass of a candidate inside the gates of several seeds is shared by distance
                      (weights exp(-sharp d^2), normalised over the seeds) -> cluster p = its share of the mass.
"""
import torch
import torch.nn.functional as F

EXTRA = ()


# channel count of a V1Net-family output -> (n parameters, T per-frame bg maps): V1Net (3D) 11, V1NetI 23; with bg_frames = 6 the
# 6 per-frame background maps are appended (17 / 29)
LAYOUTS = {11: (5, 0), 23: (11, 0), 17: (5, 6), 29: (11, 6)}


def layout(channels, cov=None):
    """-> (n, T) of an output with `channels` channels (LAYOUTS; otherwise n = (channels - 1) // 2, T = 0, the previous rule)."""
    channels = int(channels) - (3 if cov else 0)
    return LAYOUTS.get(channels, ((channels - 1)//2, 0))


def grid_from_v1net(out, model=None, cov=None):
    """V1Net output [B, 1, 1 + 2 n (+ T), H, W] (p, mu x y z bg N, sigma ...; 3D) -> grid G. A V1NetI output (more channels: N_0.. N_5)
    additionally gives 'extra' / 'sextra' (the per-frame intensities); a bg_frames = T model's T per-frame background maps give
    'bg_t' [T, B, H, W] (G['bg'] = their sum, the window background)."""
    o = out[:, 0]
    full = bool(cov)
    n, T = layout(o.shape[1], cov)
    if getattr(model, 'cov', None):
        n, T = model.gmm_params, model.bg_frames if model.bg_frames > 1 else 0
        full = True
    G = dict(p=o[:, 0])
    for i, nm in enumerate(['x', 'y', 'z', 'bg', 'N']):
        G[nm] = o[:, 1 + i]; G['s' + nm] = o[:, 1 + n + i]
    if full:
        from .covariance import xyz_factor
        sigma = o[:, 1+n:4+n].movedim(1, -1).float()
        L = xyz_factor(sigma, o[:, -3:].movedim(1, -1).float())
        with torch.autocast(o.device.type, enabled=False):
            G['cov_xyz'] = (L @ L.mT).movedim((-2, -1), (0, 1))
    if n > 5:
        G['extra'] = o[:, 6:1 + n].transpose(0, 1); G['sextra'] = o[:, 6 + n:1 + 2*n].transpose(0, 1)
    if T:
        G['bg_t'] = o[:, 1 + 2*n:1 + 2*n + T].transpose(0, 1)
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
    if 'cov_xyz' in G:
        cov = (G if vals is None else vals)['cov_xyz']
        r['cov_xyz'] = cov[:, :, b, iy, ix].permute(2, 0, 1)
    if 'extra' in G:
        r['extra'] = (G['extra'] if vals is None else vals['extra'])[:, b, iy, ix].T
        r['sextra'] = (G['sextra'] if vals is None else vals['sextra'])[:, b, iy, ix].T
    if 'bg_t' in G:
        r['bg_t'] = (G['bg_t'] if vals is None else vals['bg_t'])[:, b, iy, ix].T
    return r


def nms(G, raw_th=0.05, p_min=None, split_th=0.6):
    """R0 (raw_th 0.05, the v1 rule) / R1 (raw_th 0.5, DECODE's native rule)."""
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


def _merge(G, soft, cand_th, r0, k, rz, R, weight, sharp, iters, p_min, mass_cap=None, grid_out=False):
    p = G['p']
    B, H, W = p.shape
    cand = p > cand_th
    offs, d2 = _gate(G, R, r0, k, rz)
    link = [cand & _shift(cand, dy, dx, False) & (d2[i] <= 1.) for i, (dy, dx) in enumerate(offs)]
    if mass_cap is not None:         # two clusters whose joint p mass exceeds the cap are two emitters whatever their distance
        link = [l & ((p + _shift(p, dy, dx)) <= mass_cap) for l, (dy, dx) in zip(link, offs)]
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
    # weights of the members j of seed i
    if soft:
        kern = torch.exp(-sharp*d2)
        Z = seeds.float()                                           # self kernel 1
        for i, (dy, dx) in enumerate(offs):
            Z = Z + (link[i] & _shift(seeds, dy, dx, False)).float()*kern[i]
        Z = torch.where(Z > 0, Z, torch.ones_like(Z))
    pw = p*cand.float()
    prec = weight == 'prec'
    sig = dict(x='sx', y='sy', z='sz', N='sN')
    psum = torch.zeros_like(p)
    ext = G.get('extra')
    E = 0 if ext is None else ext.shape[0]
    xw = {nm: [pw*0, pw*0, pw*0] for nm in ['x', 'y', 'z', 'N', 'bg']}           # sum w, sum w v, sum w^2 s^2 (bg: p-weighted, no sigma)
    ex = [[pw*0, pw*0, pw*0] for _ in range(E)]
    bgt = G.get('bg_t')
    TB = 0 if bgt is None else bgt.shape[0]
    bx = [pw*0 for _ in range(TB)]                 # per-frame bg maps: p-weighted like bg (same weights -> sum_t bg_t = bg exactly)

    spatial_cov = G.get('cov_xyz')
    if spatial_cov is not None:
        centre = torch.stack([G[nm] for nm in 'xyz'])
        moment = torch.zeros_like(spatial_cov)
        mean_offset = torch.zeros_like(centre)
        spatial_weight = torch.zeros_like(p)

    def acc(wij, shifted):
        """seed perspective: wij [B, H, W] membership weight of the neighbour (or self) times its p; shifted(t) = the neighbour's value."""
        nonlocal psum, moment, mean_offset, spatial_weight
        if spatial_cov is not None:
            # One membership weight for the joint distribution, including precision weighting.
            w = wij / shifted(spatial_cov.diagonal(dim1=0, dim2=1).sum(-1)).clamp(min=1e-8) if prec else wij
            delta = (shifted(centre) - centre) - mean_offset
            total = spatial_weight + w
            fraction = w / total.clamp_min(1e-12)
            # Weighted parallel-axis update avoids subtracting nearly equal second moments.
            moment += w * shifted(spatial_cov) + (spatial_weight * fraction) * delta[:, None] * delta[None, :]
            mean_offset += fraction * delta
            spatial_weight = total
        psum = psum + wij
        for nm in xw:
            sg = shifted(G[sig[nm]]) if nm in sig else torch.zeros_like(wij)
            w = wij/sg.clamp(min=1e-4)**2 if (prec and nm in sig) else wij
            v = shifted(G[nm])
            xw[nm][0] = xw[nm][0] + w; xw[nm][1] = xw[nm][1] + w*v; xw[nm][2] = xw[nm][2] + w*sg
        for e in range(E):
            sg = shifted(G['sextra'][e]); w = wij/sg.clamp(min=1e-4)**2 if prec else wij
            ex[e][0] = ex[e][0] + w; ex[e][1] = ex[e][1] + w*shifted(ext[e]); ex[e][2] = ex[e][2] + w*sg
        for t in range(TB):
            bx[t] = bx[t] + wij*shifted(bgt[t])

    ident = lambda t: t
    acc(pw*seeds.float(), ident)
    for i, (dy, dx) in enumerate(offs):
        sh = lambda t, dy=dy, dx=dx: _shift(t, dy, dx)
        pj = _shift(pw, dy, dx)
        if soft:
            wij = link[i].float()*kern[i]/_shift(Z, dy, dx, 1.)*pj
        else:
            wij = (link[i] & (_shift(owner, dy, dx, -1) == ids)).float()*pj
        acc(wij*seeds.float(), sh)
    pc = psum.clamp(0., 1.)
    mask = seeds & (pc >= (0. if p_min is None else p_min)) & (psum > 0)
    vals = {}
    for nm in xw:
        w0, w1, w2 = xw[nm]; w0 = w0.clamp(min=1e-12)
        vals[nm] = w1/w0
        if nm in sig: vals[sig[nm]] = w2/w0
    if spatial_cov is not None:
        denom = spatial_weight.clamp(min=1e-12)
        cov = moment / denom
        vals['cov_xyz'] = cov
        for i, name in enumerate('xyz'):
            vals[name] = centre[i] + mean_offset[i]
            vals['s' + name] = cov[i, i].clamp(min=0).sqrt()
    if E:
        vals['extra'] = torch.stack([e[1]/e[0].clamp(min=1e-12) for e in ex]); vals['sextra'] = torch.stack([e[2]/e[0].clamp(min=1e-12) for e in ex])
    if TB:
        vals['bg_t'] = torch.stack(bx)/xw['bg'][0].clamp(min=1e-12)
    for nm in _NAMES:
        vals.setdefault(nm, G[nm])
    if grid_out:        # cluster grid (p = unclamped mass at the seed pixels, 0 elsewhere) for a second level
        C = {nm: torch.where(seeds, vals[nm], G[nm]) for nm in _NAMES}
        C['p'] = torch.where(seeds, psum, torch.zeros_like(psum))
        if E: C['extra'], C['sextra'] = vals['extra'], vals['sextra']
        if spatial_cov is not None: C['cov_xyz'] = torch.where(seeds, cov, spatial_cov)
        if TB: C['bg_t'] = torch.where(seeds[None], vals['bg_t'], bgt)
        return C
    return _rows(G, pc, mask, vals)


def merge(G, cand_th=0.03, r0=0.5, k=1.0, rz=0.3, R=2, weight='p', iters=12, p_min=None):
    """R2: offset-aware merging, hard assignment (see module docstring). r0 px / rz um: gate widths at zero sigma, k: sigma multiplier."""
    return _merge(G, False, cand_th, r0, k, rz, R, weight, 0., iters, p_min)


def merge_soft(G, cand_th=0.03, r0=0.5, k=1.0, rz=0.3, R=2, weight='p', sharp=2.0, iters=12, p_min=None):
    """R3: R2 + p-mass sharing between the clusters (candidate p split by distance to the seeds whose gate it is in)."""
    return _merge(G, True, cand_th, r0, k, rz, R, weight, sharp, iters, p_min)


def merge2(G, cand_th=0.03, r0=0.45, k=1.0, rz=0.3, R=2, weight='p', iters=12, r2=1.0, k2=1.0, mass_cap=1.2, p_min=None):
    """R4: two-level merge. Level 1 = R2 (tight gate r0, k). Level 2 merges the resulting clusters that are still within a wider gate
    (r2, k2) provided their joint p mass stays <= mass_cap: two clusters that each carry ~1 unit of mass are two emitters, a 0.5 + 0.4
    pair of fragments of one emitter is one."""
    C = _merge(G, False, cand_th, r0, k, rz, R, weight, 0., iters, None, grid_out=True)
    return _merge(C, False, 1e-6, r2, k2, rz, R, weight, 0., iters, p_min, mass_cap=mass_cap)


RULES = dict(nms=nms, merge=merge, merge_soft=merge_soft, merge2=merge2)


def detect(G, rule='merge_soft', p_min=None, **kw):
    """rule: a name of RULES or 'v1' (nms raw_th 0.05, the previous pipeline rule) / 'decode' (nms raw_th 0.5)."""
    if rule == 'v1': return nms(G, 0.05, p_min, **kw)
    if rule == 'decode': return nms(G, 0.5, p_min, **kw)
    return RULES[rule](G, p_min=p_min, **kw)
