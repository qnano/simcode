"""
Training targets and loss weights from the simulated ground truth (detector and emitter-network trainers).

  assign / detector_targets  detector cell targets: GT emitters with >= 1 on-frame (sum of on-fractions) and >= min_phot window
                             photons take their nearest pixel; when two fall in the same pixel the brighter keeps it and the
                             other takes the free 8-neighbour pixel nearest to it (offset target up to ~1.2 px), so close pairs
                             get two positives; still-colliding ones are ignored. Emitters with 0 < on-frames < 1 or fewer
                             photons are 'don't care' (their pixel is excluded from the negatives).
  gt_nn                      nearest-neighbour distance among the active GT emitters of a window
  nn_bin / nn_weights        per-target weights: the nn bins < 1.5 / 1.5-2.5 / 2.5-4 / > 4 px carry 0.15 / 0.25 / 0.25 / 0.35 of
                             each window's weight (empty bins renormalised away); each window's weights sum to its target count
  match_gt                   one-to-one matching (< 1 px) of detector candidates to the active GT
  emitter_targets / ref_var  GT quantities of matched candidates for the emitter-network losses
"""
import numpy as np, torch
from simcode.layers.blocks import extract_patches

dev = 'cuda'
NN_EDGES = (1.5, 2.5, 4.0)
NN_W = (0.15, 0.25, 0.25, 0.35)


# ------------------------------------------------------------------------------------------------ detector
def label_mask(gt, height, width, min_on, min_phot, halo=0):
    x, y = gt['x'].round(), gt['y'].round()
    return ((x >= halo) & (x < width-halo) & (y >= halo) & (y < height-halo)
            & (gt['phot'].sum(1) >= min_phot) & (gt['onf'].sum(1) >= min_on))


def assign(gt, B, H, W, min_on=1.0, min_phot=60.0, dontcare=None):
    """-> label [B,H,W] (1 pos, 0 neg), ignore [B,H,W] bool, tidx [B,H,W] (GT index, -1), off [B,2,H,W] targets."""
    dev = gt['x'].device
    tot = gt['phot'].sum(1); on = gt['onf'].sum(1)
    px, py = torch.round(gt['x']).long(), torch.round(gt['y']).long()
    inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    pos = label_mask(gt, H, W, min_on, min_phot)
    if dontcare is not None:     # e.g. the dim carpet: never a positive, its pixel is excluded from the negatives
        pos = pos & ~dontcare
    dc = inside & (on > 0) & ~pos
    HW = H * W
    ign = torch.zeros(B * HW, dtype=torch.bool, device=dev)
    ign[(gt['fov'] * HW + py * W + px)[dc]] = True
    tid = torch.full((B * HW,), -1, dtype=torch.long, device=dev)
    idx = torch.nonzero(pos)[:, 0]
    key = tot[idx] + 1e-6 * torch.arange(len(idx), device=dev)          # unique keys: deterministic winner
    lin = gt['fov'][idx] * HW + py[idx] * W + px[idx]
    best = torch.full((B * HW,), -1.0, device=dev).scatter_reduce(0, lin, key, 'amax')
    win = key == best[lin]
    tid[lin[win]] = idx[win]
    lose = idx[~win]
    if len(lose):
        o = torch.tensor([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)], device=dev)
        cy = py[lose][:, None] + o[None, :, 0]; cx = px[lose][:, None] + o[None, :, 1]
        okc = (cy >= 0) & (cy < H) & (cx >= 0) & (cx < W)
        cl = gt['fov'][lose][:, None] * HW + cy.clamp(0, H - 1) * W + cx.clamp(0, W - 1)
        okc &= tid[cl] < 0
        dd = (gt['x'][lose][:, None] - cx) ** 2 + (gt['y'][lose][:, None] - cy) ** 2
        dd = torch.where(okc, dd, torch.full_like(dd, 1e9))
        j = dd.argmin(1); ok = dd.min(1).values < 1e8
        lin2 = cl[torch.arange(len(lose), device=dev), j][ok]; l2 = lose[ok]
        k2 = tot[l2] + 1e-6 * torch.arange(len(l2), device=dev)
        best2 = torch.full((B * HW,), -1.0, device=dev).scatter_reduce(0, lin2, k2, 'amax')
        w2 = k2 == best2[lin2]
        tid[lin2[w2]] = l2[w2]
    tid = tid.reshape(B, H, W)
    label = (tid >= 0).float()
    ign = ign.reshape(B, H, W) & (tid < 0)
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing='ij')
    tc = tid.clamp(min=0)
    off = torch.stack([gt['x'][tc] - xx, gt['y'][tc] - yy], 1) if len(gt['x']) else label.new_zeros(B, 2, H, W)
    return label, ign, tid, off


def detector_targets(o, up, H, W, **kw):
    """cell targets of a batch o (o['gt'], o['nb']) on the up x grid (up = 1: the detector's native grid; offsets in native px);
    kw: min_on / min_phot of assign"""
    gt = o['gt']
    g2 = dict(gt, x=(gt['x'] + 0.5) * up - 0.5, y=(gt['y'] + 0.5) * up - 0.5)
    label, ign, tid, off = assign(g2, o['nb'], H * up, W * up, **kw)
    return label, ign, tid, off / up                                    # offsets in native px


def interior(x, y, side, halo):
    """Positions in the supervised square, in the enlarged simulator's native coordinates."""
    return (x >= halo) & (x < side - halo) & (y >= halo) & (y < side - halo)


def candidate_count(side, halo, base=640):
    """Keep the original top-k budget per unit area when the detector sees a context halo."""
    return base * side**2 // (side - 2*halo)**2


def gt_nn(gt, *, per_fov=False):
    """nearest-neighbour distance (px) among the active GT emitters of the same window"""
    if per_fov:
        # Large context windows need only within-window distances; avoid a quadratic batch-wide matrix.
        result = torch.empty_like(gt['x'])
        for f in gt['fov'].unique():
            rows = gt['fov'] == f
            result[rows] = gt_nn({k: gt[k][rows] for k in ('x', 'y', 'fov', 'onf')})
        return result
    act = gt['onf'].sum(1) > 0
    x, y, f = gt['x'], gt['y'], gt['fov']
    nn_ = torch.full_like(x, 1e3)
    D = (x[:, None] - x[None]) ** 2 + (y[:, None] - y[None]) ** 2
    ok = (f[:, None] == f[None]) & act[None] & ~torch.eye(len(x), dtype=torch.bool, device=x.device)
    D = torch.where(ok, D, torch.full_like(D, 1e6))
    if len(x): nn_ = D.min(1).values.sqrt()
    return nn_


# ------------------------------------------------------------------------------------------------ weights
def nn_bin(nnd):
    b = torch.zeros_like(nnd, dtype=torch.long)
    for e in NN_EDGES: b = b + (nnd >= e).long()
    return b


def nn_weights(fov, nnd):
    """per-target weights: within each window the nn bins get NN_W of the weight (empty bins renormalised), split
    equally among the bin's targets; each window's weights sum to its target count"""
    bn = nn_bin(nnd)
    key = fov * 4 + bn
    cnt = torch.zeros(int(key.max()) + 1, device=fov.device).index_add_(0, key, torch.ones_like(nnd))
    wb = torch.tensor(NN_W, device=fov.device)
    w = wb[bn] / cnt[key]
    nf = int(fov.max()) + 1
    tot = torch.zeros(nf, device=fov.device).index_add_(0, fov, w)
    nw = torch.zeros(nf, device=fov.device).index_add_(0, fov, torch.ones_like(w))
    return w / tot[fov] * nw[fov]


# ------------------------------------------------------------------------------------------------ emitter network
def _match_rows(cb, cx, cy, gb, gx, gy, radius, device=None):
    """Maximum-cardinality one-to-one pairs within radius, minimum total squared distance."""
    from scipy.optimize import linear_sum_assignment
    device = cx.device if device is None else device
    cb, cx, cy, gb, gx, gy = (t.cpu().numpy() for t in (cb,cx,cy,gb,gx,gy))
    ci, gi = [], []
    for f in np.intersect1d(cb, gb):
        c, g = np.flatnonzero(cb == f), np.flatnonzero(gb == f)
        d2 = (cx[c,None] - gx[g])**2 + (cy[c,None] - gy[g])**2
        valid = d2 < radius**2
        i,j = linear_sum_assignment(np.where(valid, d2, max(1e6, (min(d2.shape)+1)*radius**2)))
        ok = valid[i,j]
        if ok.any():
            ci.append(c[i[ok]])
            gi.append(g[j[ok]])
    if not ci: return None
    return tuple(torch.as_tensor(np.concatenate(v), device=device) for v in (ci, gi))


def match_gt(o, c, dev=None, *, halo=0, min_phot=50, active_only=True):
    """one-to-one matching (< 1 px) of detector candidates to the active GT"""
    keep = torch.isfinite(c['logit'])
    cb, cy_, cx_, xx, yy = c['b'][keep], c['iy'][keep], c['ix'][keep], c['x'][keep], c['y'][keep]
    G = o['gt']; dev = G['x'].device if dev is None else dev
    act = G['phot'].sum(1) >= min_phot
    if active_only: act &= G['onf'].sum(1) > 0
    gi = torch.nonzero(act)[:, 0]
    rows = _match_rows(cb, xx, yy, G['fov'][gi], G['x'][gi], G['y'][gi], 1., dev)
    if rows is None: return None
    mi, mg = rows[0], gi[rows[1]]
    if halo:
        inside = interior(xx[mi], yy[mi], o['frames'].shape[-1], halo)
        mi, mg = mi[inside], mg[inside]
        if not len(mi):
            return None
        # Compare only supervised rows, but against every eligible neighbour in the same FOV.
        # Keep the existing 1e9 sentinel for a target that has no neighbour.
        pos = torch.stack([G['x'], G['y']], 1)
        nnd = torch.full_like(xx[mi], 1e9)
        for f in cb[mi].unique():
            rows = cb[mi] == f
            neighbours = gi[G['fov'][gi] == f]
            dist = torch.cdist(pos[mg[rows]], pos[neighbours])
            dist.masked_fill_(mg[rows, None] == neighbours, 1e9)
            nnd[rows] = dist.amin(1)
        return dict(b=cb[mi], iy=cy_[mi], ix=cx_[mi], x=xx[mi], y=yy[mi], g=mg, nn=nnd)
    tx, ty = G['x'][mg], G['y'][mg]
    Dg = torch.cdist(torch.stack([tx, ty], 1), torch.stack([G['x'][gi], G['y'][gi]], 1))
    Dg = torch.where(G['fov'][mg][:, None] == G['fov'][gi][None], Dg, torch.full_like(Dg, 1e9))
    nnd = Dg.sort(1).values[:, 1] if Dg.shape[1] > 1 else torch.full_like(tx, 1e9)
    return dict(b=cb[mi], iy=cy_[mi], ix=cx_[mi], x=xx[mi], y=yy[mi], g=mg, nn=nnd)


def ref_var(Ig, g, bgp, rn2p):
    """per-frame intensity Fisher variance with known PSF template g [n,P,P] (true offset), bg [n,T,P,P], rn^2 [n,1,P,P]:
    1 / sum_q g^2 / (I g + bg + rn^2)"""
    mu = Ig.clamp(min=0)[..., None, None] * g[:, None] + bgp.clamp(min=0.3) + rn2p
    return 1.0 / ((g[:, None] ** 2) / mu).sum((2, 3)).clamp(min=1e-9)


def matched_targets(o, m):
    g, gt = m['g'], o['gt']
    tx, ty = gt['x'][g], gt['y'][g]
    h, w = o['frames'].shape[-2:]
    bg = o['bg'][gt['fov'][g], :, ty.round().long().clamp(0, h-1), tx.round().long().clamp(0, w-1)]
    return dict(Ig=gt['phot'][g], tx=tx, ty=ty, bgt_px=bg)


def emitter_targets(o, m, col=None):
    """GT quantities for matched candidates: Ig, tx, ty, pt, t0, t1, bg patch [n,T,P,P], rn2 at the target pixel,
    and the bg at the rounded true pixel (the bg target)"""
    G = o['gt']; g = m['g']; nb = o['frames'].shape[0]
    tx, ty = G['x'][g], G['y'][g]
    bgp = extract_patches(o['bg'], m['b'], m['iy'], m['ix'])
    rn = o['rn'].expand(nb, 1, *o['rn'].shape[-2:])
    height, width = o['frames'].shape[-2:]
    py = torch.round(ty).long().clamp(0, height-1)
    px = torch.round(tx).long().clamp(0, width-1)
    rn2 = (rn ** 2)[G['fov'][g], 0, py, px]
    # The direct intensity loss has no template-based reference variance.
    C = None
    if col is not None:
        rn2p = extract_patches((rn ** 2).float(), m['b'], m['iy'], m['ix'])
        C = ref_var(G['phot'][g], col(torch.stack([tx - m['ix'].float(), ty - m['iy'].float()], 1)), bgp, rn2p)
    return dict(matched_targets(o, m), C=C, pt=o['patt'][G['fov'][g]], t0=G['t0'][g], t1=G['t1'][g], bgp=bgp,
                rn2=rn2[:, None])


def weights(o, label, tid, nnw=True, *, halo=0):
    """per-positive nn-bin weights (unit weights with nnw False) and their map"""
    pm = label > 0
    w = torch.ones(int(pm.sum()), device=label.device)
    if nnw and pm.any():
        gi = tid[pm]
        w = nn_weights(o['gt']['fov'][gi], gt_nn(o['gt'], per_fov=bool(halo))[gi])
    wmap = torch.zeros_like(label); wmap[pm] = w
    return pm, w, wmap


def supervised_targets(o, side, halo):
    """Assign on the whole simulated field (including cell collisions), then supervise the core."""
    targets = detector_targets(o, 1, side, side)
    if halo:
        return tuple(t[..., halo:-halo, halo:-halo] for t in targets)
    return targets


def complete_positives(g, label, ign, tid, off, min_on, min_phot):
    """Resolve the rare remaining collision after the detector's first two placement passes."""
    height, width = tid.shape[-2:]
    missing = label_mask(g, height, width, min_on, min_phot)
    missing[tid[tid >= 0]] = False
    for i in torch.where(missing)[0]:
        b = g['fov'][i]
        yy, xx = torch.where(tid[b] < 0)
        if not len(yy):
            raise ValueError("more labelled emitters than detector cells in this window")
        nearest = ((xx-g['x'][i]).square() + (yy-g['y'][i]).square()).argmin()
        y, x = yy[nearest], xx[nearest]
        tid[b,y,x], label[b,y,x], ign[b,y,x] = i, 1., False
        off[b,:,y,x] = torch.stack((g['x'][i]-x, g['y'][i]-y))


def _second_pass(labels, missing, candidates, first, height, width, radius):
    """Match the remaining rows within each FOV. Each detector cell proposes one candidate."""
    available = torch.isfinite(candidates['logit'])
    if first is not None:
        def cell(rows):
            return (rows['b'] * height + rows['iy']) * width + rows['ix']
        available &= ~torch.isin(cell(candidates), cell(first))
    c, g = torch.where(available)[0], torch.where(missing)[0]
    rows = _match_rows(candidates['b'][c], candidates['x'][c], candidates['y'][c],
                       labels['fov'][g], labels['x'][g], labels['y'][g], radius)
    if rows is None: return None
    return dict(g=g[rows[1]], **{k:candidates[k][c[rows[0]]] for k in ('b','iy','ix','x','y')})


def training_matches(o, candidates, halo, dxy_range=0.5, *, min_on, min_phot):
    """One loss row per label in the supervised pixel grid, including unmatched labels."""
    g = o['gt']
    height, width = o['frames'].shape[-2:]
    px, py = g['x'].round().long(), g['y'].round().long()
    ids = torch.where(label_mask(g, height, width, min_on, min_phot, halo))[0]
    if not len(ids):
        return None
    labels = {k: v[ids] for k, v in g.items()}
    matches = match_gt(dict(o, gt=labels), candidates, dev=ids.device, halo=0, min_phot=0, active_only=False)
    # Sample real detector residuals with replacement; cold starts use subpixel jitter.
    missing = torch.ones_like(ids, dtype=torch.bool)
    if matches is not None:
        matches.pop('nn')  # Recomputed below against the full field.
        found = matches['g']
        missing[found] = False
    n_first = 0 if matches is None else len(matches['g'])
    n_second = 0
    if dxy_range > 1 and missing.any():
        second = _second_pass(labels, missing, candidates, matches, height, width, dxy_range)
        if second is not None:
            n_second = len(second['g'])
            missing[second['g']] = False
            matches = second if matches is None else {k:torch.cat((v,second[k])) for k,v in matches.items()}
            found = matches['g']
    rest = ids[missing]
    if len(rest):
        if matches is None:
            errors = .2 * torch.randn(len(rest), 2, device=ids.device)
        else:
            residual = torch.stack((matches['x']-labels['x'][found], matches['y']-labels['y'][found]), 1)
            errors = residual[torch.randint(len(found), (len(rest),), device=ids.device)]
        x = (g['x'][rest]+errors[:, 0]).clamp(-.49, width-.51)
        y = (g['y'][rest]+errors[:, 1]).clamp(-.49, height-.51)
        fallback = dict(b=g['fov'][rest], ix=px[rest], iy=py[rest], x=x, y=y, g=rest)
    if matches is None:
        result = fallback
    else:
        result = dict(matches, g=ids[found])
        if len(rest):
            result = {k: torch.cat((v, fallback[k])) for k, v in result.items()}
    result['nn'] = gt_nn(g, per_fov=True)[result['g']]
    result['seeded'] = missing.new_zeros(len(ids))
    result['second_pass'] = missing.new_zeros(len(ids))
    result['second_pass'][n_first:n_first+n_second] = True
    if len(rest):
        result['seeded'][-len(rest):] = True
    return result
