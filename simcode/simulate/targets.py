"""
Training labels and detector targets from the simulated ground truth (label_mask: the label rule of the live scenes,
simulate/scenes.scene_packet; assign / detector_targets / gt_nn / nn_weights: the 4Pi detector trainer analysis/fourpi/train_det4pi.py).

  assign / detector_targets  detector cell targets: GT emitters with >= 1 on-frame (sum of on-fractions) and >= min_phot window
                             photons take their nearest pixel; when two fall in the same pixel the brighter keeps it and the
                             other takes the free 8-neighbour pixel nearest to it (offset target up to ~1.2 px), so close pairs
                             get two positives; still-colliding ones are ignored. Emitters with 0 < on-frames < 1 or fewer
                             photons are 'don't care' (their pixel is excluded from the negatives).
  gt_nn                      nearest-neighbour distance among the active GT emitters of a window
  nn_bin / nn_weights        per-target weights: the nn bins < 1.5 / 1.5-2.5 / 2.5-4 / > 4 px carry 0.15 / 0.25 / 0.25 / 0.35 of
                             each window's weight (empty bins renormalised away); each window's weights sum to its target count
"""
import torch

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
