"""Held-out detector recall by photon count and crowding."""
import numpy as np
import torch
from simcode.detector.select import select_points
from simcode.simulate.targets import candidate_count, interior, gt_nn


def heldout(draw, n, nb, seed):
    """Fixed evaluation scenes without advancing the training RNG."""
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        return [draw(nb) for _ in range(n)]


@torch.no_grad()
def eval_detector(net, H, thr=0.5, *, by_nn=False, halo=0, source=None):
    """recall (1 px, one-to-one, targets >= 1 on-frame, >= 200 window photons, interior) per nn bin x photon bin, FP / window"""
    from simcode.simulate.batches import heldout_to
    from simcode.benchmark.gate_scenes_report import match
    was = net.training; net.eval()
    rec = {}; nfp = 0; nw = 0
    bins = (('nn<1', (0, 1)), ('nn1-1.5', (1, 1.5)), ('nn1.5-2.5', (1.5, 2.5)), ('nn>2.5', (2.5, np.inf)))
    if source:
        bins = (('nn<1.5',(0,1.5)), ('nn1.5-3',(1.5,3)), ('nn>3',(3,1e9)))
    hits = {name: [0, 0, 0] for name, _ in bins}
    empty_fp = 0
    for h in H:
        if halo: h = heldout_to(h, 'cuda')
        fr = h['frames']; S = fr.shape[-1]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = net(fr, h['illum']) if net.illum else net(fr)
        c = select_points(out, k=candidate_count(S, halo, source.k if source else 640), p_min=thr)
        keep = torch.isfinite(c['logit'])
        b, x, y = c['b'][keep].cpu().numpy(), c['x'][keep].cpu().numpy(), c['y'][keep].cpu().numpy()
        if halo:
            core = interior(x, y, S, halo)
            b, x, y = b[core], x[core], y[core]
        G = source.truth(h) if source else h['gt']; act = G['onf'].sum(1) > 0
        gx, gy, gf = G['x'][act].cpu().numpy(), G['y'][act].cpu().numpy(), G['fov'][act].cpu().numpy()
        ph = G['phot'][act].sum(1).cpu().numpy()
        nnd = gt_nn({k: v[act] for k, v in G.items()}, per_fov=bool(halo)).cpu().numpy()
        og = match(gf, gx, gy, b, x, y, 1.0)
        hit = np.zeros(len(gx), bool); hit[og[og >= 0]] = True
        inter = interior(gx, gy, S, halo or 4)
        tgt = inter & (ph >= 200)
        if source:
            tgt &= G['onf'][act].sum(1).cpu().numpy() >= .5
            r = rec.setdefault('all', [0, 0])
            r[0] += int(hit[tgt].sum()); r[1] += int(tgt.sum())
        oin = interior(x, y, S, halo or 4)
        fp = (og < 0) & oin
        nfp += int(fp.sum()); nw += h['nb']
        if by_nn:
            # A false positive has no matched target. Attribute it to the crowding of the closest
            # active truth in its FOV; FOVs with no active truth have their own explicit count.
            fp_nn = np.full(len(x), np.nan)
            for f in np.unique(b[fp]):
                obs, truth = fp & (b == f), gf == f
                if truth.any():
                    d2 = (x[obs, None] - gx[truth])**2 + (y[obs, None] - gy[truth])**2
                    fp_nn[obs] = nnd[truth][d2.argmin(axis=1)]
                else:
                    empty_fp += int(obs.sum())
        for nm, (a, bb) in bins:
            if by_nn:
                target = tgt & (nnd >= a) & (nnd < bb)
                hits[nm][0] += int(hit[target].sum())
                hits[nm][1] += int(target.sum())
                hits[nm][2] += int(((fp_nn >= a) & (fp_nn < bb)).sum())
            for pl, phh in ((200, 700), (700, 2000), (2000, 1e9)):
                m = tgt & (nnd >= a) & (nnd < bb) & (ph >= pl) & (ph < phh)
                k = f'{nm}|{pl}-{phh:.0f}'
                r = rec.setdefault(k, [0, 0]); r[0] += int(hit[m].sum()); r[1] += int(m.sum())
    if was: net.train()
    result = dict(recall={k: (v[0] / max(v[1], 1), v[1]) for k, v in rec.items()}, fp_per_win=nfp / max(nw, 1))
    if source:
        result['recall'] = {k:(round(v,4),n) for k,(v,n) in result['recall'].items()}
    if by_nn:
        result['windows'] = nw
        result['by_nn'] = {k: dict(matched=h, targets=n, recall=h/n if n else None, fp=fp, fp_per_win=fp/nw)
                           for k, (h, n, fp) in hits.items()}
        result['fp_empty_window'] = empty_fp
    return result
