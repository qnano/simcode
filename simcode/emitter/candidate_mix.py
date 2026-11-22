"""Training-only local mixtures of the existing joint Gaussian candidate outputs."""
import math

import torch
from simcode.simulate.targets import interior


@torch.no_grad()
def neighborhoods(c, gt, hard, shape, halo, radius=2.):
    """Unique candidate rows to forward, edge indices, hard-pair rows, and missed truth count."""
    batch, height, width = shape
    valid = torch.isfinite(c['logit'])
    candidates = {k: v[valid] for k, v in c.items()}
    truth = interior(gt['x'], gt['y'], width, halo) & (gt['onf'].sum(1) > 0)
    gs, ks = [], []
    for f in range(batch):
        g = torch.where(truth & (gt['fov'] == f))[0]
        k = torch.where(candidates['b'] == f)[0]
        dx = gt['x'][g, None] - candidates['x'][k]
        dy = gt['y'][g, None] - candidates['y'][k]
        i, j = torch.where(dx.square() + dy.square() <= radius ** 2)
        gs.append(g[i])
        ks.append(k[j])
    g, k = torch.cat(gs), torch.cat(ks)
    # Hard matches may include a truth just beyond the core whose candidate lies inside.
    # Preserve these regularizer pairs, and evaluate every candidate head only once.
    hard_rows = k[:0]
    if hard is not None:
        lookup = k.new_empty(shape)
        lookup[candidates['b'], candidates['iy'], candidates['ix']] = torch.arange(len(candidates['b']), device=k.device)
        hard_rows = lookup[hard['b'], hard['iy'], hard['ix']]
    used, inverse = torch.cat((k, hard_rows)).unique(return_inverse=True)
    return ({name: v[used] for name, v in candidates.items()}, g, inverse[:len(k)], inverse[len(k):],
            int(truth.sum()) - len(g.unique()))


def nll(out, gt, z, g, k, logp):
    """Mean over covered truths. g and k are sparse neighborhood edge indices."""
    dx = gt['x'][g] - out['x'][k]
    dy = gt['y'][g] - out['y'][k]
    ls = out['lsxy'][k]
    u = torch.stack((dx, dy), -1) * (-ls).exp()
    bz, lsz = out['bz'][k], out['lsz'][k]
    uz = (z[g] - out['z'][k] - bz[:, 0] * dx - bz[:, 1] * dy) * (-lsz).exp()
    L = out['L'][k]
    residual = gt['phot'][g] - out['I'][k] - (out['C'][k] @ u.unsqueeze(-1)).squeeze(-1)
    ui = torch.linalg.solve_triangular(L, residual.unsqueeze(-1), upper=False).squeeze(-1)
    logdet = ls.sum(-1) + lsz + L.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    log_pdf = -.5 * (u.square().sum(-1) + uz.square() + ui.square().sum(-1)
                     + (3 + ui.shape[-1]) * math.log(2 * math.pi)) - logdet
    ids, group = g.unique(return_inverse=True)
    weights = logp.detach()[k]
    score = log_pdf + weights
    peak = score.new_full((len(ids),), -torch.inf).scatter_reduce_(0, group, score.detach(), 'amax')
    numerator = torch.zeros_like(peak).index_add_(0, group, (score - peak[group]).exp())
    mass = torch.zeros_like(peak).index_add_(0, group, weights.exp())
    return (mass.log() - peak - numerator.log()).mean()
