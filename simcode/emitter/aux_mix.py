"""Training-only count and diagonal Gaussian mixture supervision on the shared projection."""
import math

import torch
from torch.nn import functional as F


def mixture_terms(head, store, gt, z, halo, *, centre_frame=False):
    """Return field-mean count NLL, emitter-mean mixture NLL, and the number of targets.

    Based on DECODE's GaussianMMLoss (TuragaLab/DECODE, decode/neuralfitter/loss.py).
    Both numerator and denominator include every pixel of the central supervised region.
    """
    pad = head.P // 2
    height, width = (n - 2 * pad for n in store.shape[-2:])
    h, w = min(40, height - 2 * halo), min(40, width - 2 * halo)
    if min(h, w) < 1:
        raise ValueError('empty auxiliary supervision region')
    y0, x0 = (height - h) // 2, (width - w) // 2
    core = store[:, :head.condition.out_channels, pad+y0:pad+y0+h, pad+x0:pad+x0+w]
    pred = head.aux_layer(core.float()).permute(0, 2, 3, 1)
    logits = pred[..., 0]
    logp = F.logsigmoid(logits)
    p = logits.sigmoid()
    expected = p.sum((1, 2))
    var = (p * (-logits).sigmoid()).sum((1, 2)).clamp_min(1e-4)

    x, y = gt['x'] - x0, gt['y'] - y0
    on = gt['onf']
    active = on[:, head.T // 2] > 0 if centre_frame else on.sum(1) > 0
    keep = active & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    b, x, y = gt['fov'][keep].long(), x[keep], y[keep]
    counts = torch.zeros_like(expected).scatter_add_(0, b, torch.ones_like(x))
    count = .5 * (((counts - expected).square() / var) + (2 * math.pi * var).log()).mean()

    yy, xx = torch.meshgrid(torch.arange(h, device=b.device), torch.arange(w, device=b.device), indexing='ij')
    mu, log_sd = pred.flatten(1, 2)[..., 1:].chunk(2, dim=-1)
    mu = torch.cat((mu[..., :2].tanh() + torch.stack((xx.flatten(), yy.flatten()), -1), mu[..., 2:]), -1)
    log_sd = log_sd.clamp(-4, 2)
    log_weight = logp.flatten(1).log_softmax(1)
    truth = torch.cat((torch.stack((x, y, z[keep]), -1), gt['phot'][keep] / 1000), -1)
    total = count.new_zeros(())
    for field in range(len(pred)):
        means, logs = mu[field], log_sd[field]
        base = log_weight[field] - logs.sum(-1)
        for chunk in truth[b == field].split(32):
            residual = (chunk[:, None] - means) * (-logs).exp()
            total = total - torch.logsumexp(base - .5 * residual.square().sum(-1), dim=1).sum()
    # Density in native network position units and photons (restore the change of units).
    constant = .5 * (3 + head.T) * math.log(2 * math.pi) + head.T * math.log(1000)
    mixture = (total + len(b) * constant) / max(len(b), 1)
    return count, mixture, len(b)


def add_loss(main, rec, terms, weight):
    count, mixture, n = terms
    total = main + weight * (count + mixture)
    rec.update(main_loss=float(main), loss=total.item(), aux_count=count.item(),
               aux_mixture=mixture.item(), aux_emitters=n)
    return total
