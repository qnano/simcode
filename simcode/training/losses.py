"""Detector and emitter objectives on native pixels, for any window length."""
import torch
import torch.nn.functional as F
from simcode.emitter.model import nll_joint, nll_z


def focal_w(logits, label, ign, wpos, gamma=2.0, alpha=0.75):
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, label, reduction='none')
    pt = p * label + (1 - p) * (1 - label)
    w = (alpha * label * wpos + (1 - alpha) * (1 - label)) * (~ign).float()
    return (w * (1 - pt) ** gamma * ce).sum() / label.sum().clamp(min=1)


def offset_nll(dxy, ls, off, pm, w):
    if not pm.any(): return dxy.new_zeros(()), None
    e = (dxy - off).permute(0, 2, 3, 1)[pm]
    s = ls[pm][:, None]
    return ((0.5 * (e / s.exp()) ** 2 + s).sum(1) * w).sum() / w.sum().clamp(min=1e-6), e


def loss_of(out, label, ign, off, pm, w, wmap, w_off, *, halo=0):
    if halo:
        out = {k: v[..., halo:-halo, halo:-halo] for k, v in out.items()}
    lg = out['logit'].float(); dxy = out['dxy'].float(); ls = out['log_sig'].float()
    l_det = focal_w(lg, label, ign, wmap)
    l_off, e = offset_nll(dxy, ls, off, pm, w)
    return l_det + w_off * l_off, l_det, l_off, e, lg


def bce_count_loss(pr, label, ign, off, pm, w, w_off, w_count, *, terms=None):
    """unweighted BCE (sum over the non-ignored pixels / n positives) + w_count x the count term of DECODE's GMM loss (per
    window -log N(n_pos; sum p, sum p (1 - p)), mean over the windows) + w_off x the offset NLL of detector/train.loss_of
    (nn weights w) -> loss, l_det, l_off, e, logits (loss_of's outputs)"""
    lg = pr['logit'].float(); dxy = pr['dxy'].float(); ls = pr['log_sig'].float()
    keep = (~ign).float()
    bce = (F.binary_cross_entropy_with_logits(lg, label, reduction='none') * keep).sum() / label.sum().clamp(min=1)
    p = torch.sigmoid(lg) * keep
    mu = p.sum((1, 2)); var = (p * (1 - p)).sum((1, 2)).clamp(min=1e-3); n = (label * keep).sum((1, 2))
    cnt = (0.5 * (n - mu) ** 2 / var + 0.5 * torch.log(2 * torch.pi * var)).mean()
    if terms is not None:
        terms.update(bce=bce.item(), count=cnt.item())
    l_det = bce + w_count * cnt
    l_off, e = offset_nll(dxy, ls, off, pm, w)
    return l_det + w_off * l_off, l_det, l_off, e, lg


def loss_terms(out, t, m, wt, tz, w_mr, w_slope):
    """the training loss (module doc) and its parts"""
    Ig, tx, ty = t['Ig'], t['tx'], t['ty']
    iso_w = (m['nn'] >= 2.0).float()
    ex = tx - out['x']; ey = ty - out['y']; ls = out['lsxy']
    zp = torch.stack([ex / ls[:, 0].exp(), ey / ls[:, 1].exp()], 1)
    nll_i, z = nll_joint(Ig, out['I'], out['L'], out['C'], zp)          # intensities given the prior error (joint covariance)
    nll_I = (wt * nll_i).mean()
    nll_p = (wt * (0.5 * (ex / ls[:, 0].exp()) ** 2 + ls[:, 0] + 0.5 * (ey / ls[:, 1].exp()) ** 2 + ls[:, 1])).mean()
    l_z = (wt * nll_z(out, tx, ty, tz)).mean()
    l_mr, slope_b, l_sl, l_bg = hard_regularizers(out, t, wt, iso_w, w_mr, w_slope)
    loss = nll_I / Ig.shape[1] + nll_p + l_z + 0.1 * l_bg
    if w_mr: loss = loss + w_mr * l_mr
    if w_slope: loss = loss + w_slope * l_sl
    rec = dict(loss=loss.item(), l_z=l_z.item(), slope_iso=slope_b.item(), mr=l_mr.item(), nll_I=nll_I.item(), nll_p=nll_p.item(), bg=l_bg.item(), n=len(Ig),
               zI=float((z ** 2).mean().sqrt()), pos_rmse=float(torch.sqrt((ex ** 2 + ey ** 2).mean() / 2)),
               zp_rms=float((zp ** 2).mean().sqrt()), C_rms=float((out['C'] ** 2).mean().sqrt()))
    return loss, rec


def hard_regularizers(out, t, wt, iso_w, w_mr, w_slope):
    Ig = t['Ig']
    cn = (Ig.clamp(min=0).sum(1, keepdim=True) / Ig.shape[1] + 30).sqrt()
    I_mr = out['I'] if w_mr else out['I'].detach()
    mr = ((I_mr - I_mr.mean(1, keepdim=True)) - (Ig - Ig.mean(1, keepdim=True))) / cn
    l_mr = (wt[:, None] * F.huber_loss(mr, torch.zeros_like(mr), delta=3.0, reduction='none')).mean()
    I_slope = out['I'] if w_slope else out['I'].detach()
    am = I_slope - I_slope.mean(1, keepdim=True); gm = Ig - Ig.mean(1, keepdim=True)
    slope_b = (am * gm * iso_w[:, None]).sum() / (gm * gm * iso_w[:, None]).sum().clamp(min=1e-6)
    l_sl = (1 - slope_b) ** 2
    bgt = t['bgt_px']
    l_bg = (wt[:, None] * ((out['bg'] - bgt) ** 2) / (bgt + 1.0)).mean()
    return l_mr, slope_b, l_sl, l_bg
