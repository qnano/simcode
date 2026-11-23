"""Matched emitter targets, joint Gaussian objective and batch metrics."""
import time
import torch
import torch.nn.functional as F
from simcode.emitter import aux_mix, candidate_mix
from simcode.emitter.model import (apply_to_candidates, shared_features, mod_slope, detector_maps,
                                   candidates_from_maps, EmitterNetDenseDet)
from simcode.simulate.targets import nn_weights, candidate_count, match_gt, training_matches, matched_targets, label_mask
from simcode.detector.select import select_subpixel
from simcode.training.losses import loss_terms, hard_regularizers


def detector_predictions(det, head, o, *, track_grad=False):
    return detector_maps(det, o['frames'], o.get('illum_input'), return_features=isinstance(head, EmitterNetDenseDet),
                         track_grad=track_grad)


@torch.no_grad()
def proposals(source, o, det, head, halo, all_labels):
    dd = detector_predictions(det, head, o)
    return proposals_from_maps(source, o, head, halo, all_labels, dd)


@torch.no_grad()
def proposals_from_maps(source, o, head, halo, all_labels, dd):
    fr = o['frames']
    k = candidate_count(fr.shape[-1], halo, source.k)
    c, nbr, lgm = candidates_from_maps(dict(logit=dd['logit'].detach(), dxy=dd['dxy'].detach()), k)
    target = dict(o, gt=source.truth(o))
    if all_labels:
        low = select_subpixel(lgm, dd['dxy'].float(), k, p_min=.02, radius=.7)
        m = training_matches(target, low, halo, head.dxy_range, min_on=source.min_on, min_phot=source.min_phot)
    else:
        high = dict(c, logit=c['logit'].masked_fill(c['logit'] < 0, -torch.inf))
        m = match_gt(target, high, halo=halo)
    return c, m, nbr, lgm, dd.get('features')


@torch.no_grad()
def proposal_recall(source, scene, candidates, halo):
    """Fraction of core labels matched within one pixel by real proposals at p >= 0.5."""
    gt = source.truth(scene)
    labels = label_mask(gt, *scene['frames'].shape[-2:], source.min_on, source.min_phot, halo)
    n = int(labels.sum())
    if not n:
        return float('nan')
    labelled = {k: v[labels] for k, v in gt.items()}
    keep = candidates['logit'] >= 0
    high = {k: v[keep] for k, v in candidates.items()}
    matches = match_gt(dict(scene, gt=labelled), high, min_phot=0, active_only=False)
    return len(matches['g']) / n if matches is not None else 0.


@torch.no_grad()
def z_metrics(out, tx, ty, tz, ph):
    """running z metrics of a training batch (fresh simulated data): z RMSE (px) of the prior z and of z | true x, y, their
    z-score RMS, the median predicted sd; the same for window photons >= 500"""
    zc = out['z'] + out['bz'][:, 0] * (tx - out['x']) + out['bz'][:, 1] * (ty - out['y'])
    sz = out['lsz'].exp()
    var_m = sz ** 2 + (out['bz'][:, 0] * out['lsxy'][:, 0].exp()) ** 2 + (out['bz'][:, 1] * out['lsxy'][:, 1].exp()) ** 2
    r = dict(z_rmse=float((out['z'] - tz).pow(2).mean().sqrt()), zc_rmse=float((zc - tz).pow(2).mean().sqrt()),
             z_zrms=float(((out['z'] - tz) ** 2 / var_m).mean().sqrt()), zc_zrms=float(((zc - tz) / sz).pow(2).mean().sqrt()),
             z_sd_med=float(var_m.sqrt().median()), z_sd_true=float(tz.std()))
    b = ph >= 500
    if b.sum() > 10:
        r.update(z_rmse_500=float((out['z'][b] - tz[b]).pow(2).mean().sqrt()), z_zrms_500=float(((out['z'] - tz)[b] ** 2 / var_m[b]).mean().sqrt()))
    return r


def training_objective(a, head, col, o, il, c, m, nbr, lgm, det_features, z_px, monitor):
    """Share the full field once, and keep the existing hard pairs for the regularizers."""
    fr, gt = o['frames'], o['gt']
    features = None
    rows = m
    rec = {}
    if a.aux_mix:
        features = shared_features(head, fr, nbr, il, det_features)
        terms = aux_mix.mixture_terms(head, features, gt, z_px(gt['z']), a.halo)
    if a.cand_mix:
        rows, g, k, hard, missed = candidate_mix.neighborhoods(
            c, gt, m, (len(fr), *fr.shape[-2:]), a.halo)
        covered = len(g.unique())
        rec.update(mix_covered=covered, mix_skipped=missed, mix_edges=len(k))
    out = t = tz = loss = None
    if rows is not None and len(rows['b']):
        b, iy, ix = rows['b'], rows['iy'], rows['ix']
        p = lgm[b, iy, ix].sigmoid()
        out = apply_to_candidates(head, col, fr, il, b, iy, ix, rows['x'], rows['y'], nbr, p,
                                  features=features, det_features=det_features)
        if monitor is not None:
            monitor.outputs(out)
        if a.cand_mix:
            if covered:
                loss = candidate_mix.nll(out, gt, z_px(gt['z']), g, k, F.logsigmoid(rows['logit']))
                rec['mix_nll'] = loss.item()
            out = ({key: out[key][hard] for key in ('x','y','I','bg','z','bz','lsz','lsxy')}
                   if m is not None else None)
    if m is not None:
        with torch.no_grad():
            t = matched_targets(o, m)
            wt = nn_weights(gt['fov'][m['g']], m['nn']) if a.nnw else torch.ones_like(m['nn'])
            tz = z_px(gt['z'][m['g']])
        if a.cand_mix:
            mr, slope, sl, bg = hard_regularizers(out, t, wt, (m['nn'] >= 2.).float(), a.w_mr, a.w_slope)
            regularizer = 0.1 * bg
            if a.w_mr: regularizer = regularizer + a.w_mr * mr
            if a.w_slope: regularizer = regularizer + a.w_slope * sl
            loss = regularizer if loss is None else loss + regularizer
            rec.update(mr=mr.item(), slope_iso=slope.item(), bg=bg.item())
        else:
            loss, rec = loss_terms(out, t, m, wt, tz, a.w_mr, a.w_slope)
    if m is not None and 'seeded' in m:
        rec.update(labels=len(m['g']), seeded=int(m['seeded'].sum()), second_pass=int(m['second_pass'].sum()))
    if a.aux_mix:
        loss = aux_mix.add_loss(terms[0].new_zeros(()) if loss is None else loss, rec, terms, a.aux_mix)
    if a.aux_mix or a.cand_mix:
        rec.update(n=len(m['g']) if m is not None else 0, loss=loss.item() if loss is not None else 0.)
    return loss, rec, out, t, tz


def log_record(step, t0, sched, acc, IS, GS, **extra):
    nn_ = acc.pop('_n', 1)
    slope = mod_slope(torch.cat(IS), torch.cat(GS)) if IS else None
    IS.clear(); GS.clear()
    # Coverage counters are totals over the log window, including entirely missed batches.
    totals = {k: acc.pop(k) for k in ('mix_covered', 'mix_skipped', 'mix_edges', 'labels', 'seeded', 'second_pass') if k in acc}
    r = dict(step=step, t=round(time.time() - t0), lr=sched.get_last_lr()[0], slope=slope, **extra, **totals,
             **{k: v / nn_ for k, v in acc.items()})
    acc.clear()
    return r


