"""
Trainer of the pass-1 and pass-2 emitter networks (see --illum). With --emitter_arch dense, dense_frame or dense_det (2026-11-21), the
whole simulated window supplies shared features for its matched candidates. All architectures share targets and losses.
(2026-11-21) --halo h simulates real context on all sides of the --size supervision square.
The detector and dense encoders see the full field. Only matched candidates in the square enter the loss.
For pass 2, a pass-1 --init of the same architecture warm-starts the model with zero illumination weights.

Common: candidates of a given detector (--detector) on simulated batches (simulate/batches.TrainingBatches), matched one-to-one to
the ground truth (simulate/targets.match_gt, < 1 px, detector p >= 0.5); losses with the nn-bin weights
(simulate/targets.nn_weights: < 1.5 / 1.5-2.5 / 2.5-4 / > 4 px carry 0.15 / 0.25 / 0.25 / 0.35 of each window's weight):
  NLL of the GT per-frame photons given the prior position error (nll_joint: the joint (x, y, I_1..6) covariance of the
  network, 2026-11-17; = nll_full when C = 0) / 6 + the position-prior NLL vs the TRUE position (x, y) + the
  z | x, y NLL (nll_z) + 0.1 bg. Only the PSF readout adds w_mr times the mean-removed Huber and w_slope times
  the squared isolated slope error. The free readout records both as metrics. bf16 autocast for the CNN trunk.
  Training emitters over the TIRF height range (simulate/batches.Z_RANGE_UM); a 2D checkpoint as --init gets the zero z rows
  (model.pad_out), so it starts at exactly its 2D outputs.
Pass 1 (illum 0): emitter_batch with the paper-matched photons and the bright tail (BRIGHT_TAIL), density --dens, per-window
  median --med, pair fraction --pair_frac (pair curriculum), on-time --tau; the neighbour map from the detector's p >= 0.2
  candidates; held-out = the stored gate-type patches of emitter/heldout.py (--hold), evaluated every --eval_every steps.
Pass 2 (illum 1): illumination_batch ('paper' mix, pair curriculum, the pattern-error model --pert_model of the input
  estimate, generic patterns in half the FOVs: simulate/batches.P_STD, fixed recipe), the illumination patches as extra input (zero-initialised
  from a pass-1 --init, so it starts exactly at that network); the detector gets the same estimated pattern when it is a
  pass-2 detector. Held-out: fixed seeded batches (make_pattern_hold): nll_I, |I - I_gt| / I_gt, prior RMSE / z per nn bin
  and photon bin, with the default model's pass-1 network on its pass-1 detector as reference (eval_ref.json).
--illum: default = 1 if --detector is a pass-2 detector, else 1 if --init is a pass-2 network, else 0. Checkpoints:
  {'model', 'args' (arch tag model.ARCH, illum), 'step'} -> <out>/ckpt_<step>.pt, <out>/final.pt.
usage: CUDA_VISIBLE_DEVICES=1 python -m simcode.emitter.train --out runs/emitter --detector runs/detector/final.pt --calib <psf.json> ...
       CUDA_VISIBLE_DEVICES=1 python -m simcode.emitter.train --out runs/emitter_pass2 --detector runs/detector_pass2/final.pt --init runs/emitter/final.pt ...
       python -m simcode.emitter.train --check 1        (zero-init check: a pass-2 network from a pass-1 one == that network)
(models/README.md: the recipe of a model.)
"""
import argparse, json, math, os, time
import numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from simcode.util.optim import check_emitter_divergence, make_optimizer, make_scheduler, SCHEDULES
from simcode.emitter.monitor import EmitterMonitor, modulation_metrics
from simcode.emitter import aux_mix, candidate_mix
from simcode.util.checkpoint import save as ckpt_save     # atomic checkpoint write with a disk guard
from simcode import config
from simcode.emitter.model import (build_emitter, UNET_CH, FRAME_CH, ARCH, PSFCol, NBR_PMIN, nbr_map, nll_joint, nll_z, pad_out,
                                   uses_psf, mod_slope, detect_candidates, detector_maps, candidates_from_maps,
                                   EmitterNetDenseDet, apply_to_candidates, shared_features, aux_state, is_pass2)
from simcode.simulate.targets import candidate_count, nn_weights, match_gt, emitter_targets

dev = 'cuda'
# defaults that differ between the passes (None in the parser)
DEFAULTS = {0: dict(detector=config.PRETRAIN_DETECTOR, init='', steps=100000, lr=5e-4, pct=0.05, seed=0, eval_every=2000, ckpt_every=10000,
                    tau='15,80', dens='0.0005,0.04'),
            1: dict(detector=None, init=config.model(config.EMITTER), steps=40000, lr=1.5e-4, pct=0.1, seed=21, eval_every=4000,
                    ckpt_every=10000, tau='', dens='')}


def bnoise_of(a):
    """the --bnoise flag as TrainingBatches bnoise ((c, c_a) or None)"""
    from simcode.simulate.batches import parse_bnoise
    return parse_bnoise(getattr(a, 'bnoise', ''))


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


def load_for_training(ck, illum, ch=None, bf16=True, emitter_arch="patch", head_ch=16, det_ch=48, head_blocks=0,
                      trunk='dense', unet_ch=UNET_CH, frame_ch=FRAME_CH, readout='psf', frame_unet_ch=None, unet_norm='pixel', aux_mix=0.):
    """network to train from checkpoint ck (2D checkpoints get the zero z rows). illum: a pass-2 network; from a pass-1
    checkpoint its illumination weights are zero (it starts exactly at that network), from a pass-2 one it continues"""
    from simcode.config import resolve
    h = build_emitter(dict(ch=ch, bf16=bf16, emitter_arch=emitter_arch, head_ch=head_ch,
                           det_ch=det_ch, head_blocks=head_blocks, trunk=trunk, unet_ch=unet_ch, frame_ch=frame_ch,
                           frame_unet_ch=frame_unet_ch, unet_norm=unet_norm, readout=readout, aux_mix=aux_mix), illum).to(dev)
    if not ck:
        return h
    checkpoint = torch.load(resolve(ck), map_location=dev, weights_only=False)
    source_args = checkpoint.get('args') or {}
    source_arch = source_args.get('emitter_arch', 'patch')
    if source_args.get('unet_norm', 'pixel') != unet_norm:
        raise ValueError(f'{ck}: --unet_norm must match the initial checkpoint')
    if source_args.get('trunk', 'dense') != trunk:
        raise ValueError(f'{ck}: --trunk must match the initial checkpoint')
    if source_args.get('readout', 'psf') != readout:
        raise ValueError(f'{ck}: --readout must match the initial checkpoint')
    if source_arch != emitter_arch:
        raise ValueError(f'{ck}: {source_arch} weights cannot initialize a {emitter_arch} emitter')
    if source_arch != 'patch' and source_args.get('head_blocks', 0) != head_blocks:
        raise ValueError(f'{ck}: --head_blocks must match the initial checkpoint')
    if readout == 'free' and 'frame_readout.output.weight' not in checkpoint['model']:
        raise ValueError('Free output scaling and branch architecture must match the initial checkpoint')
    if readout == 'free' and checkpoint['model']['free_photon_limit'].item() != h.free_photon_limit.item():
        raise ValueError('Free intensity range must match the initial checkpoint')
    sd = aux_state(h, pad_out(checkpoint['model'], h))
    if illum:
        own = h.state_dict(); own.update(sd); h.load_state_dict(own)
        if 'cin_il.weight' not in sd:
            nn.init.zeros_(h.cin_il.weight)
    else:
        if is_pass2(sd): raise ValueError(f'{ck}: a pass-2 network cannot be trained as a pass-1 network')
        h.load_state_dict(sd)
    return h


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
    loss = nll_I / 6 + nll_p + l_z + 0.1 * l_bg
    if w_mr: loss = loss + w_mr * l_mr
    if w_slope: loss = loss + w_slope * l_sl
    rec = dict(loss=loss.item(), slope_iso=slope_b.item(), mr=l_mr.item(), nll_I=nll_I.item(), nll_p=nll_p.item(), bg=l_bg.item(), n=len(Ig),
               zI=float((z ** 2).mean().sqrt()), pos_rmse=float(torch.sqrt((ex ** 2 + ey ** 2).mean() / 2)),
               zp_rms=float((zp ** 2).mean().sqrt()), C_rms=float((out['C'] ** 2).mean().sqrt()))
    return loss, rec


def hard_regularizers(out, t, wt, iso_w, w_mr, w_slope):
    Ig = t['Ig']
    cn = (Ig.clamp(min=0).sum(1, keepdim=True) / 6 + 30).sqrt()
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


def training_objective(a, head, col, o, il, c, m, nbr, lgm, det_features, sim, monitor):
    """Share the full field once, and keep the existing hard pairs for the regularizers."""
    from simcode.simulate.batches import z_target_px
    fr, gt = o['frames'], o['gt']
    features = None
    rows = m
    rec = {}
    if a.aux_mix:
        features = shared_features(head, fr, nbr, il, det_features)
        terms = aux_mix.mixture_terms(head, features, gt, z_target_px(gt['z'], sim), a.halo)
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
        monitor.outputs(out)
        if a.cand_mix:
            if covered:
                loss = candidate_mix.nll(out, gt, z_target_px(gt['z'], sim), g, k, F.logsigmoid(rows['logit']))
                rec['mix_nll'] = loss.item()
            out = ({key: out[key][hard] for key in ('x','y','I','bg','z','bz','lsz','lsxy')}
                   if m is not None else None)
    if m is not None:
        with torch.no_grad():
            t = emitter_targets(o, m, col)
            wt = nn_weights(gt['fov'][m['g']], m['nn']) if a.nnw or a.illum else torch.ones_like(m['nn'])
            tz = z_target_px(gt['z'][m['g']], sim)
        if a.cand_mix:
            mr, slope, sl, bg = hard_regularizers(out, t, wt, (m['nn'] >= 2.).float(), a.w_mr, a.w_slope)
            regularizer = 0.1 * bg
            if a.w_mr: regularizer = regularizer + a.w_mr * mr
            if a.w_slope: regularizer = regularizer + a.w_slope * sl
            loss = regularizer if loss is None else loss + regularizer
            rec.update(mr=mr.item(), slope_iso=slope.item(), bg=bg.item())
        else:
            loss, rec = loss_terms(out, t, m, wt, tz, a.w_mr, a.w_slope)
    if a.aux_mix:
        loss = aux_mix.add_loss(terms[0].new_zeros(()) if loss is None else loss, rec, terms, a.aux_mix)
    if a.aux_mix or a.cand_mix:
        rec.update(n=len(m['g']) if m is not None else 0, loss=loss.item() if loss is not None else 0.)
    return loss, rec, out, t, tz


# ------------------------------------------------------------------------------------------------ pass-2 held-out
def make_pattern_hold(gen, n=30, nb=16, seed=909, pert_model='v1', *, halo=0):
    from simcode.simulate.batches import heldout_to
    H = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        for i in range(n):
            o = gen.illumination_batch(nb, mix='paper', pair_curr=True, pert_model=pert_model)
            if halo:
                fields = ('frames', 'illum_input', 'gt', 'calib_i')
                o = heldout_to({k: o[k] for k in fields if k in o}, 'cpu')
            H.append(o)
    return H


@torch.no_grad()
def eval_pattern_hold(det, head, col, H, il_on=True, halo=0):
    from simcode.simulate.batches import heldout_to
    was = head.training; head.eval()
    acc = {}
    for o in H:
        if halo: o = heldout_to(o, dev)
        il = o['illum_input'] if il_on else torch.zeros_like(o['illum_input'])
        dd = detector_maps(det, o['frames'], il, return_features=isinstance(head, EmitterNetDenseDet))
        c, nbr, lgm = candidates_from_maps(dd, k=candidate_count(dd['logit'].shape[-1], halo))
        c5 = dict(c, logit=torch.where(c['logit'] >= 0, c['logit'], torch.full_like(c['logit'], -float('inf'))))
        m = match_gt(o, c5, halo=halo)
        if m is None: continue
        p_own = torch.sigmoid(lgm[m['b'], m['iy'], m['ix']])
        template = col[o['calib_i']] if isinstance(col, list) else col
        out = apply_to_candidates(head, template, o['frames'], il, m['b'], m['iy'], m['ix'], m['x'], m['y'],
                                  nbr, p_own, det_features=dd.get('features'))
        G = o['gt']; g = m['g']; Ig = G['phot'][g]
        ep = torch.stack([out['x'] - G['x'][g], out['y'] - G['y'][g]], 1)
        z = ep / out['lsxy'].exp()
        nll, _ = nll_joint(Ig, out['I'].float(), out['L'].float(), out['C'].float(), -z)
        ph = Ig.sum(1); nnd = m['nn']
        eI = ((out['I'] - Ig).abs().sum(1) / Ig.sum(1).clamp(min=1))
        for nm, (a, b) in (('nn<1.5', (0, 1.5)), ('nn1.5-2.5', (1.5, 2.5)), ('nn>2.5', (2.5, 1e9))):
            for pl, phh in ((200, 700), (700, 2000), (2000, 1e9)):
                mm = (nnd >= a) & (nnd < b) & (ph >= pl) & (ph < phh)
                if not mm.any(): continue
                k = f'{nm}|{pl}-{phh:.0f}'
                r = acc.setdefault(k, dict(n=0, nll=0.0, eI=[], e2=0.0, z2=0.0))
                r['n'] += int(mm.sum()); r['nll'] += float(nll[mm].sum()); r['eI'].append(eI[mm].cpu())
                if not uses_psf(head):
                    r.setdefault('pred', []).append(out['I'][mm].cpu())
                    r.setdefault('truth', []).append(Ig[mm].cpu())
                    r.setdefault('isolated', []).append((nnd[mm] >= 2.).cpu())
                r['e2'] += float((ep[mm] ** 2).sum()); r['z2'] += float((z[mm] ** 2).sum())
    if was: head.train()
    result = {}
    for key, row in sorted(acc.items()):
        n = row['n']
        result[key] = dict(n=n, nll_I=row['nll']/n, eI_med=float(torch.cat(row['eI']).median()),
                           prior_rmse_nm=float(np.sqrt(row['e2']/(2*n)))*108.33,
                           prior_zrms=float(np.sqrt(row['z2']/(2*n))))
        if 'pred' in row:
            result[key].update(modulation_metrics(torch.cat(row['pred']), torch.cat(row['truth']), torch.cat(row['isolated'])))
    return result


# ------------------------------------------------------------------------------------------------ training
def parser():
    ap = argparse.ArgumentParser(description='trainer of the emitter network (pass 1 and pass 2)')
    ap.add_argument('--size', type=int, default=64, help='side of the supervised square')
    ap.add_argument('--halo', type=int, default=0, help='simulate context on each side of the supervised square')
    ap.add_argument('--out', default='')
    ap.add_argument('--illum', type=int, default=None, help='1: pass-2 network (illumination inputs); default: from --detector / --init')
    ap.add_argument('--detector', default=None, help="detector of the candidates (pass 1 default 'pretrain_detector_pass1.pt'; required for pass 2)")
    ap.add_argument('--init', default=None, help='start checkpoint (pass 1 default: none; pass 2 default: the default model\'s pass-1 network)')
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--pct', type=float, default=None)          # OneCycle pct_start
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--data_seed', type=int, help='optional independent seed at the start of the simulated training stream')
    ap.add_argument('--eval_every', type=int, default=None)
    ap.add_argument('--log_every', type=int, default=200)
    ap.add_argument('--ckpt_every', type=int, default=None)
    ap.add_argument('--w_mr', type=float, default=2.0)
    ap.add_argument('--w_slope', type=float, default=50.0)
    ap.add_argument('--emitter_arch', choices=('patch', 'dense', 'dense_frame', 'dense_det'))
    ap.add_argument('--readout', choices=('psf', 'free'), default='psf')
    ap.add_argument('--trunk', choices=('dense', 'unet1', 'unet2'))
    mix = ap.add_mutually_exclusive_group()
    mix.add_argument('--aux_mix', type=float, default=0., metavar='W', help='training-only pixel count and mixture weight')
    mix.add_argument('--cand_mix', action='store_true', help='train the joint Gaussian with a two-pixel candidate mixture')
    ap.add_argument('--unet_ch', type=int, nargs=3, default=UNET_CH, help='full, half and quarter resolution widths')
    ap.add_argument('--unet_norm', choices=('pixel', 'batch'), default='pixel',
                    help='U-Net normalization. With free readout, batch also uses BatchNorm2d '
                         'in the candidate residual blocks and per-frame readout.')
    ap.add_argument('--frame_unet_ch', type=int, nargs=3, help='unet2 frame encoder widths (default follows --unet_ch)')
    ap.add_argument('--frame_ch', type=int, default=FRAME_CH, help='cached features per frame for unet2')
    ap.add_argument('--head_ch', type=int, default=16, help='dense projection and candidate width')
    ap.add_argument('--head_blocks', type=int, default=0, help='candidate residual blocks after the dense conditioning conv')
    ap.add_argument('--ch', type=int, help='trunk width (patch/dense: 96, dense_frame/dense_det: 16)')
    ap.add_argument('--bf16', type=int, default=1)
    # the PSF of the simulator (in-situ calibration json; a comma list = a mixture, simulate/batches.TrainingBatches calib; the
    # PSF-template column follows the batch's calib)
    ap.add_argument('--calib', default='')
    # emitter brightness noise of the simulator 'c,c_a' or 'c_lo:c_hi,c_a' (c drawn uniformly per batch) (a dataset's measured
    # values; simulate/batches.TrainingBatches bnoise);
    # '' = the presets' (pass 1) / pass-2 defaults
    ap.add_argument('--bnoise', default='')
    # optimizer (simcode/util/optim.py): adamw (default, wd 1e-4) | lion (wd 1e-3, betas 0.9 / 0.99; pass a smaller --lr, e.g. / 3-10)
    ap.add_argument('--opt', default='adamw', choices=('adamw', 'lion'))
    ap.add_argument('--wd', type=float, help='override optimizer weight decay')
    ap.add_argument('--sched', choices=SCHEDULES, default='onecycle')
    ap.add_argument('--step_every', type=int, help='steps between learning rate reductions with --sched step')
    ap.add_argument('--gamma', type=float, default=0.5, help='learning rate multiplier with --sched step')
    # training ranges 'lo,hi': ON-emitter density (/px^2) and mean on-time (frames); pass 2 '' = the batch defaults (g13: 3,80)
    ap.add_argument('--dens', default=None)
    ap.add_argument('--tau', default=None)
    # pass 1
    ap.add_argument('--hold', default=None, help='held-out patches (python -m simcode.emitter.heldout; default simcode_out/emitter_heldout/heldout4.pt if it exists, else none)')
    ap.add_argument('--pair_frac', type=float, default=0.25)
    ap.add_argument('--med', default='40,2500')
    ap.add_argument('--nnw', type=int, default=1)
    # pass 2
    ap.add_argument('--no_illum', type=int, default=0)       # control: same data / schedule, illumination inputs zeroed
    ap.add_argument('--pert_model', default='real')         # pattern-error model of the input estimate (illumination.MODELS; the
                                                            # recipe's first pass-2 stage: v1)
    ap.add_argument('--hold_v1', type=int, default=0)       # also a held-out set with the v1 error model (n batches)
    ap.add_argument('--check', type=int, default=0, help='1: zero-init check only')
    return ap


def infer_illum(a):
    """--illum default: a pass-2 detector (--detector) or a pass-2 init checkpoint -> 1"""
    from simcode.detector.model import is_pass2 as det_is_pass2
    if a.detector and det_is_pass2(torch.load(config.resolve(a.detector), map_location='cpu', weights_only=False)['model']): return 1
    if a.init and is_pass2(torch.load(config.resolve(a.init), map_location='cpu', weights_only=False)['model']): return 1
    return 0


def main(argv=None, *, checkpoint_callback=None):
    a = parser().parse_args(argv)
    if a.readout == 'free':
        a.w_mr = a.w_slope = 0.
    if a.emitter_arch is None:
        a.emitter_arch = 'patch' if a.trunk is None and a.readout == 'psf' else 'dense'
    a.trunk = a.trunk or ('unet2' if a.readout == 'free' else 'dense')
    if not math.isfinite(a.aux_mix) or a.aux_mix < 0:
        raise SystemExit('--aux_mix must be finite and nonnegative')
    if a.frame_unet_ch is not None and a.trunk != 'unet2':
        raise SystemExit('--frame_unet_ch requires --trunk unet2')
    if a.sched == 'step' and (not a.step_every or a.step_every < 1 or not 0 < a.gamma <= 1):
        raise SystemExit('--sched step requires positive --step_every and 0 < --gamma <= 1')
    if a.trunk != 'dense' and a.emitter_arch != 'dense':
        raise SystemExit('--trunk unet1/unet2 requires a dense emitter')
    if a.halo < 0: raise SystemExit('--halo must be nonnegative')
    if a.size < 1: raise SystemExit('--size must be positive')
    if a.check: return check()
    if not a.out or not a.calib: raise SystemExit('--out and --calib are required')
    if a.illum is None: a.illum = infer_illum(a)
    if a.ch is None: a.ch = 16 if a.emitter_arch in ('dense_frame', 'dense_det') else 96
    if a.emitter_arch != 'patch' and a.init is None:
        a.init = ""  # the shipped patch weights have different convolution shapes
    for k, v in DEFAULTS[a.illum].items():
        if getattr(a, k) is None: setattr(a, k, v)
    if a.illum and not a.detector: raise SystemExit('--detector is required for a pass-2 network')
    from simcode.util.proctitle import set_title; set_title('train-p2head' if a.illum else 'train-head')     # name in nvidia-smi / ps
    if a.illum:
        train_pass2(a)
    else:
        train_pass1(a, checkpoint_callback=checkpoint_callback)


def train_pass1(a, *, checkpoint_callback=None):
    from simcode.simulate.batches import TrainingBatches, Z_RANGE_UM, Z_UNIF, BRIGHT_TAIL
    from simcode.emitter.heldout import default_path, HOLD5_NAME, eval_hold, validate_halo
    from simcode.detector.model import load as load_det
    from simcode.detector.select import select_subpixel
    hold = default_path(4, a.emitter_arch != 'patch', a.halo)
    if a.hold is None and os.path.isfile(hold): a.hold = hold
    args = dict(vars(a), arch=ARCH, paper=1, bright_tail=','.join(f'{v:g}' for v in BRIGHT_TAIL))
    if not a.aux_mix: args.pop('aux_mix')
    if not a.cand_mix: args.pop('cand_mix')
    args.update(z3d=1, z_range_um=list(Z_RANGE_UM), z_unif=Z_UNIF)
    torch.manual_seed(a.seed)
    det, _ = load_det(a.detector)
    if a.emitter_arch == 'dense_det':
        args['det_ch'] = det.head[-1].in_channels
    side = a.size + 2*a.halo
    gen = TrainingBatches(side, side, 6, seed=a.seed, calib=[config.resolve(c) for c in a.calib.split(',')], bnoise=bnoise_of(a))
    args.update(heights=gen.heights())
    os.makedirs(a.out, exist_ok=True); json.dump(args, open(a.out + '/args.json', 'w'), indent=1)
    head = load_for_training(a.init, False, a.ch, bool(a.bf16), a.emitter_arch, a.head_ch,
                             args.get('det_ch', 48), head_blocks=a.head_blocks, trunk=a.trunk, unet_ch=a.unet_ch,
                             frame_ch=a.frame_ch, frame_unet_ch=a.frame_unet_ch, readout=a.readout, unet_norm=a.unet_norm, aux_mix=a.aux_mix)
    col = PSFCol(gen.rs['0.5nM'].sim) if a.readout == 'psf' else None
    cols = [PSFCol(r['0.5nM'].sim) for r in gen.rsm] if col is not None and getattr(gen, 'calibs', None) else None
    Hd = torch.load(a.hold, weights_only=False) if a.hold else None
    if Hd is not None: validate_halo(Hd, a.halo)
    sc5 = Hd is not None and (os.path.basename(a.hold) == HOLD5_NAME or 'rs25p' in Hd)
    tau_r = tuple(float(v) for v in a.tau.split(','))
    dens = tuple(float(v) for v in a.dens.split(',')); med = tuple(float(v) for v in a.med.split(','))
    opt = make_optimizer(head.parameters(), a.opt, a.lr, a.wd)
    sched = make_scheduler(opt, vars(a), a.steps)
    log = open(a.out + '/log.jsonl', 'a'); elog = open(a.out + '/eval.jsonl', 'a')
    t0 = time.time(); acc = {}; IS, GS = [], []
    monitor = EmitterMonitor(head)
    if a.data_seed is not None: torch.manual_seed(a.data_seed)
    for step in range(a.steps + 1):
        with torch.no_grad():
            o = gen.emitter_batch(a.batch, dens=dens, med_photons=med, pair_frac=a.pair_frac, pair_curr=True, paper=True, tau_r=tau_r,
                                  bright_tail=BRIGHT_TAIL)
            if cols is not None: col = cols[o['calib_i']]
            fr = o['frames']
            dd = detector_maps(det, fr, return_features=isinstance(head, EmitterNetDenseDet))
            lgm = dd['logit'].float(); lgm = lgm[:, 0] if lgm.dim() == 4 else lgm
            c = select_subpixel(lgm, dd['dxy'].float(), candidate_count(side, a.halo), p_min=NBR_PMIN, radius=0.7)
            kp = torch.isfinite(c['logit'])
            nbr = nbr_map(lgm, *(c[k][kp] for k in ('b', 'iy', 'ix', 'x', 'y', 'logit')))
            c5 = dict(c, logit=torch.where(c['logit'] >= 0, c['logit'], torch.full_like(c['logit'], -float('inf'))))   # targets p >= 0.5
            m = match_gt(o, c5, halo=a.halo)
        if m is None and not (a.aux_mix or a.cand_mix):
            sched.step(); continue
        sim = gen.rsm[o['calib_i']]['0.5nM'].sim if getattr(gen, 'calibs', None) else gen.rs['0.5nM'].sim
        loss, rec, out, t, tz = training_objective(a, head, col, o, None, c, m, nbr, lgm, dd.get('features'), sim, monitor)
        step_log(head, opt, sched, loss, rec, out, t, tz, acc, IS, GS, monitor)
        if step % a.log_every == 0 or step == a.steps:
            r = log_record(step, t0, sched, acc, IS, GS, **monitor.flush())
            log.write(json.dumps(r) + '\n'); log.flush(); print(json.dumps(r), flush=True)
            check_emitter_divergence(r)
        if Hd is not None and step % a.eval_every == 0:
            ev = eval_hold(head, Hd, band=(200, 2000), extra=True, detector=det) if sc5 else eval_hold(head, Hd, detector=det)
            elog.write(json.dumps(dict(step=step, t=round(time.time() - t0), **ev)) + '\n'); elog.flush()
            print('EVAL', step, json.dumps({s: ev[s].get('all', ev[s].get('nn1.5-2.5')) for s in ev}), flush=True)
        if step % a.ckpt_every == 0 and step > 0:
            ckpt_save(dict(model=head.state_dict(), args=args, step=step), a.out + f'/ckpt_{step}.pt')
            if checkpoint_callback is not None:
                checkpoint_callback(head, det, step)
    ckpt_save(dict(model=head.state_dict(), args=args, step=a.steps), a.out + '/final.pt')


def step_log(head, opt, sched, loss, rec, out, t, tz, acc, IS, GS, monitor):
    """optimizer step (skipped for a non-finite loss) + the running log accumulation"""
    opt.zero_grad(set_to_none=True)
    if loss is not None and torch.isfinite(loss):
        loss.backward()
        monitor.grad_norm(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0))
        opt.step()
    elif loss is not None:
        acc['nonfinite'] = acc.get('nonfinite', 0) + 1
    sched.step()
    with torch.no_grad():
        if t is not None:
            Ig = t['Ig']
            IS.append(out['I'].detach()); GS.append(Ig)
            rec.update(z_metrics(out, t['tx'], t['ty'], tz, Ig.sum(1)))
        for k, v in rec.items():
            acc[k] = acc.get(k, 0) + v
        acc['_n'] = acc.get('_n', 0) + 1


def log_record(step, t0, sched, acc, IS, GS, **extra):
    nn_ = acc.pop('_n', 1)
    slope = mod_slope(torch.cat(IS), torch.cat(GS)) if IS else None
    IS.clear(); GS.clear()
    # Coverage counters are totals over the log window, including entirely missed batches.
    totals = {k: acc.pop(k) for k in ('mix_covered', 'mix_skipped', 'mix_edges') if k in acc}
    r = dict(step=step, t=round(time.time() - t0), lr=sched.get_last_lr()[0], slope=slope, **extra, **totals,
             **{k: v / nn_ for k, v in acc.items()})
    acc.clear()
    return r


def train_pass2(a):
    from simcode.simulate.batches import TrainingBatches, P_STD
    from simcode.detector.model import load as load_det
    from simcode.emitter.model import load as load_net
    a.p_std = P_STD          # share of SIMCODE-pattern FOVs (fixed recipe, models/README.md; stored in args)
    args = dict(vars(a), arch=ARCH)
    if not a.aux_mix: args.pop('aux_mix')
    if not a.cand_mix: args.pop('cand_mix')
    torch.manual_seed(a.seed)
    side = a.size + 2*a.halo
    gen = TrainingBatches(side, side, 6, seed=a.seed, calib=[config.resolve(c) for c in a.calib.split(',')], bnoise=bnoise_of(a), p_std=a.p_std)
    psub = {}
    if a.dens: psub['dens'] = tuple(float(v) for v in a.dens.split(','))
    if a.tau: psub['tau_r'] = tuple(float(v) for v in a.tau.split(','))
    det, _ = load_det(a.detector)
    if a.emitter_arch == 'dense_det':
        args['det_ch'] = det.head[-1].in_channels
    os.makedirs(a.out, exist_ok=True); json.dump(args, open(a.out + '/args.json', 'w'), indent=1)
    head = load_for_training(a.init, True, a.ch, bool(a.bf16), a.emitter_arch, a.head_ch,
                             args.get('det_ch', 48), head_blocks=a.head_blocks, trunk=a.trunk, unet_ch=a.unet_ch,
                             frame_ch=a.frame_ch, frame_unet_ch=a.frame_unet_ch, readout=a.readout, unet_norm=a.unet_norm, aux_mix=a.aux_mix)
    cols = None
    if a.readout == 'psf':
        cols = ([PSFCol(r['0.5nM'].sim) for r in gen.rsm] if getattr(gen, 'calibs', None)
                else PSFCol(gen.rs['0.5nM'].sim))
    Hd = make_pattern_hold(gen, pert_model=a.pert_model, halo=a.halo)
    Hv1 = make_pattern_hold(gen, n=a.hold_v1, seed=919, halo=a.halo) if a.hold_v1 else None
    ilon = not a.no_illum
    # references: the default model's pass-1 network on its pass-1 detector's candidates (config.EMITTER / config.DETECTOR; evaluation
    # only), and the initial network on this detector
    ref = {}
    if a.readout == 'psf':
        det1, _ = load_det(config.model(config.DETECTOR))
        ref['p1_ref'] = eval_pattern_hold(det1, load_net(config.model(config.EMITTER)), cols, Hd, halo=a.halo)
        del det1
    ref['init'] = eval_pattern_hold(det, head, cols, Hd, ilon, halo=a.halo)
    if Hv1: ref['init_v1'] = eval_pattern_hold(det, head, cols, Hv1, ilon, halo=a.halo)
    json.dump(ref, open(a.out + '/eval_ref.json', 'w'), indent=1)
    opt = make_optimizer(head.parameters(), a.opt, a.lr, a.wd)
    sched = make_scheduler(opt, vars(a), a.steps)
    log = open(a.out + '/log.jsonl', 'a'); elog = open(a.out + '/eval.jsonl', 'a')
    t0 = time.time(); acc = {}; IS, GS = [], []
    monitor = EmitterMonitor(head)
    if a.data_seed is not None: torch.manual_seed(a.data_seed)
    for step in range(a.steps + 1):
        with torch.no_grad():
            o = gen.illumination_batch(a.batch, mix='paper', pair_curr=True, pert_model=a.pert_model, **psub)
            col = cols[o['calib_i']] if isinstance(cols, list) else cols
            fr = o['frames']; il = o['illum_input'] if ilon else torch.zeros_like(o['illum_input'])
            dd = detector_maps(det, fr, il, return_features=isinstance(head, EmitterNetDenseDet))
            c, nbr, lgm = candidates_from_maps(dd, k=candidate_count(side, a.halo))
            c5 = dict(c, logit=torch.where(c['logit'] >= 0, c['logit'], torch.full_like(c['logit'], -float('inf'))))
            m = match_gt(o, c5, halo=a.halo)
        if m is None and not (a.aux_mix or a.cand_mix):
            sched.step(); continue
        sim = gen.rsm[o['calib_i']]['0.5nM'].sim if getattr(gen, 'calibs', None) else gen.rs['0.5nM'].sim
        loss, rec, out, t, tz = training_objective(a, head, col, o, il, c, m, nbr, lgm, dd.get('features'), sim, monitor)
        step_log(head, opt, sched, loss, rec, out, t, tz, acc, IS, GS, monitor)
        if step % a.log_every == 0 or step == a.steps:
            r = log_record(step, t0, sched, acc, IS, GS, w_il=float(head.cin_il.weight.abs().mean()), **monitor.flush())
            log.write(json.dumps(r) + '\n'); log.flush(); print(json.dumps(r), flush=True)
            check_emitter_divergence(r)
        if step % a.eval_every == 0 and step > 0:
            ev = eval_pattern_hold(det, head, cols, Hd, ilon, halo=a.halo)
            if Hv1: ev['v1'] = eval_pattern_hold(det, head, cols, Hv1, ilon, halo=a.halo)
            elog.write(json.dumps(dict(step=step, t=round(time.time() - t0), **ev)) + '\n'); elog.flush()
            print('EVAL', step, json.dumps(ev), flush=True)
        if step % a.ckpt_every == 0 and step > 0:
            ckpt_save(dict(model=head.state_dict(), args=args, step=step), a.out + f'/ckpt_{step}.pt')
    ckpt_save(dict(model=head.state_dict(), args=args, step=a.steps), a.out + '/final.pt')


def check():
    """zero-init check: a pass-2 network from the default model's pass-1 network == that network (pass-1 detector candidates)"""
    from simcode.simulate.batches import TrainingBatches, P_STD
    from simcode.detector.model import load as load_det
    from simcode.emitter.model import load as load_net
    torch.manual_seed(0)
    gen = TrainingBatches(64, 64, 6, seed=0, p_std=P_STD)
    o = gen.illumination_batch(4, pair_curr=True)
    det, _ = load_det(config.model(config.DETECTOR))
    col = PSFCol(gen.rs['0.5nM'].sim)
    c, nbr, lgm = detect_candidates(det, o['frames'], o['illum_input'])
    p = torch.sigmoid(c['logit'])
    h0 = load_net(config.model(config.EMITTER)); h1 = load_for_training(config.model(config.EMITTER), True).eval()
    with torch.no_grad():
        a = apply_to_candidates(h0, col, o['frames'], o['illum_input'], c['b'], c['iy'], c['ix'], c['x'], c['y'], nbr, p)
        b = apply_to_candidates(h1, col, o['frames'], o['illum_input'], c['b'], c['iy'], c['ix'], c['x'], c['y'], nbr, p)
    print(len(p), 'cands; max |dI|', float((a['I'] - b['I']).abs().max()), 'max |dx|', float((a['x'] - b['x']).abs().max()))


if __name__ == '__main__':
    main()
