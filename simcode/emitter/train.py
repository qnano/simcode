"""Widefield emitter recipe and held-out evaluation for simcode.training.loop (pass 1 or 2)."""
import argparse, json, math, os
import numpy as np, torch
import torch.nn as nn
from simcode.util.optim import SCHEDULES
from simcode.training.losses import hard_regularizers, loss_terms
from simcode.training import loop
from simcode.training.evaluation import heldout
from simcode.simulate.scenes import sim_scene_source
from simcode.emitter.monitor import modulation_metrics
from simcode import config
from simcode.emitter.model import (build_emitter, UNET_CH, FRAME_CH, ARCH, PSFCol, nll_joint, pad_out,
                                   uses_psf, detect_candidates, detector_maps, candidates_from_maps,
                                   EmitterNetDenseDet, apply_to_candidates, aux_state, is_pass2)
from simcode.simulate.targets import candidate_count, match_gt

dev = 'cuda'
# defaults that differ between the passes (None in the parser)
DEFAULTS = {0: dict(detector=config.PRETRAIN_DETECTOR, init='', steps=100000, lr=5e-4, pct=0.05, seed=0, eval_every=2000, ckpt_every=10000,
                    tau='15,80', dens='0.0005,0.04'),
            1: dict(detector=None, init='', steps=40000, lr=1.5e-4, pct=0.1, seed=21, eval_every=4000,
                    ckpt_every=10000, tau='', dens='')}


def load_for_training(ck, illum, ch=None, bf16=True, emitter_arch="patch", head_ch=16, det_ch=48, head_blocks=0,
                      trunk='dense', unet_ch=UNET_CH, frame_ch=FRAME_CH, readout='psf', frame_unet_ch=None, unet_norm='pixel', aux_mix=0., **scale):
    """network to train from checkpoint ck (2D checkpoints get the zero z rows). illum: a pass-2 network; from a pass-1
    checkpoint its illumination weights are zero (it starts exactly at that network), from a pass-2 one it continues"""
    from simcode.config import resolve
    h = build_emitter(dict(ch=ch, bf16=bf16, emitter_arch=emitter_arch, head_ch=head_ch,
                           det_ch=det_ch, head_blocks=head_blocks, trunk=trunk, unet_ch=unet_ch, frame_ch=frame_ch,
                           frame_unet_ch=frame_unet_ch, unet_norm=unet_norm, readout=readout, aux_mix=aux_mix, **scale), illum).to(dev)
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


# ------------------------------------------------------------------------------------------------ pass-2 held-out
def make_pattern_hold(gen, n=30, nb=16, seed=909, pert_model='v1', *, halo=0):
    from simcode.simulate.batches import heldout_to
    def draw(nb):
        o = gen.illumination_batch(nb, mix='paper', pair_curr=True, pert_model=pert_model)
        if not halo: return o
        fields = ('frames', 'illum_input', 'gt', 'calib_i')
        return heldout_to({k:o[k] for k in fields if k in o}, 'cpu')
    return heldout(draw, n, nb, seed)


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
    ap.add_argument('--init', default=None, help='start checkpoint (default: from scratch)')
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
    ap.add_argument('--trunk', choices=('dense', 'unet1', 'unet2', 'shared_unet2'))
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
    ap.add_argument('--ref_detector', default=argparse.SUPPRESS)
    ap.add_argument('--ref_emitter', default=argparse.SUPPRESS)
    ap.add_argument('--photon_scale', type=float, default=1.)
    ap.add_argument('--no_bright_tail', action='store_true')
    ap.add_argument('--bgr', help='lo,hi: scene background range, photoelectrons/px/frame, log-uniform (default 1,30)')
    ap.add_argument('--hold_steps', type=int)
    loop.options(ap)
    loop.joint_options(ap)
    ap.add_argument('--derive_scaling', action='store_true', default=argparse.SUPPRESS)
    ap.add_argument('--dxy_range', type=float, default=argparse.SUPPRESS)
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
    if a.frame_unet_ch is not None and a.trunk not in ('unet2', 'shared_unet2'):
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
    for k, v in DEFAULTS[a.illum].items():
        if getattr(a, k) is None: setattr(a, k, v)
    if a.illum and not a.detector: raise SystemExit('--detector is required for a pass-2 network')
    from simcode.util.proctitle import set_title; set_title('train-p2head' if a.illum else 'train-head')     # name in nvidia-smi / ps
    from simcode.training.provenance import run, pattern_inputs
    if not a.illum and a.hold is None:
        from simcode.emitter.heldout import default_path
        hold = default_path(4, a.emitter_arch != 'patch', a.halo)
        if os.path.isfile(hold): a.hold = hold
    references = ()
    if a.illum and a.readout == 'psf':
        references = (config.resolve(getattr(a, 'ref_detector', config.DETECTOR)),
                      config.resolve(getattr(a, 'ref_emitter', config.EMITTER)))
        if not all(os.path.isfile(path) for path in references):
            if hasattr(a, 'ref_detector') or hasattr(a, 'ref_emitter'):
                raise FileNotFoundError(f'missing pass-1 evaluation reference {references}')
            references = ()
    paths = pattern_inputs(a.calib.split(','))
    paths.extend(config.resolve(p) for p in (a.init, a.detector, a.hold) if p)
    run(a.out, dict(vars(a)), paths + list(references), getattr(a, 'smoke', False), lambda: train(a, checkpoint_callback, references))


def train(a, checkpoint_callback=None, references=()):
    from simcode.simulate.batches import TrainingBatches, Z_RANGE_UM, Z_UNIF, BRIGHT_TAIL, P_STD, parse_bnoise
    from simcode.detector.model import load as load_det
    from simcode.emitter.heldout import HOLD5_NAME, eval_hold, validate_halo
    from simcode.emitter.model import load_pair
    if a.illum:
        a.p_std = P_STD
    args = dict(vars(a), arch=ARCH)
    args.pop('smoke', None)
    if not a.aux_mix: args.pop('aux_mix')
    if not a.cand_mix: args.pop('cand_mix')
    loop.seed(a.seed, args.get('deterministic'))
    if not a.illum:
        args.update(paper=1, bright_tail=None if a.no_bright_tail else ','.join(f'{v:g}' for v in BRIGHT_TAIL), z3d=1,
                    z_range_um=list(Z_RANGE_UM), z_unif=Z_UNIF)
        det, det_args = load_det(a.detector)
    side = a.size + 2*a.halo
    gen = TrainingBatches(side, side, 6, seed=a.seed, calib=[config.resolve(c) for c in a.calib.split(',')],
                          bnoise=parse_bnoise(a.bnoise), p_std=args.get('p_std'),
                          photon_scale=a.photon_scale, bright_tail=not a.no_bright_tail,
                          bgr=tuple(map(float, a.bgr.split(','))) if a.bgr else None)
    if a.illum: det, det_args = load_det(a.detector)
    else: args.update(heights=gen.heights())
    if a.emitter_arch == 'dense_det': args['det_ch'] = det.head[-1].in_channels
    source = sim_scene_source(a, gen, emitter=True)
    if args.get('derive_scaling'): args.update(source.scaling(a.readout == 'free'))
    extra = {k:args[k] for k in ('z_sigma_max','z_sigma_start','dxy_range','free_photon_limit','free_photon_start') if k in args}
    head = load_for_training(a.init, bool(a.illum), a.ch, bool(a.bf16), a.emitter_arch, a.head_ch,
                             args.get('det_ch', 48), head_blocks=a.head_blocks, trunk=a.trunk, unet_ch=a.unet_ch,
                             frame_ch=a.frame_ch, frame_unet_ch=a.frame_unet_ch, readout=a.readout,
                             unet_norm=a.unet_norm, aux_mix=a.aux_mix, **extra)
    evaluate = None
    if a.illum:
        Hd = make_pattern_hold(gen, pert_model=a.pert_model, halo=a.halo)
        Hv1 = make_pattern_hold(gen, n=a.hold_v1, seed=919, halo=a.halo) if a.hold_v1 else None
        def evaluate():
            ev = eval_pattern_hold(det, head, source.template, Hd, not a.no_illum, halo=a.halo)
            if Hv1: ev['v1'] = eval_pattern_hold(det, head, source.template, Hv1, not a.no_illum, halo=a.halo)
            return ev
        ref = {}
        if references:
            refdet, refhead = references
            det1, head1 = load_pair(refdet, refhead)
            ref['p1_ref'] = eval_pattern_hold(det1, head1, source.template, Hd, halo=a.halo)
            del det1, head1
        ref['init'] = evaluate()
        if Hv1: ref['init_v1'] = ref['init'].pop('v1')
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, 'eval_ref.json'), 'w') as f: json.dump(ref, f, indent=1)
    elif a.hold:
        Hd = torch.load(a.hold, weights_only=False)
        validate_halo(Hd, a.halo)
        extra = dict(band=(200,2000), extra=True) if os.path.basename(a.hold) == HOLD5_NAME or 'rs25p' in Hd else {}
        evaluate = lambda: eval_hold(head, Hd, detector=det, **extra)
    from simcode.training.evaluation import heldout
    draw = sim_scene_source(a, gen, emitter=True).batch
    validation = heldout(draw, 1, a.batch, a.seed + 701) if a.eval_every > 0 else ()
    loop.train(head, source, vars(a), args, a.out, detector=det, detector_args=det_args, evaluate=evaluate, eval_initial=not a.illum,
               checkpoint_callback=checkpoint_callback, validation_scenes=validation)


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
