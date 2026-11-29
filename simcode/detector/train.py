"""Widefield detector recipe and held-out evaluation for simcode.training.loop (pass 1 or 2)."""
import argparse, json, os
import torch
from simcode.training import loop
from simcode.training.losses import loss_of
from simcode.training.evaluation import eval_detector as eval_pattern_hold, heldout
from simcode.simulate.scenes import sim_scene_source
from simcode import config
from simcode.detector.model import ARCH, build, is_pass2
from simcode.simulate.targets import detector_targets, gt_nn, weights, supervised_targets

dev = 'cuda'
# defaults that differ between the passes (None in the parser)
DEFAULTS = {0: dict(lr=1e-3, seed=0), 1: dict(lr=3e-4, seed=11)}


def load_for_training(ck, illum, norm=None):
    """detector to train from checkpoint ck: illum = a pass-2 detector (from a pass-1 checkpoint: the illumination weights
    zero, it starts exactly at that detector; from a pass-2 one: continued)"""
    c = torch.load(config.resolve(ck), map_location=dev, weights_only=False)
    p2 = is_pass2(c['model'])
    if p2 and not illum: raise ValueError(f'{ck}: a pass-2 detector cannot be trained as a pass-1 detector')
    args = dict(c.get('args') or {})
    if norm is not None:
        args['norm'] = norm
    if illum:
        net = build(args, illum=True).to(dev)
        if p2: net.load_state_dict(c['model'])
        else: net.load_pass1(c['model'])
        return net
    net = build(args).to(dev); net.load_state_dict(c['model'])
    return net


# ------------------------------------------------------------------------------------------------ pass-2 held-out
def make_pattern_hold(gen, n=24, nb=16, seed=777, *, halo=0):
    from simcode.simulate.batches import heldout_to
    def draw(nb):
        o = gen.illumination_batch(nb, mix='paper', pair_sep=(0.3, 3.0))
        batch = dict(frames=o['frames'], illum=o['illum_input'], gt=o['gt'], nb=nb)
        return heldout_to(batch, 'cpu') if halo else batch
    return heldout(draw, n, nb, seed)


# ------------------------------------------------------------------------------------------------ training
def parser():
    ap = argparse.ArgumentParser(description='trainer of the detector (pass 1 and pass 2)')
    ap.add_argument('--out', default='')
    ap.add_argument('--shared_frame_ch', type=int, help='use a shared per-frame U-Net of this output width')
    ap.add_argument('--norm', choices=('group', 'pixel'), help='default: initialization checkpoint norm, or group from scratch')
    ap.add_argument('--illum', type=int, default=None, help='1: pass-2 detector (illumination inputs); default: that of --init')
    ap.add_argument('--init', default='', help='start checkpoint (pass-1 or pass-2 detector; default: from scratch)')
    ap.add_argument('--pass1_ref', default='', help='pass 2: pass-1 detector of the held-out reference (default: a pass-1 --init checkpoint, if supplied)')
    ap.add_argument('--steps', type=int, default=40000)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--halo', type=int, default=0, help='real simulated context on each side of the supervised square')
    ap.add_argument('--size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--w_off', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--pct', type=float, default=0.05)
    ap.add_argument('--ckpt_every', type=int, default=5000)
    # the PSF of the simulator (in-situ calibration json; a comma list = a mixture, simulate/batches.TrainingBatches calib)
    ap.add_argument('--calib', default='')
    # emitter brightness noise of the simulator 'c,c_a' or 'c_lo:c_hi,c_a' (c drawn uniformly per batch) (a dataset's measured
    # values; simulate/batches.TrainingBatches bnoise);
    # '' = the presets' (pass 1) / pass-2 defaults
    ap.add_argument('--bnoise', default='')
    # optimizer (simcode/util/optim.py): adamw (default, wd 1e-4) | lion (wd 1e-3, betas 0.9 / 0.99; pass a smaller --lr, e.g. / 3-10)
    ap.add_argument('--opt', default='adamw', choices=('adamw', 'lion'))
    # ('' = the batch defaults) training ranges 'lo,hi': ON-emitter density (/px^2); pass 2 also the mean on-time (frames)
    ap.add_argument('--dens', default='')
    ap.add_argument('--tau', default='')
    # pass 1
    ap.add_argument('--nnw', type=int, default=1)
    # pass 2
    ap.add_argument('--eval_every', type=int, default=2500)
    ap.add_argument('--no_illum', type=int, default=0)     # control: same data / schedule, illumination inputs zeroed
    ap.add_argument('--check', type=int, default=0, help='1: zero-init check only')
    ap.add_argument('--stats', type=int, default=0, help='n > 0: training-mix statistics of n pass-1 batches only')
    ap.add_argument('--photon_scale', type=float, default=1.)
    ap.add_argument('--no_bright_tail', action='store_true')
    ap.add_argument('--bgr', help='lo,hi: scene background range, photoelectrons/px/frame, log-uniform (default 1,30)')
    ap.add_argument('--sched', choices=('onecycle', 'step'), default='onecycle')
    ap.add_argument('--step_every', type=int)
    ap.add_argument('--wd', type=float)
    ap.add_argument('--gamma', type=float, default=.5)
    ap.add_argument('--hold_steps', type=int)
    loop.options(ap)
    ap.add_argument('--p_std', type=float, default=argparse.SUPPRESS)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.halo < 0: raise SystemExit('--halo must be nonnegative')
    if a.check: return check()
    if a.stats: return stats(a.stats)
    if not a.out or not a.calib: raise SystemExit('--out and --calib are required')
    init = a.init
    ck = torch.load(config.resolve(init), map_location='cpu', weights_only=False) if init else {}
    if a.illum is None:
        a.illum = int(bool(ck) and is_pass2(ck['model']))
    source = ck.get('args') or {}
    if a.norm is None:
        a.norm = source.get('norm', 'group')
    a.ch = source.get('ch', [48, 96, 160])
    if init and a.shared_frame_ch not in (None, source.get('shared_frame_ch', 0)):
        raise ValueError('Shared frame width must match the initial detector checkpoint')
    a.shared_frame_ch = source.get('shared_frame_ch', 0) if a.shared_frame_ch is None else a.shared_frame_ch
    a.stem_ch = source.get('stem_ch', 16)
    del ck
    for k, v in DEFAULTS[a.illum].items():
        if getattr(a, k) is None: setattr(a, k, v)
    from simcode.util.proctitle import set_title; set_title('train-detector-pass2' if a.illum else 'train-detector')     # name in nvidia-smi / ps
    from simcode.training.provenance import run, pattern_inputs
    paths = pattern_inputs(a.calib.split(','))
    paths.extend(config.resolve(p) for p in (a.init, a.pass1_ref) if p)
    run(a.out, dict(vars(a)), paths, getattr(a, 'smoke', False), lambda: train(a))


def train(a):
    from simcode.simulate.batches import TrainingBatches, P_STD, P_STD_DEDICATED, parse_bnoise
    from simcode.detector.model import load
    args = vars(a)
    args.update(arch=ARCH, up=1)
    if not a.illum: args['fch'] = 32
    elif getattr(a, 'p_std', None) is None:
        cont = a.init and is_pass2(torch.load(config.resolve(a.init), map_location='cpu', weights_only=False)['model'])
        a.p_std = P_STD if cont else P_STD_DEDICATED
    loop.seed(a.seed, args.get('deterministic'))
    side = a.size + 2*a.halo
    gen = TrainingBatches(side, side, 6, seed=a.seed, calib=[config.resolve(c) for c in a.calib.split(',')],
                          bnoise=parse_bnoise(a.bnoise), p_std=args.get('p_std'),
                          photon_scale=a.photon_scale, bright_tail=not a.no_bright_tail,
                          bgr=tuple(map(float, a.bgr.split(','))) if a.bgr else None)
    net = load_for_training(a.init, a.illum, a.norm) if a.init else build(args, illum=bool(a.illum)).to(dev)
    source = sim_scene_source(a, gen)
    evaluate = None
    if a.illum:
        Hd = make_pattern_hold(gen, halo=a.halo)
        if a.no_illum:
            for h in Hd: h['illum'] = torch.zeros_like(h['illum'])
        evaluate = lambda: eval_pattern_hold(net, Hd, halo=a.halo)
        ref = {}
        ref_path = a.pass1_ref or (a.init if a.p_std == P_STD_DEDICATED else '')
        if ref_path:
            det1, _ = load(ref_path)
            ref['pass1_ref'] = eval_pattern_hold(det1, Hd, halo=a.halo)
            del det1
        ref['pass2_init'] = evaluate()
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, 'eval_ref.json'), 'w') as f: json.dump(ref, f, indent=1)
    from simcode.training.evaluation import heldout
    draw = sim_scene_source(a, gen).batch
    validation = heldout(draw, 1, a.batch, a.seed + 701) if a.eval_every > 0 else ()
    loop.train(net, source, args, args, a.out, evaluate=evaluate, validation_scenes=validation)


def stats(n):
    """pass-1 training-mix statistics: target photon fraction in 500-5k, nn-bin fractions"""
    from simcode.simulate.batches import TrainingBatches, EM_PHOTONS
    torch.manual_seed(7)
    gen = TrainingBatches(64, 64, 6, seed=0)
    P, NN = [], []
    for i in range(n):
        o = gen.detector_batch(16, em_photons=EM_PHOTONS)
        label, ign, tid, off = detector_targets(o, 1, 64, 64)
        gi = tid[label > 0]
        P.append(o['gt']['phot'].sum(1)[gi]); NN.append(gt_nn(o['gt'])[gi])
    P = torch.cat(P); NN = torch.cat(NN)
    print('targets', len(P), 'frac 500-5k', float(((P >= 500) & (P < 5000)).float().mean()),
          '<500', float((P < 500).float().mean()), '>5k', float((P >= 5000).float().mean()))
    for lo, hi in ((0, 1.5), (1.5, 2.5), (2.5, 4), (4, 1e9)):
        print(f'nn {lo}-{hi}', float(((NN >= lo) & (NN < hi)).float().mean()))


def check():
    """zero-init check: a pass-2 detector from the default model's pass-1 detector == that detector on a realistic batch"""
    from simcode.simulate.batches import TrainingBatches, P_STD
    from simcode.detector.model import load as load_det
    torch.manual_seed(0)
    gen = TrainingBatches(64, 64, 6, seed=0, p_std=P_STD)
    o = gen.illumination_batch(4)
    det1, _ = load_det(config.DETECTOR); p2 = load_for_training(config.DETECTOR, True).eval()
    with torch.no_grad():
        a = det1(o['frames']); b = p2(o['frames'], o['illum_input'])
    print('max |dlogit|', float((a['logit'] - b['logit']).abs().max()), 'max |ddxy|', float((a['dxy'] - b['dxy']).abs().max()))
    print('illum maps', o['illum_input'].shape, float(o['illum_input'][:, :6].std()), float(o['illum_input'][:, 6:].std()))
    print('patt err phase', float((o['patt_input'][..., 2] - o['patt'][..., 2]).std()), 'depth', float((o['patt_input'][..., 3] - o['patt'][..., 3]).mean()))


if __name__ == '__main__':
    main()
