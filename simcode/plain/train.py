"""Plain scene and model recipe for the shared trainer; CLI: detector or emitter --config FILE --out DIR."""
import argparse
import os
import numpy as np
import torch

from simcode.util.optim import OPTIMIZERS, SCHEDULES
from simcode.emitter.monitor import modulation_metrics
from simcode.detector import model as dmodel
from simcode.training.evaluation import eval_detector, heldout
from simcode.emitter.model import (ARCH as EM_ARCH, UNET_CH, FRAME_CH, PP, apply_to_candidates, build_emitter,
                                  detector_maps, candidates_from_maps)
from simcode.plain import config as pconf
from simcode.plain.simulate import PlainSim
from simcode.training import loop
from simcode.training.emitter import proposals
from simcode.setups.plain import scene_source

dev = 'cuda'


def make_sim(c, size, halo=0):
    if size < 1 or halo < 0:
        raise ValueError("size must be positive and halo nonnegative")
    size += 2 * halo
    return PlainSim(c['psf'], c['psf_weights'], size, size, c['window'], **pconf.sim_kw(c))


class Template:
    """PSF template column of the emitter network: the config's first PSF at the centre of the training z range (sim.zr)
    on the PP x PP patch"""
    def __init__(self, psf, z):
        self.psf, self.z = psf.resized(PP), float(z)

    @classmethod
    def of_config(cls, c):
        from simcode import psf as spsf
        from simcode.plain.simulate import RANGES
        zr = tuple(c['sim'].get('zr', RANGES['zr']))
        return cls(spsf.calib_psf(c['psf'][0], PP, device=dev, z_range=zr), 0.5 * (zr[0] + zr[1]))

    def __call__(self, off):
        with torch.no_grad():
            return self.psf.render(torch.cat([off, torch.full_like(off[:, :1], self.z)], 1))


def hold_batches(sim, n, nb, seed):
    return heldout(sim.scene, n, nb, seed)


def train_detector(c, out, init='', *, config_file=None):
    from simcode.training.provenance import run
    return run(out, dict(config=c, stage='detector', init=init), [*c['psf'], init, config_file],
               c['detector'].get('smoke', False), lambda: _detector(c, out, init))


def _detector(c, out, init):
    from simcode.util.proctitle import set_title; set_title('plain-detector')
    d = c['detector']; T = c['window']
    halo = d.get('halo', 0)
    os.makedirs(out, exist_ok=True)
    args = dict(arch=dmodel.ARCH, up=1, inp='stem', T=T, ch=[48, 96, 160], stem_ch=16, shared_frame_ch=d.get('shared_frame_ch', 0),
                norm=d.get('norm', 'group'), halo=halo, plain=1, config=c, init=init)
    loop.seed(d['seed'], d.get('deterministic'))
    sim = make_sim(c, d['size'], halo)
    net = dmodel.build(args).to(dev)
    if init:
        sd = torch.load(init, map_location=dev, weights_only=False)['model']
        if sd['cin.weight'].shape == net.cin.weight.shape: net.load_state_dict(sd)
        else: dmodel.init_T(net, sd)
    Hd = hold_batches(sim, 16, 16, 777)
    source = scene_source(c, sim)
    loop.train(net, source, d, args, out, validation_scenes=Hd,
               evaluate=lambda: eval_detector(net, Hd, source=source, halo=halo))


def candidates(det, fr):
    return plain_candidates(detector_maps(det, fr))


def plain_candidates(dd, k=1024):
    return candidates_from_maps(dd, k)


@torch.no_grad()
def eval_emitter(head, det, source, H, px_nm, halo=0):
    T = source.T
    was = head.training; head.eval(); acc = {}
    for o in H:
        _, m, nbr, logits, features = proposals(source, o, det, head, halo, False)
        if m is None: continue
        b, iy, ix = m['b'], m['iy'], m['ix']
        out = apply_to_candidates(head, source.column(o), o['frames'], None, b, iy, ix, m['x'], m['y'],
                                  nbr, logits[b, iy, ix].sigmoid(), det_features=features)
        gt, g = o['gt'], m['g']
        Ig = gt['phot'][g]
        ph = Ig[:, T // 2]
        ex, ey = out['x'] - gt['x'][g], out['y'] - gt['y'][g]
        sx, sy = out['lsxy'][:, 0].exp(), out['lsxy'][:, 1].exp()
        zc = out['z']
        var_z = out['lsz'].exp() ** 2 + (out['bz'][:, 0] * sx) ** 2 + (out['bz'][:, 1] * sy) ** 2
        ez = zc - source.z_px(o, gt['z'][g])
        for nm, (a, b) in (('<700', (0, 700)), ('700-2000', (700, 2000)), ('2000-5000', (2000, 5000)), ('>5000', (5000, 1e9))):
            mm = (ph >= a) & (ph < b) & (m['nn'] >= 2.0)
            if not mm.any(): continue
            r = acc.setdefault(nm, dict(n=0, e2=0.0, z2=0.0, ez2=0.0, zz2=0.0, eI=[]))
            r['n'] += int(mm.sum()); r['e2'] += float((ex[mm] ** 2 + ey[mm] ** 2).sum() / 2)
            r['z2'] += float(((ex[mm] / sx[mm]) ** 2 + (ey[mm] / sy[mm]) ** 2).sum() / 2)
            r['ez2'] += float((ez[mm] ** 2).sum()); r['zz2'] += float((ez[mm] ** 2 / var_z[mm]).sum())
            if getattr(head, 'readout_mode', 'psf') == 'free':
                r.setdefault('pred', []).append(out['I'][mm].cpu())
                r.setdefault('truth', []).append(Ig[mm].cpu())
            r['eI'].append(((out['I'][mm, T // 2] - ph[mm]) / ph[mm]).cpu())
    if was: head.train()
    res = {}
    for k, r in acc.items():
        n = r['n']; eI = torch.cat(r['eI'])
        res[k] = dict(n=n, xy_rmse_nm=round(float(np.sqrt(r['e2'] / n)) * px_nm, 2), xy_zrms=round(float(np.sqrt(r['z2'] / n)), 3),
                      z_rmse_nm=round(float(np.sqrt(r['ez2'] / n)) * px_nm, 2), z_zrms=round(float(np.sqrt(r['zz2'] / n)), 3),
                      I_bias=round(float(eI.median()), 4))
        if 'pred' in r:
            res[k].update(modulation_metrics(torch.cat(r['pred']), torch.cat(r['truth']), torch.ones(n, dtype=torch.bool)))
    return res


def train_emitter(c, out, detector, init='', *, config_file=None):
    from simcode.training.provenance import run
    return run(out, dict(config=c, stage='emitter', detector=detector, init=init), [*c['psf'], detector, init, config_file],
               c['emitter'].get('smoke', False), lambda: _emitter(c, out, detector, init))


def _emitter(c, out, detector, init):
    from simcode.util.proctitle import set_title; set_title('plain-emitter')
    e = c['emitter']; T = c['window']
    os.makedirs(out, exist_ok=True)
    if e.get('readout') == 'free':
        e = dict(e, w_mr=0., w_slope=0.)
        if e.get('arch', 'patch') == 'patch':
            e['arch'] = 'dense'
        e.setdefault('trunk', 'unet2')
        c = dict(c, emitter=e)
    halo = e.get('halo', 0)
    args = dict(arch=EM_ARCH, emitter_arch=e.get('arch', 'patch'), halo=halo, T=T, ch=e['ch'], bf16=1,
                readout=e.get('readout', 'psf'), trunk=e.get('trunk', 'dense'), unet_ch=e.get('unet_ch', UNET_CH), frame_ch=e.get('frame_ch', FRAME_CH),
                unet_norm=e.get('unet_norm', 'pixel'),
                head_ch=e.get('head_ch', 16), head_blocks=e.get('head_blocks', 0), dxy_range=e.get('dxy_range', 0.5),
                z3d=1, plain=1, config=c, detector=os.path.abspath(detector), init=init)
    loop.seed(e['seed'], e.get('deterministic'))
    sim = make_sim(c, e['size'], halo)
    det, det_args = dmodel.load(detector)
    det.requires_grad_(bool(e.get('joint_detector')))
    if det.T != T:
        raise ValueError(f'detector window {det.T} does not match config window {T}')
    if args['emitter_arch'] == 'dense_det':
        args['det_ch'] = det.head[-1].in_channels
    if args['readout'] == 'free':
        args.update(w_mr=0., w_slope=0.)
        args.update({k: e[k] for k in ('free_photon_limit', 'free_photon_start') if k in e})
    args.update({k: e[k] for k in ('z_sigma_max', 'z_sigma_start') if k in e})
    col = Template(sim.psf, sum(sim.p['zr']) / 2) if args['readout'] == 'psf' else None
    source = scene_source(c, sim, col)
    if e.get('derive_scaling'): args.update(source.scaling(args['readout'] == 'free'))
    if e.get('frame_unet_ch') is not None: args['frame_unet_ch'] = e['frame_unet_ch']
    head = build_emitter(args, illum=False).to(dev)
    if init:
        state = torch.load(init, map_location=dev, weights_only=False)['model']
        if args['readout'] == 'free' and 'free_photon_limit' in state and state['free_photon_limit'].item() != head.free_photon_limit.item():
            raise ValueError('Free intensity range must match the initial checkpoint')
        head.load_state_dict(state)
    Hd = hold_batches(sim, 16, 16, 909)
    loop.train(head, source, e, args, out, detector=det, detector_args=det_args, validation_scenes=Hd,
               evaluate=lambda: eval_emitter(head, det, source, Hd, c['pixel_nm'], halo))


def main(argv=None):
    ap = argparse.ArgumentParser(description='trainers of the plain-SMLM networks')
    ap.add_argument('net', choices=('detector', 'emitter'))
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--detector', default='', help='emitter: the trained plain detector')
    ap.add_argument('--init', default='')
    ap.add_argument('--opt', default=None, choices=OPTIMIZERS, help='override of the config optimizer (detector / emitter opt: adamw | lion; '
                    'simcode/util/optim.py; Lion: pass lr / 3 in the config)')
    ap.add_argument('--emitter_arch', dest='arch', choices=('patch', 'dense', 'dense_det'))
    ap.add_argument('--readout', choices=('psf', 'free'))
    ap.add_argument('--trunk', choices=('dense', 'unet1', 'unet2', 'shared_unet2'))
    ap.add_argument('--unet_ch', type=int, nargs=3)
    ap.add_argument('--unet_norm', choices=('pixel', 'batch'))
    ap.add_argument('--frame_unet_ch', type=int, nargs=3)
    ap.add_argument('--frame_ch', type=int)
    ap.add_argument('--norm', choices=('group', 'pixel'), help='detector normalization')
    ap.add_argument('--halo', type=int, help='simulated context on each side of the supervised square')
    ap.add_argument('--size', type=int, help='side of the supervised square')
    ap.add_argument('--ch', type=int, help='emitter trunk width')
    ap.add_argument('--head_ch', type=int, help='dense projection and candidate width')
    ap.add_argument('--head_blocks', type=int, help='candidate residual blocks after the dense conditioning conv')
    ap.add_argument('--steps', type=int, default=None, help='override of the config steps (smoke runs)')
    ap.add_argument('--lr', type=float, help='override of the config lr (peak lr of onecycle, start lr of step)')
    ap.add_argument('--wd', type=float, help='override of the optimizer weight decay (default: simcode/util/optim.WEIGHT_DECAY)')
    ap.add_argument('--sched', choices=SCHEDULES, help='learning-rate schedule (simcode/util/optim.make_scheduler)')
    ap.add_argument('--step_every', type=int, help='step schedule: steps between lr multiplications by gamma')
    ap.add_argument('--batch', type=int, help='training windows per update')
    ap.add_argument('--ckpt_every', type=int, help='updates between checkpoints')
    ap.add_argument('--eval_every', type=int, help='updates between evaluations')
    ap.add_argument('--hold_steps', type=int, help='first step using the reduced learning rate')
    ap.add_argument('--gamma', type=float, help='step schedule: lr factor (default 0.5)')
    ap.add_argument('--nnw', type=int, choices=(0, 1))
    ap.add_argument('--dxy_range', type=float)
    ap.add_argument('--derive_scaling', action='store_true', default=None)
    loop.options(ap)
    loop.joint_options(ap)
    a = ap.parse_args(argv)
    c = pconf.load(a.config)
    if a.net == 'detector' and any(k in vars(a) for k in ('joint_detector', 'joint_det_lr', 'joint_det_weight')):
        ap.error('joint detector training options apply to the emitter stage')
    if a.net == 'detector' and any(v is not None for v in (a.arch, a.ch, a.head_ch, a.head_blocks, a.trunk, a.unet_ch, a.unet_norm, a.frame_unet_ch, a.frame_ch, a.readout, a.dxy_range, a.derive_scaling)):
        ap.error('emitter architecture and scaling options apply to the emitter')
    if a.net == 'emitter' and a.norm is not None:
        ap.error('--norm applies to the detector')
    if a.net == 'emitter' and a.arch is None and a.trunk is not None:
        a.arch = 'dense'
    routing = {'net', 'config', 'out', 'detector', 'init', 'steps'}
    c[a.net].update({k:v for k,v in vars(a).items() if k not in routing and v is not None})
    if a.steps is not None:
        c[a.net]['steps'] = a.steps
        for key in ('eval_every', 'ckpt_every'):
            c[a.net][key] = min(c[a.net][key], max(1, a.steps))
    if a.net == 'detector':
        train_detector(c, a.out, a.init, config_file=a.config)
    else:
        if not a.detector: raise SystemExit('--detector is required')
        train_emitter(c, a.out, a.detector, a.init, config_file=a.config)


if __name__ == '__main__':
    main()
