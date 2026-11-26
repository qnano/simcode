"""Replay one complete Tubulin SIMCODE stage using the read-only DECODE fork.

python -m examples.baselines.decode_replay STREAM/emitter --dry-run
python -m examples.baselines.decode_replay STREAM/emitter --out decode-emitter.pt
python -m examples.baselines.decode_replay --live RUN/train/emitter/args.json --steps N --out decode.pt

--live draws the scenes from the same simulator and recipe as that SIMCODE stage (its stored config), with SIMCODE's
labels, instead of an exported stream: the same training distribution without hundreds of GB of packets. The training
stream uses its own seed; the validation batches are fixed and seeded separately.

Export with all_labels and export_scenes. One packet is one update. The fork's
reference.yaml provides the network, optimizer and validation-driven schedule.
Frames and photon labels are already in detected photoelectrons. Keep the full
context through the network and apply the loss only to the supervised square.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

EDGES = [0, 100, 200, 500, 1000, 2000, 5000, np.inf]


def batch_count(folder):
    manifest = json.loads((folder/'stream.json').read_text())
    if not manifest.get('complete') or manifest.get('batches', 0) <= 0:
        raise ValueError(f'{folder}: incomplete or empty stream')
    if manifest.get('all_labels') is False:
        raise ValueError(f'{folder}: exact replay requires an all_labels stage')
    return manifest['batches']


def packet(path, threshold):
    if isinstance(path, dict):
        return _packet(path, 'live packet', threshold)
    with np.load(path, allow_pickle=False) as p:
        return _packet(p, path, threshold)


def _packet(p, path, threshold):
    if (('photon_unit' in p and str(p['photon_unit']) != 'detected photoelectrons') or
            ('z_unit' in p and str(p['z_unit']) != 'um')):
        raise ValueError(f'{path}: unsupported photon or z units')
    frames, bg, halo = p['frames'], p['bg'], int(p['halo'])
    b, t, h, w = frames.shape
    if t != 3 or p['target_frames'].tolist() != [1] or bg.shape != frames.shape:
        raise ValueError(f'{path}: expected three context frames and centre-frame background and labels')
    if h != w or halo < 0 or 2*halo >= h:
        raise ValueError(f'{path}: invalid supervised square')
    x, y = p['gt_x'], p['gt_y']
    phot = p['gt_phot'][:, 1]
    fov = p['gt_fov']
    emitter_ids = p['gt_id'] if 'gt_id' in p else np.arange(len(fov))
    if len(np.unique(emitter_ids)) != len(fov):
        raise ValueError(f'{path}: emitter IDs must be unique within the packet')
    if np.any((fov < 0) | (fov >= b)):
        raise ValueError(f'{path}: invalid emitter FOV')
    inside = ((x.round() >= halo) & (x.round() < w-halo) &
              (y.round() >= halo) & (y.round() < h-halo))
    eligible = inside & (p['gt_onf'][:, 1] >= float(p['min_on']))
    decode = eligible & (phot >= threshold)  # PhotonFilter.forward in the fork
    labelled = p['gt_label']
    counts = np.stack([np.histogram(phot[m], EDGES)[0] for m in
                       (labelled, decode, inside & (phot >= threshold))])
    if not np.array_equal(decode, labelled):
        raise ValueError(f'{path}: label IDs differ {np.flatnonzero(decode != labelled)[:20].tolist()}, '
                         f'DECODE threshold {threshold}, SIMCODE {float(p["min_phot"])}; '
                         f'bins {EDGES[:-1]}, SIMCODE {counts[0].tolist()}, DECODE {counts[1].tolist()}')
    ids = np.flatnonzero(eligible)
    targets = np.stack((phot[ids], x[ids]-halo, y[ids]-halo, p['gt_z'][ids]*1000), axis=1)
    return SimpleNamespace(frames=frames, bg=bg[:, 1, halo:h-halo, halo:w-halo],
                           ids=emitter_ids[ids], fov=fov[ids], targets=targets, labels=emitter_ids[labelled],
                           photons=phot[labelled], halo=halo, size=h-2*halo,
                           counts=counts)


class Live:
    """Scenes of a SIMCODE plain stage, drawn live: the simulator and labels of its stored config (args.json)."""
    def __init__(self, args_json, seed, batch=None, size=None, halo=None, bg=None):
        """bg: override of the background range (photoelectrons / px / frame); default: the stored config's sim.bg (the range SIMCODE trained on).
        size / halo: the supervised square and the context border simulated around it (default: the stored config's, 64 + 16).
        The scene distribution (emitter density per area, photons, background, PSF) is the config's whatever the geometry: a smaller
        size / halo 0 simulates the same scenes on a smaller frame."""
        import torch
        from simcode.plain import train
        from simcode.setups.plain import scene_source
        a = json.loads(Path(args_json).read_text())
        c = a['config']
        e = c['emitter']
        self.halo, self.batch = int(e.get('halo', 0) if halo is None else halo), int(batch or e['batch'])
        self.size = int(e['size'] if size is None else size)
        from simcode.plain.simulate import RANGES
        if bg is not None:
            c = dict(c, sim=dict(c.get('sim') or {}, bg=list(bg)))
        self.source = scene_source(c, train.make_sim(c, self.size, self.halo))
        self.generator_seed = seed
        sim_bg = (c.get('sim') or {}).get('bg') or RANGES['bg']      # the nominal background range of the scenes (photoelectrons / px / frame), SIMCODE's own
        self.bg_range = tuple(map(float, sim_bg))
        torch.manual_seed(seed)

    def packets(self, n, seed=None):
        import torch
        if seed is not None:
            torch.manual_seed(seed)
        from simcode.training.scenes import scene_packet
        for _ in range(n):
            with torch.no_grad():                      # leave no_grad before yielding: the consumer trains
                q = scene_packet(self.source, self.source.batch(self.batch), self.halo)
            yield q


class SimLive(Live):
    """Widefield / SIM scenes of SIMCODE's pass-1 emitter recipe (simcode.setups.widefield.scene_source, emitter=True), drawn
    live from a widefield stage's args.json (the emitter's, or the detector's: simulator, PSF file, photon scale, bright tail).

    The DECODE view follows the paper's m1809 DECODE (dec_common.VARIANTS / train_v3.py presets m1809v6): the pattern-free sum of the
    6-frame SIM cycle is ONE DECODE frame, and the three channels are three consecutive sums (18 simulated frames, DECODE's
    channels_in 3); the supervised window is the centre sum. The scene is SIMCODE's own (same simulator, PSF, camera, brightness
    noise, photon scale), only simulated over 3 windows so that the context exists. The label rule is SIMCODE's, applied to the
    centre window: >= 1 frame on, >= min_phot (60) window photons, round(x), round(y) inside the supervised square.
    Frames and photons are in detected photoelectrons (SIMCODE units); z in um.
    """
    WINDOW, NWIN = 6, 3
    label_min = 60.

    def __init__(self, args_json, seed, batch=None, calib=None, size=None, halo=None, bg=None):
        import torch
        from simcode import config
        from simcode.setups.widefield import scene_source
        from simcode.simulate.batches import TrainingBatches, parse_bnoise, BGR
        a = json.loads(Path(args_json).read_text())
        # the detector's halo is 0; the pass-1 emitter trains with halo 16 (supervised 64 x 64 square, 16 px context)
        self.halo = int(a.get('halo') or 16) if halo is None else int(halo)
        self.size = int(a.get('size', 64)) if size is None else int(size)
        self.batch = int(batch or a.get('batch', 16))
        side = self.size + 2*self.halo
        calib = calib or a['calib']
        # background range per frame: the override (bg, per 6-sum), else the stage's own --bgr (the config's train.bgr), else the generator default
        bgr = ([v/self.WINDOW for v in bg] if bg is not None else
               tuple(map(float, a['bgr'].split(','))) if a.get('bgr') else None)
        self.gen = TrainingBatches(side, side, self.WINDOW*self.NWIN, seed=int(a.get('seed', 0)), bgr=bgr,
                                   calib=[config.resolve(c) for c in str(calib).split(',')],
                                   bnoise=parse_bnoise(a.get('bnoise', '')), photon_scale=float(a.get('photon_scale', 1.)),
                                   bright_tail=not a.get('no_bright_tail', False), preset=a.get('preset'))
        e = SimpleNamespace(dens=a.get('dens') or '0.0005,0.04', tau=a.get('tau') or '15,80', illum=0, no_illum=0,
                            med=a.get('med') or '40,2500', pair_frac=float(a.get('pair_frac', .25)), readout='free',
                            pert_model='v1', bnoise=a.get('bnoise', ''))
        self.source = scene_source(e, self.gen, emitter=True)
        self.min_on, self.label_min = self.source.min_on, self.source.min_phot
        self.photon_scale = self.gen.photon_scale
        self.bg_range = tuple(self.WINDOW*v for v in self.gen.bgr or BGR)        # per 6-frame sum: the per-frame range x 6
        self.generator_seed = seed
        torch.manual_seed(seed)

    def packet(self, scene):
        """DECODE packet (the layout of decode_replay.packet) of one simulated scene of 3 windows."""
        import torch
        W, N = self.WINDOW, self.NWIN
        def tn(v): return v.detach().cpu().numpy()
        def windows(v, reduce=torch.sum):            # [..., N*W, H, W] -> [..., N, H, W]
            return reduce(v.reshape(*v.shape[:-3], N, W, *v.shape[-2:]), -3)
        gt = scene['gt']
        frames, bg = tn(windows(scene['frames'])), tn(windows(scene['bg']))
        phot = tn(gt['phot'].reshape(-1, N, W).sum(-1))
        onf = tn(gt['onf'].reshape(-1, N, W).sum(-1))
        h, w = frames.shape[-2:]
        x, y = tn(gt['x']), tn(gt['y'])
        mid = N//2
        label = ((np.round(x) >= self.halo) & (np.round(x) < w-self.halo) & (np.round(y) >= self.halo) & (np.round(y) < h-self.halo)
                 & (phot[:, mid] >= self.label_min) & (onf[:, mid] >= self.min_on))
        return dict(frames=frames.astype(np.float32), bg=bg.astype(np.float32), halo=self.halo, target_frames=np.array([mid]),
                    gt_x=x, gt_y=y, gt_z=tn(gt['z']), gt_phot=phot, gt_fov=tn(gt['fov']), gt_id=np.arange(len(x)), gt_onf=onf,
                    min_on=self.min_on, min_phot=self.label_min, gt_label=label)

    def packets(self, n, seed=None):
        import torch
        if seed is not None:
            torch.manual_seed(seed)
        for _ in range(n):
            with torch.no_grad():
                scene = self.source.batch(self.batch)
            yield self.packet(scene)


def replay(folder, threshold, consume=None, *, live=None, steps=None):
    n = steps if live is not None else batch_count(folder)
    stream = live.packets(n) if live is not None else (folder/f'{i:08d}.npz' for i in range(n))
    counts = np.zeros((3, len(EDGES)-1), dtype=np.int64)
    geometry = None
    for step, item in enumerate(stream):
        q = packet(item, threshold)
        shape = (len(q.frames), q.size, q.halo)
        if geometry and geometry != shape:
            raise ValueError(f'{folder}: batch shape or halo changed at {step}')
        geometry = shape
        counts += q.counts
        if consume:
            consume(step, q)
    b, size, halo = geometry
    return dict(steps=n, batches=n, batch_size=b, core=size, halo=halo, supervised_pixels=n*b*size**2,
                photon_bins_lower=EDGES[:-1], simcode=counts[0].tolist(), decode=counts[1].tolist(),
                photon_only_inside_core=counts[2].tolist())


WARMUP = 512
DEAD_CHECK = 25          # steps between dead-network checks in the first epoch after a (re)initialisation


def warmup_lr(base, n, steps=WARMUP):
    """lr to set before optimizer step number n (0-based); None once the warm-up is over (as train_v3.py wrap())."""
    if n < steps: return base*(0.01 + 0.99*n/steps)
    return base if n == steps else None


def epoch_batches(hp, batch):
    # Acquisition mode, no padding, three-frame context, drop_last=True.
    return max(1, (hp['pseudo_ds_size'] - 2) // batch)


class DecodeTrainer:
    def __init__(self, reference, training, validation, device, overrides=None):
        import torch
        from decode.neuralfitter.models import SigmaMUNet
        from decode.neuralfitter import scale_transform
        from decode.utils import param_io

        p = param_io.load_params(str(reference))
        hp = p.HyperParameter
        # Published DECODE configuration (the paper runs: out/paper2/decode/lutpsf/dec_m25v6/param_train.yaml, built by
        # ~/decode-fast/simcode_side/dec_common.make_param): depth_union 2 and init_custom True. Some decode2 revisions omit
        # init_custom from reference.yaml; set it explicitly. The Kaiming init is seed-dependent saturated at step 0, which
        # the published runs survive through the LR warm-up and the auto-restart below.
        hp.arch_param.depth_union = 2
        hp.arch_param.init_custom = True
        if getattr(training, 'label_min', None):                  # the label rule of the live scenes (SIMCODE min_phot)
            hp.emitter_label_photon_min = float(training.label_min)
        self.threshold = hp.emitter_label_photon_min
        if isinstance(validation, Live):
            self.valid = [packet(v, self.threshold) for v in validation.packets(8, seed=validation.generator_seed)]
            sample = [packet(v, self.threshold) for v in training.packets(8, seed=training.generator_seed + 1)]
            import torch
            torch.manual_seed(training.generator_seed)          # the training stream starts at its own seed
        else:
            self.valid = [packet(validation/f'{i:08d}.npz', self.threshold) for i in range(batch_count(validation))]
            # Estimate the fork's scaling inputs from the first training packets.
            # These packets are still consumed exactly once by the optimizer.
            sample = [packet(training/f'{i:08d}.npz', self.threshold) for i in range(min(8, batch_count(training)))]
        for key, value in (overrides or {}).items():
            if value is None: continue
            if key == 'init_custom': hp.arch_param.init_custom = bool(value)
            elif key == 'lr': hp.opt_param.lr = value
            elif key == 'scaling':                      # hand-set DECODE scaling (e.g. input_offset); the rest stays autoset
                for k, v in value.items(): setattr(p.Scaling, k, float(v))
            else: setattr(hp.learning_rate_scheduler_param, key, value)
        size = sample[0].size
        ph = np.concatenate([v.photons for v in sample])
        if not len(ph):
            raise ValueError('no positive labels in the training sample for DECODE scaling')
        p.Simulation.intensity_mu_sig = [float(ph.mean()), float(ph.std())]
        zmax = max(np.abs(v.targets[:, 3]).max(initial=0.) for v in sample)
        p.Simulation.emitter_extent[2] = [-max(zmax, 1.), max(zmax, 1.)]
        # DECODE sets input_offset / bg_max from the NOMINAL background range of the training simulation (autoset_scaling: mid of
        # bg_uniform, 1.2 x its upper end), not from the extremes of sampled maps (which would give the 1.8 .. 142 of 8 packets).
        nominal = getattr(training, 'bg_range', None)
        p.Simulation.bg_uniform = ([float(nominal[0]), float(nominal[1])] if nominal is not None else
                                   [float(min(v.bg.min() for v in sample)), float(max(v.bg.max() for v in sample))])
        p = param_io.autoset_scaling(p)
        p.Simulation.img_size = [size, size]
        p.Simulation.psf_extent = [[-.5, size-.5], [-.5, size-.5], None]
        p.Hardware.device = device
        self.hp = hp.to_dict()
        self.params = p
        self.device = device
        self.restarts = 0
        self.log_every = 0
        self._start = 0
        self.emitter_avg = float(np.mean([len(v.labels)/len(v.frames) for v in self.valid]))
        self.loss = None
        self._init_model()
        self.frame_scale = scale_transform.AmplitudeRescale.parse(p)
        self.target_scale = scale_transform.ParameterListRescale.parse(p)

    def _init_model(self):
        import torch
        from decode.neuralfitter.models import SigmaMUNet
        p, hp = self.params, self.params.HyperParameter
        self.net = SigmaMUNet.parse(p).to(self.device)
        self.loss = self.net.create_loss(p)
        self.opt = getattr(torch.optim, hp.optimizer)(self.net.parameters(), **hp.opt_param.to_dict())
        self.scheduler = getattr(torch.optim.lr_scheduler, hp.learning_rate_scheduler)(
            self.opt, **hp.learning_rate_scheduler_param.to_dict())
        # Published 512-step linear LR warm-up, lr/100 -> lr, exactly as the paper trainer
        # ~/decode-fast/simcode_side/train_v3.py (main(): `wrap(inst.optimizer)`, run with --warmup 512): the wrapped
        # optimizer.step sets every param group's lr before each step; from step WARMUP on, the plateau scheduler owns the lr.
        base, step0, n = hp.opt_param.lr, self.opt.step, [0]
        def step(*args, **kw):
            lr = warmup_lr(base, n[0])
            if lr is not None:
                for g in self.opt.param_groups: g['lr'] = lr
            n[0] += 1
            return step0(*args, **kw)
        self.opt.step = step

    def _dead(self):
        """True when the validation output p sits at its floor sigmoid(-8) at every supervised pixel: DECODE clamps the p logit to [-8, 8] in
        OutputLocsLayer, so no gradient reaches the net any more and the state is absorbing (a Kaiming-saturated init + the first
        large steps can end here; the epoch-end auto-restart only fires one epoch later, and only on the loss threshold)."""
        import torch
        was = self.net.training
        self.net.eval()
        with torch.no_grad():
            top = max(float(self.net(self.frame_scale.forward(torch.from_numpy(v.frames).float().to(self.device)).unsqueeze(2))
                            [:, 0, v.halo:v.halo+v.size, v.halo:v.halo+v.size].max()) for v in self.valid[:2])   # the supervised square
        self.net.train(was)
        return top < 2*float(torch.sigmoid(torch.tensor(-8.)))

    def _restart(self, step, why):
        ar = self.params.HyperParameter.auto_restart_param
        if self.restarts >= ar.num_restarts:
            raise ValueError(f'DECODE training aborted after {ar.num_restarts} restarts ({why})')
        self.restarts += 1
        print(f'{why}, re-initialising (DECODE auto-restart {self.restarts}) at step {step+1}', flush=True)
        self._init_model()
        self._start = step+1

    def objective(self, q):
        import torch
        from decode import EmitterSet
        from decode.neuralfitter.em_filter import PhotonFilter
        from decode.neuralfitter.target_generator import ParameterListTarget

        p = self.params
        if q.size != p.Simulation.img_size[0]:
            raise ValueError('training and validation need the same supervised square')
        fov = torch.from_numpy(q.fov).long()
        gt = torch.from_numpy(q.targets).float()
        em = EmitterSet(gt[:, 1:], gt[:, 0], fov, id=torch.from_numpy(q.ids), xy_unit='px')
        em = PhotonFilter(self.threshold).forward(em)
        if not np.array_equal(em.id.numpy(), q.labels):
            raise ValueError('fork PhotonFilter selected different emitter IDs')
        b = len(q.frames)
        counts = torch.bincount(em.frame_ix, minlength=b)
        # Eligibility uses SIMCODE pixel-centre rounding, including half-pixel
        # ties. The wider packing extent keeps every already-checked ID.
        extent = (-1., q.size)
        pack = ParameterListTarget(int(counts.max()), extent, extent, ix_low=0, ix_high=b-1)
        targets = self.target_scale.forward(*pack.forward(em, torch.from_numpy(q.bg)))
        if not torch.equal(targets[1].sum(1), counts):
            raise ValueError('fork target generator dropped a labelled emitter')
        device = p.Hardware.device
        x = self.frame_scale.forward(torch.from_numpy(q.frames).float().to(device))
        out = self.net(x.unsqueeze(2))
        s = slice(q.halo, q.halo+q.size)
        return self.loss(out[..., s, s], [v.to(device) for v in targets], None).mean()

    def update(self, step, q):
        import torch
        self.net.train()
        self.opt.zero_grad(set_to_none=True)
        loss = self.objective(q)
        if not torch.isfinite(loss):
            raise ValueError(f'non-finite DECODE loss at step {step}')
        loss.backward()
        if self.params.HyperParameter.grad_mod:
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), .03)
        self.opt.step()
        every = epoch_batches(self.hp, len(q.frames))
        r = step+1 - self._start                  # updates since the (re)initialisation
        if r == every:
            # DECODE auto-restart (decode.neuralfitter.train.live_engine / decode.instance: GMMHeuristicCheck with ref_epoch 1,
            # threshold auto_restart_param.restart_treshold): after the first training epoch, mean validation loss per frame
            # divided by the mean emitters per frame >= threshold -> re-initialise net, optimizer, scheduler and warm-up. The
            # stream is not rewound; the epoch count restarts as in the reference.
            self.net.eval()
            with torch.no_grad():
                score = sum(float(self.objective(v))*len(v.frames) for v in self.valid) / sum(len(v.frames) for v in self.valid)
            ar = self.params.HyperParameter.auto_restart_param
            if score/self.emitter_avg >= ar.restart_treshold:
                self._restart(step, f'pathological loss {score/self.emitter_avg:.1f} per emitter')
                return
        elif r < 4*every and r % DEAD_CHECK == 0 and self._dead():
            self._restart(step, 'dead network (every p logit clamped at -8: zero gradient, absorbing state)')
            return
        if self.log_every and (step+1) % self.log_every == 0:      # diagnostic only: no scheduler step
            self.net.eval()
            with torch.no_grad():
                score = sum(float(self.objective(v))*len(v.frames) for v in self.valid) / sum(len(v.frames) for v in self.valid)
            print(json.dumps(dict(step=step, check_validation_loss=score, lr=self.opt.param_groups[0]['lr'])), flush=True)
        # decode.instance starts training at epoch 0 and steps its scheduler from epoch 1.
        if r % every == 0 and r//every >= 2:
            self.net.eval()
            with torch.no_grad():
                score = sum(float(self.objective(v))*len(v.frames) for v in self.valid)
            value = score / sum(len(v.frames) for v in self.valid)
            self.scheduler.step(value)
            print(json.dumps(dict(step=step, validation_loss=value, lr=self.opt.param_groups[0]['lr'])), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stream', type=Path, nargs='?')
    parser.add_argument('--live', type=Path, help="a SIMCODE plain stage's args.json: draw its scenes live")
    parser.add_argument('--steps', type=int, help='--live: updates (one batch each)')
    parser.add_argument('--seed', type=int, default=20261122, help='--live: seed of the training stream (validation: seed + 7)')
    parser.add_argument('--lr', type=float, help='override of the reference learning rate')
    parser.add_argument('--patience', type=int, help='override of the plateau patience (epochs)')
    parser.add_argument('--cooldown', type=int, help='override of the plateau cooldown (epochs)')
    parser.add_argument('--log-every', type=int, default=0, help='also print the validation loss every N updates (diagnostic)')
    parser.add_argument('--save-every', type=int, default=0, help='also save the weights every N updates')
    parser.add_argument('--scaling', type=json.loads, help="hand-set DECODE scaling, e.g. '{\"input_offset\": 43, \"bg_max\": 96}' "
                        "(keys of Scaling; the unset ones stay autoset)")
    parser.add_argument('--batch', type=int, help='--live: scenes per update (default: the config batch)')
    parser.add_argument('--size', type=int, help="--live: supervised square of the simulated scenes (default: the stored config's; DECODE: 40)")
    parser.add_argument('--halo', type=int, help="--live: context border around it (default: the stored config's; DECODE: 0)")
    parser.add_argument('--init-custom', type=int, choices=(0, 1), help='override of DECODE init_custom (default: the published True)')
    parser.add_argument('--bg', type=lambda v: tuple(map(float, v.split(','))), help="--live: override of the background range, 'lo,hi' per 6-sum (SimLive) or per frame (plain Live); default: the stage's stored config (what SIMCODE trained on)")
    parser.add_argument('--decode-root', type=Path, default=Path.home()/'decode2')
    parser.add_argument('--out', type=Path, help='native DECODE state dict, with a .params.json alongside')
    parser.add_argument('--validation', type=Path, help='fixed exported validation stream (default STREAM/validation)')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    root = args.decode_root.expanduser().resolve()
    reference = root/'decode/utils/reference_files/reference.yaml'
    hp = yaml.safe_load(reference.read_text())['HyperParameter']
    threshold = hp['emitter_label_photon_min']
    live = valid_live = None
    if args.live:
        if args.steps is None or args.stream is not None:
            parser.error('--live needs --steps and no stream')
        kind = SimLive if 'config' not in json.loads(args.live.read_text()) else Live      # widefield / SIM stage vs plain
        live, valid_live = (kind(args.live, args.seed, args.batch, size=args.size, halo=args.halo, bg=args.bg),
                            kind(args.live, args.seed + 7, args.batch, size=args.size, halo=args.halo, bg=args.bg))
        threshold = getattr(live, 'label_min', None) or threshold
        nvalid = 8
    else:
        valid = args.validation or args.stream/'validation'
        nvalid = batch_count(valid) if valid.exists() else 0
    trainer = None
    if not args.dry_run:
        if args.out is None or not nvalid:
            parser.error('training needs --out and a validation stream')
        import torch
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(root))
        import decode
        if Path(decode.__file__).resolve().parent != root/'decode':
            raise ValueError('DECODE import did not resolve to --decode-root')
        overrides = dict(lr=args.lr, patience=args.patience, cooldown=args.cooldown, scaling=args.scaling,
                         init_custom=None if args.init_custom is None else bool(args.init_custom))
        if live is not None:
            trainer = DecodeTrainer(reference, live, valid_live, args.device, overrides)
        else:
            if valid.resolve() == args.stream.resolve():
                parser.error('the validation stream must be separate from the training stream')
            trainer = DecodeTrainer(reference, args.stream, valid, args.device, overrides)
    if live is not None and args.dry_run:
        args.steps = min(args.steps, 20)
    if trainer: trainer.log_every = args.log_every
    def consume(step, q):
        trainer.update(step, q)
        if args.save_every and step and step % args.save_every == 0:
            import torch
            torch.save(trainer.net.state_dict(), args.out.with_suffix(f'.step{step}.pt'))
    result = replay(args.stream, threshold, consume if trainer else None, live=live, steps=args.steps)
    if trainer and args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
    result.update(optimizer=hp['optimizer'], **hp['opt_param'], scheduler=hp['learning_rate_scheduler'],
                  **hp['learning_rate_scheduler_param'], epoch_batches=epoch_batches(hp, result['batch_size']),
                  validation_batches=nvalid, photon_threshold=threshold)
    if trainer:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(trainer.net.state_dict(), args.out)
        params = trainer.params.to_dict()
        params['HyperParameter']['batch_size'] = result['batch_size']
        params['Meta']['replay'] = result
        args.out.with_suffix('.params.json').write_text(json.dumps(params, indent=2, default=lambda v: v.item() if hasattr(v, 'item') else str(v)))
    print(json.dumps(result, default=lambda v: v.item() if hasattr(v, 'item') else str(v)))


if __name__ == '__main__':
    main()
