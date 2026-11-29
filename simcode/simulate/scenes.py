"""Scene sources keep the simulator, target frames and units together.

SceneSource / scene_packet: one scene batch with its labels and units. plain_scene_source: the plain-SMLM scenes of a stored
plain config (simulate.live.Live); sim_scene_source: the widefield / SIM scenes of the pass-1 recipe (simulate.live.SimLive, the
training scenes of the detection network and the joint intensity solve)."""
import json, math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from simcode.io.work import atomic_savez

from simcode.simulate.targets import assign, detector_targets, label_mask


def z_sigma_scaling(z_range, z_max):
    """(maximum, start) of sigma z for a training with z uniform over z_range, all in px. The maximum is DECODE's 3 z_max;
    the start is the sd of z before anything is known. The fixed 4.5 px cap saturated for good at a z range of 15 px:
    sigma started at 0.29 px, so Lion drove it through the cap, where the sigmoid has no gradient."""
    low, high = z_range
    return 3. * z_max, (high - low) / math.sqrt(12.)


@dataclass
class SceneSource:
    batch: Callable                 # batch(n) -> frames, bg, gt, optional illum_input
    T: int
    target_frame: int | None      # None means the whole window
    min_on: float
    min_phot: float
    k: int
    z_px: Callable                  # (scene, z_um) -> network px relative to focus
    z_range_px: tuple
    template: Callable | list | None = None       # a PSF column, or columns indexed by calib_i
    noise: dict | None = None

    def truth(self, scene):
        gt = scene['gt']
        if self.target_frame is None:
            return gt
        t = self.target_frame
        return dict(gt, onf=gt['onf'][:, t:t+1], phot=gt['phot'][:, t:t+1])

    def detector_targets(self, scene):
        h, w = scene['frames'].shape[-2:]
        if self.target_frame is None:
            return detector_targets(scene, 1, h, w, min_on=self.min_on, min_phot=self.min_phot)
        return assign(self.truth(scene), scene['nb'], h, w, self.min_on, self.min_phot)

    def column(self, scene):
        return self.template[scene['calib_i']] if isinstance(self.template, list) else self.template

    def scaling(self, free):
        """Use the simulated z support and a seeded sample of positive per-frame labels."""
        bounds = self.z_range_px
        maximum, start = z_sigma_scaling(bounds, max(map(abs, bounds)))
        values = dict(z_sigma_max=maximum, z_sigma_start=start)
        if free:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(31415)
                photons = []
                for _ in range(8):
                    scene = self.batch(8)
                    gt = self.truth(scene)
                    mask = label_mask(gt, *scene['frames'].shape[-2:], self.min_on, self.min_phot)
                    photons.append(gt['phot'][mask].flatten())
                ph = torch.cat(photons)
                ph = ph[(ph > 0) & torch.isfinite(ph)]
                if not ph.numel():
                    raise ValueError('cannot derive photon scaling from empty training labels')
                values.update(free_photon_start=float(ph.median()), free_photon_limit=1.2 * float(ph.max()))
        return values


def scene_packet(source, scene, halo=0):
    """The NumPy packet of one batch: frames, background, GT rows, SIMCODE's labels and units. GT indices refer to the
    original rows."""
    arrays = {k:scene[k] for k in ('frames', 'bg', 'rn', 'illum_input', 'patt', 'illum') if torch.is_tensor(scene.get(k))}
    arrays.update({'gt_'+k:v for k,v in scene['gt'].items() if torch.is_tensor(v)})
    # One row is one emitter for all T frames, including its off frames.
    arrays.setdefault('gt_id', torch.arange(len(scene['gt']['x']), dtype=torch.int64))
    arrays['gt_z_px'] = source.z_px(scene, scene['gt']['z'])
    arrays['gt_label'] = label_mask(source.truth(scene), *scene['frames'].shape[-2:], source.min_on, source.min_phot, halo)
    return dict(target_frames=np.arange(source.T) if source.target_frame is None else np.array([source.target_frame]),
                min_on=np.array(source.min_on), min_phot=np.array(source.min_phot), halo=np.array(halo),
                z_range_px=np.array(source.z_range_px), photon_unit=np.array('detected photoelectrons'), z_unit=np.array('um'),
                id_scope=np.array('packet'), noise=np.array(json.dumps(source.noise)),
                **{k:v.detach().cpu().numpy() for k,v in arrays.items()})


def export_scene(folder, step, source, scene, halo=0):
    """One atomic, pickle-free NumPy packet per consumed batch (scene_packet)."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    atomic_savez(str(folder / f'{step:08d}.npz'), **scene_packet(source, scene, halo))


def plain_scene_source(c, sim, template=None):
    """the plain-SMLM scenes of a plain config c (simcode/plain/config.py) on the simulator sim (plain.simulate.make_sim)"""
    d = c['detector']
    return SceneSource(sim.scene, sim.T, sim.T//2, d['min_on'], d['min_phot'], 1024,
                       lambda scene, z: sim.z_px(z), tuple(map(sim.z_px, sim.p['zr'])), template,
                       dict(camera='emccd', **c['camera']))


def sim_scene_source(a, gen, emitter=False):
    """the widefield / SIM scenes of the pass-1 recipe on the generator gen (simulate.batches.TrainingBatches); a = the stage's settings"""
    from simcode.emitter.model import PSFCol
    from simcode.simulate.batches import EM_PHOTONS, BRIGHT_TAIL, z_target_px
    ranges = {}
    if a.dens: ranges['dens'] = tuple(map(float, a.dens.split(',')))
    if a.tau: ranges['tau_r'] = tuple(map(float, a.tau.split(',')))
    group = gen.rsm if gen.calibs else [gen.rs]
    sims = [r['0.5nM'].sim for r in group]
    bounds = []
    for item in group:
        r = item['0.5nM']
        limits = (0., r.zmax) if r.zq is None else (float(r.zq[1][0]), float(r.zq[1][-1]))
        if r.zclip: limits = tuple(min(max(z, r.zclip[0]), r.zclip[1]) for z in limits)
        bounds.extend(z_target_px(z, r.sim) for z in limits)
    cols = [PSFCol(s) for s in sims] if emitter and a.readout == 'psf' else None
    if cols and not gen.calibs: cols = cols[0]
    index = 0

    def batch(n, preset=None):
        nonlocal index
        if a.illum:
            options = dict(pair_curr=True, pert_model=a.pert_model) if emitter else dict(pair_sep=(0.3, 3.0))
            mix = getattr(a, 'illum_mix', None) or ('paper' if emitter or index % 2 == 0 else 'det')
            index += 1
            o = gen.illumination_batch(n, mix=mix, **options, **ranges)
            if a.no_illum: o = dict(o, illum_input=torch.zeros_like(o['illum_input']))
            return o
        if emitter:
            options = {} if preset is None else {'preset': preset}
            return gen.emitter_batch(n, **options, med_photons=tuple(map(float, a.med.split(','))), pair_frac=a.pair_frac,
                                     pair_curr=True, paper=True, bright_tail=BRIGHT_TAIL, **ranges)
        return gen.detector_batch(n, em_photons=EM_PHOTONS, **{k:v for k,v in ranges.items() if k == 'dens'})

    return SceneSource(batch, gen.T, None, 1., 60., 640,
                       lambda o, z: z_target_px(z, sims[o.get('calib_i', 0)]), (min(bounds), max(bounds)), cols,
                       dict(camera='scmos', bnoise=getattr(a, 'bnoise', '')))
