"""Scene sources keep the simulator, target frames and units together.

SceneSource / scene_packet: one scene batch with its labels and units. plain_scene_source: the plain-SMLM scenes of a stored
plain config (simulate.live.Live); sim_scene_source: the widefield / SIM scenes of the pass-1 recipe (simulate.live.SimLive, the
training scenes of the detection network and the joint intensity solve)."""
import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from simcode.simulate.targets import label_mask


@dataclass
class SceneSource:
    batch: Callable                 # batch(n) -> frames, bg, gt, optional illum_input
    T: int
    target_frame: int | None      # None means the whole window
    min_on: float
    min_phot: float
    z_px: Callable                  # (scene, z_um) -> network px relative to focus
    z_range_px: tuple
    noise: dict | None = None

    def truth(self, scene):
        gt = scene['gt']
        if self.target_frame is None:
            return gt
        t = self.target_frame
        return dict(gt, onf=gt['onf'][:, t:t+1], phot=gt['phot'][:, t:t+1])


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


def plain_scene_source(c, sim):
    """the plain-SMLM scenes of a plain config c (simcode/plain/config.py) on the simulator sim (plain.simulate.make_sim)"""
    d = c['detector']
    return SceneSource(sim.scene, sim.T, sim.T//2, d['min_on'], d['min_phot'],
                       lambda scene, z: sim.z_px(z), tuple(map(sim.z_px, sim.p['zr'])),
                       dict(camera='emccd', **c['camera']))


def sim_scene_source(a, gen):
    """the widefield / SIM scenes of the pass-1 recipe on the generator gen (simulate.batches.TrainingBatches); a = the stage's settings
    (dens, tau, med, pair_frac, bnoise; illum: the illumination scenes)"""
    from simcode.simulate.batches import BRIGHT_TAIL, z_target_px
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

    def batch(n, preset=None):
        if a.illum:
            o = gen.illumination_batch(n, mix=getattr(a, 'illum_mix', None) or 'paper', pair_curr=True, pert_model=a.pert_model, **ranges)
            if a.no_illum: o = dict(o, illum_input=torch.zeros_like(o['illum_input']))
            return o
        options = {} if preset is None else {'preset': preset}
        return gen.emitter_batch(n, **options, med_photons=tuple(map(float, a.med.split(','))), pair_frac=a.pair_frac,
                                 pair_curr=True, paper=True, bright_tail=BRIGHT_TAIL, **ranges)

    return SceneSource(batch, gen.T, None, 1., 60.,
                       lambda o, z: z_target_px(z, sims[o.get('calib_i', 0)]), (min(bounds), max(bounds)),
                       dict(camera='scmos', bnoise=getattr(a, 'bnoise', '')))
