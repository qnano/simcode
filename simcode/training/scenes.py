"""Scene sources keep the simulator, target frames and units together."""
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from simcode.io.work import atomic_savez

from simcode.emitter.model import z_sigma_scaling
from simcode.simulate.targets import assign, detector_targets, label_mask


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
