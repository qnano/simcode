"""Plain SMLM acquisition: a bead PSF and the plain scene recipe (odd windows, centre-frame labels). The pipeline stages are the PSF
stages (beads, psf); the network of a plain acquisition is the detection network trained on the config's scenes
(simcode.v1net.train on simulate.live.Live; the plain section's sim / detector / emitter keys are that scene recipe). The first
design's plain detector + emitter training and processing stages were removed (docs/DESIGN_HISTORY.md)."""
import os
from simcode.setups.base import Setup


class PlainSetup(Setup):
    name = 'plain'

    def defaults(self):
        from simcode.plain.config import DEFAULTS
        from simcode.plain.simulate import RANGES
        optional = dict.fromkeys(('wd','sched','step_every','gamma','hold_steps','checkpoint_steps','grad_steps',
                                  'deterministic','all_labels','export_scenes'))
        return dict(plain=dict(DEFAULTS, sim=RANGES.copy(), model=None,
                               detector=dict(optional, **DEFAULTS['detector']),
                               emitter=dict(optional, **DEFAULTS['emitter'], readout=None, trunk=None, unet_norm=None,
                                            head_ch=None, head_blocks=None, unet_ch=None, frame_ch=None, frame_unet_ch=None,
                                            derive_scaling=None, free_photon_limit=None, free_photon_start=None,
                                            z_sigma_max=None, z_sigma_start=None)))

    def validate(self, c):
        p = c['plain']
        if not (p.get('psf') or c['psf']['file'] or c.get('beads')): raise ValueError('setup plain requires plain.psf, psf.file or bead z-stacks')
        if int(p['window']) < 1 or int(p['window']) % 2 == 0: raise ValueError('setup plain: plain.window must be odd (frame t in the centre)')

    def stages(self, c):
        fitted = not (c['plain']['psf'] or c['psf']['file'])
        return (['beads'] if fitted else []) + ['psf']

    def st_psf(self, pipe):
        paths = pipe.c['plain']['psf'] or [pipe.c['psf']['file'] or pipe.summary('beads')['psf']]
        for p in paths:
            if not os.path.isfile(p): raise FileNotFoundError(p)
        return dict(psfs=paths, checks=[])
