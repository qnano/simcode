"""Plain SMLM acquisition: a bead PSF, odd movie windows and centre-frame localizations."""
import os, shutil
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
        return (['beads'] if fitted else []) + ['psf', 'train', 'process', 'report']

    def st_psf(self, pipe):
        paths = pipe.c['plain']['psf'] or [pipe.c['psf']['file'] or pipe.summary('beads')['psf']]
        for p in paths:
            if not os.path.isfile(p): raise FileNotFoundError(p)
        return dict(psfs=paths, checks=[])

    def config(self, pipe):
        c = pipe.c
        from simcode.plain import config as pconf
        p = pconf.merge(pconf.DEFAULTS, {k: v for k, v in c['plain'].items() if k != 'model'})
        p['psf'] = p['psf'] or (pipe.summary('psf') or self.st_psf(pipe))['psfs']
        t = c['train']
        for name in ('detector', 'emitter'):
            settings = {k:v for k,v in p[name].items() if v is not None or k == 'ch'}
            for k in ('deterministic','all_labels','nnw','grad_steps','export_scenes',
                      *(('derive_scaling','dxy_range','readout','unet_ch','frame_unet_ch','frame_ch') if name == 'emitter' else ())):
                if t[k] is not None and (t[k] or k == 'nnw'):
                    settings[k] = t[k]
            joint = t['joint_detector']
            if name == 'emitter' and joint['on']:
                settings.update(joint_detector=True, joint_det_lr=joint['lr'], joint_det_weight=joint['weight'])
            if t.get('shared_frame_encoder'):
                if name == 'detector':
                    settings['shared_frame_ch'] = t['frame_ch']
                else:
                    settings['trunk'] = 'shared_unet2'
            if settings.get('export_scenes'): settings['export_scenes'] = os.path.join(settings['export_scenes'], name)
            if t['quick']: settings.update(steps=t['quick_steps'], smoke=True)
            p[name] = settings
        return p

    def model_dir(self, pipe):
        return pipe.c['plain']['model'] or os.path.join(pipe.dir('train'), 'model')

    def st_train(self, pipe):
        if pipe.c['plain']['model']:
            return dict(skipped=True, model=pipe.c['plain']['model'], checks=[])
        from simcode.plain import train
        c = self.config(pipe); d = pipe.dir('train'); pipe.torch_dev(8)
        from simcode.config import resolve
        init = pipe.c['train']['init']
        train.train_detector(c, os.path.join(d, 'detector'), resolve(init['detector']) or '')
        train.train_emitter(c, os.path.join(d, 'emitter'), os.path.join(d, 'detector', 'final.pt'), resolve(init['emitter']) or '')
        m = os.path.join(d, 'model'); os.makedirs(m, exist_ok=True)
        if c['emitter'].get('joint_detector'):
            from simcode.util.checkpoint import export_joint_detector
            export_joint_detector(os.path.join(d, 'emitter', 'final.pt'), os.path.join(m, 'detector.pt'))
        else:
            shutil.copy(os.path.join(d, 'detector', 'final.pt'), os.path.join(m, 'detector.pt'))
        shutil.copy(os.path.join(d, 'emitter', 'final.pt'), os.path.join(m, 'emitter.pt'))
        return dict(model=m, checks=[])

    def st_process(self, pipe):
        from simcode.plain import run
        c = self.config(pipe); d = pipe.dir('process'); pipe.torch_dev(8)
        fs = self.movie_files(pipe.c)
        if len(fs) == 1 and fs[0].endswith('.npy'):
            import numpy as np
            reader = run.ArrayReader(np.load(fs[0], mmap_mode='r'))
        else:
            from simcode.plain.movie import PageStackMovie
            reader = PageStackMovie(fs, os.path.join(d, 'offsets'))
        path = run.process(c, self.model_dir(pipe), reader, d, log=pipe.log)
        return dict(table=path, files=fs, checks=[])

    def st_report(self, pipe):
        import json
        S = pipe.summary('process') or {}
        info = os.path.join(os.path.dirname(S['table']), 'locs_plain_info.json') if S.get('table') else None
        r = json.load(open(info)) if info and os.path.exists(info) else {}
        return dict(table=S.get('table'), n=r.get('n'), per_frame=r.get('per_frame'), checks=[])


def scene_source(c, sim, template=None):
    from simcode.training.scenes import SceneSource
    d = c['detector']
    return SceneSource(sim.scene, sim.T, sim.T//2, d['min_on'], d['min_phot'], 1024,
                       lambda scene, z: sim.z_px(z), tuple(map(sim.z_px, sim.p['zr'])), template,
                       dict(camera='emccd', **c['camera']))
