"""SIMCODE on DMD-SIMFLUX movies (one camera channel): the stages of docs/AUTO_PIPELINE.md, implemented by the pipeline
itself (simcode/pipeline/localization_pipeline.py _st_<stage>). With more than one channel in the config ('channels')
the per-movie channel registration (stage registration, in situ) runs after the camera stage; the processing of a
multi-channel widefield movie (two-colour, biplane) is not part of the pipeline yet."""
from simcode.setups.base import Setup

STAGES = ['order', 'camera', 'spots', 'cammaps', 'tracks', 'beads', 'psf', 'train', 'process', 'report']


class WidefieldSetup(Setup):
    name = 'widefield'

    def validate(self, c):
        from math import isfinite
        scale = c['train']['photon_scale']
        if scale is not None and (type(scale) not in (int, float) or not isfinite(scale) or scale <= 0):
            raise ValueError('train.photon_scale must be finite and positive')
        if not isinstance(c['train']['bright_tail'], bool):
            raise ValueError('train.bright_tail must be true or false')

        bgr = c['train']['bgr']
        if bgr is not None and (len(bgr) != 2 or not all(type(v) in (int, float) and isfinite(v) for v in bgr) or not 0 < bgr[0] <= bgr[1]):
            raise ValueError('train.bgr must be null or [lo, hi] with 0 < lo <= hi (photoelectrons / px / frame)')

    def stages(self, c):
        if c.get('channels') and len(c['channels']) > 1:
            return ['order', 'camera', 'registration']
        if c['psf']['file']: return ['order', 'psf', 'train', 'process', 'report']
        return list(STAGES)


def scene_source(a, gen, emitter=False):
    import torch
    from simcode.training.scenes import SceneSource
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
