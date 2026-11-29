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

