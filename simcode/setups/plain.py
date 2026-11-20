"""Set-up 'plain': plain SMLM without an illumination pattern (simcode/plain/): SIMCODE's detector and emitter network on
windows of plain.window frames (3: frame t and its two neighbours), one localization set per frame t; no pattern
estimation, no pattern solve. Config section 'plain' = simcode/plain/config.DEFAULTS (psf: the plain psf.zip files, pixel_nm,
window, camera {adu_per_e, offset, rn_adu}, sim (training ranges), detector / emitter (training), run (processing));
plain.model: an existing model folder (detector.pt, emitter.pt) instead of training one.
Stages: train (detector, then the emitter network on its candidates -> <out>/train/model/{detector, emitter}.pt; skipped
with plain.model), process (simcode/plain/run.process on the movie files in order -> <out>/process/locs_plain.hdf5),
report (summary). Movie: one TIFF / npy or a glob of files (the frames run over the files in sorted order; MicroManager
OME stacks with uneven page offsets are read by simcode/plain/movie.py)."""
import glob, os, shutil
from simcode.setups.base import Setup


class PlainSetup(Setup):
    name = 'plain'

    def defaults(self):
        from simcode.plain.config import DEFAULTS
        return dict(plain=dict(DEFAULTS, model=None))

    def validate(self, c):
        p = c['plain']
        if not p.get('psf'): raise ValueError('setup plain: plain.psf (a list of plain psf.zip files, simcode/plain/psf.py) is required')
        if int(p['window']) < 1 or int(p['window']) % 2 == 0: raise ValueError('setup plain: plain.window must be odd (frame t in the centre)')

    def stages(self, c):
        return ['train', 'process', 'report']

    def movie_files(self, c):
        fs = sorted(glob.glob(c['movie']))
        return fs if fs else [c['movie']]

    def config(self, c):
        from simcode.plain import config as pconf
        return pconf.merge(pconf.DEFAULTS, {k: v for k, v in c['plain'].items() if k != 'model'})

    def model_dir(self, pipe):
        return pipe.c['plain']['model'] or os.path.join(pipe.dir('train'), 'model')

    def st_train(self, pipe):
        if pipe.c['plain']['model']:
            return dict(skipped=True, model=pipe.c['plain']['model'], checks=[])
        from simcode.plain import train
        c = self.config(pipe.c); d = pipe.dir('train'); pipe.torch_dev(8)
        train.train_detector(c, os.path.join(d, 'detector'))
        train.train_emitter(c, os.path.join(d, 'emitter'), os.path.join(d, 'detector', 'final.pt'))
        m = os.path.join(d, 'model'); os.makedirs(m, exist_ok=True)
        shutil.copy(os.path.join(d, 'detector', 'final.pt'), os.path.join(m, 'detector.pt'))
        shutil.copy(os.path.join(d, 'emitter', 'final.pt'), os.path.join(m, 'emitter.pt'))
        return dict(model=m, checks=[])

    def st_process(self, pipe):
        from simcode.plain import run
        c = self.config(pipe.c); d = pipe.dir('process'); pipe.torch_dev(8)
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
