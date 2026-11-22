"""1809/2 from scratch. Set PHOTON_SCALE from the pass-1 photon calibration.

Emitters: Tubulin's 204,142 emitter batches split between the two passes (16 x 64 x 64 supervised pixels each), Lion 1e-5
held for half of each stage's budget, then halved every tenth, as the Tubulin emitter. Detectors: 40k updates each with
the detector recipe of every published model (AdamW 1e-3, one-cycle), from scratch. Trainer steps are inclusive.
"""
from pathlib import Path

from simcode.util.config_dict import ConfigDict

PHOTON_SCALE = None

base = ConfigDict.load(Path(__file__).with_name('1809_2.py'))
det = '--opt adamw --lr 1e-3 --pct 0.05'
em = ('--opt lion --lr 1e-5 --wd .01 --sched step --hold_steps 51036 --step_every 10207 '
      '--halo 16 --unet_norm batch --head_ch 64 --head_blocks 3')

config = base.updated(
    name='1809_2_retrain', out=base.out + '_retrain', process=dict(model=None),
    train=dict(model=None, readout='free', frame_ch=48, unet_ch=[48, 96, 192], frame_unet_ch=[48, 96, 192],
               deterministic=True, all_labels=True, nnw=False, derive_scaling=True, dxy_range=1.5,
               photon_scale=PHOTON_SCALE, bright_tail=False, continue_stages=False,
               steps=dict(detector=40000, emitter=102070, detector_pass2=40000, emitter_pass2=102070),
               extra=dict(detector=det, emitter=em, detector_pass2=det, emitter_pass2=em)))
