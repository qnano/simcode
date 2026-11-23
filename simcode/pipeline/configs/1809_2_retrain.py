"""1809/2 from scratch. PHOTON_SCALE 0.8 (bright tail off): through the installed m1809 pass-1 model at p >= 0.63, detected
window photons 5/25/50/75/95 % 389 / 575 / 772 / 1089 / 1783 against the real 1809/2 run's 401 / 585 / 780 / 1035 / 1546
(examples/baselines/photon_match.py, 2026-11-22; 1.0: 431 / 639 / 886 / 1300 / 2176).

PSF: the paper's per-axis v4 calibration (models/m1809/calib_1809_2_psf_v4_axis.psf.zip, the PSF of the paper figures,
user decision 2026-11-23) instead of a new in-situ fit; the pattern of the run is still estimated from the data.

Emitters: Tubulin's 204,142 emitter batches split between the two passes (16 x 64 x 64 supervised pixels each), Lion 1e-5
held for half of each stage's budget, then halved every tenth, as the Tubulin emitter. Detectors: 40k updates each with
Lion 1e-4 held for half, then halved every 4k (as the Tubulin detector), from scratch. Trainer steps are inclusive.
"""
from simcode import config as models
from simcode.util.config_dict import ConfigDict

PHOTON_SCALE = 0.8
# Scene background (photoelectrons / px / FRAME, log-uniform): the real 1809/2 background per 6-frame sum is 8.6-20.6 (1-99 %,
# with the zip camera; decode_replay_match_6582261/check_diag/bgreal.py), i.e. 1.4-3.4 per frame. Training range 0.5-4 per frame
# (3-24 per 6-sum; user choice 2026-11-23: covers the data with a safety margin), instead of the generator default 1-30 (6-180 per 6-sum).
BGR = (0.5, 4.0)
# Emitter density (per px^2, all four stages): 5 x the generator / T_BASE range 0.0005-0.04, for faster learning (user, 2026-11-23).
DENS = '0.0025,0.2'

# the base dataset config from the installed package, so a copy of this file next to a run (outside the repository) works too
base = ConfigDict.load(models.REPO/'simcode'/'pipeline'/'configs'/'1809_2.py')
det = f'--opt lion --lr 1e-4 --wd .01 --sched step --hold_steps 20000 --step_every 4000 --gamma .5 --dens {DENS}'
em = ('--opt lion --lr 1e-5 --wd .01 --sched step --hold_steps 51036 --step_every 10207 '
      f'--halo 16 --unet_norm batch --head_ch 64 --head_blocks 3 --dens {DENS}')

config = base.updated(
    name='1809_2_retrain', out=base.out + '_retrain', process=dict(model=None),
    psf=dict(file=models.model('m1809/calib_1809_2_psf_v4_axis.psf.zip')),
    train=dict(model=None, readout='free', shared_frame_encoder=True, frame_ch=48, unet_ch=[48, 96, 192], frame_unet_ch=[48, 96, 192],
               deterministic=True, all_labels=True, nnw=False, derive_scaling=True, dxy_range=1.5,
               photon_scale=PHOTON_SCALE, bgr=BGR, bright_tail=False, continue_stages=False,
               steps=dict(detector=40000, emitter=102070, detector_pass2=40000, emitter_pass2=102070),
               extra=dict(detector=det, emitter=em, detector_pass2=det, emitter_pass2=em)))
