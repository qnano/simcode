"""SMLM challenge 2016, real 3D data Tubulin-A647-3D: astigmatic dSTORM TIFF stacks and their bead PSF. Paths are relative to
--data / --work.

Training recipe (2026-11-22): one simulator, detector 40k + emitter 204,141 updates from scratch (16 Gpx of supervised pixels
in total), PSF-free emitter with 48 features per frame, equal weights, every labelled emitter in the loss. Both networks
train with Lion: detector 1e-4 (a 6000-step race on this recipe: within 1 % of AdamW 1e-3, 1e-5 far behind), held for
half its steps, then halved every 4k; emitter 1e-5, held for half, then halved every 20k.
Simulated photons: 0.45 x the plain defaults (180 - 2700 per field median instead of 400 - 6000). Through the v2 model as
the measuring instrument this gave detected photons 5 / 25 / 50 / 75 / 95 % close to the movie's 314 / 562 / 950 / 1763 /
3842 (0.5 x: 304 / 613 / 1090 / 1880 / 3826; 0.35 x: 271 / 514 / 874 / 1446 / 2739)."""
from pathlib import Path


def config(data='data/Tubulin-A647-3D', work='out/plain_smlm'):
    emitter = dict(steps=204141, arch='dense', trunk='shared_unet2', readout='free', unet_norm='batch', head_ch=64, head_blocks=3,
                   size=64, halo=16, batch=16, opt='lion', lr=1e-5, wd=.01, sched='step', hold_steps=102071, step_every=20414,
                   gamma=.5, ckpt_every=10000, eval_every=10000, checkpoint_steps=[3000, 6000, 21035, 82070, 102071, 204141])
    return dict(name='Tubulin-A647-3D', setup='plain',
                movie=str(Path(data)/'Tubulin-A647-3D-stacks_*.tif'), out=str(Path(work)/'localization'),
                plain=dict(psf=[str(Path(work)/'psf/tub3d_bead.psf.zip')], window=3,
                           pixel_nm=117., pixel_nm_y=127., camera=dict(adu_per_e=15.34, offset=394.1, rn_adu=4.5),
                           sim=dict(zr=[-.75, .6], phot=[180., 2700.]),
                           detector=dict(steps=40000, opt='lion', lr=1e-4, wd=.01, sched='step', hold_steps=20000, step_every=4000, gamma=.5,
                                         ckpt_every=10000, eval_every=10000, checkpoint_steps=[15259, 30518],
                                         min_on=0., min_phot=100.),          # DECODE's label rule: >= 100 photons in the frame
                           emitter=emitter),
                train=dict(deterministic=True, nnw=False, all_labels=True, dxy_range=1.5, derive_scaling=True,
                           grad_steps=[1, 10], readout='free', shared_frame_encoder=True, frame_ch=48, unet_ch=[48, 96, 192], frame_unet_ch=[48, 96, 192]))
