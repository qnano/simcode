"""Real Tubulin-A647-3D TIFF stacks and their calibrated bead PSF. Paths are relative to --data / --work."""
from pathlib import Path


def config(data='data/Tubulin-A647-3D', work='out/plain_smlm'):
    return dict(name='Tubulin-A647-3D', setup='plain',
                movie=str(Path(data)/'Tubulin-A647-3D-stacks_*.tif'), out=str(Path(work)/'localization'),
                plain=dict(psf=[str(Path(work)/'psf/tub3d_bead.psf.zip')], window=3,
                           pixel_nm=117., pixel_nm_y=127., camera=dict(adu_per_e=15.34, offset=394.1, rn_adu=4.5),
                           sim=dict(zr=[-.75, .6]), detector=dict(steps=40000), emitter=dict(steps=60000)),
                train=dict(deterministic=True, nnw=False, all_labels=True, dxy_range=1.5, derive_scaling=True,
                           grad_steps=[1, 10], readout='free', frame_ch=16, unet_ch=[48,96,160],
                           frame_unet_ch=[48,96,160]))
