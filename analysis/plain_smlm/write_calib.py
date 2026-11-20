"""SIMCODE calibration files (calib json + psf.zip) of a vectorial PSF fit of Tubulin-A647-3D (insitu.py fit -> _psf.pt):
the PSF keys (simcode.pipeline.psf_fit.psf_calib: optics, Zernikes 5-21, focus, apodization, exact pixel integration, line
blur), the EMCCD camera of the camera stage (gain_e_per_adu = photoelectrons per ADU, offset, read noise, excess_noise 2),
the emitter heights of the fit (emitter_z_quantiles_um, emitter_z_range_um) and provenance; the psf.zip carries the
integrated cubic B-spline (simcode.psf SPLINE_KIND) on heights 0 .. zmax with 2 knots / px (calib_psf reads it).
usage: python analysis/plain_smlm/write_calib.py <fit_psf.pt> <out prefix> [--heights <heldout fits npz key>]"""
import argparse, json, os
import numpy as np, torch
from simcode import psf as spsf
from simcode.pipeline import psf_fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pt'); ap.add_argument('out')
    ap.add_argument('--camera', default='/home/jc/simcode2/out/plain_smlm/psf/insitu/camera.json')
    ap.add_argument('--readnoise_adu', type=float, default=4.5)
    ap.add_argument('--heights', default='', help='npz with the fitted heights (um) of the held-out samples, key[:name]')
    ap.add_argument('--oversample', type=int, default=2)
    ap.add_argument('--note', default='')
    a = ap.parse_args()
    S = torch.load(a.pt, weights_only=False)
    cam = json.load(open(a.camera))
    c = psf_fit.psf_calib(S, 'spectral', optics=S['optics'])
    c['pixel_integration'] = 'spectral'
    g = float(cam['gain'])
    c['camera'] = dict(gain_e_per_adu=g, offset_adu=float(cam['offset']), readnoise_e=a.readnoise_adu * g, type='emccd', excess_noise=2.0,
                       note='camera stage (white photon transfer, EMCCD excess factor 2) of the first 12000 frames')
    zmax = float(S['zmax'])
    if a.heights:
        f, k = a.heights.split(':')
        z = np.load(f)[k]
        c['emitter_z_quantiles_um'] = {f'q{q:02d}': float(np.quantile(z, q / 100)) for q in (5, 25, 50, 75, 95)}
    c['emitter_z_range_um'] = [0.0, zmax]
    c['z_convention'] = 'emitter height above the coverslip (um; vectorial model with n_med, focal plane focus_um)'
    c['source'] = dict(fit=os.path.abspath(a.pt), note=a.note)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(c, open(a.out + '.json', 'w'), indent=1)
    spsf.write_calib_zip(a.out + '.json', a.out + '.psf.zip', grid=dict(z_range=(0.0, zmax), oversample=a.oversample))
    p = spsf.calib_psf(a.out + '.psf.zip', 21, z_range=(0.0, zmax))
    v = spsf.vectorial_psf(a.out + '.json', 21)
    pos = torch.tensor([[0.1, -0.2, z] for z in (0.2, 0.6, 1.0, 1.4)], device='cuda')
    with torch.no_grad():
        d = float((p.render(pos) - v.render(pos)).abs().max() / v.render(pos).max())
    print('written', a.out + '.json', a.out + '.psf.zip', f'spline vs vectorial: max |d| / peak {d:.2e}')


if __name__ == '__main__':
    main()
