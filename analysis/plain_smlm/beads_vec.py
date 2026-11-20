"""Vectorial PSF of Tubulin-A647-3D from its bead z-stack (torch-psf ZStackEstimator, as simcode.psf.beads, plus NA / n_med /
apodization fitted and the exact pixel integration). The stack (401 planes of 512 x 512, no metadata) is split into two
pseudo-stacks by chip x (x < 260: 4 beads, x >= 260: 3 beads) so that one can be held out (bead-level held-out NLL).
Planes: --p0 .. --p1 (centre = the beads' focus, planes ~167-174). The z step is an assumption (--dz, default 10 nm per
plane); --fit_dz_scale fits a scale of it (the vectorial model's defocus physics then measures the step).
Camera of the stack (unknown settings; its photon-transfer curve var = -70.6 + 0.211 mean ADU, locs/README.md):
Poisson-equivalent gain 1 / 0.211 = 4.74 e/ADU, offset 400 ADU, read noise 4.4 ADU (20.7 effective e).
usage: python analysis/plain_smlm/beads_vec.py --out <prefix> [--sign 1] [--holdout 1] [--fit_dz_scale 1] ..."""
import argparse, json, os, time
import numpy as np, torch, tifffile
from simcode import psf as spsf

STACK = '/mnt/data/SMLM_challenge/Tubulin-A647-3D/Tubulin-A647-3D-BEADS-as-stacks.tif'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--p0', type=int, default=20); ap.add_argument('--p1', type=int, default=321)
    ap.add_argument('--step', type=int, default=2, help='use every step-th plane')
    ap.add_argument('--dz', type=float, default=0.010)
    ap.add_argument('--sign', type=float, default=1.0)
    ap.add_argument('--holdout', type=int, default=1, help='pseudo-stack held out (0 / 1), -1 = none')
    ap.add_argument('--roi', type=int, default=25)
    ap.add_argument('--iters', type=int, default=400)
    ap.add_argument('--na', type=float, default=1.43); ap.add_argument('--wl', type=float, default=0.68)
    ap.add_argument('--nmed', type=float, default=1.33); ap.add_argument('--nimm', type=float, default=1.518)
    ap.add_argument('--pixel_um', default='0.1176', help='um; a pair x,y = non-square pixels (x = image column)')
    ap.add_argument('--fit_aspect', type=int, default=0, help='fit py / px at the fixed geometric-mean pixel (with the height)')
    ap.add_argument('--zmax', type=int, default=21)
    ap.add_argument('--fit_na', type=int, default=1); ap.add_argument('--fit_n_med', type=int, default=0)
    ap.add_argument('--fit_apod', type=int, default=1); ap.add_argument('--fit_dz_scale', type=int, default=1)
    ap.add_argument('--fit_height', type=int, default=1)
    ap.add_argument('--gain', type=float, default=4.74); ap.add_argument('--offset', type=float, default=400.0)
    ap.add_argument('--readnoise_e', type=float, default=20.7)
    ap.add_argument('--pixint', default=spsf.PIXEL_INTEGRATION_NAME['exact'])
    a = ap.parse_args(argv)
    from simcode.util.proctitle import set_title; set_title('plain-beads')
    S = tifffile.imread(STACK)[a.p0:a.p1:a.step].astype(np.float32)
    dz = a.dz * a.step
    stacks = [S[:, :, :260], S[:, :, 260:]]
    pix = tuple(float(v) for v in a.pixel_um.split(',')); pix = pix[0] if len(pix) == 1 else pix
    optics = spsf.Optics(pixel_um=pix, NA=a.na, wavelength_um=a.wl, n_med=a.nmed, n_imm=a.nimm)
    start = spsf.VectorialPSF.from_optics(optics, a.roi, zernike_indices=tuple(range(5, a.zmax + 1)), npupil=64, oversample=2,
                                          device='cuda', pixel_integration=a.pixint)
    cam = spsf.Camera(gain_e_per_adu=a.gain, offset_adu=a.offset, readnoise_e=a.readnoise_e)
    ho = None if a.holdout < 0 else a.holdout
    log = lambda stage, it, nll, t: (it % 50 == 0 or it == a.iters - 1) and print(f'{stage} {it:4d} nll {nll:.1f} {t:.0f} s', flush=True)
    est = spsf.ZStackEstimator('vectorial', start=start, camera=cam, roisize=a.roi, sign=a.sign, nbeads=8, iters=a.iters,
                               holdout=ho, drift=True, fit_dz_scale=bool(a.fit_dz_scale), fit_height=bool(a.fit_height),
                               fit_na=bool(a.fit_na), fit_n_med=bool(a.fit_n_med), fit_apod=bool(a.fit_apod),
                               intensity='bead_x_plane', progress=log, **({'fit_aspect': True} if a.fit_aspect else {}))
    t0 = time.time()
    m = est.estimate(stacks, dz)
    rep = dict(est.report)
    res = dict(NA=float(m.NA), n_med=float(m.n_med), apod=[float(v) for v in m.apod.detach().cpu()],
               zernike={int(j): float(c) for j, c in zip(m.zidx, m.zcoef.detach().cpu())}, sign=a.sign, dz_assumed_nm=1e3 * a.dz,
               dz_fit_nm=1e3 * a.dz * rep.get('dz_scale', 1.0), dz_scale=rep.get('dz_scale'), height_um=rep.get('height_um'),
               nll_per_px=rep.get('nll_per_px'), heldout_nll_per_px=rep.get('heldout_nll_per_px'),
               chi2_median=rep.get('chi2_median'), heldout_chi2_median=rep.get('heldout_chi2_median'),
               n_beads=int(rep['n_beads']), n_planes=int(rep['n_planes']), holdout=ho, planes=[a.p0, a.p1, a.step],
               pixel_integration=m.pixel_integration, optics=dict(pixel_um=[float(v) for v in np.atleast_1d(np.asarray(m.pixel_um, dtype=float))] if np.ndim(m.pixel_um) else float(m.pixel_um), wavelength_um=a.wl, n_imm=a.nimm),
               pixel_aspect=rep.get('pixel_aspect'), pixel_um_fit=rep.get('pixel_um'),
               seconds=time.time() - t0, method='torch_psf.ZStackEstimator', args=vars(a))
    print(json.dumps({k: v for k, v in res.items() if k != 'args'}, indent=1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out + '.json', 'w'), indent=1)
    torch.save(dict(n_med=m.n_med.detach().cpu(), zcoef=m.zcoef.detach().cpu(), NA=m.NA.detach().cpu(), apod=m.apod.detach().cpu(), pixel_um=res['optics']['pixel_um'],
                    zidx=list(m.zidx)), a.out + '.pt')
    spsf.save_zip(a.out + '.psf.zip', m, camera=cam, report=est,
                  acquisition=dict(bead_height_um=res['height_um'], dz_nm=res['dz_fit_nm'], stage_sign=a.sign, stack=STACK))


if __name__ == '__main__':
    main()
