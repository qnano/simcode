"""PSF-mismatch bank of the plain-SMLM training: n perturbed copies of a SIMCODE calibration json (Zernike jitter sd --zsd
waves on Noll 5-11, focus shift U(+-fr / 2) um, NA x U(1 +- na / 2)), each written as calib json + psf.zip (integrated cubic
B-spline, 2 knots / px, heights 0 .. zmax) next to the output prefix: <prefix>_jit<i>.json / .psf.zip. Own seeded generator.
usage: python analysis/plain_smlm/make_bank.py <calib.json> <prefix> [--n 3]"""
import argparse, json
import numpy as np
from simcode import psf as spsf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('calib'); ap.add_argument('prefix')
    ap.add_argument('--n', type=int, default=3); ap.add_argument('--zsd', type=float, default=0.012)
    ap.add_argument('--fr', type=float, default=0.06); ap.add_argument('--na', type=float, default=0.02)
    ap.add_argument('--seed', type=int, default=7); ap.add_argument('--oversample', type=int, default=2)
    a = ap.parse_args()
    c0 = json.load(open(a.calib)); rng = np.random.default_rng(a.seed)
    zmax = float(c0['emitter_z_range_um'][1])
    for i in range(a.n):
        c = json.loads(json.dumps(c0))
        z = np.array(c['zernike_waves'], float)
        for j, nl in enumerate(c['zernike_noll']):
            if nl <= 11: z[j] += rng.normal(0, a.zsd)
        c['zernike_waves'] = z.tolist()
        c['focus_um'] = float(c['focus_um'] + (rng.random() - 0.5) * a.fr)
        c['NA'] = float(min(c['NA'] * (1 + (rng.random() - 0.5) * a.na), 0.99 * c['n_imm']))
        c['source'] = dict(c0.get('source', {}), perturbed_from=a.calib, jitter=dict(zsd=a.zsd, fr=a.fr, na=a.na, seed=a.seed, i=i))
        out = f'{a.prefix}_jit{i}'
        json.dump(c, open(out + '.json', 'w'), indent=1)
        spsf.write_calib_zip(out + '.json', out + '.psf.zip', grid=dict(z_range=(0.0, zmax), oversample=a.oversample))
        print('written', out + '.psf.zip', 'focus', round(c['focus_um'], 3), 'NA', round(c['NA'], 4))


if __name__ == '__main__':
    main()
