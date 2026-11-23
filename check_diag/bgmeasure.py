"""Background of the real data and of the training recipes, ONE estimator: per-pixel 15x15 median filter of a 2x-subsampled
frame (30 x 30 px window), photoelectrons / px, quantiles 1/5/25/50/75/95/99 %. Read-only.
  python bgmeasure.py m1809            real 1809/2 movie, per 6-frame sum, zip camera (gain 0.4256 e/ADU + offset map)
  python bgmeasure.py tub              real Tubulin-A647-3D, per frame, tub3d_bead.json camera (EMCCD 0.06517 e/ADU incl. EM gain, offset 394.08)
  python bgmeasure.py recipe_m1809 <args.json>   a SIMCODE widefield stage's simulated scenes (6-sums), estimator on the frames + the true bg map
  python bgmeasure.py recipe_tub <args.json>     a SIMCODE plain stage's simulated scenes (frames), same
  python bgmeasure.py emccd            median / mean of an EMCCD-noisy flat background (the estimator's bias)"""
import sys
import numpy as np
from scipy.ndimage import median_filter
Q = [1, 5, 25, 50, 75, 95, 99]


def est(img):
    return median_filter(img[::2, ::2], size=15)


def report(name, a):
    a = np.concatenate([np.ravel(v) for v in a])
    print(f'{name}: ' + ' / '.join(f'{v:.2f}' for v in np.percentile(a, Q)), f'  (1/5/25/50/75/95/99 %, n={len(a)})', flush=True)


def real_m1809(n=60):
    import tifffile
    from simcode import psf as spsf
    zip_ = 'models/m1809/calib_1809_2_psf_v4_axis.psf.zip'
    cam = spsf.camera_maps(zip_)
    gain, off = 0.4256, cam['offset_adu'].astype(np.float32)
    t = tifffile.TiffFile('/home/jc/simcode2/out/paper_v4/movie_cache/1809/cover1/2/simflux_5.5ms_500mW.tif')
    N = len(t.pages)
    px = []
    for s in np.linspace(0, N - 6, n).astype(int) // 6 * 6:
        fr = np.stack([t.pages[int(s) + i].asarray() for i in range(6)]).astype(np.float32)
        px.append(est(((fr - off) * gain).sum(0)).ravel())
    report('REAL m1809 bg per 6-sum', px)


def real_tub(n=30):
    import tifffile
    gain, off = 0.06517, 394.08
    px = []
    for k in (1, 2, 3, 4):
        t = tifffile.TiffFile(f'/mnt/data/SMLM_challenge/Tubulin-A647-3D/Tubulin-A647-3D-stacks_{k}.tif')
        N = len(t.pages)
        for s in np.linspace(0, N - 1, n).astype(int):
            px.append(est((t.pages[int(s)].asarray().astype(np.float32) - off) * gain).ravel())
    report('REAL tubulin bg per frame', px)


def recipe(kind, args_json):
    import json
    from pathlib import Path
    sys.path.insert(0, '/mnt/data/dmdsf/simcode2_out/bgmatch_6582261')
    from examples.baselines import decode_replay as R
    live = (R.SimLive if kind == 'm1809' else R.Live)(Path(args_json), 20261122, 16, size=64, halo=16)
    tr, fe, ce = [], [], []
    for it in live.packets(8, seed=20261122):
        b = it['bg'][:, 1]; f = it['frames'][:, 1]
        tr.append(b.reshape(len(b), -1)[:, ::5]); ce.append(np.array([est(x) for x in b]).ravel()); fe.append(np.array([est(x) for x in f]).ravel())
    report(f'RECIPE {kind} true per-pixel bg', tr); report(f'RECIPE {kind} estimator on the simulated frames', fe)
    print('  bg range of the generator (e-/px/frame or per 6-sum):', getattr(live, 'bg_range', None))


def emccd(mu=(5, 10, 20, 40, 60), G=15.34, rn=4.5, n=200000):
    rng = np.random.default_rng(1)
    for m in mu:
        k = rng.poisson(m, n)
        adu = np.where(k > 0, rng.gamma(np.maximum(k, 1e-3)), 0) * G + rng.normal(0, rn, n)
        x = adu / G
        # median of a 225-px window vs mean: draw windows
        w = x[:n // 225 * 225].reshape(-1, 225)
        print(f'EMCCD flat bg mean {m}: pixel mean {x.mean():.2f}  median of 225 px (the estimator) mean over windows {np.median(w, 1).mean():.2f}  '
              f'(ratio {np.median(w, 1).mean() / x.mean():.3f}); Poisson-only median {np.median(rng.poisson(m, (n // 225, 225)), 1).mean():.2f}')


if __name__ == '__main__':
    k = sys.argv[1]
    if k == 'm1809': real_m1809()
    elif k == 'tub': real_tub()
    elif k == 'emccd': emccd()
    else: recipe(k.split('_')[1], sys.argv[2])
