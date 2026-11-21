"""Post-processing variants of one plain-SMLM run table (2026-11-21): a run with run.p_min <= 0.4 and no dedupe holds every row of
both the default (p >= 0.5) and the pp (p >= 0.4 + dedupe_px 1.0) outputs, because the run's p_min filter and dedupe_rows (same
frame, final x, y) act after the network: this derives them offline, row for row what simcode.plain.run writes with those keys.
  python dense_derive.py <locs_plain.hdf5> --default <out.hdf5> [--p 0.5] --pp <out.hdf5> [--p_pp 0.4 --dedupe 1.0]"""
import argparse, shutil
import h5py, numpy as np, torch
from simcode.plain.run import dedupe_rows


def subset(src, dst, keep):
    shutil.copyfile(src, dst)
    with h5py.File(dst, 'r+') as f:
        g = f['localizations']; n = len(keep)
        for k in list(g.keys()):
            a = g[k][()]
            if a.shape[:1] == (n,):
                del g[k]; g[k] = a[keep]
    return int(keep.sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('--default'); ap.add_argument('--pp')
    ap.add_argument('--p', type=float, default=0.5); ap.add_argument('--p_pp', type=float, default=0.4); ap.add_argument('--dedupe', type=float, default=1.0)
    a = ap.parse_args()
    with h5py.File(a.src, 'r') as f:
        g = f['localizations']; fr, pos, p = g['frame'][()], g['pos'][()], g['score'][()]
    print('rows', len(p))
    if a.default: print('default rows', subset(a.src, a.default, p >= a.p))
    if a.pp:
        k = p >= a.p_pp; ii = np.nonzero(k)[0]
        kk = dedupe_rows(torch.from_numpy(fr[ii].astype(np.int64)), torch.from_numpy(pos[ii, 0]), torch.from_numpy(pos[ii, 1]), torch.from_numpy(p[ii]), a.dedupe).numpy()
        keep = np.zeros(len(p), bool); keep[ii[kk]] = True
        print('pp rows', subset(a.src, a.pp, keep))


if __name__ == '__main__':
    main()
