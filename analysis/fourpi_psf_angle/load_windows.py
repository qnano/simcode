"""Emitter windows of the NPC 4Pi-SIMFLUX data for the excitation-angle PSF study (analysis/fourpi_psf_angle).

Source: the v5 classical run (read-only): <work>/classical/patches/NPC/patches_<file>.npy (uint16 ADU [n, 6, 4, 15, 15],
frames 0-2 = SIM angle 0 (k along x), 3-5 = angle 1 (k along y)), meta_<file>.npz (row into the table, corner, doff) and
<work>/classical/real/cl_NPC_<file>_wv.npz (the classical table: 24-image pixel MLE xp / yp / zp, Phi0 = the in-situ phase
field value, keep_pix, Nt, nn). Electrons = (ADU - offset map 'off'[c, y, x]) x gain 0.2299.

Selection: keep_pix, Nt.sum() >= nmin, nearest neighbour >= nn_min px, every frame >= frac_on x the window's mean frame
count (on through the window, so both angles carry signal), |zp| <= 0.45 um.
Output npz: d [n, 6, 4, 15, 15] float32 (e-), doff [n, 4, 2], x0 / y0 (pixel-MLE start relative to the ch0 patch centre),
z0, Phi0, cx, cy, w, fidx, row.
  python load_windows.py --files 2 3 4 --out <dir>/win_train.npz --per_file 1500
"""
import argparse, os
import numpy as np

WORK = '/mnt/data/dmdsf/simcode2_out/fourpi_v5/work'
GAIN = 0.22988506


def load(fi, per_file, nmin, nn_min, frac_on, seed):
    T = np.load(f'{WORK}/classical/real/cl_NPC_{fi:03d}_wv.npz')
    M = np.load(f'{WORK}/classical/patches/NPC/meta_{fi:03d}.npz')
    P = np.load(f'{WORK}/classical/patches/NPC/patches_{fi:03d}.npy', mmap_mode='r')
    off = np.load(f'{WORK}/smlm/camera/camera_NPC.npz')['off']
    row = M['row']
    Nt = T['Nt'][row]
    ok = (T['keep_pix'][row] & (Nt.sum(1) >= nmin) & (T['nn'][row] >= nn_min) & (np.abs(T['zp'][row]) <= 0.45)
          & (Nt.min(1) >= frac_on * Nt.mean(1)) & np.isfinite(T['Phi0'][row]))
    idx = np.nonzero(ok)[0]
    rng = np.random.default_rng(seed + fi)
    if per_file and len(idx) > per_file:
        idx = np.sort(rng.choice(idx, per_file, replace=False))
    adu = np.asarray(P[idx]).astype(np.float32)                    # [n, 6, 4, 15, 15]
    cor = M['corner'][idx].astype(np.int64)                         # [n, 4, 2] (x, y)
    yy, xx = np.arange(15)[:, None], np.arange(15)[None, :]
    o = np.stack([off[c][cor[:, c, 1, None, None] + yy, cor[:, c, 0, None, None] + xx] for c in range(4)], 1)   # [n, 4, 15, 15]
    d = (adu - o[:, None]) * GAIN
    r = row[idx]
    return dict(d=d.astype(np.float32), doff=M['doff'][idx].astype(np.float32), x0=(T['xp'][r] - T['cx'][r]).astype(np.float32),
                y0=(T['yp'][r] - T['cy'][r]).astype(np.float32), z0=T['zp'][r].astype(np.float32), Phi0=T['Phi0'][r].astype(np.float32),
                cx=T['cx'][r].astype(np.float32), cy=T['cy'][r].astype(np.float32), w=T['w'][r], fidx=np.full(len(idx), fi), row=r,
                Nt=Nt[idx].astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', type=int, nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--per_file', type=int, default=1500); ap.add_argument('--nmin', type=float, default=2500)
    ap.add_argument('--nn_min', type=float, default=9.0); ap.add_argument('--frac_on', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=20261127)
    a = ap.parse_args()
    parts = [load(fi, a.per_file, a.nmin, a.nn_min, a.frac_on, a.seed) for fi in a.files]
    R = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **R, args=str(vars(a)))
    print(a.out, len(R['d']), 'windows from files', a.files, flush=True)


if __name__ == '__main__':
    main()
