"""Real-data comparison on Tubulin-A647-3D (no ground truth): the plain-SMLM table, the classical MLE spline fit of the same
movie (earlier session, locs/Tubulin-A647-3D_locs.csv, flags == 0; "SMLM") and the challenge participants (standardized,
wobble- and drift-corrected CSVs: frame, x nm, y nm, z nm, photons).

  1. our table and SMLM: lateral + axial drift by DME v2 (simcode.util.drift.dme_v2, 3D: x, y, z with the sigmas)
  2. participants: frame offset to our frames by the cross-correlation of the per-frame counts (lag search +-30000);
     an affine map (x, y nm -> our px) by a robust least-squares fit on nearest-neighbour matches (< 1 px, same frame;
     3 rounds with 3 x MAD rejection); z: a linear map z_ours ~ a z_theirs + b on the same matches (reported; their z are
     kept in their own nm for the z statistics)
  3. common frames (our frame range mapped) and the common field; per method: localizations per frame, FRC (simcode
     evaluation.frc_halves: blocks of 500 frames, 5 nm grid, lateral), pair precision (nearest neighbour < 1 px in the next
     frame: robust sd of the difference / sqrt 2 per axis, by photon tercile; ours also vs the predicted sigma), photon and
     z quantiles
  4. renders (xy, colour = z) of the full field and zoom boxes at microtubule crossings / dense structure (zoompick.py on the
     SMLM baseline render), the SAME boxes for every method -> renders_full.png, renders_zoom.png
usage: python analysis/plain_smlm/realeval.py --ours <locs_plain.hdf5> --out <dir> [--methods SMAP-2018,Cspline,...]"""
import argparse, glob, json, os, sys
import numpy as np

D = '/mnt/data/SMLM_challenge/Tubulin-A647-3D'
PART = '/home/jc/simcode2/out/plain_smlm/participants'
CACHE = '/mnt/data/dmdsf/simcode2_out/plain_smlm/cache'
PX_NM = 117.6                   # the networks' / PSF fits' lateral pixel (z unit of our table)
PX_X, PX_Y = 117.0, 127.0       # nm per camera px along x / y of the participants' standardized files (affine fit of every
                                # submission onto our pixels: 117.0 / 127.0 +- 0.05; the cylindrical lens' anisotropic
                                # magnification): the lateral nm of every metric
NFR = 91946
LAG_HINTS = (20738, 22988)      # participant frame - our frame of the well-matched submissions (ThunderSTORM, 3D-DAOSTORM, MIAtool, Cspline; SMAP-2018)


def mad(v):
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else float('nan')


def load_smlm():
    c = CACHE + '/smlm_locs_flags0.npz'
    if not os.path.exists(c):
        import pandas as pd
        T = pd.read_csv(D + '/locs/Tubulin-A647-3D_locs.csv', usecols=['frame', 'x', 'y', 'z', 'photons', 'crlb_x', 'crlb_y', 'crlb_z', 'flags'])
        T = T[T['flags'] == 0]
        np.savez(c, **{k: T[k].to_numpy() for k in T.columns})
    z = dict(np.load(c))
    return dict(frame=z['frame'].astype(np.int64), x=z['x'], y=z['y'], z=z['z'] / PX_NM, photons=z['photons'],
                sx=z['crlb_x'], sy=z['crlb_y'], sz=z['crlb_z'] / PX_NM)        # z nominal nm -> px of 117.6 nm


def load_part(name):
    f = glob.glob(f'{PART}/{name}*_driftCorr.csv')[0]
    c = f'{CACHE}/part_{name}.npz'
    if not os.path.exists(c):
        import pandas as pd
        a = pd.read_csv(f, header=None).to_numpy(np.float64)
        np.savez(c, a=a)
    a = np.load(c)['a']
    a = a[np.isfinite(a).all(1)]
    return dict(frame=a[:, 0].astype(np.int64), xn=a[:, 1], yn=a[:, 2], zn=a[:, 3], photons=a[:, 4])


def load_ours(path):
    from simcode.dataset import Dataset
    ds = Dataset.load(path); F = ds.numpy()
    k = float(ds.pixel_nm) / PX_NM          # the table's z unit (px of its pixel_nm) -> px of PX_NM (this script's z unit)
    return dict(frame=F['frame'].astype(np.int64), x=F['pos'][:, 0], y=F['pos'][:, 1], z=F['pos'][:, 2] * k, sx=F['crlb'][:, 0],
                sy=F['crlb'][:, 1], sz=F['crlb'][:, 2] * k, photons=F['photons'], p=F['score'])


def drift_correct(L, nfr, log):
    from simcode.util.drift import dme_v2
    ok = (L['sx'] > 0) & (L['sx'] < 0.6) & np.isfinite(L['z'])
    pos = np.stack([L['x'], L['y'], L['z']], 1)[ok]; cr = np.stack([L['sx'], L['sy'], L['sz']], 1)[ok]
    nfr = min(nfr, int(L['frame'].max()) + 1)
    dr = np.asarray(dme_v2(pos, L['frame'][ok], cr, nfr))
    log(f'drift: lateral range {np.ptp(dr[:, 0]) * PX_X:.0f} / {np.ptp(dr[:, 1]) * PX_Y:.0f} nm, axial {np.ptp(dr[:, 2]) * PX_NM:.0f} nm')
    L = dict(L); f = L['frame']
    L['x'] = L['x'] - dr[f, 0]; L['y'] = L['y'] - dr[f, 1]; L['z'] = L['z'] - dr[f, 2]
    return L, dr


def frame_offset(fa, fb, maxlag=30000):
    """lag with fb = fa + lag maximising the correlation of the per-frame counts"""
    n = int(max(fa.max(), fb.max()) + maxlag + 2)
    ca = np.bincount(fa, minlength=n)[:n].astype(float); cb = np.bincount(np.clip(fb, 0, n - 1), minlength=n)[:n].astype(float)
    ca -= ca.mean(); cb -= cb.mean()
    F = np.fft.rfft(ca, 2 * n); G = np.fft.rfft(cb, 2 * n)
    cc = np.fft.irfft(np.conj(F) * G, 2 * n)
    lags = np.r_[np.arange(0, maxlag), np.arange(-maxlag, 0)]
    vals = np.r_[cc[:maxlag], cc[-maxlag:]]
    j = int(np.argmax(vals)); return int(lags[j]), float(vals[j] / np.sqrt((ca ** 2).sum() * (cb ** 2).sum()))


def match_frames(A, B, r, fsel=None, nmax=400000):
    """same-frame nearest neighbours within r (A, B: dict frame, X [n, 2]); -> (ia, ib)"""
    from scipy.spatial import cKDTree
    oa, ob = np.argsort(A['frame'], kind='stable'), np.argsort(B['frame'], kind='stable')
    fa, fb = A['frame'][oa], B['frame'][ob]
    fr = np.intersect1d(np.unique(fa), np.unique(fb))
    if fsel is not None: fr = fr[np.isin(fr, fsel)]
    sa, sb = np.searchsorted(fa, fr), np.searchsorted(fb, fr)
    ea, eb = np.searchsorted(fa, fr, 'right'), np.searchsorted(fb, fr, 'right')
    IA, IB = [], []; n = 0
    for f, a0, a1, b0, b1 in zip(fr, sa, ea, sb, eb):
        ia, ib = oa[a0:a1], ob[b0:b1]
        d, j = cKDTree(B['X'][ib]).query(A['X'][ia], distance_upper_bound=r)
        ok = np.isfinite(d); IA.append(ia[ok]); IB.append(ib[j[ok]]); n += ok.sum()
        if n > nmax: break
    return np.concatenate(IA), np.concatenate(IB)


def align(P, ref, log):
    """participant P (nm) -> our px frame: frame lag, affine xy map, z relation"""
    lag, cc = frame_offset(ref['frame'], P['frame'])
    R0 = dict(frame=ref['frame'], X=np.stack([ref['x'], ref['y']], 1))
    # initial map: per-axis scale (nm / px) from a few candidates and the shift from the cross-correlation of the
    # time-integrated renders (0.5 px bins); then the lag refined by the number of same-frame matches within 0.3 px in a
    # block of 3000 frames (lags +-6), then affine refits on the matches
    X = np.stack([P['xn'], P['yn']], 1)
    def hist(xy):
        return np.histogram2d(xy[:, 1], xy[:, 0], bins=[600, 700], range=[[-15, 285], [-15, 335]])[0]
    Hr = hist(R0['X']); Fr = np.fft.rfft2(Hr - Hr.mean())
    best = None
    for sx in (117.0, 117.6, 118.2, 126.5):
        for sy in (117.0, 117.6, 118.2, 126.5):
            Xs = X / [sx, sy]
            Hp = hist(Xs - np.median(Xs, 0) + np.median(R0['X'], 0))
            xc = np.fft.irfft2(Fr * np.conj(np.fft.rfft2(Hp - Hp.mean())), Hr.shape)
            j = np.unravel_index(np.argmax(xc), xc.shape); v = xc[j] / (np.linalg.norm(Hr - Hr.mean()) * np.linalg.norm(Hp - Hp.mean()))
            if best is None or v > best[0]:
                dy = (j[0] if j[0] < Hr.shape[0] // 2 else j[0] - Hr.shape[0]) * 0.5
                dx = (j[1] if j[1] < Hr.shape[1] // 2 else j[1] - Hr.shape[1]) * 0.5
                best = (v, sx, sy, dx, dy, np.median(Xs, 0))
    v, sx, sy, dx, dy, med = best
    A = np.eye(3); A[0, 0], A[1, 1] = 1 / sx, 1 / sy
    A[:2, 2] = -med + np.median(R0['X'], 0) + [dx, dy]
    log(f'  initial map: scale {sx} / {sy} nm per px, shift {dx:+.1f} / {dy:+.1f} px (render correlation {v:.3f})')

    def refit(Pf, A, radii):
        for r in radii:
            Xm = X @ A[:2, :2].T + A[:2, 2]
            ia, ib = match_frames(dict(frame=Pf, X=Xm), R0, r)
            src = np.c_[X[ia], np.ones(len(ia))]; dst = R0['X'][ib]
            w = np.ones(len(ia), bool)
            for _ in range(3):
                M, *_ = np.linalg.lstsq(src[w], dst[w], rcond=None)
                res = np.linalg.norm(src @ M - dst, axis=1); w = res < 3 * np.median(res) + 1e-9
            A = np.eye(3); A[:2, :2] = M[:2].T; A[:2, 2] = M[2]
        return A
    Xm = X @ A[:2, :2].T + A[:2, 2]
    fs = np.arange(40000, 43000)
    # candidate lags: around the count-correlation peak and around the lags of the other participants (LAG_HINTS: the
    # count correlation of the sparse submissions can peak far off)
    cands = sorted(set(range(lag - 6, lag + 7)) | {h + d for h in LAG_HINTS for d in range(-4, 5)})
    cnt = {L_: len(match_frames(dict(frame=P['frame'] - L_, X=Xm), R0, 0.5, fsel=fs, nmax=10 ** 9)[0]) for L_ in cands}
    lag0, lag = lag, max(cnt, key=cnt.get)
    cnt = {L_ - lag0: v for L_, v in cnt.items() if abs(L_ - lag) <= 3}
    log(f'  frame lag {lag} (count-correlation peak {cc:.3f}; refined by 0.5 px matches {sorted(cnt.items())})')
    Pf = P['frame'] - lag
    A = refit(Pf, A, (2.0, 1.0))
    A = refit(Pf, A, (1.0, 1.0))
    Xm = X @ A[:2, :2].T + A[:2, 2]
    ia, ib = match_frames(dict(frame=Pf, X=Xm), dict(frame=ref['frame'], X=np.stack([ref['x'], ref['y']], 1)), 0.5)
    zr = np.polyfit(P['zn'][ia], ref['z'][ib] * PX_NM, 1)
    info = dict(lag=lag, count_corr=cc, n_match=int(len(ia)), resid_px=float(np.median(np.linalg.norm(Xm[ia] - np.stack([ref['x'][ib], ref['y'][ib]], 1), axis=1))),
                affine=A.tolist(), their_nm_per_our_px=[float(1 / np.linalg.norm(A[:2, 0])), float(1 / np.linalg.norm(A[:2, 1]))],
                z_fit_ours_nm_vs_theirs=dict(slope=float(zr[0]), offset_nm=float(zr[1])))
    log('  ' + json.dumps({k: v for k, v in info.items() if k != 'affine'}))
    L = dict(frame=Pf, x=Xm[:, 0], y=Xm[:, 1], z=P['zn'] / PX_NM, photons=P['photons'])
    return L, info


def pair_precision(L, r=1.0, nmax=3000000, lag=1):
    """nearest neighbours within r px in the frame lag frames later (the same emitter still on): robust sd / sqrt 2 per
    axis (nm), by photon tercile. lag 1 = consecutive frames; for a method with a context window of W frames (ours: 3)
    the estimates of frames closer than W share input frames and are correlated: lag >= W is the independent pair."""
    B = dict(frame=L['frame'] - lag, X=np.stack([L['x'], L['y']], 1))
    A = dict(frame=L['frame'], X=B['X'])
    ia, ib = match_frames(A, B, r, nmax=nmax)
    ok = ia != ib
    ia, ib = ia[ok], ib[ok]
    sc = dict(x=PX_X, y=PX_Y, z=PX_NM)
    d = lambda k: (L[k][ib] - L[k][ia]) * sc[k]
    out = dict(n_pairs=int(len(ia)), x_nm=mad(d('x')) / np.sqrt(2), y_nm=mad(d('y')) / np.sqrt(2), z_nm=mad(d('z')) / np.sqrt(2))
    ph = 0.5 * (L['photons'][ia] + L['photons'][ib]); q = np.quantile(ph, [1 / 3, 2 / 3]); terc = []
    for lo, hi in ((0, q[0]), (q[0], q[1]), (q[1], np.inf)):
        m = (ph >= lo) & (ph < hi)
        t = dict(photons_median=float(np.median(ph[m])), x_nm=mad(d('x')[m]) / np.sqrt(2), z_nm=mad(d('z')[m]) / np.sqrt(2))
        if 'sx' in L:
            sxp = np.sqrt(0.5 * (L['sx'][ia] ** 2 + L['sx'][ib] ** 2))[m] * PX_X
            szp = np.sqrt(0.5 * (L['sz'][ia] ** 2 + L['sz'][ib] ** 2))[m] * PX_NM
            t.update(pred_x_nm=float(np.median(sxp)), pred_z_nm=float(np.median(szp)),
                     zscore_x=mad(d('x')[m] / np.sqrt(2) / sxp), zscore_z=mad(d('z')[m] / np.sqrt(2) / szp))
        terc.append(t)
    out['by_photon_tercile'] = terc
    return out


def render(L, box, px_nm=10.0, zr=None):
    """xy render, colour = z over the method's own 5-95 % z range (the methods' z conventions differ)"""
    import matplotlib.cm as cm
    if zr is None: zr = tuple(np.quantile(L['z'] * PX_NM, [0.05, 0.95]))
    x0, x1, y0, y1 = box
    m = (L['x'] >= x0) & (L['x'] < x1) & (L['y'] >= y0) & (L['y'] < y1)
    sx_, sy_ = PX_X / px_nm, PX_Y / px_nm; W, H = int((x1 - x0) * sx_), int((y1 - y0) * sy_)
    ix = np.clip(((L['x'][m] - x0) * sx_).astype(int), 0, W - 1); iy = np.clip(((L['y'][m] - y0) * sy_).astype(int), 0, H - 1)
    zz = np.clip((L['z'][m] * PX_NM - zr[0]) / (zr[1] - zr[0]), 0, 1)
    cnt = np.zeros((H, W)); zs = np.zeros((H, W))
    np.add.at(cnt, (iy, ix), 1); np.add.at(zs, (iy, ix), zz)
    from scipy.ndimage import gaussian_filter
    c = gaussian_filter(cnt, 1.0); zm = gaussian_filter(zs, 1.0) / np.maximum(c, 1e-9)
    v = np.clip(c / max(np.percentile(c[c > 0], 99.5), 1e-9), 0, 1) if (c > 0).any() else c
    rgb = cm.turbo(zm)[..., :3] * v[..., None]
    return rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ours', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--methods', default='SMAP-2018,Cspline,ThunderSTORM-WOBBLE,3D-DAOSTORM-WOBBLE,RapidSTORM-WOBBLE,MIAtool-WOBBLE,QuickPALM')
    ap.add_argument('--p_min', type=float, default=0.5)
    ap.add_argument('--max_sigma_nm', type=float, default=None, help='our rows with max(sx, sy) (nm) at most this')
    ap.add_argument('--z_ours_offset_nm', type=float, default=None, help='shift of our z for the colour scale (default: median match)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
    logf = open(a.out + '/realeval.log', 'a')
    def log(*v):
        s = ' '.join(str(x) for x in v); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    M = {}; info = {}
    O = load_ours(a.ours)
    keep = O['p'] >= a.p_min
    if a.max_sigma_nm: keep &= np.maximum(O['sx'] * PX_X, O['sy'] * PX_Y) <= a.max_sigma_nm
    O = {k: v[keep] for k, v in O.items()}
    log(f'ours: {len(O["x"])} rows'); O, dr = drift_correct(O, NFR, log); M['SIMCODE plain'] = O
    np.save(a.out + '/drift_ours.npy', dr)
    S = load_smlm(); log(f'SMLM: {len(S["x"])} rows'); S, _ = drift_correct(S, NFR, log); M['SMLM (MLE spline)'] = S
    for nm in a.methods.split(','):
        log(nm); P = load_part(nm); L, info[nm] = align(P, S, log); M[nm.replace('-WOBBLE', '')] = L
    # common frames: those of the movie covered by every participant (after the lag)
    f0 = max([0] + [int(np.percentile(L['frame'], 0.01)) for L in M.values()]); f1 = min([NFR] + [int(np.percentile(L['frame'], 99.99)) + 1 for L in M.values()])
    box = (2.0, 322.0, 2.0, 269.0)
    log(f'common frames {f0} .. {f1}')
    R = {}
    for nm, L in M.items():
        m = (L['frame'] >= f0) & (L['frame'] < f1) & (L['x'] >= box[0]) & (L['x'] < box[1]) & (L['y'] >= box[2]) & (L['y'] < box[3])
        L = {k: v[m] for k, v in L.items()}; M[nm] = L
        from simcode.evaluation.frc import frc_halves
        fr = frc_halves(L['x'] * PX_X, L['y'] * PX_Y, L['frame'], blk=500, px=5.0, units='nm')
        pp = pair_precision(L); pp3 = pair_precision(L, lag=3)
        R[nm] = dict(n=int(len(L['x'])), per_frame=len(L['x']) / (f1 - f0), frc_nm=float(fr), pair=pp, pair_lag3=pp3,
                     photons_q=np.quantile(L['photons'], [0.05, 0.5, 0.95]).tolist(), z_nm_q=np.quantile(L['z'] * PX_NM, [0.05, 0.5, 0.95]).tolist())
        log(nm, json.dumps(dict(n=R[nm]['n'], per_frame=round(R[nm]['per_frame'], 1), frc=round(fr, 1), pair_x=round(pp['x_nm'], 1), pair_z=round(pp['z_nm'], 1), pair3_x=round(pp3['x_nm'], 1), pair3_z=round(pp3['z_nm'], 1), n_pair=pp['n_pairs'], n_pair3=pp3['n_pairs'])))
    json.dump(dict(frames=[f0, f1], field_px=box, alignment=info, results=R), open(a.out + '/realeval.json', 'w'), indent=1)
    # renders: the same boxes for every method (zoom boxes at crossings of the SMLM render)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from zoompick import pick_crossings
    S = M['SMLM (MLE spline)']
    # bright compact blobs (fiducial-like aggregates, out-of-focus clusters) win the density ranking of the crossings: the
    # localizations in 1 px bins with more than 8 x the median non-empty bin count are left out of the box search
    Hc, _, _ = np.histogram2d(S['y'], S['x'], bins=[271, 324], range=[[-0.5, 270.5], [-0.5, 323.5]])
    thr = 8 * np.median(Hc[Hc > 0])
    iy = np.clip(np.round(S['y']).astype(int), 0, 270); ix = np.clip(np.round(S['x']).astype(int), 0, 323)
    ok = Hc[iy, ix] <= thr
    boxes = pick_crossings(S['x'][ok], S['y'][ok], lim=(10, 314, 10, 261), n=4, size=17.0, px=0.25)
    json.dump(boxes, open(a.out + '/zoom_boxes_px.json', 'w'))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    names = list(M)
    fig, ax = plt.subplots(2, (len(names) + 1) // 2, figsize=(4.5 * ((len(names) + 1) // 2), 8.5))
    for k, nm in enumerate(names):
        A = ax.flat[k]; A.imshow(render(M[nm], box, px_nm=40.0)); A.set_title(f'{nm}\nFRC {R[nm]["frc_nm"]:.0f} nm', fontsize=9); A.axis('off')
        for (x0, x1, y0, y1) in boxes:
            sx_, sy_ = PX_X / 40.0, PX_Y / 40.0
            A.add_patch(plt.Rectangle(((x0 - box[0]) * sx_, (y0 - box[2]) * sy_), (x1 - x0) * sx_, (y1 - y0) * sy_, fill=False, ec='w', lw=0.6))
    for A in ax.flat[len(names):]: A.axis('off')
    fig.tight_layout(); fig.savefig(a.out + '/renders_full.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(len(boxes), len(names), figsize=(2.6 * len(names), 2.7 * len(boxes)), squeeze=False)
    for i, b in enumerate(boxes):
        for k, nm in enumerate(names):
            A = ax[i, k]; A.imshow(render(M[nm], b, px_nm=8.0)); A.axis('off')
            if i == 0: A.set_title(nm, fontsize=8)
    fig.tight_layout(); fig.savefig(a.out + '/renders_zoom.png', dpi=170); plt.close(fig)
    log('written', a.out)


if __name__ == '__main__':
    main()
