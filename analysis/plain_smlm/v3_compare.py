"""SIMCODE plain v3 (psf/tub3d_v3.psf.zip) and v2L (v2 with a DECODE-sized training budget) vs v2 vs DECODE / LiteLoc (and the MLE / SMLM baselines) on Tubulin-A647-3D.

  bench   the five bench_v2 movies (bead-spline PSF, the movies of dl_compare/bench/BENCH_DL.md): bench.py evaluate rows of
          v3 (bench_v3/<movie>_eval.json), v2 (bench_v2), DECODE / LiteLoc (dl_compare/bench) and the MLE, plus the median
          match offsets (dl_compare/scripts/bench_dl.offsets) -> <out>/BENCH_V3.md
  real    the real movie with the protocol of dl_compare/scripts/compare.py (its functions, unchanged): frames 10 .. 91923, field
          2-322 x 2-269 px, DME v2 per method, FRC (500-frame blocks, 5 nm), FRC / pair precision at matched counts (each
          method's rows by its own predicted lateral sigma to the reference count), pair precision 3 frames apart (also in
          fixed photon bins), z vs v3 on matched spots, renders with the zoom boxes of eval_v2_sel20; plus the microtubule
          z ruler on the tables (ruler()) -> <out>/compare_v3.json, V3_TABLE.md, renders_*.png
usage: python v3_compare.py bench|real --out <dir>"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PS = '/home/jc/simcode2/out/plain_smlm'
sys.path.insert(0, PS + '/dl_compare/scripts')
import realeval as RE
import compare as CP                     # dl_compare/scripts/compare.py (read only)
import dl_common as L

MOVIES = ['d1_p2500', 'd3_p2500', 'd8_p2500', 'd3_p800', 'd3_p6000']
LABEL = {'d1_p2500': '0.001 /px, 2500 e- (data-like)', 'd3_p2500': '0.003 /px, 2500 e-', 'd8_p2500': '0.008 /px, 2500 e-',
         'd3_p800': '0.003 /px, 800 e-', 'd3_p6000': '0.003 /px, 6000 e-'}
MT_SEGMENTS = '/mnt/data/SMLM_challenge/Tubulin-A647-3D/insitu/mt_main.json'


def our_table(path):
    """our hdf5 table as the dict of bench_dl.offsets (x, y px; z px of the table's pixel_nm = 117.0)"""
    from simcode.dataset import Dataset
    F = Dataset.load(path).numpy()
    return dict(frame=F['frame'].astype(np.int64), x=F['pos'][:, 0], y=F['pos'][:, 1], z=F['pos'][:, 2])


def st_bench(a):
    import bench_dl as BD
    os.makedirs(a.out, exist_ok=True)
    rows = ['| movie | method | Jaccard | recall | precision | robust sd x / z (nm) | RMSE lat / ax (nm) | > 60 nm | z-score rms x / z | offset x / y / z (nm) |',
            '|---|---|---|---|---|---|---|---|---|---|']
    for mv in MOVIES:
        gt = np.load(f'{PS}/bench_v2/{mv}.npz')['gt']
        ent = []
        for meth, f, locs in (('SIMCODE plain v3', f'{PS}/bench_v3/{mv}_eval.json', f'{PS}/bench_v3/{mv}/locs_plain.hdf5'),
                              *[(f'SIMCODE plain {t}', f'{PS}/bench_{t}/{mv}_eval.json', f'{PS}/bench_{t}/{mv}/locs_plain.hdf5')
                                for t in ('v2L', 'v2Lpp', 'v2lion', 'v2lionpp')],
                              ('SIMCODE plain v2', f'{PS}/bench_v2/{mv}_eval.json', f'{PS}/bench_v2/{mv}/locs_plain.hdf5'),
                              ('DECODE', f'{PS}/dl_compare/bench/{mv}_decode_eval.json', None),
                              ('LiteLoc', f'{PS}/dl_compare/bench/{mv}_liteloc_eval.json', None),
                              ('MLE', f'{PS}/bench_v2/{mv}_mle_eval.json', None)):
            if not os.path.exists(f): continue
            r = json.load(open(f))
            if locs and os.path.exists(locs) and 'dx_nm' not in r:
                r.update(BD.offsets(gt, our_table(locs)))
            ent.append((meth, r))
        for i, (meth, r) in enumerate(ent):
            off = f"{r['dx_nm']:+.1f} / {r['dy_nm']:+.1f} / {r['dz_nm']:+.1f}" if 'dx_nm' in r else ''
            rows.append(f"| {LABEL[mv] if i == 0 else ''} | {meth} | {r['jaccard']:.3f} | {r['recall']:.3f} | {r['precision']:.3f} | "
                        f"{r['rsd_x_nm']:.1f} / {r['rsd_z_nm']:.1f} | {r['rmse_lat_nm']:.1f} / {r['rmse_ax_nm']:.1f} | {100 * r['frac_lat_gt_60nm']:.1f} % | "
                        f"{r.get('zrms_x', float('nan')):.2f} / {r.get('zrms_z', float('nan')):.2f} | {off} |")
    # extra: the same movies (same seeds / emitters) rendered with the v3 PSF (bench_v3psf), v2 and v3 only
    rows += ['', 'Movies rendered with the v3 PSF (bench_v3psf, same emitters):', '', rows[0], rows[1]]
    for mv in MOVIES:
        gt = None; i = 0
        for v in ('v3', 'v2'):
            f = f'{PS}/bench_v3psf/{mv}_{v}_eval.json'
            if not os.path.exists(f): continue
            r = json.load(open(f))
            if gt is None: gt = np.load(f'{PS}/bench_v3psf/{mv}.npz')['gt']
            r.update(BD.offsets(gt, our_table(f'{PS}/bench_v3psf/{mv}_{v}/locs_plain.hdf5')))
            rows.append(f"| {LABEL[mv] if i == 0 else ''} | SIMCODE plain {v} | {r['jaccard']:.3f} | {r['recall']:.3f} | {r['precision']:.3f} | "
                        f"{r['rsd_x_nm']:.1f} / {r['rsd_z_nm']:.1f} | {r['rmse_lat_nm']:.1f} / {r['rmse_ax_nm']:.1f} | {100 * r['frac_lat_gt_60nm']:.1f} % | "
                        f"{r.get('zrms_x', float('nan')):.2f} / {r.get('zrms_z', float('nan')):.2f} | {r['dx_nm']:+.1f} / {r['dy_nm']:+.1f} / {r['dz_nm']:+.1f} |")
            i += 1
    open(f'{a.out}/BENCH_V3.md', 'w').write('\n'.join(rows) + '\n')
    print('\n'.join(rows))


def ruler(Lc, maxframe=40000, lag=3, r_pair=0.7):
    """microtubule z ruler on a localization table (the 33 kept straight segments of the earlier in-situ study, as
    insitu.py ruler, which fits spots with a PSF): rows of frames < maxframe within 2.5 px of a segment; per segment the
    perpendicular offset u and z (nm) with the median per 4000-frame block removed; robust sd over the bright half (own
    photons); repeat precision from the same emitter lag frames later (< r_pair px; lag 3 = independent estimates for the
    3-frame context windows); W = sqrt(sd^2 - prec^2); medians over the segments and of W_z / W_u"""
    S = [s for s in json.load(open(MT_SEGMENTS))['segments'] if s['kept']]
    m0 = Lc['frame'] < maxframe
    X, Y, Z, F, I = Lc['x'][m0], Lc['y'][m0], Lc['z'][m0] * RE.PX_NM, Lc['frame'][m0], Lc['photons'][m0]
    PXY = np.array([RE.PX_X, RE.PX_Y])
    seg = np.full(len(X), -1); U = np.zeros(len(X))
    for i, s in enumerate(S):
        c = np.array(s['centre_px']); e = np.array(s['direction']); n = np.array([-e[1], e[0]])
        r = np.stack([X, Y], 1) - c
        m = (np.abs(r @ e) < s['length_px'] / 2) & (np.abs(r @ n) < 2.5) & (seg < 0)
        seg[m] = i
    k = seg >= 0
    X, Y, Z, F, I, seg = X[k], Y[k], Z[k], F[k], I[k], seg[k]
    bright = I > np.quantile(I, 0.5)
    blk = F // 4000
    su, sz, pu, pz = [], [], [], []
    for i, s in enumerate(S):
        mi = seg == i
        c = np.array(s['centre_px']) * PXY; e = np.array(s['direction']) * PXY; e = e / np.linalg.norm(e); n = np.array([-e[1], e[0]])
        u = (np.stack([X, Y], 1) * PXY - c) @ n
        uu, zz = u.copy(), Z.copy()
        for b in np.unique(blk[mi]):
            mb = mi & (blk == b)
            if mb.sum() >= 5: uu[mb] -= np.median(u[mb]); zz[mb] -= np.median(Z[mb])
            else: uu[mb] = np.nan
        mm = mi & bright & np.isfinite(uu) & (np.abs(uu) < 150)
        if mm.sum() < 30: continue
        su.append(RE.mad(uu[mm])); sz.append(RE.mad(zz[mm]))
        ii = np.nonzero(mi & bright & np.isfinite(uu))[0]
        du, dz = [], []
        if len(ii):
            fr = F[ii]; o = np.argsort(fr); ii, fr = ii[o], fr[o]
            pos = {}
            for j, f in zip(ii, fr): pos.setdefault(int(f), []).append(j)
            for j, f in zip(ii, fr):
                cand = pos.get(int(f) + lag, [])
                if not cand: continue
                cand = np.array(cand); dd = np.hypot(X[cand] - X[j], Y[cand] - Y[j]); m_ = dd < r_pair
                if m_.sum() == 1: q = cand[m_][0]; du.append(u[q] - u[j]); dz.append(Z[q] - Z[j])
        pu.append(RE.mad(np.array(du)) / np.sqrt(2) if len(du) >= 10 else np.nan)
        pz.append(RE.mad(np.array(dz)) / np.sqrt(2) if len(dz) >= 10 else np.nan)
    su, sz, pu, pz = (np.array(v) for v in (su, sz, pu, pz))
    Wu = np.sqrt(np.clip(su ** 2 - pu ** 2, 0, None)); Wz = np.sqrt(np.clip(sz ** 2 - pz ** 2, 0, None))
    ok = np.isfinite(Wu) & np.isfinite(Wz) & (Wu > 0)
    return dict(n_segments=int(len(su)), n_rows=int(len(X)), sd_u_nm=float(np.median(su)), sd_z_nm=float(np.median(sz)),
                prec_u_nm=float(np.nanmedian(pu)), prec_z_nm=float(np.nanmedian(pz)), W_u_nm=float(np.median(Wu[ok])),
                W_z_nm=float(np.median(Wz[ok])), W_ratio_z_u=float(np.median(Wz[ok] / Wu[ok])), n_W=int(ok.sum()))


def st_real(a):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', default='v3,v2L,v2', help='our models: tag[@p_min] -> real_<tag>/locs_plain.hdf5, rows p >= p_min (default 0.5; '
                    'the post-processing config tables real_<tag>pp: @0.4); missing ones skipped')
    ap.add_argument('--ref', default='v2', help='reference count = this model\'s sigma <= 20 nm rows (v2: the count of DL_TABLE.md)')
    ap.add_argument('--decode', default=f'{PS}/dl_compare/real/dec_tub3d.npz'); ap.add_argument('--liteloc', default=f'{PS}/dl_compare/real/ll_tub3d.npz')
    o = ap.parse_args(a.rest)
    os.makedirs(a.out, exist_ok=True)
    logf = open(a.out + '/compare_v3.log', 'a')
    def log(*v):
        s = ' '.join(str(x) for x in v); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    nfr = CP.F1 - CP.F0
    full, infos = {}, {}
    spec = dict((t.partition('@')[0], float(t.partition('@')[2] or 0.5)) for t in o.tags.split(','))
    tags = [t for t in spec if os.path.exists(f'{PS}/real_{t}/locs_plain.hdf5')]
    for tag in tags:
        O = RE.load_ours(f'{PS}/real_{tag}/locs_plain.hdf5'); O = {k: v[O['p'] >= spec[tag]] for k, v in O.items()}
        s20 = CP.sig_nm(O) <= 20.0; s30 = CP.sig_nm(O) <= 30.0
        log(f'{tag}: sigma <= 20 nm {s20.sum()} rows, <= 30 nm {s30.sum()}, all p >= 0.5 {len(O["x"])}')
        full[f'SIMCODE plain {tag} (sigma <= 20 nm)'], dr = RE.drift_correct({k: v[s20] for k, v in O.items()}, RE.NFR, log)
        Oa = dict(O); f = Oa['frame']                       # all rows: the drift of the sigma <= 20 nm rows (as compare.py)
        Oa['x'] = Oa['x'] - dr[f, 0]; Oa['y'] = Oa['y'] - dr[f, 1]; Oa['z'] = Oa['z'] - dr[f, 2]
        full[f'SIMCODE plain {tag} (all)'] = Oa
        full[f'SIMCODE plain {tag} (sigma <= 30 nm)'] = {k: v[s30] for k, v in Oa.items()}
    for nm, path in (('DECODE', o.decode), ('LiteLoc', o.liteloc)):
        D, infos[nm] = CP.load_dl(path)
        log(f'{nm}: {len(D["x"])} rows'); full[nm], _ = RE.drift_correct(D, RE.NFR, log)
    S = RE.load_smlm(); log(f'SMLM: {len(S["x"])} rows'); full['SMLM (MLE spline)'], _ = RE.drift_correct(S, RE.NFR, log)
    M = {nm: CP.crop(v) for nm, v in full.items()}
    ref = f'SIMCODE plain {o.ref} (sigma <= 20 nm)'; n_ref = len(M[ref]['x'])
    log(f'reference count: {ref}, {n_ref / nfr:.1f} / frame')
    sel = {}
    for nm in ['DECODE', 'LiteLoc'] + [f'SIMCODE plain {t} (all)' for t in tags if t != o.ref]:
        lab = nm.replace(' (all)', '')
        if len(M[nm]['x']) > n_ref:
            sel[f'{lab} (matched to {o.ref} sigma <= 20 nm count)'], th = CP.select_count(M[nm], n_ref); log(f'{lab} matched: own sigma <= {th:.1f} nm')
    for t in tags:
        for nm in ('DECODE', 'LiteLoc'):
            sel[f'SIMCODE plain {t} (matched to {nm} count)'], th = CP.select_count(M[f'SIMCODE plain {t} (all)'], len(M[nm]['x']))
            log(f'{t} matched to {nm} count: sigma <= {th:.1f} nm')
    M.update(sel)
    R = {}
    for nm, Lc in M.items():
        t0 = time.time(); R[nm] = CP.metrics(Lc, nfr); R[nm]['ruler'] = ruler(Lc)
        p3 = R[nm]['pair_lag3']; ru = R[nm]['ruler']
        log(nm, json.dumps(dict(per_frame=round(R[nm]['per_frame'], 1), frc=round(R[nm]['frc_nm'], 1), pair3_x=round(p3['x_nm'], 1), pair3_z=round(p3['z_nm'], 1),
                                ruler_W=round(ru['W_ratio_z_u'], 2), ruler_prec_z=round(ru['prec_z_nm'], 1), t=round(time.time() - t0))))
        json.dump(dict(frames=[CP.F0, CP.F1], field_px=CP.FIELD, infos=infos, results=R), open(a.out + '/compare_v3.json', 'w'), indent=1, default=float)
    zref = f'SIMCODE plain {o.ref} (all)'
    zc = {nm: CP.z_vs(M[nm], M[zref]) for nm in [f'SIMCODE plain {t} (all)' for t in tags if t != o.ref] + ['DECODE', 'LiteLoc', 'SMLM (MLE spline)']}
    log('z vs', zref, json.dumps(zc))
    json.dump(dict(frames=[CP.F0, CP.F1], field_px=CP.FIELD, infos=infos, results=R, z_vs_ref=zc, z_ref=zref), open(a.out + '/compare_v3.json', 'w'), indent=1, default=float)
    table(a.out)
    boxes = json.load(open(CP.BOXES))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    names = [n for n in [f'SIMCODE plain {t} (sigma <= 20 nm)' for t in tags] + [f'DECODE (matched to {o.ref} sigma <= 20 nm count)',
                         f'LiteLoc (matched to {o.ref} sigma <= 20 nm count)', 'SMLM (MLE spline)'] if n in M]
    fig, ax = plt.subplots(len(boxes), len(names), figsize=(2.6 * len(names), 2.7 * len(boxes)), squeeze=False)
    for i, b in enumerate(boxes):
        for k, nm in enumerate(names):
            A = ax[i, k]; A.imshow(RE.render(M[nm], b, px_nm=8.0)); A.axis('off')
            if i == 0: A.set_title(nm.replace(' (', '\n('), fontsize=7)
    fig.tight_layout(); fig.savefig(a.out + '/renders_zoom.png', dpi=170); plt.close(fig)
    log('written', a.out)


def table(out):
    C = json.load(open(out + '/compare_v3.json')); R = C['results']
    rows = ['| method | rows / frame | FRC (nm) | pair 3 frames apart x / z (nm) | z-score x / z (pairs, 1500-2500 ph) | ruler prec_z (nm) | ruler W_u / W_z (nm) | ruler W_z / W_u | z vs ref model: slope / offset / sd (nm) |',
            '|---|---|---|---|---|---|---|---|---|']
    zc = C.get('z_vs_ref', {})
    for nm, r in R.items():
        p3 = r['pair_lag3']; ru = r['ruler']
        b = [v for v in r['pair_lag3_bins'] if v['bin'][0] == 1500]
        zs = f"{b[0]['zscore_x']:.2f} / {b[0]['zscore_z']:.2f}" if b and 'zscore_x' in b[0] else ''
        zv = zc.get(nm)
        zt = f"{zv['slope_vs_ours']:.3f} / {zv['median_offset_nm']:+.0f} / {zv['robust_sd_nm']:.0f}" if zv else ''
        rows.append(f"| {nm} | {r['per_frame']:.1f} | {r['frc_nm']:.1f} | {p3['x_nm']:.1f} / {p3['z_nm']:.1f} | {zs} | {ru['prec_z_nm']:.1f} | "
                    f"{ru['W_u_nm']:.1f} / {ru['W_z_nm']:.1f} | {ru['W_ratio_z_u']:.2f} | {zt} |")
    open(out + '/V3_TABLE.md', 'w').write('\n'.join(rows) + '\n')
    print('\n'.join(rows))


def _train_h(tag):
    """training wall time (h) of model_<tag> from the last log lines of its detector / emitter runs"""
    T = f'{PS}/train'; base = tag[:-2] if tag.endswith('pp') else tag
    det = f'detector_{base}' if os.path.exists(f'{T}/detector_{base}/log.jsonl') else 'detector_v2'; tot, parts = 0.0, []
    for nm in (det, f'emitter_{base}'):
        f = f'{T}/{nm}/log.jsonl'
        if not os.path.exists(f): continue
        last = json.loads(open(f).read().strip().split('\n')[-1]); tot += last['t']; parts.append(f"{last['step'] // 1000}k {nm.split('_')[0]} {last['t']} s")
    return tot / 3600, parts


def st_dlrows(a):
    """our rows in the columns of dl_compare/eval/DL_TABLE.md, appended to it between markers (replaced on a rerun):
    FRC at matched count = the model's rows selected by its own sigma to the v2 sigma <= 20 nm count (the count of the DL rows)"""
    C = json.load(open(a.out + '/compare_v3.json')); R = C['results']
    lines = ['<!-- v3_compare rows -->', '', f'Rows added by analysis/plain_smlm/v3_compare.py ({a.out}; the same protocol, recomputed for every method listed there):', '',
             '| method | rows / frame | FRC (nm) | FRC at matched count (nm) | pair 3 frames apart x / z (nm) | same, at matched count | z-score x / z (pairs, 1500-2500 ph) | sim Jaccard / sd x / z (data-like) | sim z-score rms x / z | training | ruler W_z / W_u (prec_z nm) |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    def zs(r):
        b = [v for v in r['pair_lag3_bins'] if v['bin'][0] == 1500]
        return f"{b[0]['zscore_x']:.2f} / {b[0]['zscore_z']:.2f}" if b and 'zscore_x' in b[0] else ''
    ref = C.get('z_ref', 'SIMCODE plain v2 (all)').split(' (')[0].split()[-1]
    for nm, r in R.items():
        if '(matched' in nm and not nm.startswith('SIMCODE'): continue
        if nm.startswith('SIMCODE') and '(matched to' in nm: continue
        tag = nm.split()[2] if nm.startswith('SIMCODE') else None
        m = None
        if nm.startswith('SIMCODE') and nm.endswith('(sigma <= 20 nm)'):
            m = R.get(f'SIMCODE plain {tag} (matched to {ref} sigma <= 20 nm count)')
        elif not nm.startswith('SIMCODE'):
            m = R.get(f'{nm} (matched to {ref} sigma <= 20 nm count)')
        p3 = r['pair_lag3']; ru = r['ruler']
        mt = f"{m['frc_nm']:.1f} ({m['per_frame']:.1f} / frame)" if m else ('(reference count)' if tag == ref and nm.endswith('20 nm)') else '')
        mp = f"{m['pair_lag3']['x_nm']:.1f} / {m['pair_lag3']['z_nm']:.1f}" if m else ''
        b, tr = '', ''
        if tag and nm.endswith('20 nm)'):
            f = f'{PS}/bench_{tag}/d1_p2500_eval.json'
            if os.path.exists(f):
                e = json.load(open(f)); b = f"{e['jaccard']:.3f} / {e['rsd_x_nm']:.1f} / {e['rsd_z_nm']:.1f} | {e['zrms_x']:.2f} / {e['zrms_z']:.2f}"
            h, parts = _train_h(tag); tr = f"{h:.1f} h ({', '.join(parts)})"
        lines.append(f"| {nm} | {r['per_frame']:.1f} | {r['frc_nm']:.1f} | {mt} | {p3['x_nm']:.1f} / {p3['z_nm']:.1f} | {mp} | {zs(r)} | {b if b else ' | '} | {tr} | "
                     f"{ru['W_ratio_z_u']:.2f} ({ru['prec_z_nm']:.1f}) |")
    lines += ['', '<!-- /v3_compare rows -->']
    f = f'{PS}/dl_compare/eval/DL_TABLE.md'
    txt = open(f).read()
    if '<!-- v3_compare rows -->' in txt:
        txt = txt[:txt.index('<!-- v3_compare rows -->')] + txt[txt.index('<!-- /v3_compare rows -->') + len('<!-- /v3_compare rows -->'):].lstrip('\n')
    open(f, 'w').write(txt.rstrip('\n') + '\n\n' + '\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('step'); ap.add_argument('--out', required=True)
    a, rest = ap.parse_known_args(); a.rest = rest
    from simcode.util.proctitle import set_title; set_title('plain-v3cmp')
    globals()['st_' + a.step](a)


if __name__ == '__main__':
    main()
